"""FileFrameSource -- replays frames from an .npz archive or a video file.

Defines :class:`FileFrameSource`, a concrete
:class:`~visioncore.source.base.FrameSource` that produces
:class:`~visioncore.core.frame.Frame` instances by replaying a media file:

* ``.npz`` archives -- a NumPy zip archive holding a single ``frames``
  array of shape ``(N, H, W, 3)`` and dtype ``uint8``, where the pixel
  data is **already in RGB order** (loaded with ``allow_pickle=False``).
* video files -- any container OpenCV can decode (``.mp4`` / ``.avi`` /
  ``.mkv`` / ``.mov`` / ``.m4v`` / ``.wmv`` ...). OpenCV decodes in BGR;
  this source converts each frame to RGB before wrapping it in a Frame.

Scope (Milestone C3 -- file replay source)
------------------------------------------
This module is the first *real* source: it does actual file I/O, but keeps
the heavy dependency confined -- **OpenCV (cv2) is lazy-imported inside
``open()`` only**, never at module import time, so importing this module
(or the ``visioncore.source`` package) never pulls in cv2. NumPy is loaded
eagerly because the core :class:`~visioncore.core.frame.Frame` data model
already depends on it (B1); that is a property of the core model, not of
this source.

Return-type policy
------------------
:meth:`read` always returns a :class:`~visioncore.core.frame.Frame`
instance (or ``None`` at EOF with ``loop=False``) -- never a bare
``numpy.ndarray`` and never an OpenCV ``Mat``.

Session semantics
-----------------
Each successful :meth:`open` starts a **new session**: ``frame_id`` restarts
at 0 and the read position rewinds to the beginning. Within one session
``frame_id`` strictly increases by one per delivered frame -- it does
**not** reset when a looping source wraps around, so ids are unique per
session. Timestamps come from :func:`time.monotonic` and are guaranteed
non-decreasing (strictly increasing in practice, enforced by a small
epsilon step when the clock does not advance between two reads).

EOF semantics
-------------
With ``loop=False``, :meth:`read` returns ``None`` once the file is
exhausted and keeps returning ``None`` on subsequent calls; the source
stays open and :meth:`health_check` stays ``True`` (EOF is a normal end,
not a failure). With ``loop=True`` the source wraps to the first frame:
``.npz`` wraps by rewinding the index; video wraps by **re-opening** the
``cv2.VideoCapture`` handle, which is the only reliable way to seek a
streamable container back to frame 0.

Archive handle lifetime (.npz)
------------------------------
For ``.npz`` sources the archive is **fully materialised during
``open()``**: ``np.load`` is called, the ``frames`` array is read into an
independent in-memory :class:`numpy.ndarray`, and the ``NpzFile`` handle
(with its file descriptor) is closed immediately -- on success and on
failure alike. Subsequent frame reads never touch the backing file, so
the file may be deleted or renamed while the source is open. A file that
merely carries a ``.npz`` name but actually holds a bare ``.npy`` payload
is rejected with :class:`~visioncore.source.base.FrameSourceError`
(``np.load`` returns a plain ``ndarray`` there, not an ``NpzFile``).

Thread-safety
-------------
Instances are **not** thread-safe: ``open`` / ``read`` / ``close`` on a
single instance must be called from one thread, or externally
synchronised.

Default source_id
-----------------
When ``source_id`` is not given, the source id defaults to the file's
path string (``str(Path(path))``). That is stable (same file -> same id),
self-describing in logs and Frame provenance, and distinguishes two
FileFrameSources pointing at different files.

Example
-------
    >>> from visioncore.source.file_source import FileFrameSource
    >>> src = FileFrameSource("clip.npz")          # RGB frames archive
    >>> with src:
    ...     f = src.read()
    ...     f.frame_id, f.source_id
    (0, 'clip.npz')
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from visioncore.core.frame import Frame
from visioncore.source.base import FrameSource, FrameSourceError

if TYPE_CHECKING:
    import numpy as np


__all__ = ["FileFrameSource"]


logger = logging.getLogger(__name__)


#: Container extensions treated as OpenCV-decodable video.
VIDEO_EXTENSIONS: frozenset[str] = frozenset({
    ".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv",
})

#: All accepted file extensions (video + the .npz archive).
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".npz"}) | VIDEO_EXTENSIONS

#: Minimum synthetic advance applied when time.monotonic() does not move
#: forward between two consecutive reads (Windows monotonic clock can
#: quantise to ~15.6 ms, so back-to-back reads may see the same value).
_TIMESTAMP_STEP: float = 1e-6


class FileFrameSource(FrameSource):
    """Replays RGB frames from a ``.npz`` archive or a video file.

    Constructor validation (raised as :class:`ValueError` before any I/O):

    * ``path`` must exist and be a regular file;
    * its extension must be ``.npz`` or one of
      :data:`VIDEO_EXTENSIONS` (``.mp4`` / ``.avi`` / ``.mkv`` /
      ``.mov`` / ``.m4v`` / ``.wmv``).

    Archive payload validation happens in :meth:`open` (the resource is
    acquired there, per the FrameSource lifecycle): the ``.npz`` must
    contain a ``frames`` array of shape ``(N, H, W, 3)`` with dtype
    ``uint8`` and ``N > 0``, loaded with ``allow_pickle=False``. A
    violation raises :class:`~visioncore.source.base.FrameSourceError`,
    and the source is left in a state where :meth:`close` is still safe.

    Thread-safety and handle lifetime:
    instances are **not** thread-safe -- ``open`` / ``read`` / ``close``
    on a single instance must be called from one thread, or externally
    synchronised. For ``.npz`` sources the ``NpzFile`` handle is closed
    during :meth:`open` (the ``frames`` array is materialised into
    memory up front), so the backing file is never held open while
    reading.

    Attributes (read-only):
        path: The media file being replayed.
        loop: Whether the source wraps around at EOF.
        position: Frames delivered in the current session so far.
    """

    __slots__ = (
        "_path",
        "_loop",
        "_open",
        "_is_npz",
        "_frames",
        "_npz_index",
        "_capture",
        "_position",
        "_frame_id",
        "_last_timestamp",
    )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        path: str | Path,
        *,
        source_id: str | None = None,
        loop: bool = False,
    ) -> None:
        """Create a FileFrameSource for ``path`` (no I/O happens yet).

        Parameters:
            path: Media file to replay. Must exist, be a regular file,
                and carry a ``.npz`` or video extension.
            source_id: Stable provenance id stamped onto produced frames.
                When ``None`` (default) the id is the file's path string
                (``str(Path(path))``) -- stable for the same file and
                self-describing in logs / Frame provenance.
            loop: When ``False`` (default) :meth:`read` returns ``None``
                at EOF; when ``True`` it wraps back to the first frame.

        Raises:
            ValueError: If ``path`` does not exist, is not a regular
                file, or has an unsupported extension.
        """
        p = Path(path)
        if not p.is_file():
            raise ValueError(
                f"file source path does not exist or is not a file: {p}"
            )
        suffix = p.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"unsupported file source extension: {p.suffix!r} "
                f"(supported: {sorted(SUPPORTED_EXTENSIONS)})"
            )
        self._path: Path = p
        self._loop: bool = bool(loop)
        self._open: bool = False
        # Backend selector (.npz archive vs. OpenCV-decoded video);
        # chosen from the path suffix once, at construction.
        self._is_npz: bool = p.suffix.lower() == ".npz"
        self._frames: "np.ndarray | None" = None
        self._npz_index: int = 0
        self._capture: Any = None      # cv2.VideoCapture, video mode only
        self._position: int = 0
        self._frame_id: int = 0
        self._last_timestamp: float = 0.0
        # Default source id: the path string -- see class docstring.
        super().__init__(source_id if source_id is not None else str(p))
        logger.debug("FileFrameSource created: path=%s source_id=%s loop=%s",
                     self._path, self._source_id, self._loop)

    # ------------------------------------------------------------------
    # Public read-only attributes
    # ------------------------------------------------------------------

    @property
    def path(self) -> Path:
        """The media file being replayed."""
        return self._path

    @property
    def loop(self) -> bool:
        """Whether the source wraps around at EOF."""
        return self._loop

    @property
    def position(self) -> int:
        """Number of frames delivered in the current session."""
        return self._position

    # ------------------------------------------------------------------
    # Lifecycle (FrameSource contract)
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Acquire the media resource. Idempotent; failure-safe for close().

        Loads the ``.npz`` payload (validating shape / dtype / channel
        count) or opens a ``cv2.VideoCapture`` (lazy cv2 import -- this is
        the ONLY place cv2 is imported). A failed open releases any
        partially acquired resource and raises
        :class:`~visioncore.source.base.FrameSourceError`; the source stays
        closed and :meth:`close` remains safe.

        A successful transition from closed to open starts a **new
        session**: the read position and ``frame_id`` reset to 0. Calling
        ``open()`` while already open is an idempotent no-op.
        """
        if self._open:
            return  # idempotent
        try:
            if self._is_npz:
                self._open_npz()
            else:
                self._open_video()
        except FrameSourceError:
            self._release_resources()
            raise
        except Exception as exc:  # noqa: BLE001 -- normalise to FrameSourceError
            self._release_resources()
            raise FrameSourceError(
                f"failed to open file source {self._path}: {exc}"
            ) from exc
        # New session: rewind position, restart frame ids and clock.
        self._position = 0
        self._npz_index = 0
        self._frame_id = 0
        self._last_timestamp = 0.0
        self._open = True
        logger.debug("FileFrameSource.open: path=%s source_id=%s",
                     self._path, self._source_id)

    def is_open(self) -> bool:
        """Return the open/closed flag. Cheap, side-effect-free."""
        return self._open

    def read(self) -> Frame | None:
        """Return the next Frame, or ``None`` at EOF (``loop=False``).

        Raises:
            RuntimeError: If called on a closed source.

        Per-call behaviour:

        * ``.npz`` mode -- returns a **copy** of the stored frame (callers
          may mutate the returned image without corrupting the source's
          cached array).
        * video mode -- decodes the next frame with cv2 (lazy-imported at
          ``open()``), converts BGR -> RGB, and wraps it. On EOF with
          ``loop=True`` the capture is released and re-opened before
          reading again (re-open is the reliable way to rewind video).
        * ``frame_id`` increases by one per delivered frame within the
          session and does **not** reset on loop wrap-around.
        * ``timestamp`` comes from :func:`time.monotonic` and is strictly
          increasing (a synthetic epsilon step is applied when the clock
          has not advanced between reads).
        """
        if not self._open:
            raise RuntimeError(
                f"read() on a closed source (source_id={self._source_id!r}); "
                f"call open() first"
            )
        if self._is_npz:
            image = self._read_npz_image()
        else:
            image = self._read_video_image()
        if image is None:
            return None  # EOF (loop=False)
        frame_id = self._frame_id
        self._frame_id += 1
        self._position += 1
        return Frame(
            frame_id=frame_id,
            timestamp=self._next_timestamp(),
            source_id=self._source_id,
            image=image,
        )

    def close(self) -> None:
        """Release the media resource. Idempotent, never raises.

        Safe to call on an already-closed or never-opened source, and
        after a failed :meth:`open`. Resets the session counters so a
        later :meth:`open` starts fresh.
        """
        try:
            self._release_resources()
        except Exception:  # noqa: BLE001 -- close must never raise
            logger.exception(
                "FileFrameSource.close: error releasing resources path=%s",
                self._path,
            )
        self._open = False
        self._position = 0
        self._npz_index = 0
        self._frame_id = 0
        self._last_timestamp = 0.0

    def health_check(self) -> bool:
        """Return ``True`` iff open and able to deliver frames.

        Never raises. EOF is a normal terminal state, not a failure: a
        ``loop=False`` source sitting at EOF stays healthy until closed.
        """
        try:
            if not self._open:
                return False
            if self._capture is not None:
                return bool(self._capture.isOpened())
            return self._frames is not None
        except Exception:  # noqa: BLE001 -- health_check must not raise
            return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_npz(self) -> None:
        """Load and validate the ``frames`` array from the .npz archive.

        The ``NpzFile`` handle is closed again before this method
        returns -- on success and on failure alike: ``NpzFile`` item
        access fully materialises the array, so the source only keeps
        the independent in-memory copy and never holds the backing file
        open.
        """
        import numpy as np  # numpy is a core-model dependency (B1)

        archive = np.load(self._path, allow_pickle=False)
        try:
            # np.load() on a file that merely carries a .npz name but
            # actually holds a bare .npy payload returns an ndarray, not
            # an NpzFile. Reject that explicitly with a descriptive
            # error instead of failing later with a confusing
            # AttributeError when cleanup calls .close() on the array.
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise FrameSourceError(
                    f"{self._path}: expected a .npz archive containing "
                    f"a 'frames' array, but the file content is a bare "
                    f"{type(archive).__name__} (looks like an .npy file "
                    f"renamed to .npz)"
                )
            if "frames" not in archive:
                raise FrameSourceError(
                    f"{self._path}: .npz archive has no 'frames' array "
                    f"(keys: {list(archive.files)})"
                )
            frames = archive["frames"]
            if frames.ndim != 4 or frames.shape[0] == 0 or frames.shape[3] != 3:
                raise FrameSourceError(
                    f"{self._path}: 'frames' must have shape (N, H, W, 3) "
                    f"with N > 0, got {frames.shape}"
                )
            if frames.dtype != np.uint8:
                raise FrameSourceError(
                    f"{self._path}: 'frames' must have dtype uint8, "
                    f"got {frames.dtype}"
                )
        finally:
            # Release the archive handle immediately: on the success
            # path 'frames' is already materialised above; on the
            # failure path this is the cleanup. getattr guards against
            # objects without close() (e.g. a bare ndarray), and the
            # broad except keeps cleanup from ever masking the real
            # error with an AttributeError of its own.
            close = getattr(archive, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 -- best-effort cleanup
                    logger.debug("FileFrameSource: npz close failed",
                                 exc_info=True)
        self._frames = frames
        logger.debug("FileFrameSource: loaded %d frames from %s",
                     frames.shape[0], self._path)

    def _open_video(self) -> None:
        """Open a cv2.VideoCapture (lazy cv2 import) for a video file."""
        import cv2  # lazy: the ONLY cv2 import in the package

        capture = cv2.VideoCapture(str(self._path))
        if not capture.isOpened():
            capture.release()
            raise FrameSourceError(
                f"failed to open video file: {self._path}"
            )
        self._capture = capture
        logger.debug("FileFrameSource: opened video %s", self._path)

    def _read_npz_image(self) -> "np.ndarray | None":
        """Return a copy of the next stored RGB frame, or None at EOF."""
        assert self._frames is not None
        if self._npz_index >= self._frames.shape[0]:
            if not self._loop:
                return None  # EOF; keep reporting None, source stays healthy
            self._npz_index = 0  # wrap only the read cursor
        # Copy: the caller owns the returned image and may mutate it
        # without corrupting the source's cached array.
        image = self._frames[self._npz_index].copy()
        self._npz_index += 1
        return image

    def _read_video_image(self) -> "np.ndarray | None":
        """Decode the next video frame as RGB, re-opening on loop wrap."""
        import cv2  # already imported at open(); re-import is a sys.modules hit

        assert self._capture is not None
        ok, image = self._capture.read()
        if not ok or image is None:
            if not self._loop:
                return None  # EOF
            # Re-open the capture: seeking streamable containers back to
            # frame 0 is not reliable across backends, re-opening is.
            self._capture.release()
            fresh = cv2.VideoCapture(str(self._path))
            if not fresh.isOpened():
                fresh.release()
                return None
            self._capture = fresh
            ok, image = self._capture.read()
            if not ok or image is None:
                return None  # video decoded zero frames even after re-open
        # OpenCV decodes BGR; the Frame contract here is RGB.
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _next_timestamp(self) -> float:
        """Next strictly-increasing timestamp from time.monotonic()."""
        ts = time.monotonic()
        if ts <= self._last_timestamp:
            # Clock did not advance between reads (coarse monotonic
            # resolution); advance synthetically to keep ordering strict.
            ts = self._last_timestamp + _TIMESTAMP_STEP
        self._last_timestamp = ts
        return ts

    def _release_resources(self) -> None:
        """Release cached frames and/or the video capture. Best-effort.

        The .npz archive handle is already closed at ``open()`` time;
        here only the materialised array reference is dropped.
        """
        self._frames = None
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:  # noqa: BLE001 -- best-effort release
                logger.debug("FileFrameSource: capture release failed",
                             exc_info=True)


# ----------------------------------------------------------------------
# Registration -- importing this module makes kind "file" available.
# ----------------------------------------------------------------------
from visioncore.source.frame_source import register_frame_source  # noqa: E402

register_frame_source("file", FileFrameSource)

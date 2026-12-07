"""FileFrameSource unit tests (Milestone C3 -- file replay source).

Functional test suite following project convention: no pytest dependency,
no test classes, each test is a function, and a ``__main__`` runner at the
bottom calls them all and prints a pass/fail summary. A tiny ``raises``
context manager replaces ``pytest.raises`` for exception assertions.

Covers:

    1. Constructor validation  -- missing path / directory / bad extension
    2. .npz replay             -- RGB order, sequence, copies, EOF, loop,
                                  frame_id / timestamp / source_id contract
    3. Array validation        -- missing 'frames', wrong shape / dtype / N,
                                  bare .npy payload renamed to .npz
    3b. Handle lifetime        -- .npz file deletable right after open();
                                  all frames still replay correctly
    4. Lifecycle               -- open idempotent, read-before-open,
                                  close idempotent + failure-safe, reopen
                                  resets session, health_check (incl. EOF),
                                  context manager
    5. Factory                 -- kind "file" via create_frame_source
    6. Import isolation        -- importing the module never loads cv2
                                  (checked in a clean subprocess)
    7. Video replay            -- temporary MJPG AVI: BGR -> RGB, EOF,
                                  loop wrap (explicitly skipped if the
                                  MJPG encoder is unavailable)

No large media assets are introduced: .npz archives and the AVI are built
in a temporary directory per test.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from tests._runtime_checks import assert_import_clean

from visioncore.core.frame import Frame
from visioncore.source import FileFrameSource, available_frame_sources, create_frame_source
from visioncore.source.base import FrameSourceError
from visioncore.source.file_source import SUPPORTED_EXTENSIONS, VIDEO_EXTENSIONS


# ======================================================================
# Test helpers (replace pytest dependencies)
# ======================================================================


class _Raises:
    """Context manager asserting that a block raises a matching exception."""

    __slots__ = ("expected", "match", "caught", "_names")

    def __init__(
        self,
        expected: "type[BaseException] | tuple[type[BaseException], ...]",
        match: str | None = None,
    ) -> None:
        if isinstance(expected, tuple):
            self._names = " or ".join(t.__name__ for t in expected)
        else:
            self._names = expected.__name__
        self.expected = expected
        self.match: str | None = match
        self.caught: BaseException | None = None

    def __enter__(self) -> "_Raises":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        if exc_type is None:
            raise AssertionError(
                f"expected {self._names} to be raised, "
                f"but no exception was raised"
            )
        if not isinstance(exc_val, BaseException):
            raise AssertionError(
                f"expected {self._names}, got non-exception {exc_val!r}"
            )
        if not isinstance(exc_val, self.expected):
            raise AssertionError(
                f"expected {self._names}, got "
                f"{type(exc_val).__name__}: {exc_val}"
            )
        if self.match is not None and self.match not in str(exc_val):
            raise AssertionError(
                f"expected {self.match!r} in str({type(exc_val).__name__}), "
                f"got {str(exc_val)!r}"
            )
        self.caught = exc_val
        return True  # suppress the caught exception


def raises(expected: type[BaseException], match: str | None = None) -> _Raises:
    """Assert that the enclosed block raises ``expected``."""
    return _Raises(expected, match=match)


def _skip(msg: str) -> None:
    """Skip the current test: pytest.skip when available, print otherwise."""
    try:
        import pytest
    except ImportError:
        print(f"  SKIP  {msg}")
        return
    pytest.skip(msg)


def _tmpdir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="vcore_file_source_")


def _make_rgb_frames(n: int, h: int = 32, w: int = 48) -> np.ndarray:
    """Build a distinguishable (N, H, W, 3) uint8 RGB frame stack."""
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        frames[i, :, :, 0] = 20 + i * 10          # R varies with frame index
        frames[i, :, :, 1] = 100 + i              # G varies with frame index
        frames[i, :, :, 2] = 230 - i * 10         # B varies with frame index
    return frames


def _write_npz(directory: Path, frames: np.ndarray, name: str = "clip.npz") -> Path:
    path = directory / name
    np.savez(path, frames=frames)
    return path


def _open_npz_source(directory: Path, frames: np.ndarray, **kwargs: Any) -> tuple[FileFrameSource, Path]:
    path = _write_npz(directory, frames)
    return FileFrameSource(path, **kwargs), path


def _try_write_mjpg_avi(path: Path, bgr_frames: list[np.ndarray]) -> bool:
    """Write an MJPG AVI; return False (caller skips) if encoding fails."""
    try:
        import cv2
    except Exception:
        return False
    h, w = bgr_frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h)
    )
    if not writer.isOpened():
        writer.release()
        return False
    for frame in bgr_frames:
        writer.write(frame)
    writer.release()
    return path.stat().st_size > 0


def _dominant_bgr_frames(n: int, h: int = 32, w: int = 48) -> list[np.ndarray]:
    """n BGR frames where exactly one channel dominates (robust to MJPG loss).

    Cycle blue -> green -> red so loop wrap-around is observable by
    channel dominance even under lossy MJPEG encoding.
    """
    primaries = [(235, 12, 12), (12, 235, 12), (12, 12, 235)]  # BGR
    frames: list[np.ndarray] = []
    for i in range(n):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = primaries[i % 3]
        frames.append(frame)
    return frames


def _dominant_rgb_channel(image: np.ndarray) -> int:
    """Index of the dominant RGB channel (0=R, 1=G, 2=B) of a solid frame."""
    flat = image.reshape(-1, 3).mean(axis=0)
    return int(np.argmax(flat))


# =======================================================================
# 1. Constructor validation
# ======================================================================


def test_constructor_rejects_missing_path():
    with _tmpdir() as td:
        with raises(ValueError, match="does not exist"):
            FileFrameSource(Path(td) / "nope.npz")


def test_constructor_rejects_directory():
    with _tmpdir() as td:
        with raises(ValueError):
            FileFrameSource(td)


def test_constructor_rejects_unknown_extension():
    with _tmpdir() as td:
        path = Path(td) / "clip.txt"
        path.write_text("not media")
        with raises(ValueError, match="extension"):
            FileFrameSource(path)


def test_constructor_rejects_extension_case_insensitive():
    with _tmpdir() as td:
        path = Path(td) / "clip.webm"
        path.write_bytes(b"")
        with raises(ValueError, match="extension"):
            FileFrameSource(path)
    # Uppercase of a supported video extension IS accepted (no I/O yet).
    with _tmpdir() as td:
        path = Path(td) / "CLIP.MP4"
        path.write_bytes(b"")
        src = FileFrameSource(path)
        assert src.path == path
        assert src.is_open() is False


def test_constructor_accepts_all_documented_extensions():
    with _tmpdir() as td:
        for ext in sorted(SUPPORTED_EXTENSIONS):
            path = Path(td) / f"clip{ext}"
            path.write_bytes(b"")  # constructor does no I/O; content irrelevant
            src = FileFrameSource(path)
            assert src.path == path
            assert src.is_open() is False


# =======================================================================
# 2. .npz replay: RGB order, sequence, copies
# ======================================================================


def test_npz_replays_rgb_frames_in_order():
    frames = _make_rgb_frames(4)
    with _tmpdir() as td:
        src, path = _open_npz_source(Path(td), frames)
        with src:
            got = []
            while True:
                f = src.read()
                if f is None:
                    break
                got.append(f)
        assert len(got) == 4
        for i, f in enumerate(got):
            assert isinstance(f, Frame)
            assert np.array_equal(f.image, frames[i]), f"frame {i} content"
            assert f.image.dtype == np.uint8
            assert f.image.shape == (32, 48, 3)
            assert f.source_id == str(path)


def test_npz_read_returns_copy_of_source_cache():
    frames = _make_rgb_frames(2)
    with _tmpdir() as td:
        path = _write_npz(Path(td), frames)
        src = FileFrameSource(path)
        src.open()
        f0 = src.read()
        assert f0 is not None
        f0.image[0, 0, 0] = 255  # mutate caller's frame ...
        src.close()
        src.open()               # ... reopen and re-read the same slot
        again = src.read()
        assert again is not None
        assert again.image[0, 0, 0] == frames[0, 0, 0, 0], (
            "mutating a returned frame corrupted the source's cached array"
        )
        assert np.array_equal(again.image, frames[0])
        src.close()  # release the npz handle before the tmp dir is removed


# =======================================================================
# 3. .npz array validation (raised at open, close stays safe)
# ======================================================================


def test_npz_missing_frames_key_rejected_at_open():
    with _tmpdir() as td:
        path = Path(td) / "bad.npz"
        np.savez(path, not_frames=np.zeros((2, 4, 4, 3), dtype=np.uint8))
        src = FileFrameSource(path)
        with raises(FrameSourceError, match="frames"):
            src.open()
        assert src.is_open() is False
        src.close()  # must be safe after a failed open
        assert src.is_open() is False


def test_npz_wrong_shape_rejected_at_open():
    with _tmpdir() as td:
        path = Path(td) / "bad.npz"
        np.savez(path, frames=np.zeros((4, 4, 3), dtype=np.uint8))  # 3-D
        src = FileFrameSource(path)
        with raises(FrameSourceError, match="(N, H, W, 3)"):
            src.open()
        src.close()


def test_npz_wrong_dtype_rejected_at_open():
    with _tmpdir() as td:
        path = Path(td) / "bad.npz"
        np.savez(path, frames=np.zeros((2, 4, 4, 3), dtype=np.float32))
        src = FileFrameSource(path)
        with raises(FrameSourceError, match="uint8"):
            src.open()
        src.close()


def test_npz_empty_frames_rejected_at_open():
    with _tmpdir() as td:
        path = Path(td) / "bad.npz"
        np.savez(path, frames=np.zeros((0, 4, 4, 3), dtype=np.uint8))
        src = FileFrameSource(path)
        with raises(FrameSourceError, match="N > 0"):
            src.open()
        src.close()


def test_npz_object_array_rejected_at_open():
    with _tmpdir() as td:
        path = Path(td) / "bad.npz"
        np.savez(path, frames=np.array([[object()]], dtype=object))
        src = FileFrameSource(path)
        # allow_pickle=False surfaces as ValueError / FrameSourceError.
        with raises((ValueError, FrameSourceError)):  # type: ignore[arg-type]
            src.open()
        src.close()


# =======================================================================
def test_npy_renamed_to_npz_rejected_with_clear_error():
    """A genuine .npy payload saved under a .npz name must raise a clear
    FrameSourceError -- never an AttributeError from cleanup calling
    .close() on the returned ndarray -- and leave the source closed with
    a still-safe close()."""
    frames = _make_rgb_frames(2)
    with _tmpdir() as td:
        npy_path = Path(td) / "payload.npy"
        np.save(npy_path, frames)  # genuine single-array .npy file
        path = Path(td) / "renamed.npz"
        npy_path.replace(path)     # same bytes, .npz name
        src = FileFrameSource(path)
        with raises(FrameSourceError, match="frames") as ctx:
            src.open()
        # The failure is the descriptive FrameSourceError itself, not a
        # cleanup-time AttributeError leaking out of _open_npz.
        assert isinstance(ctx.caught, FrameSourceError)
        assert not isinstance(ctx.caught, AttributeError), (
            f"cleanup leaked AttributeError: {ctx.caught!r}"
        )
        assert ".npz" in str(ctx.caught)
        assert "frames" in str(ctx.caught)
        assert src.is_open() is False
        src.close()  # must be safe after the failed open
        assert src.is_open() is False


def test_npz_file_deletable_after_open_and_frames_materialised():
    """open() must release the NpzFile handle: deleting the .npz file
    right after open() (which Windows forbids while any handle is held)
    must succeed, and every frame -- including loop wrap-arounds -- must
    still replay correctly from the materialised array."""
    frames = _make_rgb_frames(3)
    with _tmpdir() as td:
        path = _write_npz(Path(td), frames)
        src = FileFrameSource(path, loop=True)
        src.open()
        try:
            path.unlink()  # PermissionError on Windows if a handle is open
            got: list[Frame] = []
            for _ in range(7):  # 3 frames + 2 wrap-arounds
                f = src.read()
                assert f is not None, "loop=True source must not return None"
                got.append(f)
            assert [f.frame_id for f in got] == [0, 1, 2, 3, 4, 5, 6]
            for i, f in enumerate(got):
                assert np.array_equal(f.image, frames[i % 3]), (
                    f"frame {i} content mismatch after the file was deleted"
                )
        finally:
            src.close()
        assert src.is_open() is False


# 4. EOF / loop / frame_id / timestamp / source_id contract
# ======================================================================


def test_npz_eof_returns_none_repeatedly_and_stays_healthy():
    frames = _make_rgb_frames(2)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames, loop=False)
        with src:
            assert src.read() is not None
            assert src.read() is not None
            assert src.read() is None      # EOF
            assert src.read() is None      # repeatable
            assert src.is_open() is True   # EOF is not a failure
            assert src.health_check() is True


def test_npz_loop_wraps_without_resetting_frame_id():
    frames = _make_rgb_frames(3)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames, loop=True)
        with src:
            seen_images: list[np.ndarray] = []
            seen_ids: list[int] = []
            positions: list[int] = []
            for _ in range(7):  # 2 full wraps + 1
                f = src.read()
                assert f is not None
                seen_images.append(f.image)
                seen_ids.append(f.frame_id)
                positions.append(src.position)
        # Contents cycle in order.
        for i, img in enumerate(seen_images):
            assert np.array_equal(img, frames[i % 3]), f"wrap slot {i}"
        # frame_id strictly increases across the whole session, including
        # across loop wrap-around points (no reset at wrap).
        assert seen_ids == [0, 1, 2, 3, 4, 5, 6]
        # position is the delivered-frame count, not the NPZ read cursor.
        assert positions == [1, 2, 3, 4, 5, 6, 7]


def test_frame_id_resets_only_on_reopen():
    frames = _make_rgb_frames(5)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames)
        src.open()
        for _ in range(3):
            f = src.read()
            assert f is not None
        assert f.frame_id == 2
        src.close()
        src.open()  # new session -> ids restart at 0, position rewinds
        f = src.read()
        assert f is not None
        assert f.frame_id == 0
        assert np.array_equal(f.image, frames[0])
        src.close()


def test_timestamps_are_strictly_increasing():
    frames = _make_rgb_frames(6)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames)
        with src:
            stamps = []
            for _ in range(6):
                f = src.read()
                assert f is not None
                stamps.append(f.timestamp)
        for prev, nxt in zip(stamps, stamps[1:]):
            assert nxt > prev, f"timestamps not strictly increasing: {stamps}"


def test_default_source_id_is_path_and_override_works():
    frames = _make_rgb_frames(1)
    with _tmpdir() as td:
        path = _write_npz(Path(td), frames)
        src_default = FileFrameSource(path)
        assert src_default.source_id == str(path)  # stable, self-describing
        src_named = FileFrameSource(path, source_id="replay-0")
        assert src_named.source_id == "replay-0"
        with src_named:
            f = src_named.read()
            assert f is not None
            assert f.source_id == "replay-0"


# =======================================================================
# 5. Lifecycle: open idempotent, close idempotent + failure-safe, ctx mgr
# ======================================================================


def test_open_is_idempotent():
    frames = _make_rgb_frames(2)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames)
        src.open()
        src.open()  # second call is a no-op (no new session)
        f = src.read()
        assert f is not None
        assert f.frame_id == 0
        src.close()


def test_read_before_open_raises_runtime_error():
    frames = _make_rgb_frames(1)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames)
        with raises(RuntimeError, match="closed"):
            src.read()
        # still openable afterwards
        src.open()
        assert src.read() is not None
        src.close()


def test_close_is_idempotent_and_never_raises():
    frames = _make_rgb_frames(1)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames)
        src.close()      # never opened
        src.close()      # already closed
        src.open()
        src.close()
        src.close()      # double close after real session
        assert src.is_open() is False
        assert src.health_check() is False


def test_health_check_false_when_closed():
    frames = _make_rgb_frames(1)
    with _tmpdir() as td:
        src, _ = _open_npz_source(Path(td), frames)
        assert src.health_check() is False
        src.open()
        assert src.health_check() is True
        src.close()
        assert src.health_check() is False


def test_context_manager_opens_and_closes():
    frames = _make_rgb_frames(2)
    with _tmpdir() as td:
        src, path = _open_npz_source(Path(td), frames)
        with src as opened:
            assert opened is src
            assert src.is_open() is True
            f = src.read()
            assert f is not None
            assert f.frame_id == 0
        assert src.is_open() is False
        with raises(RuntimeError):
            src.read()
        # reusable across multiple with blocks
        with src:
            assert src.read() is not None


def test_repr_is_informative():
    frames = _make_rgb_frames(1)
    with _tmpdir() as td:
        src, path = _open_npz_source(Path(td), frames)
        r = repr(src)
        assert "FileFrameSource" in r
        assert repr(str(path)) in r  # repr escapes backslashes
        assert "open=False" in r
        src.open()
        assert "open=True" in repr(src)
        src.close()


# =======================================================================
# 6. Factory / registry
# ======================================================================


def test_factory_creates_file_source_by_kind():
    frames = _make_rgb_frames(1)
    with _tmpdir() as td:
        path = _write_npz(Path(td), frames)
        src = create_frame_source("file", path=path)
        assert isinstance(src, FileFrameSource)
        assert src.source_id == str(path)
        with src:
            assert src.read() is not None
        # kind is registered and discoverable
        assert "file" in available_frame_sources()
        assert "dummy" in available_frame_sources()  # existing kind intact
        with raises(ValueError, match="unknown"):
            create_frame_source("no-such-kind", path=path)


# =======================================================================
# 7. Import isolation: importing must not pull in cv2
# ======================================================================


def test_import_file_source_does_not_load_cv2():
    assert_import_clean(["visioncore.source.file_source"], ["cv2"])


def test_import_source_package_does_not_load_cv2():
    assert_import_clean(["visioncore.source"], ["cv2"])


# =======================================================================
# 8. Video replay (temporary MJPG AVI; explicitly skipped if unavailable)
# ======================================================================


def _make_avi(tmp: Path) -> Path | None:
    """Write a 3-frame dominant-color MJPG AVI; None if encoder missing."""
    path = tmp / "clip.avi"
    if not _try_write_mjpg_avi(path, _dominant_bgr_frames(3)):
        return None
    return path


def test_video_bgr_converted_to_rgb():
    with _tmpdir() as td:
        # BGR frame with strong red (R) component -> RGB[..., 0] must win.
        bgr = np.zeros((32, 48, 3), dtype=np.uint8)
        bgr[:, :, 2] = 220  # R channel in BGR order
        bgr[:, :, 0] = 15
        bgr[:, :, 1] = 25
        path = Path(td) / "color.avi"
        if not _try_write_mjpg_avi(path, [bgr]):
            _skip("MJPG encoder unavailable; skipping video colour test")
            return
        src = FileFrameSource(path)
        with src:
            f = src.read()
            assert f is not None
            mean = f.image.reshape(-1, 3).mean(axis=0)
            assert mean[0] > 150, f"R channel too low: {mean} (BGR leak?)"
            assert mean[2] < 80, f"B channel too high: {mean} (BGR leak?)"


def test_video_eof_returns_none_repeatedly_and_stays_healthy():
    with _tmpdir() as td:
        path = _make_avi(Path(td))
        if path is None:
            _skip("MJPG encoder unavailable; skipping video EOF test")
            return
        src = FileFrameSource(path, loop=False)
        with src:
            delivered = 0
            while src.read() is not None:
                delivered += 1
            assert delivered >= 1
            assert src.read() is None
            assert src.read() is None
            assert src.is_open() is True
            assert src.health_check() is True


def test_video_loop_wraps_and_keeps_frame_ids_monotonic():
    with _tmpdir() as td:
        path = _make_avi(Path(td))
        if path is None:
            _skip("MJPG encoder unavailable; skipping video loop test")
            return
        src = FileFrameSource(path, loop=True)
        with src:
            dominance: list[int] = []
            ids: list[int] = []
            positions: list[int] = []
            for _ in range(7):  # 2 wraps + 1
                f = src.read()
                assert f is not None, "loop=True video must not return None"
                dominance.append(_dominant_rgb_channel(f.image))
                ids.append(f.frame_id)
                positions.append(src.position)
        # Dominance cycles blue -> green -> red across wrap points.
        assert dominance == [2, 1, 0, 2, 1, 0, 2], dominance
        # frame_id strictly increases across the session, incl. wraps.
        assert ids == [0, 1, 2, 3, 4, 5, 6], ids
        assert positions == [1, 2, 3, 4, 5, 6, 7], positions


def test_video_frame_source_id_defaults_to_path():
    with _tmpdir() as td:
        path = _make_avi(Path(td))
        if path is None:
            _skip("MJPG encoder unavailable; skipping video source_id test")
            return
        src = FileFrameSource(path)
        assert src.source_id == str(path)
        with src:
            f = src.read()
            assert f is not None
            assert f.source_id == str(path)


def test_video_extensions_constant_covers_required_containers():
    for ext in (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv"):
        assert ext in VIDEO_EXTENSIONS
    assert ".npz" in SUPPORTED_EXTENSIONS


# =======================================================================
# Runner -- collects every test_* function and runs them.
# ======================================================================


def _collect_tests() -> list[tuple[str, Any]]:
    """Return [(name, func)] for every test_ function defined in this module."""
    g = globals()
    return sorted(
        (name, g[name]) for name in g
        if name.startswith("test_") and callable(g[name])
    )


if __name__ == "__main__":
    tests = _collect_tests()
    print(f"Running {len(tests)} file frame source tests...\n")
    passed = 0
    failed = 0
    skipped = 0
    failures: list[tuple[str, str]] = []
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001 -- runner catches all
            if type(exc).__name__ == "Skipped":  # pytest.skip under pytest
                skipped += 1
                print(f"  SKIP  {name}: {exc}")
                continue
            failed += 1
            tb = traceback.format_exc()
            failures.append((name, tb))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'=' * 60}")
    print(f"Result: {passed} passed, {failed} failed, {skipped} skipped, "
          f"{len(tests)} total")
    if failed:
        print(f"\n{'=' * 60}\nFailure details:\n")
        for name, tb in failures:
            print(f"---- {name} ----")
            print(tb)
        raise SystemExit(1)
    print("All file frame source tests passed.")

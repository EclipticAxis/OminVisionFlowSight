"""CaptureStage -- the frame-ingest stage for the VisionCore pipeline.

Defines :class:`CaptureStage`, a :class:`~visioncore.pipeline.base.PipelineStage`
that wraps a :class:`~visioncore.source.base.FrameSource` and turns it into
the **origin stage** of a pipeline: on each ``process()`` it pulls one
:class:`~visioncore.core.frame.Frame` from the source and stamps it into
the shared :class:`~visioncore.pipeline.context.PipelineContext`.

Scope (Milestone C6)
--------------------
C6 delivers **only** the capture stage. It deliberately does **not**
contain:

* any camera / RTSP / DirectShow code -- the stage depends on the
  abstract :class:`~visioncore.source.base.FrameSource` interface only;
* any modification to ``ai/inference.py``, ``camera/``, or ``gui/`` --
  the existing capture stack continues to run unchanged;
* any threading or queueing -- the stage runs synchronously on the
  pipeline owner's thread.

Data flow
---------

::

    FrameSource.read() --> CaptureStage.process --> context.frame
                                                   context.timestamp
                                                   context.metadata["capture.source_id"]
                                                   context.metadata["capture.eof"]

EOF semantics
-------------
A ``None`` return from :meth:`~visioncore.source.base.FrameSource.read`
(EOF on a ``loop=False`` source, or a transient empty read) is **not** an
error. The stage records it as ``metadata["capture.eof"] = True``, sets
``context.frame = None``, and keeps any ``capture.source_id`` already
recorded (so downstream stages can still see which source the run came
from). The source is **not** closed on EOF -- exhaustion is a normal
terminal state, and :meth:`shutdown` remains the single teardown path.
There is deliberately **no** ``raise_on_eof`` switch: the pipeline owner
decides what EOF means by inspecting the metadata.

Lifecycle contract
------------------
* :meth:`initialize` -- calls ``source.open()`` (the source's ``open`` is
  itself idempotent). If ``open()`` raises, the stage calls ``close()``
  (best-effort, never masking the original error) and re-raises the
  original exception unchanged.
* :meth:`process` -- calls ``source.read()``; see EOF semantics above.
  Exceptions from ``read()`` propagate out of the run unchanged; the
  stage does not swallow, wrap, or trigger recovery itself.
* :meth:`shutdown` -- calls ``source.close()``, which is idempotent and
  contractually non-raising. The stage logs and swallows any unexpected
  ``close()`` error so teardown never masks a real failure.
* :meth:`health_check` -- ``source.is_open() and source.health_check()``;
  any internal exception is reported as ``False`` (health checks must
  never raise). Normal EOF exhaustion does **not** make the source
  unhealthy: a ``loop=False`` source sitting at EOF stays healthy until
  closed.

Thread safety
-------------
:class:`CaptureStage` is **not** thread-safe. It is designed to be driven
by a single pipeline owner thread, matching the C1 pipeline's serial
execution model. Owners that share a pipeline across threads must
serialise access externally.

Example
-------
    >>> from visioncore.pipeline.context import PipelineContext
    >>> from visioncore.pipeline.stages.capture_stage import CaptureStage
    >>> from visioncore.source.dummy_source import DummyFrameSource
    >>> src = DummyFrameSource(source_id="cam0", loop=False)
    >>> stage = CaptureStage(src)
    >>> stage.initialize()
    >>> ctx = PipelineContext.empty()
    >>> stage.process(ctx)
    >>> ctx.frame.source_id, ctx.metadata["capture.eof"]
    ('cam0', False)
    >>> stage.process(ctx)  # EOF
    >>> ctx.frame is None, ctx.metadata["capture.eof"], ctx.metadata["capture.source_id"]
    (True, True, 'cam0')
    >>> stage.shutdown()
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from visioncore.pipeline.base import PipelineStage

if TYPE_CHECKING:
    from visioncore.pipeline.context import PipelineContext
    from visioncore.source.base import FrameSource


__all__ = ["CaptureStage"]


logger = logging.getLogger(__name__)


class CaptureStage(PipelineStage):
    """Pipeline stage that ingests Frames from a FrameSource into the context.

    :class:`CaptureStage` is the pipeline's **origin stage**. It wraps a
    :class:`~visioncore.source.base.FrameSource` and, on each
    :meth:`process`, calls ``source.read()`` to obtain the next
    :class:`~visioncore.core.frame.Frame`. A real frame is stamped into
    the shared context (``frame``, ``timestamp``, and capture metadata);
    a ``None`` (EOF / empty) is recorded in metadata without being
    treated as an error.

    What it does on each lifecycle method
    --------------------------------------
    * :meth:`initialize` -- calls ``source.open()`` so the pipeline does
      not have to manage the source lifecycle separately. ``open()`` is
      idempotent on the source side. If ``open()`` raises, the stage
      performs a best-effort ``source.close()`` and re-raises the
      original exception unchanged.
    * :meth:`process` -- calls ``source.read()``:

      * frame returned -- ``context.frame = frame``,
        ``context.timestamp = frame.timestamp``,
        ``context.metadata["capture.source_id"] = frame.source_id``,
        ``context.metadata["capture.eof"] = False``.
      * ``None`` returned -- ``context.frame = None``,
        ``context.metadata["capture.eof"] = True``; an already-recorded
        ``capture.source_id`` is preserved (the source that fed earlier
        frames is still known), otherwise it is filled from
        ``source.source_id``. The source is **not** closed and no
        exception is raised -- EOF is a normal terminal state.

      Exceptions from ``read()`` propagate unchanged; the stage neither
      closes the source nor converts the error.
    * :meth:`shutdown` -- calls ``source.close()``. Idempotent via the
      source's ``close``; a ``close()`` error is logged and swallowed
      (shutdown is contractually non-raising).
    * :meth:`health_check` -- ``source.is_open() and source.health_check()``.
      Never raises: any internal exception reports ``False``.

    Attributes:
        _source: The wrapped :class:`~visioncore.source.base.FrameSource`.

    Example:
        >>> from visioncore.source.dummy_source import DummyFrameSource
        >>> src = DummyFrameSource(source_id="cam0")
        >>> stage = CaptureStage(src, name="front-cam")
        >>> stage.name
        'front-cam'
        >>> stage.initialize()
        >>> stage.health_check()
        True
        >>> stage.shutdown()
        >>> stage.health_check()
        False
    """

    def __init__(self, source: "FrameSource", *, name: str | None = None) -> None:
        """Initialise a CaptureStage wrapping ``source``.

        Parameters:
            source: The :class:`~visioncore.source.base.FrameSource` to
                ingest frames from. Owned by this stage for lifecycle
                purposes: :meth:`initialize` opens it and :meth:`shutdown`
                closes it.
            name: Stage display name. Defaults to ``"CaptureStage"``.

        Example:
            >>> from visioncore.source.dummy_source import DummyFrameSource
            >>> src = DummyFrameSource(source_id="cam0")
            >>> CaptureStage(src).name
            'CaptureStage'
        """
        super().__init__(name=name)
        self._source: "FrameSource" = source
        logger.debug("CaptureStage created: name=%s source=%r",
                     self._name, source)

    # ------------------------------------------------------------------
    # Lifecycle (PipelineStage contract)
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Open the wrapped source. Idempotent via the source's ``open``.

        On failure, performs a best-effort ``source.close()`` and re-raises
        the original exception unchanged, so the caller sees exactly what
        went wrong and the source is not left half-open.
        """
        try:
            self._source.open()
        except Exception:
            logger.exception(
                "CaptureStage.initialize: source.open failed name=%s; "
                "closing source before re-raising", self._name,
            )
            try:
                self._source.close()
            except Exception:  # noqa: BLE001 -- cleanup must not mask the real error
                logger.exception(
                    "CaptureStage.initialize: cleanup close failed name=%s",
                    self._name,
                )
            raise
        logger.debug("CaptureStage.initialize: name=%s source opened",
                     self._name)

    def process(self, context: "PipelineContext") -> None:
        """Pull one frame from the source and stamp it into ``context``.

        Parameters:
            context: The shared
                :class:`~visioncore.pipeline.context.PipelineContext`.
                Mutated: ``frame``, ``timestamp``, and the
                ``capture.source_id`` / ``capture.eof`` metadata keys.

        Raises:
            Exception: Any exception from ``source.read()`` propagates
                unchanged. EOF (a ``None`` return) is **not** an
                exception -- it is recorded in metadata.
        """
        frame = self._source.read()
        if frame is not None:
            context.frame = frame
            context.timestamp = frame.timestamp
            context.metadata["capture.source_id"] = frame.source_id
            context.metadata["capture.eof"] = False
            logger.debug(
                "CaptureStage.process: name=%s frame_id=%s source_id=%s",
                self._name, frame.frame_id, frame.source_id,
            )
            return
        # EOF / empty read: normal terminal state, not an error.
        context.frame = None
        context.metadata["capture.eof"] = True
        context.metadata.setdefault(
            "capture.source_id", self._source.source_id
        )
        logger.debug("CaptureStage.process: name=%s EOF", self._name)

    def shutdown(self) -> None:
        """Close the wrapped source. Idempotent, never raises.

        Delegates idempotency to the source's ``close``. Any unexpected
        ``close()`` error is logged and swallowed so teardown never
        masks the failure that triggered it.
        """
        try:
            self._source.close()
        except Exception:  # noqa: BLE001 -- shutdown must never raise
            logger.exception(
                "CaptureStage.shutdown: source.close failed name=%s",
                self._name,
            )
        logger.debug("CaptureStage.shutdown: name=%s source closed",
                     self._name)

    def health_check(self) -> bool:
        """Return ``True`` iff the source is open and operationally ready.

        Combines the cheap ``is_open()`` flag with the source's own
        operational probe. Never raises: any internal exception reports
        ``False``. Normal EOF exhaustion does not affect health -- a
        ``loop=False`` source sitting at EOF stays healthy until closed.
        """
        try:
            return bool(self._source.is_open()) and bool(
                self._source.health_check()
            )
        except Exception:  # noqa: BLE001 -- health_check must not raise
            logger.exception(
                "CaptureStage.health_check: internal error name=%s",
                self._name,
            )
            return False

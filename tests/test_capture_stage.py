"""CaptureStage unit tests (Milestone C6).

Functional test suite following project convention: no pytest dependency,
no test classes, each test is a function, and a ``__main__`` runner at
the bottom calls them all and prints a pass/fail summary. A tiny
``raises`` context manager replaces ``pytest.raises`` for exception
assertions. Temporary media files are created with ``tempfile`` (the
pytest ``tmp_path`` equivalent) so the suite runs standalone and under
pytest alike.

Covers the contractually-required areas:

    1. Lifecycle        -- initialize opens the source (idempotently),
                           shutdown closes it (idempotently, never raises)
    2. process()        -- frame / frame_id / timestamp / source_id / pixel
                           propagation into the shared context + metadata
    3. EOF semantics    -- ``capture.eof=True``, ``frame=None``, source_id
                           preserved, no close, no raise; health stays True
                           after normal exhaustion
    4. Exceptions       -- open failure -> cleanup close + original error
                           re-raised; read failure -> original error
                           propagates, source NOT closed by the stage
    5. health_check     -- open+ready probe, exception -> False
    6. Integration      -- real Pipeline lifecycle driving a CaptureStage
                           over a tmp_path FileFrameSource (.npz replay)
"""
from __future__ import annotations

import tempfile
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from visioncore.core.frame import Frame
from visioncore.pipeline import Pipeline, PipelineContext, PipelineStage
from visioncore.pipeline.stages import CaptureStage
from visioncore.source import (
    DummyFrameSource,
    FileFrameSource,
    FrameSourceError,
)


# ==============================================================================
# Test helpers (replace pytest dependencies)
# ==============================================================================

class _Raises:
    """Context manager asserting that a block raises a matching exception.

    Replaces ``pytest.raises``. Usage::

        with raises(ValueError, match="boom"):
            raise ValueError("boom")

    Fails loudly (via ``AssertionError``) if no exception is raised, or if
    the raised exception is not an instance of ``expected``, or (when
    ``match`` is given) if ``match`` is not a substring of ``str(exc)``.
    """

    __slots__ = ("expected", "match", "caught")

    def __init__(self, expected: type[BaseException], match: str | None = None) -> None:
        self.expected: type[BaseException] = expected
        self.match: str | None = match
        self.caught: BaseException | None = None

    def __enter__(self) -> "_Raises":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        if exc_type is None:
            raise AssertionError(
                f"expected {self.expected.__name__} to be raised, "
                f"but no exception was raised"
            )
        if not isinstance(exc_val, BaseException):
            raise AssertionError(
                f"expected {self.expected.__name__}, got non-exception {exc_val!r}"
            )
        if not isinstance(exc_val, self.expected):
            raise AssertionError(
                f"expected {self.expected.__name__}, got "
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
    """Return a ``_Raises`` context manager (see class docstring)."""
    return _Raises(expected, match)


# ==============================================================================
# Test doubles
# ==============================================================================

class _FailOpenSource(DummyFrameSource):
    """DummyFrameSource whose ``open`` always fails (open-error path)."""

    def open(self) -> None:
        raise FrameSourceError("simulated open failure")


class _BrokenHealthSource(DummyFrameSource):
    """DummyFrameSource whose health probe always explodes."""

    def health_check(self) -> bool:
        raise RuntimeError("simulated health probe failure")


def _make_frame(frame_id: int, value: int, *, source_id: str = "cam0",
                timestamp: float | None = None) -> Frame:
    """Build a small deterministic Frame (8x8x3, filled with ``value``)."""
    return Frame(
        frame_id=frame_id,
        timestamp=float(frame_id) * 0.5 if timestamp is None else timestamp,
        source_id=source_id,
        image=np.full((8, 8, 3), value, dtype=np.uint8),
    )


def _write_npz(directory: Path, frames: np.ndarray) -> Path:
    """Write a ``frames`` (N, H, W, 3) uint8 array to ``directory/clip.npz``."""
    path = Path(directory) / "clip.npz"
    np.savez(path, frames=frames)
    return path


# ==============================================================================
# 1. Import surface + construction
# ==============================================================================

def test_capture_stage_is_a_pipeline_stage_with_configurable_name():
    """CaptureStage subclasses PipelineStage; name defaults to class name."""
    assert issubclass(CaptureStage, PipelineStage)
    src = DummyFrameSource(source_id="cam0")
    assert CaptureStage(src).name == "CaptureStage"
    assert CaptureStage(src, name="front-cam").name == "front-cam"


# ==============================================================================
# 2. Lifecycle: initialize / shutdown
# ==============================================================================

def test_initialize_opens_source_and_is_idempotent():
    """initialize calls source.open; a second initialize is a harmless no-op."""
    src = DummyFrameSource(source_id="cam0")
    stage = CaptureStage(src)
    stage.initialize()
    assert src.is_open() is True
    assert src.open_count == 1
    stage.initialize()  # idempotent via the source's idempotent open
    assert src.is_open() is True
    assert src.open_count == 2  # delegated to source.open; state unchanged


def test_shutdown_closes_source_idempotently_and_never_raises():
    """shutdown closes the source; calling it twice is safe."""
    src = DummyFrameSource(source_id="cam0")
    stage = CaptureStage(src)
    stage.initialize()
    stage.shutdown()
    assert src.is_open() is False
    assert src.close_count == 1
    stage.shutdown()  # idempotent
    assert src.close_count == 2


# ==============================================================================
# 3. process(): frame propagation
# ==============================================================================

def test_process_propagates_frame_id_timestamp_source_id_and_pixels():
    """A real frame lands in ctx.frame with identity, timing, provenance, pixels."""
    frames = [
        _make_frame(0, 11, source_id="camA", timestamp=1.25),
        _make_frame(1, 22, source_id="camA", timestamp=2.50),
    ]
    src = DummyFrameSource(frames, source_id="ignored", loop=False)
    stage = CaptureStage(src)
    stage.initialize()
    ctx = PipelineContext.empty(timestamp=99.0)

    stage.process(ctx)
    assert ctx.frame is frames[0]
    assert ctx.frame.frame_id == 0
    assert ctx.timestamp == 1.25  # overwritten from the frame
    assert ctx.metadata["capture.source_id"] == "camA"
    assert ctx.metadata["capture.eof"] is False
    assert np.array_equal(ctx.frame.image, frames[0].image)
    assert int(ctx.frame.image[0, 0, 0]) == 11

    stage.process(ctx)
    assert ctx.frame is frames[1]
    assert ctx.frame.frame_id == 1
    assert ctx.timestamp == 2.50
    assert ctx.metadata["capture.eof"] is False
    assert np.array_equal(ctx.frame.image, frames[1].image)
    assert int(ctx.frame.image[0, 0, 0]) == 22


# ==============================================================================
# 4. process(): EOF semantics
# ==============================================================================

def test_eof_sets_frame_none_and_eof_metadata_and_keeps_source_id():
    """EOF: frame=None, capture.eof=True, source_id preserved, source kept open."""
    src = DummyFrameSource([_make_frame(0, 7, source_id="camA")],
                           source_id="ignored", loop=False)
    stage = CaptureStage(src)
    stage.initialize()
    ctx = PipelineContext.empty()

    stage.process(ctx)  # real frame
    assert ctx.metadata["capture.eof"] is False

    stage.process(ctx)  # EOF
    assert ctx.frame is None
    assert ctx.metadata["capture.eof"] is True
    assert ctx.metadata["capture.source_id"] == "camA"  # preserved from before
    assert src.is_open() is True  # EOF does NOT close the source
    assert stage.health_check() is True  # normal exhaustion stays healthy


def test_eof_before_any_frame_still_records_source_id_from_source():
    """A source that is empty from the start still reports its provenance."""
    src = DummyFrameSource([], source_id="camX", loop=False)
    stage = CaptureStage(src)
    stage.initialize()
    ctx = PipelineContext.empty()

    stage.process(ctx)
    assert ctx.frame is None
    assert ctx.metadata["capture.eof"] is True
    assert ctx.metadata["capture.source_id"] == "camX"


def test_eof_is_not_an_exception_and_never_raises():
    """Repeated reads past EOF keep returning the same benign EOF state."""
    src = DummyFrameSource([_make_frame(0, 1)], source_id="cam0", loop=False)
    stage = CaptureStage(src)
    stage.initialize()
    ctx = PipelineContext.empty()
    stage.process(ctx)
    for _ in range(3):
        stage.process(ctx)  # must not raise
        assert ctx.frame is None
        assert ctx.metadata["capture.eof"] is True


# ==============================================================================
# 5. Exceptions: open / read
# ==============================================================================

def test_open_failure_closes_source_and_reraises_original_exception():
    """A failing source.open triggers a cleanup close and the SAME error propagates."""
    src = _FailOpenSource(source_id="cam0")
    stage = CaptureStage(src)
    with raises(FrameSourceError, match="simulated open failure") as ctx_mgr:
        stage.initialize()
    assert "simulated open failure" in str(ctx_mgr.caught)
    assert src.close_count == 1  # cleanup close ran
    assert src.is_open() is False


def test_read_failure_propagates_and_does_not_close_source():
    """read() errors propagate unchanged; the stage does NOT close the source."""
    boom = FrameSourceError("simulated read failure")
    src = DummyFrameSource(source_id="cam0", raise_on_read=boom)
    stage = CaptureStage(src)
    stage.initialize()
    ctx = PipelineContext.empty()
    with raises(FrameSourceError, match="simulated read failure") as ctx_mgr:
        stage.process(ctx)
    assert ctx_mgr.caught is boom  # the original instance, not a wrap
    assert src.is_open() is True  # stage leaves recovery decisions to the owner


# ==============================================================================
# 6. health_check
# ==============================================================================

def test_health_check_reflects_open_and_ready_state():
    """health_check is True only while open + ready; False once shut down."""
    src = DummyFrameSource(source_id="cam0")
    stage = CaptureStage(src)
    assert stage.health_check() is False  # not open yet
    stage.initialize()
    assert stage.health_check() is True
    stage.shutdown()
    assert stage.health_check() is False


def test_health_check_never_raises_and_reports_false_on_internal_error():
    """An exploding source probe is reported as False, never propagated."""
    src = _BrokenHealthSource(source_id="cam0")
    stage = CaptureStage(src)
    stage.initialize()  # initialize itself must survive (open is fine)
    assert stage.health_check() is False  # exception swallowed -> False


# ==============================================================================
# 7. Integration: real Pipeline + tmp_path FileFrameSource (.npz replay)
# ==============================================================================

def test_file_source_full_pipeline_lifecycle_over_npz(tmp_path=None):
    """Pipeline drives CaptureStage over a real FileFrameSource end to end.

    Verifies: open on pipeline initialize, pixel/frame_id/timestamp/
    source_id propagation per frame, EOF metadata on exhaustion (with
    health staying True), and close on pipeline teardown.
    """
    with tempfile.TemporaryDirectory() as tmp:
        arr = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        arr[0].fill(10)
        arr[1].fill(20)
        path = _write_npz(Path(tmp), arr)

        src = FileFrameSource(path, loop=False)
        stage = CaptureStage(src, name="capture")
        pipe = Pipeline()
        pipe.add_stage(stage)

        ctx0 = PipelineContext.empty()
        with pipe:
            assert src.is_open() is True  # 'with pipe:' opened the source

            # Frame 0
            result = pipe.run(ctx0)
            assert result is ctx0
            f0 = result.frame
            assert f0 is not None
            assert f0.frame_id == 0
            assert f0.source_id == str(path)  # default id = path string
            assert np.array_equal(f0.image, arr[0])
            assert int(f0.image[0, 0, 0]) == 10
            assert result.timestamp == f0.timestamp
            assert isinstance(result.timestamp, float)
            assert result.metadata["capture.source_id"] == str(path)
            assert result.metadata["capture.eof"] is False

            # Frame 1
            ctx1 = PipelineContext.empty()
            pipe.run(ctx1)
            f1 = ctx1.frame
            assert f1 is not None
            assert f1.frame_id == 1
            assert np.array_equal(f1.image, arr[1])
            assert int(f1.image[0, 0, 0]) == 20
            assert f1.timestamp > f0.timestamp  # strictly increasing clock

            # EOF
            ctx2 = PipelineContext.empty()
            pipe.run(ctx2)
            assert ctx2.frame is None
            assert ctx2.metadata["capture.eof"] is True
            assert ctx2.metadata["capture.source_id"] == str(path)
            assert stage.health_check() is True  # exhaustion != unhealthy
            assert src.is_open() is True  # still open; EOF is not an error

        # Teardown: pipeline context manager shut the stage down.
        assert src.is_open() is False
        assert stage.health_check() is False


def test_capture_stage_processes_every_pipeline_run():
    """Each pipeline run pulls exactly one frame (DummyFrameSource, loop=True)."""
    src = DummyFrameSource([_make_frame(0, 5, source_id="cam0")], loop=True)
    stage = CaptureStage(src)
    pipe = Pipeline()
    pipe.add_stage(stage)
    with pipe:
        for i in range(3):
            ctx = PipelineContext.empty()
            pipe.run(ctx)
            assert ctx.frame is not None
            assert ctx.frame.frame_id == 0  # looping replays the same frame
            assert ctx.metadata["capture.eof"] is False
    assert src.read_count == 3


# ==============================================================================
# Runner -- collects every test_* function and runs them.
# ==============================================================================

def _collect_tests() -> list[tuple[str, Any]]:
    """Return [(name, func)] for every test_ function defined in this module."""
    g = globals()
    return sorted(
        (name, g[name]) for name in g
        if name.startswith("test_") and callable(g[name])
    )


if __name__ == "__main__":
    tests = _collect_tests()
    print(f"Running {len(tests)} CaptureStage tests...\n")
    passed = 0
    failed = 0
    failures: list[tuple[str, str]] = []
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001 -- runner catches all
            failed += 1
            tb = traceback.format_exc()
            failures.append((name, tb))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'=' * 60}")
    print(f"Result: {passed} passed, {failed} failed, {len(tests)} total")
    if failed:
        print(f"\n{'=' * 60}\nFailure details:\n")
        for name, tb in failures:
            print(f"---- {name} ----")
            print(tb)
        raise SystemExit(1)
    print("All CaptureStage tests passed.")

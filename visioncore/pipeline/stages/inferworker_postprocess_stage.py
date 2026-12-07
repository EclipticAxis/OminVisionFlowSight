"""InferWorker-specific shared postprocess stage (seam alignment).

Hosts :class:`InferWorkerSharedPostprocessStage`, an InferWorker-specific
pipeline stage inserted between
:class:`~visioncore.pipeline.stages.tracker_stage.TrackerStage` and
:class:`~visioncore.pipeline.stages.target_stage.TargetStage` so the
TargetManager consumes the **tracked subset** of the final post-processed
detections -- the same seam the Legacy run()-tail bypass uses.

The stage was moved here from :mod:`visioncore.pipeline.adapters` (PR review
Stage relocation cleanup): it is a concrete stage, not a backend adapter, so
it lives in the ``stages`` package alongside the other stage
implementations. Class name and behaviour are unchanged (frame context,
``last_final_dicts`` rebinding, ``last_error`` exception-origin tagging,
``detections_to_tracks`` conversion).

To avoid a runtime circular import with :mod:`visioncore.pipeline.adapters`
(the adapters wrap the same InferWorker backends), the tracker-adapter and
context types are imported under ``TYPE_CHECKING`` only.
"""

from __future__ import annotations

import logging
import inspect
from typing import TYPE_CHECKING, Any

from visioncore.pipeline.base import PipelineStage
from visioncore.target_manager.converters import detections_to_tracks

if TYPE_CHECKING:
    from visioncore.pipeline.adapters import InferWorkerTrackerAdapter
    from visioncore.pipeline.context import PipelineContext


__all__ = [
    "InferWorkerSharedPostprocessStage",
]


logger = logging.getLogger(__name__)


def _invoke_postprocess(
    func, /, *args, arrival_ts=None, source_ts=None,
    source_frame_id=None, source_id=None, **kwargs,
):
    """Call the worker's shared postprocess with CoreFrame context kwargs.

    Tolerates legacy-signature stand-ins (tests replace the method on the
    worker instance without the keyword-only ``arrival_ts`` / ``source_id``).
    ``inspect.signature`` selects the compatible call up front. The function
    is invoked exactly once; no TypeError-based retry can mask internal
    failures or repeat side effects.
    """
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        parameters = ()
    accepts = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or parameter.name in {
            "arrival_ts", "source_ts", "source_frame_id", "source_id",
        }
        for parameter in parameters
    )
    if accepts:
        return func(
            *args,
            arrival_ts=arrival_ts,
            source_ts=source_ts,
            source_frame_id=source_frame_id,
            source_id=source_id,
            **kwargs,
        )
    return func(*args, **kwargs)


class InferWorkerSharedPostprocessStage(PipelineStage):
    """Runs ``InferWorker._postprocess_slot_detections`` **inside** the Pipeline.

    Inserted between :class:`TrackerStage` and :class:`TargetStage` so the
    per-slot Pipeline order becomes::

        Detector -> Tracker -> shared postprocess -> Target -> Event

    This aligns the Pipeline seam with the Legacy path: the TargetManager
    sees the **tracked subset** of the final post-processed detections
    (person and rectangle tracks), exactly as the Legacy run()-tail bypass
    does. Before this stage existed, TargetStage consumed the raw
    TrackerStage output and postprocess-added rectangle tracks never
    reached the TargetManager in Pipeline mode. Hand-gesture dicts have no
    ``track_id`` and intentionally remain GUI-only.

    Data flow per run:

    * reads the tracked detection dicts from
      :attr:`InferWorkerTrackerAdapter.last_tracked_dicts` (the exact
      dicts the Legacy inline path feeds into the shared postprocess);
    * calls the **same** ``InferWorker._postprocess_slot_detections``
      implementation the Legacy hit-frame path uses (``mode="pipeline"``
      only affects health-log wording);
    * stores the final dicts on :attr:`last_final_dicts` so
      ``InferWorker._run_pipeline_mode`` can return / emit them;
    * replaces ``context.tracks`` with core Tracks built by
      :func:`~visioncore.target_manager.converters.detections_to_tracks`
      -- the **same** converter the Legacy bypass uses -- so TargetStage
      performs a ``TargetManager.update_targets`` call with inputs
      identical to the Legacy bypass (single write per frame).

    Exception contract:

    * An exception from ``_postprocess_slot_detections`` is recorded on
      :attr:`last_error` and re-raised unchanged. ``Pipeline.run``
      propagates it, and ``InferWorker._run_pipeline_mode`` re-raises it
      to the ``run()`` per-slot firewall **without** evicting the
      runtime -- identical to the pre-stage behaviour where the
      postprocess ran after ``pipeline.run``.
    * Exceptions from any other stage never touch :attr:`last_error`,
      so the caller's "warning + [] + evict runtime" contract for
      Detector/Tracker/Target/Event failures is preserved.
    """

    __slots__ = (
        "_worker", "_slot_id", "_trk_adapter",
        "_frame_id", "_submitted_ts", "_infer_frame", "_original_frame",
        "_arrival_ts", "_source_ts", "_source_frame_id", "_source_id",
        "last_final_dicts", "last_error",
    )

    def __init__(
        self,
        worker: Any,
        slot_id: int,
        trk_adapter: "InferWorkerTrackerAdapter",
        name: str | None = None,
    ) -> None:
        super().__init__(name=name if name is not None else "shared_postprocess")
        self._worker = worker
        self._slot_id = slot_id
        self._trk_adapter = trk_adapter
        self._frame_id: int = 0
        self._submitted_ts: float = 0.0
        self._infer_frame: Any = None
        self._original_frame: Any = None
        # CoreFrame 入口语义：到达时刻（latency 基准）与源身份。
        # None 保持旧行为：用 submitted_ts 算 latency、不打 source_id 键。
        self._arrival_ts: float | None = None
        self._source_ts: float | None = None
        self._source_frame_id: int | None = None
        self._source_id: str | None = None
        self.last_final_dicts: list[dict] = []
        self.last_error: BaseException | None = None

    # ------------------------------------------------------------------
    # Per-frame wiring (driven by InferWorker._run_pipeline_mode)
    # ------------------------------------------------------------------

    def set_frame_context(
        self,
        *,
        frame_id: int,
        submitted_ts: float,
        infer_frame: Any,
        original_frame: Any,
        arrival_ts: float | None = None,
        source_ts: float | None = None,
        source_frame_id: int | None = None,
        source_id: str | None = None,
    ) -> None:
        """Set the current frame's identifiers and images before a run.

        ``arrival_ts`` (frame arrival on the ``time.monotonic`` domain) is
        the latency baseline; ``None`` keeps the legacy behaviour of using
        ``submitted_ts``. ``source_id`` is the CoreFrame source identity;
        ``source_ts`` and ``source_frame_id`` are source metadata only and
        never enter TargetManager lifecycle or inference scheduling. ``None``
        keeps the legacy schema (no ``source_id`` key on detections).
        """
        self._frame_id = frame_id
        self._submitted_ts = submitted_ts
        self._infer_frame = infer_frame
        self._original_frame = original_frame
        self._arrival_ts = arrival_ts
        self._source_ts = source_ts
        self._source_frame_id = source_frame_id
        self._source_id = source_id

    def reset_frame_state(self) -> None:
        """Clear per-frame outputs / error marker (runtime reuse contract)."""
        self.last_final_dicts = []
        self.last_error = None
        self._arrival_ts = None
        self._source_ts = None
        self._source_frame_id = None
        self._source_id = None

    # ------------------------------------------------------------------
    # PipelineStage lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        logger.debug(
            "InferWorkerSharedPostprocessStage.initialize slot=%d (no-op, worker already init)",
            self._slot_id,
        )

    def process(self, context: "PipelineContext") -> None:
        """Run the shared postprocess chain; feed final dicts to TargetStage.

        The tracked dicts come from the tracker adapter (same objects the
        Legacy path postprocesses). The final dicts replace
        ``context.tracks`` as core Tracks via ``detections_to_tracks`` --
        entries without ``track_id`` are skipped by that converter, which
        matches the Legacy bypass semantics exactly.
        """
        tracked: list[dict] = self._trk_adapter.last_tracked_dicts
        try:
            final: list[dict] = _invoke_postprocess(
                self._worker._postprocess_slot_detections,
                self._slot_id,
                self._frame_id,
                self._submitted_ts,
                tracked,
                self._infer_frame,
                self._original_frame,
                mode="pipeline",
                arrival_ts=self._arrival_ts,
                source_ts=self._source_ts,
                source_frame_id=self._source_frame_id,
                source_id=self._source_id,
            )
        except Exception as exc:
            # Mark the failure origin: _run_pipeline_mode re-raises it
            # unchanged to the run() per-slot firewall (runtime retained),
            # distinct from the "warning + [] + evict" contract of the
            # Detector/Tracker/Target/Event stages.
            self.last_error = exc
            raise
        self.last_final_dicts = final
        context.tracks.clear()
        context.tracks.extend(detections_to_tracks(final))

    def shutdown(self) -> None:
        logger.debug(
            "InferWorkerSharedPostprocessStage.shutdown slot=%d (no-op)",
            self._slot_id,
        )

    def health_check(self) -> bool:
        return self._worker is not None

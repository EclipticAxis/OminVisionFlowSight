# VisionCore 编排性能回归调查与重复测量契约

> **版本**：0.1.0（2026-12-08）
> **范围**：`benchmark/benchmark_visioncore_cutover.py`、`benchmark/check_visioncore_cutover.py`、重复 A/B 与分阶段耗时测试、性能验收 CI
> **状态**：本地 `codex/visioncore-performance-regression` 分支验证完成；未合入 main；默认仍为 Legacy

---

## 1. 目标与背景

此前 60 帧编排 gate 出现 FPS/p95 回归，但单次短测量同时存在轮询量化、
Windows 时钟分辨率、模型/健康回退和 run 间波动。该阶段的目标不是证明
Pipeline 没有开销，而是把**真实算法成本、Pipeline 编排成本和测量噪声**分开，
并用可重复的统计证据决定是否还需要生产优化。

## 2. 测量架构

### 2.1 分阶段耗时

基准在进程内临时包装并在 finally 恢复：

- Pipeline Stage：`detect`、`track`、`shared_postprocess`、`targets`、`events`；
- 共享 Worker 方法：`_run_inference`、`_postprocess_slot_detections`、
  `_denoise_frame`；
- Tracker：`update`、`update_appearance`（扩展对象不允许包装时跳过探针）。

输出 `profiling.stage_latency_s` 与 `profiling.worker_latency_s`，含 count、
mean/p50/p95/p99/min/max。包装只用于测量，不改变 Stage 顺序、异常或后端。

### 2.2 事件驱动与高精度墙钟

- `detection_ready` 显式唤醒 Qt 事件循环，禁止 2ms 轮询量化帧时延；
- 帧时延与 wall time 使用 `perf_counter`，deadline 使用 `monotonic`；
- `measurement.timing` 显式记录时钟与 `wait_strategy=qt_event_loop`。

### 2.3 重复统计

`--repeat N` 运行 N 次独立 Legacy/Pipeline A/B，强制 compact。每次结果都
保留在 `repetitions`，`aggregate` 提供 FPS/p50/p95/p99 中位数和最大内存增长率。

判定分两层：

1. **每次必须通过**：schema、clean/revision、几何一致、帧记账、零回退、
   样本量、最短时长、内存预算；
2. **性能按中位数**：FPS/p95 使用 `aggregate.*_median`，单次离群仍完整保留
   在 `repetition_verdicts`，不得删除。

## 3. 初步诊断（非签收）

在修正前的开发工作区执行 3 次、每次 4 slot × 60 帧：

- FPS 中位数：Legacy 600.99，Pipeline 587.49，下降约 2.2%；
- p95 中位数：Legacy 2.40ms，Pipeline 2.60ms，增幅约 8.3%；
- 共享后处理 p50：Legacy 0.415ms，Pipeline 0.414–0.428ms；
- `detect`、`track`、`targets`、`events` 均为微秒到几十微秒级。

这说明**主要可见成本仍在共享后处理，且两路基本相同；没有证据支持此前
“稳定、大幅 Pipeline 性能退化”的结论**。但单次 p95 仍有离群，因此初步结果
只用于定位，不用于发布签收。最终结论必须在干净被测提交上执行至少 5 次。

## 4. 健康回退与解释边界

默认编排输入将 YOLO 主推理桩化为无人，矩形检测为真实实现，因此日志会出现
`person_conf=0` 健康回退。该状态可能改变去噪/重检测配置，不能删除或忽略；
报告应保留日志，解释数据时必须注明。真实模型与真人画面验收不得用该编排
结果替代。

## 5. CI 与维护

`.github/workflows/visioncore-cutover.yml` 在真实 PR 头执行 3 次独立 A/B，
随后执行 gate 并上传 artifact。修改统计口径、聚合方式或探针时，必须同步：

- `tests/test_visioncore_cutover_benchmark.py`；
- `tests/test_visioncore_cutover_gate.py`；
- 本文档与 `PROJECT_BIBLE.md`。

最终 5 次结果、是否还需要生产优化，以及提交号将在下一阶段记录。

## 6. 已实施的低风险优化

`Pipeline.run` 原先即使未启用 DEBUG，也会在每个 Stage 后调用
`context.summary()` 组装日志参数。现改为仅 DEBUG 开启时计算摘要和对象
表示；`tests/test_pipeline.py` 新增“默认级别零 summary 调用”契约。该改动
减少无效日志开销，但不改变 Stage 顺序、异常或输出，且不能单独作为性能
问题已解决的证据。

## 7. 最终 5 次干净提交验收

在被测提交 `7d21049` 的干净工作区执行 5 次独立 A/B，每次 4 slot × 60 帧：

- **gate 通过**：schema、逐次功能/provenance/内存/样本检查、FPS/p95 中位数
  全部通过，`expected_revision=7d21049`；
- FPS 中位数：Legacy 597.95，Pipeline 581.75，下降约 **2.71%**；
- p95 中位数：Legacy 2.470ms，Pipeline 2.495ms，增幅约 **1.00%**；
- 最大 RSS 增长率：Legacy 约 0.075%，Pipeline 约 0.020%；
- 共享后处理 p50：Legacy 0.418ms，Pipeline 0.408ms；`detect/track/targets/events`
  仍为微秒到几十微秒级。

因此当前证据支持“Pipeline 有小幅适配开销，但处于既定预算内”，不再支持
“稳定、大幅编排回归”。剩余 dict↔core 转换成本应在后续 InferWorker 所有权
迁移中继续收敛，而不是在本阶段为追求数字做高风险重写。

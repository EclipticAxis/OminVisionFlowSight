# VisionCore 生产验收：真实语义、多路并发与性能门槛

> **版本**：0.1.0（2026-12-08）
> **范围**：真实摄像头 E2E、Legacy/Pipeline 性能与内存 A/B、自动验收门槛及对应测试/结果
> **状态**：本地 `codex/visioncore-acceptance-gates` 分支实施中；未合入 main；默认仍为 Legacy

---

## 1. 目标与背景

PR #39 已提供可逆灰度、性能工具和单摄像头真实链路。本阶段解决发布签收
仍缺的证据：真实目标语义、多摄像头并发、内存趋势，以及机器可判定的通过/
失败门槛。**短跑成功不等于长稳，单路成功不等于多路，真实帧到达不等于
真实目标识别。**

本阶段不直接翻转默认模式，不退役 Legacy，不进行 InferWorker 所有权迁移。

## 2. 验收分层

| 层级 | 必须证明 | 当前起点 |
|---|---|---|
| A0 离线回归 | 全套件、基准、变异与并发单元测试全绿 | PR #39 后 1896 passed / 2 skipped |
| A1 真实链路 | 单摄像头、真实模型、MainWindow、录像与 Pipeline 零回退 | 已有 2 项硬件 E2E |
| A2 真实语义 | required label、bbox 合法、稳定 track_id、Target/Cell 一致 | 待签收 |
| A3 多路并发 | 至少 2 路，最终 4 路；逐 slot 帧/检测/显示/生命周期与异常隔离 | 待硬件与执行 |
| A4 预发布门槛 | 一致性、零意外回退、FPS/p95/内存预算、长时 soak | 工具建设后验收 |

`VDP_E2E_REQUIRE_DETECTION=0` 只允许验证 A1 的真实帧/推理链，报告必须写
`semantic_verified=False`；即使碰巧检出目标，也只写入 `semantic_observed`，
不得计入 A2 签收。

## 3. 自动门槛契约

| 编号 | 契约 | 默认建议预算 |
|---|---|---|
| G1 | Legacy/Pipeline 几何与检测数量一致 | `comparison.consistent=true` |
| G2 | Pipeline 不得静默回退后冒充通过 | `pipeline_fallback_count=0` |
| G3 | FPS 相对 Legacy 回归上限 | 5%，可用 CLI 覆盖 |
| G4 | p95 帧时延相对 Legacy 回归上限 | 10%，可用 CLI 覆盖 |
| G5 | 每模式 warmup 后 start→end RSS 增长上限 | 10%，`--require-memory` 时强制；Windows 无 psutil 时为未测量 |
| G6 | 预发布必须显式声明最短测量时长 | `--min-duration`；短跑只作开发冒烟 |
| G7 | 内存数据必须标注测量范围 | 同进程 RSS 趋势不等于泄漏证明 |
| G8 | 多 slot hit/skip 按实际 frame_id 独立相位 | 禁止全局推算 |
| G9 | 入库仅 compact 聚合摘要 | 全量快照走本地或 CI artifact |
| G10 | 缺证据时失败或明确未签收 | `--require-memory` 缺数据失败；不得把 unknown 当 clean |

G3–G5 是本阶段工具默认建议，不是未经评审的性能承诺；发布负责人可通过
显式参数调整并保留在结果 JSON 中。

## 4. 真实硬件配置

- `VDP_E2E_CAMERA=1`：显式启用真实硬件测试；
- `VDP_E2E_DEVICE`：单设备名；
- `VDP_E2E_DEVICES`：逗号分隔多设备，依次映射 slot 0..3；
- `VDP_E2E_MODEL`：真实模型路径；
- `VDP_E2E_REQUIRED_LABEL`：语义目标标签，默认 `person`；
- `VDP_E2E_REQUIRE_DETECTION=0`：只验证链路，明确不签收语义；
- `VDP_E2E_TIMEOUT_S`：模型/硬件有界等待上限。

语义验收要求合法 bbox、至少一个 track_id、同一 track_id 多帧出现，以及
TargetManager/CameraCell 数据一致。多路验收逐 slot 检查真实帧、QImage、
`detection_ready` slot_id、Pipeline 零回退与线程/录像资源清理。

## 5. 工具与维护指南

性能/内存报告继续使用 `benchmark/benchmark_visioncore_cutover.py`，自动门槛
由 `benchmark/check_visioncore_cutover.py` 独立判定。典型预发布命令：

```powershell
venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py `
  --compact --duration 7200 --slots 4 --stride 2 `
  --output benchmark/results/cutover/visioncore_pre_release_soak.json

venv\Scripts\python.exe benchmark\check_visioncore_cutover.py `
  benchmark/results/cutover/visioncore_pre_release_soak.json `
  --require-memory --min-duration 7200
```

开发冒烟必须缩短时长并降低 `--min-duration` 预期；不得把冒烟结果写入
“预发布已通过”。修改指标口径、默认值或 JSON schema 时，必须同步 gate
测试、本文档和 `PROJECT_BIBLE.md`。

## 6. 当前证据与未签收项

- 基线：`1896 passed, 2 skipped in 41.20s`。
- 已有单摄像头链路证据来自 PR #39；本阶段重新执行后另记。
- 当前只枚举到 `ASUS FHD webcam`，缺少第二块摄像头时 A3 不得签收。
- 未放置明确人形目标时 A2 不得签收；不得沿用 `REQUIRE_DETECTION=0` 冒充。
- 10 秒/短时长结果只用于工具验证，A4 预发布仍需约定时长与内存趋势。

最终测试命令、硬件结果、gate JSON 与提交号将在本地留痕后追加。

## 7. 阶段执行记录

- 离线工具：benchmark/gate 联合 **43 passed**；语义辅助函数另有 4 项离线测试。
- A2 单摄像头真实语义：默认 `VDP_E2E_REQUIRED_LABEL=person`，
  **2 passed, 1 skipped in 20.67s**；双模式均满足合法 bbox、稳定 track、
  Target/Cell 一致。多路用例因当前仅一块摄像头而明确跳过，A3 未签收。
- 真实 `yolo26n` 30 帧 gate：通过（8 项检查全过）；Legacy/Pipeline 均约
  76.92 FPS，p95 分别约 14.86ms/16.34ms，warmup 后内存增量约 0.05MB/0MB。
  这是短样本证据，不是长稳签收。
- 编排 60 帧 gate：未通过，Legacy 384 FPS、Pipeline 349.34 FPS，且 Pipeline
  p95 超出 10% 预算；结果保留在 `20261208_visioncore_cutover_orchestration_verdict.json`，
  后续需调查而非放宽门槛。
- 10 秒编排 soak gate：通过（含 `--require-memory --min-duration 10`）；
  Legacy/Pipeline 内存增量约 0.93MB/1.20MB，一致性及零回退通过。
  长时 A4 仍未签收。
- 阶段全套件：`1913 passed, 2 skipped in 40.24s`。

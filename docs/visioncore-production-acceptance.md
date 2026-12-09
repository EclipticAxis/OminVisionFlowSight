# VisionCore 生产验收：真实语义、多路并发与性能门槛

> **版本**：0.4.0（2026-12-09）
> **范围**：真实摄像头 E2E、Legacy/Pipeline 性能与内存 A/B、自动验收门槛、cutover CI 及对应测试/结果
> **状态**：0.4.0 已合入 main（PR #44 → `d783059`）；0.3.x 已合入 main（PR #42 → `91b866b`）；0.2.x 已合入 main（PR #40 → `c5a9635`）；默认仍为 Legacy；A3/A4 与严格性能复测未完成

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
| A2 真实语义 | required label、bbox 合法、稳定 track_id、Target/Cell 一致 | 单路已通过，修正后复验 |
| A3 多路并发 | 至少 2 路，最终 4 路；逐 slot 帧/检测/显示/生命周期与异常隔离 | 待硬件与执行 |
| A4 预发布门槛 | 一致性、零意外回退、FPS/p95/内存预算、长时 soak | 工具建设后验收 |

`VDP_E2E_REQUIRE_DETECTION=0` 只允许验证 A1 的真实帧/推理链，报告必须写
`semantic_verified=False`。`semantic_observed` 只表示放宽观测（至少一帧真实
检出且框/track 合法）；`semantic_pass` 表示严格判据；最终 `semantic_verified`
还必须显式启用强制验收。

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
| G11 | 证据必须归因到被测代码提交 | 默认 `require_clean_git=true`，支持 `--expected-revision`；dirty/unknown/不匹配不得签收 |
| G12 | p95 必须有最低样本量 | 默认 `min_latency_samples=30`，短样本只能作冒烟 |
| G13 | 稳定 track 只能来自真实检出 | 排除 `predicted_only`，记录 `predicted_excluded_count` |
| G14 | 可选绝对 FPS 下限，防止相对回归掩盖双模式都很慢 | `--min-fps` 显式启用；Legacy/Pipeline 逐次与聚合口径均须达标 |
| G15 | 真实模型内容身份独立于 git clean 签收 | 报告记录模型 path/size/SHA-256；`--expected-model-sha256` 启用后逐次与聚合均校验 |

G3–G5 是本阶段工具默认建议，不是未经评审的性能承诺；发布负责人可通过
显式参数调整并保留在结果 JSON 中。

G14 默认不启用，保持既有报告与调用方兼容。启用后，单次报告的两种模式
都必须达到下限；重复报告除逐次检查外，还检查 `aggregate.modes.*.fps_median`，
单次失败不能被中位数吸收。负数、NaN、inf 配置在 CLI 以退出码 2 拒绝，缺失或
非有限 FPS 证据不得判通过。`--min-fps 15` 对应项目当前“推理 + 显示 ≥15fps”
目标，但只对明确的真实工作负载有签收意义；编排 stub 的高 FPS 不得替代真实
模型、GUI 与摄像头组合验收。

G11 的 clean 只覆盖已跟踪代码，不能证明未跟踪模型权重的身份。使用
`--real-model` 时，benchmark 在模型加载前流式计算 SHA-256，并在成功测量后
复核文件未变化；报告写入 `model_provenance={path,size_bytes,sha256}`，而
orchestration 明确为 null。`--expected-model-sha256` 默认不启用以保持历史
报告兼容；真实模型 A4 必须显式传入预期哈希，缺失字段、orchestration scope、
单次/聚合哈希不符均失败。历史无模型哈希的报告不得用于该严格签收。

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
纯 `predicted_only=True` 的预测帧不得计入“多帧被看到”，报告记录剔除数量。
双模式另有无条件 required label 检出状态一致性断言，偶发非 required 标签
不参与对拍。

## 5. 工具与维护指南

性能/内存报告继续使用 `benchmark/benchmark_visioncore_cutover.py`，自动门槛
由 `benchmark/check_visioncore_cutover.py` 独立判定。典型预发布命令：

```powershell
$releaseSha = git rev-parse HEAD

venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py `
  --compact --duration 7200 --slots 4 --stride 2 `
  --output benchmark/results/cutover/visioncore_pre_release_soak.json

venv\Scripts\python.exe benchmark\check_visioncore_cutover.py `
  benchmark/results/cutover/visioncore_pre_release_soak.json `
  --require-memory --min-duration 7200 --min-fps 15 `
  --expected-revision $releaseSha
```

开发冒烟必须缩短时长并降低 `--min-duration` 预期；不得把冒烟结果写入
“预发布已通过”。修改指标口径、默认值或 JSON schema 时，必须同步 gate
测试、本文档和 `PROJECT_BIBLE.md`。

上述命令默认测量编排长稳。真实模型发布验收必须另跑显式
`--real-model <模型路径>` 的组合，并核对报告 `measurement.scope=model_inference`；
真实摄像头语义仍由 A2/A3 E2E 签收，三类证据不得互相替代。

真实模型组合的 provenance 按以下方式固定（示例）：

```powershell
$modelPath = 'models/yolo26n.pt'
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
  throw "真实模型文件不存在：$modelPath"
}
$modelSha = (Get-FileHash -Algorithm SHA256 $modelPath).Hash.ToLower()

# benchmark 命令显式追加：
#   --real-model $modelPath
# 对应 gate 命令显式追加：
#   --expected-model-sha256 $modelSha
```

`requirements-dev.txt` 声明 `psutil>=5.9`，仅用于开发验收；Windows 缺少该
依赖时内存为未测量，`--require-memory` 会失败。Linux 页大小取 `SC_PAGE_SIZE`，
`ru_maxrss` 因不是当前 RSS 而直接标记未测量。

CI `.github/workflows/visioncore-cutover.yml` 在干净 PR 头运行 benchmark，再以
PR 头 SHA 执行 gate 并上传 artifact。入库历史证据则记录“被测代码 commit”；
证据文件的后续存储 commit 不要求等于被测 commit，以避免证据包含自身 SHA 的
递归矛盾。Legacy 先跑、Pipeline 后跑且同进程，内存只比较各模式 warmup 后
start→end，不做绝对 RSS 高低比较。

逐帧等待使用 Qt 事件循环并由 `detection_ready` 显式唤醒，不再以 2ms 轮询
量化帧时延；`measurement.timing.wait_strategy=qt_event_loop` 记录该口径。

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
- 真实 `yolo26n` 30 帧 gate：通过；现存 JSON 的 Legacy/Pipeline FPS 为
  50.59/54.84，p95 为 22.27ms/22.10ms，warmup 后内存增量约 0.05MB/0MB。
  这是短样本证据，不是长稳签收。0.3.0 按现存
  `20261208_visioncore_acceptance_yolo26n_30f_memory.json` 校正此前文字中的
  76.92 FPS 与 14.86/16.34ms，不修改历史测量文件。
- 编排 60 帧 gate：未通过，Legacy 384 FPS、Pipeline 349.34 FPS，且 Pipeline
  p95 超出 10% 预算；结果保留在 `20261208_visioncore_cutover_orchestration_verdict.json`，
  后续需调查而非放宽门槛。
- 10 秒编排 soak gate：通过（含 `--require-memory --min-duration 10`）；
  Legacy/Pipeline 内存增量约 0.93MB/1.20MB，一致性及零回退通过。
  长时 A4 仍未签收。
- 阶段全套件：`1913 passed, 2 skipped in 40.24s`。

## 8. PR #40 审查修正

- 旧的 `20261208_visioncore_cutover_*.json` 全部保留、不再覆盖；新证据使用
  `20261208_visioncore_acceptance_*_memory.json` 文件名，并附独立 verdict。
  新旧并存，文档只以新证据作为当前签收口径。
- 新 gate 默认要求 `schema_version=1.3`、干净且可归因的被测代码提交、至少
  30 个 p95 样本；支持 `--expected-revision`、`--require-clean-git` 与
  `--min-latency-samples`。dirty/unknown/revision mismatch 均不得签收。
- A2 修正后真实复跑：**2 passed, 1 skipped in 18.17s**。required label
  跨模式断言无条件执行，预测帧不再计入稳定 track。
- 审查修正后全套件：`1918 passed, 2 skipped in 39.90s`。
- 新证据均在被测提交 `d94622b` 的干净工作区生成，`git.dirty=false`，
  verdict 的 `expected_revision=d94622b` 全部匹配；证据存储 commit 不参与测量。
- 编排新证据：未通过，Legacy/Pipeline FPS 为 357.14/333.80（FPS 回归超 5%），
  p95 为 4.70/5.14ms，内存增量 0.09/0.07MB；失败 verdict 保留。
- 10 秒 soak 新证据：通过；内存增量 0.76/0.57MB，满足 clean/revision、
  一致性、零回退、FPS/p95、内存与最短时长检查。
- 真实模型 30 帧新证据：通过；5 帧新证据因 `latency_sample_count < 30`
  被正确判为证据不足，不再以短样本 p95 冒充签收。
- CI `benchmark-and-gate` 已在真实 PR 头通过：checkout 使用 PR 头 SHA，安装
  最小 Qt 系统库与 benchmark 依赖，事件驱动时延测量、内存检查及
  `expected_revision` 均通过。证据以 CI artifact 与上述本地历史证据并存。

## 9. 预发布加固（0.3.0，PR #42）

- cutover workflow 的 `pull_request.paths` 与 `push.paths` 均加入
  `ai/inference.py`，避免 Legacy/Pipeline 共享推理与后处理改动绕过性能门禁；
  新增结构化 workflow 契约测试。CI 在重型依赖前实际执行轻量 pytest/PyYAML
  守护测试，并显式使用 `--min-fps 15` 绝对兜底；CI 仍固定为 2 slot、10%/20%
  宽预算冒烟，不得覆盖预发布 5%/10% 默认严格预算，也不把该兜底解释为真实
  模型性能证明。
- 新增 G14 `--min-fps`，只补绝对能力下限，不改变 G3 相对回归门槛，也不
  放宽任何既有预算。
- 使用上述真实模型 30 帧报告补验 `--min-fps 15`：12 项检查全过，Legacy/
  Pipeline FPS 为 50.59/54.84；派生 verdict 留存为
  `20261208_visioncore_acceptance_yolo26n_30f_memory_minfps15_verdict.json`。
  该校验只证明新 gate 可复核既有证据，不把短跑升级为 A4 签收。
- 同步校正本文与接管准备文档中和现存 JSON 不一致的历史数字；后续报告继续
  使用唯一文件名，文档引用必须能在对应 verdict 中复核。
- 在 main `465492823346258a4837e0a5464fbb6f1fcaddcb` 的干净已跟踪工作区
  执行 5 次独立 4 slot × 60 帧编排 A/B：Legacy/Pipeline FPS 中位数为
  497.19/459.27（回退约 7.63%），p95 为 3.208/3.649ms（增加约 13.73%），
  严格 verdict 未通过。证据保存在
  `benchmark/results/cutover/20261208_pre_release_strict_4654928.json` 及对应
  `_verdict.json`；这是编排 stub 结果，只用于定位 Pipeline 额外开销。
- 因上述严格基线未通过，本轮不得宣称 A4 已签收，也不得翻转默认模式；
  后续必须在性能修正后的发布提交上重跑，不得复用该失败 verdict 或降低预算。
- C1/C3 最小等价性优化后，开发工作区 5 次 4 slot × 600 帧复测的逐次与聚合
  **非 provenance 检查全部通过**：FPS 中位数 502.96/503.22，p95 为
  2.842/2.952ms，并同时满足 `--min-duration 1 --min-fps 15`。但总 verdict
  仍因 `git.dirty=true` 正确失败；这只是开发性能证据，正式发布提交必须重跑。
  详见 [性能回归调查](visioncore-performance-regression.md) §10。
- 本轮全套件：**1967 passed, 2 skipped**。A3 仍缺第二/第四块真实摄像头，
  A4 清洁复测未通过且仍缺长时 soak，默认继续 Legacy。
- 随后在清洁功能提交 `4a7967b` 重跑严格 600 帧门禁：provenance 与聚合检查
  通过（FPS 418.03/397.83、p95 3.875/4.182ms），但 5 次中 2 次 FPS/p95 失败，
  总 verdict 仍为 FAIL；证据见 `20261208_clean_strict_4a7967b*.json`。
  因此 A4 严格性能与长稳均未签收，不得用“聚合通过”替代 R1 每次全过。

## 10. PR #42 审查修正（0.3.2）

| 审查点 | 修正契约 |
|---|---|
| CI 未执行守护 pytest、未传绝对 FPS 下限 | workflow 在重型依赖前安装 pytest/PyYAML 并运行 workflow+gate 测试；gate 显式 `--min-fps 15` |
| 签名失败被永久缓存 | 失败仅本次旧调用回退且不写缓存；后续重算，恢复后自愈，成功决策才缓存（见 CaptureStage 1.3.1） |
| 单次/聚合数值类型口径不一致 | 统一只接受有限 int/float 且排除 bool；字符串、NaN、inf、缺失均 fail-closed，不再经 `float()`/`int()` 洗白 |
| clean 不覆盖未跟踪模型 | 新增 G15 模型 SHA-256、运行前后一致性复核及 `--expected-model-sha256`；严格真实模型验收不得只依赖 git clean |
| C4 文档与 import 时机 | PROJECT_BIBLE 补列 C4；注明 `visioncore/__init__.py` 已 eager 导出 CoreFrame、`frame_context` 已初始化 pipeline，模块级提升不新增第三方/GUI 加载 |

本轮仍不翻转默认值，不把 CI 冒烟、历史真实模型短跑或缺少模型哈希的报告
升级为 A3/A4 签收。

审查修正后全套件：**2036 passed, 2 skipped**。

## 11. 下一阶段：生产证据与 Issue #43（0.4.0，PR #44）

- `--no-require-clean-git` 现在只在本地开发显式关闭 clean 时放行 dirty/unknown，
  并将 `git_provenance.status` 记为 `not_measured`；默认发布口径不变，dirty 或
  未知仍拒绝。`--expected-revision` 独立生效，无论开关如何都必须匹配，避免
  开发模式把代码归因也一并关闭。
- 真实摄像头 E2E 证据继续按 A2/A3 分层：语义强制关闭时不得生成
  `semantic_verified=True`；单摄像头不能签 A3，短跑不能签 A4。
- 新增 [真实摄像头 E2E JSON 证据与轻量 verdict](visioncore-e2e-evidence.md)：
  `VDP_E2E_REPORT_DIR` 分别落 `single.json` / `multi.json`，记录 UTC、git、
  模型 SHA-256、语义、回退及逐 slot 链路计数；`benchmark/e2e_evidence.py`
  提供 fail-closed 验收与 `--require-multi` / `--require-slots 4`。
  CI 轻量守护同步覆盖无硬件 schema/verdict 测试。

本阶段全套件：**2137 passed, 2 skipped**。真实 chain-only artifact 与拒签
细节见 E2E 证据文档 §6；A3 仍缺第二/第四块摄像头，A4 仍需严格性能与长稳。

后续审查留档（0.3.3）：

- N1 的 `--no-require-clean-git` 语义不一致属于 PR #40 既有问题，已单独登记
  [Issue #43](https://github.com/EclipticAxis/OminVisionFlowSight/issues/43)；
  本 PR 不在审查修正中暗改 G11，开发关闭开关与正式 clean 签收需在该 issue
  中单独决策。
- N2 的三份 PR #39/#40 历史 PASS 已在接管准备 1.0.4 标注为现行 gate 下失效，
  原始 JSON 与 stored verdict 不改写。
- N3 的模型路径不存在会在加载前抛 `FileNotFoundError`，属于配置错误而非
  测量 verdict；上方命令先用 `Test-Path` 给出明确路径错误。
- N4 的 `model_provenance.path` 原样保留调用方输入，**绝对路径也会原样记录**，
  可能包含用户目录。入库/公开 artifact 前应检查路径，推荐使用仓库相对路径；
  内容身份由 SHA-256 保证，不依赖隐藏绝对路径。

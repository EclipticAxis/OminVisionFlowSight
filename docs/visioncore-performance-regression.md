# VisionCore 编排性能回归调查与重复测量契约

> **版本**：0.2.2（2026-12-09）
> **范围**：`ai/inference.py`、`visioncore/pipeline/`、`benchmark/benchmark_visioncore_cutover.py`、`benchmark/check_visioncore_cutover.py`、重复 A/B 与分阶段耗时测试、性能验收 CI
> **状态**：0.2.x 已合入 main（PR #42 → `91b866b`）；0.1.x 已合入 main（PR #41 → `b1de891`）；默认仍为 Legacy；A3/A4 与严格性能复测未完成

---

## 1. 目标与背景

此前 60 帧编排 gate 出现 FPS/p95 回归，但单次短测量同时存在轮询量化、
Windows 时钟分辨率、模型/健康回退和 run 间波动。该阶段的目标不是证明
Pipeline 没有开销，而是把**真实算法成本、Pipeline 编排成本和测量噪声**分开，
并用可重复的统计证据决定是否还需要生产优化。

## 2. 测量架构

### 2.1 分阶段耗时

基准在进程内临时包装并在 finally 恢复：

- `Pipeline.add_stage` 注册点：仅包装各 Stage 的 `process`，生产
  `Pipeline.run`（含 DEBUG 守卫）原样执行；
- 共享 Worker 方法：`_run_inference`、`_postprocess_slot_detections`、
  `_denoise_frame`；
- Tracker：`update`、`update_appearance`（扩展对象不允许包装时跳过探针）。

输出 `profiling.stage_latency_s` 与 `profiling.worker_latency_s`，含 count、
mean/p50/p95/p99/min/max。包装只用于测量，不改变 Stage 顺序、异常或后端。
Worker 方法按 `(id(instance), method)` 去重，禁止多 slot 嵌套包装和计数虚高。

### 2.2 事件驱动与高精度墙钟

- `detection_ready` 显式唤醒 Qt 事件循环，禁止 2ms 轮询量化帧时延；
- 帧时延与 wall time 使用 `perf_counter`；soak deadline 的**起点和比较**
  都使用独立的 `monotonic`，不得把 wall0 当时钟纪元；
- `measurement.timing` 显式记录时钟与 `wait_strategy=qt_event_loop`。

### 2.3 重复统计

`--repeat N` 运行 N 次独立 Legacy/Pipeline A/B，强制 compact。每次结果都
保留在 `repetitions`，`aggregate` 提供 FPS/p50/p95/p99 中位数和最大内存增长率。

判定分两层：

1. **每次所有检查必须通过**：schema、clean/revision、几何一致、帧记账、
   零回退、样本量、最短时长、内存预算、FPS/p95；
2. **中位数仅作汇总**：`aggregate.*_median` 提供趋势和附加检查，单次离群
   及灾难性回退均完整保留且不得被中位数吸收。顶层 `modes` 同样使用聚合值，
   不再混用末次运行。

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

## 7. 历史 5 次调查数据（非当前 PR 签收）

曾在被测提交 `7d21049` 的干净工作区执行 5 次独立 A/B，每次 4 slot × 60 帧。
这些结果只用于回归调查；当前 PR 的正式签收以 R8 的 PR 头 CI artifact 为准：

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

## 8. 复审修正契约

| 编号 | 契约 | 修改约束 |
|---|---|---|
| R1 | 每次独立 A/B 的全部检查必须通过 | 禁止用中位数吸收单次灾难性回退；必须保留灾难用例 |
| R2 | 探针只包装 `Pipeline.add_stage` / Stage.process | 禁止替换生产 `Pipeline.run`，DEBUG 守卫必须被真实测量 |
| R3 | Worker 探针按实例与方法去重 | 禁止嵌套计数、嵌套时延和单层残留恢复 |
| R4 | soak deadline 与 wall 分钟独立 | `monotonic` 只负责 deadline，`perf_counter` 只负责 wall/latency |
| R5 | 顶层 modes 与 aggregate 同义 | FPS/wall/p50/p95/p99 使用聚合值，原始单次仅在 repetitions |
| R6 | 测试日志级别必须恢复 | 禁止模块级 logger DEBUG 污染后续用例 |
| R7 | CI 必须覆盖生产 Pipeline 代码 | 触发路径包含 `visioncore/pipeline/**` |
| R8 | 当前 PR 证据以 PR 头 CI artifact 为准 | 父提交生成的历史数据不得冒充当前 HEAD；禁止证据自指提交 |
| R9 | CI 冒烟与预发布预算分离 | CI 使用 10%/20% 降低平台抖动；预发布默认 5%/10% 不变 |
| R10 | 重复 A/B 交替首发 | 降低同进程 legacy→pipeline 固定顺序偏差，并记录 mode_order |

## 9. 当前 HEAD 严格复测（0.2.0，PR #42）

在 main `465492823346258a4837e0a5464fbb6f1fcaddcb` 上执行 5 次独立
4 slot × 60 帧编排 A/B，沿用 R1/R10 与预发布 5%/10% 严格预算：

- FPS 中位数：Legacy 497.19、Pipeline 459.27，回退约 **7.63%**；
- p95 中位数：Legacy 3.208ms、Pipeline 3.649ms，增加约 **13.73%**；
- 5 次中 2 次 FPS 检查失败、3 次 p95 检查失败（逐次失败可能重叠），
  几何一致、帧记账、零回退与内存检查通过；
- 总 verdict 为 FAIL，证据为
  `benchmark/results/cutover/20261208_pre_release_strict_4654928.json` 及对应
  `_verdict.json`。

该结果再次说明单次历史通过不能代替当前发布提交复测，但也不能把一次
新失败直接归因于某个 Stage。后续优化必须依据本次 profiling，并在修改后的
干净提交上重新执行同一命令；不得通过放宽预算、删除离群重复或把 CI 宽预算
冒烟当作严格签收来关闭本项。

## 10. 最小等价性优化与开发复测（0.2.0，PR #42）

### 10.1 已实施修改

| 编号 | 修改 | 行为与性能契约 |
|---|---|---|
| C1 | Pipeline 入口及 Detector/Tracker adapter 复用 `_should_run_yolo_inference()` 门控 | person/skeleton/gesture 全关时，Pipeline 与 Legacy 都不做无消费者的 denoise，也不调用模型、`tracker.update`、`update_appearance` 或 redetect；共享后处理、矩形输出、Target 单写及跳帧 `predict_step` 不变。同时修复 rectangle-only 生产配置多跑一次且结果被丢弃的 pose 推理 |
| C3 | `invoke_with_frame_context` 缓存签名选择决策 | 按稳定 callable 弱引用缓存，保持窄签名、`**kwargs`、partial/绑定方法、异常回退与内部 TypeError 单次执行语义；不可弱引用/不可哈希对象回退现算；签名分析失败仅本次回退且不缓存，恢复后自愈 |
| C4 | 提升无循环依赖的函数内 import，删除死 import | 不改 Stage 拓扑、数据所有权或事件语义；`visioncore/__init__.py` 已 eager 导出 CoreFrame，`frame_context` 已初始化 `visioncore.pipeline`，模块级提升不新增第三方/GUI 启动加载 |

本轮明确**未实施**零 EventBus 订阅者时跳过 TargetState 投影/事件的 C2
候选，避免在性能证据已经足够时引入额外的可观察性语义变化。

### 10.2 60 帧同口径复测

工作区开发复测仍使用 5 次、4 slot × 60 帧：

- FPS 中位数：Legacy 467.31、Pipeline 460.38，回退收敛至约 **1.48%**；
- p95 中位数：Legacy 3.372ms、Pipeline 3.578ms，增幅收敛至约 **6.11%**；
- 聚合 FPS/p95 已回到预算内，但仍有单次离群失败，且 `git.dirty=true`，
  不作为发布签收。

### 10.3 600 帧长样本复测

为区分短跑离群与稳定开销，保持相同 seed、5 次独立 A/B、4 slot 和严格预算，
将每次改为 600 帧、warmup 50，并增加 `--min-duration 1 --min-fps 15`：

- FPS 中位数：Legacy 502.96、Pipeline 503.22，无相对回退；
- p95 中位数：Legacy 2.842ms、Pipeline 2.952ms，增加约 **3.87%**；
- 最大 RSS 增长率：Legacy 约 0.107%、Pipeline 约 0.093%；
- **5 次逐次检查和顶层聚合检查中，除 `git_provenance` 外全部通过**：
  几何一致、帧记账、零回退、FPS/p95、内存、最短时长、样本量和双模式绝对
  FPS 均通过；唯一失败是开发工作区 `dirty=true`，门禁按 G11 正确拒签。

证据为 `benchmark/results/cutover/20261208_dev_c1_c3_strict_600f.json` 与对应
`_verdict.json`。这只是修改后代码的开发性能证据，**不是干净发布 SHA 签收，
也不是 A3/A4**：未覆盖真实多摄像头、真实模型长稳或 7200 秒 soak。后续在
发布提交上重跑同一命令时不得关闭 `require_clean_git` 或忽略 provenance。

### 10.4 清洁提交严格复测（0.2.1）

在功能提交 `4a7967be059d867eff3689c01ee1f555327fef3d` 的干净工作区
（`git.dirty=false`）重跑同一 5 次 × 4 slot × 600 帧门禁，并显式传入
`--expected-revision`、`--require-memory --min-duration 1 --min-fps 15`：

- FPS 中位数：Legacy 418.03、Pipeline 397.83，回退约 **4.83%**；
- p95 中位数：Legacy 3.875ms、Pipeline 4.182ms，增加约 **7.91%**；
- 最大 RSS 增长率：Legacy 约 0.110%、Pipeline 约 0.090%；
- 顶层聚合 FPS/p95/min-FPS 与 git provenance 均通过，但第 3、4 次（1-based）
  各有 FPS 和 p95 失败，其余 3 次全部通过；R1 `repetition_foundation` 因此
  正确判 FAIL，不能挑选 3 次成功运行或仅用聚合中位数签收。

证据为 `benchmark/results/cutover/20261208_clean_strict_4a7967b.json` 与对应
`_verdict.json`，测量代码提交为 `4a7967b`，证据存储提交不参与测量。
本次补全了 clean/revision 证据链，但**严格性能仍未签收**；A3/A4 仍须真实
多路、长时 soak 与 PR 头 CI artifact，不得以先前 dirty 开发复测替代。

### 10.5 维护指南

- 修改 C1 门控必须运行 `test_inferworker_migration.py`、
  `test_inferworker_pipeline_contract.py`、failover/resilience 与真实帧/文件回放；
  不得为了让旧探针计数成立而恢复无用模型调用。
- 修改 C3 缓存必须运行 `test_frame_context_decision_cache.py`、CoreFrame 提交与
  回放测试；不得捕获函数体 TypeError 后重放。
- 本轮全套件：**1967 passed, 2 skipped**。默认仍为 Legacy，A3/A4 未签收。

## 11. PR #42 审查补强（0.2.2）

- CI 在重型依赖前实际执行 `test_visioncore_cutover_workflow.py` 与
  `test_visioncore_cutover_gate.py`，并显式传入 `--min-fps 15`；轻量守护不再
  只依赖本地人工运行，绝对下限也不替代既有相对预算。
- gate 单次与 repeat/聚合统一使用严格有限数值解析，字符串、bool、NaN、inf、
  缺失均 fail-closed；合法 int/float 与默认 verdict 语义保持兼容。
- `--real-model` 报告新增 `model_provenance`，在加载前计算 SHA-256并在测量后
  复核未变化；gate 新增 `--expected-model-sha256`，逐次与聚合都校验模型身份。
  该字段不改变报告 schema_version，也不让历史无哈希报告通过新的严格选项。
- C3 不再缓存 `inspect.signature` 失败；C4 已在 PROJECT_BIBLE 补列，模块级
  import 的既有初始化依据也已写明。

这些是门禁与证据契约修正，不是新的性能通过结论。`4a7967b` 清洁复测的
R1 失败仍保留，A3/A4 与默认接管状态不变。

审查修正后全套件：**2036 passed, 2 skipped**。

# VisionCore 接管准备：可逆灰度、性能 A/B 与真实硬件验收

> **版本**：1.0.0（2026-12-08）  
> **范围**：`ai/inference.py`、`gui/settings_dialog.py`、`gui/main_window.py`、`gui/camera_cell.py`、`camera/recorder.py`、`benchmark/benchmark_visioncore_cutover.py` 及对应接管/录像回归测试  
> **状态**：本地 `codex/visioncore-cutover-readiness` 分支提交 `4d0c7d1`；未合入 main；Pipeline 默认仍为 Legacy

---

## 1. 目标与背景

VisionCore 已具备 Legacy/Pipeline 双模式与文件回放对拍，但接管前仍缺三类
生产证据与安全边界：

1. Pipeline 失败时不能静默持续空检测，需要可逆灰度与明确回退；
2. 需要同输入、同后端的 Legacy/Pipeline 性能与长稳测量入口；
3. 需要真实摄像头、真实模型、MainWindow 与录像组成的端到端验收入口。

本阶段只建设上述接管准备能力，**不翻转默认模式、不退役 Legacy、不宣布
InferWorker 已完成架构迁移，也不把编排基准冒充真实模型性能结论**。

## 2. 架构与数据流

### 2.1 可逆灰度

```text
SettingsDialog（实验性开关）
  ├─ ai/pipeline_enabled         默认 false
  └─ ai/pipeline_auto_fallback   默认 true
              │
              ▼
MainWindow._apply_ai_settings
              │
              ▼
InferWorker Pipeline 帧处理
  ├─ 成功：连续失败计数清零
  ├─ 第 1/2 次连续失败：保持原失败返回/防火带语义
  └─ 第 3 次连续失败：关闭 Pipeline，发 pipeline_fallback_occurred
                              │
                              ▼
              MainWindow 持久化 pipeline_enabled=false 并提示
                              │
                              ▼
                    后续推理帧执行 Legacy
```

自动回退是 Worker 级保守策略：多 slot 共享模型与调度，连续失败达到阈值时
整体切回 Legacy，避免不同 slot 长期运行不同语义。用户可在设置中显式重新
开启 Pipeline；重新设置 `pipeline_enabled` 会清零连续失败计数，但累计回退
次数保留用于诊断。

每次显式 `set_pipeline_enabled()` 都推进 generation。迟到帧失败只能在所属
generation 内计数和回退；MainWindow 落盘前也检查 Worker 当前实际模式，避免
排队中的旧回退通知覆盖用户刚刚重新开启的选择。重新开启自动回退会开始新的
失败窗口，不会使用禁用期间累计的旧计数立即触发。

### 2.2 性能 A/B 与 soak

`benchmark/benchmark_visioncore_cutover.py` 使用同一组确定性 NPZ 输入，依次
运行独立 Legacy 与 Pipeline Worker，采集：

- 提交/处理/命中/跳帧数、wall time、FPS；
- `submit_core_frame` 到 `detection_ready` 的 `perf_counter` 时延；
- mean/p50/p95/p99/min/max；
- 逐帧检测数量与归一化几何快照、双模式一致性；
- git revision/branch/dirty、运行配置与测量范围。

非 soak 使用全量时延和快照。soak 的 FPS/帧数仍使用全量；时延百分位使用
固定种子的有界蓄水池样本，几何一致性使用固定长度前缀，JSON 明确记录
`population_count`、`sample_size`、`captured_frames/total_frames` 与
`truncated`。基准禁用自动回退并记录实际模式/回退次数，防止把 Legacy 数字
误标成 Pipeline。

默认 `measurement.scope=orchestration`：YOLO 主推理返回空列表，矩形检测、
跟踪、TargetManager、FileFrameSource、CaptureStage 和 QThread 均为真实实现。
只有显式 `--real-model` 时才记录 `model_inference`。

### 2.3 真实硬件 E2E

`tests/test_visioncore_real_camera_e2e.py` 默认在 collection 阶段跳过，只有
显式设置 `VDP_E2E_CAMERA=1` 才启用。测试通过真实 MainWindow 控件和信号槽
连接摄像头、InferWorker 与 CameraCell，支持 Legacy/Pipeline 分别执行；录像
仅写 pytest 临时目录，用户 QSettings 通过隔离桩保护。

## 3. 契约

| 编号 | 契约 | 修改约束 |
|---|---|---|
| C1 | 默认模式保持 `pipeline_enabled=False`，自动回退默认开启 | 未完成真实硬件、性能与长稳验收前不得翻转默认值 |
| C2 | 仅实际尝试 Pipeline 的推理帧参与失败计数；跳帧/Legacy 帧不参与 | 修改 stride 或模式分支时保持该口径 |
| C3 | 任一成功 Pipeline 推理帧清零连续失败计数 | 空检测但无异常仍属成功，不得按检测数量计失败 |
| C4 | 连续 3 个失败推理帧后自动关闭 Pipeline | 改阈值必须同步 UI 文案、测试与本文档 |
| C5 | 自动回退只影响后续帧，失败帧绝不重放 Legacy | 防止 Tracker、TargetManager 与事件同帧双写 |
| C6 | 已返回空结果的 Stage/runtime 异常与上抛到 run 防火带的异常都计数 | 两条异常路径不得重复计数同一帧 |
| C7 | 手动 `set_pipeline_enabled()` 清零连续失败计数 | 自动回退后的显式重开构成新的灰度尝试 |
| C8 | MainWindow 收到回退信号后持久化 `pipeline_enabled=False` 并提示，不重复调用 setter | 避免覆盖 Worker 状态和重复日志/计数 |
| C9 | 默认基准只声明编排开销；真实模型必须显式 opt-in | JSON `measurement.scope` 与 notes 不得弱化 |
| C10 | 真实硬件 E2E 默认跳过，资源必须有界等待并可靠清理 | 不得用 mock 冒充真实摄像头/模型/MainWindow，不得写用户录像目录 |
| C11 | 基准与 E2E 不得静默接受 Pipeline 中途回退 | 基准禁用回退；E2E 断言零回退且结束时仍为 Pipeline |
| C12 | 录制状态动画使用 Qt6 `state()`；池化 RecorderThread 以 `_done` 等待收口 | 不得恢复 `isActive()` 或对未 start 的 Thread 盲目 `join()` |

## 4. 使用与维护指南

### 4.1 灰度开关

设置对话框 → AI 检测设置 → **Pipeline 推理（实验性）**：

- `启用 Pipeline 推理（实验性）`：默认关闭；
- `Pipeline 失败后自动回退 Legacy（实验性）`：默认开启。

### 4.2 编排基准

```powershell
venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py `
  --frames 60 --slots 4 --stride 2 --warmup 10 `
  --tag local-cutover-orchestration `
  --output benchmark/results/cutover/20261208_visioncore_cutover_orchestration.json
```

真实模型与 soak：

```powershell
venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py `
  --real-model models/yolo26n.pt --frames 5 --slots 1 --stride 1 --warmup 1 `
  --output benchmark/results/visioncore_cutover_model.json

venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py `
  --duration 300 --slots 4 --stride 2 `
  --output benchmark/results/visioncore_cutover_soak.json
```

### 4.3 真实摄像头 E2E

```powershell
$env:VDP_E2E_CAMERA = "1"
$env:VDP_E2E_DEVICE = "ASUS FHD webcam"  # 可选：省略则取枚举首项
$env:VDP_E2E_MODEL = "models\yolo26n.pt"
$env:VDP_E2E_TIMEOUT_S = "120"
venv\Scripts\python.exe -m pytest tests/test_visioncore_real_camera_e2e.py -v -s
Remove-Item Env:VDP_E2E_CAMERA, Env:VDP_E2E_DEVICE, Env:VDP_E2E_MODEL, Env:VDP_E2E_TIMEOUT_S
```

### 4.4 测试

```powershell
venv\Scripts\python.exe -m pytest `
  tests/test_inferworker_pipeline_failover.py `
  tests/test_inferworker_resilience.py `
  tests/test_inferworker_pipeline_contract.py `
  tests/test_settings_dialog_pipeline_cutover.py `
  tests/test_visioncore_cutover_benchmark.py -q
```

修改帧处理顺序时仍须同步 `docs/inferworker-pipeline-parity.md` 与双模式对拍；
修改回退语义时必须同时修改本节契约、run 级测试和 UI 文案。

## 5. 本地验证与留痕

- 功能提交：`4d0c7d1 feat(visioncore): 增加可逆灰度与接管验收`。
- 基线（main `7023e8b`）：`1832 passed, 1 skipped`。
- 回退/推理/设置/基准联合专项：`96 passed`。
- 录像合成回归：`6 passed`；默认无硬件时 E2E 为 collection skip。
- 编排结果：`benchmark/results/cutover/20261208_visioncore_cutover_orchestration.json`。
  接管报告统一放在 `benchmark/results/cutover/` 子目录，与 MOT schema v2 的
  顶层 `benchmark/results/*.json` 校验隔离。
- 编排双模式各 240 帧一致：Legacy 384.00 FPS / p95 2.73ms，Pipeline
  374.41 FPS / p95 2.89ms；只表示本次编排测量。
- 真实 `yolo26n` 30 帧：Legacy 80.00 FPS / p95 14.82ms，Pipeline 76.73 FPS /
  p95 15.13ms；几何一致。5 帧小样本也保留在结果目录，显示小样本波动，
  不得单独用作性能结论。
- 10 秒编排 soak 冒烟：Legacy 3840 帧，Pipeline 3776 帧；1024 帧有界前缀
  几何一致，时延样本有界。该结果不是长时稳定性证明。
- 真实硬件 `ASUS FHD webcam` + `models/yolo26n.pt`：
  `2 passed in 20.37s`，覆盖 Legacy/Pipeline→MainWindow/CameraCell、Pipeline
  零回退，以及真实录制按钮启停和 MP4 PyAV 解码。因画面无保证目标，使用
  `VDP_E2E_REQUIRE_DETECTION=0`，不声称完成真实目标语义识别验收。
- 最终全套件：`1879 passed, 2 skipped in 41.26s`；额外跳过项为默认关闭的
  真实硬件 E2E 模块。
- 所有代码、测试、文档和结果均通过显式文件清单 `git add` 提交；根目录与
  `models/` 下既有未跟踪模型权重不纳入提交。

## 6. 尚未完成的接管工作

- 真实目标语义、真实多摄像头并发、长时 soak 与双方约定的性能回归门槛；
- 生产配置统一、EventBus/StatePublisher 生产消费者；
- 模型/跟踪/后处理/调度所有权迁出 InferWorker；
- 在证据满足发布标准前，Legacy 继续保留且为默认路径。

## 7. 本地修改清单

以下文件均由本阶段新增或修改，最终以本地 git 提交与 `git diff` 为准：

- 根文档：`AGENTS.md`、`PROJECT_BIBLE.md`、`README.md`；
- 灰度与回退：`ai/inference.py`、`gui/settings_dialog.py`、`gui/main_window.py`；
- 录像修复：`gui/camera_cell.py`、`camera/recorder.py`；
- 接管工具：`benchmark/benchmark_visioncore_cutover.py`；
- 契约文档：`docs/visioncore-cutover-readiness.md`、
  `docs/inferworker-pipeline-parity.md`；
- 测试：`tests/test_inferworker_pipeline_failover.py`、
  `tests/test_settings_dialog_pipeline_cutover.py`、
  `tests/test_visioncore_cutover_benchmark.py`、
  `tests/test_camera_recorder_e2e_regressions.py`、
  `tests/test_visioncore_real_camera_e2e.py`、
  `tests/_visioncore_e2e_support.py`；
- 结果：`benchmark/results/cutover/20261208_visioncore_cutover_orchestration.json`、
  `benchmark/results/cutover/20261208_visioncore_cutover_yolo26n.json`、
  `benchmark/results/cutover/20261208_visioncore_cutover_yolo26n_30f.json`、
  `benchmark/results/cutover/20261208_visioncore_cutover_soak_10s.json`。

# VisionCore 真实摄像头 E2E JSON 证据与轻量 verdict

> **版本**：0.1.0（2026-12-09）
> **范围**：`benchmark/evidence.py`、`benchmark/e2e_evidence.py`、`benchmark/benchmark_visioncore_cutover.py`、`tests/_visioncore_e2e_support.py`、`tests/test_visioncore_real_camera_e2e.py`、`tests/test_visioncore_e2e_evidence.py`、cutover CI
> **状态**：已合入 main（PR #44 → `d783059`）；默认 Legacy；A3/A4 未签收

## 1. 目标与背景

A2/A3 已具备真实摄像头测试，但此前结果只存在于 pytest 文本断言中，无法
归档、复核或由机器再次判定。本阶段在不改 InferWorker 架构的前提下补齐：

1. 真实 MainWindow/摄像头/模型运行的 JSON artifact；
2. 代码与模型内容 provenance；
3. stdlib-only、可在 CI 轻量环境执行的 verdict；
4. 单路、多路与放宽语义之间的明确边界。

本阶段不把单摄像头签成 A3，不把 `VDP_E2E_REQUIRE_DETECTION=0` 签成语义通过，
也不替代 `check_visioncore_cutover.py` 的性能与长稳门禁。

## 2. 架构与数据流

```text
真实摄像头 E2E 场景
  → E2EReport / MultiE2EReport
  → to_dict() + UTC 时间 + git/model provenance
  → VDP_E2E_REPORT_DIR/{single,multi}.json
  → benchmark/e2e_evidence.py evaluate_report / CLI
  → verdict JSON（0 通过 / 1 证据失败 / 2 参数或读取错误）
```

`benchmark/evidence.py` 统一承载 `git_info()` 与 `model_file_provenance()`；
benchmark 主脚本继续通过原名称导出，既有调用方与测试不变。git 状态在场景
开始采集，模型 SHA-256 在加载前固定；性能 benchmark 仍在测量后复核模型未变。

`VDP_E2E_REPORT_DIR` 默认空，不在普通 pytest 中写文件。单路与多路分别写
`single.json` / `multi.json`，避免同次运行互相覆盖；只有现有测试断言全部
通过后才落盘。

## 3. 报告契约

| 字段 | 契约 |
|---|---|
| 顶层 | `schema_version="1.0"`、`kind="visioncore_real_camera_e2e"`、`generated_at_utc`、`scope=single|multi`、`reports[]` |
| 模式 | `mode=legacy|pipeline` 与 `pipeline_enabled` 一致；两种模式各恰好一份 |
| 设备 | `device.names[]` 非空，`device.slot_count` 与数量一致 |
| 语义 | `semantic_enforced` 与 `semantic_verified` 均为 true 才可签收 |
| 回退 | `pipeline_fallback_count == 0` |
| 链路 | `frames_to_cell`、`detection_ready_count`、`cell_detection_updates` 均为正整数 |
| 时间 | `started_at_utc <= finished_at_utc`，均为 UTC ISO-8601；`elapsed_s` 为有限非负数 |
| 代码 | `git.revision/branch/dirty` 完整；默认必须已知且 clean |
| 模型 | `model_provenance.path/size_bytes/sha256` 完整，SHA-256 为 64 位十六进制 |
| 单路 | `scope=single` 时 `slot_count=1` |
| 多路 | `scope=multi` 时 `slot_count>=2`；`slots[]` 数量、连续唯一 slot id、每 slot 模式、语义及三项链路计数逐路成立 |

`VDP_E2E_REQUIRE_DETECTION=0` 只能产生 `semantic_enforced=False` 与
`semantic_verified=False` 的链路证据，verdict 必须拒签。多路不得用聚合计数
掩盖某个 slot 的空帧、空显示或语义失败。

## 4. verdict 与 provenance 契约

| 选项 | 行为 |
|---|---|
| 默认 | 双模式、语义、零回退、设备/计数/时间/git/model 全部 fail-closed |
| `--require-multi` | 要求 `scope=multi` 且每模式至少 2 slot |
| `--require-slots N` | 每模式至少 N 路，N 限 1..4；最终 4 路用 N=4 |
| `--require-clean-git` | 默认开启；dirty/unknown 均失败 |
| `--no-require-clean-git` | 仅供开发；dirty/unknown 记 `not_measured`，其他字段仍严格校验 |
| `--expected-revision` | 无论 clean 开关均要求完整 revision 精确匹配 |
| `--expected-model-sha256` | 每模式模型哈希均须匹配，大小写不敏感 |
| `--output` | verdict JSON 落盘；退出码 0/1/2 不变 |

`model_provenance.path` 保留调用方输入，绝对路径也会记录。公开 artifact 推荐
仓库相对路径，避免写入用户目录；内容身份由 SHA-256 而非路径保证。

## 5. 使用与维护指南

真实单路 A2（设备名与模型按本机调整）：

```powershell
$env:VDP_E2E_CAMERA = '1'
$env:VDP_E2E_DEVICE = 'ASUS FHD webcam'
$env:VDP_E2E_DEVICES = 'ASUS FHD webcam'
$env:VDP_E2E_MODEL = 'models/yolo26n.pt'
$env:VDP_E2E_REQUIRED_LABEL = 'person'
$env:VDP_E2E_REQUIRE_DETECTION = '1'
$env:VDP_E2E_REPORT_DIR = 'benchmark/results/e2e/single'
venv\Scripts\python.exe -m pytest tests/test_visioncore_real_camera_e2e.py -q

venv\Scripts\python.exe benchmark/e2e_evidence.py `
  benchmark/results/e2e/single/single.json `
  --expected-revision <完整提交SHA> `
  --expected-model-sha256 <模型SHA256> `
  --output benchmark/results/e2e/single/verdict.json
```

多路时将 `VDP_E2E_DEVICES` 配为逗号分隔的 2..4 个真实设备，并对
`multi.json` 加 `--require-multi`；最终 4 路再加 `--require-slots 4`。

维护要求：

1. `benchmark/evidence.py`、`benchmark/e2e_evidence.py` 与
   `tests/test_visioncore_e2e_evidence.py` 必须保持 stdlib-only；CI 在重型依赖
   前执行这些守护，新增守护文件也必须加入 workflow 触发路径。
   需要 numpy/Qt/model 的兼容测试不得混入该轻量集合；
   `tests/test_visioncore_cutover_benchmark.py` 在重型依赖后单独执行。
2. 改报告字段时必须同时更新 `to_dict()`、verdict、round-trip/类型失败测试、
   本文与 `PROJECT_BIBLE.md`；缺字段不得默认成通过。
3. 真实硬件结果必须区分 `semantic_enforced`、`semantic_verified` 与 git clean；
   开发 `--no-require-clean-git` 不会放宽语义、设备、模型或计数要求。

## 6. 当前验证与未签收项

- 离线 verdict/schema 专项 **81 项通过**；全套件 **2137 passed, 2 skipped**。
- 离线覆盖报告 round-trip、语义、回退、缺字段/错误类型、单/多路、2/4 路、
  dirty 开关、revision/model SHA 与 CLI 退出码。
- 本机严格 A2 实跑时画面无 `person`，测试按预期失败，未生成通过证据；
  随后以 `VDP_E2E_REQUIRE_DETECTION=0` 复跑，真实链路 2 项通过、多路 1 项跳过，
  成功落盘 `benchmark/results/e2e/20261209_dev_chain_only/single.json`。
- 该 single 报告双模式均为 `semantic_enforced=False`、
  `semantic_verified=False`；开发 verdict 为 FAIL（4 个语义失败），git 两项
  `not_measured`。它只证明真实 JSON 落盘与拒签链路，不是 A2/A3/A4 签收。
- 当前只有一块 `ASUS FHD webcam`，A3 未执行；A4 严格性能与长时 soak 仍按
  `visioncore-production-acceptance.md` 独立验收。

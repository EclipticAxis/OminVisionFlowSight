# 检测器升级评估（M4）：规模 / 架构 / 域适配对照

> **版本**：0.2.0 — 2026-11-29
> **范围**：检测器升级的量化诊断（§1–§5）+ 默认检测器切换落地（§6）。
> **状态**：评估完成；默认检测器已切换 yolo26s（§6，已合入 main（PR #29 → 574c4e0））。前置：`docs/tracking-quality-benchmark.md`（基线与协议）、`docs/tracker-oru-ocr-tcm.md`（跟踪全特性）。

---

## 1. 目标与方法

跟踪层面收益趋缓后，量化"检测器升级能带来多少收益"。方法：**固定跟踪器（全特性 auto，stride 1，rust）**，仅换检测器，测 DetA（检测质量）与端到端 HOTA/IDSW，并测检测速度（实时性）。

**协议纪律（本次踩坑修正）**：检测协议必须同协议对照。MOT17 首轮误把"公开 FRCNN 检测基线"与"YOLO 私有检测"混排，造成"大模型反而差"的假象；已补 yolov8n 的 MOT17 私有检测对照点，本报告 MOT17 全部为**私有 YOLO 检测**（同协议）。DanceTrack 全程私有 YOLO 检测。

## 2. 检测器对照（全特性 auto，stride 1）

### 2.1 DanceTrack val（25 序列，私有 YOLO 检测）

| 检测器 | 规模 | HOTA | AssA | DetA | IDSW |
|--------|------|------|------|------|------|
| yolov8n（现行） | 6.2MB | 0.2153 | 0.0914 | 0.5150 | 7816 |
| yolo26n | 5.3MB | 0.2281 | 0.1001 | 0.5277 | 6687 |
| yolov8s | 22.6MB | 0.2401 | 0.1050 | 0.5562 | 6923 |
| **yolo26s** | 19.5MB | **0.2612** | **0.1176** | 0.5864 | **5879** |
| **yolov8m** | 52.1MB | **0.2613** | 0.1164 | **0.5930** | 6152 |

结论：检测器升级**显著有效**。yolov8n→yolo26s/yolov8m：HOTA 0.2153→0.261（**+21%**）、DetA 0.515→0.59、IDSW 7816→5879。yolo26s 与 yolov8m 精度打平，但 yolo26s 仅 19.5MB（约 1/3 体积）。

### 2.2 MOT17 train（7 序列，全私有 YOLO 检测，同协议）

| 检测器 | HOTA | AssA | DetA | IDSW |
|--------|------|------|------|------|
| yolov8n | 0.3184 | 0.3275 | 0.3138 | 1271 |
| yolo26n | 0.2993 | 0.3332 | 0.2723 | 1091 |
| yolo26s | 0.3352 | 0.3593 | 0.3168 | 1123 |
| yolov8s | 0.3527 | 0.3571 | 0.3546 | 1305 |
| yolov8m | **0.3659** | **0.3777** | **0.3587** | 1161 |

结论：同协议下 MOT17 升级**同样有效**（yolov8n 0.3184→yolov8m 0.3659，**+15%**），大体随规模单调升。

**重要发现（域适配 > 规模）**：MOT17 官方 **FRCNN 公开检测**的 DetA=0.4365、端到端 HOTA=0.4283（见 `20261127_batch3_mot17_frcnn`），**高于所有 YOLO 私有检测**（含 yolov8m 的 DetA 0.3587 / HOTA 0.3659）。即在 MOT17 这类密集监控场景，**经 MOT 域调试的检测器（FRCNN）优于通用 COCO YOLO**——域适配比单纯加大通用模型更关键。

## 3. 检测速度（单帧，warmup 后实测，imgsz=640）

| 检测器 | GPU（RTX 5080） | CPU | CPU 实时性（≥15fps） |
|--------|----------------|-----|----------------------|
| yolov8n | 107.7 fps | 44.2 fps | 富余 |
| yolo26n | 96.0 fps | 45.3 fps | 富余 |
| yolo26s | 102.3 fps | 23.1 fps | 刚好（>15） |
| yolov8s | 133.3 fps | 22.0 fps | 刚好（>15） |
| yolov8m | 94.2 fps | **8.9 fps** | **不达标** |

## 4. 落地建议

1. **首选升级 yolo26s**：DanceTrack 精度并列最优（0.261）、MOT17 优于 yolov8n、GPU 102fps、CPU 22fps 刚好实时、19.5MB。是精度/速度/体积的最优点。
2. **GPU 机器可选 yolov8m**（DanceTrack DetA 最高 0.593）；**CPU 实时禁用 yolov8m**（8.9fps）。
3. **MOT17 类监控场景**：与其上大 YOLO，优先 **MOT 域检测器**（官方 FRCNN 公开检测，或 MOT17 行人微调 YOLO）——域适配收益 > 规模收益。
4. **中期数量级提升**：对目标域微调（DanceTrack 舞者 / MOT17 行人）。这是 DetA 从 0.5→0.7+ 的唯一现实路径，比换模型收益大得多。

## 5. 复现

- 报告：`benchmark/results/20261127_detector_dancetrack_val.{json,md}`、`20261127_detector_mot17_private.{json,md}`（全特性 auto，schema v2）。
- 检测缓存：`det_<model>_v1`（conf=0.25，imgsz=640，GPU）。变更检测口径须递增 det-version 并重测。
- 后续动作（换默认检测模型 / 域微调）属行为变更，需另行决策与文档沉淀。默认检测模型切换已落地，见 §6。

---

## 6. 默认检测器切换（yolov8n → yolo26s，2026-11-29 落地）

依据 §2/§3 对照：yolo26s 在 DanceTrack val HOTA 0.2153→0.2612（+21%）、MOT17 私有检测优于 yolov8n、GPU 102fps / CPU 23fps 实时达标、19.5MB，是精度/速度/体积最优点。

### 6.1 契约

| 项 | 约定 |
|----|------|
| 默认入口 | `InferWorker._load_detect_model(model_path=None)`：先 `_resolve_artifact_path("yolo26s.pt")` 发现（`models/yolo26s.pt` 或仓库根），存在则以该路径分发 |
| 默认后端 | `yolo26s.pt` 经 `_is_yolo26_model`（文件名含 `yolo26`）→ `_load_yolo26_model` → `Yolo26Backend`（ultralytics `.pt`，providers=`["pytorch"]`） |
| 输出 schema | `Yolo26Backend.predict` 返回 `list[Detection]`，经 `_detections_to_dicts`（`Detection.to_dict()`）输出 `x1/y1/x2/y2/confidence/label/class_id/track_state`（归一化坐标），与既有线上 dict schema 完全一致；`_run_inference` 走既有 `isinstance(model, Yolo26Backend)` 分支 |
| 回退规则 | `yolo26s.pt` 不存在 → `model_path` 保持 `None`，落回各后端自身默认：pytorch 运行时 → `_load_pytorch_detect_model(None)`（`yolov8n.pt` 发现/自动下载）；onnx 运行时 → `_load_onnx_detect_model(None)`（`yolov8n.onnx`）。老环境无 yolo26s 时不崩，行为与切换前一致 |
| 显式路径 | 用户显式选择的模型路径（`_custom_model_path` 非空、GUI 下拉/浏览）分发行为完全不变；固定 "YOLO26 Detect" 选项仍为 `yolo26n.pt` |
| GUI 文案 | 模型下拉首项「自动 / 默认模型（优先 YOLO26s）」（data 仍为 `""`，存储契约不变） |
| 姿态/手势 | 默认 yolo26s 为 DETECT 任务；骨骼/手势启用时 `_run_inference` 仍按需融合 yolov8n-pose 关键点（既有逻辑不变） |

### 6.2 测试

- `tests/test_default_detector.py`（8 项）：默认发现返回 yolo26s + Yolo26Backend 入口、仓库分发契约、yolo26s 缺失时 pytorch/onnx 双侧回退、显式路径（yolo26/yolov8/onnx）不变、端到端冒烟（默认加载对 ultralytics 自带 bus.jpg detect，断言 person 且 conf>0.5 + dict schema 键完整）。
- 全套件 `pytest tests/` 全绿。

### 6.3 维护指南

- 更换默认检测器：改 `_load_detect_model` 开头的默认发现名（当前 `yolo26s.pt`），同步本节契约表与 PROJECT_BIBLE §10.2/§11.2；注意 `_is_yolo26_model`/`_is_uhd_model` 按文件名分发，新模型命名须匹配目标后端。
- 回退路径依赖 `_load_pytorch_detect_model` / `_load_onnx_detect_model` 的 `model_path is None` 分支，勿在这两个函数内再叠加默认模型偏好（保持单一决策点：默认入口 `_load_detect_model`）。
- 冒烟测试依赖 ultralytics 自带 `ASSETS/bus.jpg` 与真实 `models/yolo26s.pt`；模型缺失时自动 skip（回退行为由 mock 用例覆盖），不要在无模型环境把 skip 改成 fail。

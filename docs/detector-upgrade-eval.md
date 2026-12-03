# 检测器升级评估（M4）：规模 / 架构 / 域适配对照

> **版本**：0.3.1 — 2026-12-03
> **范围**：检测器升级的量化诊断（§1–§5）+ 默认检测器切换落地（§6）+ MOT17 域微调管线（§7）。
> **状态**：评估完成；默认检测器已切换 yolo26s（§6，已合入 main（PR #29 → 574c4e0））；MOT17 域微调管线已搭建并冒烟验证（§7），**微调暂搁置**（见 §7.0）。前置：`docs/tracking-quality-benchmark.md`（基线与协议）、`docs/tracker-oru-ocr-tcm.md`（跟踪全特性）。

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

---

## 7. MOT17 域微调管线（#1 域微调，2026-12-03）

### 7.0 微调现状：暂搁置（2026-12-03 决定）

管线已搭建并冒烟验证（数据准备 5316 帧/112,297 框、训练脚本、跨检测器验收，均可用）。但**正式微调暂搁置**，原因：

- **MOT17 上官方 FRCNN 公开检测已最优**（DetA 0.4365 / HOTA 0.4283），优于所有 YOLO 私有检测（含 yolov8m 0.3659）——在 MOT17 上微调是在重复造更差的轮子。
- 两次全量训练均退化（workers=8 崩溃已修；lr0=0.002/0.0005 均使 val mAP50 从 0.61 退化到 0.50），"微调能提升"的假设未验证。
- 投入产出比低：训练昂贵（~1h/次）且退化根因未诊断，不应盲目试错。

管线（含 freeze/lr0 参数）保留备后续；若重启，合理方向是 **DanceTrack 域**（无好公开检测、DetA 有真实提升空间）或先做诊断性小实验（冻结+低 lr+几 epoch 看趋势）而非全量训练。

依据 §2.2/§4 结论："域适配 > 规模"，对目标域微调是 DetA 数量级提升的唯一现实路径。本节落地 MOT17 行人域微调管线：**数据准备 → yolo26s 微调 → 检测缓存 → 离线跟踪 → 回归网验收**，全部脚本化、可复现。

### 7.1 数据口径（`benchmark/prepare_mot17_yolo.py`）

| 项 | 约定 |
|----|------|
| 数据源 | `G:\基准测试\MOTChallenge\MOT17\train\` 7 个 FRCNN 序列（`--root` 可改） |
| GT 筛选 | **class==1（pedestrian）且 conf==1**；conf=0 为 ignore/distractor 排除，其余类别排除；列数不足/数值非法行计 `malformed_lines`（不静默）；clamp 后宽/高 ≤0 的退化框计 `degenerate_boxes` 丢弃 |
| 坐标转换 | 像素 xywh → YOLO 归一化 `cx cy w h`（按各序列 seqinfo.ini 的 imWidth/imHeight，先 clamp 到图像边界）；标签行 `0 cx cy w h`（单类 person=0），6 位小数 |
| 划分 | **按序列互斥划分**（避免帧级泄漏）：train = MOT17-02/04/05/09/10-FRCNN（5 序列 3666 帧），val = MOT17-11/13-FRCNN（2 序列 1650 帧，室内密集+室外各一）；`--train-seqs/--val-seqs` 可覆盖，重叠即报错 |
| 输出布局 | `<out>/images/{train,val}/<SEQ>_000001.jpg`（硬链接零拷贝，失败回退复制，`--copy` 强制复制；重跑幂等）+ `<out>/labels/{train,val}/`（每图一 txt，**无行人帧写空 txt**）+ `data.yaml`（nc=1，names={0: person}，POSIX 路径兼容中文目录）+ `prepare_manifest.json`（口径审计） |
| 默认输出 | `G:\基准测试\_finetune\mot17_yolo\`（`--out` 可改） |

2026-12-03 实跑口径：5316 帧 / 112297 行人框 / 0 空标签帧 / 0 畸形行 / 0 退化框。实测 MOT17 gt 中 conf=0 的行全部是非 class 1 类别（7/8/9/12 等），故 `dropped_ignore=0` 属预期而非漏筛。

### 7.2 训练配置（`benchmark/train_mot17.py`）

| 项 | 默认 | 说明 |
|----|------|------|
| 预训练 | `models/yolo26s.pt`（随仓库，相对路径按仓库根解析） | `--model` 可换 |
| epochs / imgsz | 40 / 640 | `--epochs/--imgsz` |
| batch | -1（AutoBatch 自适应显存） | `--batch 8/16` 可固定 |
| 学习率 | cos_lr=True，optimizer=auto（实测 AdamW lr=0.002） | 早停 patience=15 |
| device / workers | 0 / 8 | `--device cpu` 可 CPU（慢） |
| 产物 | `G:\基准测试\_finetune\runs\<name>\`：weights/best.pt、results.csv、args.yaml + 本脚本写的 `train_manifest.json`（配置/指标/路径/时间戳/git revision） | `--out/--name` 可改 |
| 冒烟 | `--smoke`：epochs=1、fraction=0.02、batch=8、patience=1、workers=0、run 名加 `_smoke` | 只验证管线，产物不得用于评估 |

### 7.3 评估接入与验收

正式训练完成后按以下命令链验收（train_mot17.py 训练结束也会打印）：

```bat
venv\Scripts\python.exe benchmark\run_detection_cache.py --dataset mot17 --split train --model "G:\基准测试\_finetune\runs\mot17_ft_yolo26s\weights\best.pt" --det-version det_yolo26s_mot17ft_v1 --device 0
venv\Scripts\python.exe benchmark\run_tracking_offline.py --dataset mot17 --split train --det-version det_yolo26s_mot17ft_v1 --filter auto --backend rust --stride 1 --nsa --ocm --hmiou --oru --ocr --tcm --tracker-tag auto_all_yolo26s_mot17ft_s1_priv
venv\Scripts\python.exe benchmark\evaluate_trackeval.py --dataset mot17 --split train --results-dir benchmark\results\runs --trackers auto_all_yolo26s_mot17ft_s1_priv --tag detector_mot17_ft --det-protocol private
venv\Scripts\python.exe benchmark\compare_mot17_ft.py --baseline benchmark\results\20261127_detector_mot17_private.json --current benchmark\results\<date>_detector_mot17_ft.json --baseline-tracker auto_all_yolo26s_s1_frcnn --current-tracker auto_all_yolo26s_mot17ft_s1_priv
```

**为什么用 `compare_mot17_ft.py` 而不是直接 `check_regression.py compare`**：回归网 compare 的对齐键含 `det_cache_version`（防止检测口径不同被静默混比），微调报告（`det_yolo26s_mot17ft_v1`）与基线报告（`det_yolov8n_v1`）直接 compare 必然 NO COMPARE（退出码 2）。域微调的**目的本身就是换检测器**，`compare_mot17_ft.py` 把这一意图显式化：两份报告先过 schema v2 校验，再把 `det_cache_version` 归一为 `cross-detector-ab` 后复用 check_regression 的全部对齐/门槛/渲染逻辑——det_protocol/stride/filter/backend/六开关/iou_threshold 仍严格对齐。**门槛语义不变**：HOTA/AssA 回退 >0.002 → FAIL，IDSW 上升 → FAIL，DetA 仅 warn；即微调模型相对 yolo26s 基线不允许超门槛回退，预期全面提升。

### 7.4 冒烟验证（2026-12-03，非正式结果）

- 数据准备实跑：7 序列 5316 帧全部转换成功，标签扫描 0 corrupt（中文路径正常）。
- `--smoke` 训练（1 epoch / 73 图 / RTX 5080）：端到端跑通，best.pt 落盘，val mAP50=0.629（预训练迁移良好）。
- 评估链路：smoke best.pt → `run_detection_cache --model`（GPU 52~71fps）→ 全特性 auto 跟踪 → TrackEval 报告 → `compare_mot17_ft` 配对成功。smoke 模型（仅 1 epoch / 2% 数据）HOTA 0.3215 vs yolo26s 基线 0.3352、IDSW 956 vs 1123——HOTA/AssA 超门槛回退判 FAIL（退出码 1），符合预期（正式训练未完成）；链路、对齐与退出码语义全部验证通过。冒烟产物（`det_yolo26s_mot17ft_smoke_v1` 缓存、smoke 跟踪结果）已清理，正式缓存版本 `det_yolo26s_mot17ft_v1` 不会被占位。

### 7.5 维护指南

- **数据口径变更**（GT 筛选/划分/归一化）必须重跑 prepare 并在本节更新口径表；manifest 是审计锚点。
- **det 缓存版本纪律**：`det_yolo26s_mot17ft_v1` 与正式 best.pt 绑定；微调模型/检测口径（conf/imgsz）变更必须递增版本（同 §5 纪律）。冒烟一律用 `_smoke` 后缀与 `det_..._smoke_v1`，产物不入库、不占用正式版本号。
- **compare_mot17_ft 只用于"检测器为受试变量"的 A/B**；跟踪器行为回归仍用 `check_regression.py compare`（tracking-quality-benchmark §6.2），两者不可混用。
- 新增/调整划分时注意 val 序列不进训练；MOT17 仅 train 划分含 GT，test 无 GT 不可用于微调评估。
- 测试：`tests/test_mot17_finetune.py`（25 项：GT 筛选/归一化/空图/划分/训练参数/对比三态退出码），合成数据不依赖真实数据集与 GPU。


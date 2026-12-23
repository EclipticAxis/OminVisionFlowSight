# MotCore-V2 多目标跟踪内核重构与开源标杆超越计划

> **版本**：0.1.0（2026-12-23）
> **范围**：`docs/mot-v2-tracker-design.md`、`benchmark/mot_v2_types.py`、后续新增的离线评测/特征缓存/外部基线沙箱/原型模块（本阶段不改动 `ai/tracker.py` 与 `rust/omintrack` 默认行为）
> **状态**：开发中（分支 `codex/mot-v2-tracker`，未合入 main）
> **交接说明**：当前处于暂停交接状态，完整进展、基线分数、缓存现状与下一步精确命令见 **[mot-v2-tracker-handoff](mot-v2-tracker-handoff.md)**。


## 1. 目标与背景

项目现有跟踪器 `DetectionTracker`（Python UKF 族 + Rust omintrack）在工程吞吐与双端等价性上已较成熟，但在 MOT 关联质量上与主流开源在线跟踪器存在显著差距：

- 同输入摸底（2026-12-23，TrackEval `COMBINED`，关 ReID/GMC，Ultralytics 8.4.148 YAML 默认参数摸底口径，非对手官方调优参数）：MOT17 train FRCNN 7 序列公开检测下本仓库默认 UKF HOTA=39.61 / AssA=37.65 / IDSW=1131，ByteTrack 47.32 / 50.64 / 720；DanceTrack val 6 序列子集同一 YOLO26s 缓存下本仓库 HOTA=27.65 / AssA=12.66 / IDSW=813，TrackTrack（关 ReID/GMC）44.18 / 28.19 / 230。
- 根因：滤波观测噪声 R 在归一化尺度下过大、UKF α=1e-3 权重相消、预测滞后触发严 IoU 门控失败；缺现代轨迹状态机（tentative/confirmed/lost）与新生轨迹重复抑制（TAI）；`cascade` Stage 1 quirk 破坏高低分分流；现有离线 runner 不传 `frame`/`reid_backend`，历史 MOT 报告全部在零外观条件下测得。

MOTChallenge 已于 2026-04-16 关闭提交并冻结归档，MOT17/MOT20 test GT 不公开，因此所有本地可验证目标均基于 **train 的固定划分协议** 与 **DanceTrack val 泛化集**，严禁把未验证的 test 推算值当作本地实测成绩。

本项目刚切换 MIT License，Ultralytics（AGPL-3.0）与 StrongSORT（GPL-3.0）等代码只能在仓库外、进程隔离的外部沙箱中用于计算对照基线分数，禁止复制或 import 进产品代码。进入 `ai/` 与 `rust/` 的实现必须基于论文机制与自主设计 clean-room 编写。

## 2. 架构与阶段路线

### 2.1 三层胜负口径

| 口径 | 定义 | 用途 |
|---|---|---|
| A（纯跟踪器正面对决） | 完全相同检测框 + 完全相同外观特征/GMC 缓存输入各 tracker | 证明关联与生命周期算法本身优于所有开源在线强基线 |
| B（同检测器系统对决） | 同一 YOLO 权重与候选输出接各家 tracker；特权低分候选池/ROI 找回单列 | 证明产品端到端跟踪体验与指标提升 |
| C（文献 test 数字参照） | 仅作外部参考表，标注 private/public det、ReID 训练、多模型/离线属性 | 不作为本地自证指标 |

### 2.2 漏斗式研发流程

1. **阶段 0/1（当前）**：评测/缓存/GMC/特征基建 + 外部官方开源基线隔离复现（各自官方推荐参数）+ 冻结协议与强基线榜单。
2. **阶段 2（Python 原型沙箱）**：`benchmark/mot_v2_proto/` 内实现 `MotV2Prototype`，模块化消融 B0→B6，仅在 dev 划分上调参，在 MOT17/MOT20 留出 val 与 DanceTrack val 做泛化验收。
3. **阶段 3（产品双实现落地）**：胜出的 `MotCore-V2` 在 Python 与 `rust/omintrack` clean-room 同步实现，保持旧 `DetectionTracker` 默认路径与既有 golden 完全不变，新增 `mot_v2` 专属等价测试与 golden。

### 2.3 MotCore-V2 核心模块（原型配置对应见 §3.4）

- 尺度归一化阻尼 KF（状态含 `cx,cy,log w,log h` 及对应速度，噪声按框像素高 `h_px` 缩放；遮挡时速度按 `exp(-dt/τ)` 阻尼衰减，协方差随间隔与残差增长）+ Mahalanobis 门控 + IoU 门控。
- 严格三池生命周期：`Tentative` / `Active` / `Lost` / `Removed`；真高低分两段匹配（低分框只延寿、不新建）+ 未确认轨确认/淘汰。
- 多原型外观记忆（K 个原型向量 + 时序老化 + 观测质量门控写入）替代单 EMA 均值坍缩。
- 轨迹感知出生抑制（TAI++：重叠 IoU 阈值拦截 + 外观极不相似的并排新目标豁免）与边际歧义延迟裁决（短期待裁决缓冲，严格因果）。
- Lost 恢复：OCR 最后观测二次关联、阻尼版 ORU 插值虚拟观测回放、有证据的挑战者重分配（严外观差阈值 + 每帧预算 + 确定性 tie-break + 冷却）。
- 相机运动补偿 GMC（稀疏光流相似矩阵后台预计算，跟踪核仅消费 2×3 矩阵并门控近零运动）。
- 系统级增量（口径 B 单列）：特权低分/被抑制候选池只延寿不生育 + 外观验证的 ROI 局部重检测找回。

## 3. 契约（跨模块接口与数据格式硬约束）

### 3.1 共享类型与坐标契约

唯一共享类型定义在 `benchmark/mot_v2_types.py`（顶层只 import 标准库与 `numpy`）：

- `DetFrame(xyxy, conf, feat_p3=None, feat_reid=None)`：
  - `xyxy`：`float32 (N,4)`，像素坐标，`x1=left, y1=top, x2=left+width, y2=top+height`（与 `run_tracking_offline.py` 完全一致的映射约定）；
  - `conf`：`float32 (N,)`；`feat_p3`：可选 `float32 (N,64)`；`feat_reid`：可选 `float32 (N,D)`；
  - `.subset(mask)` 返回子集 `DetFrame`（同步筛特征）。
- `SeqMeta(name, im_width, im_height, seq_length, frame_rate)`。
- `SequenceInput(meta, dets, gmc=None, extra={})`：
  - `dets` 长度等于 `meta.seq_length`，`dets[t]` 对应 1 起帧号 `t+1`；
  - `gmc` 若提供形状为 `(seq_length, 2, 3)`，`gmc[t]` 将 `t-1` 帧像素坐标映射到 `t` 帧像素坐标（`t>=1`），`gmc[0]` 为单位阵。
- 跟踪器协议：
  - `reset() -> None`
  - `update(dets: DetFrame, *, gmc: np.ndarray | None = None, dt: float = 1.0) -> list[tuple[int, np.ndarray, float]]`
  - 返回 `(track_id, xyxy像素np数组, score)`；`track_id` 为从 1 开始、按创建顺序递增的正整数；仅返回当前帧按配置可见的轨迹。外部适配器可将不可直接对齐的返回格式转换成此三元组列表。

### 3.2 磁盘特征/检测缓存契约（放在仓库外，默认 `G:\基准测试\_mot_v2_cache`）

目录：`<cache_root>/<dataset>/<split>/<det_key>/`

- `meta.json`：
  - `schema_version`（=1）、`dataset`（`mot17`/`mot20`/`dancetrack`）、`split`（`train`/`val`）、`det_key`、
  - `det_description`、`has_p3`（bool）、`p3_dim`（int，默认 64）、`has_reid`（bool）、`reid_dim`（int，默认 512）、`has_gmc`（bool）、
  - `created_at`（ISO8601）、`sequences`（排序后的序列名列表）、`seq_meta`（`{seq_name: {im_width, im_height, seq_length, frame_rate}}`）、`source_fingerprints`（dict，记录来源文件大小/mtime/sha 摘要等可审计信息）。
- `<seq_name>/detections.npz`：
  - `xyxy`：`float32 (N_total, 4)`（全部帧拼接）；
  - `conf`：`float32 (N_total,)`；
  - `frame_offsets`：`int64 (seq_length+1,)`，第 `f` 帧（1 起）的检测切片为 `[frame_offsets[f-1]:frame_offsets[f]]`；
  - 可选 `feat_p3`：`float16 (N_total, p3_dim)`；可选 `feat_reid`：`float16 (N_total, reid_dim)`。
- `<seq_name>/gmc.npz`（可选）：`M`：`float32 (seq_length, 2, 3)`，满足 §3.1 映射方向。
- 缓存加载器 `load_sequence` 读入时必须校验 `frame_offsets` 单调、首尾为 `0` 与 `N_total`，特征行数等于 `N_total`，并把 `feat_*` 转为 float32 供 `DetFrame` 使用。
- `benchmark/mot_v2_cache.py` 与 `benchmark/mot_v2_eval.py` **顶层禁止 import torch/cv2/ultralytics**，保证外部隔离 Python 环境（不同 numpy/torch）可直接复用它们加载同一缓存。

### 3.3 评测与划分契约

1. **TrackEval 兼容输出**：每个 tracker 输出目录 `<trackers_root>/<tag>/<seq>.txt`（`<trackers_root>/<tag>/` 平铺，不加 `data/` 子目录），每行 `frame,track_id,left,top,width,height,conf,-1,-1,-1`，`frame` 从 1 起，框裁剪到 `[0, im_width]×[0, im_height]`。
2. **TrackEval 调用**：
   - 通过 `benchmark.evaluate_trackeval.import_trackeval(None)` 导入（它带 NumPy 2 `np.float` 兼容补丁）；
   - 数据集类 `trackeval.datasets.MotChallenge2DBox`，指标 `HOTA`、`Identity`、`CLEAR`（各自 `PRINT_CONFIG=False`）；
   - `TRACKER_SUB_FOLDER=""`、`SKIP_SPLIT_FOL=True`、`DO_PREPROC=True`（与官方一致）、`CLASSES_TO_EVAL=["pedestrian"]`；
   - **绝不修改原始 GT 目录**：自定义序列集合通过 `SEQMAP_FILE=<输出运行目录>/seqmaps/<name>.txt`（首行 `name`）传入，`SEQMAP_FOLDER=None`；`OUTPUT_FOLDER` 指向独立运行输出目录。
   - 从每个 tracker 产物目录的 `pedestrian_summary.txt`（首行键、次行值）读取 `COMBINED` 指标（HOTA/AssA/DetA/IDF1/MOTA/IDSW/Frag/LocA），并从 `pedestrian_detailed.csv` 读取逐序列行；结果落盘 `metrics.json` 与 `summary.md`。
3. **Half-split（帧段半分）协议与 GT 物化**：
   - 对每条序列长度 `L`，切点 `H = L // 2`；
   - `full`：完整 1..L；`half_dev`：前 1..H 帧；`half_val`：第 H+1..L 帧。
   - **跟踪器连续从第 1 帧运行到 L 帧**（`half_val` 不冷启动），评测前将 tracker 输出与 GT 同步裁到对应帧段，并把段内帧号平移为 `1..段长`（`half_val` 所有行 `frame -= H`）。GT 侧新建派生 GT 目录：复制对应 `gt/gt.txt` 行（第 1 列 frame 同步平移），复制并改写 `seqinfo.ini` 中 `seqLength` 为段长、`imWidth/imHeight/frameRate` 不变，绝不触碰原始数据。
4. **冻结协议文件**：`benchmark/mot_v2_protocols.json`（由基建负责人或主会话维护），定义：
   - `mot17_train_frcnn_full`（7 个 `MOT17-*-FRCNN` 全序列，与历史报告可比）；
   - `mot17_train_frcnn_half_dev` / `mot17_train_frcnn_half_val`（7 个 FRCNN 序列各自前半/后半）；
   - `mot20_train_full` / `mot20_train_half_dev` / `mot20_train_half_val`（MOT20 train 下载就位后按 `seqinfo.ini` 自动解析序列集合填入，不硬猜序列编号）；
   - `dancetrack_val_full`（25 条 val 全量，仅作泛化验收，不在上面调参）。
5. **防过拟合**：超参数搜索只允许在 `*_half_dev` 或 `mot17_train_frcnn_half_dev` 上进行；`half_val`、`mot20_*`、`dancetrack_val_full` 只作验收。所有对比表必须同时报告 HOTA/AssA/DetA/IDF1/MOTA/IDSW。

### 3.4 MotV2Prototype 配置字段契约

`benchmark/mot_v2_proto/tracker.py` 提供 `MotV2Config` dataclass 与 `MotV2Prototype(config: MotV2Config | None = None, im_width: int | None = None, im_height: int | None = None)`。`MotV2Config` 必须包含下列字段名与默认值（允许额外增加字段，但不得改名/漏掉这些字段）：

- 运动（DKF）：
  `motion_type: str = "dkf"`、`vel_tau_sec: float = 2.0`、`q_pos_ratio: float = 0.05`、`q_vel_ratio: float = 0.00625`、`r_pos_ratio: float = 0.05`、`r_size_ratio: float = 0.05`、`maha_gate: float = 13.277`、`use_maha_gate: bool = True`、`nsa_conf_enabled: bool = False`、`qoe_occlusion_r_boost: float = 4.0`、`qoe_overlap_thresh: float = 0.3`
- 检测分流与匹配：
  `track_high_thresh: float = 0.5`、`track_low_thresh: float = 0.1`、`new_track_thresh: float = 0.6`、`track_buffer: int = 30`、`match_thresh: float = 0.8`、`second_match_thresh: float = 0.5`、`fuse_score: bool = True`、`cost_maha_weight: float = 0.0`、`ocm_enabled: bool = False`、`ocm_weight: float = 0.2`、`ocm_delta_t: int = 3`、`hmiou_enabled: bool = False`、`tcm_enabled: bool = False`、`tcm_weight: float = 0.1`
- 外观与多原型库：
  `appearance_source: str = "none"`（`"none"`/`"p3"`/`"reid"`/`"auto"`）、`appearance_weight: float = 0.5`、`use_adaptive_app_weight: bool = True`、`proto_bank_size: int = 4`、`proto_ema: float = 0.9`、`proto_age_decay: float = 0.995`、`app_update_min_conf: float = 0.5`、`app_update_max_overlap: float = 0.3`、`appear_thresh: float = 0.7`
- 生命周期与增强机制（各自独立可开关，用于严格消融）：
  `unconfirmed_policy: str = "next_frame"`（`"next_frame"` 为 ByteTrack 式次帧确认/淘汰，`"window"` 为窗口确认）、`tentative_window: int = 3`、`tentative_required_hits: int = 2`、`max_output_misses: int = 0`、`tai_enabled: bool = False`、`tai_iou_thresh: float = 0.65`、`tai_app_sim_thresh: float = 0.35`、`defer_ambiguous: bool = False`、`defer_margin: float = 0.08`、`defer_max_age: int = 1`、`reassign_enabled: bool = False`、`reassign_app_sim_thresh: float = 0.75`、`reassign_margin: float = 0.15`、`reassign_max_per_frame: int = 1`、`ocr_enabled: bool = False`、`ocr_iou_thresh: float = 0.3`、`oru_enabled: bool = False`、`gmc_enabled: bool = False`、`seed: int = 0`

默认 `MotV2Config()` 组合即为干净的 B0/B1 强基线候选；每个增强默认关闭以便单变量消融。代码必须确定性（不依赖 dict 无序遍历、不依赖未固定随机种子；`np.random` 若使用必须局部 `Generator(seed)`）。

补充说明（阶段 2 原型演进）：
- `MotV2Config` 新增可选字段（不改变上述原有字段默认值）：`app_fusion_mode`（`"blend"` 默认 / `"botsort_min"` / `"hybrid"`）、`app_prox_iou_min`（0.05）、`lost_app_cost_scale`（1.0）、`pass1_iou_floor`（0.1）。`appear_thresh` 已接线为外观余弦相似度触发下限；`defer_ambiguous` 已修正为延后框下一帧正常匹配/出生而不丢弃候选。
- 共识关联原型位于 `benchmark/mot_v2_proto/consensus_tracker.py`（`ConsensusMotConfig` / `ConsensusMotTracker`），交接时测试尚有两处断言待修正，详细状态与修复说明见 [mot-v2-tracker-handoff](mot-v2-tracker-handoff.md) §5 与 §6-P0。运行 `run_mot_v2_official_baselines.py` 可一键复现官方面板基线。

## 4. 维护指南

- 阶段 0~2 不改 `ai/tracker.py`、`ai/tracker_backend.py`、`rust/` 与任何既有 golden 文件；新增测试放在新文件 `tests/test_mot_v2_*.py`，且不依赖 GPU 或 `G:\基准测试` 才能通过（外部数据相关测试用 `skipif` 跳过）。
- 外部开源仓库 clone 与独立 venv 一律放在 `G:\基准测试\_external_trackers\` 或 `G:\基准测试\_venvs\`，严禁放进本仓库工作区。
- 运行大任务（下载、全量特征提取、全量基线评测）由主会话统一调度并轮询日志，子代理只做小规模 smoke 验证，避免多进程同时写同一缓存目录。
- 后续合并前按 §17 更新本文件状态头（已合入 main + PR/commit）、补齐契约修订记录并同步 `PROJECT_BIBLE.md`（§11.2、§16 等对应位置）。
## 5. 阶段 0/1 基线实测与评测口径审计（2026-12-23，开发中记录）

### 5.1 历史评测口径的三处盲区（已核实源码与缓存 meta）

1. **私有检测缓存低分截断**：`G:\基准测试\_det_cache` 下既有 YOLO 缓存（`det_yolo26s_v1` 等）生成参数均为 `conf=0.25`，实测缓存文件最小置信度为 `0.2500~0.2509`。ByteTrack 第二阶段依赖的 `0.1~0.25` 低分框、BoostTrack 的置信度补偿候选根本不在输入中。本项目已重新生成 `conf=0.03, NMS iou=0.7, classes=[0]` 的低分候选缓存。
2. **旧离线 runner 完全无外观**：`benchmark/run_tracking_offline.py` 调用 `tracker.update(dets)` 既不传 `frame` 也不注入 `reid_backend`，导致历史 MOT17/DanceTrack 评测报告中 HSV 相似度恒为常数 0.5、ReID 完全未参与。所有“外观融合权重”调优都在零外观条件下进行。
3. **官方“默认参数”内含按序列特调**：
   - BoT-SORT `tools/track.py`（`--default-parameters`）按 `seq` 名分支改写 `track_buffer`（如 `MOT17-05/06` 设 14、`13/14` 设 25）与 `track_high_thresh`（如 `12` 设 0.7、`01/06` 设 0.65）；
   - TrackTrack `utils/etc.py::set_parameters` 同样按 `vid_name` 分支设不同 `det_thr/init_thr`（如 MOT17 `01/03/12=(0.65,0.75)`、`07=(0.60,0.60)`，其余 `(0.60,0.70)`；MOT20 `08=(0.30,0.40)` 等）。
   - 因此本项目**主对比口径强制“同一数据集内全局统一参数、禁止任何按序列 if 分支”**，外部对手官方榜单分数若含按序列特调或多模型集成，只作带标注的参照列，不混作同口径公平基线。
4. **官方后过滤必须一并复刻**（已逐项从官方源码核实并在外部沙箱适配器中复刻）：
   - ByteTrack（`yolox/evaluators/mot_evaluator.py:197-198`）：`w*h > min_box_area(100)` 且 `w/h <= 1.6`；`track_thresh` 默认 0.6（Stage1 用 `score > track_thresh`，Stage2 用 `0.1 < score < track_thresh` 且 IoU 距离阈值 0.5），新轨要求 `score >= track_thresh + 0.1`，`match_thresh` 默认 0.9 为距离上限，`mot20=True` 时关闭 `fuse_score` 且官方命令用 `match_thresh 0.7`。
   - BoT-SORT（`tools/track.py:182-183` 与 `bot_sort.py:430`）：`bot_sort.py` 输出所有 `tracked_stracks`（`is_activated` 过滤被注释），官方后过滤为 `w*h > min_box_area(10)` 且 `w/h <= 1.6`；输入 N×6 格式为 `[x1,y1,x2,y2,score,1.0]`（官方 else 分支 `score = col4*col5`，第 6 列不能填 0）；全局参数 `track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7, track_buffer=30, match_thresh=0.8`（MOT20 `match_thresh=0.7`）。
   - TrackTrack（`run.py:71-76`）：`min_box_area=100`、`w/h <= 1.6`；`update` 输入为 N×(6+D) `[x1,y1,x2,y2,score,cls,feat...]`，不能传零向量特征（内部 EMA 除范数会产生 NaN 导致全部 New 轨死亡），无外观基线用所有框共享的**常单位向量**使余弦距离恒为 0。

### 5.2 外观描述子跨帧身份判别力（MOT17 真实 GT ID 配对 AUC）

测试方法：在 `MOT17-02/09` 上估计无监督固定均值向量（不接触验证序列），在完全留出的 `MOT17-04/11` GT 行人框上按时间间隔 `>=5/20/40` 帧采样“同 GT ID 跨帧对”与“异 GT ID 对”计算余弦相似度 AUC（随机配对估计同 ID 相似度高于异 ID 的概率）。结果：

| 描述子 | gap>=5 AUC | gap>=20 AUC | gap>=40 AUC | 结论 |
|---|---|---|---|---|
| YOLO26s P3 4 象限 64 维池化（原始） | 0.7496 | 0.7445 | 0.7380 | 弱外观线索，通道相邻平均压缩损失大 |
| YOLO26s P3 固定均值白化（跨序列均值） | 0.7303 | 0.7204 | 0.7143 | 均值偏移未提升跨序列 AUC |
| YOLO26s P3 逐帧均值白化 64 维 | 0.7460 | 0.7402 | 0.7283 | 逐帧去均值随当帧人数改变坐标原点，不满足子集行不变性 |
| YOLO26s P3+P4 全维拼接原始（补充测试） | 0.7839 (gap>=5) | 0.7780 (gap>=20) | - | 仍远低于专用 ReID（COCO 检测特征非身份判别训练） |
| OSNet-x0.25（MSMT17 预训练 ONNX，512 维） | **0.9171** | **0.9164** | **0.9144** | 强外观线索，选作主外观缓存 |

补充工程事实：本地 `models/osnet_x0_25_256x128_msmt17.onnx` 原导出固定 `batch=1` 且 Reshape 常量写死 `[1,128]`；`build_mot_v2_caches.py::ensure_dynamic_osnet` 修正输入/输出 `dim_param` 与 Reshape 常量 `-1` 并清理 value_info 后，CPU EP batch=32 吞吐约 1800 crops/s，且与原静态 batch=1 输出**最大绝对误差 0.0（逐位一致）**。缓存中仅对 `conf >= osnet_min_conf(0.1)` 的框写 OSNet 向量，其余行保持零向量（`AppearanceMemory`/原型按范数 `<1e-8` 跳过），符合 BoT-SORT 等只在高分候选使用 ReID 的事实。

### 5.3 统一全局参数官方强基线榜（MOT17 train 公开 FRCNN，`half_dev` 前 50% 帧）

输入完全相同的官方公开 `det.txt` 框；所有 tracker 全局统一参数（禁用官方按序列特调分支）；官方原版代码在仓库外 `G:\基准测试\_external_trackers` 以独立子进程隔离运行（自带 `cython_bbox` NumPy 等价垫片、FastReID 缓存特征注入垫片、缓存 GMC 注入适配器）。TrackEval COMBINED：

| 方法（全局统一参数） | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag | 备注/偏差声明 |
|---|---|---|---|---|---|---|---|---|
| **官方 TrackTrack + 同一份 OSNet** | **53.96** | **62.96** | 46.45 | **61.97** | 51.37 | **186** | 549 | 全局 `det_thr=0.6, init_thr=0.7, match_thr=0.7, tai_thr=0.55, min_len=3, max_time_lost=60`；缓存 GMC；**`dets_95=dets`（未提供额外 NMS 0.95 候选池，`dets_del` 为空）**；未跑 AFLink/gb 离线后处理 |
| 官方 TrackTrack（无外观常向量） | 53.58 | 62.12 | 46.43 | 61.26 | 51.37 | 231 | 582 | 同上，仅外观置常向量（代价常数项偏移） |
| 官方 BoT-SORT + 缓存 GMC + 同一份 OSNet | 53.64 | 61.63 | **46.92** | 60.87 | **51.77** | 293 | 520 | `track_high_thresh=0.6, new=0.7, buffer=30, match=0.8, prox=0.5, app=0.25`；GMC 用缓存 `gmc.npz` |
| 官方 BoT-SORT（纯运动，无 GMC） | 52.63 | 59.53 | 46.81 | 59.43 | 51.43 | 443 | 543 | `cmc_method="none"` 单位阵桩 |
| 官方 ByteTrack | 52.07 | 59.25 | 46.00 | 59.53 | 51.27 | 308 | 498 | 官方默认 `track_thresh=0.6, match_thresh=0.9, buffer=30` |
| 官方 OC-SORT（`use_byte=True`） | 52.03 | 59.57 | 45.67 | 58.84 | 50.14 | 303 | 495 | `det_thresh=0.4` 等 README 共享参数；`use_byte=True` 为附加变体 |
| 官方 OC-SORT（默认 `use_byte=False`） | 51.67 | 59.10 | 45.37 | 58.18 | 49.95 | 289 | 459 | 同上默认 |
| Ultralytics TrackTrack（8.4.148，关 ReID/GMC） | 52.70 | 60.65 | 45.99 | 59.45 | 50.62 | 307 | 511 | Ultralytics 内置实现参照，非官方 repo 代码 |
| Ultralytics BoT-SORT（关 ReID/GMC） | 52.35 | 59.27 | 46.51 | 59.01 | 51.26 | 366 | 504 | 同上 |
| 现有 VDP `DetectionTracker`（ukf, rust, 零外观） | 44.57 | 45.83 | 43.65 | 51.07 | 46.56 | 672 | 808 | 当前线上参考内核 |
| 原型 V1 初版最好配置（`H_gmc`） | 52.55 | 59.87 | 46.33 | 59.62 | 51.27 | 399 | 516 | 已显著超 VDP（+7.98 HOTA），尚低于官方 TrackTrack 完全体 |

### 5.4 对下一代内核的关键设计启示（实测与源码交叉验证）

1. **瓶颈在关联稳定性而非检测召回**：最强官方 TrackTrack 的 DetA（46.45）与原型 V1（46.33）几乎持平，但 IDSW 仅 186（原型 399），AssA 62.96 对 59.87。胜负手是降低错误换 ID 与轨迹碎裂。
2. **互为最优共识剥离（Mutual-Best Peeling）是 TrackTrack 的核心机制**：官方 `iterative_assignment` 实际未使用匈牙利（`linear_assignment` 注释掉），而是反复查找双方互为 `argmin` 且 `cost < thr` 的配对，成交后移除行列、阈值按 `reduce_step=0.05` 递减继续撮合，避免匈牙利在争抢场景强行配对妥协对。我们的 `ConsensusMotTracker` 将其作为可切换的 `assoc_mode="consensus_peel"`（与 `"hungarian"` 共用同一代价矩阵做受控对照），并叠加自主的多原型置信度外观与外观豁免 TAI。
3. **GMC 在运动机位序列收益巨大**：缓存 `gmc.npz` 统计表明 MOT17 `05/10/11/13` 为强相机运动序列（非单位阵比例 87%~99%，平均平移 5~13px/帧），`02/04/09` 基本静止（单位阵比例 >76%）。原型开 GMC 后在 `MOT17-05` 比 ByteTrack +5.06 HOTA、`10` +3.36。GMC 必须默认纳入候选对比并公平提供给对手。
4. **P3 原生特征在 COCO YOLO26s 上身份判别力弱于 OSNet**（§5.2 实测），故第一阶段主打 OSNet 外观缓存（口径 A 下各 tracker 共享同一向量），P3 作为后续轻量辅助线索另测。

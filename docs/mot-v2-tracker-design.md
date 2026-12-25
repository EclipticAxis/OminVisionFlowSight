# MotCore-V2 多目标跟踪内核重构与开源标杆超越计划

> **版本**：0.6.0（2026-12-25）
> **范围**：`benchmark/mot_v2_proto/consensus_tracker.py`（新增默认 `"inherit"`/`False` 的结构开关 `mature_pool_mode`、`confirm_mode`、`tentative_low_match` 及窗口参数 `tentative_max_misses`/`tentative_window`，`_build_cost`/`_match_pool` 新增默认 `None` 的 `no_app_on_low_override`；默认逐位保持历史）、新增测试 `tests/test_mot_v2_struct_isolation.py`（10 项）、本文件、`docs/dancetrack-train-dev-blind-protocol.md`、`docs/mot-v2-tracker-handoff.md`、`PROJECT_BIBLE.md`（`ai/`、`rust/`、`visioncore/` 与既有 golden 零改动；`kalman.py` 未改）
> **状态**：开发中（分支 `codex/mot-v2-tracker`，未合入 main；标准全套件 `venv\Scripts\python.exe -m pytest tests/` 实测 **2259 passed, 2 skipped**；P3 产品落地**仍未触发**。DanceTrack `train` 隔离 dev/盲测阵地保持 20 `dev` / 20 `blind_reserved` 密封；首轮固定面板及后续四轮双 dev 网格（2⁴ 全因子、低分非对称融合、选项 A 既有结构开关、B-算法关联结构重构）**全部未过各自预注册晋升门**（`blind_candidate=null` / `selected_tag=null`），盲测 20 序列保持 100% 零暴露。按预注册 `no_escape` 条款已停止自动追加 dev 网格，最新契约与结果见本文 §14 及 [dancetrack-train-dev-blind-protocol](dancetrack-train-dev-blind-protocol.md) 1.4.0）
> **交接说明**：2026-12-23 暂停交接时的历史背景、外部沙箱位置与踩坑备忘见 [mot-v2-tracker-handoff](mot-v2-tracker-handoff.md)（2026-12-24 续作结果持续回填该文件）；最新字段/缓存/评测契约与实测分数以本文档为准。


## 1. 目标与背景

项目现有跟踪器 `DetectionTracker`（Python UKF 族 + Rust omintrack）在工程吞吐与双端等价性上已较成熟，但在 MOT 关联质量上与主流开源在线跟踪器存在显著差距：

- 同输入摸底（2026-12-23，TrackEval `COMBINED`，关 ReID/GMC，Ultralytics 8.4.148 YAML 默认参数摸底口径，非对手官方调优参数）：MOT17 train FRCNN 7 序列公开检测下本仓库默认 UKF HOTA=39.61 / AssA=37.65 / IDSW=1131，ByteTrack 47.32 / 50.64 / 720；DanceTrack val 6 序列子集同一 YOLO26s 缓存下本仓库 HOTA=27.65 / AssA=12.66 / IDSW=813，TrackTrack（关 ReID/GMC）44.18 / 28.19 / 230。
- 根因：滤波观测噪声 R 在归一化尺度下过大、UKF α=1e-3 权重相消、预测滞后触发严 IoU 门控失败；缺现代轨迹状态机（tentative/confirmed/lost）与新生轨迹重复抑制（TAI）；`cascade` Stage 1 quirk 破坏高低分分流；现有离线 runner 不传 `frame`/`reid_backend`，历史 MOT 报告全部在零外观条件下测得。

旧 MOTChallenge 网站已于 2026-04-16 转为静态存档，但这不等于 MOT20 官方评测终止：**MOTChallenge-20 已迁移至 [CodaBench 竞赛 10050](https://www.codabench.org/competitions/10050/)**，2026-12-24 经页面及公开 API 复核，`Testing Phase` 为 `Current`、`end=null`。MOT17/MOT20 test GT 仍不公开，因此日常调参与本地可验证目标继续基于 **train 的固定划分协议** 与外部泛化集；MOT20 test 只作为最终冻结后的官方盲测，严禁把未验证的 test 推算值当作本地实测成绩。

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
  - `created_at`（ISO8601）、`sequences`（排序后的序列名列表）、`seq_meta`（`{seq_name: {im_width, im_height, seq_length, frame_rate}}`）、`source_fingerprints`（dict，记录来源可审计信息）。
- **缓存构建指纹与断点写入契约（0.2.0 修订）**：
  - 新构建的 `source_fingerprints[seq]` 统一含 `feature_imgsz`（P3 特征提取所用 YOLO 前向分辨率）、`feature_model`、`seqinfo`、`seqLength_full`、`partial_max_frames`、`osnet_min_conf`、`p3_centering`；`private` 额外记录 `det_conf`/`det_nms_iou`（数值），`public` 两项为 `null`（public 框原样来自 `det/det.txt`，不经私有 `conf/iou` 过滤，但 P3 特征从共享 `feature_imgsz` 前向图 ROIAlign 提取）。
  - 历史缓存（2026-12-23 及更早构建，含 MOT20 `MOT20-01`）的 `source_fingerprints` 可能没有 `feature_imgsz`；MOT20 `public-frcnn` 与 `yolo26s_i1600_c03` 的 `MOT20-01` 已核对构建脚本与目录时间戳均出自同一次 `--imgsz 1600` 运行。
  - **断点续跑只写 `need=True` 的目标**：`pending_write_targets` 过滤后，已完成（`need=False`）目标的 `detections.npz` 与 `gmc.npz` 绝不重写（防止覆盖写时以 `gmc=None` 清掉已有 `gmc.npz`）。`meta.json` 的 `has_gmc` 必须等于 `sequences` 中**所有序列目录均存在 `gmc.npz`**，禁止粘滞的 `old_flag or current_flag`。
- **公开置信度语义审计契约（0.2.0 新增）**：除结构校验（`load_sequence` 的 offsets/形状/meta 一致）外，公开 `det.txt` 的 score（第 7 列）在写入 public 缓存前必须通过 `validate_public_conf_scores` 语义检查：样本数 `>=10` 时，若唯一值不超过 2 个且全部等于 `0.0`/`1.0`（典型为上游把浮点 score 用 `int()` 截断），直接抛 `ValueError` 拒绝生成缓存（正常低置信度浮点分布不会误伤）。2026-12-24 实测本地 MOT20 原始公开 `det/det.txt` 即中此毒（详见 §9.1），对应 `public-frcnn` MOT20 缓存与结果目录已写入隔离警告文件。
- **特征构建线程契约（0.2.0 新增）**：`BatchedOSNetExtractor` 的 ORT `SessionOptions` 必须显式设置 `intra_op_num_threads`（`cpu_threads` 参数非 `None` 时取该正整数并校验 `>0`；默认 `None` 取 `available_cpu_count()` 进程亲和性可用逻辑核数）与 `inter_op_num_threads=1`，禁止把 `0`（物理机默认线程池）直接用于绑核受限进程。`build_mot_v2_caches.py` 启动时同时调用 `torch.set_num_threads(available_cpu_count())`，并暴露 CLI `--osnet-threads` 显式覆盖。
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
5. **防过拟合（0.2.0 收紧并澄清）**：MotCore-V2 超越计划的**选参/调参只允许在 `mot17_train_frcnn_half_dev`**（`mode=half_dev`、MOT17 `train` 7 条 FRCNN 前半段）上进行；`half_val`、全部 MOT20 划分（含 `mot20_train_half_dev`）、`dancetrack_val_full` 与 `full` 序列一律只作一次性盲测/泛化验收。注意 `mot_v2_protocols.json` 中 `mot20_train_half_dev.tuning_allowed=true` 是早期通用 schema 元数据（代码仅校验其为 bool，不强制执行），本计划执行层明确不依据 MOT20 调整任何超参；交接文档 §1.1 曾写“只有 `mot17_train_frcnn_half_dev` 的 `tuning_allowed=true`”与 JSON 实际值不符，以此处执行纪律为准。盲测验收时对手的参数也必须是在 `half_dev` 上锁定的同一组全局参数（严禁在 `half_val` 上给对手二次调参），且 `external_results` 必须指向未裁切的 `external_full` 全序列输出（`half_val` 依赖第 1 帧起的连续状态，不能把已裁成 `half_dev` 的输出行二次过滤）。所有对比表必须同时报告 HOTA/AssA/DetA/IDF1/MOTA/IDSW。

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
- 共识关联原型位于 `benchmark/mot_v2_proto/consensus_tracker.py`（`ConsensusMotConfig` / `ConsensusMotTracker`），两处错误测试断言已于 2026-12-24 修正（出生当帧 `history_count=1, misses=0, state='new'` 不输出、次帧空帧才触发 `strict_new_removal`；共识剥离阈值只降不升），`tests/test_mot_v2_consensus.py` 全部通过。

#### 3.4.1 `ConsensusMotConfig` / `ConsensusMotTracker` 字段与行为契约（0.2.0 固化）

构造函数：`ConsensusMotTracker(config=None, im_width=None, im_height=None, fps=30.0)`，实现 `reset()` 与 `update(dets, *, gmc=None, dt=1.0) -> list[(track_id, xyxy float32, score)]`。`benchmark/mot_v2_proto/__init__.py` 同时导出 `ConsensusMotConfig` 与 `ConsensusMotTracker`；`run_mot_v2_ablation.py` 的 `tracker_type="consensus_mot"` 按 `ConsensusMotTracker(ConsensusMotConfig(**params), meta.im_width, meta.im_height, fps=meta.frame_rate)` 构造，并在 `half_dev` 模式只喂第 `1..H` 帧（因果切片等价），`half_val`/`full` 从第 1 帧连续跑到第 L 帧后再裁切。

| 分组 | 字段与默认值 | 精确契约 |
|---|---|---|
| 运动与滤波 | `vel_tau_sec=5.0, q_pos_ratio=0.05, q_vel_ratio=0.00625, r_pos_ratio=0.05, r_size_ratio=0.05, nsa_conf_enabled=False, use_maha_gate=False, maha_gate=13.277` | 内部 `ScaleDampedKalman` 时间常数按 `vel_tau_sec*fps` 帧传入；`nsa_conf_enabled=True` 时以检测置信度缩放观测噪声；`w_maha>0` 或 `use_maha_gate=True` 才计算马氏距离 |
| 尺度动力学消融开关（0.4.0 新增） | `scale_q_unit_fix=False, scale_q_size_ratio=0.03, scale_vel_tau_sec=0.0, nonactive_scale_vel_zero=False` | **默认全关时与 0.3.x 行为逐位一致**（`np.array_equal` 单测 + 35 个真实 `half_dev` 输出 txt SHA-256 与 Round-2 完全一致验证）。`ScaleDampedKalman` 状态为 `[cx, cy, log w, log h, vx, vy, vlogw, vlogh]`：① 默认 `scale_q_unit_fix=False` 保留历史量纲 bug（`Q` 的 log 尺寸位置分量 `q[2],q[3]` 用像素尺度 `std_pos = q_pos_ratio*h_px*sqrt(dt)*(1+0.1*miss_count)`）；`scale_q_unit_fix=True` 时改用无量纲 `std_size = scale_q_size_ratio*sqrt(dt)*(1+scale_q_miss_boost*max(miss_count,0))`（KF 层 `scale_q_miss_boost=0.1`），像素分量不变。② `scale_vel_tau_sec > 0` 时按 `scale_vel_tau_sec*fps` 帧独立构造尺度速度转移块 `A[p,v]=tau_s*(1-exp(-dt/tau_s))`、`A[v,v]=exp(-dt/tau_s)`（仅 `_LW,_VLW` 与 `_LH,_VLH` 两对），`<=0`（默认 0.0）沿用 `vel_tau_sec*fps`。③ `nonactive_scale_vel_zero=True` 时，`ConsensusMotTracker.update` 对 predict 前 `tr.state != "tracked"`（New 未成熟或 Lost）的轨迹传 `nonactive=True`，KF 在 `A @ x` 前清零 `x[_VLW]=x[_VLH]=0`（只清尺度速度均值、不动 P 与像素速度）；`nonactive_scale_vel_zero=False`（默认）忽略该标志。ORU 回放分支 `kf.predict(dt)` 不传 `nonactive`，保持原默认。`tests/test_mot_v2_consensus.py` 与 `tests/test_mot_v2_scale_dynamics.py` 锁定默认值与公式 |
| 低分外观融合模式（0.5.0 新增） | `low_app_fusion_mode="inherit", low_app_max_angle_dist=0.5` | **默认 `"inherit"` 与历史逐位一致**（统一由 `_combine(av)` 闭包计算，实测跨域锚点 55 个 txt 及线性 `lin_l2_w05` 20 个 txt SHA-256 全部逐字节复现）。① `"min_only"`：仅低分列取 `min(c_base, emb_cost)`，`c_base` 为低分不含外观的原代价、`emb_cost = clip(d_app + penalty_low, 0, 0.999999)` 且非 `gate` 或无有效外观边恒 `1.0`——外观只降低或不改变低分代价、绝不抬高；高列等于 `c_base`；非 `"inherit"` 模式忽略 `no_app_on_low`。② `"gated_min"`：在 `min_only` 上叠加方向门，仅 `d_angle <= low_app_max_angle_dist` 的低分对取 `min`，其余回退 `c_base`（`w_angle==0` 时 `d_angle` 只用于门控不进入代价加权和）。非 `"inherit"` 非法值在 `_build_cost` 抛 `ValueError`。实验结论：`min_only`/`gated_min` 因扰动 `consensus_peel` 互最近邻 `argmin` 排序导致两域 IDSW 暴涨被强烈证伪（见专项协议 §7） |
| 关联池隔离与确认结构开关（0.6.0 新增） | `mature_pool_mode="inherit"`（`"inherit"`/`"active_first"`/`"active_first_low_app"`）、`confirm_mode="inherit"`（`"inherit"`/`"windowed"`）、`tentative_max_misses=1`、`tentative_window=4`、`tentative_low_match=False` | **默认全为 `"inherit"`/`False` 时与历史逐位一致**（10 项合成单测 `np.array_equal` + 200 组随机 legacy 配置 12,000 帧跨模块对拍零位差 + 真实 dev 220 次 txt SHA-256 逐字节复现）。① `mature_pool_mode` 非 `"inherit"` 时忽略 `low_conf_mode`，把 `mature` 按帧首 `misses==0`（Active）与 `misses>0`（Lost）拆成两个互斥池：Stage A `active_mature` 配全部 `high+low`（`apply_penalty_low=True`），Stage L `lost_mature` 只配 Stage A 未登记的剩余 `high+low`；`"active_first_low_app"` 在 Stage L 传 `no_app_on_low_override=False` 使 Lost 池低列开启外观（仍加 `penalty_low`），Active 池不变。② `confirm_mode="windowed"` 忽略 `strict_new_removal`：未成熟轨记录不可变 `birth_frame`，`age = frame_idx - birth_frame + 1`，收尾步对仍未成熟者未匹配则 `misses += 1`，当 `age >= tentative_window` 或 `misses > tentative_max_misses` 删除（成熟轨始终沿用原 `track_buffer` 规则）。③ `tentative_low_match=True` 时 `new_pool` 先按原逻辑配剩余 `high_ids`（T1），再由未匹配的 `rem_new` 配剩余 `low_ids`（T2，`penalty_low` 生效，不抢已匹配 det）；`False` 走原块逐字不变。④ `no_app_on_low_override` 非 `None` 仅允许 `low_app_fusion_mode="inherit"`，否则在 `_build_cost` 与 `_match_pool`（含空输入）抛 `ValueError`；非法 `mature_pool_mode`/`confirm_mode` 及 `windowed` 下负参数首帧即抛 `ValueError`。契约测试 `tests/test_mot_v2_struct_isolation.py`；双 dev 实测全部未过晋升门（见 §14 与专项协议 §9） |
| 检测分流与寿命 | `track_high_thresh=0.6, track_low_thresh=0.1, birth_conf_thresh=0.7, track_buffer=60, min_track_len=3, strict_new_removal=True, max_output_misses=0` | 高分池为 `conf >= track_high_thresh`，低分池为 `track_low_thresh <= conf < track_high_thresh`；新生轨只从高分池且 `conf >= birth_conf_thresh` 出生（有效出生下限为 `max(track_high_thresh, birth_conf_thresh)`）；`history_count` 为累计匹配次数（含出生），`history_count >= min_track_len` 即永久成熟；未匹配轨在统一收尾处恰好 `misses += 1` 一次，未成熟轨 `strict_new_removal=True` 时次帧未匹配即删除；丢失轨 `misses > track_buffer` 删除；只输出 `state == "tracked" and misses <= max_output_misses` |
| 关联引擎 | `assoc_mode="consensus_peel", init_match_thr=0.70, reduce_step=0.05` | `consensus_peel` 与 `hungarian` 共用 `_build_cost` 的同一 `cost, gate`。`hungarian`：`linear_sum_assignment` 后过滤 `gate and cost <= init_match_thr`，忽略 `reduce_step`。`consensus_peel`：`_consensus_peel` 每轮接受互为 `argmin` 且 `gate` 为真、`cost < thr` 的对（`np.argmin` 并列取索引最小，确定性），移除成交行列后 `thr -= reduce_step`（`reduce_step == 0` 保持固定阈值继续剥到无新对） |
| 代价权重与门 | `w_iou=0.5, w_app=0.5, w_conf=0.1, w_angle=0.0, w_maha=0.0, normalize_cost_weights=True, hmiou_strength=1.0, iou_min_gate=0.1, angle_dt=3` | 几何 `d_geo = 1 - iou*((1-hmiou_strength) + hmiou_strength*h_ratio)`（`hmiou_strength=0` 为纯 2D IoU）；外观 `d_app = clip(1-sim,0,1)`；置信趋势 `d_conf`；角度 `d_angle`；马氏 `d_maha = min(m2/maha_gate,1)`。`normalize_cost_weights=True` 按每对有效线索权重和归一化，缺外观对自动回退纯几何量纲；硬门 `iou >= max(iou_min_gate, extra_iou_floor)` 及可选马氏门（`m2 <= maha_gate or iou >= 0.5` 豁免）；无效边 `cost=1, gate=False` |
| 低分模式 | `low_conf_mode="mixed_penalty", penalty_low=0.2, second_iou_min=0.5, no_app_on_low=True` | **`penalty_low` 只在 `mixed_penalty` 生效**（成熟轨含 `tracked`+`lost`，高低分合并匹配，低分列加罚）；**`second_iou_min` 只在 `two_stage` 的 Pass B 生效**（Pass A 成熟轨×高分不罚低分；Pass B 上一帧 `misses==0` 的未匹配成熟轨×低分，IoU 下限 `second_iou_min`）。做 `penalty_low` 或 `second_iou_min` 消融时必须与对应模式配对，脱离模式的配置是恒等空操作 |
| 外观与多原型库 | `appearance_source="reid"`（`none/p3/reid/auto`）、`proto_bank_size=4, proto_ema_base=0.95, proto_lr_scale=4.0, proto_merge_sim=0.85, proto_age_decay=0.995, app_update_min_conf=0.2, app_update_max_ioa=0.35, app_update_on_low=False` | 每轨 `_ProtoBank` 保持单位 L2 原型；余弦 `>= proto_merge_sim` 时按 `lr=clip(lr_scale*(1-ema_base)*conf, 0.005, 0.5)` EMA 合并，否则库未满新增、库满替换最久未更新槽位；写入门为 `conf >= app_update_min_conf` 且与更高分检测的最大 IoA `<= app_update_max_ioa`（低分写入另受 `app_update_on_low` 控制）；匹配相似度带 `age_decay` 时间衰减，TAI 豁免用不衰减的 `raw_max_sim_vec` |
| 出生 TAI 与恢复 | `tai_enabled=True, tai_iou_thresh=0.55, tai_app_exempt_sim=0.45, tai_active_only=False, ocr_enabled=False, ocr_iou_thresh=0.3, oru_enabled=False, gmc_enabled=True` | TAI 在 `_apply_matches` 之后按 `(-conf, det_idx)` 顺序处理剩余高分候选：候选与池内轨 `IoU >= tai_iou_thresh` 默认拦截出生，除非候选特征有效且与**每个**重叠轨的 `raw_max_sim` 都 `< tai_app_exempt_sim`（任一重叠轨无外观库则不可豁免；`tai_app_exempt_sim=0.0` 永不豁免 = 纯 IoU TAI）。`tai_active_only=False`（默认，向后兼容）池为全部 `self.tracks`（含 `lost` 轨的预测框）；`tai_active_only=True` 池为 **`misses == 0 and state in ("tracked","new")`**（含循环内刚追加的新生轨，因此候选间 NMS 仍生效），精确排除 `lost` 轨与 `strict_new_removal=False` 下未匹配新生轨的预测鬼影框——对应官方 TrackTrack `init_tracks` 只取 `TrackState.Tracked or New` 的真实实现（官方 `track_aware_nms` 同时排除 `Lost`，并做候选间 NMS）。`ocr_enabled` 在主关联后对已丢失成熟轨按 `last_obs` IoU 贪心恢复；`oru_enabled` 对 `misses>0` 匹配轨恢复快照重放预测/虚拟观测插值；`gmc_enabled` 且传入 `M` 时先变换 KF 与观测历史 |
| 确定性与测试锁定 | 全模块无随机源，所有排序/并列按索引或 `track_id` 升序 | `tests/test_mot_v2_consensus.py` 用 `EXPECTED_CONFIG_FIELDS` 锁定上述默认值；`tai_active_only=False` 的默认轨迹与扩展前 SHA-256 逐字节一致（跨进程池验证）；尺度动力学开关默认值由 `tests/test_mot_v2_scale_dynamics.py` 用 `np.array_equal` 逐位对拍锁定，且预注册实测锚点 35 个 txt 与 Round-2 SHA-256 完全一致 |

## 4. 维护指南

- 阶段 0~2 不改 `ai/tracker.py`、`ai/tracker_backend.py`、`rust/` 与任何既有 golden 文件；MotCore-V2 测试放 `tests/test_mot_v2_*.py`，纯合成测试不依赖 GPU 或 `G:\基准测试` 即可通过（依赖真实模型/GPU 的用例必须 `skipif` 或在 CPU 可跑），GUI/Qt 生命周期测试放在既有对应测试文件（Qt 会话隔离契约见 [qt-animation-lifecycle-safety](qt-animation-lifecycle-safety.md)）。
- 外部官方基线参数网格用 `benchmark/run_mot_v2_official_grid.py --spec <json> [--resume]`：只通过 `ThreadPoolExecutor` + `subprocess.run` 调 `G:\基准测试\_external_trackers\runner\run_external*.py` 白名单 adapter，主进程顺序调一次 `run_trackeval_for_tags`；`reuse` 目录只读、`resume=True` 仅当 `mot_v2_job_spec.json` 参数精确相等且全序列输出齐全才跳过；输出 `leaderboard.md/csv`（按 HOTA 排序展示，但选参纪律按 §3.3 综合 HOTA/AssA/DetA/IDF1/MOTA/IDSW）与五维 `pareto_summary.json`。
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


---

## 6. P0 收尾、原生崩溃根因证伪与工程契约修复（2026-12-24）

### 6.1 共识原型测试修正与并行消融接入（P0.1 / P0.2）

- `tests/test_mot_v2_consensus.py` 两处错误期望已修正并全绿：
  1. `test_single_frame_noise_removed_strict`：出生当帧噪声轨符合契约留在 `self.tracks`（`history_count=1, misses=0, state='new'`，`state != 'tracked'` 所以**不输出**，`noise_out == []`），补跑一帧空帧后才触发 `strict_new_removal` 删除，成熟轨则保留且 `misses=1`。
  2. `test_consensus_peel_vs_hungarian`：原矩阵 `[[0.55,0.90],[0.90,0.50]]` 在 `init_thr=0.6` 下两对都互为最优且 `<0.6`，第一轮本就应成交两对；交接建议的 `0.68` 矩阵在 `reduce_step=0.05` 下也过不了第二轮 `0.55` 阈值。现改为显式验证：阈值只降不升时超阈值对恒拒（`cost3` 在 `reduce_step ∈ {0.2, 0.05, 0.0}` 下结果恒为 `{(0,0)}`），并用 `cost4` 精确锁定“第一轮成交 `(0,1)`、第二轮成为互为最优 `(1,0)`，大步长 `0.2` 拒 / 固定阈值 `0.0` 收”的轮次行为。
- `benchmark/mot_v2_proto/__init__.py` 导出 `ConsensusMotConfig, ConsensusMotTracker`（`__all__` 同步）；`benchmark/run_mot_v2_ablation.py` 新增 `tracker_type == "consensus_mot"` 分支（按 `meta.im_width/im_height/frame_rate` 透传构造），并新增合成间谍 tracker 分发单元测试与未知类型白名单拒绝断言。

### 6.2 全套件 `0xC0000005` 原生崩溃核查（P0.5，推翻“纯 GC 时机”猜测）

完整契约、实验矩阵与维护指南见 [qt-animation-lifecycle-safety](qt-animation-lifecycle-safety.md)（1.0.0），本节只记结论：

1. **交接的“纯循环 GC 时机改变”判断被反证实验否定**：注入 `gc.disable()` 插件后，原崩溃组合仍 100% 复现 `0xC0000005`（退出码 `-1073741819`）；排除 GPU/torch 文件仍崩。
2. **两个真实根因**：
   - `test_squircle.py` 的 `module` 级 `QGuiApplication` 不查 `.instance()` 且在模块结束于会话中途析构（前面 `test_mot_v2_bench_infra.py` 进程内导入 trackeval/scipy/OpenBLAS 改变了原生堆布局后，Qt offscreen 插件析构路径访问非法指针）；
   - 修复会话中途析构后，又暴露出 `gui/animations.py` 真实的生产级生命周期缺陷：动画 `finished` / `singleShot` / `valueChanged` 闭包在父窗口 `deleteLater()` 后触碰已析构的 C++ `effect/widget/anim`（PyQt6 槽内未捕获异常会转为 `0xC0000409` fastfail，析构中途解引用则直接 `0xC0000005` 访问冲突）。
3. **修复（均含测试）**：`gui/animations.py` 统一 `sip.isdeleted` 存活守卫（存活路径行为不变）；`tests/conftest.py` 新增 session 级 `_shared_qapp`（完整 `QApplication`、全局保活到解释器退出），`test_squircle.py` 与 `test_sidebar_options_animation.py` 的 `qapp` 委托复用；`sidebar` 的 `window` teardown 在本模块内同步冲刷 `DeferredDelete`。
4. **全套件实测**：P0.5 初次修复验证时为 `2206 passed, 2 skipped`；补入 `tai_active_only` 与 ORT 线程契约用例后的**全套件最终复跑**为标准命令 `venv\Scripts\python.exe -m pytest tests/ -q` 实测 `2210 passed, 2 skipped in 74.52s`，补入 `validate_public_conf_scores` 守卫测试后的**最终全量复跑为 `2211 passed, 2 skipped in 63.16s`，EXIT=0**，零原生访问冲突。跟踪器专项 `pytest tests/test_tracker_rust_equivalence.py tests/test_tracker_snapshot.py` 显式单跑 **`32 passed in 1.65s`**（`ai/tracker.py`、`ai/tracker_backend.py`、`rust/` 与全部 golden 未改动）。注意不要在父 pytest 上加孤立 `-X utf8`：`test_visioncore_e2e_evidence.py` 用 `subprocess.run(text=True)` 按父 locale 解码子进程输出，父加 `-X utf8` 而 venv `sys.executable` 子进程不继承该 flag 时会导致 GBK 中文输出被按 UTF-8 解码失败（与跟踪器无关）。

### 6.3 缓存断点写入保护与 ORT/torch 亲和线程修复（P0.3 工程加固）

- **断点重写 bug 修复**：原 `build_mot_v2_caches.py` 在部分目标 `need=False` 时仍调用 `save_sequence_cache(..., gmc=None)` 覆盖写，会删除已完成缓存的 `gmc.npz` 并留下粘滞的 `has_gmc=True`。现抽出纯函数 `pending_write_targets` 只写 `need=True` 目标，`has_gmc` 按 `sequences` 全部序列 `gmc.npz` 实际存在计算，并给指纹补 `feature_imgsz`/`feature_model`/`det_conf`/`det_nms_iou`（public 后两者为 `null`，表示原始 `det.txt` 未按私有 conf 过滤）。实测中该修复真实拦截了一次“仅 public `MOT20-01` 目标缺 `gmc.npz` 而 private 已完整”的局部补建：private `MOT20-01/detections.npz` 保持原始 mtime 未被重写。
- **ORT CPU EP 线程超订根因与修复**：`BatchedOSNetExtractor` 原先不传 `SessionOptions`，ONNX Runtime 按物理机 `os.cpu_count()=24` 创建 intra-op 线程池；当进程用亲和性限制在 2 个逻辑核时，24 线程自旋争用导致严重退化——实测在 2 物理核绑核上默认 `intra_op=0` 跑 35 个 batch32 超过 **150 秒仍未完成**，而 `intra_op=1` 为 **387 crops/s**、`intra_op=2` 达 **738 crops/s**（超订到 4 线程反而降到 243 crops/s）。修复：
  - 新增纯 stdlib `available_cpu_count()`（Windows `GetProcessAffinityMask` / POSIX `sched_getaffinity`），`BatchedOSNetExtractor` 新增 `cpu_threads`（默认 `None` = `available_cpu_count()`），SessionOptions 固定 `intra_op_num_threads=cpu_threads, inter_op_num_threads=1`，非正数 `cpu_threads` 抛 `ValueError`；
  - `build_mot_v2_caches.py` 启动时执行 `torch.set_num_threads(available_cpu_count())` 并支持 `--osnet-threads` 覆盖与启动日志回显（`cpu_threads` / `torch_threads`），测试锁定 SessionOptions 与异常契约。

---

## 7. 官方对手扩展网格与 A2 高分辨率检测真相（P0.4，全部 half_dev）

为支持大规模对手参数搜索而无需依赖 `%TEMP%` 一次性脚本，新增仓库内工具 `benchmark/run_mot_v2_official_grid.py`（契约见 §4 与模块 docstring）：外部官方代码只通过 `ThreadPoolExecutor` + `subprocess.run` 调仓库外 runner，支持参数精确匹配的 `resume`、`reuse` 既有全序列输出（只读复用并在同一 GT 切分下统一重新跑 TrackEval，绝不混用旧指标文件）与五维 Pareto 非支配集计算；提供纯 mock 单元测试覆盖校验、命令构造、断点/复用、`half_val` 帧号平移和 Pareto。

### 7.1 A2 原始检测“置信度-召回”天花板诊断（解释 A2 默认 HOTA 反低于 A1）

用正式 `run_trackeval_for_tags`（含 TrackEval 类别/ignore/IOU 预处理）把 A1 `public-frcnn` 与 A2 `yolo26s_i1440_c03` 的原始检测框按不同 `conf` 阈值截断（每框独立 track_id，因此只读取**与 ID 无关**的检测召回/精度与 `CLR_TP/FN/FP`；HOTA/AssA 在该构造下无意义故不报告）：

| tag | DetRe | DetPr | CLR_TP | CLR_FN | CLR_FP | dets/frame |
|---|---|---|---|---|---|---|
| a1pub_conf10 | 49.93 | 85.03 | 32119 | 26136 | 2089 | 12.9 |
| a1pub_conf20 | 49.50 | 85.92 | 31845 | 26410 | 1712 | 12.6 |
| a1pub_conf30 | 49.23 | 86.50 | 31667 | 26588 | 1488 | 12.5 |
| a1pub_conf40 | 49.00 | 86.99 | 31519 | 26736 | 1298 | 12.4 |
| a1pub_conf50 | 48.76 | 87.38 | 31362 | 26893 | 1146 | 12.2 |
| a1pub_conf60 | 48.54 | 87.75 | 31212 | 27043 | 1011 | 12.1 |
| a1pub_conf70 | 48.29 | 88.16 | 31042 | 27213 | 868 | 12.0 |
| a2y26_conf10 | 59.59 | 54.25 | 39999 | 18256 | 23981 | 24.1 |
| a2y26_conf20 | 55.22 | 65.45 | 37343 | 20912 | 11803 | 18.5 |
| a2y26_conf30 | 51.70 | 71.75 | 35041 | 23214 | 6939 | 15.8 |
| a2y26_conf40 | 48.08 | 75.80 | 32562 | 25693 | 4389 | 13.9 |
| a2y26_conf50 | 43.99 | 78.41 | 29666 | 28589 | 3018 | 12.3 |
| a2y26_conf60 | 39.07 | 80.57 | 26196 | 32059 | 2053 | 10.6 |
| a2y26_conf70 | 32.42 | 82.85 | 21523 | 36732 | 1274 | 8.6 |

**关键结论**：
- A2 私有高分辨率检测的真实召回潜力远大于 A1（`conf>=0.1` 时多匹配 **+7,880** 个真阳性：39,999 对 32,119，`DetRe` 59.59 对 49.93）；
- 但 YOLO26s 置信度标定比 FRCNN 低得多：沿用 FRCNN 官方默认阈值（`det_thr=0.6, init_thr=0.7` 或 `track_high=0.6, new=0.7`）会把 A2 召回直接砍到 **39.07%**（0.7 处更只剩 **32.42%**）——这就是 A2 未调参官方面板 `HOTA`（50.50）反而低于 A1（53.96）的原因（瓶颈是阈值错配丢真框，而非分辨率没用）。任何在 A2 上的公平对比都必须给对手也做全局阈值校准。

### 7.2 战场 A2（`yolo26s_i1440_c03`）官方面板与全局调优最强对手标尺

**未调参官方面板（5 配置，`half_dev`）**——目录 `G:\基准测试\_mot_v2_runs\baselines_yolo26s_i1440_half_dev`：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `tracktrack_official_osnet` | 50.50 | 62.72 | 40.87 | 59.24 | 44.16 | 79 | 397 |
| `botsort_official_cachegmc_osnet` | 49.61 | 60.77 | 40.74 | 58.40 | 45.15 | 117 | 376 |
| `botsort_official_motion` | 47.71 | 57.15 | 40.11 | 55.53 | 44.27 | 206 | 387 |
| `bytetrack_official` | 47.26 | 57.15 | 39.36 | 55.50 | 43.83 | 126 | 372 |
| `ocsort_official` | 47.17 | 54.16 | 41.43 | 55.21 | 45.79 | 286 | 861 |

**全局参数调优网格（69 个新配置 + 复用上述 5 个全序列输出 = 74 标签统一 TrackEval，`half_dev`）**——目录 `G:\基准测试\_mot_v2_runs\official_a2_yolo26s_i1440_tuning_half_dev`（完整 `leaderboard.md` / `grid_spec.json` / `pareto_summary.json` 均已落盘）：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `a2tt_d40_i45` | 52.49 | 59.22 | 47.05 | 63.38 | 48.59 | 187 | 691 |
| `a2tt_d40_i50` | 52.42 | 59.50 | 46.67 | 63.15 | 48.41 | 181 | 655 |
| `a2tt_d025_i035_m06` | 52.33 | 59.70 | 46.40 | 63.33 | 45.76 | 236 | 804 |
| `a2bo_h40_n45` | 52.12 | 59.07 | 46.41 | 62.81 | 49.71 | 314 | 663 |
| `a2tt_d35_i45` | 52.02 | 58.27 | 46.98 | 62.30 | 48.12 | 209 | 691 |
| `a2bo_h40_n50` | 52.02 | 59.21 | 46.09 | 62.57 | 49.78 | 266 | 604 |
| `a2bo_h030_n040_m09` | 52.00 | 58.94 | 46.38 | 63.16 | 48.05 | 316 | 738 |
| `a2tt_d50_i60` | 52.00 | 60.44 | 45.12 | 62.77 | 47.98 | 149 | 516 |
| `a2tt_d45_i55` | 51.98 | 59.34 | 46.00 | 62.58 | 48.39 | 168 | 565 |
| `a2tt_d025_i035_tai045` | 51.97 | 58.84 | 46.52 | 62.38 | 44.24 | 261 | 827 |

**A2 dev 对手标尺（锁定为 `half_dev` 上选出，后续盲测直接用这组参数，不在盲测集上调参）**：
- 按 HOTA 最高：`a2tt_d40_i45`（TrackTrack 全局 `det_thr=0.4, init_thr=0.45, match_thr=0.7, tai_thr=0.55, min_len=3, max_time_lost=60`，OSNet + 缓存 GMC）：**HOTA 52.49 / AssA 59.22 / DetA 47.05 / IDF1 63.38 / MOTA 48.59 / IDSW 187 / Frag 691**（比未调参默认 50.50 提高 **+1.99 HOTA**，与 §7.1 阈值校准预测完全一致）。
- 补充参照（同网格 dev 已算，均非盲测调参）：`a2tt_d40_i50`（HOTA 52.42 / IDSW 181）、`a2tt_d50_i60`（Pareto 低切换 HOTA 52.00 / IDSW 149）、`tracktrack_official_osnet`（未调参默认 IDSW 79，但 HOTA 仅 50.50）。
- 偏差声明同 §5.3：TrackTrack 基线 `dets_95=dets`（未额外提供 NMS 0.95 候选池，`dets_del` 为空），未跑离线 AFLink/gb 后处理；所有对比（含我方原型）统一在此同口径下报告。

### 7.3 战场 A1（`public-frcnn`）补充对手网格：更新 A1 dev 最强标尺

补跑 39 个新对手配置（BoT-SORT `track_buffer=90/120/150` 与高分/阈值邻域组合、TrackTrack `min_len/match/det/reduce_step` 扩展、ByteTrack 网格）+ 只读复用此前 24 个已验证全序列输出（`official_global_tuning_half_dev_v2` 20 个与 `official_panel_half_dev` 4 个非重复标签），共 **63 标签在同一 `half_dev` GT 下统一 TrackEval**：

目录 `G:\基准测试\_mot_v2_runs\official_a1_global_tuning_v3_half_dev`，前 12 名如下：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `offbo_bt_buf120` | 54.89 | 64.40 | 47.03 | 63.16 | 51.87 | 257 | 516 |
| `offbo_bt_buf150` | 54.89 | 64.39 | 47.03 | 63.15 | 51.87 | 257 | 516 |
| `offbo_bt_buf120_prox06_app03` | 54.88 | 64.33 | 47.06 | 63.14 | 51.86 | 258 | 529 |
| `offbo_bt_buf90` | 54.86 | 64.32 | 47.03 | 63.19 | 51.86 | 258 | 517 |
| `offbo_bt_buf90_prox06_app03` | 54.84 | 64.25 | 47.06 | 63.17 | 51.85 | 259 | 529 |
| `offbo_bt_buf120_h055_n065` | 54.84 | 64.25 | 47.06 | 62.93 | 51.83 | 281 | 537 |
| `offbo_bt_buf90_h055_n065` | 54.81 | 64.16 | 47.06 | 62.97 | 51.82 | 282 | 538 |
| `offbo_bt_buf90_h05_n06` | 54.75 | 64.03 | 47.07 | 62.80 | 51.76 | 282 | 545 |
| `offbo_bt_buf90_m075` | 54.71 | 63.94 | 47.06 | 62.97 | 51.83 | 269 | 519 |
| `offbo_bt_buf60_m075` | 54.69 | 63.89 | 47.06 | 62.89 | 51.82 | 273 | 519 |
| `offbo_bt_buf60_m07` | 54.57 | 63.61 | 47.06 | 62.46 | 51.74 | 297 | 530 |
| `offbo_bt_buf60_prox06_app03` | 54.55 | 63.58 | 47.04 | 62.71 | 51.85 | 267 | 525 |

**A1 dev 最强对手标尺更新（替换旧标尺）**：
- 旧标尺 `offbo_bt_buf60`（54.54）已被 **`offbo_bt_buf120`** 取代：**HOTA 54.89 / AssA 64.40 / DetA 47.03 / IDF1 63.16 / MOTA 51.87 / IDSW 257 / Frag 516**（`track_buffer=90` 为 54.86，趋势单调到 120 后饱和，120 与 150 几乎相同）。
- 低 IDSW 对手代表 `offtt_tt_d065_i075`（HOTA 54.09 / IDSW 177）在 Pareto 前沿上仍成立；`offtt_tt_def` IDSW 186。
- 本节证明交接 P0.4 的提醒是必要的：若只拿旧 `offbo_bt_buf60` 54.54 当主标尺，会低估对手在 dev 上的真实高度 0.35 HOTA。

---

## 8. P1 共识原型系统消融与一次性预注册盲测（2026-12-24）

### 8.1 实验范围与盲测纪律执行记录

- 所有参数选择**只在 `half_dev`** 上进行（MOT17 train FRCNN 7 序列前半段，Tracker 因果切片运行），每次实验都把 HOTA/AssA/DetA/IDF1/MOTA/IDSW/Frag 同时列出并计算 Pareto 前沿。实际完成的 `half_dev` 消融规模：
  - A1：R1 41 配置 + R2 正交组合与 TAI 压力探针 24 配置 + R3 单因子精调 24 配置（约 89 个 dev 配置点，另有预注册复用参考项）；
  - A2：R1 46 配置（含 20 个默认锚点 A/B 与 26 个校准点）+ R2 50 配置 + TAI 全因子 12 格 + R3 20 配置 + R4 TAI 边界平台检查 4 配置（共 **132 个 dev 配置点**）。
- **确定性核验**：`tai_active_only=False` 默认扩展后，同一配置跨进程池/跨轮次输出文件 SHA-256 逐字节一致（实测 `395f08f7…`）；`tai_active_only` 新开关默认 `False` 不改变原默认轨迹。
- **盲测预注册**：在运行任何 `half_val` 前把锁定配置、对手筛选规则和来源写死落盘：
  - 预注册总表：`G:\基准测试\_mot_v2_runs\specs\p1_preregistration_locked_configs.json`；
  - A1 `half_val` 预注册（含对手 `half_dev` 选参规则与完整 `external_full` 校验）：`p1_blind_a1_half_val_prereg.json`；
  - MOT20 盲测预注册（在任何 MOT20 评测前写死）：`p1_preregistration_mot20_blind.json`。
- **盲测对手公平性**：`half_val` 合并对手时一律从**未裁切的全序列 `external_full`** 读取（脚本逐序列断言 `max_frame == seqLength`），与我们的 tracker 一样从第 1 帧连续跑到 L 后统一按 `half_val`（帧号减 H）过滤并 TrackEval。对手参数全部是其在 `half_dev` 上已锁定的全局参数，**不在 `half_val` 上为对手或自己调参**。

### 8.2 A1 战场 `half_dev` 消融结论与锁定候选

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| 默认锚点 `base` | 54.50 | 64.20 | 46.47 | 62.80 | 51.39 | 164 | 493 |
| `assoc_mode="hungarian"`（同代价矩阵） | 52.65 | 60.23 | 46.26 | 59.86 | 51.24 | 273 | 520 |
| `hungarian` + `init_match_thr=0.6`（匈牙利较优点） | 52.96 | 60.91 | 46.27 | 60.70 | 51.20 | 228 | 537 |
| `reduce_step=0.0`（固定阈值剥离） | 54.40 | 63.95 | 46.50 | 62.51 | 51.41 | 164 | 494 |
| `init_match_thr=0.6` | 54.52 | 64.32 | 46.41 | 62.88 | 51.40 | 153 | 482 |
| `init_match_thr=0.8` | 54.38 | 63.93 | 46.47 | 62.50 | 51.35 | 171 | 508 |
| `min_track_len=2` | 54.84 | 64.45 | 46.89 | 63.20 | 51.72 | 202 | 546 |
| `strict_new_removal=False` | 54.59 | 64.29 | 46.58 | 62.90 | 51.37 | 196 | 545 |
| `track_buffer=30` | 53.33 | 61.75 | 46.27 | 60.76 | 51.27 | 186 | 487 |
| `track_buffer=90` | 54.63 | 64.48 | 46.48 | 62.98 | 51.41 | 164 | 495 |
| `proto_bank_size=1` | 54.57 | 64.31 | 46.52 | 62.96 | 51.40 | 176 | 508 |
| `low_conf_mode="two_stage"` | 54.30 | 63.93 | 46.32 | 62.68 | 51.26 | 147 | 440 |
| `gmc_enabled=False` | 53.81 | 62.97 | 46.21 | 61.58 | 51.13 | 230 | 498 |
| `nsa_conf_enabled=True` | 54.37 | 63.93 | 46.45 | 62.53 | 51.45 | 186 | 513 |
| `tai_enabled=False`（与 base 逐字节相同） | 54.50 | 64.20 | 46.47 | 62.80 | 51.39 | 164 | 493 |

**单因子与机制结论（相对各自锚点比较）**：
1. **共识剥离机制贡献明确且大幅为正**：同代价矩阵仅把 `assoc_mode` 从 `consensus_peel` 换成 `hungarian`，`HOTA 54.50 → 52.65（-1.85）`、`AssA 64.20 → 60.23（-3.97）`、`IDF1 62.80 → 59.86（-2.94）`、`IDSW 164 → 273（+109，+66%）`；即使给匈牙利单独调到较优的 `init_match_thr=0.6`（52.96），共识剥离仍领先 1.54 HOTA。剥离步长 `reduce_step=0.05`（54.50）略优于固定阈值 `0.0`（54.40，IDSW 同为 164）。
2. **GMC 与寿命参数真实有效**：`gmc_enabled=False` 掉到 53.81（IDSW 230），即缓存 GMC 贡献约 **+0.69 HOTA 且少 66 次 IDSW**；`track_buffer` 30/60/90 分别为 53.33 / 54.50 / 54.63（90 相对 60 为纯增益且 IDSW 不升）；`min_track_len=2` 单因子在 dev 上把 HOTA 推到 54.84（但 IDSW 从 164 升到 202）。
3. **TAI 在 A1 公开检测上处于死分支**：`tai_exempt_sim ∈ {0.0,0.35,0.45,0.55}` 甚至 `tai_enabled=False` 在 `half_dev` 输出与 `base` **SHA-256 完全一致**（公开 FRCNN `det.txt` 自带 NMS，主关联后几乎没有 `IoU >= 0.55` 的剩余候选进入出生阶段）。即使强行把 `tai_iou_thresh` 降到 0.45，TAI 仍不触发；降到 0.40 只拦截极少量出生，差异在 0.01 HOTA / 1 次 IDSW 量级。
4. **多原型 `K=4` vs `K=1` 在 A1 无稳定增益**（`proto1` 54.57 略高于 `proto4` 54.50，差异在噪声级）；`proto_lr_scale=8` 相对默认 4 在三个不同锚点上重复表现为 +0.07～+0.10 HOTA 的正向微增益；`two_stage` 低分模式在 A1 牺牲少量 HOTA 换取最低 IDSW（dev 147）和最低 Frag（440）；`penalty_low` 只在 `mixed_penalty` 生效（0.15/0.3 使 HOTA 从 54.50 分别降到 54.41/54.28，但 IDSW 升到 177/149 呈非单调）。

A1 R3 前 8 名（`half_dev`）：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `a1r3_O_lr8` | 55.17 | 65.34 | 46.80 | 63.78 | 51.73 | 193 | 538 |
| `a1r3_O_buf150` | 55.16 | 65.29 | 46.80 | 63.69 | 51.74 | 194 | 540 |
| `a1r3_O_buf120` | 55.16 | 65.29 | 46.80 | 63.69 | 51.74 | 194 | 540 |
| `a1r3_O_strict_off` | 55.13 | 65.31 | 46.75 | 63.70 | 51.57 | 200 | 546 |
| `a1r3_O_b06` | 55.11 | 65.13 | 46.85 | 63.66 | 51.68 | 193 | 550 |
| `a1r3_O_ref` | 55.10 | 65.17 | 46.80 | 63.62 | 51.74 | 194 | 540 |
| `a1r2_A_oru` | 55.10 | 65.17 | 46.80 | 63.62 | 51.74 | 194 | 540 |
| `a1r3_O_tai_act_ex45` | 55.10 | 65.17 | 46.80 | 63.62 | 51.74 | 194 | 540 |

**A1 预注册锁定配置 `A1_LOCKED`**（相对 `ConsensusMotConfig` 默认值仅改 4 个键，来源标签 `a1r3_O_lr8`）：

`{"min_track_len": 2, "track_buffer": 90, "oru_enabled": true, "proto_lr_scale": 8.0}`

`half_dev` 成绩：**HOTA 55.17 / AssA 65.34 / DetA 46.80 / IDF1 63.78 / MOTA 51.73 / IDSW 193 / Frag 538**——相对当时已知的旧最强对手 `offbo_bt_buf60`（54.54）和新补充标尺 `offbo_bt_buf120`（54.89）在 dev 上 HOTA/AssA/IDF1/IDSW 均领先。

### 8.3 A2 战场 `half_dev` 校准、TAI 全因子负结论与锁定候选

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| 默认 `track_high_thresh=0.6, birth_conf_thresh=0.7` | 50.56 | 63.72 | 40.32 | 59.87 | 44.40 | 62 | 451 |
| 默认 + `hungarian` | 48.19 | 58.16 | 40.13 | 56.97 | 44.19 | 229 | 542 |
| 默认 + `gmc_enabled=False` | 49.30 | 61.50 | 39.78 | 57.58 | 43.77 | 92 | 433 |
| 默认 + `min_track_len=2` | 51.02 | 63.63 | 41.14 | 60.57 | 45.31 | 87 | 497 |
| 校准 `h=0.45, birth=0.5, L=3`（R1 HOTA 榜首） | 52.88 | 62.20 | 45.33 | 64.68 | 49.25 | 128 | 641 |
| 校准 `h=0.35, birth=0.45, L=3` | 52.50 | 59.86 | 46.51 | 63.89 | 49.29 | 195 | 779 |
| 过低校准 `h=0.20, birth=0.3, L=3`（IDSW/MOTA 反例） | 50.65 | 56.34 | 46.20 | 61.23 | 44.45 | 340 | 1078 |
| 过低校准 `h=0.20, birth=0.25, L=2`（反例） | 49.81 | 55.05 | 45.81 | 59.65 | 42.09 | 411 | 1166 |
| A2 未调参 TrackTrack 默认 | 50.50 | 62.72 | 40.87 | 59.24 | 44.16 | 79 | 397 |
| A2 未调参 BoT-SORT+GMC+OSNet | 49.61 | 60.77 | 40.74 | 58.40 | 45.15 | 117 | 376 |

1. **置信度工作点是 A2 的第一杠杆**：把阈值从 FRCNN 风格的 `0.6/0.7` 校准到 `track_high_thresh=0.45, birth_conf_thresh=0.5`（`min_track_len=3`），原型自身 HOTA 从 50.56 提升到 **52.88**、IDF1 从 59.87 提升到 **64.68**、MOTA 从 44.40 提升到 **49.25**（`half_dev`）。上边界继续抬到 `0.50/0.50` 时回落到 52.86（峰值在 0.45/0.50 内点）。反之盲目压到 `0.20/0.30` 会导致 IDSW 飙到 340–411、MOTA 崩到 42–44（交接关于“严禁只看 HOTA 选参”的警告被充分验证）。
2. **共识剥离与 GMC 在 A2 上增益更大**：
   - 默认点 `consensus_peel` vs `hungarian`（同代价矩阵）：50.56 vs **48.19**（**+2.37 HOTA**，IDSW **62 vs 229**，少 167 次换 ID）；
   - 在锚点 P（52.88）上换成 `hungarian` 更是掉到 **49.73**（**-3.15 HOTA**），IDSW 从 **128 暴涨到 426（+298 次）**——证明在阈值校准后的高竞争区间，避免妥协配对的共识剥离是 V2 最强且最稳的机制；
   - GMC 在 A2 贡献 **+1.26 HOTA**（默认点 `gmc_enabled=False` 49.30，IDSW 92），在锚点 P 上关掉 GMC 也掉 1.16 HOTA（51.72 / IDSW 185）。
3. **TAI 与外观机制的重要负结果（推翻交接的乐观预期）**：
   - `tai_iou_thresh=0.55`（默认）时，开关 `tai_enabled` 或调 `tai_app_exempt_sim` 在 A2 上同样几乎不触发（`P_tai_off` 52.77 对比 `P_ref` 52.88，各 `exempt` 变体与 `P_ref` 输出差异 ≈ 0）。
   - 为让 TAI 真正大量触发，把 `tai_iou_thresh` 降到 0.45（和 0.50）并跑了 **2 IoU 阈值 × 2 `tai_active_only` × 3 `tai_app_exempt_sim`（0.0/0.5/0.6）** 的完整全因子实验（外加 R2 的 `ex=0.55` 点）：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `iou_tai=0.45, active_only=False, ex=0.0`（纯 IoU TAI） | 53.30 | 62.76 | 45.61 | 64.97 | 49.77 | 114 | 639 |
| `iou_tai=0.45, active_only=True, ex=0.0` | 53.30 | 62.76 | 45.61 | 64.97 | 49.77 | 114 | 639 |
| `iou_tai=0.45, active_only=False, ex=0.5` | 53.30 | 62.76 | 45.60 | 64.96 | 49.76 | 114 | 639 |
| `iou_tai=0.45, active_only=True, ex=0.5` | 53.30 | 62.76 | 45.60 | 64.96 | 49.76 | 114 | 639 |
| `iou_tai=0.50, active_only=False, ex=0.0` | 52.97 | 62.36 | 45.36 | 64.81 | 49.39 | 124 | 639 |
| `iou_tai=0.50, active_only=True, ex=0.6` | 52.97 | 62.36 | 45.35 | 64.81 | 49.37 | 124 | 639 |

   **全因子判读**：降低 `tai_iou_thresh`（0.55 → 0.45）本身带来约 +0.42 HOTA、-14 IDSW 的 dev 提升；但在该有效区间内，**外观豁免（`exempt_sim=0.5/0.6`）相对纯 IoU TAI（`exempt_sim=0.0`）的增量 ≤ 0.01 HOTA、IDSW 完全相同**（甚至 `ex=0.0` 纯 IoU 项略高 0.01）；**`tai_active_only=True`（排除 lost 鬼影框）的独立增量也 ≈ 0**（原因是主关联之后，能剩余重叠的候选本就很少对应未匹配的 lost 轨）。另外 `proto_bank_size=1` 在 P 上与 K=4 相当（52.93 vs 52.88，IDSW 134 vs 128），**多原型库 K=4 相对 K=1 的优势同样未测出**；ORU 在 A2 上是负收益（P 锚点加 ORU 从 52.88 降到 52.73、IDSW 128→145，与 A1 上的 dev 正向相反）。
   **科学结论**：本轮证据支持把增益归因于**共识剥离关联、GMC、逐对代价结构与纯 IoU TAI 的 IoU 阈值**，而不支持宣称“OSNet 外观豁免 TAI / 多原型外观库”已带来可测收益。后续未重新设计外观融合或置信门控机制前，不应继续把调参预算花在 `tai_app_exempt_sim` 或 `proto_bank_size` 微调上。

A2 R3/R4 纯 IoU TAI 精调头部结果（`half_dev`）：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `a2r3_C_tai40` | 53.42 | 62.98 | 45.65 | 65.11 | 49.80 | 109 | 640 |
| `a2r3_C_buf30_proto1` | 53.38 | 62.94 | 45.60 | 65.22 | 49.83 | 117 | 630 |
| `a2r3_C_proto1` | 53.36 | 62.73 | 45.73 | 65.09 | 49.90 | 120 | 644 |
| `a2r3_C_tau3` | 53.34 | 62.83 | 45.64 | 65.01 | 49.80 | 109 | 643 |
| `a2r3_C_buf30` | 53.32 | 62.90 | 45.54 | 65.08 | 49.70 | 111 | 625 |
| `a2r3_C_tai42` | 53.30 | 62.76 | 45.62 | 64.98 | 49.78 | 114 | 639 |
| `a2r3_C_ref` | 53.30 | 62.76 | 45.61 | 64.97 | 49.77 | 114 | 639 |
| `tai_i45_a0_e00` | 53.30 | 62.76 | 45.61 | 64.97 | 49.77 | 114 | 639 |

`a2r4` 边界平台检查（`tai_iou_thresh` 0.30 / 0.35 / 0.38 / 0.40）显示 HOTA 分别为 53.34 / 53.41 / **53.42 / 53.42**（0.38–0.40 是平坦平台，IDSW 108–109），故锁平台内点 `0.38`。

**A2 预注册锁定配置 `A2_LOCKED`**（相对默认仅改 4 个键，来源标签 `a2r4_tai38`）：

`{"track_high_thresh": 0.45, "birth_conf_thresh": 0.5, "min_track_len": 3, "tai_iou_thresh": 0.38, "tai_app_exempt_sim": 0.0}`

`half_dev` 成绩：**HOTA 53.42 / AssA 62.98 / DetA 45.65 / IDF1 65.11 / MOTA 49.80 / IDSW 109 / Frag 640**——对 A2 dev 最强 HOTA 对手 `a2tt_d40_i45`（52.49 / 59.22 / 47.05 / 63.38 / 48.59 / 187），在 dev 上 HOTA +0.93、AssA +3.76、IDF1 +1.73、MOTA +1.21、IDSW -78（-41.7%），DetA 低 1.40。

### 8.4 一次性预注册盲测（`half_val`）结果与负泛化归因

#### 8.4.1 A1 正式盲测（`public-frcnn` `half_val`，预注册一次性运行）

目录 `G:\基准测试\_mot_v2_runs\p1_blind_a1_half_val_locked`。对手严格按预声明规则从 `half_dev` 选出（dev HOTA 前 5 + `HOTA>=54` 最低 IDSW 者 + 4 个固定参照，含新 dev 冠军 `offbo_bt_buf120` 与在 val 上实际表现最好的参照 `offbo_bt_buf60`），全部参数为 dev 锁定值，连续从第 1 帧运行到 L 后裁后半段：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `offbo_bt_buf60` | 52.63 | 63.42 | 43.83 | 59.99 | 48.09 | 167 | 361 |
| `offbo_bt_buf90_prox06_app03` | 52.56 | 63.37 | 43.74 | 59.81 | 48.07 | 166 | 364 |
| `offbo_bt_buf120_prox06_app03` | 52.56 | 63.31 | 43.77 | 59.78 | 48.06 | 170 | 364 |
| `offbo_bt_buf150` | 52.52 | 63.16 | 43.83 | 59.50 | 48.06 | 162 | 359 |
| `offbo_bt_buf120` | 52.49 | 63.08 | 43.82 | 59.52 | 48.06 | 163 | 359 |
| `offbo_bt_buf90` | 52.48 | 63.07 | 43.82 | 59.54 | 48.06 | 163 | 359 |
| `offtt_tt_len2` | 52.17 | 62.39 | 43.78 | 59.93 | 47.92 | 149 | 408 |
| `offtt_tt_d065_i075` | 52.09 | 62.61 | 43.48 | 59.92 | 47.63 | 126 | 381 |
| `offtt_tt_def` | 52.07 | 62.55 | 43.49 | 59.86 | 47.61 | 131 | 385 |
| `cm_A1_LOCKED` | 51.92 | 62.09 | 43.57 | 58.73 | 47.94 | 134 | 387 |
| `offbo_bt_def` | 51.75 | 61.32 | 43.83 | 58.91 | 48.04 | 183 | 361 |

**结果判定（诚实负结果）**：
- `cm_A1_LOCKED` 排在 11 个配置中的**第 10 名**：`half_val` 仅 **HOTA 51.92 / AssA 62.09 / DetA 43.57 / IDF1 58.73 / MOTA 47.94 / IDSW 134 / Frag 387**。
- 相对盲测对手榜首 `offbo_bt_buf60`（52.63 / 63.42 / 43.83 / 59.99 / 48.09 / 167）：我方 **HOTA -0.71、AssA -1.33、IDF1 -1.26、DetA -0.26、MOTA -0.15 全部未胜出**，唯一优势是 **IDSW 少 33 次（134 对 167）**。
- 相对在 `half_dev` 的对手冠军 `offbo_bt_buf120`（val 52.49 / 63.08 / 43.82 / 59.52 / 48.06 / 163），我方 HOTA/AssA/IDF1 同样未胜出（IDSW 134 低于 163）。
- 因此 **A1 候选未通过盲测泛化验收，更未满足 P3 落地门（盲测 HOTA、AssA、IDF1 同时胜且 IDSW 更低）**。

#### 8.4.2 A2 私有输入补充盲测（`yolo26s_i1440_c03` `half_val`，同一预注册锁定参数）

这是对 A2 锁定配置在相同输入未用后半段上额外做的一次预注册盲测（目录 `G:\基准测试\_mot_v2_runs\p1_blind_a2_half_val_locked`，对手同样只取 A2 `half_dev` 参数；注：它是我们自行增加的额外盲测，跑在查看任何 `half_val` 结果之前，符合一次性预注册纪律）：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `a2tt_d40_i50` | 51.59 | 58.68 | 45.99 | 60.70 | 45.28 | 172 | 544 |
| `a2tt_d40_i45` | 51.33 | 58.70 | 45.51 | 60.17 | 43.64 | 177 | 561 |
| `cm_A2_LOCKED` | 51.11 | 58.21 | 45.47 | 61.32 | 47.58 | 134 | 585 |
| `a2tt_d50_i60` | 51.08 | 59.05 | 44.70 | 59.88 | 45.42 | 138 | 444 |
| `a2tt_d025_i035_m06` | 50.90 | 57.78 | 45.57 | 59.62 | 41.53 | 224 | 698 |
| `a2bo_h40_n45` | 50.15 | 56.33 | 45.33 | 59.48 | 46.33 | 279 | 530 |
| `tracktrack_official_osnet` | 49.88 | 59.36 | 42.31 | 58.11 | 43.23 | 102 | 353 |
| `botsort_official_cachegmc_osnet` | 48.86 | 59.23 | 40.65 | 57.24 | 43.16 | 129 | 302 |

**结果判定**：
- `cm_A2_LOCKED` 总 HOTA 排 **第 3 / 8**：`half_val` **HOTA 51.11 / AssA 58.21 / DetA 45.47 / IDF1 61.32 / MOTA 47.58 / IDSW 134 / Frag 585**。
- 相对盲测 HOTA 对手榜首 `a2tt_d40_i50`（51.59 / 58.68 / 45.99 / 60.70 / 45.28 / 172）：我方 **IDF1 +0.62（61.32 为全场最高）、MOTA +2.30（47.58 为全场最高，领先次高 MOTA 1.25）、IDSW 少 38 次（134 对 172）**，但 **HOTA -0.48、AssA -0.47、DetA -0.52 落后**。
- 所以 **A2 候选同样未满足 P3“盲测 HOTA、AssA、IDF1 同时胜出”硬门槛**（它不是全面失败：身份指标 IDF1 与 MOTA 以及切换控制确实泛化到了后半段，但关联/检测综合 HOTA 与 AssA 略输官方 TrackTrack 调优参数）。

#### 8.4.3 为什么 dev 领先会在 `half_val` 反转？（逐序列事后读数分析）

本节只对上述**已预注册盲测产物**做事后读数分析，**不运行任何新的参数组合去重新刷 `half_val`**：

| 配置 | dev HOTA | `half_val` HOTA | dev→val 变化 | dev→val AssA 变化 |
|---|---|---|---|---|
| `A1_LOCKED`（我们的 A1 锁定） | 55.17 | 51.92 | **-3.25** | 65.34 → 62.09（-3.25） |
| `offbo_bt_buf60`（A1 盲测对手最高） | 54.54 | 52.63 | -1.91 | 63.61 → 63.42（-0.19） |
| `offbo_bt_buf120`（A1 dev 对手冠军） | 54.89 | 52.49 | -2.40 | 64.40 → 63.08（-1.32） |
| `A2_LOCKED`（我们的 A2 锁定） | 53.42 | 51.11 | **-2.31** | 62.98 → 58.21（-4.77） |
| `a2tt_d40_i45`（A2 dev 对手冠军） | 52.49 | 51.33 | -1.16 | 59.22 → 58.70（-0.52） |

- **A1 的掉分高度集中在强相机运动序列 `MOT17-13`**：逐序列 `half_val` HOTA 上，我方在 13 仅 **55.27** 而 `offbo_bt_buf60` 为 **60.46**（单序列落后 **5.19**；`offbo_bt_buf120` 也是 60.48），在 `02/04/05` 小幅落后（-0.90 / -0.40 / -1.34），但在 `09` 反超（+0.72）且在 `10` 基本持平并大幅压低 IDSW（52 对 74）。结合机制差异，头号嫌疑是本轮锁定配置加入的 **`oru_enabled=True`（对丢失期轨迹用 `0.5*(last_obs+predicted)` 插值虚拟观测重放 KF 校正）叠加 `min_track_len=2` 低确认门**：在 `MOT17-13` 这种强移动镜头/透视尺度剧变场景，虚拟观测把卡尔曼状态拉向错误插值位置，而这类伤害在 `half_dev` 的 13 前半段（我方 47.52 与对手 48.40 差距很小）没有同等暴露，在 `half_val` 后半段集中爆发。这也解释了为什么对手 BoT-SORT/TrackTrack 不用这种虚拟观测回放机制在 13 上稳定保持 60+ HOTA。
- **A2 的 `A2_LOCKED` 输在序列间此消彼长**：`half_val` 逐序列上它相对 `a2tt_d40_i50` 在 `02`（40.56 vs 38.01，**+2.55**）、`05`（43.59 vs 41.61，+1.98）、`11`（+0.47）、`13`（+0.70）明显领先，但在更拥挤或姿态变化大的 `04`（55.00 vs 56.87，-1.87）和 `09`（53.87 vs 55.00，-1.13）落后，汇总后 HOTA 略输但 IDF1/MOTA 领先。这提示外观一致性（IDF1 的来源）和代价/寿命结构确实有效，但在高遮挡拥挤序列的局部关联精度（AssA 来源）还差一点。

### 8.5 对 §5.4 早期设计假设的证实与修正、DanceTrack 前置缺口

1. **已被受控实验证实**：
   - 共识剥离（互为最优、避免匈牙利妥协配对）相对匈牙利在相同代价矩阵下确有大幅正增益（A1 dev +1.85 HOTA，A2 dev 校准锚点 **+3.15～+3.57 HOTA**，IDSW 减少 40%～70%），是 V2 最坚实的核心资产；
   - 缓存 GMC 在相机运动序列与跨阈值下均稳定正贡献；
   - 低分阈值/出生置信度必须随检测器标定校准（§7.1），且调参必须卡 IDSW/MOTA 约束（阈值过低反例已复现交接教训）。
2. **被本轮实验证伪或显著下调预期（后续不得照旧假设盲调）**：
   - **TAI 外观豁免未测出增量**：在 TAI 不触发的默认 IoU 下它是死参数；在真正触发（`tai_iou_thresh=0.45/0.50`）的全因子对照下，外观豁免相对纯 IoU TAI 增量 ≤0.01 HOTA、IDSW 零变化；`tai_active_only` 开关同样无可见增量。若未来仍想利用外观信息提升拥挤序列出生/确认，应把它放进**关联代价门控或新生轨确认/删除决策**而非 TAI 豁免端，并先验证触发率与余弦分布可分性；
   - **多原型 K=4 相对 K=1 的稳定优势未测出**（K=1 在 A1/A2 均与 K=4 相当甚至略好），需先查 `_ProtoBank` 合并阈值 `0.85` 下实际激活的原型数分布（很可能大部分轨 `count` 常年只有 1～2）；
   - **`half_dev` 单划分选出的激进生命周期/ORU 组合存在过拟合**：`half_dev`/`half_val` 同序列前后半段的场景动态并不等价，单点 +0.05～0.1 HOTA 的 dev 微差很容易是噪声，后续调参必须换用/补充新的外部验证数据。
3. **严格执行防过拟合纪律与 P3 门槛结论**：
   - 在 `half_val` 已暴露一次负面盲测结果后，**不再针对 `half_val` 做任何参数重选或重跑刷分**；
   - **P3（产品 Python `ai/` + Rust `rust/omintrack` 双实现落地）未触发、不进入**（P3 前提“`half_val`/MOT20 盲测上 HOTA、AssA、IDF1 同时胜出且 IDSW 更低”在 MOT17 `half_val` 未达成）。`ai/tracker.py`、`ai/tracker_backend.py`、`rust/` 与既有 13 个 golden 全程未修改；
   - 后续若继续算法迭代（候选方向：剔除 ORU 虚拟观测或改为仅在低 GMC 残差且小位移门内启用；把外观相似度用于共识代价中更合理的相似度归一化与分歧缓冲；启用多原型前先用原型数量统计与遮挡切换数据验证 K>1 必要性），必须使用**新的外部验证协议**（如显式序列级新划分并披露旧 `half_val` 已暴露一次，或新的外部数据集/场景），且把新验证集也只作一次性预注册验收。
4. **`dancetrack_val_full` 本地前置资产缺口（本轮未测，绝不编造）**：
   - 协议 `dancetrack_val_full` 配置 `seqs="auto_all"` 需要 `_mot_v2_cache/dancetrack/.../meta.json` 缓存，但实测 `G:\基准测试\_mot_v2_cache` 下**尚无 `dancetrack` 目录**；
   - 原始目录 `G:\基准测试\DanceTrack\val` 虽有 25 条 val 序列 GT（20fps、约 3 万帧；同级第 26 个目录是 `seqmaps` 非序列），但**没有公开 `det/det.txt`**（`det` 检测文件 0/25 序列存在）。因此既不能跑纯公开框口径，也不能直接喂 `ConsensusMotTracker`（缺检测缓存）；临时用私有 YOLO 构建 3 万帧全特征缓存再跑对手基线是独立的大工程，且涉及口径 B 检测输入选择与 DanceTrack 专用对手参数核对，本轮如实记录为未执行项。后续若要补 DanceTrack 盲测，须先明确检测来源（下载官方公开 `det.txt` 或固定 YOLO26s `imgsz`/`conf` 私有缓存并新建与公开口径分开的协议名），一次性跑冻结参数，绝不用于选参。


---

## 9. MOT20 缓存验收、上游 `det.txt` 分数损坏审计与预注册盲测结果（2026-12-24）

### 9.1 缓存验收与公开 `det.txt` score 截断事故审计

MOT20 缓存构建器在断点续跑与 ORT/torch 亲和线程修复后跑完退出（退出码 0），自动验收对两套缓存的 `meta.json`（`sequences` 恰为 4 条指定序列、`has_gmc/has_reid/has_p3=True`）与全部 8 条序列逐一调用 `load_sequence` 做了**结构验收**，全部通过（报告 `G:\基准测试\_mot_v2_runs\logs\mot20_cache_verification.json`）：

| 序列 | seqLength | 分辨率 (W×H) | 帧率 | 私有 `yolo26s_i1600_c03` 框数（均/帧） | 公开缓存框数（均/帧，score 已损坏） |
|---|---|---|---|---|---|
| MOT20-01 | 429 | 1920×1080 | 25 | 30,007（69.9） | 12,610（29.4） |
| MOT20-02 | 2782 | 1920×1080 | 25 | 189,402（68.1） | 89,837（32.3） |
| MOT20-03 | 2405 | 1173×880 | 25 | 322,383（134.0） | 177,347（73.7） |
| MOT20-05 | 3315 | 1654×1080 | 25 | 428,475（129.3） | 381,349（115.0） |

**但深入语义审计发现：MOT20 原始公开 `det/det.txt` 的第 7 列（score）已被上游整数截断损坏，结构验收查不出这种列值退化！**

- 原始 `G:\基准测试\MOTChallenge\MOT20\train\<seq>\det\det.txt` 第 7 列**只有精确的 `0.0` 和 `1.0` 两个取值**（例如 `MOT20-01` 为 `0.0×8243` 和 `1.0×4367`；`MOT20-03` 有 **98.85%** 的框 `score=0`）。对比 MOT17 `det.txt` 第 7 列有 669 个连续小数值（0.05～1.0），属于典型的浮点 score 被 `int()`/`floor` 截断：所有 `<1.0` 的高置信框被截成 `0`，只有精确 `1.0` 留成 `1`。
- 用逐帧 Hungarian IoU≥0.5（GT 取 `flag=1, class=1`）做独立验证（明确标注为自定义健康度诊断口径，非 TrackEval HOTA）：
  - public 原始框**忽略 score 时**：全 MOT20 召回 **53.36%**、精度 **91.57%** —— **框坐标本身是健康的高精度公开检测框**；
  - 只取 **`score==1`** 的框：召回只剩 **3.69%**（精度 87.81%）！
  - 因此，所有按 score 阈值工作的跟踪器（TrackTrack `det_thr=0.4`、BoT-SORT `track_high=0.6`、ByteTrack `track_thresh=0.6`）在这份公开 `det.txt` 上**只能看到约 3.7% 真值召回的候选子集**，必然全面崩盘。
- **隔离处置（不删除原文件、保留审计现场）**：
  - `p1_blind_mot20_full_B1_public`（预注册的 MOT20 B1 公开输入评测）和 `mot20_official_panel_B1_public_full` 产生的 HOTA≈10～14、DetA≈3～5 的数字**全部作废、不计入任何结论或表格对比**；
  - 已在 `G:\基准测试\_mot_v2_cache\mot20\train\public-frcnn\INVALID_SCORES_QUARANTINE.md` 及上述两个结果目录的 `INVALID_DATA_WARNING.md` 写入醒目警告；对应 `public-frcnn` MOT20 缓存的 **score 列隔离禁用**，直到用含连续浮点 score 的干净官方 MOT20 `det.txt` 重建（重建时需对公开目标 `--overwrite` 或清理该目标目录后重跑）；
  - 已在构建器代码中加入 `validate_public_conf_scores` 拒绝守卫（§3.2 契约）和单元测试，从工程上防止未来再次静默生成这类毒缓存。

### 9.2 MOT20 私有输入缓存健康度（`yolo26s_i1600_c03`，输入有效）

`yolo26s_i1600_c03` 的 `conf` 来自 YOLO26s 直接输出，为正常连续浮点（如 `MOT20-03` 有 315,179 个不同值，`conf>=0.03` 全部保留）。用逐帧 Hungarian IoU≥0.5（GT `flag=1, class=1`，全 MOT20 共 **1,134,614** 个 GT 行人框，平均 **127 个/帧**，`MOT20-05` 最高密度约 195 个/帧）测得私有检测召回/精度：

| `conf` 阈值 | IoU@0.5 召回 | IoU@0.5 精度 | 说明 |
|---|---|---|---|
| `>=0.03` | 59.48% | 75.08% | 低分全保留池上限 |
| `>=0.10` | 45.75% | 81.76% | OSNet 特征提取最低线 |
| `>=0.20` | 33.67% | 85.55% | — |
| `>=0.30` | 25.34% | 87.65% | — |
| `>=0.40` | 19.36% | 89.16% | 官方 MOT20 TrackTrack 预设 `det_thr=0.4` 所在线 |
| `>=0.50` | **14.78%** | — | 我们预注册的 `A2_LOCKED` `birth_conf_thresh=0.5` 所在线 |

**跨数据集置信度漂移实锤**：在 MOT17 A2 上 `track_high=0.45 / birth=0.5` 是好工作点，但在超拥挤 MOT20 上 YOLO26s 给密集小行人打分整体更低，阈值 `0.5` 会把原始检测召回砍到只剩 **14.78%**！这解释了后面 B2 盲测中我们候选 `DetA` 和 `MOTA` 落后的直接原因——不是共识关联本身失效（看下面的 AssA/IDSW 反而更好），而是出生置信度门把候选切得太狠。（注：诊断私有低分 `conf=0.03` 若用“每框独立新 ID”去跑含 `Identity` 指标的 TrackEval，会因 ~18 万个 track ID 触发 O(ids²) 矩阵分配而内存溢出；所以改用不建轨迹 ID 矩阵的逐帧 Hungarian IoU 匹配做健康度检查。）

### 9.3 MOT20 预注册盲测结果（`yolo26s_i1600_c03`，`mode=full`，一次性、未调参）

预注册文件 `G:\基准测试\_mot_v2_runs\specs\p1_preregistration_mot20_blind.json`（在任何 MOT20 评测前写死）与运行 spec 已落盘。B2 使用同一私有缓存输入（同框、同 OSNet、同 GMC），对手为 `run_mot_v2_official_baselines.py` 的 `default_jobs(is_mot20=True)` **固定 MOT20 官方预设参数**（ByteTrack `track_thresh=0.6/buffer=30/match=0.7/mot20=True`、BoT-SORT `high=0.6/low=0.1/new=0.7/buffer=30/match=0.7`、`otsort` 与 TrackTrack MOT20 预设 `det/init/match=0.4/0.4/0.55, max_time_lost=50`；注意这些是按 MOT20 官方约定预设的参数，并非针对本 YOLO26s 置信度分布调优），4 序列 `full` TrackEval COMBINED：

目录 `G:\基准测试\_mot_v2_runs\p1_blind_mot20_full_B2_private`（官方单面板原始报告在 `mot20_official_panel_B2_priv_full`，数值完全一致）：

| 配置 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| `tracktrack_official_osnet` | 30.34 | 41.33 | 22.44 | 39.85 | 27.63 | 1035 | 6945 |
| `cm_A2_LOCKED`（**我们预注册锁定候选**） | 28.77 | 42.71 | 19.52 | 36.49 | 24.08 | 892 | 8439 |
| `botsort_official_cachegmc_osnet` | 22.32 | 42.30 | 11.87 | 23.96 | 14.74 | 487 | 1742 |
| `botsort_official_motion` | 22.30 | 42.28 | 11.85 | 23.94 | 14.73 | 488 | 1760 |
| `bytetrack_official` | 21.70 | 40.87 | 11.58 | 23.14 | 14.33 | 472 | 1747 |
| `ocsort_official` | 20.94 | 34.57 | 12.78 | 24.30 | 16.03 | 1138 | 7913 |

**盲测结果判定（B2 有效输入，未过 P3 门）**：
- 我们预注册的 `cm_A2_LOCKED` 得到 **HOTA 28.77 / AssA 42.71 / DetA 19.52 / IDF1 36.49 / MOTA 24.08 / IDSW 892 / Frag 8439**，排在 6 个配置中的**第 2 名**，仅次于 TrackTrack MOT20 预设（**HOTA 30.34 / AssA 41.33 / DetA 22.44 / IDF1 39.85 / MOTA 27.63 / IDSW 1035**），但明显领先其余官方预设（BoT-SORT 系 22.3 HOTA、ByteTrack 21.70、OC-SORT 20.94）。
- 相对 TrackTrack 预设：我方 **AssA +1.38（42.71 对 41.33）、IDSW 少 143 次（-13.8%，892 对 1035）**，但 **HOTA -1.57、DetA -2.92、IDF1 -3.36、MOTA -3.55 落后**——同样**未满足 P3“盲测 HOTA、AssA、IDF1 同时胜出且 IDSW 更低”的硬门**。
- 原因分析（事后归因，不在 MOT20 上回头改参重刷）：`A2_LOCKED` 的 `birth_conf_thresh=0.5` 和 `track_high_thresh=0.45` 继承自 MOT17 A2 的置信度标定，在 MOT20 上把召回切得太狠（§9.2 显示 0.5 阈值只剩 14.78% 原始召回），导致 `DetA/MOTA` 与 `IDF1` 受限；而在成功匹配的关联对之间，共识剥离与多帧一致性保持了更高的 AssA 与更低的 IDSW。

### 9.4 P3 最终结论与后续可执行路径

1. **P3 产品双实现落地维持“不进入”**：MOT17 `half_val`（A1/A2）与 MOT20 `full`（B2 私有有效口径）三次独立预注册盲测，没有任何一次实现 HOTA、AssA、IDF1 同时胜出且 IDSW 更低。`ai/` 与 `rust/` 及 golden 保持零改动，符合交接门槛。
2. **修复 MOT20 公开口径的前置条件**：先从可信来源取得未做整数截断的官方 MOT20 `det.txt`（检查第 7 列为连续浮点、非纯 0/1），再清理/覆盖重建 MOT20 `public-frcnn` 缓存并重跑 B1（重建属于修复损坏输入，不是拿结果调参；候选参数仍保持预注册值或在新验证协议下重新预注册）。
3. **下一轮算法迭代的正确切入点（须换新外部验证数据并预注册）**：
   - **保留并继续强化已证实的核心**：`consensus_peel` 关联引擎与 GMC（跨 A1/A2 dev 均大幅正增量，且在 MOT20 `full` 上保持了比 TrackTrack 更高的 AssA 与更少 IDSW）。
   - **做尺度/置信度分布自适应的阈值或候选分流**：本轮三处盲测失利的共同机制不是关联代价函数本身，而是固定绝对 `conf` 阈值跨序列段/跨数据集失配（MOT17 A2 `0.5` 好、MOT17 `half_val` 激进寿命/ORU 失效、MOT20 `0.5` 丢 85% 召回）。可在只用当前帧无监督统计量的前提下研究按候选分数分布（如高分分位数/软阈值）自适应归一化代价与出生门控，先在新的外部 dev 划分验证跨域稳健性。
   - **移除或严格门控 ORU 虚拟观测回放**：A1 `half_val` 的主要掉分点来自 `MOT17-13` 相机运动场景，ORU 的插值虚拟观测在该场景伤害明显；若保留应按 GMC 残差与位移幅度严门控（或直接不启用，回到更简单稳定的基线配置做预注册验证）。


## 10. 置信度自标定与官方二值 score 契约修订（2026-12-24，开发中补充契约）

> 详细交接、完整实验表与下一步预注册步骤见 [mot-v2-tracker-handoff](mot-v2-tracker-handoff.md) 顶部最新交接快照。

1. **`ConsensusMotConfig` 自标定扩展字段（opt-in，默认关闭）**：
   - `score_calib_enabled=False`、`score_calib_bins=64`、`score_calib_half_life_sec=2.0`、`score_calib_alpha=0.05`、`score_calib_high_ratio=0.50`、`score_calib_birth_ratio=0.65`、`score_calib_low_ratio=0.35`、`score_calib_min_thr=0.05`、`score_calib_max_thr=0.90`。
   - 物理语义：`score_calib_high_ratio` 与 `score_calib_birth_ratio` 分别是区间 `[μ_low, μ_high]`（Otsu 划分出的低分簇均值与高分簇均值）上的位置比例 `high_pos` / `birth_pos`；`score_calib_low_ratio` 是相对 `track_high` 的比例。`track_high = μ_low + high_pos*(μ_high-μ_low)`，`birth = μ_low + birth_pos*(μ_high-μ_low)`，`track_low = track_high*low_ratio`。
   - 因果契约：先用 `t-1` 直方图与平滑阈值门控第 `t` 帧，再把第 `t` 帧检测 `conf` 写入直方图（首非空帧用自身播种）；`birth >= track_high > track_low` 顺序恒定。关闭时 `ConsensusMotTracker` 行为与引入该特性前完全一致。
   - 有效阈值在 `ConsensusMotTracker` 内通过 `_eff_high/_eff_birth/_eff_low` 作用于高低分池划分与 `_birth`（替代直接读 `cfg.track_high_thresh` 等字段）。
2. **公开 `det.txt` 二值置信度列处理契约修订（取代 0.2.0 §9 中的截断误判）**：
   - 经官方 `MOT20Labels.zip`（SHA-256 `95decf62...`）与本地 `det.txt` 逐字节相等核验，MOT20 官方公开 `det.txt` 第 7 列原生即为 `{0,1}` 二值标记且两组框精度均 >91%，不能视为损坏拒绝。
   - `build_mot_v2_caches.py` 中 `inspect_public_conf_scores` / `validate_public_conf_scores` 只对 `NaN/inf` 抛 `ValueError`，对二值返回 `is_binary_01=True` 的审计字典；`remap_public_conf_rows` 与 CLI `--binary-conf-as` 支持把全部公开框置信度显式统一为指定常数（推荐 `1.0`，保留全部公开框），并写入 `meta.json` / `source_fingerprints`。

## 11. Round-2 五条件联合选参与 DanceTrack 一次性盲测（2026-12-24）

### 11.1 目标、数据隔离与预注册契约

- 选参只使用 MOT17 `half_dev` 已物化的五个缓存：`A2_{orig,pow18,lin06,pow06}` 与 `A1_orig`，跟踪与 TrackEval 均按缓存前半段 `mode=full` 运行，GT 只取 `score_calib_half_dev_exp/gt_half_dev`；没有二次截断，也没有读取 `half_val`、MOT20 或 DanceTrack 指标用于选参。
- 预注册文件为 `G:\基准测试\_mot_v2_runs\specs\round2_half_dev_selection.json`。完整笛卡尔积共 **1152 配置 × 5 条件**：`high_pos={0.40,0.45,0.50,0.55}`、`birth_pos={0.65,0.75,0.85,0.95}`、`low_ratio={0.30,0.35,0.45}`、`tai_iou_thresh={0.38,0.45,0.55}`、`min_track_len={2,3}`、`w_app={0.35,0.50}`、`alpha={0.05,0.12}`。公共配置固定 `oru_enabled=False`、`gmc_enabled=True`、`appearance_source=reid`、`proto_bank_size=1`、`tai_app_exempt_sim=0.0`、`track_buffer=60`。
- 候选必须同时满足：`min_HOTA_A2_4tf>=50`；两组序列级交叉验证 `{02,05,09,11}`、`{04,10,13}` 相对 `Calib_def` 的五条件组均值 HOTA 增益均严格为正；五条件 `total_IDSW` 不高于 `Calib_def` 的 879。IDSW 门槛于任何 Round-2 新指标产生前补入预注册；TrackEval 分片并行仅是计算调度变化，不改变 tracker 输出、指标或选择规则。
-  eligible 候选构造五目标 Pareto 前沿后，按 `max(mean_HOTA_5cond)`、`max(min_HOTA_A2_4tf)`、`max(mean_AssA)`、`max(mean_IDF1)`、`min(total_IDSW)`、tag 字典序确定唯一 primary。结果为 765/1152 通过最差分布门槛，267/1152 同时通过全部门槛与双组 CV。

### 11.2 `half_dev` 冻结结果

冻结 tag：`h0.50_b0.65_l0.30_t0.38_m2_w0.35_a0.12`。完整参数见 `G:\基准测试\_mot_v2_runs\score_calib_half_dev_round2\selection.json`；相对 `Calib_def` 的关键变化为 `low_ratio=0.30`、`tai_iou_thresh=0.38`、`min_track_len=2`、`w_app=0.35`、`alpha=0.12`。

| 条件 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |
|---|---:|---:|---:|---:|---:|---:|
| A2_orig | 53.046 | 61.301 | 46.316 | 64.210 | 49.568 | 159 |
| A2_pow18 | 51.624 | 62.007 | 43.262 | 63.067 | 48.667 | 102 |
| A2_lin06 | 52.939 | 61.018 | 46.343 | 64.069 | 49.621 | 160 |
| A2_pow06 | 52.369 | 59.055 | 46.982 | 62.435 | 46.774 | 205 |
| A1_orig | 54.764 | 64.448 | 46.749 | 63.056 | 51.597 | 195 |

五条件均值 HOTA=`52.948`、AssA=`61.566`、IDF1=`63.367`，最差 A2 分布 HOTA=`51.624`，总 IDSW=`821`；G1/G2 HOTA 增益分别为 `+0.259/+0.736`。A2_orig 上相对已调官方 `a2tt_d40_i45` 的 HOTA/AssA/IDF1/IDSW 均占优，但这只是 dev 证据，不能替代盲测。

### 11.3 DanceTrack val 纯净盲测与结论

> **勘误提示（0.3.2，详见 §12）**：本节 `tt_mot_fixed` 在原预注册执行时误传 `data_path="MOT17"`，导致官方 `track.py:92` 的 DanceTrack 尺度速度清零分支未开启（官方在 DanceTrack 数据集上任何超参预设下都开启该分支）。下表保留作不可篡改的历史误配口径记录；按原实验意图修正 `tt_mot_fixed` 数据集分支后，其成绩为 **HOTA 48.718 / AssA 34.257 / IDF1 50.762 / IDSW 1605 / Frag 3459**，我方冻结结果相对它**七项指标全部落后**（HOTA -0.343），下文“HOTA 仅 +0.019 险胜、仅 IDSW/Frag 失利”的对比结论**作废**，以 §12 为准。我方冻结输出本身未经重跑或改动。

- 在任何 DanceTrack tracking/TrackEval 前，把上述完整配置、25 序列 `full` 协议、同缓存四个对手及其参数来源写入 `G:\基准测试\_mot_v2_runs\specs\round2_preregistration.json`（UTC `2026-12-24T07:10:06Z`）。缓存 `dancetrack/val/yolo26s_i1280_c03` 的 25 序列、25,508 帧均通过 `load_sequence(require_reid=True)` 与 GMC 校验。
- 对手为 TrackTrack DanceTrack 官方预设、TrackTrack MOT 固定全局参数、BoT-SORT 与 ByteTrack 固定参数；全部复用同一检测框、OSNet 与 GMC。结果为 **tracker-only**：无 AFLink/gb_interpolation，`dets_95=dets`，不与官方 leaderboard 数字直接比较。

| tracker | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| **冻结 ConsensusMot** | **48.375** | **34.056** | 69.101 | 50.148 | 78.652 | 1826 | 4152 |
| TrackTrack MOT fixed | 48.356 | 33.741 | **69.724** | 50.125 | **79.007** | **1539** | **3327** |
| TrackTrack Dance preset | 48.241 | 33.999 | 68.891 | **50.611** | 77.701 | 2033 | 3763 |
| BoT-SORT fixed | 45.105 | 30.345 | 67.439 | 45.484 | 77.302 | 1726 | 3016 |
| ByteTrack fixed | 39.640 | 25.743 | 61.397 | 43.920 | 75.468 | 1669 | 3344 |

相对同输入 HOTA 最佳对手 `tt_mot_fixed`，我方 HOTA/AssA/IDF1 仅 `+0.019/+0.315/+0.023`，但 **IDSW 多 287、Frag 多 825**，DetA/MOTA 也落后；相对 `tt_dance`，我方 IDF1 还低 `0.463`。因此 **P3 硬门未通过，不进入 Python/Rust 产品双实现**。完整结果位于 `G:\基准测试\_mot_v2_runs\round2_blind_dancetrack_val_full\`，五个 tracker × 25 序列输出与 per-sequence 指标均已核验齐全。

### 11.4 维护指南

- DanceTrack val 现已暴露一次，只能作为确认性证据；禁止根据其指标修改冻结配置后重刷同一集合。MOT17 `half_val` 与 MOT20 同样不得回头调参。后续算法改动必须先在允许的 dev 数据上形成新假设，并引入新的未暴露外部验证集做干净盲测。
- 复现实验时必须先读两份预注册 JSON；不得用 DanceTrack 结果反向筛选 `ranking.json` 中其他候选。跟踪文件与 TrackEval 分片可断点复用，但任何配置变化都必须使用新 run 目录与新预注册，不得覆盖本轮证据。
- 本轮仓库产品代码、Rust 与 golden 均未改；标准全套件实测 **2217 passed, 2 skipped**。缓存收割另有 MOT20 `public-uniform1` 4 序列、8,931 帧通过 `load_sequence`，置信度全部为显式映射后的 `1.0`，但未用于本轮调参或 DanceTrack 盲测。

### 11.5 MOT20 官方 test 在线评测渠道（0.3.1 勘误）

- 官方入口为 [CodaBench `MOTChallenge-20 (MOT20)`](https://www.codabench.org/competitions/10050/)，竞赛 ID `10050`、Testing Phase ID `16383`；页面/API 显示阶段活跃且无截止日期。此前“旧站关闭所以 MOT20 无官方提交渠道”的表述作废，旧站存档与现行 CodaBench 评测必须区分。
- 官方 Participation 规则要求 zip 根目录包含 `MOT20-01.txt` 至 `MOT20-08.txt` 八个文件，每行 10 列；服务器结果默认仅提交者可见，可选择公开。两次提交至少间隔 24 小时，并明确建议只提交一种方法设置，**评测服务器不得用于训练或调参**。
- 因此后续路线增加一个一次性官方验收阶段：先在允许的 train/dev 上完成方法迭代，经未暴露本地盲测和 P3 硬门后冻结代码、配置、检测来源与速度口径，再生成官方 test 提交包。未经用户明确授权不上传；官方服务器分数返回后不得据其回头调参重刷。

---

## 12. TrackTrack 数据集分支与超参预设解耦及 DanceTrack `tt_mot_fixed` 基线勘误（0.3.2，2026-12-24）

### 12.1 目标与背景（为什么）

复核 §11.3 的 DanceTrack 盲测代码时发现：`tt_mot_fixed` 与 `tt_dance` 的最大差距不在超参，而在外部 runner 传给了 TrackTrack 不同的 `args.data_path`。

- **官方机制**（源码逐行核实）：
  1. `TrackTrack_official/tt_src/utils/etc.py` `set_parameters` 按 `vid_name` 设置 `args.data_path`：含 `'MOT17'` → `.../MOT17/...`，含 `'MOT20'` → `.../MOT20/...`，其余（含全部 `dancetrack*`）→ `.../DanceTrack/val/`（val）或 `.../DanceTrack/test/`（test）。**它与调用方想用哪套阈值超参无关**。
  2. `trackers/track.py:92-94`：`if self.state != TrackState.Tracked and 'Dance' in self.args.data_path:` 将 `mean[6]`、`mean[7]`（cxcywh 状态的宽、高速度）清零——即 **New 与 Lost 轨迹不做宽高速度外推**。在 DanceTrack 上这是官方对**所有**超参组合必开的分支。
  3. `run.py:72`：`if 'MOT' in data_path and w / h > 1.6: continue`——aspect 过滤只在 MOT 数据集启用，DanceTrack 不做 aspect 过滤。
- **本次误配**：`docs/mot-v2-tracker-handoff.md` 第三次交接 §F Step 3 第 204-205 行本意是跑两组超参预设（Dance 官方预设 vs “未按 DanceTrack 调参的 MOT 固定全局参数对照”），且第 204 行已正确指出 `track.py:92` 分支要求 `data_path` 含 `"Dance"`。但预注册 `round2_preregistration.json` 给 `tt_dance` 传了 `data_path="DanceTrack/val"`（正确），却给 `tt_mot_fixed` 传了 `data_path="MOT17"`（把“超参预设来源是 MOT”误当成了数据集运行分支）。两者虽都显式设了 `post_max_aspect=1000000`（aspect 过滤均已关闭），但 `tt_mot_fixed` 因此**少开了官方必开的 New/Lost 宽高速度清零**。
- **影响边界**：仅 DanceTrack val 盲测中的 `tt_mot_fixed` 受影响。`tt_dance` 的 `data_path` 已含 `DanceTrack`，无此问题；BoT-SORT / ByteTrack 不读该字段；MOT17 `half_dev`/`half_val` 与 MOT20 的 TrackTrack `data_path` 均传对。

### 12.2 架构与修复契约（是什么）

修复遵循两条原则：**① 新接口把“数据集语义”与“超参预设”彻底解耦；② legacy 历史 spec 保持 100% 可复现，绝不篡改已落盘证据。**

仓库外沙箱 `G:\基准测试\_external_trackers\runner\run_external_more.py` 新增模块级纯函数（顶层不 import `trackers.*`、torch、cv2、trackeval）并在 `run_tracktrack_official` 的逐序列循环内解析：

| 函数 / 字段 | 契约 | 说明 |
|---|---|---|
| `resolve_tracktrack_data_path(params, seq_name) -> (path, source)` | 三级优先级 | ① 显式非空 `params["dataset"]`（`source="dataset_param"`）；② 否则显式非空 `params["data_path"]`（`source="legacy_data_path"`，原样保留历史行为）；③ 都未传时按 `seq_name` 走官方默认（`source="seq_name_default"`），**不再硬编码 `"MOT17"`** |
| `dataset` 规范化 | 大小写不敏感 | `mot17` → `"MOT17/train"`；`mot20` → `"MOT20/train"`；`dancetrack` 或 `dance` → `"DanceTrack/val"` |
| `dataset` 防呆校验 | 不一致即抛 `ValueError` | `dataset` 非字符串、非法取值，或与 `seq_name` 所属数据集（含 `MOT17` / 含 `MOT20` / 其他）冲突时直接抛错拒绝执行 |
| `resolve_tracktrack_post_filter(params, effective_data_path) -> (post_max_aspect, dance_scale_vel_zero)` | 显式优先，默认对齐官方 | 显式传了 `post_max_aspect` 就用显式值（如 `1000000` 即实际关闭）；未传时 `'MOT' in effective_data_path` 默认 `1.6`，否则默认 `None`（跳过 aspect 检查）。`dance_scale_vel_zero = ('Dance' in effective_data_path)` 为审计字段，跟踪内部仍由官方 `track.py` 自行判定 |
| `stats[seq_name]` 审计字段 | 每次运行自证分支状态 | 新增 `data_path`、`data_path_source`、`dance_scale_vel_zero`、`post_max_aspect` 四个字段写入 `run_meta.json` |
| `benchmark/run_mot_v2_official_baselines.py` `default_jobs` | 显式声明 `dataset` | `tt_params` 在保留 `"data_path"` 的同时新增 `"dataset": "MOT20" if mot20 else "MOT17"`（两者一致），签名不变 |
| 测试与 import 副作用守护 | 子进程检查 | `tests/test_mot_v2_external_runner_semantics.py` 共 15 项：覆盖三级优先级、别名、冲突/非法拒绝、aspect 默认与显式优先、legacy 兼容；import 副作用按 `AGENTS.md` 与 `tests/_runtime_checks.py` 契约在**干净子进程**检查，不用进程内 `sys.modules` 断言；无 G: 盘环境下 runner 用例 skip、`default_jobs` 用例仍执行 |

### 12.3 预注册、不可覆盖与完整性核验契约（硬约束）

本次复评性质是**外部基线代码语义勘误**（修复对手运行分支以符合其官方代码在该数据集上的固有语义），**不是**我方跟踪器调参或重跑：

- **预注册先行**：`G:\基准测试\_mot_v2_runs\specs\round2_dancetrack_tt_mot_fixed_branch_erratum_prereg.json`，UTC `2026-12-24T09:43:16Z` 用 `open('x')` 排他创建（先于任何修正版 tracking 或 TrackEval），SHA-256 `E7BC0401AD8BB05810B36700B0F54D947E715B66883C6C682905111B6C896449`。其中 pin 了 runner 修复后代码 SHA-256 与全部判据。
- **执行前验证**：
  - 新测试 15 项、`test_mot_v2_bench_infra.py` 16 项全绿；新测试在父进程预先 import `torch/cv2/trackeval` 后仍通过。
  - 旧分支负对照冒烟：完全未改的旧参数（`data_path="MOT17"`）跑 `dancetrack0004` 前 200 帧，在原盲测环境（cwd=runner、BLAS 线程=1）与 `run_grid` 环境（cwd=仓库、默认线程）下各跑一次，均输出 636 行且与原 `external/tt_mot_fixed/dancetrack0004.txt` 前 200 帧**逐行完全一致**。
- **唯一变量**：修正任务 `tt_mot_fixed` 从原参数中删除 `"data_path": "MOT17"`、新增 `"dataset": "DanceTrack"`，其余参数逐值不变（`det_thr=0.6, init_thr=0.7, match_thr=0.7, tai_thr=0.55, min_len=3, min_box_area=100, max_time_lost=40, penalty_p=0.2, penalty_q=0.4, reduce_step=0.05, post_max_aspect=1000000`，`app_source="reid"`）。
- **复用与编排**：通过 `benchmark/run_mot_v2_official_grid.run_grid`（`jobs=[tt_mot_fixed]`、`reuse` 指向原 `trackers/<tag>`、`mode="full"`、`workers=1`、`resume=False`、`python_executable=sys.executable`）执行，只跑 1 个修正外部任务，主进程单次调用 `run_trackeval_for_tags`（`benchmark="DanceTrack", split="val"`，`GT_FOLDER=G:\基准测试\DanceTrack\val`，与 `run_mot_v2_ablation` 的 `mode="full"` 一致）。
- **独立新目录**：结果写入 `G:\基准测试\_mot_v2_runs\round2_dancetrack_tt_mot_fixed_erratum\`（预注册前确认不存在），核心文件为 `erratum_report.json`、`final_erratum_report.md`、`metrics.json`、`grid_spec.json` 与自包含脚本 `run_erratum.py`。
- **实测通过的完整性硬门**（任一失败即拒绝出结论）：
  1. 4 个复用 tag（`cm_r2frozen`、`tt_dance`、`botsort_fixed`、`bytetrack_fixed`）× 25 序列共 100 个 `trackers/<tag>/<seq>.txt` 与原盲测文件 SHA-256 逐一相等（逐字节一致）；
  2. 上述 4 个 tag 的 `combined` 与 `per_sequence` 全部指标与原 `metrics.json` **完全相等（零浮点差异）**，证明单次合并 TrackEval 与原 4 分片合并口径完全等价；
  3. 原盲测目录快照清单 `specs/round2_dancetrack_original_blind_sha256_before_erratum.json` 中 271 个证据文件及原预注册 SHA-256 复核全部未变；
  4. 修正版 `tt_mot_fixed` 全部 25 序列 `run_meta.json` 审计字段均为 `data_path="DanceTrack/val"`、`data_path_source="dataset_param"`、`dance_scale_vel_zero=True`、`post_max_aspect=1000000.0`。

### 12.4 复评实测结果与结论修正

口径仍为 **tracker-only**（同检测框、同 OSNet、同 GMC，`dets_95=dets`，无 AFLink / `gb_interpolation`），**不可与官方 DanceTrack leaderboard 直接比较**。

修正后五方总表（25 序列 `full` COMBINED）：

| tracker | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cm_r2frozen`（我方冻结，只读复用） | 48.375 | 34.056 | 69.101 | 50.148 | 78.652 | 1826 | 4152 |
| **`tt_mot_fixed`（修正，官方 Dance 分支）** | **48.718** | **34.257** | **69.689** | **50.762** | **78.995** | **1605** | **3459** |
| `tt_dance`（官方 Dance 预设，复用） | 48.241 | 33.999 | 68.891 | 50.611 | 77.701 | 2033 | 3763 |
| `botsort_fixed`（复用） | 45.105 | 30.345 | 67.439 | 45.484 | 77.302 | 1726 | 3016 |
| `bytetrack_fixed`（复用） | 39.640 | 25.743 | 61.397 | 43.920 | 75.468 | 1669 | 3344 |

`tt_mot_fixed` 修正前后对比：

| 版本 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原误配（`data_path="MOT17"`，缺 Dance 速度清零） | 48.356 | 33.741 | 69.724 | 50.125 | 79.007 | 1539 | 3327 |
| 修正（官方 Dance 分支开启） | **48.718** | **34.257** | 69.689 | **50.762** | 78.995 | 1605 | 3459 |
| 修正 − 原误配 Δ | +0.362 | +0.516 | -0.035 | +0.637 | -0.012 | +66 | +132 |

预注册判据判定（严格不等式：HOTA/AssA/IDF1 同时胜且 IDSW 更低）：

- **对最佳 HOTA 对手（修正后 `tt_mot_fixed`）：未通过（`False`）**。四个分项 `HOTA_win / AssA_win / IDF1_win / IDSW_lower` **全为 `False`**。我方 Δ（ours − 修正后 `tt_mot_fixed`）：**HOTA -0.343、AssA -0.201、IDF1 -0.614、DetA -0.588、MOTA -0.343、IDSW +221、Frag +693、LocA -0.483**——七项主要指标全部落后。
- **对全部 4 个对手逐一判定**：对 `tt_mot_fixed`、`tt_dance`、`botsort_fixed`、`bytetrack_fixed` 均为 `pass=False`。其中对 `tt_dance` 我方 HOTA（+0.134）、AssA（+0.057）、IDSW（1826 对 2033）占优，但 IDF1 低 0.463（50.148 对 50.611），不满足四条件同时严格成立。
- **结论正式修正**：此前“我方在 DanceTrack 上以 +0.019 HOTA 险胜 TrackTrack MOT fixed、仅输 IDSW/Frag”的说法**作废**，它是 `tt_mot_fixed` 被关掉官方 Dance 分支后的失真表象。真实结论是：**在当前 tracker-only 同输入口径下，我方冻结 `cm_r2frozen` 在 DanceTrack val 上明显落后于开启官方 Dance 分支的 TrackTrack MOT 固定全局参数组，差距体现在关联精度（AssA/IDF1）、身份切换（IDSW）与轨迹连续性（Frag）全维度。**
- **对追赶对手的重要启示**：修正后的 `tt_mot_fixed`（只是 MOT 固定阈值 `0.6/0.7/0.7` 配官方 Dance 尺度速度清零，未在 DanceTrack 调参）在**全部七项指标上胜过官方 `tt_dance` 预设**。这说明 TrackTrack 的竞争力主要来自迭代共识关联、轨迹感知出生抑制、严格确认与状态预测机制本身，而非按数据集调阈值；后续对标绝不能把 TrackTrack 的 `data_path` 分支弱化后再当强基线。
- **总体产品 P3 维持不触发**：MOT17 `half_val`（A1/A2）与 MOT20 私有 `full` 此前未过 P3 的结果保持有效、不重跑不抹除；DanceTrack 上本次对比更清晰地未过门。`ai/`、`rust/` 与 golden 继续零改动。

### 12.5 维护指南与后续 dev 假设边界

- **后续跑 TrackTrack 外部基线的规则**：
  - 新任务一律传 `dataset`（`"MOT17"` / `"MOT20"` / `"DanceTrack"`）或两个字段都不传以使用 `seq_name_default`；**禁止**再用 `data_path` 表达“参数预设来自哪个数据集”。
  - `data_path` 仅作为 `legacy_data_path` 留作复现历史 spec；历史复现（如需要精确重放原误配）必须显式标注其为非官方语义的历史误配，不得混入主榜。
  - 修改仓库外 runner 后，在本机运行 `venv\Scripts\python.exe -m pytest tests/test_mot_v2_external_runner_semantics.py tests/test_mot_v2_bench_infra.py` 验证；其他无 G: 盘的机器会自动 skip runner 文件用例。
- **一个由本次勘误引出、但尚未在任何数据集上验证的算法假设（仅允许在允许的 dev 上验证）**：
  - 对照代码：TrackTrack 在 Dance 分支下对 New/Lost 轨迹直接把 `w/h` 速度清零；而我方 `ConsensusMotTracker.update`（`consensus_tracker.py:459-461`）对所有轨统一调用 `tr.kf.predict(dt, miss_count=tr.misses)`，`ScaleDampedKalman.predict`（`kalman.py:104-130`）对像素速度与 log 尺寸速度（`vlogw, vlogh`）使用**同一个**阻尼系数 `d=exp(-dt/tau)`，且 `miss_count` 只放大过程噪声 Q 的位置标准差、不改变 log 尺寸速度衰减。`vel_tau_sec=5.0` 在 DanceTrack 20fps 下 `tau=100` 帧（`d≈0.990`），在 MOT17 30fps 下 `tau=150` 帧（`d≈0.993`）——**Lost 期间 log 宽高速度几乎不衰减地持续外推尺度膨胀/收缩**，New 轨同样如此。
  - 假设内容：在遮挡、转身或新生轨尚未稳定时，持续外推 `vlogw/vlogh` 会系统性地把预测框拉大或拉小，损害 IoU 门控命中与关联纯度（对应 AssA/IDF1/Frag/IDSW）。
  - **纪律**：以上只是物理/机制假设，**严禁据此在 DanceTrack val、MOT17 `half_val` 或 MOT20 上改参重刷**。若验证，只能在允许的 dev 数据（如 MOT17 `half_dev` 及明确声明的新 dev 划分）上以 clean-room 自写参数化（例如状态/丢失期相关的 log 尺寸速度阻尼与尺度不确定度增长解耦）做消融；即使 dev 显著为正，也必须冻结后到**从未暴露的外部数据集**做一次预注册盲测。
- **已知协议元数据小债（本次未改行为，仅登记）**：`benchmark/mot_v2_protocols.json` 中 `mot17_train_frcnn_half_dev` 描述仍写“唯一允许调参的划分”，而 `mot20_train_half_dev` 也标了 `tuning_allowed: true`；鉴于 MOT20 train 已在 `full` 盲测暴露，当前纪律一律以本文件 §11.4 与交接顶部“禁止在 MOT20 回头调参”为准，后续协议文件升版本时同步收紧标记并补校验测试。

---

## 13. 尺度动力学开关与 MOT17 `half_dev` 预注册消融（0.4.0，2026-12-24）

### 13.1 目标与背景（为什么）

§12 勘误证实 TrackTrack 在 DanceTrack 上对 New/Lost 轨迹清零宽高速度是一条重要机制（仅修正该官方分支就使 `tt_mot_fixed` HOTA +0.362、AssA +0.516）。为在**允许调参的 dev 数据**上检验我方尺度动力学能否借鉴这一物理思想，审查 `benchmark/mot_v2_proto/kalman.py` 时发现了一个更底层的**过程噪声量纲 bug**：

- 状态向量是 `[cx, cy, log w, log h, vx, vy, vlogw, vlogh]`，其中 `log w, log h`（`_LW=2, _LH=3`）是**无量纲对数坐标**（初始方差 `0.1**2`，观测方差 `r_size_ratio**2 = 0.0025`）。
- 原 `predict` 却将像素尺度的 `std_pos = q_pos_ratio * h_px * sqrt(dt) * miss_boost` 同时赋给 `q[0], q[1], q[2], q[3]`——`log w / log h` 的过程噪声标准差在 `h_px≈100` 时高达 `5.0`（方差约 `25`，比观测方差大 4 个数量级），并且随 `miss_count` 继续放大。
- 后果（纯数值仿真证实，见 §13.5）：尺寸通道卡尔曼增益 `K_size ≈ 0.99988` 饱和，每次匹配校正几乎 100% 覆盖尺寸状态；`P[lw, vlw]` 互协方差被 `(1-K)` 因子抹平到 `≈0`，尺度速度 `vlogw` 根本学不出来。因此，在旧量纲下直接调尺度速度阻尼或清零尺度速度是**死参数**。

为**不破坏历史冻结配置的复现**，本改动以默认全关的 4 个显式开关接入原型沙箱（`ai/`、`rust/` 不使用 `ScaleDampedKalman`，零影响），仅在 MOT17 `half_dev` 上做一次性预注册消融。

### 13.2 架构与数学契约（是什么）

字段名、默认值与精确公式见 §3.4.1 契约表“尺度动力学消融开关”行；核心不变量如下：

| 契约项 | 硬约束 |
|---|---|
| 默认零副作用 | `ConsensusMotConfig()` 的 4 个新字段默认值必须保持 `False / 0.03 / 0.0 / False`；不得把消融观测到的候选值写进 dataclass 默认值 |
| 默认逐位等价 | `scale_q_unit_fix=False`、`scale_vel_tau_sec<=0` 时，`A` 与 `q` 的构造表达式和运算顺序与 0.3.x 原代码完全一致；`nonactive_scale_vel_zero=False` 时 `predict` 不修改 `x[_VLW] / x[_VLH]`，且 `nonactive` 入参被完全忽略 |
| `scale_q_unit_fix=True` | 仅把 `Q` 的 `_LW, _LH` 位置标准差换成无量纲 `std_size`（`std_size = scale_q_size_ratio * sqrt(dt) * (1 + 0.1*max(miss_count, 0))`）；`cx, cy` 仍用像素 `std_pos`，`Q` 其他分量不变 |
| `scale_vel_tau_sec > 0` | 仅覆盖 `(log w, vlogw)` 与 `(log h, vlogh)` 两对 `A` 转移块；`cx/vx`、`cy/vy` 仍用 `vel_tau_frames = vel_tau_sec * fps` |
| `nonactive_scale_vel_zero=True` | `nonactive` 判定为 predict 前的 `tr.state != "tracked"`（涵盖 `"new"` 与 `"lost"`，不含“上一帧匹配成功且已成熟”的 `"tracked"`）；在 `self.x = A @ self.x` **之前**将 `x[_VLW], x[_VLH]` 置 `0.0`，不修改 `P` |
| Clean-room 与边界 | 仅改 `benchmark/mot_v2_proto/` 与测试；`ai/`、`rust/`、golden 零改动；不 import/复制 TrackTrack 源码进仓库 |

### 13.3 预注册、范围硬锁与完整性核验（契约）

- **先写后跑**：预注册 `G:\基准测试\_mot_v2_runs\specs\scale_dynamics_half_dev_ablation_prereg.json` 于 UTC `2026-12-24T12:11:51Z` 用 `open('x')` 排他写入，SHA-256 `27AF2777C93C60CEBE95AD0561C74EFC44334E9C3254CC1D3E9AC207F64FAA8A`（写完后至今复核未变）。
- **代码 pin**：pin 的是全套件实测 **2240 passed, 2 skipped** 之后的精确代码哈希——`kalman.py` SHA-256 `A55A3BAC61124F2109F34CC8856C91EE8F264F6383C6533FBD55E5680D88716B`、`consensus_tracker.py` SHA-256 `DCAC0F8C637A8D3C2E3955C13C14C56BC649069485CA8E02EFD7BDE27634999A`。运行器在启动前和结束后两次核验代码哈希一致。
- **范围硬锁**：`scope.mode = "half_dev_only"`，只加载 Round-2 已落盘的五条件**预裁半长缓存**（`G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\cache_{A2,A1}\...`，如 `MOT17-02` 帧数 `H=300`）与已物化的 `gt_half_dev`（GT 最大帧号 `300`），脚本启动前逐序列断言 `gt_half_dev` 目录存在（绝不回退读全量 GT）。**全程未读取或评测 `half_val`、MOT20、DanceTrack。**
- **固定 16 配置（一次预注册，不追加）**：
  - 公共底参：Round-2 冻结 `selection.json` 的 `frozen_config` 15 个键原样不动（`score_calib` 开启、`min_track_len=2`、`w_app=0.35` 等全部不动，隔离尺度动力学单变量）。
  - 核心 `2×2×2` 8 格：`scale_q_unit_fix ∈ {False, True}`、`scale_vel_tau_sec ∈ {0.0（沿用 5s）, 0.8}`、`nonactive_scale_vel_zero ∈ {False, True}`，固定 `scale_q_size_ratio=0.03`。
  - `Q` 灵敏度 8 格：`scale_q_unit_fix=True` 固定，`scale_q_size_ratio ∈ {0.015, 0.06}` 与上述 4 组 `(stau, znon)` 组合交叉。
  - **tag 编码约定**：`q{0/1}` = `scale_q_unit_fix`；`r{三位}` = `scale_q_size_ratio*1000`（`r015/r030/r060` 对应 `0.015/0.03/0.06`）；`s{两位}` = `scale_vel_tau_sec*100` 百分秒（**`s80` 表示 `0.80 秒`，不是 80 秒**；`s00` 表示 `0.0` 沿用 `5s`）；`z{0/1}` = `nonactive_scale_vel_zero`。
- **预注册硬门（全部对锚点 `anchor_tag = q0r030_s00_z0`，严格/非严格不等号按预注册写死）**：
  1. 五条件 `mean_HOTA_5` 相对锚点增益 **≥ +0.20**（高于 §8.5 记录的 0.05～0.1 dev 噪声底）；
  2. CV 组 `G1`（02/05/09/11）均值 HOTA 相对锚点 **严格 > 0**；
  3. CV 组 `G2`（04/10/13）均值 HOTA 相对锚点 **严格 > 0**（CV 口径：每序列先对 5 条件取 per-seq HOTA 均值，再在组内取均值）；
  4. 最差 A2 四条件 HOTA `min_HOTA_A2_4` **≥** 锚点；
  5. 五条件总 `IDSW` **≤** 锚点；
  6. 五条件均值 `AssA` 与 `IDF1` **均 ≥** 锚点。
  - 机选顺序：在通过全部 6 门的非锚点配置中按 `(-round(Δmean_HOTA_5, 12), total_IDSW_5, tag)` 取第一；0 个通过则 `selected_tag = null`。
- **完整性硬门（先于排名计算，实测全部通过）**：
  - `anchor_tag`（即 Round-2 冻结参数 + 新开关默认值）在 5 条件 × 7 序列的 **35 个跟踪 txt 与 Round-2 落盘 txt 的 SHA-256 逐一完全相同（byte-identical）**；
  - `anchor_tag` 的 `combined` 与 `per_sequence` 所有指标与 Round-2 `eval_<cond>/metrics.json` 的**最大绝对差 = 0.0**（分片 TrackEval 与原 Round-2 评测口径严格等价）；
  - Round-2 与 dev_exp 的参考 `metrics.json`、Round-2 `selection.json` 在运行后 SHA-256 全部未变；
  - `integrity_report.json` 于 UTC `2026-12-24T12:15:08Z` 落盘，总运行耗时约 **3 分 10 秒**（CPU 逻辑核 8..23 亲和性绑定、BLAS 线程=1、12 workers 跟踪、每条件 4 parts × 4 workers TrackEval）。

### 13.4 实测结果与预注册判定

产物根目录：`G:\基准测试\_mot_v2_runs\scale_dynamics_half_dev_ablation\`（`integrity_report.json`、`selection.json`、`ranking.json`、`factorial_effects.json`、`dev_ablation_report.md`、`posthoc_descriptive_analysis.json` 及分条件 `eval_<cond>/metrics.json`）。

**锚点与参照（五条件 `half_dev` COMBINED，百分制）**：

| 参照 | mean HOTA | min A2 HOTA | mean AssA | mean IDF1 | total IDSW | total Frag | CV G1 | CV G2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `anchor_r2`（Round-2 冻结） | 52.9484 | 51.624 | 61.5658 | 63.3674 | 821 | 3654 | 48.4792 | 50.8749 |
| `Calib_def`（附加参照，只读复用） | 52.3812 | 50.668 | 61.0280 | 62.9470 | 839 | 3589 | 48.2206 | 50.1392 |

**全部 16 配置结果（按 mean HOTA 降序）**：

| tag | qfix | s_q | stau(s) | znon | mean HOTA | ΔHOTA | min A2 | mean AssA | mean IDF1 | IDSW tot | Frag tot | ΔG1 / ΔG2 | 预注册 6 门结果 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `q1r060_s80_z1` | 1 | 0.06 | 0.8 | 1 | 53.1240 | **+0.1756** | 51.766 | 61.769 | 63.662 | 807 | 3550 | +0.112 / +0.257 | 5/6（仅 g1 未过） |
| `q1r030_s00_z1` | 1 | 0.03 | 0.0 | 1 | 53.1102 | **+0.1618** | 51.754 | 61.789 | 63.759 | 805 | 3499 | +0.299 / +0.273 | 5/6（仅 g1 未过） |
| `q1r015_s80_z1` | 1 | 0.015 | 0.8 | 1 | 53.1098 | **+0.1614** | 51.658 | 61.778 | 63.819 | 813 | 3482 | +0.290 / +0.230 | 5/6（仅 g1 未过） |
| `q1r030_s80_z1` | 1 | 0.03 | 0.8 | 1 | 53.1084 | **+0.1600** | 51.727 | 61.788 | 63.726 | 809 | 3493 | +0.218 / +0.300 | 5/6（仅 g1 未过） |
| `q1r060_s00_z1` | 1 | 0.06 | 0.0 | 1 | 53.1010 | **+0.1526** | 51.744 | 61.732 | 63.661 | 802 | 3553 | +0.135 / +0.241 | 5/6（仅 g1 未过） |
| `q1r015_s00_z1` | 1 | 0.015 | 0.0 | 1 | 53.0724 | +0.1240 | 51.615 | 61.734 | 63.778 | 804 | 3506 | +0.188 / +0.199 | 4/6（g1、g4 未过） |
| `q1r060_s80_z0` | 1 | 0.06 | 0.8 | 0 | 52.9822 | +0.0338 | 51.690 | 61.544 | 63.421 | 815 | 3488 | -0.102 / +0.165 | 3/6 |
| `q0r030_s00_z1` | 0 | 0.03 | 0.0 | 1 | 52.9486 | +0.0002 | 51.624 | 61.566 | 63.368 | 821 | 3654 | 0 / 0 | 4/6（g1、g2 未过） |
| `q0r030_s80_z0` | 0 | 0.03 | 0.8 | 0 | 52.9486 | +0.0002 | 51.624 | 61.566 | 63.368 | 821 | 3654 | 0 / 0 | 4/6（g1、g6 未过） |
| `q0r030_s80_z1` | 0 | 0.03 | 0.8 | 1 | 52.9486 | +0.0002 | 51.624 | 61.566 | 63.368 | 821 | 3654 | 0 / 0 | 4/6（g1、g6 未过） |
| `q0r030_s00_z0` (anchor) | 0 | 0.03 | 0.0 | 0 | 52.9484 | 0 | 51.624 | 61.566 | 63.367 | 821 | 3654 | 0 / 0 | 锚点（不参选） |
| `q1r015_s80_z0` | 1 | 0.015 | 0.8 | 0 | 52.8576 | -0.0908 | 51.707 | 61.286 | 63.391 | 825 | 3407 | -0.191 / -0.023 | 1/6 |
| `q1r060_s00_z0` | 1 | 0.06 | 0.0 | 0 | 52.8424 | -0.1060 | 51.713 | 61.279 | 63.211 | 822 | 3456 | -0.287 / -0.113 | 1/6 |
| `q1r030_s80_z0` | 1 | 0.03 | 0.8 | 0 | 52.8038 | -0.1446 | 51.621 | 61.191 | 63.172 | 834 | 3430 | -0.262 / -0.039 | 0/6 |
| `q1r030_s00_z0` | 1 | 0.03 | 0.0 | 0 | 52.7548 | -0.1936 | 51.618 | 61.151 | 63.160 | 850 | 3376 | -0.550 / -0.090 | 0/6 |
| `q1r015_s00_z0` | 1 | 0.015 | 0.0 | 0 | 52.7464 | -0.2020 | 51.569 | 61.155 | 63.336 | 848 | 3363 | -0.442 / -0.138 | 0/6 |

（注：表中 `mean AssA`/`mean IDF1` 为显示保留 3 位小数，硬门判定使用未截断均值浮点。三个 `q0` 非锚点配置 mean HOTA 均为 `52.9486`（仅比锚点高 `0.0002`）、mean IDF1 均为 `63.3676`；其中 `q0r030_s00_z1` 的 `mean AssA=61.5658` 与锚点相等故 `g6` 通过（仅 `g1/g2` 未过），而 `q0r030_s80_z0` 与 `q0r030_s80_z1` 的 `mean AssA=61.5656` 比锚点低 `0.0002` 故 `g6` 也未过，精确原值见 `ranking.json`。）

**预注册正式判定**：

- **通过全部 6 道硬门的非锚点配置数 = 0 / 15**，`selection.json` 如实记录 **`selected_tag = null`**（文件 SHA-256 `45897CEE12CF8B3A8C0544C1A9446A14BF5AED9F749818E6D1A84FF05BE04324`），`blind_test = null`，`product_landing = False`。
- 按 `no_escape` 预注册条款：**不放宽 `+0.20` 阈值、不更换锚点、不追加第二轮网格、不拿表现最好的配置去 `half_val`/MOT20/DanceTrack 验证**。
- 但必须如实区分两个事实：① 没有配置达到本次设定的 `+0.20` HOTA 幅度门；② 有 **5 个配置恰好只差了 `g1` 这一条**（其余 5 条 HOTA 最差值、双 CV 组、IDSW、AssA/IDF1 硬门全过），表明尺度动力学组合存在**真实且方向一致的 dev 正信号**，只是幅度落在 `+0.12～+0.176 HOTA` 区间，低于本次预注册设定的幅度阈值。

### 13.5 因子简单效应与机制归因（事后描述性分析，不改变 `selected_tag=null`）

以下分析写入独立的 `posthoc_descriptive_analysis.json`，仅作机制理解与下一轮 dev 假设设计输入，**不构成对预注册结果的改写**。

**1. 核心 8 格条件简单效应**（`s_q=0.03` 固定，对另一个因子的两个水平取平均）：

| 指标 | `znon` 效应 @ `qfix=0`（旧 Q） | `znon` 效应 @ `qfix=1`（修 Q） | `qfix` 效应 @ `znon=0` | `qfix` 效应 @ `znon=1` |
|---|---:|---:|---:|---:|
| mean HOTA (5) | **+0.0001** | **+0.3300** | -0.1692 | **+0.1607** |
| mean AssA (5) | +0.0000 | **+0.6177** | -0.3949 | **+0.2228** |
| mean IDF1 (5) | +0.0001 | **+0.5766** | -0.2013 | **+0.3752** |
| total IDSW (5) | 0 | **-35** | +21 | **-14** |
| total Frag (5) | 0 | +93 | **-251** | **-158** |

读数要点：
- **`znon` 的效果强烈依赖于 `qfix`**：旧量纲下开不开 `nonactive_scale_vel_zero` 几乎完全等价（IDSW/Frag 零变化、HOTA 差 `0.0002` 以内）；只有先修复 `Q` 量纲，`znon` 才释放出 `+0.33 HOTA / +0.62 AssA / -35 IDSW` 的强正效应。
- **单独修 `Q`（`qfix=1, znon=0`）是双刃剑**：它让尺寸速度重新学习并参与遮挡外推，一方面大幅降低 `Frag`（平均 -251），另一方面让未观测时的错误尺度外推进入关联代价，导致 `AssA` 下降 `-0.395`、HOTA 下降 `-0.169`、IDSW 增加 `+21`。把非活跃轨的尺度速度清零（`znon=1`）恰好**消除了这部分错误外推**：保留了 HOTA/AssA/IDF1 增益与 IDSW 下降，同时 `Frag` 仍比原锚点低（例如 `q1r030_s00_z1` 的 `Frag=3499` 对锚点 `3654`，少 `155` 次；相对纯 `qfix,znon=0` 的 `3376` 则多 `123` 次）。
- **最简两开关组合 `q1r030_s00_z1`**（只需 `scale_q_unit_fix=True` + `nonactive_scale_vel_zero=True`，`scale_vel_tau_sec` 保持 `0.0` 不改）：相对锚点 HOTA **+0.1618**（53.1102−52.9484）、AssA **+0.2228**（61.7886−61.5658）、IDF1 **+0.3918**（63.7592−63.3674）、min A2 **+0.130**、IDSW **-16**、Frag **-155**、G1 **+0.299** / G2 **+0.273**；相对 `Calib_def` 更是全维度领先（mean HOTA +0.729、min A2 +1.086、IDF1 +0.812、IDSW -34、Frag -90）。相对 `s_q` 灵敏度看，`0.015 / 0.03 / 0.06` 三个值在 `znon=1` 下都能把 mean HOTA 推到 `53.07～53.12`，说明效果**不是单点魔法数字伪影**，而是对 `s_q` 在 `[0.015, 0.06]` 范围内相当稳健的结构性效应。

**2. 为什么旧 `Q` 会废掉尺度速度——纯数值机制验证**（纯合成 40 帧尺寸平滑收缩轨迹，不读任何数据集）：

| 指标（第 6～40 帧均值） | `qfix=False`（旧量纲） | `qfix=True`（修量纲，`s_q=0.03`） |
|---|---:|---:|
| 尺寸通道卡尔曼增益 `K_size` | **0.999880**（饱和） | **0.541151**（正常融合） |
| 互协方差 `P[lw, vlw]` 绝对值均值 | **≈ 0（抹平）** | **0.000215**（正常建立） |
| 尺度速度 `vlogw` 绝对值均值 | **0.000021** | **0.005760**（约 275 倍） |
| 校正前尺寸对数预测误差 | **0.005999** | **0.000552**（缩小约 10.9 倍） |

数学解释：在 legacy `predict` 中，每帧 `P[lw,lw]` 被注入约 `25` 的像素级方差，远大于 `R_size=0.0025`，于是 `K = P/(P+R) ≈ 1`；`correct` 后尺寸互协方差被 `(1-K)` 压缩到近零，速度状态无法从尺寸观测获得信息更新，`vlogw` 始终近零。这从机理上证明了两点：① 旧 KF 中“尺度速度外推”名存实亡，遮挡期实际是纯随机游走的尺寸先验；② `scale_q_unit_fix` 才是激活尺度动力学的必要前提。

### 13.6 维护指南与下一步纪律

- **代码维护**：
  - 修改 `kalman.py` 或 `consensus_tracker.py` 的默认行为属于破坏性变更：必须先跑 `tests/test_mot_v2_scale_dynamics.py` 的 `np.array_equal` 对拍与 `tests/test_mot_v2_consensus.py` 默认值契约；历史冻结配置复现依赖默认关闭。
  - 纯合成验证命令：`venv\Scripts\python.exe -m pytest tests/test_mot_v2_scale_dynamics.py tests/test_mot_v2_consensus.py tests/test_mot_v2_proto.py -q`；全套件 `venv\Scripts\python.exe -m pytest tests/`。
  - 复现本次 dev 消融（**仅供只读核对；正式目录有 `spec_lock.json`/`selection.json`，运行器拒绝覆盖重跑**）：结果与自包含脚本在 `G:\基准测试\_mot_v2_runs\scale_dynamics_half_dev_ablation\`，运行脚本 SHA-256 `5B0B1101FBD6C7E9D96121455724FD597D06A108112148AA9D917152ECAC915B`。若需重跑验证确定性，必须复制到**全新目录**并修改脚本内 `RUN_ROOT`/`PREREG_PATH` 指向新的独立复核 spec，不得覆盖本目录。
- **禁止把本次 dev 观测直接带去已暴露集合**：严禁现在把 `q1r030_s00_z1`（或任何 `z1` 组合）拿去 `half_val`、MOT20 或 DanceTrack 跑“确认性测试”。这些集合已暴露，本次结果本身也是看了它们的替代 dev 信息后设计的，再跑已暴露集会制造不可信的假阳性。
- **下一轮正确路线（须另开新一轮预注册，本任务不执行）**：
  1. **先解决“盲测集已枯竭”问题**：本地 MOT17 train（两半）、MOT20 train、DanceTrack val 均已暴露。下一轮若要把 `qfix + znon` 方向推向验证，必须先引入**从未接触过 GT 的外部数据**（例如 DanceTrack `train`——本机未下载，官方 GT 公开；或 SportsMOT val）。若要利用其中一部分做 dev 调参/细化，必须事先划定另一半或另一数据集作为**一次性盲测集**，并在跑任何跟踪前写入不可覆盖的预注册。
  2. **在新 dev 假设上值得检验的改进点**（仅作下轮设计输入，本轮不跑）：`znon` 相对纯 `qfix` 会带来约 `+93` 的组内 Frag 增加（尽管仍低于 legacy 锚点），且 `qfix` 下像素位置 Q 与 log 尺寸 Q 的时间尺度耦合（`q_pos_ratio` 与 `r_size_ratio` 比例）尚未正交解耦；可探索非活跃轨仅清零长时丢失/未成熟轨的尺度速度、或把尺度速度阻尼时间常数与 `r_size_ratio` 联合做小规模因子消融。任何候选只有先在允许的 dev 上过预注册硬门，再到**未暴露外部盲测集**一次性通过 P3，才谈得上进入 `ai/` + `rust/` 产品双实现（届时 clean-room 双端实现必须直接使用正确量纲，不得把 legacy 量纲 bug 移植进产品）。

### 13.7 后续外部 dev 阵地落地（0.4.1 交叉引用，完整契约见专项文档）

上文第 1 点提到的“获取从未暴露的外部数据并分清 dev 与一次性盲测角色”已通过 **选项 A（DanceTrack `train` 40 序列）** 落地，完整预注册哈希、角色名单、密封机制、特征缓存封存与首轮 dev 读出见专项文档 [dancetrack-train-dev-blind-protocol](dancetrack-train-dev-blind-protocol.md)（1.0.0）。要点摘录：

- `train` 40 序列在预注册后以固定盐值 SHA-256 排序切成 **20 `dev`**（`DanceTrack\train_dev`，可调参，5 折 CV 各 4 条）与 **20 `blind_reserved`**（GT 只在密封 zip 中，特征缓存 41 文件 SHA-256 在任何 dev 跟踪前封存）。
- 在该全新 `train_dev` 上首轮只跑预先冻结的固定 6 方面板：`cm_qfix_z1`（即 §13 的 `q1r030_s00_z1`）对 `cm_r2frozen` COMBINED HOTA 仅 `+0.060`，且 **5 折只赢 2 折**（等权逐序列均值 HOTA 反而 `44.1375 vs 44.3733`，9 胜 11 负），预注册盲测提名门 `c2` 未过，且落后正确配置的 `tt_mot_fixed`（`dataset="DanceTrack"`，HOTA 48.792）**−1.774 HOTA**。**正式结果 `blind_candidate = null`，20 条盲测序列零暴露**，P3 产品落地不触发。
- 跨域检验启示：§13 在 MOT17 `half_dev` 看到的 `qfix+znon` 小幅正信号**在 DanceTrack 域 dev 上未能转化为跨序列一致的 HOTA 优势**（COMBINED 微涨由少数长序列拉动，IDF1/AssA/Frag 对锚点有改善但折间不稳）。后续在 `train_dev` 上必须把**等权逐序列/折均值一致性**与 TrackTrack 真标尺（`tt_mot_fixed`）写进新的 dev 预注册门。
- 方向 1（0.5.0）：随后完成 `train_dev` 2⁴ 全因子（`tai_active_only`、`tai_iou_thresh`、低分线性外观、`w_angle`）与**双 dev 联合 4×2×2 网格**（低分非对称/门控外观融合 × `min_track_len{2,3}` × `w_angle{0,0.05}`，同一配置须同时过 DanceTrack `train_dev` 与 MOT17 `half_dev` 硬门），三轮 dev 均未过门（均 `selected_tag=null`）。关键跨域结论：**在互最近邻混池内做低分代价折扣会扰乱列 `argmin` 竞争秩序导致 IDSW 翻倍（两域一致）**；而 **`min_track_len=3` 能跨域降低 IDSW**（M 池 −9~13%、D 池 −3~4%），但会带来晚 1 帧确认输出的轻微早期 HOTA 损失与折胜率瓶颈。完整证据见 [dancetrack-train-dev-blind-protocol](dancetrack-train-dev-blind-protocol.md) §6–7。

---

## 14. B-算法关联结构重构：Active/Lost 池隔离、窗口确认与新生低分补配（0.6.0）

### 14.1 目标与背景（为什么）

第七次交接停住点用户拍板 **`先 A，若 0 过门自动转 B-算法`**。选项 A（既有结构开关 2×2×2，模型代码零改动，完整契约与数据见专项协议 1.3.0 §8）以 **0/7 过门、`selected_tag=null`** 结束，按预授权自动进入本节 B-算法。B-算法的设计针对选项 A 暴露出的三个已被源码与双 dev 数据证实的瓶颈：

1. **Active/Lost 在互最近邻矩阵里的竞争方向**：选项 A 的 `two_stage` 证明“按分数分阶段且排除 `misses>0`”会破坏 Lost 找回（D Frag 虽从 3142 降到 2780，AssA 却掉 1.87、HOTA 掉 1.55）；因此 B-算法改为检验**按轨迹当前活性（`misses==0` vs `misses>0`）分池**，且 Lost 池保留剩余高分与低分的双通道找回能力（不套 `two_stage` 的 `misses==0` 过滤）。
2. **新生轨确认对“首 miss 即删”与“高分独占”的硬耦合**：源码核实 `new_pool` 只配剩余 `high_ids`，而 legacy 未成熟分支在 `strict_new_removal=False` 时**不检查 `track_buffer`**（无限期滞留 `state="new"` 轨，并在 `tai_active_only=False` 下继续参与 TAI）。选项 A 证实无界 `strict_new_removal=False` 使 M IDSW 从 805/701 反升到 906/825。因此新确认机制必须**有界窗口 + 连续 miss 双上限**，并独立检验新生轨对剩余低分框的补配。
3. **TrackTrack 源码交叉参照（只读核实机制，clean-room 自写，不复制代码）**：TrackTrack 官方 `tracker.py`/`track.py` 在 Stage 1 用 **`Tracked ∪ Lost` 单一联合池**，但代价在**高、低分所有列都保留 `0.5*cos_dist`**（单 EMA 特征，`alpha=0.95`，`beta = alpha + (1-alpha)*(1-score)` 慢更新），叠加 `0.5*iou_dist(HMIoU) + 0.1*conf_dist + 0.05*angle_dist*det_score`（角度代价乘检测分数）与低列固定罚 `penalty_p=0.2`，且 `dets_95=dets` 时 `dets_del` 为空（`penalty_q` 不生效）；其 `New` 轨（Stage 2）同样**只配剩余高分**且**未匹配立即 `mark_removed`**，`min_len=3` 在线确认、前两帧不回填；TAI-NMS 池为 `Tracked ∪ New`（排除 `Lost`）。这说明 TrackTrack 既**不是**靠隔离 Active/Lost 池取胜，也**不是**靠放宽新生轨确认取胜。

### 14.2 新增机制数学与行为契约（clean-room，默认关闭逐位等价）

完整字段表已同步 §3.4.1。核心不变量与边界契约如下：

| 机制 / 开关 | 精确数学与行为契约 |
|---|---|
| `mature_pool_mode`（默认 `"inherit"`） | `"inherit"` 逐字走原 `low_conf_mode` 分支。`"active_first"` / `"active_first_low_app"` 时忽略 `low_conf_mode`：帧首 `mature`（`history_count >= min_track_len`，按 `track_id` 升序）拆为 `active_mature`（`misses==0`）与 `lost_mature`（`misses>0`）。Stage A：`active_mature` × `concat(high_ids, low_ids)`，`apply_penalty_low=True`，立即登记 `_matched`/`_det_matched`；Stage L：`lost_mature` × 剩余 `main_dets`（不在 `_det_matched` 中），`apply_penalty_low=True`，`low_mask` 按 `conf < _eff_high` 精确计算。`"active_first_low_app"` 在 Stage L 传 `no_app_on_low_override=False`。 |
| 隔离性质（数学保证） | Stage A 矩阵行集仅为 Active 成熟轨，故 `consensus_peel` 列 `argmin` `best_t(j)` 只在 Active 集合内取值，**Lost 轨不可能赢得某列 `argmin` 去阻断 Active 互优对**；Stage L 输入排除 Stage A 已登记 det（且 `_register` 二次查重），Active 轨对检出拥有排他优先权，Lost 轨只在 Lost 内部互最近邻竞争剩余检出。 |
| `no_app_on_low_override`（默认 `None`） | `_build_cost` 与 `_match_pool` 的可选关键字参数。`None` 时执行原语句 `if low_mask is not None and cfg.no_app_on_low: app_valid &= ~low_mask[None, :]`；`False` 时不屏蔽低列外观（进入 `_combine` 权重归一化），而 `apply_penalty_low=True` 时 `penalty_low` 仍由 `low_mask` 加上。非 `None` 仅支持 `low_app_fusion_mode == "inherit"`，否则在函数开头（空矩阵也生效）抛 `ValueError`。 |
| `confirm_mode="windowed"`（默认 `"inherit"`） | 固定先验 `tentative_max_misses=1`、`tentative_window=4`（本实验**不扫参**），忽略 `strict_new_removal`。`_CTrack` 新增 slot `birth_frame`（出生时 `frame_idx`）。`_apply_matches` 之后，对 `history_count < min_track_len` 的仍未成熟轨：未匹配则 `misses += 1`（已匹配者 `misses` 已为 0），令 `age = frame_idx - birth_frame + 1`，若 **`age >= tentative_window` 或 `misses > tentative_max_misses`** 则删除。存活未成熟轨 `state` 保持 `"new"`（不输出）；累计命中达到 `min_track_len` 的那帧由 `_apply_matches` 置 `"tracked"` 并当帧输出。在 `min_track_len=3, window=4, max_miss=1` 下等价于“4 帧寿命窗口内累计 3 次命中且连续 miss ≤1”（如 `hit, miss, hit, hit` 第 4 帧确认输出），同时**杜绝窗口外第 5 帧僵尸匹配**（即使第 4 帧匹配后仍 `hc<min_track_len` 也当帧末删除）。 |
| `tentative_low_match`（默认 `False`） | `False` 逐字走原 `new_pool` 高分匹配块。`True` 时在主关联与 OCR 之后分两阶段：T1 与原 `new_pool` × 剩余 `high_ids` 完全相同；T2 对 T1 未登记的 `rem_new` × 剩余 `low_ids`（`_match_pool` 传 `apply_penalty_low=True`、`low_mask` 全 True、`no_app_on_low_override=None`）。T2 只捡剩余低分，不抢成熟轨或 T1 已占 det，永不触发 `_birth`（出生仍只用 `high_ids`）。 |

### 14.3 测试、逐位等价铁证与预注册契约

- **新增单测 `tests/test_mot_v2_struct_isolation.py`（10 项，纯合成 CPU，2.2s）**：新字段默认值、`birth_frame`、默认 `inherit` 下改变窗口参数完全不变与跨参数 `np.array_equal` 对拍、Active/Lost 池调用结构隔离与 override 透传、**端到端反例证明 legacy 下 Lost 抢走 Active 低分而 `active_first` 下 Active 保住低分**、`no_app_on_low_override` 公式 `np.array_equal` 与空输入报错、`windowed` 四类生命周期边界（非连续确认、连续 miss 上限、窗口年龄上限、`min_track_len > tentative_window` 末帧匹配仍删、忽略 `strict_new_removal`）、`tentative_low_match` T1/T2 补配确认、非法参数报错、`assert_import_clean` 子进程守护。
- **12,000 帧跨模块逐位对拍**：把改动前备份模块（SHA-256 `2584C1F9...15FA`）通过 `importlib` 独立加载，与改动后模块在 **200 组随机 legacy 配置 × 60 帧**（覆盖 `low_conf_mode`、低分外观 `min_only`/`gated_min`/`inherit`、OCR、ORU、`hungarian`、TAI、`score_calib` 等随机组合）上逐帧对拍：所有输出 `track_id`/`score` 精确相等、框 `np.array_equal`、内部 `(track_id, history_count, misses, state)` 全等，**12,000 帧 100% 通过**。
- **12 格非退化单测**：`test_prereg_12_candidate_grid_non_degenerate` 在精确预注册底参下跑 3 个独立不相干合成场景，断言 **12 个候选配置输出签名两两不同且均不同于锚点 `cm_qfix_z1`**，从单测层面杜绝空操作重复格。
- **预注册前全套件**：`venv\Scripts\python.exe -m pytest tests/ -q` 实测 **2259 passed, 2 skipped**（61.33s，2249 + 10）。代码 pin：`consensus_tracker.py` SHA-256 `CB41625500843AE327A47670A4B1E58B0637C6C0573CF03433348CC031F498BC`，`tests/test_mot_v2_struct_isolation.py` SHA-256 `1DC7CA5AA464B766F0DE1CCD7AF8983E21DC41B674E8B4F4B2A901DF75C4CB1C`；`kalman.py`/`score_calib.py`/`mot_v2_eval.py` 等其余 5 个运行文件及运行器脚本自身 SHA-256 全部写入预注册 `code_pin_sha256` 与 `runner_script_pin`。
- **预注册（`open('x')` 先于运行目录创建）**：`G:\基准测试\_mot_v2_runs\specs\dual_dev_b_algo_struct_prereg.json`，UTC `2026-12-25T04:03:27Z`，SHA-256 `9C1F3851CB204E327AD75F2D8CF6A7AEF8A19A86D0347BC4111DA4F71C9D42FF`。运行目录 `G:\基准测试\_mot_v2_runs\dual_dev_b_algo_struct\` 由脚本在运行前校验预注册存在且目录尚不存在后排他 `mkdir(exist_ok=False)` 创建，顶层产物全部 `open('x')`。
- **硬门锚点选择的严格性**：1 个参考锚点 `cm_qfix_z1`（`min_track_len=2`，全部新开关默认）+ 12 个结构候选（`min_track_len=3` 固定，`3` 种池模式 × `2` 种确认模式 × `2` 种新生低分补配全因子）。**全部 8 条跨域硬门锚定真实基线 `cm_qfix_z1`（`l2`）而非弱化的 `l3` 对照**，候选必须真刀真枪战胜 `cm_qfix_z1`。`p0_c0_t0`（=`min_track_len=3` 全 legacy 新开关）作为非参选负对照包含在 12 格中。
- **四束历史参照完整性核验（先于排名）**：`cm_qfix_z1` 输出同时对首轮 `cm_qfix_z1`（D）/ `q1r030_s00_z1`（M）与选项 A `mp_l2_s1`（D+M）核验；`p0_c0_t0` 同时对选项 A `mp_l3_s1` 与第三轮 `off_l3_w00` 核验。合计 **220 次 txt SHA-256 比对全部逐字节相同**（`integrity_report.json` `txt_sha256_checks_total=220`），各束指标 `max_abs_diff` 均为 **`0.0`**。运行前后盲测缓存 41 文件与封存清单、密封 GT zip 容器哈希全部不变（主会话运行后再次独立用原生 PowerShell `Get-FileHash` 复核一致），明文盲测目录 `gt.txt` 为 0，盲测跟踪/评测/读 GT 均为 `False`。
- **执行与硬门公式**：715 个独立序列任务（16 进程，`BLAS=1`）跟踪 **138.2s**，全程 **222.9s**，**退出码 `0`**，无报错。8 条跨域晋升硬门（`d1` 等权 HOTA ≥+0.30、`d2` ≥4/5 折胜、`d3` D IDSW 严格更低、`d4` D Frag 不增、`d5` D HOTA/AssA/IDF1 不降、`m1` M 五条件 mean HOTA 不降、`m2` M 总 IDSW 不增、`m3` M min A2 不降，`round(diff, 12)` 精度）与机选规则同第三轮/选项 A。

### 14.4 实测结果（tracker-only，0~100，IDSW/Frag 为次数）

锚点与主对手：
- 锚点 `cm_qfix_z1`：D HOTA `47.018`、等权 `44.1375`、AssA `32.019`、DetA `69.358`、IDF1 `47.376`、IDSW `1520`、Frag `3142`；M 五条件 mean HOTA `53.1102`、min A2 `51.754`、总 IDSW `805`、总 Frag `3499`。
- 主对手 `tt_mot_fixed`（只读复用首轮）：D HOTA `48.792`、等权 `46.958`、AssA `33.698`、IDF1 `48.993`、IDSW `1401`、Frag `2656`。

全部 13 配置双域结果（按 D 等权 HOTA 降序）：

| 排名 | tag | D HOTA | D 等权 HOTA | ΔD 等权 | D AssA | D DetA | D IDF1 | D IDSW | D Frag | D 折胜(/5) | M mean HOTA | M minA2 | M IDSW | 未过门编号 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `p2_c1_t0` | 47.038 | 44.505 | +0.368 | 32.116 | 69.195 | 47.906 | 1556 | 3369 | 2 | 52.729 | 50.988 | 779 | d2, d3, d4, m1, m3 |
| 2 | `p2_c0_t0` | 47.072 | 44.453 | +0.315 | 32.138 | 69.247 | 47.914 | 1547 | 3353 | 2 | 52.756 | 50.913 | 755 | d2, d3, d4, m1, m3 |
| 3 | `p2_c0_t1` | 47.029 | 44.430 | +0.292 | 32.112 | 69.183 | 47.822 | 1606 | 3416 | 2 | 52.674 | 51.216 | 846 | d1, d2, d3, d4, m1, m2, m3 |
| 4 | `p2_c1_t1` | 46.919 | 44.349 | +0.211 | 31.967 | 69.180 | 47.624 | 1625 | 3427 | 2 | 52.655 | 51.225 | 868 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 5 | `p0_c0_t1` | 47.127 | 44.287 | +0.150 | 32.228 | 69.217 | 47.564 | 1502 | 3127 | 1 | 52.881 | 51.786 | 827 | d1, d2, m1, m2 |
| 6 | `p0_c1_t0` | 47.147 | 44.277 | +0.139 | 32.282 | 69.147 | 47.774 | 1461 | 3101 | 2 | 53.000 | 51.365 | 720 | d1, d2, m1, m3 |
| 7 | `p0_c0_t0` | 47.155 | 44.273 | +0.136 | 32.268 | 69.198 | 47.716 | 1453 | 3093 | 2 | 53.013 | 51.311 | 701 | d1, d2, m1, m3 |
| 8 | `p0_c1_t1` | 47.092 | 44.265 | +0.127 | 32.225 | 69.121 | 47.508 | 1508 | 3137 | 1 | 52.851 | 51.796 | 865 | d1, d2, m1, m2 |
| 9 | `p1_c0_t0` | 46.888 | 44.173 | +0.036 | 31.982 | 69.015 | 47.979 | 1498 | 3153 | 3 | 52.656 | 50.884 | 735 | d1, d2, d4, d5, m1, m3 |
| 10 | `p1_c1_t0` | 46.865 | 44.163 | +0.026 | 31.925 | 69.074 | 47.975 | 1502 | 3159 | 3 | 52.641 | 50.941 | 762 | d1, d2, d4, d5, m1, m3 |
| 11 | `cm_qfix_z1` | 47.018 | 44.137 | +0.000 | 32.019 | 69.358 | 47.376 | 1520 | 3142 | 0 | 53.110 | 51.754 | 805 | 锚点（不参选） |
| 12 | `p1_c0_t1` | 46.683 | 44.018 | -0.119 | 31.704 | 69.024 | 47.613 | 1549 | 3198 | 3 | 52.625 | 51.315 | 827 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 13 | `p1_c1_t1` | 46.598 | 43.962 | -0.176 | 31.585 | 69.037 | 47.564 | 1554 | 3202 | 3 | 52.617 | 51.324 | 855 | d1, d2, d3, d4, d5, m1, m2, m3 |

各候选相对 `tt_mot_fixed` 的 D 池差距（描述性）：

| tag | ΔHOTA vs tt | ΔAssA vs tt | ΔIDF1 vs tt | ΔIDSW vs tt | ΔFrag vs tt |
|---|---:|---:|---:|---:|---:|
| `p2_c1_t0` | -1.754 | -1.582 | -1.087 | +155 | +713 |
| `p2_c0_t0` | -1.720 | -1.560 | -1.079 | +146 | +697 |
| `p2_c0_t1` | -1.763 | -1.586 | -1.171 | +205 | +760 |
| `p2_c1_t1` | -1.873 | -1.731 | -1.369 | +224 | +771 |
| `p0_c0_t1` | -1.665 | -1.470 | -1.429 | +101 | +471 |
| `p0_c1_t0` | -1.645 | -1.416 | -1.219 | +60 | +445 |
| `p0_c0_t0` | -1.637 | -1.430 | -1.277 | +52 | +437 |
| `p0_c1_t1` | -1.700 | -1.473 | -1.485 | +107 | +481 |
| `p1_c0_t0` | -1.904 | -1.716 | -1.014 | +97 | +497 |
| `p1_c1_t0` | -1.927 | -1.773 | -1.018 | +101 | +503 |
| `cm_qfix_z1` | -1.774 | -1.679 | -1.617 | +119 | +486 |
| `p1_c0_t1` | -2.109 | -1.994 | -1.380 | +148 | +542 |
| `p1_c1_t1` | -2.194 | -2.113 | -1.429 | +153 | +546 |

三因子描述性主效应均值（仅在 12 个 `min_track_len=3` 候选内按水平平均，不参与门控）：

| 因子水平 | 格数 | D 等权 HOTA | D COMBINED HOTA | D AssA | D DetA | D IDF1 | D IDSW | D Frag | M mean HOTA | M minA2 | M IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mature_pool_mode=inherit` | 4 | 44.275 | 47.130 | 32.251 | 69.171 | 47.641 | 1481.0 | 3114.5 | 52.9363 | 51.565 | 778.2 |
| `mature_pool_mode=active_first` | 4 | 44.079 | 46.758 | 31.799 | 69.037 | 47.783 | 1525.8 | 3178.0 | 52.6346 | 51.116 | 794.8 |
| `mature_pool_mode=active_first_low_app` | 4 | 44.434 | 47.014 | 32.083 | 69.201 | 47.816 | 1583.5 | 3391.2 | 52.7035 | 51.085 | 812.0 |
| `confirm_mode=inherit` | 6 | 44.272 | 46.992 | 32.072 | 69.147 | 47.768 | 1525.8 | 3223.3 | 52.7674 | 51.238 | 781.8 |
| `confirm_mode=windowed` | 6 | 44.253 | 46.943 | 32.017 | 69.126 | 47.725 | 1534.3 | 3232.5 | 52.7488 | 51.273 | 808.2 |
| `tentative_low_match=False` | 6 | 44.307 | 47.028 | 32.119 | 69.146 | 47.877 | 1502.8 | 3204.7 | 52.7992 | 51.067 | 742.0 |
| `tentative_low_match=True` | 6 | 44.218 | 46.908 | 31.970 | 69.127 | 47.616 | 1557.3 | 3251.2 | 52.7171 | 51.444 | 848.0 |

产物 SHA-256：
- `selection.json`：`F5C447E93D79CA196839CDBE52243206E35B1F3A657132759A7BB5FB91A74850`
- `ranking.json`：`138E09BC1B3A9758620EC5D89441D44B2CAC7A8E38CE23D5DC042B0E35C116A1`
- `metrics_d.json`：`8D39ED6299AAACB83CA751E765CE95918EE0BA2B01590C03B9BA6AAD08752AA9`
- `integrity_report.json`：`25779F37299308D98005F8F5C98F188737EF1876B0DCAF8DA7D12C55FB755D43`
- `b_algo_report.md`：`8B45D096D81A49C4FAB51C1547F40540B43C176DD315C0AD8AE1363865E74682`

### 14.5 正式预注册判定与深度机制归因

- **正式判定**：12 个非锚点候选中 **0 / 12** 通过全部跨域硬门，`selection.json` 记录 **`"selected_tag": null`**，`blind_worthy_count=0`，`post_b_routing="STOP_NO_AUTO_MORE_DEV_GRID_REPORT_TO_USER"`。盲测 20 序列继续保持 100% 零暴露，P3 产品落地不触发。按 `no_escape` 条款**未追加任何网格、未换底参、未放宽硬门，已停止自动 dev 迭代**。
- **表面最接近的候选也未过 5 道门**：第 1 名 `p2_c1_t0`（`active_first_low_app` + `windowed` + `t0`，`l3`）D 等权 HOTA `44.505`（比锚点 **+0.368**，过 `d1`）、D IDF1 `47.906`（把对 `tt_mot_fixed` 的 IDF1 差距从锚点的 −1.617 缩到 **−1.087**；上轮 `lin_l3_w05` 曾缩到 −0.409，但也未过门），但它挂在 `d2`（折胜仅 **2/5**）、`d3`（D IDSW **1556** 比锚点 1520 更多）、`d4`（D Frag **3369** 比锚点 3142 多 227）、`m1`（M mean HOTA **52.729**，比锚点低 **0.381**）、`m3`（M minA2 **50.988**，比锚点低 **0.766**）。`p2_c0_t0` 同样挂在 `d2, d3, d4, m1, m3`。这说明它用更高的身份切换和碎裂换来了局部 IDF1/等权均值上涨。

主效应与跨机制归因：

1. **“Active/Lost 池隔离能保护 Active 并提升跨域 HOTA”假设被证伪（且揭示反向问题）**：纯池隔离 `active_first`（`p1`）相对 `inherit`（`p0`，同为 `min_track_len=3`）在 4 格均值上全面变差：D 等权 HOTA `44.275 → 44.079`，D AssA `32.251 → 31.799`，D IDSW `1481.0 → 1525.8`，**M mean HOTA `52.9363 → 52.6346`（−0.30）**，M minA2 `51.565 → 51.116`（−0.45）。机制解释：在 `no_app_on_low=True` 下低分列是**纯几何 + 置信趋势代价**（无 ReID），让 Active 池对全部高+低分“先挑先配”并不等于让真正的主人在先——当某 Active 轨的目标暂时遮挡或漂移时，它仍会在 `init_match_thr=0.7` 内**按纯几何 IoU 抓走本应属于重现身 Lost 轨的低分或剩余高分**，而真正的 Lost 轨在 Stage L 只能捡 Active 挑剩的框。“Lost 抢 Active”只是单向直觉；**在低列无外观的前提下，无论谁排前面先配，先配的一池都会按几何抢配并损害另一池的找回**。这解释了为何 TrackTrack 不把 Active/Lost 拆成先后两池，而是放在同一矩阵用全列外观解决竞争。
2. **“Lost 池单独开启低分外观能既降 IDSW 又涨 HOTA”只兑现了一半（IDF1 升但 IDSW/Frag 大涨、M 掉点）**：`active_first_low_app`（`p2`）在 `min_track_len=3` 内部把 D 等权 HOTA 拉到 `44.434`（三档池模式均值最高）、D IDF1 拉到 `47.816`（三档池模式最高），证明 ReID 在 Lost 低分找回里确实提供了几何没有的身份信息；但代价是 D IDSW 均值冲到 **`1583.5`**（比 `p0` 高 **+102.5**），D Frag 均值冲到 **`3391.2`**（比 `p0` 高 **+276.7**），M 总 IDSW 均值升到 `812.0`（高于 `p0` 的 778.2 和锚点的 805）。归因：`_ProtoBank` 原型库默认 `proto_lr_scale=4.0, proto_ema_base=0.95` 使原型 EMA 学习率高达约 `0.18~0.2`/帧（远快于 TrackTrack `beta≈0.95` 的约 0.05/帧慢 EMA），且匹配相似度还乘 `proto_age_decay` 时间衰减；把这种噪声更大的特征在 Lost 低分（位置漂移、外观半遮挡）上以 `w_app=0.35` 线性放开后，**提高了 Lost 低分框的“敢配率”，却没有提供足够纯度**，把本应保持 Lost 或重生的低分框吸进旧轨。
3. **“放宽首 miss 即删（有界窗口确认）能救回 `min_track_len=3` 的早期 HOTA”被证伪**：`windowed`（`c1`）相对 `inherit`（`c0`）主效应近乎为零且略偏负：D 等权 HOTA `44.272 → 44.253`、M mean HOTA `52.7674 → 52.7488`，而 **M 总 IDSW 均值从 `781.8` 升到 `808.2`（+26.4）**。允许“非连续命中凑满 3 次”反而让一部分本应淘汰的伪新生轨多活 1 帧并撞上后续高分框完成确认。TrackTrack 官方对 `New` 轨“只配高分、未匹配立即删”的严格策略被反复验证是在保护 AssA/IDF1 与 IDSW。
4. **“新生轨补配剩余低分（`tentative_low_match=True`）能提升确认召回”被证伪**：`t1` 相对 `t0` D IDSW 均值 `1502.8 → 1557.3`（+54.5），**M 总 IDSW 均值 `742.0 → 848.0`（+106，+14.3%）**，D 等权 HOTA −0.089、M mean HOTA −0.082。提前吸低分框促使更多低纯度新生轨达到 `min_track_len=3` 进入输出，增加后续身份冲突。
5. **五轮 dev 预注册的统一教训**：围绕 `cm_qfix_z1`（`no_app_on_low=True` + 当前 `_ProtoBank` + `consensus_peel`）做的代价折扣、TAI 放宽、非对称外观、混池低分线性外观、`two_stage`/`strict_new_removal`、Active/Lost 分池、窗口确认与新生低分补配**均未同时过双域硬门**。跨轮证据一致指向：低分代价结构长期关闭外观使低分关联退化为几何匹配，而局部修补存活率或分池优先级只是在几何误差上重新分配错误；**继续在当前开关组合上追加局部网格的预期收益低、dev 过拟合风险高**，因此严格执行停止线。

### 14.6 维护指南与后续纪律

- **默认值锁定**：`mature_pool_mode="inherit"`、`confirm_mode="inherit"`、`tentative_low_match=False`、`no_app_on_low_override=None` 必须保持默认不变；上述新机制与 `min_only`/`gated_min` 一样**只作沙箱对照复现与负结果存档，禁止设为默认或未经新预注册拿去跑盲测/已暴露集（`half_val`、MOT20、DanceTrack `val`）**。
- **产品边界**：`ai/`、`rust/omintrack`、既有 golden 零改动，P3 从未触发；未来 clean-room 落地严禁带入沙箱 `ScaleDampedKalman` legacy `Q[2:4]` 量纲 bug，并须遵守 `docs/rust-tracker-core.md` §3 双实现契约。
- **下一步必须用户拍板**：`先 A，若 0 过门自动转 B-算法` 授权链已完整执行并终止。后续任何新实验方向（重审统一高低分身份代价与外观记忆/相似度机制，或转向赛道 B 系统级“检测器/ReID 训练 + 离线关联后处理”）都必须由用户明确选定方向、另写全新 `open('x')` 预注册后才可执行；任何官方上传必须事先获得用户明确授权。

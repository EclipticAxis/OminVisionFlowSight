# DanceTrack train 隔离 dev / 盲测阵地与官方 test 渠道契约

> **版本**：1.4.0（2026-12-25）
> **范围**：DanceTrack `train` 隔离 dev / 盲测阵地与官方渠道契约；第二轮 `train_dev` 2⁴ 全因子；第三轮低分外观融合×确认严格度；第四轮选项 A 既有结构开关 2×2×2（§8，模型代码零改动）；第五轮 B-算法关联结构重构（§9：`consensus_tracker.py` 新增默认 `"inherit"`/`False` 的 `mature_pool_mode`、`confirm_mode`、`tentative_low_match` 等开关，默认逐位等价，新增 `tests/test_mot_v2_struct_isolation.py` 10 项）。脚本与数据产物在仓库外 `G:\基准测试\`；`ai/`、`rust/` 与既有 golden 零改动。
> **状态**：开发中（分支 `codex/mot-v2-tracker`，未合入 main；全套件 `venv\Scripts\python.exe -m pytest tests/` 实测 **2259 passed, 2 skipped**；**五轮 dev 预注册全部未产出过门候选**：首轮 `blind_candidate=null`，第二至第五轮分别 0/15、0/15、0/7、0/12 过门、`selected_tag=null`。20 条 `blind_reserved` 至今零跟踪、零 TrackEval、GT 零明文落盘，P3 产品落地不触发。用户拍板的 `先 A，若 0 过门自动转 B-算法` 已完整执行完毕，B-算法 0/12 后已按 `no_escape` 契约**停止自动追加 dev 网格**，等待用户决定下一步方向）。

---

## 1. 目标与背景（为什么）

### 1.1 为什么引入 DanceTrack `train`

在此前实验中，本地已有的三份公开 GT 都已经跑过一次预注册盲测并观察了分数：

- MOT17 train `half_val`（`half_dev` 与 `half_val` 同属 7 个 FRCNN 序列的前后段，`half_dev` 可用于调参，`half_val` 已暴露只能作确认证据）；
- MOT20 train 4 序列（私有 `full` 盲测已暴露）；
- DanceTrack `val` 25 序列（Round-2 一次性盲测已暴露，且 §12 勘误后我方对正确语义的 TrackTrack 在 tracker-only 下七项全落后）。

按仓库防过拟合纪律，这些集合都**禁止回头调参重刷**。MOT17 `half_dev` 只有 7 条序列且已多轮网格选参，继续在单一小 dev 上迭代容易过拟合。DanceTrack `train` 官方 GT 公开、共 **40 条序列**，本机此前从未提取或运行过，是补充**同域、大样本量 dev 开发池**的自然候选。

### 1.2 为什么必须先切分、物理隔离、再建缓存

用户的总目标是“使追踪器在主流测试集上成为全球第一”。这类长期迭代最大的敌人是**隐性测试集泄漏**：一旦看过某批序列的 GT 评测分数再改参数，该集合就永久退化为 dev。因此本次设计把纪律做成**物理与密码学约束**，而不只靠口头自觉：

1. **角色规则在不知道序列名单、不读 GT 内容时预注册锁死**：40 条序列按固定盐值的 SHA-256 排序，前 20 作 `dev`、后 20 作 `blind_reserved`，杜绝按难度或既有表现挑序列。
2. **盲测 GT 只以密封 zip 存在**：`train_blind_input` 明文目录只有 `img1/` 与 `seqinfo.ini`，脚本断言不存在任何 `gt` 目录或 `gt.txt`。
3. **盲测特征缓存先于任何 dev 跟踪建完并封存哈希**：盲测用的检测框、OSNet、P3、GMC 在所有 dev 实验开始前一次性构建并锁定 41 个文件 SHA-256，后续任何 dev 调参都无法改换盲测检测输入。
4. **dev 首轮只跑预先冻结的固定面板**：不做临时网格搜索；只有预先冻结的候选 `cm_qfix_z1` 同时通过预注册的 dev 提名门，才允许提名进入未来的独立盲测预注册；本轮实测未过，盲测池继续封存。

### 1.3 数据源、许可证与下载说明

- **官方仓库与许可**：DanceTrack（CVPR 2022，官方 GitHub `DanceTrack/DanceTrack`、HF 数据集 `noahcao/dancetrack`），40 条 train 与 25 条 val 标注公开、35 条 test 标注私有。标注许可 **CC-BY-4.0**，数据使用约定 **non-commercial research purposes only**（非商业研究用途）。所有图像、GT、特征缓存和评测文件一律留在 `G:\` 仓库外，**绝不提交进 git**。
- **实际使用的压缩包与校验**：
  - 本地预存的 HF `train1.zip`（20 条序列，`3,606,300,312` 字节，LFS SHA-256 `70a66f10d8d71df94d03059fc4f966cb719e61e8e7136d2886fd6345ed1ff6dd`）已验证完整，其 20 个 ID 是最终 40 条的子集。
  - HF `train2.zip`（`3,299,320,948` 字节，LFS SHA-256 `f676e8c6ac2a2d7566f1702d588311eafd4c90cc5416bb70f36a192d1e365af4`）经 `hf-mirror.com` 302 重定向到 HuggingFace Xet 源站 `cas-bridge.xethub.hf.co`，触发 `X-Hf-Warning: egress-limits`，单连接仅 ~0.15 MB/s 且 32 并发挂起，所有 fork 仓库同样指向该 Xet 网关。
  - 为绕过限流，改用 ModelScope `OmniData/DanceTrack` 的 `raw/DanceTrack.tar.gz`（`19,476,628,485` 字节，内容 SHA-256 `76318108d80dfff3c148702060e039ac27f57a252e10321d5b98c1121b208d30`），国内 CDN 平均约 30 MB/s、峰值约 44 MB/s，约 12 分钟下完，全量 SHA-256 校验通过（本地路径 `G:\基准测试\_downloads\DanceTrack.tar.gz`）。
  - **工程复盘（如实记录）**：整包下载了 19.5 GB（实际只需其中 train 部分约 7 GB 图像），且分段下载器合并后未自动清理分段临时文件（`ms_tar_segments` 19.48 GB），加上最初从 `train1.zip` 预解压的 `staging` 3.65 GB 和测速残留约 1.2 GB，一度多占约 43 GB 磁盘（均在 G: 盘）。中途用户提醒体积问题后流程暂停，核查确认尚未解包任何 GT 后才继续。沙箱安全策略拦截非交互 `Remove-Item -Recurse`，因此纯临时残留目录未强行删除，具体路径与可安全回收空间见 §5.3，留给用户一键清理。**后续凡需拉整包数据，应先向用户确认磁盘预算，并只清理/保留必要文件。**

---

## 2. 架构与物理隔离（是什么）

### 2.1 目录与角色布局

| 角色 / 资产 | 物理路径 | GT 状态 | 允许用途 |
|---|---|---|---|
| `dev`（20 条序列） | `G:\基准测试\DanceTrack\train_dev\<seq>\{img1, seqinfo.ini, gt/gt.txt}` | 明文 GT 存在 | **允许开发、调参、消融与 TrackEval** |
| `blind_reserved` 输入（20 条序列） | `G:\基准测试\DanceTrack\train_blind_input\<seq>\{img1, seqinfo.ini}` | **无任何 `gt/` 目录或 `gt.txt`** | 仅未来盲测预注册通过后用于跟踪 |
| 盲测密封 GT | `G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_gt.zip`（条目 `<seq>/gt/gt.txt`） | 压缩包内，未明文落盘 | 仅未来一次性盲测脚本在预注册后物化评测用 |
| `dev` 特征缓存 | `G:\基准测试\_mot_v2_cache\dancetrack\train_dev\yolo26s_i1280_c03\` | 缓存不含 GT（检测框/特征/GMC） | dev 跟踪使用 |
| `blind_reserved` 特征缓存 | `G:\基准测试\_mot_v2_cache\dancetrack\train_blind\yolo26s_i1280_c03\` | 缓存不含 GT | 已提前构建并哈希封存，盲测时原样使用 |

### 2.2 构建与核验执行流（严格先后）

1. **预注册**：在不知道另外 20 条序列 ID、未解析任何新 `gt.txt` 内容、未跑任何新跟踪前，排他写入 `dancetrack_train_split_and_protocol_prereg.json`。
2. **解包与密封（`01_materialize_and_seal.py`）**：单遍流式读取已校验 SHA-256 的 tar；`gt.txt` 字节只在内存中短暂存在，随即把盲测 20 条写入密封 zip、dev 20 条写入 `train_dev`；从内存清除盲测 GT 字节后，将图像目录原子重命名到各自目标根目录。全程不解析 GT 框数值（仅做字节长度非空与 SHA-256 核验）。
3. **缓存构建与封存（`02_build_caches_parallel.py`）**：dev 与 blind 各按 `seqLength` 做 LPT 贪心分成 4 个 5 序列分片，4 个进程并发（各绑独立 6 逻辑核、`--osnet-threads 4`、独立 `--cache-root` 避免 `meta.json` 写竞争），完成后合并到 canonical 目录并用 `load_sequence(require_p3=True, require_reid=True)` 和 `gmc` 形状逐序列验收；随后计算盲测缓存 41 个文件 SHA-256，写入 `dancetrack_train_blind_cache_seal.json`（`open('x')`）。**这一步在 21:49:57 完成，早于任何 dev 跟踪。**
4. **dev 首轮读出（`03_run_dev_reference.py`）**：启动前先核验盲测缓存 41 个文件和密封 GT zip 哈希未变；只对 `dev` 20 条跑固定 6 tracker；TrackEval 的 `GT_FOLDER` 硬编码断言为 `train_dev`；跑完后**再次**核验盲测缓存与密封 GT zip 哈希完全未变。

---

## 3. 契约（硬约束与数值契约）

### 3.1 预注册与哈希证据链契约表

| 项 | 精确值 / 规则 |
|---|---|
| 角色与协议预注册 | `G:\基准测试\_mot_v2_runs\specs\dancetrack_train_split_and_protocol_prereg.json`；UTC `2026-12-24T13:18:13Z` 排他创建；SHA-256 `FC6AFB6635101E56829F224E6DCDE26E72C67E23C5D5E7DBA3F90CA5F7575AC6` |
| 切分盐值与规则 | `hash_salt` 为字符串 `vdp-dancetrack-train-role-split-v1` 紧跟一个 ASCII 竖线字符（即 `chr(124)`）；按 `sha256(salt + seq_name)` 十六进制升序（并列按 `seq_name`）排序 40 条；rank 0..19 → `dev`（20），rank 20..39 → `blind_reserved`（20）；`dev` 内 `rank % 5` 分为 `fold_0..fold_4` 各 4 条 |
| 角色分配文件 | `G:\基准测试\_mot_v2_runs\specs\dancetrack_train_role_assignment.json`（`open('x')`）；SHA-256 `1D7F030A1F59C2237414198AF9E6D36A4BE4E8E8D259C52304B3F2FF83F51D12` |
| 物化清单 | `G:\基准测试\_mot_v2_runs\specs\dancetrack_train_materialization_manifest.json`；SHA-256 `1B95E4E7C8770BA9F73FDC2D31EDEC6304A7E439E6AA33CEA954EE75DCE69F4B` |
| 盲测 GT 密封 zip | `G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_gt.zip`；SHA-256 `A214D172AC724BD54F65EAE8539EE9C8F5AFE0E229206E389B665A5CAC7DD96A`；密封清单 `dancetrack_train_blind_gt_seal_manifest.json` SHA-256 `849C2AA65A5DABD4E607B2FC594C75088D930C7D59496A1F3FB54C679C97A79E` |
| 盲测缓存封存清单 | `G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_cache_seal.json`（41 个文件 SHA-256）；清单自身 SHA-256 `12DBC12A565FBBA0BCD4ADA7E04EAD725F6CFDB9AC251A648F9EB90266050A14` |
| dev 缓存哈希清单 | `G:\基准测试\_sealed_blind_gt\dancetrack_train_dev_cache_manifest.json`；SHA-256 `6A8BCD52982452C920A59D74C5654A5445166082EEC7C0C6D4ABCAA85810BAD5` |
| dev 首轮提名结果 | `G:\基准测试\_mot_v2_runs\dancetrack_train_dev_initial_reference\blind_nomination.json`；SHA-256 `43A2712E7BEDF2840B3484A043D2A236FA4BBF7B4ECD44C2212FF80CF1F5CB18`；`metrics.json` SHA-256 `42101F20630F65A6483E21D819BFA3B0C2E354DC9067F363A31C97FC4DB428B7` |
| 执行脚本归档 | `G:\基准测试\_mot_v2_runs\dancetrack_train_setup_scripts\`：`01_materialize_and_seal.py` SHA-256 `8F6AD135E6132024683C8A3F0403C8E770B09ADBD7FCA38BFFEC881706148111`、`02_build_caches_parallel.py` SHA-256 `370F60B1D3EAA31238EBD78CFD47F90EF04EA5218326BBF57CFA0CE5B3CD47BD`、`03_run_dev_reference.py` SHA-256 `8829F010625F1F15913DEB6A6FD58E5EF5EED450625295E7D0F179571BEB2C1D`（`01` 首次执行时因脚本内 `sha256_file` 返回大写而字面量小写导致比较误判退出，发生在解包前；改为小写比较后原哈希值不变、完整流程通过） |

### 3.2 20 条 dev、20 条盲测与 5 折 CV 名单（冻结）

**`dev`（20 条，允许调参；共 21,597 帧，20 fps）**：
`dancetrack0001, dancetrack0006, dancetrack0008, dancetrack0012, dancetrack0015, dancetrack0016, dancetrack0027, dancetrack0032, dancetrack0044, dancetrack0049, dancetrack0051, dancetrack0052, dancetrack0066, dancetrack0068, dancetrack0072, dancetrack0074, dancetrack0080, dancetrack0096, dancetrack0098, dancetrack0099`

**`blind_reserved`（20 条，一次性盲测专用；共 20,199 帧，20 fps）**：
`dancetrack0002, dancetrack0020, dancetrack0023, dancetrack0024, dancetrack0029, dancetrack0033, dancetrack0037, dancetrack0039, dancetrack0045, dancetrack0053, dancetrack0055, dancetrack0057, dancetrack0061, dancetrack0062, dancetrack0069, dancetrack0075, dancetrack0082, dancetrack0083, dancetrack0086, dancetrack0087`

| CV 折 | 4 条 dev 序列 |
|---|---|
| `fold_0` | `dancetrack0016, dancetrack0051, dancetrack0068, dancetrack0074` |
| `fold_1` | `dancetrack0001, dancetrack0008, dancetrack0012, dancetrack0096` |
| `fold_2` | `dancetrack0049, dancetrack0066, dancetrack0072, dancetrack0080` |
| `fold_3` | `dancetrack0006, dancetrack0015, dancetrack0098, dancetrack0099` |
| `fold_4` | `dancetrack0027, dancetrack0032, dancetrack0044, dancetrack0052` |

### 3.3 特征缓存配方契约（与 DanceTrack `val` 缓存同配方）

| 参数 | 锁定值 |
|---|---|
| `det_key` / 目录名 | `yolo26s_i1280_c03` |
| YOLO 权重 | `E:\Vision Bata\models\yolo26s.pt`，SHA-256 `646F8BC3FE0A656803D95C294F7852321748CB29D13466A1AF8862E2DB384A1B` |
| 检测参数 | `imgsz=1280, conf=0.03, nms_iou=0.7, classes=[0]`（低分候选全量保留），`--modes private`（绝不读公开 `det` 或 GT） |
| OSNet | `G:\基准测试\_models\osnet_x0_25_dynbatch.onnx`（SHA-256 `8E0800FD583A721076F78D91D62FB116ABE472732E713103CF51AEF877CBC376`），`CPUExecutionProvider` 动态 batch，`osnet_min_conf=0.1`，`batch_size=32` |
| P3 / GMC | `has_p3=True`（`p3_dim=64` 未中心化 L2）、`--with-gmc`（`compute_sequence_gmc` 默认 `max_width=640, min_motion_px=0.5`） |
| 实测缓存规模 | dev：20 序列、21,597 帧、296,740 个检测（均值 13.74/帧）；blind：20 序列、20,199 帧（检测框均值 16.51/帧）；两者均通过 `load_sequence(require_p3=True, require_reid=True)` 与 `gmc.shape == (L,2,3)` 校验 |

### 3.4 dev 首轮固定面板与盲测提名门契约

- **运行范围**：仅 20 条 `dev` 序列全序列 `full`（内部 tracker 由 `mode="full"` 连续跑完；`TrackEval` 传 `benchmark="DanceTrack", split="val"`、显式 `SEQMAP_FILE`（20 条 dev 名）、`SKIP_SPLIT_FOL=True`、`DO_PREPROC=True`、`GT_FOLDER=G:\基准测试\DanceTrack\train_dev`）。TrackEval 每方 `per_sequence` 必须恰好为 20 条，脚本有硬断言。
- **固定 6 方参数**（完整字典见预注册 JSON）：
  - `cm_r2frozen`：Round-2 冻结参数（15 键原样，`reid / K=1 / GMC=True / ORU=False / score_calib=True / min_track_len=2 / w_app=0.35` 等）。
  - `cm_qfix_z1`：`cm_r2frozen` + `scale_q_unit_fix=True, nonactive_scale_vel_zero=True`（即上一轮 MOT17 `half_dev` 消融中的 `q1r030_s00_z1`；参数事先冻结，未在 DanceTrack 上见过）。
  - `tt_dance`：TrackTrack Dance 预设 `det/init/match = 0.6/0.6/0.8`，**显式 `dataset="DanceTrack"`**、`app_source="reid"`、不传 `post_max_aspect`（新 runner 默认 `None` 关闭 aspect 过滤）。
  - `tt_mot_fixed`：TrackTrack MOT 固定全局参数 `det/init/match = 0.6/0.7/0.7`，同样显式 `dataset="DanceTrack"`、`app_source="reid"`、`post_max_aspect=None`；其余参数两者同为 `tai=0.55, min_len=3, min_box_area=100, max_time_lost=40, penalty_p=0.2, penalty_q=0.4, reduce_step=0.05`。
  - `botsort_fixed`：官方固定参数（`high=0.6/low=0.1/new=0.7/buffer=30/match=0.8/proximity=0.5/appearance=0.25/cmc=cache/reid`，官方过滤 `post_min_box_area=10, post_max_aspect=1.6`——已核对官方 `BoT-SORT/tools/track.py:182` 的 `vertical` 过滤为无条件逻辑，无数据集分支差异）。
  - `bytetrack_fixed`：官方固定参数（`track_thresh=0.6, buffer=30, match=0.9, mot20=False, post_min_box_area=100, post_max_aspect=1.6`）。
- **输入口径**：tracker-only（同一检测框、同一 OSNet、同一 GMC；TrackTrack `dets_95=dets`；无 AFLink / `gb_interpolation`），不与官方测试集榜直接比名次。
- **`cm_qfix_z1` 盲测提名门（三条件必须全过）**：
  1. `c1`：相对 `cm_r2frozen`，COMBINED `HOTA / AssA / IDF1` 严格大、`IDSW` 严格小；
  2. `c2`：5 个 CV 折中，按每折 4 条 `per_sequence` HOTA 均值计算，至少 **4/5 折**严格高于 `cm_r2frozen`；
  3. `c3`：COMBINED `HOTA` 严格大于 `max(tt_dance.HOTA, tt_mot_fixed.HOTA)`，且 `IDF1 ≥ max(tt_dance.IDF1, tt_mot_fixed.IDF1) - 0.2`。
  - 全过也**仅产生候选资格**，仍需另写独立盲测预注册才能碰盲测池；任一不过则 `blind_candidate=null`，禁止触碰盲测池的跟踪或 GT。

### 3.5 DanceTrack 官方 test 渠道与“全球第一”口径契约（2026-12-24 实测核验）

通过 DanceTrack 官方 GitHub README 与 CodaBench 公开 API（原始响应哈希已存入 `G:\基准测试\_mot_v2_runs\specs\dancetrack_official_channel_and_leaderboard_snapshot.json`）核实：

| 项 | 实测事实 |
|---|---|
| 现行官方 test 入口 | [CodaBench 竞赛 `14885`](https://www.codabench.org/competitions/14885/)（`DanceTrack - Multi-Object Tracking`，创建者 `noahcao` 本人）。官方 README `(03/2026)` 说明因 Codalab 停运迁移至此。 |
| 阶段状态 | `Test Phase`（phase id `24635`）`status="Current"`，`start=2024-01-01`，`end=2039-12-31`；`max_submissions_per_day=3`、`max_submissions_per_person=100`（条款写明每天最多 3 次）。 |
| 榜单与指标 | 主榜按 **HOTA** 降序，列 `HOTA / DetA / AssA / MOTA / IDF1`；评测基于 TrackEval。非商业研究许可；条款规定结果须由自己的方法生成、禁用 test GT。 |
| 提交 zip 格式 | 行格式 `<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,-1,-1,-1`。页面先画 `tracker/dancetrackXXXX.txt` 目录树，随后 **Important** 又写“zip 根目录直接放 `.txt`（不要放在子文件夹内）”，两处表述存在排版冲突，**正式提交打包前必须再核对 starting kit 或实际校验要求**。 |
| 公开榜真实分布（抓取时点） | 公开榜 API 返回 176 条公开成绩（总提交 10,634 次、参赛者 903 人，仅公开提交上公开榜）。当前公开第 1 名 **HOTA 90.50**（`atomscott`，DetA 91.1 / AssA 90.0 / MOTA 96.4 / IDF1 96.4），第 2 名 **89.40**（`HoldTrack`），第 3 名 **84.30**；`≥85` 有 2 条、`≥80` 有 8 条、`≥70` 有 70 条、`≥65` 有 116 条。GitHub 仓库手工维护的 `LEADERBOARD.csv` 目前仅收录 1 条 OC-SORT（HOTA 55.7，CodaBench ID `628670`）。 |
| MOT17 / MOT20 渠道对照 | MOT20 官方在 [CodaBench `10050`](https://www.codabench.org/competitions/10050/) 活跃（24 小时间隔，8 序列 zip）；**MOT17 现行官方 test 提交渠道仍未独立核验**，不得由 MOT20 或 DanceTrack 外推。 |

**口径硬约束（必须分开报告，禁止混谈“全球第一”）**：

1. **纯在线同输入 SOTA（口径 A）**：完全相同的检测框 / OSNet / GMC，不使用离线后处理（无 AFLink、无 `gb_interpolation`），证明跟踪关联机制本身优于全部强基线（当前 DanceTrack 域最硬标尺是**正确开启 `dataset="DanceTrack"` 分支的 TrackTrack**，尤其是全局固定参数组 `tt_mot_fixed`）。这是验证我们算法创新的核心赛道。
2. **官方 CodaBench 公开总榜第一**：该榜规则未限制纯在线、离线轨迹后处理或系统级集成，公开榜首已达 90.50 HOTA。要打这个榜需要单独的“系统完全体”路线（检测器训练与标定、ReID、离线关联/后处理等），不能拿 tracker-only 分数去推算名次，更不能为此回头刷测试集。任何 CodaBench 上传**必须经用户明确授权**，且官方分数不得用于回头调参。
3. **MOT17 官方 test 渠道**：未核实前不承诺可提交。

---

## 4. dev 首轮固定面板实测结果与预注册判定

产物目录：`G:\基准测试\_mot_v2_runs\dancetrack_train_dev_initial_reference\`（`metrics.json`、`blind_nomination.json`、`dev_reference_report.md`、跟踪与外部 runner 原始输出）。

### 4.1 COMBINED 指标总表（tracker-only，0~100）

| tracker | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tt_mot_fixed`**（TrackTrack MOT 全局参数 + 官方 Dance 分支） | **48.792** | **33.698** | **70.916** | **48.993** | 80.504 | **1401** | **2656** |
| `tt_dance`（TrackTrack 官方 Dance 预设 + 官方 Dance 分支） | 47.975 | 32.939 | 70.185 | 48.302 | 79.361 | 1722 | 2879 |
| `cm_qfix_z1`（我方：`scale_q_unit_fix=True` + `nonactive_scale_vel_zero=True`） | 47.018 | 32.019 | 69.358 | 47.376 | **80.625** | 1520 | 3142 |
| `cm_r2frozen`（我方 Round-2 冻结基线） | 46.958 | 31.651 | 69.995 | 46.765 | 80.235 | 1533 | 3393 |
| `botsort_fixed` | 44.249 | 28.582 | 68.763 | 43.724 | 79.313 | 1622 | 2567 |
| `bytetrack_fixed` | 37.792 | 23.070 | 62.196 | 41.036 | 77.361 | 1554 | 2876 |

### 4.2 5 折 CV 折均值 HOTA（每折 4 条 dev 序列，等权序列均值口径）

| 折 | `cm_qfix_z1` | `cm_r2frozen` | Δ vs 锚点 | `tt_dance` | `tt_mot_fixed` | `botsort_fixed` | `bytetrack_fixed` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fold_0` | 38.772 | 37.312 | **+1.461** | 40.101 | 40.739 | 38.378 | 32.488 |
| `fold_1` | 50.813 | 50.386 | **+0.426** | 51.360 | 52.490 | 45.675 | 38.594 |
| `fold_2` | 42.503 | 42.878 | -0.375 | 47.569 | 48.049 | 44.341 | 36.420 |
| `fold_3` | 49.483 | 50.972 | -1.489 | 48.466 | 49.820 | 44.726 | 38.360 |
| `fold_4` | 39.117 | 40.319 | -1.202 | 38.921 | 43.694 | 34.708 | 32.923 |

### 4.3 预注册提名门与盲测封存核验结果

- **`c1` = True**：`cm_qfix_z1` 相对 `cm_r2frozen` 的 COMBINED HOTA `+0.060`（47.018 vs 46.958）、AssA `+0.368`、IDF1 `+0.611`、IDSW `-13`（1520 vs 1533），MOTA 也是全场最高（80.625），Frag 也比锚点少 251（3142 vs 3393）。
- **`c2` = False（关键防线）**：`cm_qfix_z1` 只在 **2/5 折** HOTA 胜锚点（要求 ≥4/5）。逐序列看，20 条里 **`cm_qfix_z1` 9 胜 11 负**，20 条等权的 `mean(per_seq HOTA)` 为 **44.1375 对 44.3733（−0.2358）**；少数高检测池序列拉高 COMBINED（如 `dancetrack0051` 单条 +3.148、`0068` +2.241），但 `dancetrack0032`（−4.983）、`0098`（−3.242）、`0099`（−2.026）明显回退。**这证明 COMBINED 微涨不能替代跨序列一致性验收。**
- **`c3` = False**：`cm_qfix_z1` 距离最强 TrackTrack 基线 `tt_mot_fixed` 仍差 **COMBINED HOTA −1.774**（等权逐序列均值差距更大：44.1375 vs 46.9583，**−2.821**）、AssA **−1.679**、IDF1 **−1.617**、DetA **−1.558**，IDSW 多 **119**（1520 vs 1401）、Frag 多 **486**（3142 vs 2656）。我方唯一领先的是 MOTA（80.625 vs 80.504，+0.121）——呈现“假阳性惩罚表现尚可（MOTA 略高），但轨迹身份连续性与局部匹配关联（IDF1/AssA/IDSW/Frag）明显弱于 TrackTrack”的特征。
- **正式提名结果**：`nomination_gate_pass = False`，**`blind_candidate = null`**（`blind_nomination.json` 已落盘锁定）。
- **盲测侧零暴露核验**：`blind_tracking_executed=False`、`blind_trackeval_executed=False`、`blind_gt_read=False`；运行前后盲测缓存 41 个文件 SHA-256 与密封 GT zip SHA-256 完全未变，`train_blind_input` 仍无任何明文 GT。

### 4.4 对手基线结构结论

修正后的 `tt_mot_fixed`（仅 MOT 全局固定阈值 `0.6/0.7/0.7` + 官方 Dance 分支，未在 DanceTrack 上调参）在全新的 20 条 dev 序列上再次明显强过 `tt_dance` 官方预设（HOTA **48.792 vs 47.975，+0.817**；IDSW **1401 vs 1722**，等权逐序列 HOTA **46.96 vs 45.28**）。这与 §12 在 DanceTrack val 上观察到的方向完全一致，进一步确认：

1. **后续在 DanceTrack 域选参、定 P3 门，必须把 `tt_mot_fixed`（`dataset="DanceTrack"`）作为主 TrackTrack 标尺**，`tt_dance` 保留作附加参照；只赢 `tt_dance` 不算赢 TrackTrack。
2. 我方与 TrackTrack 的主要差距在**关联纯度（AssA）与身份保持（IDF1、IDSW、Frag）**，而不是单纯 MOTA。下一轮 dev 网格应围绕这条主线做机制消融，并同时约束 COMBINED 与等权逐序列/折一致性指标。

---

## 5. 维护指南（怎么改、下一步怎么做）

### 5.1 绝对不可违反的隔离纪律

- **盲测 20 条只能由一次性盲测脚本触碰**：触发前提是 ① 候选配置已在允许的 dev 上按预注册规则冻结并通过 dev 门；② 写入一份新的、独立的盲测预注册（pin 住候选完整参数、固定对手参数、`dataset="DanceTrack"` 语义、盲测缓存封存清单 SHA-256、密封 GT zip SHA-256 与 TrackEval 口径），且脚本在运行前重新校验这些哈希全部未变；③ 盲测分数返回后**绝不回头调参重刷**。
- **密封 GT 解压**：只有上述盲测脚本才能读取 `G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_gt.zip`，解压到全新盲测评测专用 GT 目录（例如 `G:\基准测试\_mot_v2_runs\<blind_run>\gt_blind`），绝不拷回 `train_dev` 或任何 dev 目录。完成后在盲测报告中把 20 条 `blind_reserved` 标记为“已暴露一次”。
- **禁止往明文盲测输入目录写 GT**：任何脚本都不得往 `G:\基准测试\DanceTrack\train_blind_input` 下写 `gt/` 或 `gt.txt`；后续缓存断点续建时严禁传 `--overwrite` 覆盖已封存的盲测缓存（改参数或改检测器属于新协议，必须另建缓存目录，且若已看过盲测分数则失去盲测资格）。
- **旧集合仍禁止回头调参**：MOT17 `half_val`、MOT20 train 全部划分、旧 DanceTrack `val` 一律保持只作确认证据；MOT17 `half_dev` 与新的 DanceTrack `train_dev` 是允许调参的两个 dev 池。

### 5.2 下一轮 dev 迭代的建议路线（在 `train_dev` 上，须另写 dev 预注册再跑）

首轮 `cm_qfix_z1` 未获盲测提名，说明 20 条同域 dev 有效发挥了防假阳性作用。下一步若要产出能挑战 `tt_mot_fixed` 的冻结候选，建议在 `train_dev`（可用固定 5 折做序列级 CV，必要时预留折做 dev-holdout）按**一次预注册、固定网格、过门机选**的方式验证以下 dev 假设（不要在盲测池上做任何预试）：

1. **主攻轨迹连续性与 Lost 重关联（对应 AssA/IDF1/IDSW/Frag 差距）**：以 `cm_qfix_z1`（或 `scale_q_unit_fix=True`）与 `cm_r2frozen` 双锚为参照，围绕生命周期/低分补配的结构性开关做因子消融——例如 `low_conf_mode="two_stage"`（Pass B 上一帧 tracked 未匹配轨 × 低分纯几何补配）及 `second_iou_min`、`track_buffer`、`strict_new_removal` / `min_track_len` 组合；把 **`IDSW` 下降和 `IDF1/AssA` 上升作为主目标**，同时把等权逐序列 HOTA 与折间一致性纳入硬门，防止只涨 COMBINED。
2. **方向与置信趋势代价特征**：TrackTrack 代价含方向项与置信度趋势项；我方 `ConsensusMotConfig` 里 `w_angle`（配合 `angle_dt`）默认 `0.0` 未启用、`w_conf=0.1` 默认开启。可在 `train_dev` 上正交测试 `w_angle` 与代价权重归一化组合（保持纯 dev，固定小网格）。
3. **尺度动力学的参数细化只在 dev 上做**：首轮 `cm_qfix_z1` 在身份指标上优于 `cm_r2frozen`（IDF1 +0.61、AssA +0.37、Frag −251），但跨序列 HOTA 不稳；可在 dev 上结合生命周期假设检验它是否是局部参数（如 `min_track_len=2` 过早确认）放大了错误配对，禁止直接拿 DanceTrack `val` 验证。

### 5.3 G: 盘临时残留文件清理说明（留给用户手动删除）

以下目录是本次下载/测速/预解压留下的纯冗余文件（不含正式 `train_dev`、不含盲测输入、不含密封 GT、不含正式缓存），**用户可在资源管理器或终端中直接删除以回收约 24.2 GB 空间**（执行代理的 shell 安全策略拦截了非交互 `Remove-Item -Recurse`，故未强删）：

- `G:\基准测试\_downloads\ms_tar_segments`（**19.48 GB**，`DanceTrack.tar.gz` 合并后的临时分段副本；tar 已多次 SHA-256 验证通过）
- `G:\基准测试\_dancetrack_train_staging`（**3.65 GB**，早期从 `train1.zip` 预解压的 `train1` 副本；正式 40 条已全部从 tar 重新物化到 `train_dev` 与 `train_blind_input` 并核验帧数）
- `G:\基准测试\_downloads\train2_chunks`、`ms_speed_test`、`ms_direct_speed_test`、`ms_long_speed_test` 以及 `_probe_range.bin`、`ms_probe10m.bin`（合计约 **1.1 GB**，测速小块）

**请保留**（不可删）：`G:\基准测试\_downloads\DanceTrack.tar.gz`（原始归档备份）、用户原有的 `G:\基准测试\_downloads\dancetrack_train1.zip` 与 `dancetrack_val.zip`、本文 §3.1 列出的所有预注册/分配/密封清单、`train_dev`、`train_blind_input`、两池 canonical 缓存、密封 GT zip 和全部 `G:\基准测试\_mot_v2_runs\` 证据目录。

---

## 6. `train_dev` 第二轮：2×2×2×2 全因子 dev 消融（TAI 出生抑制 / 低分外观 / 方向代价，1.1.0）

### 6.1 目标与假设（为什么测这四个因子）

首轮 dev 面板显示，我方（`cm_qfix_z1` / `cm_r2frozen`）相对 TrackTrack 最强固定参数组 `tt_mot_fixed` 的核心差距在 **IDF1 / AssA / IDSW / Frag**（身份关联纯度与轨迹连续性）而非 MOTA。结合源码对照（我们的 `_birth` TAI 池、`no_app_on_low` 权重重归一化与 TrackTrack `init_tracks` / `utils.py` 代价）提出四个待检验机制假设（详见预注册 JSON）：

- **H1**：TAI 默认 `tai_active_only=False` 把 `Lost` 鬼影轨预测框也算入出生拦截池，可能压死真实新目标出生。
- **H2**：R2 冻结的 `tai_iou_thresh=0.38` 过低（比标准 `0.55` 更严），可能过度抑制出生、损害 DetA 与 Frag。
- **H3**：`no_app_on_low=True`（默认）把低分候选的外观项清零并重归一化权重（低分近似纯几何匹配），放弃 OSNet 在遮挡/低分候选上的身份区分力；TrackTrack 对高低分均保留 `0.5*cos_dist`。
- **H4**：`w_angle=0.0`（默认未启用）缺少运动方向一致性线索，交叉/并行且外观相似的舞者易错配。

### 6.2 因子与配置契约（2×2×2×2 = 16 全因子正交，无追加）

公共底参 = **`cm_qfix_z1`**（Round-2 冻结 15 键 + `scale_q_unit_fix=True, nonactive_scale_vel_zero=True`），全部 16 格只交叉变化以下 4 个既有 `ConsensusMotConfig` 字段（模型跟踪代码零改动）：

| tag 记号 | 映射字段 | 低水平（0） | 高水平（1） | 备注 |
|---|---|---|---|---|
| `ta`（`ta0` / `ta1`） | `tai_active_only` | `False` | `True` | `True` 时 TAI 池限定 `misses==0` 且 `state∈{tracked,new}` |
| `t38` / `t55`（`ti`） | `tai_iou_thresh` | `0.38` | `0.55` | tag 取 `tai_iou_thresh*100` |
| `la0` / `la1`（`la`） | `no_app_on_low`（**反向映射**） | `la0` → `True`（低分无外观，基线） | `la1` → `False`（低分开外观） | 因子编码 `low_app`：`0` 代表低水平无低分外观，`1` 代表开启低分外观 |
| `w00` / `w05`（`w`） | `w_angle` | `0.0` | `0.05` | tag 取 `w_angle*100`（`w05` 表示 `0.05`） |

- 锚点 `anchor_tag = ta0_t38_la0_w00`：显式写出 4 个因子键的低水平默认值（21 键），已在预注册前用数据类 `__eq__` 断言与首轮 `cm_qfix_z1` 的 17 键参数构造出的 `ConsensusMotConfig` **逐字段完全相等**。
- 模型代码 pin：`consensus_tracker.py` SHA-256 `DCAC0F8C637A8D3C2E3955C13C14C56BC649069485CA8E02EFD7BDE27634999A`、`kalman.py` SHA-256 `A55A3BAC61124F2109F34CC8856C91EE8F264F6383C6533FBD55E5680D88716B`——与首轮 dev 运行完全相同（证明首轮后模型实现零改动）。
- 本阶段仅新增仓库测试文件 `tests/test_mot_v2_assoc_flags.py`（3 项测试：`no_app_on_low` 低分外观开关闭式契约、`w_angle` 方向代价判别、完整 16 格组合构造与双跑确定性对拍）；预注册前全套件实测 **2243 passed, 2 skipped**。

### 6.3 预注册、硬门与执行记录（含一次性脚本退出码说明）

- **预注册**：`G:\基准测试\_mot_v2_runs\specs\dancetrack_train_dev_tai_lowapp_factorial_prereg.json`，UTC `2026-12-24T14:16:40Z` 排他创建（`open('x')`），SHA-256 `A53D4098AA7E34601D7F2281F68C08C623C8B09E89F7BD3ADF4C8482B653CE99`。运行目录创建在其之后：`G:\基准测试\_mot_v2_runs\dancetrack_train_dev_tai_lowapp_factorial\`。
- **预注册晋升硬门（相对锚点，6 条须全过）**：
  1. `g1`：**等权逐序列 HOTA 均值** `mean_seq_HOTA_20` 提升 **≥ +0.30**（主判据采用等权逐序列均值，防长序列 COMBINED 池绑架）；
  2. `g2`：5 个 CV 折中至少 **4 折**折均值 HOTA 严格高于锚点；
  3. `g3`：COMBINED HOTA **≥** 锚点；
  4. `g4`：COMBINED AssA 与 IDF1 均 **≥** 锚点；
  5. `g5`：COMBINED IDSW **≤** 锚点；
  6. `g6`：COMBINED Frag **≤** 锚点。
  - 机选排序：`(-round(mean_seq_HOTA增益,12), combined_IDSW, combined_Frag, tag)` 取第一；0 个通过则 `selected_tag=null`。
  - 附加信息标签（不参与放宽晋升门）：`beats_tt_mot_fixed_p3_style_on_dev` 与 `blind_worthy_flag = promote_gate_pass and beats_tt_mot_fixed_p3_style_on_dev`。
- **运行与完整性核验（全部通过）**：
  - 320 个 `(配置, 序列)` 独立任务（每个任务新建 `ConsensusMotTracker` 实例，与首轮逐序列新建一致）、16 进程并行、`BLAS=1`，跟踪耗时 **55.8s**；16 tags 分 4 组并行 TrackEval 耗时 **31.4s**；实验主流程总耗时 **87.9s**。
  - 锚点 `ta0_t38_la0_w00` 的 **20 个跟踪 txt 与首轮 `cm_qfix_z1` 逐字节相同**（与预注册 pin 的 SHA-256 也一致），`combined` 与 `per_sequence` 指标**最大绝对差 `0.0`**。
  - 运行前后盲测缓存 41 文件 SHA-256 与密封 GT zip SHA-256 全部未变；盲测跟踪 / TrackEval / GT 读取均为 `False`。
- **一次性脚本退出码说明（如实披露）**：实验产物与 `selection.json`（`open('x')`）在脚本退出前**已全部完整写入磁盘**，但脚本最后一行 `print("\n".join(md[md.index("## 2. 固定外部参照"):]))` 误用列表精确元素匹配（元素含标题后缀）抛出 `ValueError`，导致进程退出码为 `1`（**发生时间：全部结果落盘与完整性核验之后**）。按一次性纪律**未重跑实验**；原执行脚本保持原样归档（SHA-256 `81CB0509CD4098781E5479A42CB78FE42E0A39155D39C45D1D5A229BC0684618`），另存一份**未执行**的修正打印语句复现脚本 `run_dev_grid_repro_fixed.py`（SHA-256 `3BB64F620A7C06B6519818254EF235E115F458D5A60E805C35389FA9F0D07CA2`，仅供未来在新目录复现使用）。原始 `factorial_report.md` 中“两两交互效应”标题重复一行属字符串替换排版瑕疵，不影响任何数值；下表数值直接取自 `metrics.json` / `ranking.json` / `selection.json`（SHA-256 分别为 `4F96331B…41C8A6E51`、`A9712FD4…4A455E`、`0337C000…D1C030`；`integrity_report.json` SHA-256 `24165DBD…65385`）。

### 6.4 全部 16 配置实测结果

固定参照（只读复用首轮指标，未重跑外部基线）：

| 参照 | COMBINED HOTA | 等权 per-seq HOTA | AssA | DetA | IDF1 | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tt_mot_fixed`（主对手标尺） | **48.792** | **46.958** | **33.698** | **70.916** | **48.993** | **1401** | **2656** |
| `tt_dance` | 47.975 | 45.283 | 32.939 | 70.185 | 48.302 | 1722 | 2879 |
| `cm_r2frozen`（附加参照） | 46.958 | 44.373 | 31.651 | 69.995 | 46.765 | 1533 | 3393 |
| 锚点 `ta0_t38_la0_w00`（=`cm_qfix_z1`） | 47.018 | 44.137（精确 44.1375） | 32.019 | 69.358 | 47.376 | 1520 | 3142 |

16 格完整结果（按等权逐序列 HOTA 均值降序）：

| 排名 | tag | COMBINED HOTA | 等权 HOTA | Δ等权 vs 锚点 | AssA | IDF1 | IDSW | Frag | 折胜(/5) | 晋升门结果 | 超 `tt_mot_fixed`（P3式） |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `ta0_t38_la1_w05` | 47.413 | **44.658** | **+0.521** | **32.534** | **47.807** | 1556 | **3084** | 3 | FAIL（g2、g5） | False |
| 2 | `ta1_t38_la1_w05` | 47.412 | 44.657 | +0.520 | 32.533 | 47.806 | 1557 | 3084 | 3 | FAIL（g2、g5） | False |
| 3 | `ta0_t55_la1_w05` | 47.296 | 44.531 | +0.394 | 32.376 | 47.568 | 1613 | 3111 | 3 | FAIL（g2、g5） | False |
| 4 | `ta1_t55_la1_w05` | 47.296 | 44.531 | +0.394 | 32.376 | 47.568 | 1613 | 3111 | 3 | FAIL（g2、g5） | False |
| 5 | `ta0_t55_la0_w05` | 46.891 | 44.356 | +0.218 | 31.865 | 47.717 | 1606 | 3224 | 4 | FAIL（5 项） | False |
| 6 | `ta1_t55_la0_w05` | 46.891 | 44.356 | +0.218 | 31.865 | 47.717 | 1606 | 3224 | 4 | FAIL（5 项） | False |
| 7 | `ta0_t38_la0_w05` | 46.760 | 44.245 | +0.108 | 31.659 | 47.501 | 1544 | 3210 | 4 | FAIL（5 项） | False |
| 8 | `ta1_t38_la0_w05` | 46.759 | 44.245 | +0.107 | 31.658 | 47.501 | 1545 | 3211 | 4 | FAIL（5 项） | False |
| 9 | `ta1_t38_la0_w00` | 47.023 | 44.145 | +0.007 | 32.026 | 47.415 | 1520 | 3143 | 1 | FAIL（g1、g2、g6） | False |
| 10 | `ta0_t38_la0_w00`（锚点） | 47.018 | 44.137 | 0 | 32.019 | 47.376 | 1520 | 3142 | — | 锚点 | False |
| 11 | `ta0_t55_la0_w00` | 46.799 | 44.000 | -0.138 | 31.687 | 47.038 | 1556 | 3153 | 2 | FAIL（6 项） | False |
| 12 | `ta1_t55_la0_w00` | 46.799 | 44.000 | -0.138 | 31.687 | 47.038 | 1556 | 3153 | 2 | FAIL（6 项） | False |
| 13 | `ta1_t38_la1_w00` | 46.106 | 43.146 | -0.991 | 30.777 | 46.368 | 1541 | 3053 | 0 | FAIL（5 项） | False |
| 14 | `ta0_t38_la1_w00` | 46.105 | 43.146 | -0.992 | 30.777 | 46.369 | 1541 | 3053 | 0 | FAIL（5 项） | False |
| 15 | `ta0_t55_la1_w00` | 45.605 | 42.830 | -1.308 | 30.091 | 45.407 | 1615 | 3077 | 0 | FAIL（5 项） | False |
| 16 | `ta1_t55_la1_w00` | 45.605 | 42.830 | -1.308 | 30.091 | 45.407 | 1615 | 3077 | 0 | FAIL（5 项） | False |

### 6.5 正交因子主效应与两两交互效应（8 格对 8 格）

主效应方向（高水平 − 低水平；HOTA/AssA/IDF1 正为好，IDSW/Frag 负为好）：

| 因子 | Δ 等权 HOTA | Δ COMBINED HOTA | Δ AssA | Δ IDF1 | Δ IDSW | Δ Frag |
|---|---:|---:|---:|---:|---:|---:|
| `tai_active`（排除 Lost 鬼影 TAI 池） | **+0.001** | +0.001 | +0.001 | +0.005 | +0.2 | +0.2 |
| `tai_thr`（0.38 → 0.55 放宽 TAI） | **-0.118** | -0.177 | -0.243 | -0.335 | **+57.0** | +18.8 |
| `low_app`（开启低分外观） | **-0.394** | -0.263 | -0.364 | -0.625 | +24.8 | -101.2 |
| `w_angle`（0.0 → 0.05 开启方向代价） | **+0.918** | **+0.707** | **+0.964** | **+1.096** | +22.0 | +51.0 |

两两交互效应（标准 2^k 编码效应 `E_AB = mean(y|x_A x_B=+1) - mean(y|x_A x_B=-1)`，在 2⁴ 中每组各 8 格）：

| 交互项 | Δ 等权 HOTA | Δ COMBINED HOTA | Δ AssA | Δ IDF1 | Δ IDSW | Δ Frag |
|---|---:|---:|---:|---:|---:|---:|
| `tai_active*tai_thr` | -0.001 | -0.001 | -0.001 | -0.005 | -0.2 | -0.2 |
| `tai_active*low_app` | -0.001 | -0.001 | -0.001 | -0.005 | 0.0 | -0.2 |
| `tai_active*w_angle` | -0.001 | -0.001 | -0.001 | -0.005 | +0.2 | 0.0 |
| `tai_thr*low_app` | -0.103 | -0.132 | -0.179 | -0.265 | +8.2 | +6.8 |
| `tai_thr*w_angle` | +0.110 | +0.184 | +0.268 | +0.324 | +2.0 | +1.5 |
| **`low_app*w_angle`** | **+0.689** | **+0.792** | **+1.057** | **+0.704** | **-15.2** | **-18.5** |

### 6.6 结论、机制解读与预注册正式判定

**正式预注册判定**：`promote_gate_pass_count = 0`（**0 / 15** 非锚点通过全部 6 道晋升门），`selection.json` 记录 **`selected_tag = null`**（SHA-256 `0337C000FA919662F300FD3F8D789DB92816A8F812B1C09570B808A2F6D1C030`），`blind_worthy_count = 0`。**未触发盲测，20 条 `blind_reserved` 继续封存，产品 P3 不触发，本轮未追加任何额外网格。**

机制层面的四点清晰结论（哪些假设被证伪、哪些得到支持）：

1. **H1 被证伪（`tai_active_only` 效应≈0）**：排除 Lost 鬼影轨出 TAI 池在 16 格中几乎完全中性——`ta0` 与 `ta1` 成对配置结果差均在千分之一 HOTA 量级（如第 1 名 `ta0` 44.6584 对第 2 名 `ta1` 44.6574），`tai_active` 的全部三个交互项也都在 `±0.001` 内。说明在 `score_calib` 与现有低分/门控组合下，Lost 鬼影轨的 TAI 拦截几乎不是净瓶颈。**后续不要再单独拿 `tai_active_only` 当主力改动方向**。
2. **H2 被证伪（放宽 TAI 0.38→0.55 反而伤指标）**：`tai_thr` 主效应全面负向——IDF1 掉 0.335、AssA 掉 0.243、IDSW 涨 57。这证实 R2 冻结参数里偏严的 `0.38` TAI **确实在抑制重复/虚假出生**：放宽它让伪轨或相邻目标错误出生并参与身份争夺，净效应是抬高 IDSW、拉低关联纯度。后续在 `train_dev` 上不应把放宽 TAI 到 `0.55` 当默认改进项（0.38 甚至可作为锚点保留）。
3. **H3 单独开启低分外观有害，但揭示了对 H4 的强依赖**：`low_app` 在 `w_angle=0` 时让等权 HOTA 从 ~44.0–44.14 掉到 **42.83–43.15**（IDF1 掉到 45.4–46.37）。机制解释：低分检测的 OSNet 外观向量噪声大（半遮挡、运动模糊、与旁人拼接），没有运动方向约束时，单靠 `cost = 归一化(w_iou*d_geo + w_app*d_app + w_conf*d_conf) + penalty_low` 会被高权重外观相似度（`w_app=0.35`）拉去匹配方向完全不对的候选；同时开启 `w_angle=0.05` 后，方向代价把“外观像但运动方向不符”的低分候选压出匹配阈值，此时低分外观只作为方向一致候选之间的辅助裁决——`low_app×w_angle` 交互 **+0.689 等权 HOTA / +1.057 AssA**，直接让 `la1_w05` 四格包揽前四名。
4. **最好的组合仍差什么——为什么没过硬门**：第 1 名 `ta0_t38_la1_w05`（`tai_active_only=False, tai_iou_thresh=0.38, no_app_on_low=False, w_angle=0.05`）确实在 **6 道门里过了 4 道**：
   - 过：`g1` 等权 HOTA +0.521（≥+0.30）、`g3` COMBINED HOTA 47.413（>47.018）、`g4` AssA 32.534（+0.515）/ IDF1 47.807（+0.431）、`g6` Frag 3084（−58）；
   - **未过 `g5`**：IDSW **1556 vs 1520（+36）**；
   - **未过 `g2`**：折胜率 **3/5**——逐折 HOTA 为 `[40.694, 49.388, 45.103, 50.393, 37.715]` 对锚点 `[38.772, 50.813, 42.503, 49.483, 39.117]`，即 `fold_0 (+1.922)`、`fold_2 (+2.600)`、`fold_3 (+0.910)` 赢，但 **`fold_1 (−1.425)`、`fold_4 (−1.402)` 明显回退**。
   换句话说，`low_app + w_angle` 的协同**改善了平均关联质量与 HOTA，但尚未解决“特定场景/段落下的身份切换与跨序列一致性”**，离 `tt_mot_fixed`（HOTA 48.792、IDSW 1401、Frag 2656）还有 **−1.379 COMBINED HOTA、IDSW +155、Frag +428** 的明显差距。**这套预注册硬门成功拦下了一个“均值好看但折间不稳且 IDSW 变差”的候选，没有浪费盲测池。**

### 6.7 下一轮 dev 研究的设计输入（仅作记录，本轮不执行）

- 若后续继续在 `train_dev` 迭代（须另写新预注册），已证伪的 `tai_active_only` 单独开关和放宽 `tai_iou_thresh=0.55` 不应再占用网格预算；`tai_active_only` 保持 `False`、`tai_iou_thresh` 可保持在 `0.38`（或测试更严方向但须防过度压制）。
- 真正值得在新预注册中检验的两个结构性方向：
  1. **低分外观的“门控/非对称融合”而非线性加权重归一化**：本轮 `low_app` 单独开启掉分、`low_app×w_angle` 交互为正，提示低分外观不应无条件以 `w_app=0.35` 线性拉高代价。可 clean-room 在原型沙箱测试“非对称代价融合”（例如低分列外观只在相似度足够高时降低代价/豁免，或在 Lost 轨重关联时才启用低分外观，而 Active-New 局部关联保持几何优先），并看能否消除 `fold_1/fold_4` 式回退与 IDSW 上升。
  2. **出生确认严格度（本轮固定未测的 `min_track_len` / `strict_new_removal`）**：本两轮冻结参数都是 `min_track_len=2` + `strict_new_removal=True`，IDSW 始终高于 TrackTrack（TrackTrack 用 `min_len=3`）。可在新 dev 预注册中测试 `min_track_len=3` 与 `strict_new_removal` 开关对 IDSW 与折一致性的影响。

---

## 7. 方向 1：双 dev 联合消融——非对称/门控低分外观融合与出生确认严格度（1.2.0）

### 7.1 目标与机制假设（为什么必须双 dev 同测）

§6 发现“低分线性外观单独有害、加方向代价后有均值协同但 IDSW 升、折胜率不够”。用户批准方向 1：clean-room 实现**非对称/门控低分外观融合**并联合**出生确认严格度（`min_track_len`）**；为防止只在 DanceTrack 单域凑参，**同一个全局配置必须同时通过两个 dev 池的硬门**：

- **池 D**：DanceTrack `train_dev` 20 序列（`mode="full"`）；
- **池 M**：MOT17 `half_dev` 五条件（`A2_orig / A2_pow18 / A2_lin06 / A2_pow06 / A1_orig` 预裁半长缓存 + `gt_half_dev`）。
- 盲测 `blind_reserved` 20 序列、`half_val`、MOT20、DanceTrack `val` 全部禁止触碰。

### 7.2 融合机制数学契约（clean-room，默认零影响）

`ConsensusMotConfig` 新增 2 个字段（已在 `mot-v2-tracker-design.md` §3.4.1 同步）：

| 字段与默认值 | 精确契约 |
|---|---|
| `low_app_fusion_mode="inherit"` | `"inherit"`（默认）：严格按原 `no_app_on_low` 线性加权重归一化计算（`inherit` 分支直接调用同一 `_combine(app_valid)` 闭包，算式与顺序与历史一致）。非 `"inherit"` 时忽略 `no_app_on_low`。 |
| `"min_only"` | 仅对低分列做非对称外观降代价：`cost_low = min(c_base, emb_cost)`，其中 `c_base` 为低分不含外观的原基准代价，`emb_cost = clip(d_app + penalty_low, 0, 0.999999)` 并受同一硬门 `gate` 约束（非 `gate` 或无有效外观特征的边恒 `1.0`）。**外观只在自身距离加同一低分罚低于几何基准代价时降低低分代价，绝不抬高任何低分代价**；高列严格为 `c_base`；低分框永不触发新建轨迹（出生仍只从 `high_ids`）。 |
| `"gated_min"` | 在 `min_only` 基础上叠加方向角门：仅 `d_angle <= low_app_max_angle_dist` 的低分对采用 `min(c_base, emb_cost)`，其余回退 `c_base`。`d_angle` 在该模式下即使 `w_angle==0` 也算出供门控，但 `w_angle==0` 时角度项**不进入**代价加权和。 |
| `low_app_max_angle_dist=0.5` | 仅 `"gated_min"` 用。`d_angle ∈ [0,1]`（`0.5*(1-cos)`），`0.5` 对应方向差 ≤90°。本轮作为先验常数固定 `0.5`（**不扫参**）。 |

### 7.3 固定网格、预注册与三重锚点完整性铁证

- **预注册**：`G:\基准测试\_mot_v2_runs\specs\dual_dev_lowapp_gated_lifecycle_prereg.json`，UTC `2026-12-24T14:38:18Z` 排他创建，SHA-256 `8ACEC3D4668CF4A052FCAF5295D47D5C9C3E358A9CDB1F32C28B68F7FF91B57B`。运行目录：`G:\基准测试\_mot_v2_runs\dual_dev_lowapp_gated_lifecycle\`（以退出码 `0` 干净结束，无报错）。
- **代码 pin 与测试**：`consensus_tracker.py` SHA-256 `2584C1F9113A7C3EC0511F87902CEE010E10605D99AC462F57BFAF8D255315FA`、`kalman.py` SHA-256 `A55A3BAC61124F2109F34CC8856C91EE8F264F6383C6533FBD55E5680D88716B`。预注册前全套件实测 **2249 passed, 2 skipped**（新增 `tests/test_mot_v2_low_app_fusion.py` 6 项：默认逐位、min 公式/只降不升不变量、angle 门契约与阈值极限、非法模式抛错、低分遮挡找回增量、子进程 import 守护）。
- **固定 16 配置**：4 种融合模式（tag 前缀 `off` = `inherit`+`no_app_on_low=True`，`lin` = `inherit`+`no_app_on_low=False` 线性低分外观，`min` = `min_only`，`gmin` = `gated_min`）× `min_track_len ∈ {2, 3}`（tag `l2`/`l3`）× `w_angle ∈ {0.0, 0.05}`（tag `w00`/`w05`），公共底参 `cm_qfix_z1`（17 键）不动。
- **三重逐字节锚点核验（先于排名执行，全部通过）**：
  1. 主锚点 `off_l2_w00`（= `cm_qfix_z1`）：D 池 **20 个 txt** 与首轮逐字节一致、指标最大差 **`0.0`**；M 池五条件 **35 个 txt** 与 §13 的 `q1r030_s00_z1` 逐字节一致、指标最大差 **`0.0`**；
  2. 次锚点 `lin_l2_w05`（= 上轮 `ta0_t38_la1_w05` 线性低分外观配置）：D 池 **20 个 txt** 与上轮逐字节一致、指标完全一致——额外证明 `_combine` 重构对 `no_app_on_low=False` 与 `w_angle=0.05` 路径也**零位差**；
  3. 盲测缓存 41 文件与密封 GT zip 在运行前后 SHA-256 未变，盲测跟踪/评测/读 GT 均为 `False`。
- **运行耗时**：880 个独立序列任务（16 进程并行）跟踪 **141.1s** + 两池 TrackEval，全程退出码 `0`（预注册后约 3.5 分钟）。
- **跨域晋升硬门（两边全部满足，缺一不可）**：
  - D 侧（5 条）：`d1` 等权逐序列 HOTA 增益 `>= +0.30`；`d2` ≥4/5 折折均值 HOTA 严格胜锚点；`d3` COMBINED IDSW **严格小于**锚点；`d4` Frag `<=` 锚点；`d5` COMBINED HOTA/AssA/IDF1 均 `>=` 锚点。
  - M 侧（3 条）：`m1` 五条件均值 HOTA `>=` 锚点；`m2` 五条件总 IDSW `<=` 锚点；`m3` 最差 A2 条件 HOTA `>=` 锚点。
  - 机选：全过非锚点按 `(-round(d_mean_seq_HOTA_gain,12), int(d_IDSW), int(m_total_IDSW), tag)` 取第一；0 个则 `selected_tag=null`。

### 7.4 实测结果

**锚点与 TrackTrack 参照**：

- **池 D**：锚点 HOTA `47.018`、等权 HOTA `44.1375`、AssA `32.019`、IDF1 `47.376`、IDSW `1520`、Frag `3142`；主对手 `tt_mot_fixed` HOTA **`48.792`**（等权 `46.958`）、AssA `33.698`、IDF1 `48.993`、IDSW **`1401`**、Frag **`2656`**。
- **池 M**：锚点五条件均值 HOTA `53.1102`（各条件 `53.325 / 51.754 / 53.208 / 52.386 / 54.878`），最差 A2 `51.754`，均值 AssA/IDF1 `61.7886 / 63.7592`，总 IDSW **`805`**（各条件 `142 / 101 / 149 / 218 / 195`），总 Frag `3499`。
- **池 M 的 TrackTrack 只读 dev 参照**（MOT17 `half_dev` 全局网格选出的 TrackTrack 参照，其派生 `gt_half_dev` 7 个 GT 文件已与 `score_calib_half_dev_exp/gt_half_dev` 核验**逐字节一致**；注意这同样是 `half_dev` 选参集内参照，不是盲测成绩）：
  - `A2_orig` 的 `a2tt_d40_i45`：HOTA **`52.489`**、AssA `59.221`、IDF1 `63.377`、IDSW **`187`**；
  - `A1_orig` 的 `offtt_tt_penp03`（A1 网格 HOTA 最高 TrackTrack）：HOTA **`54.334`**、AssA `63.804`、IDF1 `62.677`、IDSW **`202`**。
  - **重要防误读声明**：我方锚点在 `A2_orig`（HOTA `53.325`、IDSW `142`）与 `A1_orig`（`54.878`、IDSW `195`）上高于上述 TrackTrack 数字，是因为**我方 `cm_qfix_z1` 与这些对手参数都在 `half_dev` 上选过参**——这是调参集内选参偏差，**只能说明 `train_dev` 调参不应以牺牲 MOT17 既有水平为代价，不能宣称已在 MOT17 上盲测胜出 TrackTrack**。真正的干净泛化检验只能是未暴露的 `blind_reserved` 或官方 test。

**全部 16 配置双域结果（按 D 等权 HOTA 降序）**：

| 排名 | tag | D HOTA | D 等权HOTA | ΔD等权 | D AssA | D IDF1 | D IDSW | D Frag | D折胜(/5) | M meanHOTA | ΔM mean | M minA2 | M IDSW | 未过门编号 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `lin_l3_w05` | 47.746 | 44.929 | +0.792 | 33.091 | 48.584 | 1470 | 3027 | 3 | 53.026 | -0.084 | 51.474 | 729 | d2, m1, m3 |
| 2 | `lin_l2_w05` | 47.413 | 44.658 | +0.521 | 32.534 | 47.807 | 1556 | 3084 | 3 | 53.102 | -0.008 | 51.821 | 808 | d2, d3, m1, m2 |
| 3 | `off_l3_w00` | 47.155 | 44.273 | +0.136 | 32.268 | 47.716 | 1453 | 3093 | 2 | 53.013 | -0.097 | 51.311 | 701 | d1, d2, m1, m3 |
| 4 | `off_l2_w05` | 46.760 | 44.245 | +0.108 | 31.659 | 47.501 | 1544 | 3210 | 4 | 53.004 | -0.106 | 51.840 | 801 | d1, d3, d4, d5, m1 |
| 5 | `off_l3_w05` | 46.663 | 44.224 | +0.086 | 31.669 | 47.619 | 1503 | 3166 | 3 | 52.936 | -0.174 | 51.506 | 721 | d1, d2, d4, d5, m1, m3 |
| 6 | `off_l2_w00` | 47.018 | 44.137 | +0.000 | 32.019 | 47.376 | 1520 | 3142 | — | 53.110 | +0.000 | 51.754 | 805 | 锚点（不参选） |
| 7 | `lin_l3_w00` | 46.395 | 43.435 | -0.702 | 31.236 | 46.880 | 1478 | 2996 | 2 | 53.070 | -0.040 | 51.553 | 716 | d1, d2, d5, m1, m3 |
| 8 | `min_l3_w00` | 45.823 | 43.268 | -0.870 | 31.039 | 46.539 | 2477 | 3643 | 1 | 52.461 | -0.649 | 50.873 | 937 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 9 | `lin_l2_w00` | 46.105 | 43.146 | -0.992 | 30.777 | 46.369 | 1541 | 3053 | 0 | 53.136 | +0.026 | 51.888 | 815 | d1, d2, d3, d5, m2 |
| 10 | `min_l2_w00` | 45.575 | 43.135 | -1.002 | 30.687 | 45.876 | 2640 | 3698 | 1 | 52.529 | -0.581 | 51.078 | 1087 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 11 | `min_l3_w05` | 45.402 | 42.893 | -1.244 | 30.602 | 45.692 | 2561 | 3664 | 1 | 52.360 | -0.750 | 50.800 | 905 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 12 | `min_l2_w05` | 44.983 | 42.480 | -1.658 | 29.993 | 45.038 | 2768 | 3714 | 1 | 52.368 | -0.742 | 51.080 | 1054 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 13 | `gmin_l3_w00` | 45.046 | 42.423 | -1.714 | 29.696 | 45.163 | 2089 | 3259 | 1 | 52.179 | -0.931 | 50.097 | 861 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 14 | `gmin_l2_w00` | 44.868 | 42.257 | -1.881 | 29.391 | 44.699 | 2236 | 3351 | 1 | 52.131 | -0.979 | 50.398 | 1006 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 15 | `gmin_l2_w05` | 44.031 | 41.681 | -2.456 | 28.462 | 43.178 | 2398 | 3456 | 1 | 51.631 | -1.480 | 50.142 | 1038 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 16 | `gmin_l3_w05` | 44.003 | 41.681 | -2.456 | 28.570 | 43.572 | 2247 | 3349 | 1 | 51.617 | -1.493 | 49.894 | 903 | d1, d2, d3, d4, d5, m1, m2, m3 |

注：锚点的 `D折胜` 列因与自身比较记 `—`，其余各行的该列数字表示“5 个 CV 折中折均值 HOTA 严格高于锚点的折数”；门编号 `d1..d5` 与 `m1..m3` 对应 §7.3 的 8 条跨域晋升子句。完整未截断数值见 `ranking.json`。

**四种融合模式在 4 格（`l×w` 平均）上的平均表现**：

| 融合模式 | D 等权 HOTA 均值 | D COMBINED HOTA 均值 | D IDSW 均值 | D Frag 均值 | M mean HOTA 均值 | M IDSW 均值 |
|---|---:|---:|---:|---:|---:|---:|
| `off`（低分无外观基线） | **44.220** | 46.899 | **1505.0** | 3152.8 | 53.016 | **757.0** |
| `lin`（线性低分外观） | 44.042 | 46.915 | 1511.2 | **3040.0** | **53.084** | 767.0 |
| `min`（非对称外观降代价） | 42.944 | 45.446 | **2611.5** | 3679.8 | 52.430 | **995.8** |
| `gmin`（方向门控非对称） | 42.011 | 44.487 | **2242.5** | 3353.8 | 51.889 | **952.0** |

### 7.5 正式预注册判定与深度机制归因

**正式判定**：`cross_dev_pass_count = 0`（**0 / 15** 跨域过门），`blind_worthy_count = 0`，`selection.json` 记录 **`selected_tag = null`**（SHA-256 `E5068966872C18233F3C4DEEE21170B26F2D93504B02D311694DF5E5E6AC3CD5`；`integrity_report.json` SHA-256 `5237947B4BFEE6C27BB7EC34996648CB7311F841A631E86B9027F2C8BC2D8058`；`ranking.json` SHA-256 `B4C12B631020AC0CAF2EABAD8A1961DA92FF7F54287FEEB3748072C962010973`）。脚本以退出码 `0` 完成。按 `no_escape` 条款**不追加网格、不放宽门、不碰盲测池**；产品 `ai/`、`rust/` 与 P3 均不受影响（沙箱新开关默认 `"inherit"`）。

**1. 非对称/门控低分外观降代价（`min` / `gmin`）被跨域一致地强烈证伪**：
- 这 8 个配置**在 D、M 两池各自与联合全部 8 道门上一格不差地全挂（`FAIL(8)`）**。D 池 IDSW 平均从 `1520` 暴涨到 `min` 的 **`2611.5`**（翻倍以上）和 `gmin` 的 **`2242.5`**，连 MOT17 的总 IDSW 也从 `805` 涨到 **`995.8` / `952.0`**，两池 HOTA 全面大幅下降。
- **根本机制（`consensus_peel` 的互最近邻排序敏感性）**：我们的主关联采用**互为 `argmin` 后剥离（mutual nearest neighbor）**并混合全部成熟轨（含 `Lost` 长丢失轨）与高低分检测。当我们用 `min(c_base, emb_cost)` 把部分低分边的代价大幅压低（如 `app_sim=0.9` 时压到 `0.3`）时：
  1. 这条低分检测作为“列”的 `argmin`（它最偏好的轨迹）很容易从原本几何最贴合的轨迹，翻转成拿到大折扣的另一条 `Lost` 轨或邻近轨——**点状降价改变了整列的相对偏好顺序**，而不是只放行原本配不上的真对；
  2. `consensus_peel` 一旦让这条低分与错误轨迹抢先成交剥离，后续轮次中原本正确的 (track, det) 对已有一方被占用，连锁引发整串错位；
  3. 因此 IDSW 在两个完全不同领域**同步暴涨**。这证明在当前“互最近邻剥离 + 高低分混池”架构下，**任何单向下调部分候选代价的“救援”手段都会破坏竞争秩序**；想改善低分关联必须改“竞争分组/分阶段匹配结构”（例如独立的 Lost 专池或严格分阶段而不是单池内改分），而非在混池代价上做折扣。

**2. `min_track_len=3`（严格出生确认）展现了真实、跨域一致的降 IDSW 效应，但伴随可解释的早期召回代价**：
- 对比同融合同 `w_angle` 的 `l2` 与 `l3`：在 D 池 `off` 系列 IDSW 从 `1520/1544` 降到 `1453/1503`，`lin` 系列从 `1541/1556` 降到 `1478/1470`——**全部严格下降**；在 M 池所有 `l3` 配置的总 IDSW 均降到 **`701～729`**（相对锚点 `805` 降低 **9.4%～12.9%**），即使非线性的 `min`/`gmin` 在 M 池也是 `l3` 比 `l2` IDSW 更低。
- 最佳综合配置 **`lin_l3_w05`**（`min_track_len=3` + `no_app_on_low=False` + `w_angle=0.05`）在 D 池显著缩小了与 TrackTrack 的差距：
  - D 等权 HOTA `44.929`（比锚点 **+0.792**，比上轮最好的 `lin_l2_w05` 再进一步）、COMBINED HOTA `47.746`、AssA `33.091`（+1.07）、IDF1 `48.584`（+1.21）、IDSW `1470`（−50）、Frag `3027`（−115）——**D 侧 5 道门过了 4 道（过 `d1, d3, d4, d5`）**！
  - 相对 `tt_mot_fixed`（`48.792` HOTA）：HOTA 差距从锚点的 **−1.774 缩小到 −1.046**，IDF1 差距从 **−1.617 缩小到 −0.409**（`IDF1` 已非常接近对手），AssA 差距缩小到 `-0.607`；但仍未在 D 上达到 P3 式四条件胜出（HOTA 仍低 1.046、IDSW 多 69、Frag 多 371，`blind_worthy_flag=False`）。
  - **未过原因清晰**：`d2`（D 折胜 **3/5** 而非 ≥4/5）以及 M 侧的 `m1`（M 均值 HOTA 仅微降 **−0.084**：`53.026` vs `53.1102`）和 `m3`（最差 A2 `A2_pow18` 从 `51.754` 降到 **`51.474`**，降 **−0.280**），尽管 **M 总 IDSW 从 `805` 大降到 `729`（−76，−9.4%）且 M 总 Frag 从 `3499` 降到 `3247`（−252）**。
  - **权衡本质**：`min_track_len=3` 使新生轨必须累计 3 次匹配才确认输出（比 `min_track_len=2` 晚 1 帧进入输出），在短期出现或间歇遮挡的目标上**牺牲少量前几帧的检出（DetA / HOTA 微降）换取明显的身份纯净度（IDSW 与 Frag 大降）**。DanceTrack 舞者持续时间长，1 帧确认延迟损失小、收益大；MOT17 片段与遮挡周期更短，首帧确认延迟和 `A2_pow18` 低分抑制叠加导致最差分布 HOTA 略降。

### 7.6 维护指南与后续可选路线（仅作记录，不在本轮自动执行）

- **代码维护**：`low_app_fusion_mode` 默认必须保持 `"inherit"`；`min_only` 与 `gated_min` 已被跨域实验强烈证伪，**禁止把这两个模式作为未来默认候选**（保留代码仅供对照复现，单测锁定其行为不变）。非 `"inherit"` 模式下的 `no_app_on_low` 被忽略这一约定已在测试锁定。
- **盲测纪律不变**：三轮 dev 均未产出通过预注册硬门的候选，`blind_reserved` 20 条继续封存。任何人不得直接拿 `lin_l3_w05` 去跑 `blind_reserved` 或 `half_val`、DanceTrack `val`（它在双 dev 联合预注册门上是明确的负结果 `selected_tag=null`）。
- **如果未来继续迭代 dev（须另写新预注册）**，本轮机制证据给出的启发是：
  1. **不要再在高低分混池里调低部分边代价来“救援”**；若要改善低分或 Lost 找回，应改**匹配池隔离结构**（例如把 `Lost` 长丢失轨与当帧 `Active` 轨拆成有优先级的不同关联阶段，避免 Lost 轨与 Active 轨在同一张互最近邻矩阵里竞争低分框），这是直接针对 §7.5 证伪根因的结构解法。
  2. 若利用 `min_track_len=3` 的跨域降 IDSW 收益（M −9~13%、D −3~4%），瓶颈在于消除它带来的“晚 1 帧确认输出”检出损失：可研究**确认前延迟裁决但保留软输出/首帧高分即准确认**，或将“累计匹配次数 ≥3”改为“时间窗口内命中数”（允许非连续 3 次命中即可确认，而不必出生后立刻严格连续），但这都属于**新的假设**，必须新写 dev 预注册并在双 dev 上过同样严格的门。

---

## 8. 第四轮：选项 A 双 dev 既有结构开关 2×2×2 消融（`low_conf_mode` × `min_track_len` × `strict_new_removal`，1.3.0）

> 命名说明：本节“选项 A”指第七次交接 §5 的“最后一次结构型双 dev 实验”（用户指令 `先 A，若 0 过门自动转 B-算法` 中的 A），与本文 §1/§13.7 历史语境中指“引入 DanceTrack train 外部阵地”的旧“选项 A”无关。

### 8.1 目标、范围与源码核实机制契约（跑前逐行核实）

- **目标与假设**：前三轮代价权重/低分外观融合网格均未过跨域晋升门。选项 A 不改任何代价权重、不改模型代码，仅交叉现有 `ConsensusMotConfig` 的三个结构字段（匹配阶段结构与未确认轨存活规则），检验能否在不牺牲跨域稳定性的前提下缩小与 `tt_mot_fixed` 的身份/关联差距。
- **范围铁律**：只跑池 D（DanceTrack `train_dev` 20 序列，`full`）与池 M（MOT17 `half_dev` 五条件预裁半长缓存 + `gt_half_dev` 7 条 `-FRCNN` 序列）。`blind_reserved` 20 序列、`half_val`、MOT20 train、DanceTrack `val` 全部禁止触碰。外部基线 `tt_mot_fixed` 等指标只读复用首轮落盘 `metrics.json`，不重跑外部跟踪器。
- **写预注册前已亲自逐行核实 `consensus_tracker.py` 的真实逻辑**（`update()` 约 480–588 行、`_build_cost` 约 623–753 行、`_apply_matches` 约 862–909 行）：

| 开关 / 字段 | 精确代码行为契约（与聊天转述核对后的源码事实） |
|---|---|
| `low_conf_mode="mixed_penalty"` | 单一混池：`mature`（`history_count >= min_track_len`，**含 `lost` 与 `misses > 0` 轨**）× `concat(high_ids, low_ids)`，`apply_penalty_low=True`（低列加 `penalty_low`，基线默认 `0.2`），`low_mask` 标低列；`cm_qfix_z1` 的 `no_app_on_low=True` 使低列不进入 `app_valid`、权重只在 `w_iou + w_conf` 上归一化，`w_angle=0.0` |
| `low_conf_mode="two_stage"` | **Pass A**：全部 `mature`（**含 Lost**）× `high_ids`，`apply_penalty_low=False`，立即登记进 `_matched`/`_det_matched`；**Pass B**：`pass_b` 只取 `mature` 中未在 Pass A 匹配且 **`tr.misses == 0`** 的轨（即上一帧匹配过的轨，`misses >= 1` 的 Lost 轨被排除）× `low_ids`，`apply_penalty_low=False`、`low_mask=True`（故 `no_app_on_low=True` 下低列**仍关闭外观**），`extra_iou_floor=second_iou_min`（固定 `0.5`，只抬硬门 `iou >= max(iou_min_gate, 0.5)`，不改变代价公式，剥离阈值仍是 `init_match_thr=0.7`、`reduce_step=0.05`）；低分框永不触发生出生 |
| `min_track_len`（`2` / `3`） | `history_count` 出生即 1，按累计匹配次数递增且永不回退；`new_pool`（`history_count < min_track_len`）在主关联后**只用剩余 `high_ids`** 确认（从不直接配低分）；`_apply_matches` 中一旦 `history_count >= min_track_len` 即把 `state` 置 `"tracked"`，当帧（`misses=0 <= max_output_misses`）进入输出。故 `min_track_len=3` 最早在第 3 个匹配帧开始输出；叠加 `strict_new_removal=True` 且 `new_pool` 只配高分，实际等价于要求**出生后连续 3 帧都在 `_eff_high` 之上匹配**（`score_calib_enabled=True` 时 `_eff_high` 由 Otsu 自标定逐帧给出） |
| `strict_new_removal`（`True` / `False`） | 仅作用于收尾步 7 中**未匹配的未成熟轨**：`True` 首 miss 立即删除；`False` 执行 `tr.misses += 1` 保留在 `self.tracks`，`state` 仍为 `"new"`（不输出）。**重要源码细节**：该未成熟分支**不检查 `track_buffer`**（`track_buffer` 只在成熟轨 `else` 分支生效），因此 `strict_new_removal=False` 的未成熟轨若不成熟会无限期滞留，并持续参与 `new_pool` 后续高分匹配和 `tai_active_only=False` 的 TAI 重叠池 |

### 8.2 固定网格、唯一底参、预注册与完整性铁证

- **唯一公共底参**：`cm_qfix_z1` 17 键原样（`appearance_source="reid", proto_bank_size=1, oru_enabled=False, gmc_enabled=True, track_low_thresh=0.1, min_track_len=2, track_buffer=60, score_calib_enabled=True, tai_app_exempt_sim=0.0, score_calib_high_ratio=0.5, score_calib_birth_ratio=0.65, score_calib_low_ratio=0.3, tai_iou_thresh=0.38, w_app=0.35, score_calib_alpha=0.12, scale_q_unit_fix=True, nonactive_scale_vel_zero=True`），`second_iou_min=0.5` 写死为唯一先验值（不扫描）；`low_conf_mode` × `min_track_len` × `strict_new_removal` 共 8 格。预注册前用 `ConsensusMotConfig` 数据类 `__eq__` 断言主锚点与 `cm_qfix_z1` 全字段相等、次锚点 `mp_l3_s1` 与上轮 `off_l3_w00` 全字段相等。
- **预注册（先于运行目录创建，`open('x')` 排他写入）**：`G:\基准测试\_mot_v2_runs\specs\dual_dev_struct_twostage_newlife_prereg.json`，SHA-256 `99C22F49663B1A4BBA8EF0BA62076DC8B080A7588C8ECE06079376874B01F501`。运行目录 `G:\基准测试\_mot_v2_runs\dual_dev_struct_twostage_newlife\` 在预注册落盘后才由脚本排他创建（`mkdir(exist_ok=False)`，运行前已断言不存在），顶层产物全部 `open('x')` 写入拒绝覆盖。
- **pin 与测试**：模型代码与第三轮完全相同（`consensus_tracker.py` SHA-256 `2584C1F9113A7C3EC0511F87902CEE010E10605D99AC462F57BFAF8D255315FA`，`kalman.py` `A55A3BAC61124F2109F34CC8856C91EE8F264F6383C6533FBD55E5680D88716B`）；运行器脚本 SHA-256 亦写入预注册 pin。预注册前全套件实测 **2249 passed, 2 skipped**（56.21s）。
- **双锚点逐字节铁证（先于排名与选参执行）**：
  1. 主锚点 `mp_l2_s1`（=`cm_qfix_z1`）：D 池 20 个 txt 与首轮 `cm_qfix_z1` 逐字节一致、指标最大差 `0.0`；M 池五条件 35 个 txt 与 §13 `q1r030_s00_z1` 逐字节一致、指标最大差 `0.0`；
  2. 次锚点 `mp_l3_s1`（=上轮 `off_l3_w00`）：D 池 20 个 txt、M 池五条件 35 个 txt 与第三轮 `off_l3_w00` 全部逐字节一致、指标最大差 `0.0`。
  - 合计 **110 个 txt SHA-256 与历史逐字节一致**，`integrity_report.json` 记录 `passed=true`。运行前后盲测缓存 41 文件与封存清单哈希、密封 GT zip 文件哈希均不变（脚本只哈希 zip 容器、不打开 zip 也不读 GT 条目哈希），明文盲测输入 `gt.txt` 与 `gt/` 目录计数均为 0，盲测跟踪/TrackEval/读 GT 均为 `False`。
- **耗时与退出码**：440 个独立序列任务（每任务新建 `ConsensusMotTracker`，16 进程，`BLAS=1`）跟踪耗时 **82.5s**，TrackEval 分组并行合并（D 23.1s，M 五条件约 36s），全程总耗时 **141.9s**，**退出码 `0`**（stdout 最后一行直接 `print("\n".join(md))`）。
- **跨域晋升硬门（与第三轮完全相同的 8 条，相对锚点 `mp_l2_s1`）**：
  - D 侧 5 条：`d1` 等权逐序列 HOTA 增益 `>= +0.30`；`d2` `>=4/5` 折折均值 HOTA 严格胜锚点；`d3` COMBINED IDSW 严格小于锚点；`d4` COMBINED Frag `<=` 锚点；`d5` COMBINED HOTA/AssA/IDF1 均 `>=` 锚点（比较用 `round(diff, 12)` 防浮点毛刺）。
  - M 侧 3 条：`m1` 五条件均值 COMBINED HOTA `>=` 锚点；`m2` 五条件总 IDSW `<=` 锚点；`m3` 最差 A2 条件 HOTA `>=` 锚点。
  - 机选：全过非锚点按 `(-round(d_mean_seq_HOTA_gain, 12), int(d_IDSW), int(m_total_IDSW), tag)` 取第一；0 个通过则 `selection.json` 的 `selected_tag` 写 JSON `null`。

### 8.3 实测结果（全部 tracker-only，指标 0~100，IDSW/Frag 为次数）

锚点与外部参照（D 池）：
- 锚点 `mp_l2_s1`（=`cm_qfix_z1`）：HOTA `47.018`、等权 HOTA `44.1375`、AssA `32.019`、DetA `69.358`、IDF1 `47.376`、IDSW `1520`、Frag `3142`。
- 主对手 `tt_mot_fixed`（只读复用首轮结果）：HOTA `48.792`、等权 HOTA `46.958`、AssA `33.698`、DetA `70.916`、IDF1 `48.993`、IDSW `1401`、Frag `2656`。
- M 池锚点：五条件 mean HOTA `53.1102`、min A2 `51.754`、总 IDSW `805`、总 Frag `3499`。

8 格完整结果（按 D 池等权 HOTA 降序）：

| 排名 | tag | `low_conf_mode` / `min_track_len` / `strict_new_removal` | D HOTA | D 等权 HOTA | ΔD 等权 | D AssA | D DetA | D IDF1 | D IDSW | D Frag | D 折胜(/5) | M mean HOTA | M minA2 | M IDSW | 未过门编号 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `mp_l3_s1` | `mixed_penalty` / 3 / True（=次锚点） | 47.155 | 44.273 | +0.136 | 32.268 | 69.198 | 47.716 | 1453 | 3093 | 2 | 53.013 | 51.311 | 701 | `d1, d2, m1, m3` |
| 2 | `mp_l3_s0` | `mixed_penalty` / 3 / False | 47.116 | 44.265 | +0.128 | 32.265 | 69.096 | 47.530 | 1507 | 3136 | 2 | 52.975 | 51.566 | 825 | `d1, d2, d3, d4, d5, m1, m2, m3` |
| 3 | `mp_l2_s1` | `mixed_penalty` / 2 / True（**主锚点**） | 47.018 | 44.137 | 0.000 | 32.019 | 69.358 | 47.376 | 1520 | 3142 | — | 53.110 | 51.754 | 805 | 锚点（不参选） |
| 4 | `mp_l2_s0` | `mixed_penalty` / 2 / False | 47.008 | 44.092 | −0.046 | 32.006 | 69.351 | 47.324 | 1541 | 3148 | 3 | 53.000 | 51.794 | 906 | `d1, d2, d3, d4, d5, m1, m2` |
| 5 | `ts_l2_s0` | `two_stage` / 2 / False | 45.627 | 43.213 | −0.925 | 30.265 | 69.112 | 46.097 | 1451 | 2781 | 1 | 52.585 | 50.614 | 810 | `d1, d2, d5, m1, m2, m3` |
| 6 | `ts_l2_s1` | `two_stage` / 2 / True | 45.537 | 43.158 | −0.980 | 30.148 | 69.104 | 45.984 | 1439 | 2780 | 1 | 52.644 | 50.603 | 722 | `d1, d2, d5, m1, m3` |
| 7 | `ts_l3_s1` | `two_stage` / 3 / True | 45.465 | 43.071 | −1.066 | 30.188 | 68.778 | 46.164 | 1410 | 2729 | 0 | 52.470 | 50.214 | 653 | `d1, d2, d5, m1, m3` |
| 8 | `ts_l3_s0` | `two_stage` / 3 / False | 45.438 | 43.010 | −1.128 | 30.145 | 68.803 | 46.089 | 1451 | 2751 | 0 | 52.431 | 50.391 | 740 | `d1, d2, d5, m1, m3` |

三因子描述性主效应均值（每水平各 4 格平均，不参与门控）：

| 因子水平 | D 等权 HOTA 均值 | D COMBINED HOTA 均值 | D IDF1 均值 | D IDSW 均值 | D Frag 均值 | M mean HOTA 均值 | M IDSW 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `low_conf_mode=mixed_penalty` | 44.192 | 47.074 | 47.486 | 1505.2 | 3129.8 | 53.0245 | 809.2 |
| `low_conf_mode=two_stage` | 43.113 | 45.517 | 46.084 | 1437.8 | 2760.2 | 52.5325 | 731.2 |
| `min_track_len=2` | 43.650 | 46.298 | 46.695 | 1487.8 | 2962.8 | 52.8347 | 810.8 |
| `min_track_len=3` | 43.655 | 46.293 | 46.875 | 1455.2 | 2927.2 | 52.7222 | 729.8 |
| `strict_new_removal=True` | 43.660 | 46.294 | 46.810 | 1455.5 | 2936.0 | 52.8093 | 720.2 |
| `strict_new_removal=False` | 43.645 | 46.297 | 46.760 | 1487.5 | 2954.0 | 52.7477 | 820.2 |

产物哈希：
- `selection.json` SHA-256 `DA348B5BF4B40E3B3AFBB28151DF4CC5D5269489E9E422DBDBF88A035616A146`
- `ranking.json` SHA-256 `323940E42CFFD7C29B80EAE0C57F77CB9E84589216C3B32BFAD95674135C05FF`
- `metrics_d.json` SHA-256 `95ECCD0D634495CB7B786984B4520E132420D246E2ECED4279DBA3927E429836`
- `integrity_report.json` SHA-256 `532FD4F58AD5B082B04C188BD3B959120F2F4ADC7163529277C964673986335E`
- `dual_dev_struct_report.md` SHA-256 `69FD55BDC77189957CE8EAC5DCBE01CC94749B1A198F041CA68DEB9FAFF96FA4`

### 8.4 正式预注册判定与机制归因

- **正式判定**：非锚点候选 **0 / 7** 通过全部 8 条跨域晋升门，`selection.json` 写 **`"selected_tag": null`**，`blind_worthy_count=0`。`selection.json` 落盘路由码 `post_a_routing="OPTION_B_ALGO_AUTO"`。未触发盲测，20 条 `blind_reserved` 继续 100% 零暴露，P3 产品落地不触发。
- **机制归因（四个新证伪/确认事实）**：
  1. **`two_stage` 是“降碎裂/降 IDSW 但毁关联纯度与 HOTA”的交换，而非净改进**：`ts` 四格 D Frag 均值降到 `2760.2`（比 `mixed_penalty` 的 `3129.8` 少约 370）、D IDSW 均值降到 `1437.8`（少约 67）、M IDSW 均值降到 `731.2`，但 **D IDF1 均值从 `47.486` 掉到 `46.084`、D COMBINED HOTA 均值从 `47.074` 掉到 `45.517`、D 等权 HOTA 均值从 `44.192` 掉到 `43.113`**（D DetA 均值仅从约 69.32 微降到 68.95）——具体看 `ts_l3_s1`：D Frag `2729`、IDSW `1410`，但 AssA 掉到 `30.188`（比锚点 `32.019` 低 `1.83`）、IDF1 掉到 `46.164`（低 `1.21`），D HOTA 仅 `45.465`（低 `1.55`），M minA2 更降到 `50.214`（锚点 `51.754`）。根源在源码结构：Pass A 仍把全部 `mature`（含 Lost）放进同一矩阵抢高分，Lost 轨可在 Pass A 抢走 Active 轨的高分；而 Pass B 把 `misses>0` 的 Lost 轨完全排除在低分补配之外，被挤掉一帧的轨无法靠低分续命，导致轨迹段身份断裂（AssA/IDF1 掉、折胜 0~1/5）。
  2. **`strict_new_removal=False`（无界滞留未成熟轨）被证伪**：去掉首 miss 即删后，未成熟轨不受 `track_buffer` 约束地滞留并跨帧苏醒匹配后续高分，反而在双域抬高 IDSW——`mp_l2` 下 M IDSW `805 → 906`、`mp_l3` 下 `701 → 825`，D 池 `1520 → 1541`、`1453 → 1507` 也全部变差。这直接否定了“只要放开 `strict_new_removal=False` 就能救 `min_track_len=3`”的简单想法：确认机制重构必须**有严格有界的存活窗口/连续 miss 上限**，不能制造无期限休眠鬼影轨。
  3. **`min_track_len=3` 降 IDSW 再次跨域复现，但在既有规则下仍跨不过 M 门**：`mp_l3_s1` 把 M 总 IDSW 降到 `701`（相对锚点 −12.9%）、D IDSW 降到 `1453`，但 M mean HOTA `53.013`（−0.097）、minA2 `51.311`（−0.443）、D 等权增益仅 `+0.136`、D 折胜 `2/5`，连 `d1` 都不过。原因不仅是晚 1 帧输出，更在于 `new_pool` **只允许匹配 `high_ids`** 而 `strict_new_removal=True` 首 miss 即删，使 `min_track_len=3` 退化为“必须连续 3 帧高分匹配”，在 `A2_pow18` 等分数被抑制的条件下大量真实新生轨活不到确认。
  4. **对 B-算法的设计约束（由证据直接导出）**：① 隔离 Active 与 Lost 的竞争池，且 Lost 池必须保留（而非像 `two_stage` Pass B 那样剥夺）对剩余高、低分检测的重关联通道；② 确认机制应从“严格连续命中 + 首 miss 即删”改为**有界时间窗口内累计命中 + 严格窗口/连续 miss 双重过期上限**，既允许非连续命中确认，又绝不产生无界滞留鬼影；③ 检验新生轨在独立补配阶段对剩余低分框的利用（不抢成熟轨、不抢高分），解除“新生轨只能配高分”的人为瓶颈。

### 8.5 维护指南与预授权路由

- **一次性纪律**：Option A 的 8 格网格、底参 `cm_qfix_z1` 与 `second_iou_min=0.5` 均已封存于预注册与不可覆盖运行目录；**禁止事后换底参（如改加 `w_angle=0.05`）重跑或追加 Option A 网格**，禁止拿 `mp_l3_s1` 等任何本轮配置去跑盲测池或已暴露集（`mp_l3_s1` 本身在本轮就是明确未过门配置）。
- **预授权自动路由**：用户已明确选择 **`先 A，若 0 过门自动转 B-算法`**。因本轮 `selected_tag=null`（0 过门），按授权**自动转入 B-算法**（Active/Lost 竞争池隔离与有界确认机制重构）：新开关在 `benchmark/mot_v2_proto/consensus_tracker.py` 中默认 `"inherit"` / `False` 逐位保持历史（`np.array_equal` 单测 + 锚点 txt SHA-256 验证），先写清数学/行为契约与单测并跑全套件全绿，再写全新的 `open('x')` 双 dev 预注册（同样严格的双域硬门，禁止放宽）验证。B-算法若仍 0 过门，**不再自动追加 dev 网格**，向用户如实汇报并交由用户决定下一步；即使 B-算法过门，也只获得候选冻结资格，跑盲测仍须另写独立盲测预注册并征得用户明确同意。

---

## 9. 第五轮：B-算法关联结构重构——Active/Lost 池隔离 × 有界窗口确认 × 新生低分补配（1.4.0）

> 本节字段数学/行为契约与设计文档 0.6.0 §14.2 完全一致，此处给出预注册执行与双 dev 硬门实测的完整档案；两文档共同构成该机制的事实来源。

### 9.1 目标与机制假设（针对 §7/§8 已证伪根因）

- **H-B1（池隔离保护 Active）**：把 `mature` 按 `misses==0`（Active）与 `misses>0`（Lost）拆成两个先后池，Lost 不与 Active 在同一张互最近邻矩阵里争 `argmin`，同时 Lost 池保留剩余高+低双通道找回（`active_first`）；进一步在 Lost 池单独放开低分 ReID（`active_first_low_app`）看能否在不干扰 Active 的前提下找回丢失身份。
- **H-B2（有界窗口累计确认）**：用 `confirm_mode="windowed"`（`tentative_max_misses=1`、`tentative_window=4` 写死）替代 `strict_new_removal=True` 的首 miss 即删，允许非连续累计命中确认，同时严格避免 `strict_new_removal=False` 的无 `track_buffer` 过期鬼影滞留。
- **H-B3（新生轨独立低分补配）**：`tentative_low_match=True` 让 `new_pool` 先配剩余高分（T1）再配剩余低分（T2，`penalty_low` 生效），解除新生轨只能配高分导致的低分帧确认失败。

### 9.2 预注册、固定先验、pin 与完整性铁证

- **预注册文件**：`G:\基准测试\_mot_v2_runs\specs\dual_dev_b_algo_struct_prereg.json`（`open('x')` 排他创建，创建时刻运行目录不存在），UTC `2026-12-25T04:03:27Z`，SHA-256 `9C1F3851CB204E327AD75F2D8CF6A7AEF8A19A86D0347BC4111DA4F71C9D42FF`。
- **运行目录**：`G:\基准测试\_mot_v2_runs\dual_dev_b_algo_struct\`（运行脚本位于独立脚本目录 `G:\基准测试\_mot_v2_runs\b_algo_struct_grid_scripts\run_dual_dev_b_algo.py`，SHA-256 已 pin 入预注册；脚本核验运行目录不存在后 `mkdir(exist_ok=False)` 排他创建，顶层文件全部 `open('x')` 拒绝覆盖）。全程**退出码 `0`**，总耗时 **222.9s**（715 个独立序列任务跟踪 138.2s + 两池 TrackEval）。
- **代码与测试 pin**：`consensus_tracker.py` SHA-256 `CB41625500843AE327A47670A4B1E58B0637C6C0573CF03433348CC031F498BC`；`tests/test_mot_v2_struct_isolation.py` SHA-256 `1DC7CA5AA464B766F0DE1CCD7AF8983E21DC41B674E8B4F4B2A901DF75C4CB1C`；`kalman.py`（`A55A3BAC...88716B`）等其余文件哈希见预注册。预注册前全套件 **2259 passed, 2 skipped**（61.33s），另有 200 组随机 legacy 配置 **12,000 帧**跨模块对拍零位差，以及 12 格合成场景两两非退化单测锁定。
- **四束历史参照逐字节核验（先于排名）**：`cm_qfix_z1` 对（首轮 `cm_qfix_z1` + `q1r030_s00_z1`）与（选项 A `mp_l2_s1`）两束、`p0_c0_t0` 对（选项 A `mp_l3_s1`）与（第三轮 `off_l3_w00`）两束，合计 **220 次 txt SHA-256 比对全部一致**，8 组指标字典精确相等（`max_abs_diff=0.0`），`integrity_report.json` 记录 `passed=true`。
- **盲测保护核验**：运行前后盲测缓存 41 文件哈希、封存清单哈希（`12DBC12A...50A14`）与密封 GT zip 容器哈希（`A214D172...96A`）完全一致；脚本只哈希 zip 容器、不打开 zip、不读 GT seal_manifest 条目；明文盲测输入 `gt.txt` 与 `gt/` 目录均为 0。主会话在运行结束后另用原生 PowerShell `Get-FileHash` 独立复核一致。`blind_tracking_executed=False`、`blind_trackeval_executed=False`、`blind_gt_read=False`。

### 9.3 固定网格与跨域晋升硬门（不放宽、不换底参）

- 公共底参 `cm_qfix_z1` 17 键不动，固定 `low_conf_mode="mixed_penalty"`、`second_iou_min=0.5`、`no_app_on_low=True`、`low_app_fusion_mode="inherit"`、`w_angle=0.0`。
- **硬门锚点 `anchor_tag = "cm_qfix_z1"`**（`min_track_len=2`，所有新开关保持默认；不参选）。12 个候选统一固定 **`min_track_len=3`**，交叉：
  - `mature_pool_mode`：`p0`=`"inherit"`、`p1`=`"active_first"`、`p2`=`"active_first_low_app"`（3 水平）；
  - `confirm_mode`：`c0`=`"inherit"`、`c1`=`"windowed"`（`tentative_max_misses=1, tentative_window=4` 固定不扫）；
  - `tentative_low_match`：`t0`=`False`、`t1`=`True`。
- **8 条跨域晋升硬门**（全部相对 `cm_qfix_z1` 锚点，比较用 `round(diff, 12)`）：`d1` D 等权 HOTA 增益 `>= +0.30`；`d2` D ≥4/5 折均值 HOTA 严格胜锚点；`d3` D COMBINED IDSW 严格小于锚点；`d4` D Frag `<=` 锚点；`d5` D COMBINED HOTA/AssA/IDF1 均 `>=` 锚点；`m1` M 五条件 mean HOTA `>=` 锚点；`m2` M 五条件总 IDSW `<=` 锚点；`m3` M min A2 HOTA `>=` 锚点。
- 机选：全过非锚点按 `(-round(d_mean_seq_HOTA_gain, 12), int(d_IDSW), int(m_total_IDSW), tag)` 取第一；0 个过门写 JSON `null`。

### 9.4 实测结果

**全部 13 配置双域结果（按 D 等权 HOTA 降序）**：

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

**各候选相对 `tt_mot_fixed` 的 D 池差距（描述性）**：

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

**三因子描述性主效应均值（仅在 12 个 `min_track_len=3` 候选内平均，不参与门控）**：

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

### 9.5 正式判定与机制结论（如实归档，防后续误用）

- **正式预注册判定**：**0 / 12** 非锚点通过，**`"selected_tag": null`**，`blind_worthy_count=0`；`selection.json` 路由码 `STOP_NO_AUTO_MORE_DEV_GRID_REPORT_TO_USER`。20 条 `blind_reserved` 继续 100% 零暴露，P3 不触发。
- **三个新机制方向的净结论（全部未获支持）**：
  1. **纯 Active/Lost 分池（`p1` = `active_first`）跨域伤 HOTA 与 AssA**：在 `no_app_on_low=True` 下低分关联无 ReID，Active 先配全部高+低分反而按几何抢走了部分本应属于重现身 Lost 轨的检测，使 Lost 饥饿——M mean HOTA 从 `p0` 均值 `52.9363` 掉到 `52.6346`（−0.30），M minA2 从 `51.565` 掉到 `51.116`，D 等权 HOTA 与 AssA 同降。这与 TrackTrack 官方保持 `Tracked ∪ Lost` 同池并用全列 `cos_dist` 的结构事实相互印证。
  2. **Lost 池低分开外观（`p2` = `active_first_low_app`）涨 D IDF1/等权 HOTA 但推高 IDSW/Frag 且 M 掉点**：`p2_c1_t0` D IDF1 `47.906`（对 `tt_mot_fixed` IDF1 差距缩到 −1.087）、D 等权 HOTA +0.368（过 `d1`），但 D IDSW `1556`（>1520）、D Frag `3369`（>3142）、折胜 2/5、M mean HOTA −0.381、M minA2 −0.766。说明在现有 `_ProtoBank` 快 EMA（学习率 ~0.18/帧）与时间衰减相似度下，放开 Lost 低分外观提高了低分“敢配率”而非足够纯的身份找回。
  3. **有界窗口确认（`c1`）主效应≈0 且 M IDSW 微升（781.8→808.2），新生低分补配（`t1`）明确推高双域 IDSW（D +54.5、M +106）**：结合选项 A 的 `strict_new_removal=False` 无界滞留同样推升 IDSW，五轮证据一致表明**严格的新生轨出生确认与高分门槛是资产而非包袱**，放松确认只会引入更多低纯度确认轨。

### 9.6 维护指南与停止线（防 dev 过拟合硬纪律）

- **代码默认值**：`mature_pool_mode="inherit"`、`confirm_mode="inherit"`、`tentative_low_match=False`、`no_app_on_low_override=None` 必须保持默认；它们与 `min_only`/`gated_min` 一样**只作对照复现存档，严禁作为默认或未经新预注册拿去跑盲测/已暴露集**。
- **自动迭代停止线**：用户的 `先 A，若 0 过门自动转 B-算法` 授权链已在 B-算法 `0/12` 处终止。从现在起，**任何人不得在未获得用户新明确指令前追加 dev 网格、扫描 `tentative_window`/`tentative_max_misses`、更换底参重跑或放宽硬门**，也不得拿上述任何未过门配置去触碰 `blind_reserved` 20 条、`half_val`、MOT20 train 或旧 DanceTrack `val`。
- **交由用户拍板的后续方向（互不混淆口径）**：
  1. **继续赛道 A（纯在线同输入算法研究），但需换底层机制假设**：五轮证据指向低分列长期关闭外观（`no_app_on_low=True`）使低分匹配退化为几何、而现有 `_ProtoBank` 快 EMA 原型相似度纯度不足。若继续算法攻关，应另立全新机制契约（例如统一高低分身份外观代价 + 慢 EMA 外观记忆/相似度重构、单池多线索代价结构 clean-room 重构），默认关闭逐位等价并写新 `open('x')` 双 dev 预注册；同时清醒认识继续在同一 dev 池迭代的选参偏差。
  2. **转向赛道 B（系统级完全体冲榜）**：另立“系统完全体”协议（检测器权重与训练、分辨率与置信阈值、TrackTrack `dets_95` 候选池来源、ReID 训练来源、离线 AFLink / `gb_interpolation` 后处理），目标 CodaBench `14885`（DanceTrack）/ `10050`（MOT20），与 tracker-only 严格分开报告；任何上传必须事先获用户明确授权并遵守竞赛额度/间隔规则，绝不拿返回分数回头调参。

# 赛道 B 系统级 SOTA 冲榜协议与官方渠道契约（MOT17 / MOT20 / DanceTrack）

> **版本**：1.1.17（2026-12-27）
> **范围**：赛道 B（系统级完全体冲榜）的目标与口径分离契约、官方 test 渠道与两档目标水位、训练与下载/上传纪律；§6 首轮模块与 B2 初筛、§8 方案甲下载物化与 S1 SAM2 沙箱、§9 S2 `io_workers` 与训练前契约，以及 §10 工程推进记录（S2 MOT17 `last.pt` 完成与 DanceTrack 启动前 `str==Path` 事故及不可变 manifest v2 替代；S3 零验证 `last.pt` 检测训练模块、三域 YOLO 训练数据集与资源预算链式预注册；S4 `SystemMotTracker` 默认关闭 `mask_mix` 接入与改前快照 1,200 次逐位对拍、SAM2 动态移除/重生因果 smoke、当前 PyTorch 未编 FlashAttention 导致必须开 BF16 autocast 的实测结论、YOLO26 `end2end` 与 NMS 原地改写坑）；全部 clean-room，`ai/`、`rust/`、golden 零改动。
> **状态**：开发中（分支 `codex/mot-v2-tracker`，未合入 main；标准全套件 `venv\Scripts\python.exe -m pytest tests/` 实测 **2303 passed, 2 skipped**；P3 产品落地**仍未触发**，20 条 `blind_reserved` 连图像也 100% 封存未动，未做任何官方上传。三个域（MOT17、DanceTrack、MOT20）的 ReID `last.pt` 均已完成固定 30 轮训练，**18 份 2048 维重嵌入缓存**全部生成并校验（S2 12 份 + S2b MOT20 6 份，§10.9）；S3 三域 `yolo26l` 检测器微调链 v2 先后经历两次外部中断：① 12-25 17:36:58 开始菜单关机（第 1 轮 ~4 分钟处，0 checkpoint，见 §10.10）；② 恢复后 12-25 22:19:29 **Windows 主机提交内存（commit）上限耗尽**导致 OpenCV `cv2.imdecode` 分配失败（第 2 轮第 522 步，仅完成第 1 轮且零验证指标，见 §10.11）。第二次中断残留已隔离归档，经用户批准将页面文件固定为 `C: 8 GB + F: 32 GB`（内置 NVMe，总 commit 上限由 ~40.62 GB 提至 ~72 GB，**不改任何预注册训练超参**），重启生效后将用原恢复链逐字节复用原链 v2 预注册与原 MOT17 manifest 重启三域训练，并原样重启 Post-S3 总队列。）

---

## 1. 目标与背景（为什么）

### 1.1 最终目标与路线转向依据

用户的最终目标是：**让 VisionBata 的跟踪方法在主流 MOT 测试集官方榜单上取得史无前例的 SOTA 成绩，并据此撰写 SOTA 刷榜论文**。这要求产出**官方服务器评测的 test 分数与 CodaBench 官方提交 ID**，而不只是本地 dev 分数。

2026-12-25 用户在停住点拍板“没问题，就按你的推荐来”，批准转向**赛道 B（系统级路线）**，同时保留我们自己的算法核心创新，采用三层组合打法：

1. **强系统底座（提 DetA / MOTA）**：在公开训练集（及明确声明的公开辅助训练数据）上训练/微调强检测器与强 ReID，提供高召回候选池 `dets` 与 `dets_95`；
2. **自研在线跟踪核心创新（提 AssA / IDF1，作为论文算法贡献）**：clean-room 实现多线索融合（统一高低分身份外观、慢 EMA 外观记忆、运动/方向/尺度、以及拟验证的因果 SAM2 掩码传播记忆）的在线关联内核；
3. **标准离线后处理与双口径消融（冲榜面最高分 + 证明算法本身有效）**：clean-room 实现离线轨迹段连接与轨迹插值，论文同时给出“纯在线（无离线连接/插值）”与“完整系统（含离线后处理）”的结果分解与消融表。

转向的直接实证理由：
- 纯在线同输入 **赛道 A（tracker-only）** 已做了 5 轮 dev 预注册实验（首轮固定面板、2⁴ 因子、低分非对称外观融合、选项 A 结构开关、B-算法关联结构），**全部未过各自预注册晋升门**（首轮 `blind_candidate=null`，后四轮 `selected_tag=null`，过门数依次 0/15、0/15、0/7、0/12）；我们的原型在同输入下仍落后正确配置 `tt_mot_fixed`（D `train_dev` HOTA 47.018 vs `tt_mot_fixed` 48.792，最好未过门格也未超过它）。继续在本地开关网格上追加，既不能直接产出官方 test 榜成绩，又有严重 dev 过拟合风险。
- TrackTrack CVPR 2025 官方论文中的分数本身就包含强检测/ ReID 训练与离线后处理（源码 `run.py` 核实：Dance 分支调外部 **AFLink** 神经轨迹段连接，MOT 分支调 `gbi.py` **Gradient Boosting Interpolation + 线性插值**，且 `run.py` 在 MOT 下做 `w/h > 1.6` 宽高比过滤，`min_box_area` 默认 100，输出 10 列）。所谓“TrackTrack 66.5 DanceTrack 很强”也只是**其自身表格收录的传统框跟踪子集**里的第一，并非全榜已发表 SOTA。

### 1.2 文献 SOTA 基线勘误（2026-12-25 实证，纠正此前“DanceTrack 已发表 66.5–67.2”的说法）

我们从官方论文原文（arXiv HTML / CVF / 官方存档 CSV）核实，**各测试集“已发表 SOTA 线”**如下，绝不能混用某一篇论文的子集对比表当全领域最高纪录：

- **DanceTrack 官方 test 已发表最高 HOTA 为 `75.8`**（**SAM2MOT，AAAI 2026**，arXiv `2504.04519`，DOI `10.1609/aaai.v40i7.37455`），而**非** 66.5–67.2：
  - SAM2MOT 官方 Table 1（已抓取 HTML 表格原文核对）在 DanceTrack test 上的数据：
    - `SAM2MOT (Grounding-DINO-L, no fine-tuning)`：**HOTA 75.8 / MOTA 88.5 / IDF1 83.9 / AssA 72.2 / DetA 79.7**；
    - `SAM2MOT (Co-DINO-L, no fine-tuning)`：HOTA 75.5 / MOTA 89.2 / IDF1 83.4 / AssA 71.3 / DetA 80.3；
    - `MOTIP`（CVPR 2025）：**HOTA 73.7** / MOTA 92.7 / IDF1 79.4 / AssA 65.9 / DetA 82.6（注意：此前某二手博客写 MOTIP 69.6 有误，以 SAM2MOT 官方 Table 1 的 73.7 为准）；
    - `ColTrack`（ICCV 2023）72.6，`MOTRv2` 69.9，`AED`（TIP 2025）66.6，`Hybrid-SORT` 65.7，TrackTrack（CVPR 2025 README 表）66.5（AssA 52.9）。
  - **关键机制启示（SAM2MOT Table 1 & 消融 Table 3）**：SAM2MOT 的 **DetA（79.7）比 MOTIP（82.6）还低 2.9**，但 **AssA 高达 72.2**（比 MOTIP 高 +6.3，比 TrackTrack 的 52.9 高约 +19.3）——**优势来自 SAM2 分割掩码传播记忆（遮挡/形变/相似外观下维持轨迹与外观一致性），而不是更强的框检测**。同时官方预训练权重（SAM2.1）为 **Apache-2.0 许可**且体积小（Small 184.4 MB / Base+ 323.6 MB），在我们的 16 GB 笔记本 GPU 上完全可跑。
- **MOT17 官方 test**：官方存档（2026-04-16，`MOT17_results.csv` `OVERALL`）私有检测最高为 **SPAM `67.544` HOTA**（IDF1 84.618），RTAT `67.239`，TrackTrack `67.131`（论文表 67.1）；公开检测最高为 **FastTracker `66.442`**（存档完整 CSV 已落盘哈希核验）。
- **MOT20 官方 test**：官方存档 `MOT20_results.csv` `OVERALL` 最高为 **TIFTrack `67.469` HOTA**（IDF1 83.883），BTPP `66.385`，TrackTrack `65.679`（论文表 65.7）。
- 文献调研边界声明：以上“已发表线”已核对官方存档 CSV 与 SAM2MOT arXiv 原文、TrackTrack README 官方图；**论文正式投稿前仍须做一轮完整的 2025–2026 文献复核**（CVPR/ICCV/NeurIPS/AAAI/TPAMI 等），确保主表覆盖所有最新已发表方法，不得拿过期榜首宣称 SOTA。

### 1.3 CodaBench 公开页“榜面第一”与“论文已发表 SOTA 第一”必须分开设定目标

CodaBench 公开页混合了在线/离线、不同检测器、不同训练数据与未发表论文的提交。当前实时公开榜（2026-12-25 原始 API 响应已落盘哈希）与已发表线的差距很大：

- **DanceTrack `14885` 公开页第 1 为 `90.50` HOTA**（`atomscott`，DetA 91.1 / **AssA 90.0** / MOTA 96.4 / IDF1 96.4），第 2 名 `89.40`（AssA 87.9），第 3 名 `84.30`。**`AssA ≈ 90` 相对已发表最高 `AssA 72.2`（SAM2MOT）高出约 18 点**，属于异常高水位；严肃论文的方法无法复现这种水位，**严禁把 90.50 定为合法对标目标，严禁为了追它去刷服务器或碰任何 test GT**。DanceTrack 上我们的目标定为：**官方 test 分数超越已发表最高纪录（`75.8` HOTA）并拿到官方 CodaBench 提交 ID**；CodaBench 网页排名如实报告。
- **MOT20 `10050` 公开页前 3 为 `71.75` / `71.65` / `70.51` HOTA，第 4 名骤降到 `67.49`**（已发表存档第 1 为 `67.469`）。第 1 名指标组合为 HOTA 71.75 / MOTA 81.54 / IDF1 87.96 / AssA 75.50 / DetA 68.31，**指标内部比例自洽**（属于强检测 + 强关联的合理系统级表现区间）。因此 MOT20 同时存在两个清晰目标：
  - **Tier-1（论文 SOTA 线）**：超过 `67.47`（官方存档已发表最高），冲刺公开页前 3；
  - **Tier-2（双料绝对第一）**：超过当前公开页第 1（抓榜快照 `71.75`，正式提交前重新只读抓取当时最新公开榜首作参照，**绝不因看他人分数改本地训练参数**）——实现“CodaBench 公开页第 1 + 已发表 SOTA 第 1”双料第一。
- **MOT17 `10049`** 同理：已发表存档第 1 `67.544`（Tier-1），当前公开页第 1 `71.09`（Tier-2，指标 HOTA 71.09 / MOTA 83.16 / IDF1 84.94 / AssA 72.84 / DetA 69.65 亦自洽）。

---

## 2. 架构与阶段路线（是什么）

### 2.1 系统三层架构（全部 clean-room，外部依赖隔离在仓库外）

| 层 | 组件与职责 | 实现与存放契约 | 对榜单/论文的作用 |
|---|---|---|---|
| L1 强特征底座 | 检测框主池 `dets`（NMS IoU 0.80 或经 dev 冻结的 NMS）与高召回候选池 `dets_95`（同一次前向的 NMS 0.95 池，推导差集 `dets_del = dets_95 \setminus dets`）；GMC 相机运动补偿；强 ReID 特征向量（目标域 train tracklet 训练的 ReID 网络，提取后离线缓存） | 检测/ReID 权重与原始图像、`detections.npz`/`reid.npz`/掩码缓存一律放 `G:\基准测试\` 或 `H:\`，不进 git。检测器/ReID 训练用 `venv` 现有 `ultralytics==8.4.148` 与 `torchvision`（不升级任何包）；SAM2 外部重型推理放 **G: 盘独立 Python 环境**以子进程运行，仓库内代码只消费其落盘的 `.npz`/`.pt` 特征缓存（顶层无 `transformers` 等外部重型 import，`assert_import_clean` 单测锁定） | 提供高 DetA 与高身份区分度输入，是冲 70+ HOTA 的地基 |
| L2 自研在线跟踪核心（新模块） | clean-room 在线关联与生命周期内核（新建 `benchmark/mot_v2_proto/system_tracker.py`，与旧 `consensus_tracker.py` 完全解耦，不动旧类行为）：统一高/低分外观参与、慢 EMA 轨迹外观记忆、HMIoU/方向×置信等多线索代价、可选 `dets_del` 候选池罚项、可选因果 SAM2 传播掩码线索（掩码框 IoU / 掩码包含度 / 有界遮挡桥接） | 纯 Python 类 `SystemMotTracker`（配置 dataclass `SystemMotConfig`），只依赖 `numpy`/`scipy` 与 `benchmark.mot_v2_types`；配套纯合成单测 `tests/test_mot_v2_system_tracker.py`；所有新机制在消融开关关闭时有明确的退化行为 | **论文方法章节主角**；在允许 dev 上与 TrackTrack / BoT-SORT 同输入对比验证在线机制本身的 AssA/IDF1/HOTA 增益 |
| L3 离线后处理（可选，分开报告） | clean-room 离线轨迹段全局/二分图连接（运动 + ReID 亲和度）与断档插值（如 `scipy.signal.savgol_filter` 或线性/样条插值，**不依赖未安装的 sklearn 梯度提升**） | 独立函数/CLI 脚本，输入为在线跟踪 txt 与轨迹外观缓存，输出 `_post/` 目录；与在线输出**分开评测、分开报告** | 冲击榜面最高分；消融表给出 `纯在线 → +离线连接 → +插值` 逐步增益 |

### 2.2 阶段路线（B0 → B4）

| 阶段 | 目标 | 进入 / 退出门 | 是否触碰官方 test 或盲测 |
|---|---|---|---|
| **B0（本阶段已完成只读部分）** | 核实三大官方渠道与配额/审核状态、存档与实时榜面水位、已发表 SOTA 文献线（含勘误）、本机硬件/权重/数据盘点、下载体积与许可核验 | 落盘 B0 快照 JSON（不可覆盖）+ 本协议文档并同步基准/BIBLE/handoff，全套件全绿后提交 git | 否（只读公开网页/API/本地目录；未下载数据集或权重） |
| **B1（特征底座准备）** | 物化本地已有 test 图像（DanceTrack test 从本地 tar 只抽 `test/img1` 与 `seqinfo.ini`；MOT17 test 已在本地核验 5,919 帧完整），按 Q4 审批结果下载 MOT20 test 图像、可选 SAM2 权重/环境、可选更大 YOLO 权重；按固定 epoch SGD 训练 ReID（`last.pt`）与目标域检测器（`last.pt`） | 每个训练任务先写固定超参与数据清单 manifest（`open('x')`），权重 SHA-256 落盘；只使用 `last.pt`；训练完成后在允许 dev 缓存上生成特征缓存并核验完整性 | 不使用任何 test GT（test GT 本就私有）；不动 `blind_reserved` 任何字节与图像 |
| **B2（在线核心机制迭代）** | 开发 `system_tracker.py` 与 SAM2 因果记忆线索模块，先单测与全套件全绿，再写 `open('x')` 双 dev 预注册验证（池 D = `train_dev`、池 M = `half_dev` 五条件），与 `tt_mot_fixed` / `tt_mot` 及同输入基线比较 | 只在允许 dev 上按预注册选参；不过门不进入下一套大规模网格（换底层机制须用户知情，禁对 dev 无限过拟合） | 否（只用允许 dev 缓存与明文 dev GT） |
| **B3（系统完全体冻结）** | 冻结 L1 权重 SHA-256 + L2 在线参数 + 可选 L3 离线后处理参数，生成官方 test 推理 txt 与候选 zip | 写“冻结配置说明”（pin 权重/代码 SHA-256 与全部超参），先在本地 dev 完整跑通同流水线证明指标稳定；打包器自检 zip 结构 100% 通过 | 本地只对 test 图像做模型前向推理，本地无 test GT、不做任何 test 评分 |
| **B4（官方里程碑验收上传）** | 向 CodaBench 官方 test 提交冻结里程碑，获取官方 HOTA/DetA/AssA/MOTA/IDF1 与提交 ID | **每次上传前必须单独取得用户对该次提交的明确同意**（提交预注册 pin 包 SHA-256、配置与训练数据声明）；分数返回只作验收记录落盘与公开报告，**绝不据此回头调参重刷** | 是（仅在此阶段、仅经用户逐次明确授权后由专门脚本/用户操作上传） |

---

## 3. 契约（硬约束与数值契约）

### 3.1 口径分离契约（禁止混谈“全球第一”）

1. **赛道 A（纯在线同输入 tracker-only）**：沿用此前协议定义，任何本地 tracker-only 分数不得直接与官方 leaderboard 比名次。本协议主线已切换至赛道 B，赛道 A 的 5 轮负结果作为历史与消融对照保留。
2. **赛道 B（系统级官方 test）**：必须同时报告并注明：
   - **推理模式**：`online_only`（在线跟踪，含在线 SAM2 因果记忆与 CMC，无离线连接、无离线插值）或 `full_system`（含离线轨迹段连接与/或插值）——在论文表格中用清晰脚注区分（对标文献的 online/offline 惯例）；
   - **训练数据声明**：目标数据集 train、是否使用额外公开数据集（如 CrowdHuman 若未来审批下载）、是否使用预训练权重（YOLO26 ImageNet/COCO 预训练、SAM2 零微调权重、torchvision ImageNet 骨干）——**全部如实声明**，保证与外部方法对比的公平性说明；
   - **检测器归属**：私有检测（自训练/自推理 detector）与官方 public det 分开，不混谈 public-detection 排名；
   - **官方验证锚点**：每个上报的官方 test 数字必须附 **CodaBench competition id、submission id、上传 zip SHA-256、时间戳、以及返回指标原始 JSON 文件 SHA-256**，并区分主榜 HOTA（排名指标）与次要指标。

### 3.2 官方 test 渠道、配额与账号审核契约表（2026-12-25 原始 API 与官方页面核验）

| 项 | MOT17 | MOT20 | DanceTrack |
|---|---|---|---|
| 现行官方入口（已由旧官网静态存档页/官方 README 核实） | [CodaBench 10049](https://www.codabench.org/competitions/10049/)（`https://motchallenge.net/data/MOT17/` 明文链接） | [CodaBench 10050](https://www.codabench.org/competitions/10050/)（`https://motchallenge.net/data/MOT20/` 明文链接） | [CodaBench 14885](https://www.codabench.org/competitions/14885/)（官方 GitHub README `(03/2026)` 链接） |
| 当前阶段 | phase `16382` `Testing Phase` `status="Current"`，`end=null` | phase `16383` `Testing Phase` `status="Current"`，`end=null` | phase `24635` `Test Phase` `status="Current"`，`end=2039-12-31` |
| 每日 / 累计额度（API 字段 + 页面文字） | `max_submissions_per_day=1`、`max_submissions_per_person=0`（0 表示无总次数字段上限，但页面明文 **24 小时才能再次提交**） | `max_submissions_per_day=1`、`max_submissions_per_person=0`（页面同样明文 **24 小时间隔**） | `max_submissions_per_day=3`、`max_submissions_per_person=100` |
| 主榜排序 | `leaderboard_id=11056`，`HOTA` 降序（次列 MOTA/IDF1/MT/ML 等） | `leaderboard_id=11057`，`HOTA` 降序 | `leaderboard_id=16395`，`HOTA` 降序 |
| **账号注册审核（关键行政门槛）** | **`registration_auto_approve=False`**（需组织者 `motchallenge` 人工审核批准） | **`registration_auto_approve=False`**（需人工审核批准） | `registration_auto_approve=True`（账号注册参赛即时自动通过） |
| 输出隐藏与 starting kit 获取 | `hide_output=True`；`make_programs_available=False`，匿名访问 `public_data` 返回 `403`——**须用户本人登录 CodaBench 账号并在通过后下载 starting kit 核对评测规则** | `hide_output=True`；匿名访问受限（同左） | `hide_output=False`；仍需按竞赛页/starting kit 核对根目录平铺要求 |
| 当前公开榜水位（2026-12-25 抓取，会随他人提交变动） | 331 条公开成绩；第 1 名 `bestmodel`（id `961724`）**71.09 HOTA**（第 2 `70.06`、第 3 `69.43`） | 198 条公开成绩；第 1 名 `bestmodel`（id `1014841`）**71.75 HOTA**（第 2 `71.65`、第 3 `70.51`、第 4 `67.49`） | 176 条公开成绩；第 1 名 `atomscott`（id `1079760`）**90.50 HOTA**（异常 AssA 90.0，不作目标） |

**官方反调参条款原文（直接摘录自 `10049`/`10050` 的 `Participation` 页面，已存 `codabench_pages_text.json`）**：
> “We strongly encourage all participants to use only the sequences from the training set for finding parameters and report results on the provided detections to enable a meaningful comparison of tracking methods.”
> “The evaluation server is not to be used for training. To discourage this, you will have to wait 24 hours before you can re-submit your results. **If you want to present results of your method with various settings (e.g. different features, inference method, etc.), please use the training set for this purpose and submit only one result to the test server!**”

由此推出本项目比官方更严的执行铁律：**只允许把在本地 dev 上按预注册规则选完并冻结的一个里程碑配置传上官方 test 验收；严禁把多个参数变体都传上去挑最高 test 分数。**

### 3.3 训练数据、checkpoint 与本地验证池契约（用户 4 点授权的精确落实）

| 数据 / 资产 | 允许用途 | 严格禁止 |
|---|---|---|
| **20 条 `blind_reserved` 盲测序列**（图像目录 `DanceTrack\train_blind_input`、密封 GT zip、41 个盲测缓存文件） | **完全封存，零接触**（用户 Q3 明确批准按最保守方案） | **禁止**用其图像训练检测器/ReID（训练也不碰！）、禁止跟踪/TrackEval、禁止解压或读取密封 GT、禁止写入任何 `gt`/`gt.txt`、禁止覆盖其缓存。未来若要启用它做一次性盲测，必须另行获得用户明确同意并写全新 `open('x')` 盲测预注册 |
| **已暴露 train GT**（`MOT17\train` 全序列 GT、`MOT20\train` 4 序列 GT，及 DanceTrack `train_dev` GT） | **仅允许**在固定超参、固定训练轮次的 SGD 训练循环里做网络权重学习（用户 Q2 批准） | **严禁**用这些序列上的跟踪评测指标（HOTA/IDF1/IDSW 等）来选 epoch、选 checkpoint、调学习率/增强/训练超参；**一律使用固定最后一轮 `last.pt`（或预注册事先指定的固定 epoch 快照），严禁使用 `best.pt`**（包括历史 `_finetune` 里的旧 `best.pt`） |
| **允许调参 / 选模型的本地 dev 池** | ① DanceTrack `train_dev`（20 条明文 GT，固定 5 折 CV）；② MOT17 `half_dev`（7 序列前半段五条件缓存 + `gt_half_dev`）；③ 若需外部公开多帧验证集，必须先在本协议补登名称/来源/许可/哈希后使用 | **严禁**在 MOT20 train（`full`/`half_dev`）、MOT17 `half_val`、旧 DanceTrack `val` 上做参数调优、网格搜索、早停选模或“试跑看看”；它们连一次性确认试验也不再跑 |
| **MOT17 / MOT20 / DanceTrack 官方 test 图像（无 GT）** | 在 B3/B4 阶段对**已冻结**的系统做前向推理生成提交 txt；下载的 test 图像只放 G:/H: 盘专用目录 | 本地无 test GT，不得尝试获取/推测 test GT；不得拿官方返回的 test 分数反过来调本地超参或挑权重 |

补充一条与官方 train 推荐语的关系说明：MOT17/MOT20 `Participation` 页面“鼓励用 train 序列找参数”，但本项目因 MOT20 train 与 MOT17 `half_val` 历史上已暴露过一次跟踪分数，为严格贯彻用户“已暴露集不再用于调参/试跑”的指令，选择**只在未暴露给当前系统选参的允许 dev（`train_dev`、`half_dev` 或新登记外部公开验证集）上选参**，这比官方底线更保守、更干净。

### 3.4 官方服务器上传契约（逐次预注册 + 逐次用户明确授权）

1. **上传前必须满足**：账号已通过该竞赛审核（`10049`/`10050` 人工审核由用户本人账号完成）、已核对 starting kit 打包规则、写独立的上传预注册 JSON（`open('x')` 到 `G:\基准测试\_mot_v2_runs\specs\track_b_submission_<name>.json`），pin 住：
   - 运行代码 git commit 与文件 SHA-256；L1 检测/ReID/SAM2 权重 SHA-256 与训练 manifest；L2 完整配置字典；L3 离线参数；
   - 本地 dev 选参证据路径与 SHA-256（证明配置在本地 dev 冻结，而非 test 分数挑选）；
   - 生成 zip 的文件路径、字节数与 SHA-256、zip 内成员文件名列表与每行 10 列自检报告；
   - 训练数据来源声明文本（用于官方提交描述/论文）。
2. **用户明确同意门**：把上述摘要（指标在本地 dev 的结果、完整训练声明、zip 文件清单、提交哪个竞赛与哪个 leaderboard）呈给用户，**只有用户明确说“同意提交这一次”后**才执行上传；代理绝不自行 `POST` 到 CodaBench 提交接口，也不绕过验证码/登录。
3. **分数返回后**：立即只读保存 CodaBench 返回的原始分数记录与 submission id 到 G: 证据目录，把该提交标记为“已消耗的 test 评估”。**返回分数绝不进入任何训练脚本、早停函数或选参网格**。若该次未达预期，只能回到本地允许 dev 重新设计下一轮预注册实验，且下一次上传仍须间隔满足官方冷却期并再次经用户明确同意。

### 3.5 Q4 下载预算与环境隔离契约

- **下载审批前置**：任何外部数据集或模型权重（包括 >1 MB 的二进制权重包）下载前，必须向用户列出精确字节数/估算体积、来源 URL 与许可证并获明确同意；本协议列出 B0 已用 HTTP HEAD / HuggingFace API 实测的精确体积清单（见 §5.2），用户批准哪几项就下哪几项，未批准不下。
- **下载与存储位置**：所有外部压缩包、解包图像、训练 checkpoint、外部仓库代码全部放 `G:\`（或用户允许的 `H:\` 专用新子目录），**严禁堆进 `E:\Vision Bata`**；严禁删除或覆盖用户的原始压缩包与未跟踪权重文件（除非用户专门授权清理那 6 个已知垃圾目录）。
- **`E:\Vision Bata\venv` 不可变契约**：固定 Python `3.11.16`、`ultralytics==8.4.148`，**绝不执行 `pip install -U` 或往该 venv 安装 `transformers`/`sklearn` 等新包**。Ultralytics 检测器训练与 `torchvision` ReID 训练直接用该 `venv` 现有包跑（脚本只读调用 `venv`）。SAM2 / `transformers` 等外部重型推理在 **G: 盘独立 venv** 中运行（可用 `--system-site-packages` 或在独立 venv 末尾追加 `venv` site-packages 只读路径的方式复用已装 `torch 2.11.0+cu128`/`cv2`/`numpy`，新包装在 G: 盘独立目录，绝不写入 E: 的 `venv`）。仓库代码顶层不得 import `torch`/`cv2`/`transformers`（跟踪器纯 numpy/scipy 模块遵循 `assert_import_clean` 契约）。

### 3.6 zip 打包与结果文件格式契约（打包器自动校验）

1. **通用行格式**：每行 10 个逗号分隔值 `<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,-1,-1,-1`；`frame` 从 1 开始递增的整数、`id` ≥1 整数；坐标为像素 `xywh` 浮点（写 `%.2f` 或 `round(...,2)` 固定精度），所有值必须有限（`math.isfinite`），宽高 >0。官方 Participation 写明“For submitted results, all lines in the .txt file are considered”，所以输出阶段自己控制精度与过滤（如 `min_box_area`、MOT 宽高比上限在本地 dev 预注册确定），不依赖服务器替我们过滤。
2. **zip 结构**：**所有 `.txt` 直接放在 zip 根目录**（`arcname = "<filename>.txt"`，绝不带 `./` 或子文件夹前缀）；单个 `.zip` 文件。
3. **各竞赛文件名契约**：
   - **MOT20（`10050`）**：官方 Participation 明文列出 `MOT20-01.txt`～`MOT20-08.txt` 共 8 个文件。已核实本地 `MOT20\train` 为 `01,02,03,05`，因此 4 个测试序列 ID 为 **`04, 06, 07, 08`**（测试图像序列目录在官方包中不带后缀即 `MOT20-04` 等）。对非测试的 4 个序列编号文件如何放置（空文件占位 vs TrackTrack `gen_test_file.py` 的 `mot20_dummy` 行为），在首次上传前用用户账号下载的 starting kit 或其评测代码/既有提交说明核对后写死在打包器中（不做猜测上传）。
   - **MOT17（`10049`）**：7 个测试序列号 `01, 03, 06, 07, 08, 12, 14`。私有方法通常对 7 个 `-FRCNN` 图像目录推理一次（`img1` 三变体相同，已核实帧数一致），TrackTrack 的 `gen_test_file.py` 将其输出写为 `MOT17-XX-FRCNN.txt` 再复制成 `DPM`/`SDP` 同名文件并加 `dummy` 文件，而 Participation 页面示例列了 42 个 `01..14` 文件。**两者对非测试序列/后缀的处理必须在拿到用户账号下载的 starting kit 后核对精确 seqmap 再定案**（打包器参数化支持输出精确 seqmap 子集或官方示例全集，自检成员名集合与预注册 pin 的集合完全相等）。
   - **DanceTrack（`14885`）**：35 个测试序列文件名形如 `dancetrack0003.txt`（具体 35 个序列 ID 在本地物化 `test_input` 时从 tar 内 `test/` 目录名只读枚举并 pin 入清单，不读 GT）。页面文字 `Important` 明确要求“zip 根目录直接放 `.txt`（不放子文件夹）”，故默认按**根目录平铺**打包，并在首次上传前对照 starting kit 确认。

---

## 4. 实测与调研基线快照（B0 只读核验结果）

### 4.1 官方存档已发表 Top 数据（2026-04-16 存档 CSV，`OVERALL` 行，0~100）

**MOT17（私有检测前 5）**：

| 排名 | 方法 | HOTA | IDF1 | MOTA | AssA | DetA |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SPAM | **67.544** | 84.618 | 80.690 | 70.001 | 65.420 |
| 2 | RTAT | 67.239 | 84.676 | 80.357 | 69.709 | 65.091 |
| 3 | TrackTrack | 67.131 | 83.119 | 81.768 | 68.187 | 66.390 |
| 4 | TIFTrack | 67.103 | 83.509 | 81.973 | 68.475 | 66.041 |
| 5 | MHO | 67.098 | 83.704 | 82.653 | 67.772 | 66.728 |

公开检测存档最高：`FastTracker` **66.442 HOTA**（IDF1 81.969、AssA 66.889），`FLWM` 64.858。

**MOT20（私有检测前 5）**：

| 排名 | 方法 | HOTA | IDF1 | MOTA | AssA | DetA |
|---:|---|---:|---:|---:|---:|---:|
| 1 | TIFTrack | **67.469** | 83.883 | 78.741 | 70.428 | 64.805 |
| 2 | BTPP | 66.385 | 82.008 | 77.688 | 68.689 | 64.347 |
| 3 | RTAT | 66.225 | 82.527 | 78.419 | 68.173 | 64.523 |
| 4 | BoostTrack | 66.189 | 81.504 | 77.245 | 68.569 | 64.083 |
| 5 | MHO | 65.898 | 81.763 | 77.509 | 67.978 | 64.044 |

（TrackTrack 在存档 MOT20 为 `65.679` HOTA，论文表 `65.7`。）

### 4.2 DanceTrack 官方 test 已发表代表方法对比（取自 SAM2MOT 官方论文 Table 1，已抓 HTML 原文核对）

| 方法 | 发表 | HOTA | MOTA | IDF1 | AssA | DetA | 范式要点 |
|---|---|---:|---:|---:|---:|---:|---|
| **SAM2MOT (Grounding-DINO-L)** | AAAI 2026 | **75.8** | 88.5 | **83.9** | **72.2** | 79.7 | SAM2 掩码传播记忆 + 零微调开放词汇检测器 |
| **SAM2MOT (Co-DINO-L)** | AAAI 2026 | **75.5** | 89.2 | 83.4 | 71.3 | 80.3 | 同上，Co-DINO-L 检测器 |
| MOTIP | CVPR 2025 | 73.7 | 92.7 | 79.4 | 65.9 | **82.6** | 端到端在线 Transformer 关联，高 DetA |
| ColTrack | ICCV 2023 | 72.6 | 92.1 | 74.0 | 62.3 | — | 协同跟踪 |
| MOTRv2 | CVPR 2023 | 69.9 | 91.9 | 71.7 | 59.0 | 83.0 | 端到端 Transformer |
| TrackTrack | CVPR 2025 | 66.5 | 93.6 | 67.8 | 52.9 | — | 框 TBD 在线（README 表），高 MOTA 但 AssA 低 |

**这张表给我们的路线启示**：
- 单纯在框 TBD 里把 TrackTrack 从 66.5 提到 68，**依然远低于 MOTIP 的 73.7 和 SAM2MOT 的 75.8**！因此在 DanceTrack 上要写“已发表 SOTA”论文，必须直面 `73.7～75.8` 这条线；
- SAM2MOT 揭示了**掩码传播记忆对 AssA/IDF1 的巨大杠杆**（AssA 72.2 vs TrackTrack 52.9），但它的检测框 DetA 只有 79.7（MOTIP 有 82.6，ByteTrack 在 Co-DINO 上 AssA 只有 40.3 说明纯 IoU/运动关联浪费了强检测）；
- **我们的机会窗口**：把 **L1 高 DetA 目标域微调检测/ReID**（提供 MOTIP 级别的 82+ DetA）与 **因果 SAM2 掩码传播记忆 + 外观融合关联（L2，冲 SAM2MOT 级别的 70+ AssA）** 结合，理论上存在 `DetA 82+ 且 AssA 68～72+` 的高 HOTA 区间——这正是一个**既全新又有明确物理/算法动机**的论文方法方向！而在 MOT17/MOT20 上，掩码传播对遮挡/人群交错同样有帮助，同时 MOT17/MOT20 的公开榜线（71.09/71.75）比 DanceTrack 的已发表线（75.8）更低、更容易先出官方第一。

### 4.3 本机已有资产与可复用现状（盘点已核实）

> **1.1.2 更新**：本节 MOT20 test 图像“本地缺失”为 B0 时点记录；现已完成白名单物化（`G:\基准测试\MOTChallenge\MOT20\test`，4 序列 4,479 帧，0 GT），见 §8.2。

- **GPU/软件**：RTX 5080 Laptop GPU（15.89 GiB 显存），PyTorch `2.11.0+cu128`（CUDA 可用），`ultralytics 8.4.148`，`torchvision 0.26.0+cu128`，`numpy 2.4.6`，`scipy 1.17.1`，`opencv 5.0.0.93`；`venv` 中无 `transformers`、无 `scikit-learn`（也不需要装进去）。
- **本地权重**：`E:\Vision Bata\models\yolo26s.pt`（19.5 MB，COCO 预训练）；ReID `G:\基准测试\_models\osnet_x0_25_dynbatch.onnx`（0.82 MB，osnet-x0.25）。历史 `G:\基准测试\_finetune` 里的 2026-12-03 权重（`imgsz=640` 在 5 条序列上训的 yolo26s）**仅作历史存档，不用于正式候选**。
- **MOT17 test 图像**：已在本地 `G:\基准测试\MOTChallenge\MOT17\test`，7 个测试序列 `01,03,06,07,08,12,14` 的 `-FRCNN` 图像全部完整（帧数分别 450/1500/1194/500/625/900/750，共 **5,919 帧**，分辨率含 1920×1080 与 640×480）；三个变体目录图像相同，私有推理只需跑 7 个 `-FRCNN` 目录。**MOT17 零下载即可推理！**
- **DanceTrack test 图像**：已在本地原始整包 `G:\基准测试\_downloads\DanceTrack.tar.gz`（18.57 GiB）内——只读成员头扫描确认 `test` 下 **35 个 `dancetrack` 序列、38,551 张 `.jpg` 图像、`gt` 条目数为 `0`**。未来只需从本地 tar 抽取 `test/**/img1/*.jpg` 与 `test/**/seqinfo.ini` 到新目录 `G:\基准测试\DanceTrack\test_input\`（断言零 GT 落盘），**DanceTrack 零下载即可推理**！
- **MOT20 test 图像**：本地**缺失**（`MOTChallenge\MOT20` 只有 `train` 的 01/02/03/05；`_downloads\MOT20.zip` 5 MB 文件是断掉的残卷 PK 头，不可用，留给用户或经授权清理/替换，不覆盖它）。官方 `https://motchallenge.net/data/MOT20.zip` HTTP 200 实测有效，精确大小 `5,028,926,248` 字节（5.03 GB），支持 HTTP Range（`Accept-Ranges: bytes`）——可通过 Range 只取 zip 内 `test/` 区段（进一步省下载量，正式下载前先精确计算 central directory 中 test 项字节和并报用户确认）。
- **可安全提取的外部参考工具位置**：外部 TrackTrack 源码在 `G:\基准测试\_external_trackers\TrackTrack_official\tt_src`（MIT 许可），官方基线继续在仓库外通过现有 `run_external_more.py` 子进程运行（传 `dataset` 参数语义），不复制进 git。

---

## 5. 维护指南与执行清单

### 5.1 当前等待用户/行政流程并行推进的事项（不阻塞本地工作）

1. **用户在浏览器用自己的 CodaBench 账号注册三个竞赛**（不需要给代理密码）：
   - `10049`（MOT17）与 `10050`（MOT20）：`registration_auto_approve=False`，点击 Register 后需等组织者 `motchallenge` 审核——**越早提交注册申请越好**；
   - `14885`（DanceTrack）：`registration_auto_approve=True`，即时通过；
   - 审核通过后，请把各竞赛页面提供的 **starting kit / 规则附件下载链接或下载好的 zip 路径**交给代理（仅作只读核对 seqmap、文件名与评测配置，绝不解压或读取任何 GT，starting kit 本身一般不含 test GT）。**（1.1.2 更正：已实测三竞赛 `starting_kit=None`，页面本无 starting kit，无需再找或下载，见 §7 与 §8.5。）**
   - **1.1.2 实际状态**：用户已回复 MOT17 `10049` 与 MOT20 `10050` 均为**已申请待审核**，DanceTrack `14885` **已通过审核可提交**（详见 §8.1）。
2. **Q4 下载审批**：用户从 §5.2 清单里批准要下的项后，代理才执行下载（带断点续传与完整性校验，全部落 G: 盘新目录）。
   - **1.1.2 实际状态**：用户已回复“批准方案甲”，D1–D6 全部下载并核验完成（见 §8.1）。

### 5.2 待审批下载清单（精确字节数 / 许可已用 HEAD 与 HF API 实测，未下载）

> **1.1.2 更新**：标题“待审批/未下载”为 B0 时点状态；本表各项已按用户批准的方案甲全部下载完毕（SAM2 采用表中 `.pt` + yaml 的 Meta 原生路线，D4 因此未安装 `transformers`，只装 `hydra-core`/`iopath` 等纯 Python 小包，实际 PyPI 下载约 0.65 MB）。精确下载后字节与 SHA-256 见 §8.1。

| 编号 | 下载项 | 来源 URL | 精确大小 / 估算 | 许可 | 用途 |
|---|---|---|---|---|---|
| D1 | MOT20 官方完整压缩包 `MOT20.zip`（或先用 Range 只下 zip 中央目录算出 `test` 项精确字节和后再下 test 段） | `https://motchallenge.net/data/MOT20.zip` | 整包 **`5,028,926,248` 字节（5.03 GB）**（支持 Range；只取 test 段约一半） | MOTChallenge 非商业研究条款 | 获得 MOT20 4 个官方 test 序列图像，用于冻结里程碑推理 |
| D2 | SAM2.1 Hiera Small 权重 + 配置 yaml | HuggingFace `facebook/sam2.1-hiera-small`（`.pt` + `.yaml`） | `.pt` **`184,416,285` 字节（184.4 MB）**，yaml 几 KB | **Apache-2.0** | SAM2 因果掩码传播记忆原型与 dev 消融 |
| D3 | SAM2.1 Hiera Base+ 权重 + 配置 yaml（可选，比 Small 精度更高的对照） | HuggingFace `facebook/sam2.1-hiera-base-plus`（`.pt` + `.yaml`） | `.pt` **`323,606,802` 字节（323.6 MB）** | **Apache-2.0** | SAM2 消融对比（高显存允许下与 Small 择优） |
| D4 | G: 盘独立 SAM2 Python 环境的 PyPI 轮子（`transformers`、`safetensors`、`einops`、`huggingface-hub` 等；只装到 G: 盘新 venv，复用现有 torch，**不动 E: venv**） | PyPI 官方源 | 估算合计 **50～250 MB** | Apache-2.0 / MIT 标准开源包 | 在隔离环境运行 SAM2 视频预测器 |
| D5 | 更大 YOLO26 预训练权重（可选子集：`yolo26m.pt` 44.3 MB / `yolo26l.pt` 53.2 MB / `yolo26x.pt` 118.7 MB） | `https://github.com/ultralytics/assets/releases/latest/download/<name>` | m: `44,255,705` B；l: `53,211,173` B；x: `118,667,365` B | Ultralytics AGPL-3.0（非商业学术研究，权重放 G: 盘不入 git） | 更强检测底座预训练（比只用 COCO yolo26s 上限高） |
| D6 | `torchvision` ResNet50 ImageNet 预训练骨干权重 | `https://download.pytorch.org/models/resnet50-11ad3fa6.pth` | 约 **97.8 MB**（标准 ResNet50-1 文件） | BSD-3-Clause（PyTorch torchvision） | clean-room 目标域 tracklet ReID 训练骨干（纯 `venv` 训练，无需新包） |

> 如果希望最快、最省下载地先跑起来：只需先批 **D2（184.4 MB）+ D4（SAM2 隔离环境包）**，甚至 D1/D5/D6 都可以稍后按需再批——因为 DanceTrack test 与 MOT17 test 图像已在本地，且 B2 在线核心开发在现有 dev 缓存上零下载就能跑。CrowdHuman 暂不在首批清单（官网直链未返回可核实字节头），若后续确需 CrowdHuman 预训练，再单独报精确体积与许可给用户审批。

### 5.3 代码与文档维护规则（与仓库 AGENTS.md / §17 对齐）

- 新在线核心模块放在 `benchmark/mot_v2_proto/system_tracker.py`（纯 numpy/scipy，MIT clean-room），**不改 `consensus_tracker.py` 既有默认行为**；`ai/`、`rust/` 与产品 golden 在盲测/官方验收确立胜出门前一律不动（P3 门若未来在系统级路线下需要重新定义，必须由用户明确拍板后写进预注册——当前产品落地门从未触发）。
- 每次内容向改动（新模块、新开关、训练流水线、打包器）都必须更新对应设计/协议文档（版本/范围/状态头 + 目标背景 + 架构 + 契约表 + 维护指南），同步 `PROJECT_BIBLE.md`（§11.2 / §16.1 / §11.3）与 `docs/mot-v2-tracker-handoff.md`；提交前跑完整 `venv\Scripts\python.exe -m pytest tests/` 全绿、Markdown 围栏与 GFM 表格列数检查，只 `git add` 显式文件清单，不 push。
- 证据快照文件（G: 盘）：`G:\基准测试\_mot_v2_runs\specs\track_b_b0_channels_sota_assets_snapshot.json`，SHA-256 `A945D4DC5896238838F8C08D0E23721EDE11C3D46421427EE2B0FBF6E2A4E1E4`。其中记录了 6 个原始 CodaBench API JSON 文件、官方存档 CSV、TrackTrack 结果表 PNG、SAM2MOT arXiv 表格文本与 CVF 索引文件的逐个 SHA-256，可随时复核。

---

## 6. 首轮工程实现与开发验证记录（1.1.0，2026-12-25）

### 6.1 DanceTrack 官方 test 图像本地零下载物化（不触碰任何 GT 与盲测目录）

- **来源**：本地已有且先前已校验内容 SHA-256 的 `G:\基准测试\_downloads\DanceTrack.tar.gz`（内容 SHA-256 `76318108...b208d30`；B0 只读成员头扫描确认 `test` 下 35 序列、38,551 张图像、**0 个 GT 成员**）。
- **白名单抽取契约**：只抽取路径严格匹配 `test/<dancetrackXXXX>/img1/*.jpg` 或 `test/<dancetrackXXXX>/seqinfo.ini` 的成员；路径段中出现 `gt` 或 `gt.txt` 直接拒绝跳过；每张 jpg 校验 JPEG SOI 魔数 `FF D8`；目标路径强制 `resolve()` 包含在新根目录内（防路径穿越）；顶层目标目录必须事先不存在（`mkdir(exist_ok=False)` 排他创建），文件全部 `open('xb')` 排他写入。
- **目标目录与实测核验**：`G:\基准测试\DanceTrack\test_input\`（子布局 `<seq>/img1/*.jpg` 与 `<seq>/seqinfo.ini`，与 `train_dev` 一致，完全不碰 `train_blind_input` 与 `train_dev`）。
  - 抽完逐序列解析 `seqinfo.ini` 比对：35 个目录 `img1` 的 `.jpg` 数量全部精确等于各自 `seqLength`，总计 **38,551 帧**，耗时 **137.72s**；断言全目录 `gt.txt` 文件数 = 0、`gt` 目录数 = 0。
  - 35 个 test 序列名（官方 `dancetrack0001..0100` 中 test 子集，直接决定 §3.6 zip 文件名清单）：`dancetrack0003, dancetrack0009, dancetrack0011, dancetrack0013, dancetrack0017, dancetrack0021, dancetrack0022, dancetrack0028, dancetrack0031, dancetrack0036, dancetrack0038, dancetrack0040, dancetrack0042, dancetrack0046, dancetrack0048, dancetrack0050, dancetrack0054, dancetrack0056, dancetrack0059, dancetrack0060, dancetrack0064, dancetrack0067, dancetrack0070, dancetrack0071, dancetrack0076, dancetrack0078, dancetrack0084, dancetrack0085, dancetrack0088, dancetrack0089, dancetrack0091, dancetrack0092, dancetrack0093, dancetrack0095, dancetrack0100`。
  - 物化清单：`G:\基准测试\DanceTrack\test_input\materialization_manifest.json`，SHA-256 `B586F1CD919F3B4F100824F1C72D3C74442FFDB1D0EA79CC262F08013091DD15`。
- **意义**：三个目标数据集中，**MOT17 test（7 序列 5,919 帧）与 DanceTrack test（35 序列 38,551 帧）图像已 100% 本地就绪、零下载、零 GT 泄漏**。只剩 MOT20 test 图像需按 Q4 下载审批（整包 `5.03 GB`；HTTP Range 小请求实测远端超时，建议直接整包 `curl -C -` 断点续传下载后只解压 `test/` 图像）。

### 6.2 L2 自研在线核心 `system_tracker.py` 与重大外观衰减根因发现

- **新文件**：`benchmark/mot_v2_proto/system_tracker.py`（纯 numpy/scipy 顶层 import，`assert_import_clean` 单测锁定无 `torch`/`cv2`/`transformers`/`sklearn` 副作用），SHA-256 `66FB95B5E3B26FE7CF65C6647543CA318DBFCFBCD12E54C4494D8E43827A6C65`。旧 `consensus_tracker.py` 零改动，二者完全解耦。复用同一 `ScaleDampedKalman`（含 `scale_q_unit_fix=True` 等）与 `CausalScoreCalibrator`，使关联机制对比不受运动滤波和阈值标定差异污染。

| 机制 | 精确契约（由 `tests/test_mot_v2_system_tracker.py` 12 项单测锁定） |
|---|---|
| 慢 EMA 外观记忆 `ema_alpha`（默认 0.95） | 出生即用出生检测框 L2 归一化外观初始化 `tr.feat`；匹配更新（仅安全外观 `_safe_app` 且 `conf >= app_update_min_conf` 且非 extra 列；低分列仅当 `app_update_on_low=True` 才更新）执行 `beta = ema_alpha + (1-ema_alpha)*(1-clip(conf,0,1))`，`tr.feat = normalize(beta*tr.feat + (1-beta)*u_det)`。匹配相似度为纯余弦 `d_app = clip(1 - dot, 0, 1)`，**无 `age_decay` 时间衰减**。 |
| 代价组成与权重尺度 | 支持 `normalize_cost_weights=False`（默认固定未归一化权重 `w_iou*d_geo + w_app*d_app + w_conf*d_conf + w_angle*d_angle_term`）或 `True`（按有效线索权重和逐对归一化）；`d_geo` 支持 `hmiou_strength`（默认 1.0 = IoU×高度比，设 0 纯 2D IoU），方向项 `d_angle` 由 KF 速度方向与预测中心到检测中心向量夹角给出，`angle_conf_scale=True` 时乘 `det_conf`（默认 0.05 角权重关闭 `w_angle=0`）。 |
| `extra_dets` 候选池通道 | `update(dets, *, gmc=None, dt=1.0, extra_dets=None)`：`extra_dets` 拼入内部尾部列，**不进 `high_ids`、不触发 `_birth`、不进 score_calib 直方图、不更新外观 EMA**；在成熟轨统一池（`[high, low, extra]`）中仅当 `conf >= eff_low` 参与，低分列加 `penalty_low=0.2`，extra 列加 `penalty_extra=0.4`。`extra_dets=None` 时与纯主池完全一致。 |
| 生命周期与可见性门 | `buffer_seconds > 0` 时有效缓冲为 `max(1, round(buffer_seconds*fps))`，否则用 `track_buffer`（帧）。未匹配未成熟轨默认 `strict_new_removal=True` 立即删除；未匹配成熟轨 `misses += 1`，超过 `track_buffer` 删除，`misses <= max_output_misses` 时保持 `state="tracked"` 输出预测框（默认 0 即首 miss 转 `lost` 不输出）。`_birth` 在生命周期收尾之前执行（与旧沙箱顺序一致，文档已明示），`tai_active_only=True` 默认把 TAI 池限制为 `misses==0` 且 `state∈{tracked,new}`。 |

- **重大机制根因发现（我们旧原型 `consensus_tracker.py` 的隐藏外观惩罚）**：
  - 逐行核实旧 `_ProtoBank.similarity_vec` 源码：`w = np.maximum(self.age_decay ** age, 0.05)`，`return np.clip((w[:, None] * sims).max(axis=0), 0.0, 1.0)`——**外观余弦相似度在匹配代价里被直接乘上了按未更新帧数计算的 `age_decay^age`**（默认 `proto_age_decay=0.995`）！
  - 定量算账：一条 Lost 轨丢失 `age=60` 帧（20fps 下 3 秒）后，`w = 0.995^60 ≈ 0.7397`；若真实余弦相似度为 `0.90`（外观距离 `d_app = 0.10`），乘以 `w` 后相似度变成 `0.666`，**`d_app` 膨胀到 `0.334`——仅因为“丢失时间长”就凭空加上约 `+0.234` 的外观代价**（丢失 100 帧后 `w≈0.606`，惩罚更重）。而未丢失的 Active 轨每帧匹配都刷新 `last_frame`（`age≈0`、`w≈1`）完全不受此罚。
  - 这意味着：**越需要靠外观找回身份的 Lost 轨，越被我们的旧代价函数在外观上重罚**，而外观非衰减接口 `raw_max_sim_vec` 只用于 TAI 豁免（在基线 `tai_app_exempt_sim=0.0` 下从不启用），从未用于匹配！这是旧原型在遮挡恢复/低分关联上 IDF1/AssA 偏弱的结构性原因之一，也是本模块取消年龄衰减的直接动机（这一机制分析也可作为论文相关工作/动机部分的实证素材）。

### 6.3 B2 在线核心双 dev 预注册初筛（16 候选 + 1 真实旧锚点，0/16 `selected_tag=null`）

- **预注册与运行器（先预注册后建运行目录，`open('x')`）**：`G:\基准测试\_mot_v2_runs\specs\track_b_b2_sys_core_dev_prereg.json`，UTC `2026-12-25T05:35:53Z`，SHA-256 `E6014462A00957C19BBB55FF2777B56DF7B395D21CB4EE429ECA9B49DFAD339A`。运行目录 `G:\基准测试\_mot_v2_runs\track_b_b2_sys_core_dev\` 由脚本排他创建（`mkdir(exist_ok=False)`，顶层产物全部 `open('x')`）。运行器脚本位于 G: 独立目录 `track_b_b2_sys_core_scripts/run_track_b_sys_core_dev.py`，自身 SHA-256 已 pin 入预注册。
- **pin 与预注册前测试**：`system_tracker.py`、其 12 项单测及 `consensus_tracker.py`/`kalman.py`/`score_calib.py` 等文件 SHA-256 全部 pin 入预注册；预注册前全套件实测 **2271 passed, 2 skipped**（60.51s），pin 文件在预注册后运行前后核验未变。
- **网格契约**：17 个 tag = 16 个 `SystemMotTracker` 候选（公共底参对齐 `cm_qfix_z1` 运动与 score_calib，固定先验 `ema_alpha=0.95, w_iou=0.5, w_app=0.5, w_conf=0.1, angle_conf_scale=True, init_match_thr=0.7, reduce_step=0.05, penalty_low=0.2, tai_iou_thresh=0.38, strict_new_removal=True, track_buffer=60`，交叉 `no_app_on_low{True(l0),False(l1)}` × `w_angle{0(w00),0.05(w05)}` × `normalize_cost_weights{False(n0),True(n1)}` × `min_track_len{2(m2),3(m3)}`）+ 1 个 `anchor_cm_qfix_z1`（真实旧模块 `ConsensusMotTracker` 的 `cm_qfix_z1` 参数作基准锚点）。所有候选 `extra_dets=None`。
- **硬门与机选**：相对 `anchor_cm_qfix_z1` 的同样 8 条跨域晋升硬门（`d1..d5` 与 `m1..m3`，`round(diff,12)`）全部满足；机选 `(-round(d_mean_seq_HOTA_gain,12), int(d_IDSW), int(m_total_IDSW), tag)` 第一，0 过门写 `selected_tag=null`。
- **完整性核验（先于排名）**：锚点 D 20 序列、M 35 条件序列分别对两组独立历史参照核验，共 **110 对（位置×参照源）txt SHA-256 逐字节一致**，指标最大绝对差 D=`0.0`、M=`0.0`。运行前后盲测缓存 41 文件、封存清单、密封 GT zip 哈希全部未变，盲测跟踪/评测/读 GT/用图全为 `False`。935 个独立任务跟踪 124.2s，全程 **223.7s**，**退出码 `0`**。
- **锚点与外部参照**：锚点 D HOTA `47.018`、等权 `44.1375`、AssA `32.019`、IDF1 `47.376`、IDSW `1520`、Frag `3142`；`tt_mot_fixed`（只读复用）D HOTA `48.792`、AssA `33.698`、IDF1 `48.993`、IDSW `1401`、Frag `2656`。锚点 M 五条件 mean HOTA `53.1102`、min A2 `51.754`、总 IDSW `805`。

16 个候选双域结果（按 D 等权 HOTA 降序）：

| 排名 | tag | D HOTA | D 等权 HOTA | ΔD 等权 | D AssA | D DetA | D IDF1 | D IDSW | D Frag | D 折胜(/5) | M mean HOTA | M minA2 | M IDSW | 未过门编号 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `l1_w00_n0_m3` | 47.097 | 44.575 | +0.438 | 32.142 | 69.325 | 48.829 | 1579 | 3057 | 4 | 52.753 | 51.085 | 764 | d3, m1, m3 |
| 2 | `l1_w00_n0_m2` | 47.080 | 44.575 | +0.437 | 32.006 | 69.585 | 48.434 | 1667 | 3140 | 3 | 52.784 | 50.944 | 912 | d2, d3, d5, m1, m2, m3 |
| 3 | `l1_w00_n1_m3` | 46.914 | 44.419 | +0.281 | 31.785 | 69.575 | 48.073 | 1666 | 3161 | 2 | 52.910 | 51.536 | 766 | d1, d2, d3, d4, d5, m1, m3 |
| 4 | `l1_w00_n1_m2` | 46.804 | 44.336 | +0.198 | 31.593 | 69.691 | 47.629 | 1740 | 3241 | 2 | 53.075 | 51.888 | 860 | d1, d2, d3, d4, d5, m1, m2 |
| 5 | `l1_w05_n1_m2` | 47.054 | 44.316 | +0.179 | 32.108 | 69.316 | 48.032 | 1825 | 3266 | 2 | 52.926 | 52.003 | 869 | d1, d2, d3, d4, m1, m2 |
| 6 | `l1_w05_n1_m3` | 46.843 | 44.123 | -0.015 | 31.954 | 69.011 | 48.196 | 1757 | 3213 | 2 | 52.837 | 51.606 | 780 | d1, d2, d3, d4, d5, m1, m3 |
| 7 | `l0_w05_n1_m2` | 47.138 | 44.108 | -0.029 | 32.214 | 69.293 | 48.322 | 1515 | 3136 | 1 | 52.943 | 51.422 | 822 | d1, d2, m1, m2, m3 |
| 8 | `l0_w05_n1_m3` | 47.003 | 44.016 | -0.122 | 32.128 | 69.064 | 48.245 | 1491 | 3102 | 2 | 52.772 | 51.057 | 704 | d1, d2, d5, m1, m3 |
| 9 | `l1_w05_n0_m3` | 46.873 | 43.988 | -0.150 | 31.805 | 69.402 | 48.205 | 1501 | 3059 | 2 | 52.931 | 51.228 | 803 | d1, d2, d5, m1, m3 |
| 10 | `l0_w00_n1_m3` | 47.178 | 43.902 | -0.236 | 32.412 | 68.947 | 48.454 | 1462 | 3116 | 2 | 52.751 | 51.027 | 693 | d1, d2, m1, m3 |
| 11 | `l0_w05_n0_m3` | 46.487 | 43.885 | -0.253 | 31.689 | 68.543 | 47.450 | 1818 | 3164 | 3 | 52.259 | 51.080 | 1024 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 12 | `l0_w00_n1_m2` | 47.058 | 43.793 | -0.345 | 32.138 | 69.207 | 48.182 | 1514 | 3163 | 2 | 52.861 | 51.391 | 828 | d1, d2, d4, m1, m2, m3 |
| 13 | `l1_w05_n0_m2` | 46.669 | 43.698 | -0.439 | 31.498 | 69.492 | 47.552 | 1604 | 3125 | 2 | 52.923 | 50.643 | 922 | d1, d2, d3, d5, m1, m2, m3 |
| 14 | `l0_w05_n0_m2` | 46.615 | 43.631 | -0.507 | 31.748 | 68.815 | 47.114 | 1907 | 3255 | 3 | 52.203 | 50.598 | 1146 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 15 | `l0_w00_n0_m2` | 45.831 | 43.389 | -0.749 | 30.561 | 69.099 | 46.155 | 1896 | 3282 | 2 | 52.096 | 50.351 | 1172 | d1, d2, d3, d4, d5, m1, m2, m3 |
| 16 | `l0_w00_n0_m3` | 45.854 | 43.194 | -0.943 | 30.640 | 68.975 | 46.631 | 1791 | 3188 | 2 | 52.174 | 50.977 | 996 | d1, d2, d3, d4, d5, m1, m2, m3 |

相对 `tt_mot_fixed` 的 D 池差距（描述性）：

| tag | ΔHOTA vs tt | ΔAssA vs tt | ΔIDF1 vs tt | ΔIDSW vs tt | ΔFrag vs tt |
|---|---:|---:|---:|---:|---:|
| `l1_w00_n0_m3` | -1.695 | -1.556 | -0.164 | +178 | +401 |
| `l1_w00_n0_m2` | -1.712 | -1.692 | -0.559 | +266 | +484 |
| `l1_w00_n1_m3` | -1.878 | -1.913 | -0.920 | +265 | +505 |
| `l1_w00_n1_m2` | -1.988 | -2.105 | -1.364 | +339 | +585 |
| `l1_w05_n1_m2` | -1.738 | -1.590 | -0.961 | +424 | +610 |
| `l1_w05_n1_m3` | -1.949 | -1.744 | -0.797 | +356 | +557 |
| `l0_w05_n1_m2` | -1.654 | -1.484 | -0.671 | +114 | +480 |
| `l0_w05_n1_m3` | -1.789 | -1.570 | -0.748 | +90 | +446 |
| `l1_w05_n0_m3` | -1.919 | -1.893 | -0.788 | +100 | +403 |
| `l0_w00_n1_m3` | -1.614 | -1.286 | -0.539 | +61 | +460 |
| `l0_w05_n0_m3` | -2.305 | -2.009 | -1.543 | +417 | +508 |
| `l0_w00_n1_m2` | -1.734 | -1.560 | -0.811 | +113 | +507 |
| `l1_w05_n0_m2` | -2.123 | -2.200 | -1.441 | +203 | +469 |
| `l0_w05_n0_m2` | -2.177 | -1.950 | -1.879 | +506 | +599 |
| `l0_w00_n0_m2` | -2.961 | -3.137 | -2.838 | +495 | +626 |
| `l0_w00_n0_m3` | -2.938 | -3.058 | -2.362 | +390 | +532 |

四因子描述性主效应均值（每水平 8 格平均，不参与门控）：

| 因子水平 | D 等权 HOTA | D HOTA | D AssA | D IDF1 | D IDSW | D Frag | M mean HOTA | M minA2 | M IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_app_on_low=False` | 44.254 | 46.917 | 31.861 | 48.119 | 1667.4 | 3157.8 | 52.8922 | 51.367 | 834.5 |
| `no_app_on_low=True` | 43.740 | 46.645 | 31.691 | 47.569 | 1674.2 | 3175.8 | 52.5073 | 50.988 | 923.1 |
| `w_angle=0.0` | 44.023 | 46.727 | 31.660 | 47.798 | 1664.4 | 3168.5 | 52.6754 | 51.150 | 873.9 |
| `w_angle=0.05` | 43.971 | 46.835 | 31.893 | 47.889 | 1677.2 | 3165.0 | 52.7241 | 51.205 | 883.8 |
| `normalize_cost_weights=False` | 43.867 | 46.563 | 31.511 | 47.546 | 1720.4 | 3158.8 | 52.5153 | 50.863 | 967.4 |
| `normalize_cost_weights=True` | 44.126 | 46.999 | 32.041 | 48.142 | 1621.2 | 3174.8 | 52.8842 | 51.491 | 790.2 |
| `min_track_len=2` | 43.981 | 46.781 | 31.733 | 47.678 | 1708.5 | 3201.0 | 52.7262 | 51.155 | 941.4 |
| `min_track_len=3` | 44.013 | 46.781 | 31.819 | 48.010 | 1633.1 | 3132.5 | 52.6733 | 51.200 | 816.2 |

产物 SHA-256：`selection.json` = `B19E45E371F733334129FE3E5B42832917D092512D13DEE2889AC64C03D5AE19`，`ranking.json` = `A35570B4B4122BE0D5FD9C8FDBD0148691DBD8852BD23B0EE9B2D4361B7BA2F3`，`integrity_report.json` = `2D937998890673C548C2D3D561D60063ECB131C4023A454AE2135E7B4AF47438`，`sys_core_report.md` = `D36032965DD75ADDB7E8E89C0696237F10EC295BF8F75750925BCC7CFCD6159E`。

**正式判定与诚实归因**：
- 正式预注册判定：**0 / 16** 通过，`selection.json` 写 **`"selected_tag": null`**，P3 式四条件胜 `tt_mot_fixed`（D 侧）计数 0，盲测零触碰，P3 产品落地不触发。
- 有价值的正向信号（如实记录但**不改变 `selected_tag=null`**）：第 1 名 `l1_w00_n0_m3`（全列慢 EMA 外观 + `w_angle=0` + 固定权重 + `l3`）是本项目历次网格中**首个同时通过 D 侧 `d1`（等权 HOTA `+0.438`）和 `d2`（折胜 `4/5`）以及 `d4`（Frag `3057 < 3142`）与 `d5` 的配置**，其 D IDF1 达 **`48.829`**，距 TrackTrack `tt_mot_fixed` 的 `48.993` 只差 **`0.164`**（历轮最小 IDF1 差距）；它未过 `d3`（D IDSW `1579 > 1520`）与 `m1/m3`（M mean HOTA `52.753` 比锚点低 `0.357`、M minA2 `51.085` 低 `0.669`）。
- 因子层面证据：① 去掉 `_ProtoBank` 年龄衰减并采用慢 EMA 后，全列低分外观（`no_app_on_low=False`）相对低分关外观在 **D 等权 HOTA（+0.514）、D IDF1（+0.55）、M mean HOTA（+0.385）以及两域 IDSW 均值**上主效应全部向好（对比第三轮旧原型中低分线性外观单独开掉分 IDF1，说明年龄衰减是扭曲低分外观效果的关键因素之一）；② `normalize_cost_weights=True` 主效应显著降低两域 IDSW（M 总 IDSW 均值 `967.4 → 790.2`，D 总 IDSW 均值 `1720.4 → 1621.2`）并提升 M mean HOTA（`52.52 → 52.88`），但与 `no_app_on_low`/`l3` 的组合存在非线性交互，没有单一全局格同时跨双域 HOTA 硬门。
- **路线结论（与 Track B 转向一致）**：在旧 COCO `yolo26s` 检测框和 `OSNet-x0.25` 小模型外观特征下，纯框+小 ReID 关联的 D 池 HOTA 上限徘徊在 ~47.2 左右（对手 `tt_mot_fixed` 48.79），跨域双 HOTA 硬门难以同时突破——**必须把火力转向 Track B 的 L1 强特征（目标域自训 ReID 与检测器）以及新的模态线索（SAM2 掩码传播记忆）**，而不是在旧特征下继续拆细在线开关。`l1_w00_n0_m3` 等未过门配置**严禁**拿去跑盲测或已暴露集，也不得作为“已战胜 TrackTrack”的依据。

### 6.4 L3 离线后处理模块 `offline_link.py`（clean-room，已单测）

- **文件**：`benchmark/mot_v2_proto/offline_link.py`（顶层纯 numpy/scipy，无 sklearn），SHA-256 `2B124DCBE8CCC0A9E62A340E2E1F249AC3E9B7147703CEFBB3FA69937AC7A8B9`；测试 `tests/test_mot_v2_offline_link.py`（6 项，全过）。
- **契约**：
  - `link_tracklets(rows, track_reid=None, *, max_gap=20, max_cost=0.55, w_iou=0.6, w_app=0.4, min_iou_mid=0.05, min_frames=1)`：输入/输出均为 `(N, 7)` `[frame, id, x, y, w, h, score]` 数组；候选有向边 `a→b` 仅当 `gap = start_b - end_a ∈ [1, max_gap]`（**时间严格向前，数学上保证有向图无环**）；每段轨迹用最小二乘拟合 `(cx,cy,w,h)` 线性轨迹外推到中点 `t_mid` 求 `iou_mid`，代价 `w_iou*(1-iou_mid) + w_app*d_app`（外观缺失时固定中性 `d_app=0.5` 保持尺度一致）；用 `scipy.optimize.linear_sum_assignment` 在 `(M,M)` 矩阵做全局一对一匹配（对角线与非法边置 `1e6` 禁用），保证**入度 ≤1、出度 ≤1**，合并成不重叠时间的链并赋新顺序 ID `1..K`（按 `(首段帧号, 最小原 ID)` 排序完全确定）；先验参数校验（`max_gap>=0`、`0<max_cost<=1`）在空输入提前返回之前执行。
  - `interpolate_gaps(rows, *, max_gap=20, enabled=True)`：每条轨迹内部相邻观测帧之间缺失帧数 `n` 满足 `0 < n <= max_gap` 时做精确线性插值（不改动观测帧本身），并可直接经 `rows_to_mot_tuples` 转给现有 `write_mot_results`。
- **当前状态**：模块已就绪并通过单测；其在允许 dev（`train_dev` 与 `half_dev`）上的参数（`max_gap/max_cost/w_iou` 等）尚未做任何调参，未来启用时必须写独立 dev 预注册（只用允许 dev），并在论文中作为离线 `full_system` 模式与在线输出分开报告。

### 6.5 L1 clean-room ReID 训练与缓存重嵌入模块 `mot_v2_reid.py`（已单测含端到端 CPU smoke）

- **文件**：`benchmark/mot_v2_reid.py`（顶层纯 stdlib+numpy，`torch`/`torchvision`/`cv2`/`PIL` 全部函数内延迟 import，`assert_import_clean` 单测锁定），SHA-256 `CC2CEDC6F94921B5FE4B0D46466172C00D264B8582DF7F2FE2425C13AD6B66B4`；测试 `tests/test_mot_v2_reid.py`（4 项含端到端 CPU smoke，全过）。纯 `venv` 现有 `torch`/`torchvision` 即可运行，零新增 pip 包。
- **契约**：
  - GT 解析 `parse_gt_person_boxes`：严格要求 `class==1` 且 `conf>0`（剔除 MOT `conf=0` 忽略/distractor 行），可设 `min_visibility`（默认 `0.2`），过滤尺寸 `<2px` 框；
  - 身份采集 `collect_tracklet_samples`：身份键强制命名空间 `f"{seq_name}#{gt_id}"`（跨序列相同数字 `gt_id` 分到不同类，单测专门验证）；剔除匹配帧数 `< min_track_frames`（默认 4）的短轨；超 `max_crops_per_identity` 用固定种子局部 `np.random.default_rng(seed)` 确定性抽样（绝不按评测指标筛选）；类别按 key 排序映射为连续 `0..K-1`；
  - PK 采样与损失：`build_pk_batches`（每批 `num_classes_per_batch` 个身份 × `num_instances_per_class` 个实例，固定种子逐 epoch 派生）；`batch_hard_triplet_loss`（单位 L2 向量欧氏距离上的 batch-hard 正/负三元组 + `margin` 默认 `0.3`，解析手算精确单测验证）；训练总损失 = 交叉熵（ID 分类头）+ triplet 损失；
  - 训练循环 `train_reid_sgd`：**只使用固定 `epochs` 跑完并仅保存 `last.pt`**（原子 `os.replace` 写入），**代码级断言 `best.pt` 绝不存在**，全程只记录训练损失日志、绝不运行跟踪/TrackEval 或验证指标选模；输出目录排他创建拒绝覆盖；预训练权重必须显式传本地路径（**绝不自动联网下载**；只有显式 `allow_random_init_for_smoke=True` 的单测 smoke 允许随机初始化）；图像读取统一 BGR→RGB 后做标准 ReID 增强（Resize、水平翻转、色彩抖动、ImageNet 均值方差归一化、随机擦除）；`last.pt` 内嵌训练 manifest SHA-256 与预训练权重 SHA-256 供证据链 pin；
  - 重嵌入 `extract_reid_into_new_cache`：加载 `last.pt` 的 `backbone_state_dict`（`strict=True`），逐帧读图只对含框帧解码图像、`cv2.resize` 到 `img_hw`（来自 checkpoint 的 `img_hw`），GPU `inference_mode` 批量提取 **L2 归一化的 2048 维特征**；输出目录必须事先不存在（`mkdir(exist_ok=False)`），路径含 `train_blind` 或 `_sealed` 直接抛 `ValueError`；先写合法 `meta.json` 再做写后严格验收：断言每个序列的 `xyxy`、`conf`、`frame_offsets`、`feat_p3` 与源缓存逐元素 `np.array_equal` 完全相同、`gmc` 经 `load_sequence` 读取完全一致、`feat_reid` 行数匹配且每行 L2 范数为 1（容差 `1e-3`）。
- **当前状态**：代码与 22 项合并新单测（`system_tracker` 12 + `offline_link` 6 + `reid` 4）全部通过，全套件实测 **2281 passed, 2 skipped**。正式训练尚未启动（等待用户 Q4 批准 `resnet50` ImageNet 骨干权重 `D6` 约 97.8 MB 的下载，或用户指定本地其他骨干权重路径）。
- **代码与测试 SHA-256 备查**：
  - `tests/test_mot_v2_system_tracker.py`：`2014FDAF37B2B05F56E02BE53AC4FE37BBAEAEB7A84C3123E1C8DA3D94A10957`
  - `tests/test_mot_v2_offline_link.py`：`F7E1960827AFE6FDBA3ADE6F5BADF8237BA76412A9B2F5D059F619CCD8F8E2EA`
  - `tests/test_mot_v2_reid.py`：`1220F1C9FBACCFA3E2C4048BA38CB2AF55426B198E5F2D70AD47F5FCB2F50BD4`

---

## 7. 交接前补遗（1.1.1，2026-12-25：用户截图与 CodaBench `terms`/`starting_kit` 核验）

> **1.1.2 状态更新**：本节第 5 条“用户尚未批准下载”为 1.1.1 落盘时点状态，现已被用户“批准方案甲”取代（见 §8.1）；其余关于 `starting_kit=None`、许可、MOT20 入口确认与真实 zip 核验的结论继续有效。

1. **没有 starting kit 下载按钮是正常的（不要再找）**：实测三个竞赛 phase API 中 `starting_kit` 字段**全部为 `None`**（`10049`、`10050`、`14885` 均只有一个 phase）。官方格式与许可规范就在网页 **`开始使用 → 参与`** 和 **`开始使用 → 术语`** 两个子标签页（以及 `阶段` 标签页），英文原文已保存在 `G:\基准测试\_mot_v2_runs\reference_papers_sota_tables\codabench_pages_text.json` 和 `evaluated_seqnames_from_public_submissions.json`。
2. **许可条款原文（API `terms` 字段核实）**：MOT17 `10049` 与 MOT20 `10050` 均为 **CC BY-NC-SA 3.0**（署名-非商业性使用-相同方式共享 3.0，`https://creativecommons.org/licenses/by-nc-sa/3.0/deed.en`，组织者 `codabench@motchallenge.net`）；DanceTrack `14885` 为非商业研究专用、代码 MIT、每日最多 3 次、结果须为自有方法且禁用 test GT、联系人 Jinkun Cao（`jinkuncao@gmail.com`，标题含 `[DanceTrack]`）。
3. **用户三张页面截图（2026-12-25 13:53–13:55）核验出的界面细节**：
   - MOT17 `10049` 页头显示“当前阶段结束：永远不会”；`参与` 页示例列出 42 个 `.txt` 文件（`MOT17-01..14` 各三种后缀，但 test 只有 `01,03,06,07,08,12,14` 七个编号）。
   - **MOT20 `10050` 截图页头绿字显示“当前活跃阶段：无”**（中文 UI 与 API phase `16383` `status="Current"` 表面不一致；但公开榜在 2026-12-22 仍有新提交入榜，可能为本地化显示问题）。**下一棒在计划 MOT20 上传前必须先让用户在已登录浏览器 `我的投稿` 标签页确认上传入口可用**。
   - 截图顶部平台横幅提示“默认队列负载过重，意味着提交会显示在‘已提交’状态等待处理，**请不要取消您的投稿**”——排队期间严禁取消重传。
4. **核验真实 zip 文件清单的路径**：匿名访问 `public_data` 详情（403）、`/api/submissions/{id}/`（404）和 `detailed_result` MinIO 直链（`AccessDenied`）均已实测受限——**不要绕过鉴权或反复重试匿名直链**。按官方 FAQ“下载现有提交并对比存档”，请用户在其**已登录浏览器**的 `结果` 标签页下载一条开放下载的公开提交 zip 到 G: 盘供只读核对文件名列表；TrackTrack 官方打包脚本 `tt_src/gen_test_file.py`（7 个 FRCNN 复制三后缀 + 非测试编号 dummy 文件）是本地已核实的官方提交参照。
5. **Q4 下载审批状态**：本交接落盘时**用户尚未批准 §5.2 中 D1–D6 任何下载**（用户最后一条消息仅指出找不到 starting kit 并要求交接）。下一棒**未经用户明确回复批准不得下载任何数据集或模型权重**。
6. **SAM2 权重格式区分（防下一棒踩坑）**：HuggingFace `facebook/sam2.1-hiera-small` 同时提供 `sam2.1_hiera_small.pt`（Meta 原生代码格式，配 `.yaml`）和 `model.safetensors`+`config.json`（HuggingFace `transformers` 的 `Sam2VideoModel` 格式）。用哪套代码就下哪种格式；若用 `transformers` 路线，下载前先用 HEAD/HF API 实测 `model.safetensors` 精确字节并纳入 Q4 用户确认。

---

## 8. 第二轮工程执行记录（1.1.2，2026-12-25：方案甲全量下载、MOT20 test 物化、S1 SAM2 沙箱与 ReID 取图修复）

### 8.1 目标背景、用户批准原话与账号审核状态

- 用户批准原话逐字存档于批准 manifest 的 `user_quote_exact` 字段，内容如下（块引用保留原始反引号字符）：

> MOT17和MOT20测试集都是`已申请待审核`  ，DanceTrack已经可以提交，批准方案甲

- **批准范围解释（已写入批准 manifest）**：
  - 方案甲表格明确列出 `D1 + D2 + D3 + D4 + D5(m/l/x) + D6` 全项，D2/D3 为 `.pt`（`184,416,285` / `323,606,802` B）+ yaml；因此“批准方案甲”覆盖 D1、D2、D3、D4、D5（m/l/x 全要）、D6 全部六项，SAM2 走**路线 A（Meta 原生 `.pt` + Meta 官方 `sam2` 源码在 G: 盘隔离运行）**，不下载 HF `model.safetensors`、不安装 `transformers`。
  - **上传边界不变**：批准 manifest 显式写死 `upload_authorized=False`。DanceTrack“已经可以提交”只是账号审核状态说明，**不是任何一次上传授权**；任何竞赛的任何一次上传仍须独立 `open('x')` 上传预注册 + 用户对该次单独明确同意。
- **不可变下载批准 manifest（先于任何下载 `CreateNew`/`open('x')` 写入）**：`G:\基准测试\_mot_v2_runs\specs\track_b_q4_plan_a_download_approval_20261225T061719Z.json`，SHA-256 **`5CFD238BEE8BAF11A2A8D29EE17D991BB0D03A8C5ACEEDEA2F1616F413DE006E`**。
- **下载完成 manifest（全部下载与物化核验后 `open('x')` 写入）**：`G:\基准测试\_mot_v2_runs\specs\track_b_q4_plan_a_download_completion_20261225T063152Z.json`，SHA-256 **`61CE0D6B5A58C42F5A096E0BA897BE8A12A03E91A6832DB80E13AD729E22E7E1`**。
- **实际总下载量**：除 PyPI 外 10 个下载文件合计 **`5,911,584,258` B（约 5.912 GB）**（其中 SAM2 源码 zip `55,952,852` B，因仓库内自带演示媒体故大于纯代码体积，但仍在 D4 批准的 50–250 MB 预算内），加 D4 PyPI 包下载约 **0.65 MB**（`--dry-run` 实测轮子/源码包合计约 654 KB），总计约 **5.913 GB**，与方案甲预算一致。未下载任何未批准项。

| 编号 | 本地路径 | 精确字节 | SHA-256 | 完整性与来源核验 | 许可 |
|---|---|---:|---|---|---|
| D1 | `G:\基准测试\_downloads\MOT20_full_5gb.zip` | `5,028,926,248` | `EBCF0E3D44E4F50B5357D24817E5DB485D777633D1B8CA9E8380D1C8437DBDD7` | `curl -C -` 断点续传（约 355s，均速 13.48 MB/s），字节精确匹配 HEAD | CC BY-NC-SA 3.0 |
| D2 | `G:\基准测试\_models_trackb\sam2\sam2.1-hiera-small\sam2.1_hiera_small.pt` | `184,416,285` | `6D1AA6F30DE5C92224F8172114DE081D104BBD23DD9DC5C58996F0CAD5DC4D38` | 锁定 HF commit `ee5bba1d…`；SHA-256 与 HF LFS `X-Linked-ETag` 完全一致 | Apache-2.0 |
| D2 yaml | `G:\基准测试\_models_trackb\sam2\sam2.1-hiera-small\sam2.1_hiera_s.yaml` | `3,761` | `632E5CD0104F5AB6CD4F9D2DFD80A8E7240E481AD7960A13CAD2AE3504B88DBD` | 精确字节匹配；运行时配 Meta 包内原生 config（见 §8.3） | Apache-2.0 |
| D3 | `G:\基准测试\_models_trackb\sam2\sam2.1-hiera-base-plus\sam2.1_hiera_base_plus.pt` | `323,606,802` | `A2345AEDE8715AB1D5D31B4A509FB160C5A4AF1970F199D9054CCFB746C004C5` | 锁定 HF commit `b7320756…`；SHA-256 与 HF LFS `X-Linked-ETag` 完全一致 | Apache-2.0 |
| D3 yaml | `G:\基准测试\_models_trackb\sam2\sam2.1-hiera-base-plus\sam2.1_hiera_b+.yaml` | `3,650` | `E73F9E9547B305040552EE943EBD3A34CEE5727A76FC2AB88B87F7B28B430754` | URL 中 `+` 编码为 `%2B`；精确字节匹配 | Apache-2.0 |
| D4 src | `G:\基准测试\_downloads\sam2_src_2b90b9f5ceec907a1c18123530e92e794ad901a4.zip` | `55,952,852` | `FE93082A71A885A427894B1EAB76341768781B6B58A298A0717E03862097D137` | Meta commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`；Zip Slip 检查后 656 成员解到 `G:\基准测试\_external_trackers\sam2-2b90b9f5ceec907a1c18123530e92e794ad901a4\` | Apache-2.0 |
| D5 m | `G:\基准测试\_models_trackb\yolo26_pretrained\yolo26m.pt` | `44,255,705` | `401CEA9AB23AD19246FF7744859816BC599F350E93C9DD30367B6F0A0745D0B7` | 不可变 release tag `v8.4.0`（不用漂移 `latest`），字节与 GitHub API 一致 | AGPL-3.0（非商业学术研究） |
| D5 l | `G:\基准测试\_models_trackb\yolo26_pretrained\yolo26l.pt` | `53,211,173` | `9FE3C544F2B19BEBAD7EA41E76D7AD3D88B7C2F10D11D24430C5311F6B32DB26` | 同上 `v8.4.0` | AGPL-3.0 |
| D5 x | `G:\基准测试\_models_trackb\yolo26_pretrained\yolo26x.pt` | `118,667,365` | `9FDD44A31C504547FFB81D2C6D9E6DAC3493C8EAA8B0398D3F43BAE6C7003E92` | 同上 `v8.4.0` | AGPL-3.0 |
| D6 | `G:\基准测试\_models_trackb\reid_pretrained\resnet50-11ad3fa6.pth` | `102,540,417` | `11AD3FA62CA79E40ADDFD354A8EC4B7C75143B3038B8D2A807FBC68DEAB379CA` | 实测精确 `102,540,417` B，SHA-256 前缀 `11ad3fa6` 与 PyTorch 官方文件名哈希前缀一致 | BSD-3-Clause |

- 断掉的残卷 `G:\基准测试\_downloads\MOT20.zip`（`5,242,880` B）全程未读取、未覆盖；D1 使用新文件名 `MOT20_full_5gb.zip`。

### 8.2 D1 MOT20 test 白名单物化（三大官方 test 图像至此 100% 本地就绪）

- **物化脚本与清单**：脚本 `G:\基准测试\_mot_v2_runs\mot20_test_materialize_scripts\materialize_mot20_test.py`（SHA-256 `7A2E1AD0A9CAC1794007305AFDEC5E7D1A6247737D60BA8EF26E2F4D48767851`）；清单 `G:\基准测试\_mot_v2_runs\specs\mot20_test_materialization_manifest.json`（`open('x')`，SHA-256 **`A697443834C3693941FB7E3DD8397B6A684FE361A1B23581A69ECD074AACDEE5`**）。
- **严格白名单**：只抽取 `MOT20/test/<seq>/img1/*.jpg` 与 `MOT20/test/<seq>/seqinfo.ini` 到事先不存在的新目录 `G:\基准测试\MOTChallenge\MOT20\test\`（`mkdir(exist_ok=False)`、文件 `open('xb')`、防路径穿越断言、`gt`/`det` 路径段显式拒绝）。
- **零泄漏/零误触核验**：
  - `zipfile` 每成员读取自动做 CRC-32 校验；每张图额外校验 JPEG SOI 魔数 `FF D8`；逐序列比对 `img1` 图像数精确等于 `seqinfo.ini` `seqLength`（帧号 `000001.jpg` 连续到 `seqLength`）。
  - 跳过 `MOT20/train/` 成员 **8,960** 项与其他非白名单成员（`gt`/`det` 等）**18** 项——均未打开其字节；原 `G:\基准测试\MOTChallenge\MOT20\train` 完全未动。
  - 目标目录内 `gt` 目录 = **0**、`gt.txt` = **0**、`det` 目录 = **0**。
- **4 个 test 序列（恰好对应本地 train 之外的编号）**：`MOT20-04` = **2,080** 帧，`MOT20-06` = **1,008** 帧，`MOT20-07` = **585** 帧，`MOT20-08` = **806** 帧，合计 **4,479 帧**（文件总数 4,483 含 4 个 `seqinfo.ini`）。
- **三大官方 test 图像现状总表（均 0 GT）**：

| 数据集 | 本地图像根 | 测试序列数 | 总帧数 | 来源 | 状态 |
|---|---|---:|---:|---|---|
| MOT17 test | `G:\基准测试\MOTChallenge\MOT17\test`（私有推理只跑 7 个 `-FRCNN`） | 7 | **5,919** | 本地原有（零下载） | 已就绪 |
| MOT20 test | `G:\基准测试\MOTChallenge\MOT20\test`（目录 `MOT20-04/06/07/08`） | 4 | **4,479** | 本次 D1 白名单物化 | 已就绪 |
| DanceTrack test | `G:\基准测试\DanceTrack\test_input` | 35 | **38,551** | 本地 tar 白名单物化（协议 §6.1） | 已就绪 |

### 8.3 S1 G: 盘独立 SAM2 环境与因果视频 smoke（三项逐位证明全过）

- **G: 独立 venv**：`G:\基准测试\_venvs\sam2`（由 `C:\Users\asus\AppData\Local\Programs\Python311\python.exe -m venv` 创建，Python `3.11.16`）。
  - 复用方式：G: venv 自身 `Lib\site-packages\zz_e_venv_readonly_append.pth`（仅一行 `E:\Vision Bata\venv\Lib\site-packages`）把 E: 的 `site-packages` 追加到 `sys.path` 末尾（实测 G: `site-packages` 在索引 6，E: 在索引 7）。子进程一律加 `-B` 或 `PYTHONDONTWRITEBYTECODE=1`，杜绝向 E: 写入 `.pyc`。
  - 安装到 G: venv 的新包（`pip install --no-deps --no-build-isolation --no-cache-dir`，精确 pin）：`hydra-core==1.3.8`、`omegaconf==2.3.1`、`antlr4-python3-runtime==4.9.3`、`iopath==0.1.10`、`portalocker==4.5.0`、`tqdm==4.70.2`（E: 原本没有 `tqdm`），以及本地源码构建的 `SAM-2==1.0`（`SAM2_BUILD_CUDA=0`、`SAM2_BUILD_ALLOW_ERRORS=0` 关闭 CUDA C++ 扩展编译；`MANIFEST.in` 含 `recursive-include sam2 *.yaml`，已实测 G: `site-packages/sam2/configs` 完整存在）。
  - **绝不使用 `pip` 默认构建隔离**：`pyproject.toml` 的 `build-system.requires` 含 `torch>=2.5.1`，若不加 `--no-build-isolation --no-deps` 会在隔离构建环境重新下载数 GB 的 torch——本流程已规避。运行工作目录必须在非 `sam2` 仓库父目录（如 `G:\基准测试\_mot_v2_runs`），避免 `build_sam.py` 的同名包遮蔽检查报错。
  - **E: `venv` 零变化铁证**（记录于 completion manifest `e_venv_zero_change_proof`）：① 前后 `pip freeze --all` diff 行数 = **0**（基线 freeze SHA-256 `F7F64A61304FDD72E3561BE59F4E50BB9E49B84C4440961A76CAF290A94BD265`）；② `E:\Vision Bata\venv\Lib\site-packages` 文件总数前后均为 **47,294**，水位线 `2026-12-25T06:18:45Z` 之后新增/修改文件数 = **0**；③ `site-packages` 最大 `LastWriteTimeUtc` 前后均保持 **`2026-12-24T03:03:50.7073961Z`**（未变）。
  - G: venv `pip freeze` 快照 `G:\基准测试\_venvs\_audit_snapshots\g_venv_pip_freeze_after_sam2.txt`（SHA-256 `4BA68C563D3C185F9A13EBE332A7962648191808CA87E25D1879ACEF396CED82`）；G: python 内实测 `torch 2.11.0+cu128`（`__file__` 指向 E: venv，CUDA 可用）、`cv2 5.0.0`、`numpy 2.4.6`。
- **SAM2 模型实例化与配置口径**：
  - 先 `import sam2`（自动执行 `initialize_config_module("sam2", version_base="1.2")`），再用 `from sam2.build_sam import build_sam2_video_predictor`；配置传 `config_name="configs/sam2.1/sam2.1_hiera_s.yaml"`（解析到 G: 包内 Meta 原生 yaml）+ 本地 `ckpt_path=<D2 .pt>`，`vos_optimized=False`（避免 `torch.compile` 慢编译），`device="cuda"`。Base+ 对应 `configs/sam2.1/sam2.1_hiera_b+.yaml` + D3 `.pt`。
  - HF 下载的 yaml 与 Meta 源码内 `sam2/configs/sam2.1/` 同名 yaml 存在少量行差异（同字节数但内容非逐字节同），**Meta `.pt` 权重配 Meta 包内原生 config**（`build_sam.py` 中 `HF_MODEL_ID_TO_FILENAMES` 即如此映射）。
  - 未编译 CUDA `_C` 扩展时，`fill_hole_area=8` 调用的 `fill_holes_in_mask_scores` 会打一次 `UserWarning` 并跳过孔洞填充（所有对比 run 同一代码路径，确定性一致；若后续 S4 需要孔洞填充后处理再单独评估编译，非当前必需）。
  - 输出 `video_res_masks` 为 logits（前景阈值 `> 0.0`），`non_overlap_masks=False`（各目标掩码独立不互相抑制，适合逐轨与候选框计算 IoU）。
- **Windows 中文路径与官方加载器踩坑（重要）**：
  - `cv2.imwrite` / `cv2.imread` 在 Windows 遇到 `G:\基准测试\...` 非 ASCII 路径会静默失败（返回 `False` / `None`）；SAM2 官方 `load_video_frames` 用 PIL `Image.open` 读 JPEG，支持 Unicode 路径。合成图像落盘必须用 PIL 或 `cv2.imencode` 后写 bytes。
  - 官方 `load_video_frames` 只支持 MP4（需 `decord`）或 JPEG 目录（按 `int(文件名主干)` 排序，因此 `000001.jpg` 可直接把 `img1` 目录传给 `video_path`）。但**严禁对长序列直接用官方 `async_loading_frames=True`**：`AsyncVideoFrameLoader` 后台线程会把所有帧永久存入 `self.images` 列表，1500 帧 1024² float32 约 **18.9 GB RAM**，同样会爆内存/显存。
  - **Clean-room 解决方案 `LazyFrameList`**：只实现 `__len__` 与 `__getitem__(idx)`，每次按官方完全相同管线（PIL `convert("RGB").resize((1024,1024))` → `/255` → float32 `(3,H,W)` → ImageNet mean/std）即时读取 `images[idx]`，零 Python 堆缓存；配合 `offload_state_to_cpu=True`（SAM2 内部会把 `maskmem_features` 转 bfloat16 与 `pred_masks` 卸载到 CPU）与有界记忆剪枝 `prune_state`。
- **有界剪枝数学依据与逐位验证**：本模型实测 `num_maskmem=7`、`memory_temporal_stride_for_eval=1`、`max_obj_ptrs_in_encoder=16`、`only_obj_ptrs_in_the_past_for_eval=True`、`max_cond_frames_in_attn=-1`、`clear_non_cond_mem_around_input=False`、`add_all_frames_to_correct_as_cond=False`。
  - `_prepare_memory_conditioned_features` 对非条件帧最多回看固定距离（`max((num_maskmem-1)*stride+2, max_obj_ptrs_in_encoder)` 以内），`obj_ptr` 只回看过去 `max_obj_ptrs_in_encoder-1` 帧；因此在当前帧 `t` 剪掉 `< t - keep`（`keep = max_read_dist + 8`，例如 26）的 `non_cond_frame_outputs` / 旧 `point_inputs` / 旧 `frames_tracked` 键在数学上不可能被后续读取。
  - 每个目标仅在出生帧（尚未跟踪帧，`is_init_cond_frame=True`）调用一次 `add_new_points_or_box` → 进 `cond_frame_outputs`（每轨 cond 数恒为 **1**）；中途框校正只在已跟踪帧（`t in frames_tracked_per_obj` 之后）调用且 `add_all_frames_to_correct_as_cond=False` → 进 `non_cond_frame_outputs`（随窗口剪枝，cond 数不膨胀）。
  - **在线流式调用铁律**：`propagate_in_video` 生成器在启动时固定 `batch_size` 与 `obj_ids`，因此中途新出生目标不能塞进旧的长生成器；必须每帧（或每个小段）以 `start_frame_idx=t, max_frame_num_to_track=1` 新建生成器拉取单帧后关闭（births 先 `add_new_points_or_box` 再 `propagate`；re-prompt 放在该帧 `propagate` 之后以落入 non-cond）。
- **GPU smoke 实测结果（纯合成 36 帧 `640x360` 移动方块 + 第 12 帧第 3 个目标出生，零真实数据触碰）**：
  - 结果 JSON `G:\基准测试\_mot_v2_runs\sam2_s1_smoke_result_v2.json`（SHA-256 **`244C47BF1F55C30B1D6BF17B51F947F57F0138DBE9326CAEBF3487981CC086BC`**）；脚本 `G:\基准测试\_mot_v2_runs\sam2_smoke_scripts\sam2_s1_smoke_v2.py`（SHA-256 `079B73973333A36BB54E7A054B16CED7D91B0D3636936A9EBB1E3A8018E3760A`）。

| 验证项 | 方法 | 实测结果 |
|---|---|---|
| 懒加载像素逐位等价 | `LazyFrameList[k]` 对官方 `init_state` 张量 `torch.equal`（抽样 k=0,1,7,12,35）与 state 键集合全等 | 全部 True |
| B：出生 prompt + 有界剪枝无损 | `LazyFrameList` + `prune_state`（每轨 non-cond 峰值恒 25 条）对官方 `init_state` 无剪枝（non-cond 增长到 35）逐帧掩码 `torch.equal` | 36/36 帧逐位相等（True） |
| C：每 4 帧中途框校正 + 有界剪枝无损 | 同上，加每 4 帧对已跟踪目标做框校正 re-prompt | 36/36 帧逐位相等（True） |
| D：前缀因果一致性（无未来帧泄漏） | 同一全长 `num_frames=36` 懒加载列表，只跑前 24 帧停止，对比前 24 帧与跑满 36 帧的前 24 帧输出 | 24/24 帧逐位相等（True） |
| 分割质量 sanity | 第 0 帧两个框 prompt 的掩码（logits>0）与合成真值框 IoU | 0.9325 / 0.9419 |
| 资源与速度 | 模型加载 0.95 s；峰值 CUDA 显存 3.1977 GiB；每次单帧步进调用（2–3 目标）约 0.24–0.50 s/帧 | 通过 |

- **对 S4 工程设计的直接指导（性能解耦）**：单帧 Python 循环逐对象 `track_step` 成本随活跃轨数线性增长，若在网格搜索的每个关联参数候选上都现场重跑 SAM2 将不可承受。**因此 S4 应采用“预计算因果 SAM2 线索缓存”**：按固定的、不随候选关联权重变化的 prompt 规则（例如仅由检测框或单一冻结参考轨迹出生/更新规则驱动）逐帧因果跑一遍 SAM2，预计算每帧“掩码轨迹框 + 与各候选检测框的 mask IoU / IoA / 掩码质量分”落盘为 G: 盘 `.npz` 线索缓存；仓库内 `SystemMotTracker` 用默认关闭的新开关消费该缓存（关闭时与当前 `SystemMotTracker` `np.array_equal` 逐位等价，单测锁定），关联网格搜索只在极快的 numpy 跟踪器上跑。若做“跟踪器输出实时反馈给 SAM2”的紧耦合版本，单列为独立昂贵实验并在预注册中写明只跑极少量冻结候选。

### 8.4 `mot_v2_reid.py` 中文路径 / 8 位帧名 / 新缓存 meta 修复（1.1.2）

- **根因（两个真实环境硬阻塞 + 一个元数据丢失）**：
  1. DanceTrack `train_dev` 图像实际文件名为 8 位零填充（如 `00000001.jpg`，主会话已核实），而旧 `mot_v2_reid.py` 在 `_FrameCache.get_rgb` 与 `extract_reid_into_new_cache` 两处硬编码 `f"{frame:06d}.jpg"`（png 兜底也 6 位）——直接跑 DanceTrack 必然 `FileNotFoundError`。
  2. 两处都用 `cv2.imread(str(img_path))` 解码——Windows 下 `G:\基准测试\...` 含中文 `基准测试`，`cv2.imread` 返回 `None` 直接抛 `RuntimeError`（与 smoke v1 中 `cv2.imwrite` 静默失败同源）。旧单测只在 ASCII 临时目录写 6 位文件名，未能覆盖这两个条件。
  3. 重嵌入输出 `meta.json` 原先是全新小字典，丢掉了源缓存的 `dataset`/`split`/`det_key`/`det_description`/`has_p3`/`p3_dim`/`has_gmc`/`tf_name` 等键（`load_sequence` 虽不依赖它们，但下游分发工具可能需要）。
- **修复契约（`ai/`、`rust/`、产品 golden 零改动，不涉及双实现等价 P3）**：
  - 新增 `_resolve_seq_frame_paths(seq_dir)`：每个序列目录只扫描一次，按文件整数主干 `int(p.stem)` 建 `1-based 帧号 -> Path` 映射（兼容 6 位、8 位及任意一致零填充的 `.jpg/.jpeg/.png`）；若同一目录出现映射到同一整数的重复主干（如 `1.jpg` 与 `000001.jpg`）立即抛 `ValueError` 拒绝歧义；每帧查找 O(1) 不做逐框文件系统探测。
  - 新增 `_read_bgr_unicode(img_path)`：用 `np.fromfile(str(p), dtype=np.uint8)` + `cv2.imdecode(..., cv2.IMREAD_COLOR)`（与仓库 `benchmark/mot_v2_features.py` 的 `read_frame_bgr` 同一原理），支持非 ASCII 路径且保持顶层无 `cv2` import（`assert_import_clean` 继续通过）。
  - `_FrameCache` 按 `(image_root, seq_name)` 缓存帧映射表；`extract_reid_into_new_cache` 用 `t + 1`（1-based）查表与 Unicode 解码；`meta_out = dict(meta_src)` 后覆盖更新 `schema_version/sequences/seq_meta/source_fingerprints/has_reid/reid_dim/reid_reembed_contract`，保留源缓存元数据键，并在 `reid_reembed_contract` 记录 `frame_lookup` 与 `unicode_safe_decode` 契约字符串。写后原有严格校验（`xyxy/conf/frame_offsets/feat_p3` 与源 `np.array_equal`、`gmc` 全等、`feat_reid` 行数与 L2 范数）保持不变。
  - 代码 SHA-256 变化：`benchmark/mot_v2_reid.py` 由 1.1.0 的 `CC2CEDC6F94921B5FE4B0D46466172C00D264B8582DF7F2FE2425C13AD6B66B4` 变为 `11416354487F132019C9A400F0B01275BE0DF352F98A4B09A824F5E191DD0774`（§6.5 历史段落里的旧哈希为修复前快照，正式训练以本节新哈希为准）。
  - 新增第 5 项单测 `test_unicode_path_and_8digit_frames_reid_train_and_reembed`：在含中文的非 ASCII 目录树下、用 8 位文件名跑 1 epoch CPU ReID 训练（`last.pt` 存在、`best.pt` 不存在、CE/triplet 损失有限）→ 重嵌入新缓存（框/GMC 精确保留、特征 2048 维且 L2 归一、`meta.json` 源 `dataset/split/det_key/has_gmc` 保留）→ 重复数字主干冲突抛 `ValueError`；测试文件新 SHA-256 `B6AE9B64B5A30DC0A366E777F36DFBDC833545FBFDA4A96693CE03F4488D5CE2`。
  - 全套件实测 **2282 passed, 2 skipped**（65.20s，新增 1 项测试、无回归）。
- **S2 训练执行前必须注意的既有代码特性**：
  - `train_reid_sgd` 只把 `manifest_path` 文件哈希嵌入 `last.pt`（`manifest_sha256`），**不自动核对传入超参是否等于 manifest 字段**——S2 运行器必须在调用前逐项断言传入的 `epochs`/`lr`/`weight_decay`/`num_classes_per_batch`/`num_instances_per_class`/`batches_per_epoch`/`triplet_margin`/`img_hw`/`seed`/`min_visibility`/`min_track_frames` 等与 manifest 完全一致。
  - `train_reid_sgd` 的 `num_workers` 参数在函数体内未使用，读图是单进程 `_FrameCache(max_items=32)`：PK 随机跨序列采样使 32 帧 LRU 命中率极低，每批 128 框可能触发约百次 1080p/720p 全帧解码，CPU 解码会成为主要瓶颈。S2 正式训练前先评估加入默认 `io_workers=1`（默认完全保持现有顺序行为）的有序并发解码（`ThreadPoolExecutor.map` 保证按输入顺序产出 RGB 帧，`cv2.imdecode`/`np.fromfile` 不消耗 Python/torch RNG，故后处理增广与 SGD 采样顺序不变），并用 `io_workers=1` 对 `io_workers=4` 在 CPU 短训后 `backbone_state_dict` 逐参数 `torch.equal` 单测锁定等价；相关参数写死进训练 manifest。严禁把 `G:\基准测试\_finetune` 的历史 `best.pt` 用作骨干或任何用途（本模块骨干只用刚下载校验的 D6 `resnet50-11ad3fa6.pth`）。

### 8.5 S3/S4 源码预审补充契约与维护指南（其中 `io_workers` 落地结果见 §9.1）

- **S3 Ultralytics `val=False` 陷阱与零验证训练契约（已逐行核实 `venv` 内 `ultralytics==8.4.148` 源码）**：
  - `trainer.py` 第 628 行 `if self.args.val or final_epoch or ...: self.validate()`：即使 `val=False`，最后一个 epoch 仍会强制验证；随后 `save_model()`（第 800–801 行）按 `self.best_fitness == self.fitness` 写 `best.pt`；训练循环结束后第 675 行还调用 `final_eval()`（第 977–990 行）对 `best.pt`/`last.pt` 再跑验证并 `strip_optimizer`。
  - `data/utils.py` 第 590–599 行强制要求 `data.yaml` 有 `train` 与 `val` 键；`trainer.py` 第 303 行 `_setup_train` 即使 `val=False` 也会 `get_dataloader(val..., mode="val")` 构建 `test_loader`（构建本身会扫描标签缓存，所以 `val` 不能指向空目录或不存在路径）。
  - `EarlyStopping.__call__`（`torch_utils.py:1117`）在 `fitness is None` 时直接返回 `False`（不会早停，固定轮次安全）。
  - **合规零验证实现方式（clean-room 子类，延迟 import ultralytics）**：继承 `DetectionTrainer`，覆写 `validate(self)` 直接返回 `({}, None)`（不调用 `super()`，绝不迭代 `self.test_loader`）并覆写 `final_eval(self)` 为 `pass`；训练参数传 `val=False`、`plots=False`、`save=True`、`exist_ok=False`、`project=<G: 新目录>`、`name=<固定实验名>`、`seed=<固定值>`、`deterministic=True`、`epochs=<固定轮次>`。此时：
    1. 全程零张验证图片被评估，`results.csv` 只含 `epoch,time,train/*loss,lr/*`（`self.metrics={}`）；
    2. `trainer.best_fitness` 全程为 `None` → `best.pt` 与 `last.pt` 来自同一 `serialized_ckpt` 字节缓冲区，训练结束后必须断言 `sha256(best.pt) == sha256(last.pt)` 作为“未按指标选 checkpoint”的密码学证明；
    3. 下游推理只准显式加载 `<project>/<name>/weights/last.pt`（严禁把 `best.pt` 传给任何 `YOLO(...)` 或 `weights=`），并记录 `last.pt` 的 SHA-256（Ultralytics `last.pt` 内含固定最后一轮 EMA 权重与优化器状态，不 strip 以保持保存原貌，直接 pin SHA-256）；
    4. `data.yaml` 的 `val:` 指向同一训练集图像目录（仅为满足加载器构建，且由上面第 1 条保证永不迭代），绝不允许把 `half_val`、`blind_reserved`、MOT20 `test` 或旧 `val` 放进 `data.yaml`。
  - 标签转换契约：严格 `class==1` 且 `conf>0`（MOT 的行人 `conf=1`，distractor/ignore 为 `conf=0` 或 `class!=1`，与 `parse_gt_person_boxes` 一致）；图像按目录实际帧列表排序（DanceTrack 是 8 位名，label 文件名必须与图像 `stem` 完全一致）；像素 `xywh` 先裁剪到图像边界并剔除 `w<=0` 或 `h<=0`，再转归一化 `0 cx cy w h`；图像用同卷硬链接（`os.link`）到 G: 新目录零拷贝（参考 `benchmark/prepare_mot17_yolo.py`），MOT17 只用 7 个 `-FRCNN` 目录（严禁 `-DPM`/`-SDP` 重复 3 份采样）；所有图像/标签/权重/run 全放 G: 新目录，不进 git。
- **S3 `extra_dets` 候选池契约（已逐行核实 `system_tracker.py` 与缓存/评测代码）**：
  - `SystemMotTracker.update(dets, *, gmc=None, dt=1.0, extra_dets=None)` 的 `extra_dets` 必须是 `DetFrame`（不是裸 ndarray），读取 `.xyxy`、`.conf`、`.feat_reid`。若 `extra_dets.feat_reid` 给了非零 L2 特征（用我们的 ResNet50 重嵌入提取），extra 列会正常参与余弦 `d_app`（`no_app_on_low` 不屏蔽 extra）；若未给特征或零向量则外观项完全为 0（只剩几何+conf+`penalty_extra`）。主池与 extra 池 `feat_reid` 维度必须一致（都用 2048 维 ResNet50 特征）。
  - `extract_reid_into_new_cache` 对缓存中所有框（不按 conf 过滤）都计算非零 L2 特征——因此给 extra 池单独建缓存并重嵌入即可获得全量低分框外观（旧 OSNet 构建器对 `conf<0.1` 置零向量，不能照搬其低分零特征缺陷）。
  - **集合差与去重必须在数据侧完成**：tracker 对 main 与 extra 不去重，且 NMS 0.95 池（`dets_95`）与 NMS 0.80 主池（`dets`）来自同一次模型前向时，存活框 `xyxy/conf` 浮点值一致。差集规则必须预先写进 dev 预注册（例如剔除与任一主池框 `IoU >= iou_dedup` 的候选，`iou_dedup` 固定如 `0.99` 或精确坐标 conf 相等规则），不得边跑边拍脑袋改。
  - **缓存存放**：`detections.npz` schema 固定 5 键，不能往里面硬塞第 6 个 `extra` 键破坏 schema 校验。把主池与 NMS 0.95 池分别建成独立 `det_key` 缓存目录（显式指定含 NMS 值与权重的 `det_key`，防止默认 key 不含 NMS 而互相覆盖），保留 `gmc.npz`；在 runner 侧按帧构造 `extra` 的 `DetFrame` 列表后，用一个 15 行的 adapter 包装 tracker（实现 `reset()` 与 `update(dets, *, gmc=None, dt=1.0)`，内部调 `self.t.update(dets, gmc=gmc, dt=dt, extra_dets=self._extra[t])`），即可原样复用 `run_tracker_sequence` / `write_mot_results` / `run_trackeval_for_tags`（`run_tracker_sequence` 本身在 `benchmark/mot_v2_eval.py:39-73` 不支持 `extra_dets` 参数，不改公共文件）。
  - 已知语义（读源码确认）：extra 列不进 `high_ids`/不出生/不进 score_calib/不更新外观 EMA；只参与成熟轨统一池且 `conf>=eff_low`，付 `penalty_extra`（默认 0.4）；GMC 只 warp 已有 track 预测框（不 warp extra 框本身，符合几何定义）；被 extra 匹配上的 track 照常输出且 `score` 取该检测 `conf`。
- **S2 本地验证与文档同步纪律**：
  - S2 ReID 重嵌入缓存输出到新 G: 根目录（如 `G:\基准测试\_mot_v2_cache_trackb\...`，排他创建），`half_dev` 五个条件缓存（`A2_orig/A2_pow18/A2_lin06/A2_pow06/A1_orig`）各自对应一个输出条件缓存目录；`half_dev` 的 `image_root` 传 `G:\基准测试\MOTChallenge\MOT17\train`（缓存只含前 H 帧框，重嵌入按 `t+1` 取前 H 帧图像精确对应，GT 只在 TrackEval 阶段从 `gt_half_dev` 读取）；DanceTrack `train_dev` 的 `image_root` 传 `G:\基准测试\DanceTrack\train_dev`。
  - 本地跟踪/关联/离线后处理选参只用 `train_dev`（20 条）与 `half_dev`（五条件）双 dev 预注册；锚点 `cm_qfix_z1` 与同输入参照复跑并核验历史 txt 哈希/指标差 `0.0`（若改换 L1 新特征底座，锚点对比口径要在预注册中写清“同 L1 新特征下的基线对照”与“旧 L1 历史参照”两种关系，禁止混淆因换输入带来的增益与关联算法本身的增益——同一新 L1 特征下比较关联开关/线索消融才是算法贡献的干净证据）。
  - 本协议及后续步骤每次内容向改动继续递增版本号、更新状态头实测 pytest 数、同步 `PROJECT_BIBLE.md`（§11.2/§16.1/§11.3）与 `docs/mot-v2-tracker-handoff.md` 顶部进度块，跑 Markdown 围栏与 GFM 表格列数检查与 `git diff --check`，显式路径 `git add` 本地提交，不 push。
- **历史 starting kit 措辞统一废止说明**：本协议 §3.2 表格、§3.4/§3.6、§5.1 及 1.4.0 隔离协议 §3.5 中残留的“下载 starting kit 核对”字样，一律以 §7（`starting_kit=None`，三竞赛均实测无 starting kit）与 §8 为准作废；文件清单/dummy 规则按 §7 第 4 条用用户已登录浏览器下载开放下载的公开提交 zip（或参考 TrackTrack `gen_test_file.py`）核验后 pin 进打包预注册。

---

## 10. S2 训练执行与 S3/S4 模块落地记录（1.1.4，2026-12-25）

### 10.1 S2 MOT17 ReID `last.pt` 完成与 DanceTrack `str==Path` 启动前事故的不可变处置

- **MOT17 ReID 已按 v1 不可变 manifest 完整训完（未重训）**：
  - manifest `G:\基准测试\_mot_v2_runs\specs\track_b_reid_train_mot17_manifest.json`（SHA `82F2370C858A1A2A8222C60FF5D66E64E2EDF4E1E05D6FD4FA1DF0AFBEC43973`），代码 commit `abf4303`。
  - 结果记录 `track_b_s2_reid_train_result_mot17.json`（SHA `1FB2CC1D21504BCB7084099672D529FC236423CDEA7AC5E2FFB7177D775C1BBA`）；`last.pt` 路径 `G:\基准测试\_models_trackb\reid_mot17_rn50_e30_p32k4_b80_s20261225\last.pt`，SHA-256 **`5449023C82BC7CB49044F8E3A33D77A795902D4FCCEA10A2CF5FE6C37DF4659D`**。
  - 固定 30 epochs、PK 32×4、`batches_per_epoch=80`（共 **2,400** 优化步，样本类 509 / 样本 89,682 与 manifest 精确一致），耗时 `2,324.6s`；`best.pt` **不存在**，训练中跟踪/TrackEval = **False**，blind 封存前后核验通过。训练日志仅记录 train loss（第 1 轮 CE/triplet = `5.8552/0.3117` → 第 30 轮 `0.0351/0.0223`，仅作训练收敛记录，绝不用于选模）。`last.pt` 内嵌 `manifest_sha256` 与 `pretrained_weights_sha256`（D6）均回读校验一致。
- **DanceTrack 首次启动在训练前断言处失败（零训练副作用，如实记录）**：
  - 失败发生在 `15:22:47`（MOT17 完成后编排器自动拉起第二个域），异常为 runner 第 108 行 `assert str(g) == (...).resolve()`：`str(g)` 是字符串而右侧是 `WindowsPath` 对象，Python 中 `str == Path` **恒为 False**（MOT17 分支两边都是 `str` 故未暴露）。主会话用 frame locals `eval` 复现确认 `types: str vs pathlib.WindowsPath`。
  - **副作用核查**：失败早于 `out_dir.mkdir`、样本采集与任何 GPU 训练——DanceTrack `out_dir` 未创建、无任何权重、无部分 checkpoint；blind 未触碰；已训好的 MOT17 `last.pt` 完好。
  - **不可变 SOP 处置（不改旧文件）**：原 `run_s2_reid_train.py`（SHA `0F2228D6…`）与原 manifest（SHA `562F47DA…`）原样保留不改。新建修正版 runner `run_s2_reid_train_v2.py`（SHA **`C9D9173FB803C5DA3BF1BE8CFEE3FB4910F865D3C86DF1192EBC46A7D8E6DA5B`**，改为 `rel = g.resolve().relative_to(expected_root.resolve())` 后断言 `rel == Path(s)/"gt"/"gt.txt"`，纯 `Path == Path` 结构比较且自带根目录包含性检查）与新 manifest `track_b_reid_train_dancetrack_train_dev_manifest_v2.json`（`open('x')`）。
  - manifest v2 **逐字段硬断言** `train_args`、`collect_args`、`seq_gt_paths`、`seq_image_roots`、`expected_stats`、`out_dir`、`expected_out_dir_name`、`pretrained_weights_sha256` 与被取代 manifest **完全相等**，并写入 `supersedes_manifest_sha256`、`supersede_reason` 与当前干净提交 `git_commit`；`mot_v2_reid.py` SHA 保持 `9751D135…4990` 未变。
  - resume 编排器 `run_s2_resume_dancetrack_and_reembed.py` 只读复用 MOT17 `last.pt` → 用 runner v2 + manifest v2 训练 DanceTrack 30 固定轮次 `last.pt` → 顺序跑完原计划的 **12 份重嵌入缓存**（`reid_mot17_rn50` 与 `reid_dt_traindev_rn50` 各覆盖 D `train_dev` 与 M `half_dev` 5 条件，`reid_s2` 根目录排他创建）→ 写出规范路径 `G:\基准测试\_mot_v2_runs\specs\track_b_s2_reembed_completion.json`（`open('x')`，完整记录 v1 MOT17 与 v2 DanceTrack 两份 manifest/result 路径及 SHA-256）。
  - 该规范完成标记正是预先守候的后台链所等待的信号：**S2b 链**（MOT20 `train` 4 序列 ReID：预检 2,178 身份 / 962,954 样本框，manifest `track_b_reid_train_mot20_train_manifest.json` SHA `4B5BED9A…EC71` 已提前 `open('x')` 写好，固定 30 轮只产 `last.pt`、严禁 MOT20 train 跟踪评测）随后自动训 MOT20 ReID 并生成其 6 份跨域重嵌入缓存（`reid_mot20_rn50` 到 `train_dev` 与 `half_dev` 5 条件）；**S3 链**再等 S2b 完成且 S2/S2b 相关进程全部退出后才启动，GPU 全程单任务串行不重叠。
- **S2 ReID 双 dev 预注册（已备好脚本，在重嵌入完成后、任何 S2 dev 跟踪启动前 `open('x')` 写入并执行）**：
  - 脚本 `G:\基准测试\_mot_v2_runs\s2_reid_dev_scripts\build_s2_reid_dev_prereg.py` 与 `run_s2_reid_dev_prereg.py`（均经 AST 校验；构建器读取 S2 完成清单动态 pin 12 份重嵌入缓存 `meta.json`、源缓存 `meta.json`、两个 `last.pt`、训练 manifest 与 B2 锚点参考 SHA-256）。
  - 15 个 tag 双 dev 共 `15×20 + 15×5×7 = 825` 个跟踪任务：真实旧锚点 `anchor_cm_qfix_z1`（在 `old_osnet512` 上）必须对 B2 历史 **55 个锚点 txt SHA-256 与全部 combined/per_sequence 指标 `diff=0.0`** 完全复现；4 个 B2 固定 `SystemMotTracker` 配置（`l1_w00_n0_m3`、`l1_w00_n1_m3`、`l1_w00_n1_m2`、`l0_w00_n1_m3` 参数逐字取自 B2 预注册）各跑 `old`/`cross`/`in` 三种特征。
  - **`selected_tag` 晋升门**：每个 `sys_tag` 在其 `cross` 特征（D 池用 MOT17 训练的 ReID → 评 DanceTrack `train_dev`；M 池用 DanceTrack 训练的 ReID → 评 MOT17 `half_dev`——**身份不相交跨域，零身份记忆混杂**）对其自身 `old`（`old_osnet512`）配对基线上，须**同时通过 B2 同数值阈值的 8 条硬门**（`mean_seq_HOTA` 增 ≥0.30、5 折胜 ≥4/5、IDSW 严格下降、Frag 不增、COMBINED HOTA/AssA/IDF1 不降；M 5 条件均值 HOTA 不降、M 总 IDSW 不增、`min_A2_HOTA` 不降）。全过才从 `(-round(双域等权 HOTA 增益和,12), D_IDSW, M_IDSW, sys_tag)` 机选并写 `<sys_tag>__cross`，0 过门写 **`selected_tag=null`**。同域 `in` 配对结果与 `ConsensusMotTracker` 跨域结果完整报告但明确标注为**非晋升依据**。

### 10.2 S3 零验证检测器训练模块、三域训练集与预算预注册链

- **仓库新模块 `benchmark/mot_v2_det_train.py`**（顶层纯 stdlib+numpy，`assert_import_clean` 单测锁定无 `torch/cv2/ultralytics` 副作用；SHA-256 `F135FAFE481856156497217B803F693FE79840D31BEF10E72D731F7DD95CB195`）：
  - `FixedLastEpochDetectionTrainer`（由 `build_fixed_last_epoch_trainer_class()` 延迟 import 生成并缓存）：除 `validate()->({}, None)` 与 `final_eval()->None` 外，源码核实发现 Ultralytics `trainer.py:439` 还会在 `_setup_train` 用 `self.validator.metrics.keys + self.label_loss_items(prefix="val")` 预填零占位字典写进 `results.csv`——因此同时覆写 `get_validator()` 返回带 `.metrics.keys=[]` 且被调用即抛错的轻量 stub（被调用即 AssertionError）和 `label_loss_items(None, prefix="val") -> []`，使 `self.metrics` **从第 1 轮起就是 `{}`**。
  - `build_yolo_person_dataset`：按整数文件主干解析帧图（支持 6 位与 8 位）并断言整数帧号精确等于 `1..seqLength`（读 `seqinfo.ini` 尺寸），GT 走 `parse_gt_person_boxes`（`class==1 & conf>0`、默认 `min_visibility=0.2`、像素框裁剪后 ≥2px 过滤）转 `0 cx cy w h`；图像同卷 `os.link` 硬链接（失败回退复制）为 `<seq>__<原名>`，label 文件名与图像 `stem` 严格一致（无目标帧写空 `.txt`）；拒绝 `train_blind/_sealed/half_val` 子串与 `val/test` 路径段、拒绝覆盖已有目录；`data.yaml` 写 `train: images/train` 与 `val: images/train`（别名）。
  - `validate_detector_data_yaml` 硬门：`train` 与 `val` 必须解析为**同一目录**且在 `allowed_train_roots` 内、图像数 == 标签数 == 非零、stem 集合相等；`train_detector_fixed_last_epoch` 强制 `project_dir` 在 G: 盘、`<project>/<name>` 事先不存在（并在 trainer init 后、`trainer.train()` 前断言 `trainer.save_dir == run_dir` 防 Ultralytics 静默改名），固定 `val=False, plots=False, save=True, optimizer=SGD, deterministic=True, seed` 等超参写入 `overrides`；训后自动核验：`sha256(best.pt)==sha256(last.pt)`（若存在；**只哈希字节绝不加载 `best.pt`**）、`validate`/`final_eval` 覆写各只被调 1 次、`last.pt` 内 `epoch==epochs-1` 且 `best_fitness is None` 且 `train_metrics=={"fitness": None}`、`results.csv` 无 val/metrics 列且行数==`epochs` 且每行列数==表头列数。
  - **真实端到端 CPU smoke（`yolo26m.pt` 本地 D5 权重，2 epochs，合成图）全过**：结果 `G:\基准测试\_mot_v2_runs\s3_det_cpu_smoke_result_v2.json`（SHA `5320846DFC2112A2F48C2257CF2BA468D14B7EC53C329B04CFC0C4BFDED84CBB`）：训练耗时 `4.54s`，`best_pt_byte_equal_to_last_pt=True`，`ckpt_train_metrics={"fitness": null}`，`results.csv` 仅 `epoch,time,train/box_loss,train/cls_loss,train/l1_loss,lr/pg0..2` 8 列纯训练列；模块 4 项单测全过。
  - **透明披露（Ultralytics 自带小资产自动下载）**：首次运行 Ultralytics 时其内部自动下载了绘图字体 `Arial.ttf`（约 755 KB）到 G: 盘 `G:\基准测试\_yolo_cfg_trackb\Ultralytics\Arial.ttf`（我们已通过 `YOLO_CONFIG_DIR` 指向该 G: 目录使 Ultralytics 配置/设置文件全部落 G:，不入 E: 仓库也不写用户 `%APPDATA%`）。该字体非数据集也非模型权重，现已本地缓存，后续运行直接复用不再下载。
- **三域 YOLO 训练数据集已构建完成（全在 G: 新目录、硬链接零拷贝、零验证评测、blind 零触碰）**：
  - 汇总清单 `G:\基准测试\_mot_v2_runs\specs\track_b_s3_yolo_datasets_build_v1.json`（`open('x')`，SHA-256 **`68B0D2EFE271A0A49136A5D4951EC19E1F05BDEF43E93C3B825C9F2C9572D946`**），每个 `data.yaml` 均经 `validate_detector_data_yaml` 通过。

| 域 | G: 数据集目录 | 图像数（全硬链接，0 拷贝） | 有效行人标签框 | 来源 GT 规则 |
|---|---|---:|---:|---|
| MOT17 | `G:\基准测试\_datasets_trackb\yolo_mot17_train_7frcnn_v1` | **5,316** | **89,705** | 只用 7 个 `-FRCNN` train GT（无 `-DPM/-SDP` 重复） |
| DanceTrack | `G:\基准测试\_datasets_trackb\yolo_dancetrack_train_dev_20_v1` | **21,597** | **169,332** | 只用 `train_dev` 20 条序列 GT（与 ReID 预检 169,332 框一致） |
| MOT20 | `G:\基准测试\_datasets_trackb\yolo_mot20_train_4seqs_v1` | **8,931** | **964,260** | 只用 `MOT20-01/02/03/05` train GT（比 ReID 多出的 1,306 框来自 ReID `min_track_frames>=4` 短轨剔除，检测器不设轨长过滤，差异合理） |

- **S3 链式编排器（已启动后台守候会话，等 S2b 完成标记且 S2/S2b 进程全退出 + 15s 显存冷却后执行）**：
  - 脚本 `G:\基准测试\_mot_v2_runs\s3_det_scripts\run_s3_det_chain.py`，先写不可变链预注册 `track_b_s3_det_chain_prereg.json`（`open('x')`）再跑**纯合成随机张量** GPU 微基准（`yolo26l.pt`、AMP、SGD，零数据集/零 GT/零 mAP）。
  - 固定预算选参规则（预先写死、只看显存与墙钟）：`imgsz=1280`；`batch` 从 `[4,6,8]` 选合成训练峰值显存 ≤ `12,500 MiB` 的最大者（若连 4 也超 `14,500 MiB` 直接中止不训）；各域 `epochs` 由 `steps_per_epoch = ceil(N_images/batch)` 与实测 `sec_per_step` 按 `est_epoch_s = 1.10 * steps_per_epoch * sec_per_step` 代入 `clip(floor(2700 / est_epoch_s), 8, 20)` 计算；固定 `lr0=0.002, seed=20261225, workers=6, amp=True, close_mosaic=3`。
  - 每域在训练前各写一份 `open('x')` manifest `track_b_det_train_<domain>_manifest.json`，由独立子进程调用 `train_detector_fixed_last_epoch`（每域子进程退出彻底释放显存再下一域），顺序 `mot17_train → mot20_train → dancetrack_train_dev`，基座只用本地 `yolo26l.pt`（`v8.4.0` pin，SHA `9FE3C544…2DB26`），只产并只用 `weights/last.pt`，完成后写 `track_b_s3_det_chain_completion.json`。

### 10.4 S4 因果 SAM2 掩码线索工程与 `SystemMotTracker` 接入（默认关闭逐位等价）

- **仓库新模块与 `SystemMotTracker` 变更**：
  - `benchmark/mot_v2_proto/mask_cues.py`（顶层纯 numpy，scipy 延迟 import；SHA `860CFAF1…6048`）：`box_iou_matrix`、`assign_mask_boxes`（Hungarian 全局一对一匹配 + `min_iou`/`min_cue_score` 过滤，字典按 `track_id` 排序输出，参数预检先于空输入返回）、`blend_geometry_cost`（仅对有匹配掩码框的行做 `(1-mask_mix)*d_kf + mask_mix*(1-IoU(mask_box,det))`，无匹配行原值保留，`mask_mix==0` 直接返回原 `d_kf` 对象，绝不修改输入数组）。
  - `benchmark/mot_v2_dual_pool.py`（纯 numpy + `DetFrame` 类型；SHA `80628875…5CC1E`）：`compute_extra_det_frame`（从同一前向的 `pool95` 按 `max IoU(main) < dedup_iou_thr` 去重生成 `extra_dets` `DetFrame`，严格保留 `pool95` 行序并同步切片 `feat_reid` 特征行）与 `run_tracker_with_cues`（`extra_frames` 与 `mask_cue_frames` 都 `None` 时**直接委托原 `run_tracker_sequence`** 保证与任何 tracker 兼容且逐位一致；有通道时按 `SystemMotTracker.update` 签名传参，输出格式化与 `im_clip` 规则与 `run_tracker_sequence` 相同，单测对拍验证）。
  - `benchmark/mot_v2_proto/system_tracker.py`（新 SHA `97B24A2B32E81F2CD1CC9CDA10DFDC4F430E2311B8292C6E64918E87F582C68F`）：`SystemMotConfig` 新增 `mask_mix=0.0`、`mask_assign_min_iou=0.05`、`mask_min_cue_score=0.0`（均默认关闭/安全）；`update(..., mask_cues=None)` 只在 `mask_mix > 0` 且 `mask_cues` 非空时，于第 2 步 KF predict 之后、关联匹配之前对**全部 `prev_tracks` 一次性**做 Hungarian 分配（避免同一掩码框被成熟池与新轨池重复认领），并在 `_build_cost` 的 `d_geo` 之后按行凸组合；`gate` 仍用原 KF IoU 门，`reset()` 清空 `_track_mask_boxes`。
  - **逐位等价铁证**：改代码前先落盘 `pre_s4_system_tracker_baseline_snapshot.npz`（5 组配置 × 3 条含 GMC/extra 的 40 帧序列 = 600 帧基准输出）；改后由 `verify_pre_post_s4_bitwise.py` 对每帧跑两组（不传 `mask_cues` 的默认配置、显式传 `mask_cues` 但 `mask_mix=0.0`）共 **1,200 次 `np.array_equal` 对拍全部通过**。新增单测 `test_mot_v2_system_mask_mem.py`（3 项）+ 原有 `system_tracker` 12 项全部通过；4 个新模块新增 **16 项单测**（S3 4 + mask_cues 4 + dual_pool 5 + mask_mem 3），全套件 **2299 passed, 2 skipped**。
- **S4 SAM2 因果推理进阶验证与算力适配实测（重要工程记录）**：
  - **动态对象退役/重生 smoke 全过**（`sam2_remove_rebirth_smoke_result_v1.json`，SHA `45B5E66D…E531`）：官方 `remove_object`（`need_output=False`）在“多对象中移除”和“最后一个对象移除触发 `reset_state` 后再加新对象”两种分支下均能正确处理，且 `reset_state` 保留 `images`（我们的 `LazyFrameList` 实例未被替换）与 `num_frames`；每轨 `cond` 峰值恒 **1**、`non-cond` 峰值恒 **25**；含移除/重生操作的前 40 帧与全长 60 帧的前 40 帧 **逐位相等（`prefix40_bitwise_equal_full=True`）**。但若策略改成“参考轨一帧没输出就立刻删、下帧回来又新出生”，会因 `cond` 帧无限累积且 `max_cond_frames_in_attn=-1` 导致注意力开销爆炸（实测 GPU 95% 但功率低、CPU 占用异常）——因此 S4 固定参考驱动策略采用**宽限桥接**（`retire_gap_frames=10` 内纯靠 SAM2 记忆传播不删不 prompt，超过宽限才退役且退役 ID 不重复出生）。
  - **PyTorch 构建无 FlashAttention 与必须开启 BF16 autocast（实测根因）**：profiler 实测未开 autocast 时 SAM2 走 FP32，SDPA 选中 `fmha_cutlassF_f32..._sm80`（单次 attention 16.5ms，占 CUDA 时间 61.9%），线性层走非 TF32 `magma_sgemm`；强制测试 `FLASH_ATTENTION` 报 **`Torch was not compiled with flash attention`**（当前 `venv` 的 `torch 2.11.0+cu128` 编译时未带 FlashAttention，**严禁为此改动/升级 E: `venv` 任何包**），cuDNN SDPA 默认 runtime disabled（可 `enable_cudnn_sdp(True)` 开启但实测提速有限）。**不开 BF16 直接跑 FP32 慢约 6 倍**；开启官方标准 `torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16)`（并开 TF32）后，`track_step` 每对象帧边际成本约 ~40ms，B=4 窗口约 194ms/帧且峰值显存仅 ~1.15 GiB。
  - **批量窗口 cohort 传播方案（G: 盘库 `sam2_batched_cohort.py`）**：按固定窗口 `W=30` 帧，从冻结参考 tracker（参数固定取 B2 `l1_w00_n1_m3`，与候选关联参数无关）在该窗口首帧 `t0` 的活跃参考框中选最高分前 `B_max=4` 个作为一批，调用 `predictor._run_single_frame_inference`（内部原生批量 `track_step`）一次完成该批初始化（共享一个 `cond` 帧 `t0`），后续 `t0+1..t0+W-1` 每帧一次批量调用传播；共享 `cohort_output_dict` 用有界非条件剪枝（`keep_noncond=24`），GPU 状态常驻显存。**锚点帧 `t0` 本身不输出掩码线索**（只输出 `t > t0` 的传播帧），确保每一条线索都是纯时序传播预测、不含当帧参考框自证；跨窗口重新按参考框取批（`SystemMotTracker` 每帧按 IoU 将掩码框分配给内部轨道，不依赖 SAM ID 跨窗口延续）。
  - 批量方案实证（同为 BF16 autocast 对比）：与官方逐对象循环掩码平均 IoU **0.999625**、最小 IoU **0.9861**；同批处理只跑到第 12 帧停止 vs 跑满 22 帧的前 12 帧 **逐位相等（`torch.equal`）**。全量 `train_dev`（21,597 帧）在 `B_max=4` 下估算约 **70 分钟**、`half_dev`（2,657 帧）约 **9 分钟**，作为后台 GPU 队列任务预计算到 G: 盘 `.npz`（`xyxy/conf/frame_offsets` 与检测缓存同布局，`frame_offsets` 帧长 `L+1`，`t0` 帧 `offsets` 增量为 0），后续 S4 关联网格搜索只在 numpy `SystemMotTracker` 上消费缓存（不重跑 SAM2）。
  - **S4 预计算调用的 BF16 一致性约定**：正式 S4 线索缓存批量脚本必须在同一 `torch.autocast("cuda", dtype=torch.bfloat16)` + TF32 设置下生成（与上述验证脚本一致），job manifest 固定 `window_len=30, max_cohort_objects=4, min_mask_area_px=16, keep_noncond=24` 与 `ref_sys_params`（B2 `l1_w00_n1_m3` 原参数）及输入缓存/图像根，杜绝运行中途改变窗口参数。

### 10.3 YOLO26 双 NMS 候选池三条源码铁律（已实测验证）

1. **必须显式 `model.end2end = False`（用 `DetectionModel` 官方 property setter，同时把底层 head `end2end` 置 False）**：`non_max_suppression` 开头判断 `if prediction.shape[-1] == 6 or end2end:` 走端到端分支，**该分支只按 `conf_thres` 过滤、完全忽略 `iou_thres`**！设置 `model.end2end=False` 后 `Detect.forward` 走 `one2many` 分支解码（`nc=1` 时返回 `(B,5,A)` BCN 张量）并跳过 end2end `postprocess`，传入 `non_max_suppression(..., iou_thres=..., nc=1, end2end=False)` 才真正进入 IoU-NMS。
2. **`non_max_suppression` 会原地改写输入张量前 4 列**：内部 `prediction = prediction.transpose(-1,-2)` 是原张量视图，`prediction[..., :4] = xywh2xyxy(...)` **原地改写了调用者传入的 `raw`**！两次 NMS 若直接传同一个 `raw`，第二次会把已是 `xyxy` 的坐标再当 `xywh` 转一遍——实测曾导致荒谬的 `n80=109` 却 `n95=52`。修复：两次调用各传 **`raw.clone()`**（互不共享存储，实测主池框在 `pool95` 中最大 IoU 全为 **1.0**）。
3. **NMS 放在 `torch.inference_mode()` 上下文块内执行**：在 `inference_mode` 内创建的张量（即使块内 `.clone()`）仍是 inference tensor，拿到块外做 NMS 的原地赋值会抛 `Inplace update to inference tensor outside InferenceMode is not allowed`；把前向与两次 `raw.clone()` NMS 都放在同一个 `with torch.inference_mode():` 块内即可零报错执行。
- 预处理方法：官方 `LetterBox(new_shape=(imgsz,imgsz), auto=False, scaleup=True, stride=32)`（**方形居中 pad 114**，`auto=True` 只做 stride 对齐不补方形）+ BGR→RGB `/255` + `ops.scale_boxes` 还原到原图像素坐标并裁剪，保持 `w>=1,h>=1` 并按 `(-conf,x1,y1,x2,y2)` 规范排序。真实 MOT17 train 图（`yolo26s.pt` 验证）实测 `n80=109`、`n95=238`、`extra=129`（`238-109=129` 精确），extra 框置信度为被 0.80 NMS 抑制的 `0.66/0.63/0.60` 等中低分重叠候选。
- S3 开发集缓存构建脚本 `G:\基准测试\_mot_v2_runs\s3_det_scripts\build_s3_det_dev_caches.py` 已备好（AST 通过）：**只跑允许 dev**（`half_dev` 前 H 帧与 `train_dev`），**绝不提前推理任何官方 test 图像**（官方 test 前向推理留到 B3 系统配置在 dev 冻结之后按预注册一次性执行）。新检测器池配目标域 ReID（MOT17 检测配 MOT17 ReID `last.pt`、DanceTrack 检测配 DanceTrack `train_dev` ReID `last.pt`），这样与 S2 已生成的“旧检测框 + 同一目标域 ReID”缓存对比可**单独隔离检测器框升级的贡献（ReID 模型保持完全一致）**；`A2` 四条件仅对 `conf` 按原公式变换而特征只重嵌入一次，`A1_orig` 沿用官方公开 FRCNN 框重嵌入同一 ReID 保持跨检测器第五条件；`pool95` 重嵌入也生成各条件对应 `conf` 变换版本供 `extra_dets` 同尺度消费。

### 10.5 官方提交 zip 打包器与上传候选防呆门（1.1.5）

- **仓库新模块 `benchmark/mot_v2_submission_pack.py`**（顶层纯 stdlib `hashlib/math/re/zipfile/pathlib` + 类型注解，无第三方重依赖；单测 `assert_import_clean` 锁定；测试 `tests/test_mot_v2_submission_pack.py` 4 项全过）：
  - `format_and_validate_rows`：行按 `(frame, track_id)` 排序，显式执行 `min_box_area` 与 `max_aspect_wh` 过滤并分别计数（官方明文“所有行都会被计入”，过滤必须由我们在输出端完成）；输出行格式与 `benchmark.mot_v2_eval.write_mot_results` **逐字节一致**（单测直接调用 `write_mot_results` 对比 `bytes` 完全相等：`<frame>,<id>,<left:.2f>,<top:.2f>,<width:.2f>,<height:.2f>,<conf:.4f>,-1,-1,-1\n`）。
  - `validate_mot10_text` 严格逐行校验：禁空行/空白行，恰好 10 列，`frame`/`id` 非负整数字面量且 ≥1，坐标/conf 全部 `math.isfinite`，宽高 >0（含格式化到 `.2f` 后不得变成 0），尾三列精确等于 `-1,-1,-1`，`frame` 升序非降。
  - `build_submission_zip`：排他 `open('xb')` 拒绝覆盖；`expected_real_members` 与输入真实结果键集合必须精确相等，`expected_real_members` 与 `expected_dummy_members` 必须无交集无重复且全部为根目录纯 `.txt` 文件名（禁 `/`、`\`、`.` 前缀、`..`）；成员集合与输入不完全匹配时**在创建 zip 文件之前**抛 `ValueError`；成员按字典序固定顺序写入并固定 `ZipInfo.date_time=(2026,1,1,0,0,0)`、`create_system=3`、`external_attr` 与压缩参数——**同一输入两次打包 zip 文件字节完全相同、SHA-256 完全相同**（单测验证）；写后重新只读打开 zip 做 `namelist` 集合/数量/无重复核验、`testzip()` CRC 校验、逐成员字节回读全等与逐成员 `validate_mot10_text` 复检，输出 `zip_sha256`、`expected_members_sha256` 与逐成员统计报告。
  - 成员清单助手（仍需以上传前真实参考包核验后 pin 进上传预注册）：`mot17_member_names` 支持 `42_all_suffixes`（21 个 test 编号三后缀 real + 21 个非 test 编号 dummy）、`21_test_ids_all_suffixes`（21 个 test 三后缀）、`7_frcnn_only`；`mot20_member_names` 支持 `8_all`（`04/06/07/08` real + `01/02/03/05` dummy）与 `4_test_only`；DanceTrack 直接传 35 个 test `seq_name + ".txt"` 作为 `expected_real_members`、`expected_dummy_members=[]`。
  - **`prepare_upload_candidate_pack` 上传候选防呆门**（本函数也绝不执行上传）：强制要求 `dummy_rule_verified_from_public_reference=True`，强制要求提供 `public_reference_zip_path` 且实测文件 SHA-256 == `public_reference_zip_sha256`（用户从已登录浏览器 `结果` 页下载并只读核对过的公开预测提交 zip；只读其成员名列表，不绕过鉴权、不解压外泄、绝不含 GT），并把参考 zip 路径/SHA/成员数/成员名集合哈希写进报告；返回报告显式写 `upload_performed=False` 与 `upload_authorized_by_this_function=False`，提示下一步还须写 `open('x')` 上传预注册并取得用户对该次上传的单独明确同意。
- **四级后台 GPU 队列与守护会话状态（记录时点 2026-12-25 ~15:35）**：
  - 运行中：S2 resume 编排器（DanceTrack ReID v2 训练 → 12 份重嵌入 → 写规范 `track_b_s2_reembed_completion.json`；MOT17 `last.pt` 只读复用未重训）。
  - 守候中（按顺序自动接力，绝不并发抢 GPU）：S2b MOT20 ReID 链（等 S2 标记 → 训 MOT20 ReID `last.pt` + 6 份跨域重嵌入）→ S3 检测器链（等 S2b 标记与 S2/S2b 进程退出 → 合成微基准按预注册显存/墙钟规则定 `batch`/`epochs` → 顺序训三域 `yolo26l` 检测器 `last.pt`）→ Post-S3 总队列（等 S3 标记与 S3 进程退出 → Stage A 构建 S3 允许 dev 双 NMS 缓存 → Stage B0 跑 S4 35 帧冒烟 fail-fast → Stage B1-D 跑全量 `train_dev` 20 序列 S4 掩码线索 → Stage B1-M 跑全量 `half_dev` 7 序列前 H 帧 S4 掩码线索，全部独立子进程与 pin 哈希自验）。
  - **操作纪律**：后续接管者先查 `Get-CimInstance Win32_Process` 与 G: `specs` 标记文件再行动，**严禁重复启动上述链**；冻结 `mot_v2_reid.py`、`mot_v2_cache.py`、`mot_v2_types.py`、`mot_v2_det_train.py`、`system_tracker.py` 直到引用它们的 pin 运行全部完成；受控树改动后立即测试提交保持 `dirty == ""`（S3 每域子进程启动时断言受控树干净）。

### 10.6 S2 ReID 训练全完成与跨域配对双 dev 预注册实测结果（1.1.6，如实归档）

- **两个目标域 ReID `last.pt` 与 12 份重嵌入全部完成**：
  - DanceTrack `train_dev` ReID `last.pt`（v2 runner + manifest v2，commit `d8d4eb72d7675f9b574db7637d0bcf68ff1b11a6`）：路径 `G:\基准测试\_models_trackb\reid_dancetrack_train_dev_rn50_e30_p32k4_b80_s20261225\last.pt`，SHA-256 **`D6DA093525B231483A7D0ACDA48AFB510F2536C9D1C1A06E0AFD874487AFE1B2`**；固定 30 epochs / 2,400 steps，耗时 `1,644.62s`（约 27.4 分钟），`best.pt` 不存在、训练中零跟踪/TrackEval；train CE/triplet 首末轮为 `4.603/0.370 → 0.216/0.104`（仅训练损失记录）。
  - manifest v2 SHA `2AFA368958A23BB3BDC618F471CCFEFB51BEC686264E6B12950A9564A861A1B0`（`supersedes` 原 `562F47DA…`）；resume 编排器耗时 `3,170.8s` 完成 DanceTrack 训练与全部 **12 份重嵌入**并写出规范标记 `G:\基准测试\_mot_v2_runs\specs\track_b_s2_reembed_completion.json`（16:21:49 落盘，原守候的 S2b MOT20 ReID 链在 `16:22:01` 被自动唤醒并于 `16:22:03` 通过预检开始 MOT20 固定 30 轮训练，全程 GPU 串行无重叠）。
  - 重嵌入规模：D `train_dev` 每变体 `296,740` 个检测行全部获得 L2 归一 2048 维非零特征（MOT17 ReID 特征目录 `reid_mot17_rn50`、DanceTrack ReID 特征目录 `reid_dt_traindev_rn50` 均在 `G:\基准测试\_mot_v2_cache_trackb\reid_s2\` 下，排他创建）；M `half_dev` 的 4 个 A2 条件各 `113,689` 行、`A1_orig` 公开检测池 `36,836` 行；全部通过 `xyxy/conf/frame_offsets/feat_p3/gmc` 与源缓存逐位相等写后校验。
- **S2 ReID 双 dev 预注册（先写预注册后跑、一次性运行）**：
  - 预注册 `G:\基准测试\_mot_v2_runs\specs\track_b_s2_reid_dev_prereg.json`（`open('x')`，SHA-256 `95FAE9A9F9B217CA4DC187072AA2157B8D6E254A98368EE8F884AF8AD61F3162`）；运行目录 `G:\基准测试\_mot_v2_runs\track_b_s2_reid_dev`（排他创建，总耗时 `387.22s`，退出码 `0`）。
  - **完整性铁证全过**：旧 OSNet 特征上的真实锚点 `anchor_cm_qfix_z1` 的 **55 个序列×条件输出 txt SHA-256 与 B2 历史逐字节一致**（D 20 + M 35），`combined` 与 `per_sequence` 指标最大绝对差 **`0.0`**；盲测 41 缓存文件/封存清单/密封 GT zip 容器哈希前后不变，代码/参考 pin 哈希前后不变（`integrity_report.json` SHA `8E0779AB185416A20144493FBE2A4D7E89CD6A4B2D0723AE2A7E953953442AC6`）。
  - **产物哈希**：`selection.json`（`"selected_tag": null`）SHA-256 **`29814D2BD3562BCCD23CB610D675964470B5F49121B62C037F31BA27365A04BB`**；`ranking.json` SHA `B220127972553C1ED6432A1C4C8AD6C8B8EEF42510C82D6B796F514E071EFEA3`；`metrics_d.json` SHA `5D6D2787ABEB03DD865B0631D7C8CC8D312BC83F3BCE55290B90E1C5BD2DE617`；`s2_reid_dev_report.md` SHA `D1D48CEA34AF2AFEA9546078E401B3904B3A4D0A3E13C18F6D189D0B322AD260`。

**（A）跨域身份不相交配对主门结果（D 用 MOT17 ReID、M 用 DanceTrack ReID，与同 `sys_tag` 的 `old_osnet512` 配对）：0 / 4 通过，`selected_tag = null`。**

| `sys_tag` | D COMBINED HOTA old→cross | D meanSeqHOTA old→cross (Δ) | D 5 折逐折 Δ | D AssA Δ | D IDF1 Δ | D IDSW old→cross | D Frag old→cross | M meanHOTA5 Δ | M minA2 Δ | M IDF1_5 Δ | M 总 IDSW old→cross | M 总 Frag Δ | 未过门编号 |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| `l1_w00_n0_m3` | 47.097→47.613 | 44.575→44.944 (+0.368) | +0.30, −0.22, +0.65, +2.01, −0.90 | +0.674 | +0.636 | 1579→1542 (−37) | 3057→3078 | +0.366 | +0.341 | +0.670 | 764→695 (−69) | −107 | d2, d4 |
| `l1_w00_n1_m3` | 46.914→47.528 | 44.419→45.156 (+0.737) | −3.68, −0.75, +1.26, +5.96, +0.89 | +0.947 | +1.074 | 1666→1597 (−69) | 3161→3122 | +0.162 | −0.248 | +0.352 | 766→759 (−7) | −9 | d2, m3 |
| `l1_w00_n1_m2` | 46.804→47.483 | 44.336→44.845 (+0.510) | −3.02, +0.43, +1.15, +3.79, +0.21 | +0.987 | +1.330 | 1740→1671 (−69) | 3241→3186 | +0.013 | −0.273 | +0.164 | 860→843 (−17) | −15 | m3 |
| `l0_w00_n1_m3` | 47.178→**47.904** | 43.902→44.968 (+1.066) | +0.44, +0.54, −0.47, +3.29, +1.53 | +0.884 | +1.039 | 1462→1448 (−14) | 3116→3112 | +0.084 | +0.053 | +0.220 | 693→712 (+19) | −39 | m2 |

（门编号：`d2` = 5 折折均值 HOTA 胜旧特征 ≥4/5；`d4` = D Frag 不增；`m2` = M 五条件总 IDSW 不增；`m3` = M 的 A2 四条件最小 HOTA（`min_A2_HOTA`）不降。）

**（B）同域 `in` 结果（非晋升依据，仅作身份记忆通胀的实证警示，绝不作为跨域泛化证据）**：

| `sys_tag` | D COMBINED HOTA (in) | D IDF1 (in) | D meanSeqHOTA Δ(in−old) | D IDF1 Δ(in−old) | D IDSW Δ(in−old) |
|---|---:|---:|---:|---:|---:|
| `l1_w00_n0_m3` | 53.210 | 56.289 | +6.141 | +7.460 | −316 |
| `l1_w00_n1_m3` | 53.142 | 55.842 | +6.258 | +7.769 | −355 |
| `l1_w00_n1_m2` | 52.957 | 55.345 | +6.177 | +7.716 | −401 |
| `l0_w00_n1_m3` | 50.802 | 52.810 | +3.967 | +4.356 | −165 |

- **诚实结论与机制分析（可作论文方法论/消融讨论素材）**：
  1. **跨域泛化方向一致正向**：即使跨域 ReID 在目标池上没有见过任何目标序列身份（零身份记忆混杂），4 个固定 `SystemMotTracker` 配置在 D 池上 `mean_seq_HOTA`、`AssA`、`IDF1` 和 **D IDSW 下降**四项**全部同时向好**（D COMBINED HOTA 也 4/4 上升 +0.5~0.73），在 M 池上 `mean_cond_HOTA_5`、`mean_IDF1_5`、`total_Frag` 三项也 **4/4 全部向好**（M Frag 全部下降）。这说明 ResNet50 `last.pt` 训练出的外观特征比 OSNet-x0.25 具有更好的跨域身份区分力，`l0_w00_n1_m3` 跨域 D HOTA 达 `47.904`（比旧 OSNet 同格 `47.178` 高 `+0.726`、比 B2 锚点 `47.018` 高 `+0.886`，但仍低于 `tt_mot_fixed` `48.792`）。
  2. **严格 8 门未过（0/4）的原因**：严格 Pareto 门要求 5 折中 ≥4 折胜、IDSW/Frag/M `min_A2` 全部同时不降。未过集中在三点：① **折间方差大**（部分配置有单折 −3.0~−3.7 而另一折 +3.3~+6.0，折胜仅 3/5）；② 对 M 的 **分数幂次变换条件 `pow18` 敏感**（如 `l1_w00_n0_m3` 在 M 的 `pow18` 条件 −0.203、`A2_orig` −0.253，而 `pow06` +1.776、`lin06` +0.332——新 ReID 余弦相似度分布尺度/锐度与旧 OSNet 不同，固定 `w_app=0.5`/`w_conf=0.1`/`init_match_thr` 未对新特征分布重新校准，在不同分数缩放/置信阈值组合下表现不均）；③ 个别格在 M `minA2`（−0.25 左右）或 M 总 IDSW（+19）上出现小幅权衡。
  3. **核心方法论警示（务必写进论文防自欺）**：**在 ReID 训练所用的同一批 train 序列上直接测跟踪/IDF1（同域 `in` 行），会因身份分类/特征学习记住了序列内身份而严重虚高（D HOTA 虚涨达 +6.1、IDF1 虚涨 +7.7，而真实跨域身份泛化增益只有 +0.4~1.1）**。同域 train 序列 dev 分数不能外推到官方未见 test 序列；**评估目标域 ReID 对官方 test 的迁移收益，必须以身份不相交跨域对或官方 test 一次性冻结验收为准**。后续 S3（同 ReID 下换强检测框）与 S4（同输入下同参数下只切 `mask_mix`）将继续严格预注册在允许 dev 验证，绝不把 `in` 虚高数字或任何未过门配置拿去试跑盲测/已暴露集。
  4. **当前路由状态**：按本预注册规则 `selected_tag=null`（S2 单独换 ReID 不直接晋升冻结里程碑）。这不阻塞已获用户批准的 Track B 系统路线 S3（强检测器 `last.pt` 与双 NMS `extra_dets`）与 S4（因果 SAM2 掩码记忆）各自的预注册 dev 实验；所有后续实验继续固定小网格、预先写门、不过门如实记 `null`。`l1_w00_n0_m3`/`l0_w00_n1_m3` 等未过门配置同样严禁直接拿去跑 `blind_reserved`、`half_val`、MOT20 train 或旧 DanceTrack `val`。

### 10.7 后续 S3/S4 双 dev 预注册的标准一键执行路径（脚本均已备好并 AST/预检验证）

- **统一运行器**：`G:\基准测试\_mot_v2_runs\unified_dev_scripts\run_unified_dev_ablation.py`（支持任意候选各自的 `main` 缓存、`extra` 候选池缓存与 `dedup_iou_thr`、预计算因果 SAM2 掩码线索 `.npz` 目录；`extra` 与 `mask` 均无候选直接委托 `run_tracker_sequence` 保证逐位一致；带 `--validate-only` 预检模式已在真实元数据上实测 1.77s 全过且不创建 `run_dir`）。任何完整运行都强制：55 个 B2 旧特征锚点 txt SHA-256 与 B2 历史逐字节一致且指标差 `0.0`、pin 文件前后哈希不变、blind 封存前后核验、运行目录事先不存在、顶层产物 `open('x')`；`selection.json` 无过门写 `selected_tag=null`。
- **S3 检测器消融（当 `track_b_s3_dev_dual_nms_caches_manifest.json` 出现后执行，全程纯 CPU）**：
  1. 运行 `python -B -X utf8 G:\基准测试\_mot_v2_runs\unified_dev_scripts\build_s3_det_dev_prereg.py`（`open('x')` 写 `track_b_s3_det_dev_prereg.json`：4 个固定 `SystemMotTracker` × `oldboxes / newdet_only / newdet_plus_extra` + B2 锚点共 13 tag；`newdet_only` 与同 ReID 的 `oldboxes` 配对隔离检测框升级贡献，`newdet_plus_extra` 为次要描述角色；预先固定晋升门 `D meanSeqHOTA ≥ +0.20`、`折胜 ≥3/5`、`M meanHOTA5 ≥ +0.10`、`D IDSW 增幅 ≤2%`，`blind_nomination_allowed=False`）。
  2. 用 G: Python 读取 prereg SHA-256 后先运行统一运行器 `--validate-only`（全部缓存、`feat_reid` 维度一致、`run_dir` 不存在、pin 全过才允许正式跑），再运行完整模式。运行几分钟内不要改动其 `code_pin_sha256` 文件。
- **S4 掩码线索消融（当 Post-S3 队列写出 `track_b_s4_cue_full_d_manifest.json` 与 `track_b_s4_cue_full_m_manifest.json` 后执行，全程纯 CPU）**：
  1. 运行 `build_s4_mask_dev_prereg.py`（固定输入为 S3 新检测框+目标 ReID，固定两个 B2 配置 `l1_w00_n0_m3`、`l1_w00_n1_m3`，固定 `mask_mix ∈ {0.25, 0.40}` 对各自 `mask_mix=0` 配对比较共 7 tag，pin 全部 45 个 `.npz` 线索文件与摘要哈希；预先固定门 `D meanSeqHOTA ≥ +0.15`、`折胜 ≥3/5`、`M meanHOTA5 ≥ +0.08`、`D IDSW 增幅 ≤2%`）。
  2. 同样先 `--validate-only` 再正式运行，如实记录 `selected_tag` 或 `null`。

### 10.8 R3 身份干净跨域 ReID 关联代价校准预注册（8 格固定面板，0/8 `selected_tag=null` 与防过拟合停止线）

- **动机与严格口径**：S2 显示跨域 ReID 的 AssA/IDF1/IDSW 方向普遍向好，但固定代价权重未适配新余弦相似度分布。R3 在**身份不相交 `cross` ReID 特征**（D 池用 MOT17 训练的 ReID、M 池用 DanceTrack 训练的 ReID，两个池的身份在 ReID 训练中均完全未见，调跟踪器权重不存在身份记忆泄漏）上测试单一小全因子网格 `w_app {0.5,0.7} × normalize_cost_weights {False,True} × init_match_thr {0.70,0.80}`（`l1_w00_n0_m3` 公共底参，`w_iou=0.5, w_conf=0.1, w_angle=0, min_track_len=3`），加 1 个真实 `anchor_cm_qfix_z1`（跑旧 `old_osnet512` 特征作基线锚点）共 **9 个 tag（495 个跟踪任务）**。
- **预注册与运行证据**：
  - 预注册 `G:\基准测试\_mot_v2_runs\specs\track_b_r3_cross_reid_calib_prereg.json`（`open('x')`，SHA-256 `E5C80D47FFE5C53FB252E11139D9A528AFE3D17159858757243D61F5BE6CF4F0`），正式运行前先跑 `--validate-only` 预检全过（2s）。
  - 运行目录 `G:\基准测试\_mot_v2_runs\track_b_r3_cross_reid_calib`（排他创建，退出码 `0`，总耗时 `302.99s`）。**晋升门为完全未放宽的 B2 原 8 门（对实时运行的旧特征 `cm_qfix_z1` 锚点）**，并单独报告 D 池对 `tt_mot_fixed` 的 P3 式四指标压制标志（`tt_mot_fixed` 从 B2 pin 的 `dancetrack_train_dev_initial_reference/metrics.json` 读取 `HOTA 48.792 / AssA 33.698 / IDF1 48.993 / IDSW 1401 / Frag 2656`）。
  - **完整性铁证全过**：55 个 B2 锚点 txt 逐字节一致、combined/per_sequence 指标最大差 `0.0`、代码/参考 pin 前后不变、盲测封存哈希前后不变（`integrity_report.json` SHA `66E4FFFAB654ABD9D5A723C0E92C0A68D707E8CA340C7AC66E2314A0241759A0`）。
  - **产物 SHA-256**：`selection.json`（`"selected_tag": null`、`"blind_candidate": null`）**`47BCA95F6D33C5C6C1BA0EECE3B142A5A0B8AB678BB0508E64D40A36DCF3B1A6`**；`ranking.json` `0CDB4723B0C72FEC38FB7404D692A33713D266DC86C43FDEB53AF71CCFD531F3`；`r3_cross_reid_calib_report.md` `773BAF6CE3FCFFD451369EFDB01C1767F678BCEC71CF822CAD5EDB6844314EBA`。
- **全部 8 个候选与锚点结果（按 D `mean_seq_HOTA` 降序；Δ 均相对同表旧特征锚点）**：

| tag | D HOTA | D meanSeqHOTA (Δ) | D 折胜(/5) | D AssA (Δ) | D IDF1 | D IDSW | D Frag | D 压制 tt? | M meanHOTA5 (Δ) | M minA2 (Δ) | M 总 IDSW | 未过门 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `c_w07_n1_t070` | **48.627** | 45.674 (+1.536) | 3 | +2.190 | **50.354** | 1679 | 3224 | False | 52.845 (−0.265) | 51.446 (−0.308) | 805 | d2, d3, d4, m1, m3 |
| `c_w07_n0_t070` | **48.128** | 45.324 (+1.187) | **4** | +1.441 | **50.137** | **1508** | **3076** | False | **53.271 (+0.161)** | 51.296 (−0.458) | **664** | **仅 m3** |
| `c_w05_n1_t070` | 47.528 | 45.156 (+1.018) | 4 | +0.713 | 49.147 | 1597 | 3122 | False | 53.072 (−0.038) | 51.288 (−0.466) | 759 | d3, m1, m3 |
| `c_w07_n1_t080` | 47.661 | 45.144 (+1.006) | 3 | +1.202 | 50.011 | 1912 | 3336 | False | 52.473 (−0.637) | 50.549 (−1.205) | 915 | d2, d3, d4, m1, m2, m3 |
| `c_w07_n0_t080` | 47.706 | 45.123 (+0.985) | 3 | +1.013 | 49.669 | 1664 | 3187 | False | 53.021 (−0.089) | 51.302 (−0.452) | 766 | d2, d3, d4, m1, m3 |
| `c_w05_n0_t070` | 47.613 | 44.944 (+0.806) | 3 | +0.797 | 49.465 | 1542 | 3078 | False | 53.119 (+0.009) | 51.426 (−0.328) | 695 | d2, d3, m3 |
| `c_w05_n0_t080` | 46.953 | 44.720 (+0.583) | 4 | +0.159 | 48.967 | 1810 | 3215 | False | 52.708 (−0.403) | 51.370 (−0.384) | 856 | d3, d4, d5, m1, m2, m3 |
| `c_w05_n1_t080` | 47.183 | 44.488 (+0.351) | 3 | +0.440 | 49.125 | 1906 | 3309 | False | 52.291 (−0.820) | 50.652 (−1.102) | 931 | d2, d3, d4, m1, m2, m3 |
| `anchor_cm_qfix_z1`（旧特征） | 47.018 | 44.137 (0) | — | — | 47.376 | 1520 | 3142 | — | 53.110 (0) | 51.754 (0) | 805 | 锚点 |

- **机制结论（可写入论文消融/分析）**：
  1. **最佳擦边格 `c_w07_n0_t070` 同时通过 7/8 严格 B2 硬门**：`d1`（等权 HOTA `+1.187` ≥ 0.30）、`d2`（4/5 折胜）、`d3`（D IDSW `1508<1520`）、`d4`（D Frag `3076<3142`）、`d5`（D COMBINED HOTA `48.128` / AssA `33.46` / IDF1 `50.137` 三项均高于锚点）、`m1`（M 均值 HOTA `+0.161`）、`m2`（M 总 IDSW `664<805` 降 141）；**唯一未过 `m3`（M `min_A2_HOTA` `51.296` vs 锚点 `51.754`，差 `−0.458`）**。它距离在 D 池压制 `tt_mot_fixed` 也仍有差距（HOTA `48.128` vs `48.792`，IDSW `1508` vs `1401`；IDF1 已超 `50.137` vs `48.993`）。未写 `selected_tag`（仍为 `null`）。
  2. **权重尺度与阈值方向清晰**：同为 `w_app=0.7, t=0.70`，非归一化 `normalize_cost_weights=False`（`n0`）比归一化 `n1` 显著更稳（`n0` 7/8 过门且 D/M IDSW 双降；`n1` D IDSW 升到 1679、M 均值 HOTA 掉 0.265）——说明跨域新外观特征用固定全局权重尺度更能保持代价阈值一致性，而逐对按有效权重归一化会改变低 IoU 配对的相对代价门。`init_match_thr` 从 `0.70` 放宽到 `0.80` 在 8 格中一致恶化 IDSW 与 M 指标（放进错误候选）。
  3. **R 系列防过拟合停止线（`no_escape` 锁定）**：连续两轮基于旧检测框+跨域 ReID 的关联权重面板（S2 0/4、R3 0/8 但出现 7/8 单门擦边）已充分说明：**在继续微调 `w_app`/`minA2` 相关参数去追最后一个 `m3` 门，会显著增加对已多次使用的 `half_dev`/`train_dev` 的选参过拟合风险**。因此本项目**明确停止**继续追加纯关联权重/阈值小修网格（禁止在没有新模态/新检测输入的前提下再开 R4/R5 去扫 `w_app∈{0.8,0.9}` 或单独扫 `m3` 灵敏度）。R3 中 `c_w07_n0_t070` 等未过门配置仅作对照分析记录，严禁拿去跑 `blind_reserved`、`half_val`、MOT20 train、旧 DanceTrack `val`。
  4. **后续唯一推进路径（已预注册/已布防的正交强杠杆）**：等待正在自动排队的 ① S2b MOT20 ReID（在训）；② S3 三域微调检测器 `yolo26l` `last.pt`（提 DetA/框质量与松 NMS `extra_dets` 候选池，直接改变跟踪输入分布而非磨阈值）；③ Post-S3 队列生成的强检测双 NMS dev 缓存与因果 SAM2 掩码传播线索（新模态几何先验）；并在它们各自的**已预先写死门**（§10.7 S3 检测器消融与 S4 `mask_mix` 消融）上做一次性预注册验证。若这些正交杠杆在允许 dev 过门确立系统候选，再按 B3 协议在本地 dev 跑通完整流水线稳定性并生成冻结说明与上传候选包，逐次向用户申请官方上传授权。

### 10.9 S2b MOT20 ReID 完成恢复、S3 合成微基准修复与链 v2 固定预算（1.1.8）

- **MOT20 ReID 训练已完成且 `last.pt` 无需重训（结果摘要 KeyError 的不可变恢复）**：
  - 原 `run_s2b_mot20_chain.py` 完成了 MOT20 ReID 全部固定 30 epochs / 2,400 步训练，生成 `last.pt` 并于 `16:54:26` 通过训后代码/git/blind 哈希核验（`train_loss_log.jsonl` 完整记录 `epoch=1..30`，第 30 轮累计 `1931.98s`），随后**在组装结果摘要字典**时因读取 `spec["git_commit"]` 而 manifest 中字段名为 `git_commit_at_manifest_write` 抛 `KeyError('git_commit')`，发生在 `write_json_x` 与任何重嵌入之前（结果 JSON 当时未创建，`best.pt` 也始终不存在）。
  - 恢复脚本 `G:\基准测试\_mot_v2_runs\s2_reid_scripts\run_s2b_mot20_reembed_recovery.py` **不重训**，独立回读 `last.pt`（`weights_only=True`）验证 `epoch=30`、`feat_dim=2048`、内嵌 `manifest_sha256` 等于 manifest 实测 SHA `4B5BED9A…EC71`、`pretrained_weights_sha256` 等于 D6 SHA `11AD3FA6…379CA`，并用 `open('x')` 补写原本不存在的 `track_b_s2b_reid_train_result_mot20_train.json`（完整记录 KeyError 原因与恢复脚本哈希）。
  - MOT20 ReID `last.pt` 实测 SHA-256：**`5F1A7F05391B7CD5E4064E87B7C5B9E32E96D1C66450012BE6D230BD1B35997E`**（路径 `G:\基准测试\_models_trackb\reid_mot20_train_rn50_e30_p32k4_b80_s20261225\last.pt`）。train CE/triplet 首末轮 `6.74` 区间随机基线收敛至末轮 CE `0.381`、triplet `0.220`（纯训练日志，不作选模）。
  - 恢复脚本随后跑完原计划的 **6 份 MOT20 ReID 重嵌入缓存**到 `G:\基准测试\_mot_v2_cache_trackb\reid_s2\reid_mot20_rn50\`（`train_dev` `296,740` 行耗时 `339.5s`；`half_dev` 4 个 A2 条件各 `113,689` 行耗时 `74–79s`；`A1_orig` `36,836` 行耗时 `34.1s`；框/conf/GMC 逐位不变写后校验全过），并写出规范标记 `track_b_s2b_mot20_reembed_completion.json`（SHA-256 **`ECEAFA075D74C18C09F54A512459B8A28757F2B52B636751F39320BEC6486E5C`**），退出码 `0`。**至此三个域 ReID `last.pt` 与 18 份重嵌入缓存全部就绪。**
- **S3 微基准 v1 失败根因与 WDDM 共享显存分页实证（为什么微基准非常有必要）**：
  - 链 v1 在 `17:23:53` 准时写出链预注册（`94F7F893…`）后跑微基准即报错退出，**任何检测器训练均未开始**：① 用 `YOLO(pt).model` 拿到的是 checkpoint 中的 **EMA 推理张量模型**（`inference_mode` 下生成，实测 **`requires_grad=False` 参数为 0/558**），而 `DetectionTrainer.get_model` 是新建 YAML 可训练模型后 `model.load(...)` 迁移权重；② YOLO26 `model.loss(batch)` 返回 `(shape=[3] 的三分量 loss 向量, dict)`，训练器是 `loss.sum()` 后才 backward（我们漏了 `.sum()`）；③ `BaseModel.load` 接收的是模型对象而非路径字符串（传已加载的 `src` 模型对象）。
  - **WDDM 换页大坑实测**：`yolo26l` 在 `imgsz=1280` 训练步（含 AMP 与 `ModelEMA`）时，`batch=4` 峰值分配仅 **`10,911.9 MiB`**、速度 `0.336s/步`（约 11.9 图/秒）；`batch=6` 峰值分配飙到 **`16,164.1 MiB`**（超过 15.89 GiB 物理显存，触发 Windows WDDM 共享显存换页），速度暴跌至 **`7.19s/步`（0.834 图/秒，慢约 14 倍）**；`batch=8` 更是在换页中挂起超过 4 分钟（为系统资源安全终止微基准进程，GPU 恢复 699 MiB 空闲）。若凭直觉选 `batch=6/8` 训练数小时将直接陷入换页灾难。**本协议预注册的 `peak_allocated_mib ≤ 12,500 MiB` 规则成功在训练前拦截了该陷阱。**
  - 修正后的 `s3_det_gpu_benchmark_v2.py`（纯合成张量、可训练 `nc=1` `DetectionModel` + `ModelEMA` + AMP SGD）干净测出 `batch=4`（`10,911.9 MiB`、`0.336s/步`）与 `batch=5`（`13,575.4 MiB`、`0.418s/步`），基准 JSON `G:\基准测试\_mot_v2_runs\specs\track_b_s3_det_gpu_benchmark.json`（`open('x')`，SHA **`A54DFB78A14A573011F1E965732B2D25340F9E4AE79561C34C48E0B622F68044`**，内含 batch 6/8 换页实测备注），按规则确定选中 **`batch=4`**。
- **S3 链 v2 固定预算（在任何检测器训练前 `open('x')` 写入 `track_b_s3_det_chain_prereg_v2.json`）**：
  - `mot_v2_det_train.py` 增加显式 keyword-only `warmup_epochs: float = 1.0`（新 SHA `93E60DCF83D9A02F355BE120F45CB4265286B70B98413A7B602D311F33DEA4D3`），`run_s3_one_det_train.py` 的 `EXPECTED_PARAM_KEYS` 同步包含 `"warmup_epochs"`；模块 4 项单测与全套件 **`2303 passed, 2 skipped`**（72.41s）全过。
  - 固定 `batch=4`（由 `≤12,500 MiB` 规则选定）；固定 `epochs` 按**图像浏览预算公式**（替代原先秒数公式在 `EPOCH_MIN=8` 夹取下对大数据集失控跑数小时的问题）：`epochs = min(12, max(3, round(36000 / N_images)))`——在任何训练前预先写死，结果 **`MOT17` = 7 轮**（`N=5316`）、**`MOT20` = 4 轮**（`N=8931`）、**`DanceTrack` = 3 轮**（`N=21597`）；固定 `imgsz=1280, lr0=0.002, warmup_epochs=1.0, close_mosaic=3, seed=20261225, workers=6, amp=True`。
  - 每域仍先写独立 `open('x')` manifest `track_b_det_train_<domain>_manifest.json` 再启独立训练子进程（只用 `last.pt`、`best.pt` 仅哈希字节证明相等、`FixedLastEpochDetectionTrainer` 零验证），三域顺序 `mot17_train → mot20_train → dancetrack_train_dev`；完成后写出规范 `track_b_s3_det_chain_completion.json`，自动唤醒一直守候的 Post-S3 总队列（`track_b_post_s3_gpu_queue_completion.json` 前会依次做 S3 允许 dev 双 NMS 缓存、S4 冒烟与 S4 全量 D/M 掩码线索）。
### 10.10 外部系统关机中断 S3 的事故取证、隔离与不可变预注册恢复（1.1.9）

- **事故时间线与根因（Windows 事件日志只读取证，非训练代码故障）**：
  - S3 链 v2 于 `2026-12-25 17:32:52` 启动，写出链预注册 v2（SHA-256 `F655EC83F2F791362EF303880719E97DF93635C6C7BD5314700FBE776BA80A05`）与 MOT17 训练 manifest（SHA-256 `C4212A7FE6BDB476957EA84A4D2A1920AF6C6C5120DF1804926990A122B6BFAC`），进入第 1/7 轮训练（1329 步/轮，观测速度约 2.6 it/s）。
  - **17:36:58** 系统日志事件 **1074**：`C:\Windows\SystemApps\Microsoft.Windows.StartMenuExperienceHost_cw5n1h2txyewy\StartMenuExperienceHost.exe` 代表用户 `LAPTOP-HSUTIPJ5\YiLei` 发起**关闭电源**（原因代码 `0x0`，开始菜单正常关机）；**17:37:13** 事件 6006 日志服务正常停止；**17:38:24** 系统重新启动（`LastBootUpTime`）。期间**无事件 41（异常断电/蓝屏）**，GPU 换页或训练报错均非原因。
  - 原 S3 链 v2（会话 6581）与原 Post-S3 守候队列（会话 94442，`run_post_s3_gpu_queue.py`）均被此次系统关机终止，此后至 21:51 机器空闲约 4 小时 13 分。
- **零 checkpoint、零验证指标、零选模污染证明**：
  - 中断发生在第 1 轮约第 4 分钟，Ultralytics `save_period=-1` 只在每轮结束写 checkpoint；残留目录 `yolo26l_mot17_train_i1280_b4_e7_s20261225` 内**仅有 `args.yaml`（2,021 B）与空目录 `weights/`**，无 `last.pt`、无 `best.pt`、无 `results.csv`，`track_b_det_train_result_mot17_train.json` 不存在，任何验证指标从未计算。
  - MOT20 与 DanceTrack manifest 尚未写出；Post-S3 队列的 `track_b_post_s3_gpu_queue_prereg.json`、Stage A 输出根目录 `G:\基准测试\_mot_v2_det_cache_trackb`、S4 smoke/full 输出目录与摘要 JSON **全部不存在**，`open('x')` 前置条件完好。
  - 封存复核全过：41 个盲测缓存文件 SHA-256、封存清单自身 SHA-256（`12DBC12A…0A14`）、密封 GT zip 容器 SHA-256（`A214D172…96A`）逐字节未变，`train_blind_input` 明文目录 0 个 `gt`/`gt.txt`；Python `3.11.16`、ultralytics `8.4.148` 未变；`E:\Vision Bata\venv` 未装任何新包。
- **隔离归档（不删不改证据）与恢复预检**：
  - 隔离脚本 `G:\基准测试\_mot_v2_runs\s3_det_scripts\quarantine_interrupted_s3_mot17_after_os_shutdown.py`（SHA-256 `E23E5FD74302C6125FAEE328A4993041A6B9E4068C9DFC3ECDF0A2597738020A`）：断言残留目录只有 `args.yaml`（SHA 记录入档）与空 `weights/` 后，用 `shutil.move` 移至 `G:\基准测试\_models_trackb\_quarantine_interrupted_runs\yolo26l_mot17_train_i1280_b4_e7_s20261225_os_shutdown_20261225_173658`，使原 `expected_run_dir` 路径重新不存在（满足 `train_detector_fixed_last_epoch` 拒绝覆盖已有 run_dir 的契约）。
  - 事故与隔离记录 JSON（`open('x')`）：`G:\基准测试\_mot_v2_runs\specs\track_b_s3_os_shutdown_incident_20261225.json`（SHA-256 **`3C66CBF28DBEFEFCD05B981DE535853455ECB2668CBCF462905D486692ECA8BB`**）。
- **不可变恢复链 `run_s3_det_chain_v2_resume_after_shutdown.py`（SHA-256 `423F4328A1DB01BC5E553D317FD466EAFE61B407C89FE6DE1D1B4C7191AE60CB`）契约**：
  1. **绝不改写/删除**原 `track_b_s3_det_chain_prereg_v2.json` 与 `track_b_det_train_mot17_train_manifest.json`，硬断言二者 SHA-256 分别等于 `F655EC83…0A05` 与 `C4212A7F…6BFAC`；MOT17 直接复用原 manifest 文件，MOT20/DanceTrack 严格按链 v2 原公式与字段构造（MOT17 复用前逐字段断言与原 manifest 除 `created_at_utc` 外完全相等），并在各自训练启动前 `open('x')` 写出。
  2. **不从任何残留 checkpoint 续训**：三域全部从本地初始 `yolo26l.pt`（SHA `9FE3C544…26`）按原固定超参（`batch=4`、`epochs` 7/4/3、`imgsz=1280`、`lr0=0.002`、`warmup_epochs=1.0`、`seed=20261225`、`close_mosaic=3`）重新跑固定轮次 SGD，仍调用 **SHA 未变（`9D0840BE…5C`）的原 runner `run_s3_one_det_train.py`** 与 4 个 pin 代码文件（SHA 全部校验不变）。
  3. 全部通过后 `open('x')` 写出规范路径 `track_b_s3_det_chain_completion.json`（含标准 `detectors` 字段供 Stage A 读取，并附 `recovery_provenance` 指向事故 JSON 与恢复脚本哈希）。
  4. **Post-S3 总队列原样重启**：`run_post_s3_gpu_queue.py`（SHA-256 `AAAE15249788C51C234B671414AE609F7A7A7EEB60E728337888AB45238CB105`）**代码零改动**重新守候，仍按原顺序执行 Stage A（S3 允许 dev 双 NMS 缓存）→ S4 smoke → S4 full D/M 因果掩码线索。
  5. **多域链期间工作树纪律（维护要点）**：`run_s3_one_det_train.py` 在**每个域训练启动前**都断言 `git status --porcelain --untracked-files=no` 为 `""`（不 pin HEAD commit 号，只 pin 4 个代码文件 SHA）。因此 S3 数小时训练期间若更新文档，必须立即本地提交保持 `dirty == ""`，严禁留未提交的受控文件改动；也严禁改动 4 个 pin 代码文件、`system_tracker.py`（S4 pin）及 S4 脚本 pin 文件。运维侧须避免在 GPU 长链运行期间通过开始菜单关机/重启系统。本次恢复前全套件实测 3 passed, 2 skipped\（91.13s，仓库代码零改动）。

### 10.11 S3 第二次中断（主机 commit 上限 OOM）取证、隔离与 F 盘页面文件根治契约（1.1.10）

- **事故真实根因（修正“仅被关机打断”的直觉判断）**：
  - 12-25 21:57:33 重启的 S3 恢复链并非一直健康跑到关机——它于 **22:11:56 跑完第 1 轮**（`results.csv` 1 行仅 `train/box_loss` 等训练损失与 lr 列，**无任何验证列/验证指标**，耗时 801.359s），随后在 **22:19:06** 触发 Windows `Resource-Exhaustion-Detector` **事件 2004（虚拟内存不足）**，**22:19:26–22:19:29** 在 DataLoader worker 3 的 `cv2.imdecode` 抛出 `OpenCV(5.0.0) (-4:Insufficient memory) Failed to allocate 6220800 bytes`（1920×1080×3）退出（`Detector training subprocess failed domain=mot17_train rc=1`，第 2 轮停在第 522/1329 步）。**第 1 轮保存的 `last.pt`/`best.pt`（epoch 索引 0/6）绝不能使用**。
  - 更早一次运行（17:32:52 启动）在 **17:34:52** 也曾触发事件 2004——说明这是可复现的 commit 上限撞墙，不是偶发软件冲突。
- **事件 2004 精确 Private Bytes（提交内存）与上限核算**：
  - 22:19:06：主进程 `python.exe (33956)` Private Bytes **`19,182,641,152`（17.86 GiB）**；worker `21128`/`9608` 各 `2,135,572,480` / `2,104,549,376` 字节（~2.1 GB）；17:34:52 主进程 `35436` 同为 `19,056,357,376` 字节。
  - 本机物理内存 `33,412,722,688` B（32 GB），系统托管页面文件 `C:\pagefile.sys` 实际仅 **9.5 GB**（注册表 `PagingFiles = ?:\pagefile.sys`），开机后实测系统 **commit 上限 = 40.62 GB**，空闲基线已用 commit **15.91 GB**（含内核/驱动/Hyper-V VBS）。
  - 需求合计 ≈ 主进程 19.2 + 6 worker × 2.1 (12.6) + 空闲基线 15.9 ≈ **47.7 GB > 40.62 GB 上限**（超出 ~7 GB）。物理 RAM 工作集并未满，但 Windows commit 额度（含 WDDM 对约 12 GB GPU 显存分配的 backing 记账、pin_memory 预取队列——`build.py` 训练 `shuffle=True` 时 `prefetch_factor=4`、6 worker 加载 CUDA 运行时栈）先撞顶，导致换页降速（2.5 → 1.1 it/s）后分配失败。随后 Post-S3 守候进程空等至 **12-26 07:57:47 触发自身 10h 超时退出**（未写任何 prereg 或输出）；12-26 17:07 发生合盖/按钮睡眠并恢复，12-26 20:31:55 再次发生开始菜单关机（此时 S3 早已退出），12-27 12:19:20 重新开机。
- **第二次残留隔离（不删不改证据）**：
  - 脚本 `G:\基准测试\_mot_v2_runs\s3_det_scripts\quarantine_commit_oom_s3_mot17.py` 校验残留目录仅含 `args.yaml`、`results.csv`（1 行训练轮、0 验证列）及第 1 轮 `last.pt`/`best.pt`（**从未 `torch.load`、从未推理使用**，只算字节 SHA 入档），`shutil.move` 至 `G:\基准测试\_models_trackb\_quarantine_interrupted_runs\yolo26l_mot17_train_i1280_b4_e7_s20261225_commit_oom_20261225_221929`。
  - 事故 JSON（`open('x')`）：`track_b_s3_commit_oom_incident_20261225.json`（SHA-256 **`4808E8B620697D03DFB02244DFCACADC76A6954C421128051527719A8AA7A1CC`**）。事后 MOT17 `expected_run_dir` 恢复不存在，MOT20/DT manifest、结果 JSON、链完成 JSON、Post-S3 prereg/输出全部确认仍不存在。
- **页面文件扩容方案与落盘位置（用户拍板放 F 盘；只改标准页面文件项，不改任何训练超参）**：
  - **总线核查（关键）**：`C/D/E/F` 均在内置 NVMe（Disk 0，`BusType=NVMe`）；**`G:` 与 `H:` 均在 USB 外接 NVMe 硬盘盒（Disk 2，`Realtek RTL9210CN`，`BusType=USB`）**，USB 可热插拔总线不能可靠承担内核页面文件（拒绝创建/掉盘蓝屏风险），故严禁放 G/H。用户选择大页面文件放 **F:**（NTFS，原空闲 202.24 GB）。
  - 经用户授权后通过一次 UAC 提权脚本（`C:\ProgramData\VisionBata_pagefile\setup_pagefile_f.ps1`，先 `reg.exe export` 备份原键再改）执行，结果 `STATUS=SUCCESS`：
    - `AutomaticManagedPagefile`：`True → False`；
    - `PagingFiles`（`REG_MULTI_SZ`）：`["?:\pagefile.sys"]` → **`["C:\pagefile.sys 8192 8192", "F:\pagefile.sys 32768 32768"]`**（C: 固定 8 GB 供启动卷 dump 且比原 9.5 GB 更小；F: 固定 32 GB，F: 剩余空间仍 ~170 GB）。
    - 原注册表导出备份：`MemoryManagement_backup_20261227_124732.reg` 与结果日志 `setup_result_20261227_124732.txt` 已归档到 `G:\基准测试\_mot_v2_runs\specs\pagefile_config_evidence\`。
  - 预计重启生效后系统 commit 上限由 **40.62 GB → ~72 GB**（对比 ~47.7 GB 峰值需求留出 **24 GB+ 余量**）。**恢复训练保持 100% 原预注册超参**（`workers=6`、`batch=4`、`epochs=7/4/3`、所有 lr/seed/增强参数、原链 v2 预注册 `F655EC83…` 与原 MOT17 manifest `C4212A7F…` 逐字节复用），仍用 SHA 未变的原 runner `run_s3_one_det_train.py` 与恢复链脚本 `run_s3_det_chain_v2_resume_after_shutdown.py`（SHA `423F4328…`），Post-S3 队列仍原样运行 `run_post_s3_gpu_queue.py`（SHA `AAAE1524…`）。
  - **第一次重启验证补遗（12-27 12:50:56 开机实测）**：首次重启后 `C:\pagefile.sys` 8 GB 正常创建，但 `F:\pagefile.sys` **磁盘上并未创建**（`dir /a` 不存在、commit 上限反而因 C: 缩到 8 GB 变成 39.12 GiB，无事件 26/49 报错）。根因是 `Memory Management` 下非默认 DWORD 键 **`PagefileOnOsVolume = 1`**（`smss.exe` 内建“只允许系统卷建页面文件”开关，静默忽略非系统卷项）。已于 12:55:02 经第二次 UAC 提权脚本将 **`PagefileOnOsVolume` 改为 `0`** 并再次固定 `PagingFiles`（修改前整键备份 `MemoryManagement_before_osvol_fix_20261227_125502.reg` 与日志已归档 `pagefile_config_evidence/`，非提权进程独立复核 `PagefileOnOsVolume=0` 成功）。**需再重启一次**使 F: 32 GB 生效；预期 commit 上限 = 39.12 GiB + 32 GiB ≈ **71 GiB**。
  - **重启与运维纪律**：重启前必须确认受控工作树 `dirty == ""`（相关文档立即提交）；重启后先只读验证 C:/F: `pagefile.sys` 实际字节与系统 commit 上限、`G:` 盘符与盲测封存哈希未变再启动。训练期间保持插电（AC 空闲睡眠已设为 0）、**禁止合盖/按电源键/开始菜单睡眠或关机**。

### 10.12 注册表 100% 恢复原值与用户改走路线 1（零微调强预训练检测器快速验证，暂停 S3 微调训练）（1.1.11）

- **背景与用户决策（2026-12-27 午后）**：为避开主机 commit 上限 OOM 继续跑 S3 `yolo26l` 微调训练，前节曾通过两次 UAC 写入 `PagingFiles`（C:8GB+F:32GB）并将 `AutomaticManagedPagefile` 改 False、`PagefileOnOsVolume` 改 0。用户在第一次重启后发现 F 盘页文件被 `PagefileOnOsVolume=1` 静默跳过，在提出“终极目标是世界第一 SOTA 追踪器，这些是否必须”后决定：**① 注册表修改全部恢复原值；② 改用路线 1——不重启、不跑 S3 微调训练，先用本地方案甲已下载的 COCO 预训练 `yolo26x.pt` / `yolo26l.pt` 零微调强检测框 + 已完成自训 ReID，在允许 dev 上走两阶段锁定预注册验证，争取尽快冻结出可冲榜候选（MOT17/20 审核继续并行等待）。**
- **注册表恢复核验（只写回本次改动的 3 个键值）**：已通过一次 UAC 执行恢复脚本（`restore_result_*.txt` 归档 `G:\基准测试\_mot_v2_runs\specs\pagefile_config_evidence\`），独立非提权进程复核并与首次改动前导出的 `MemoryManagement_backup_20261227_124732.reg` 逐项比对完全一致：
  - `AutomaticManagedPagefile = True`（恢复系统托管）；
  - `PagingFiles`（`REG_MULTI_SZ`）= **`["?:\pagefile.sys"]`**（与备份 hex 逐字节一致）；
  - `PagefileOnOsVolume`（DWORD）= **`1`**（与备份 `dword:00000001` 一致）；
  - `Win32_PageFileSetting` 实例数 = `0`（与原状态一致）。F: 盘从未生成过 `pagefile.sys`（`dir /a` 不存在），无任何文件残留。当前未重启会话的运行期活动页文件仍是上次开机的 C: 8 GB（系统稳定），下次任意自然重启后自动回到原托管状态；**本项目不再要求重启电脑**。
- **路线 1 为什么合规且正交（不变红线）**：
  1. 强 ReID 资产直接复用已完成的 S2 `last.pt`（MOT17 `5449023C…`、DanceTrack `D6DA0935…`，均固定 30 轮零验证 `last.pt`）与 S2 重嵌入旧框缓存（`oldboxes` 配对基线），**零重训**。
  2. 检测框升级候选为零微调 COCO `yolo26x.pt`（SHA `9FDD44A3…E92`）与 `yolo26l.pt`（SHA `9FE3C544…26`），推理契约沿用 §10.3/§10.7 固定参数（`imgsz=1280, conf=0.03, NMS 0.80 main / 0.95 pool95, max_det=300, infer_batch=4, end2end=False, classes=[0] person, LetterBox(1280,auto=False,scaleup=True,stride=32), 每次 NMS 独立 clone, canonical sort (-conf,x1,y1,x2,y2)`）。纯 `inference_mode` 推理无 DataLoader worker 子进程，commit 占用远低于 40 GB 系统上限。
  3. 严格只在**允许 dev**（DanceTrack `train_dev` 20 条全帧、MOT17 `half_dev` 7 条仅前 H 帧）跑推理与跟踪评测；M 五条件 `A2_orig/A2_pow18/A2_lin06/A2_pow06`（新框 conf 变换）+ `A1_orig`（公开 FRCNN 框配同 ReID）与 §10.7 完全一致；M `half_dev` 记录每序列最大读取帧号 `<= H` 作证据。**不碰 20 条盲测、不碰 `half_val`、MOT20 train、旧 DanceTrack `val`，本轮不跑任何官方 test 图像。**
  4. **两阶段 `open('x')` 锁**：第一阶段在生成任何零微调缓存前写 `track_b_s3z_zeroshot_cache_build_prereg.json`，锁死检测器/ReID 权重 SHA、推理参数、脚本 SHA，并**内嵌锁死后续跟踪门禁与 11-tag 固定面板规则**；第二阶段生成缓存落盘 manifest 后写 `track_b_s3z_zeroshot_det_dev_prereg.json`（断言门禁与第一阶段逐字一致），用**原样未改的统一运行器 `run_unified_dev_ablation.py`** 先 `--validate-only` 再正式跑。门禁沿用 §10.7 原值（`D meanSeqHOTA ≥ +0.20`、`D 折胜 ≥3/5`、`M meanHOTA5 ≥ +0.10`、`D IDSW 增幅 ≤2%`），`selected_tag` 仅是本地 dev 里程碑候选，`blind_nomination_allowed=False`，未过门如实记 `null`，禁止逃逸改门重刷。

### 10.13 路线 1 零微调强检测两阶段预注册完成：4/4 主配对过门、`selected_tag` 非空（1.1.12）

- **执行与工程小恢复记录（2026-12-27 13:02–14:45）**：
  - Stage 1 首次构建在 13:08:24 跑完 M `half_dev` 七条零微调双 NMS 原始框缓存后，因调用 keyword-only 的 `extract_reid_into_new_cache` 误用位置参数报 `TypeError` 退出（**0 个 ReID 缓存、0 跟踪/GT 指标**）；首次跟随器按设计在 90 秒宽限内即时报错退出。原 Stage 1 预注册（SHA `55952FE7…2C28`）与 v1 构建脚本、旧 S3 脚本 SHA 全部原封未动；单序列真实探针（21,871 行 2048 维 + 条件变换 + `compute_extra_det_frame`）验证通过后，写 v2 构建脚本与 v2 预注册（`track_b_s3z_zeroshot_cache_build_prereg_v2.json` SHA **`7FD9BB9AD45C975811B779E3BBEEE45CA96C81F36324608DCD26E7DCA3D96D13`**，`supersedes` 链向原 Stage 1，硬断言 `planned_tracking_spec`/`inference_fixed_params`/`scope_lock` 100% 不变），复用校验后的 `zs_yolo26x` M 原始缓存并全部 keyword 调用完成重嵌入。恢复说明 JSON `track_b_s3z_stage1_to_v2_recovery_note.json`（SHA `D50D5808…`）归档。
  - v2 缓存构建于 **14:39:21 全部完成**（总耗时 5023.55s，stderr 零报错），写出 `track_b_s3z_zeroshot_caches_manifest.json`（SHA **`232B0B52DF76697C74DDECD2AF3BF1F682B60D121BA7B62052CC2DC025B4D19B`**）。第二阶段跟随器（v2）自动完成 Stage 2 预注册生成、`--validate-only` 与完整统一运行器消融（跟踪+TrackEval 总耗时 **308.4s**，14:45:33 退出码 0）。进程全部正常结束退出，当前无后台实验进程、GPU 空闲。
- **证据与哈希清单**：
  - Stage 2 跟踪预注册：`track_b_s3z_zeroshot_det_dev_prereg.json`（SHA **`FC7C2B86749BFE880B768CD13E466BE9FF82B762BA97F452EC12B5BF7054D307`**，11 tag、8 个 pairwise，原样未改的 `run_unified_dev_ablation.py`）。
  - `selection.json` SHA **`802A5D39A753F2A3126EAFB3F593B241AFF6FAB0F875CBA7A0685AE2208E0078`**；运行目录 `G:\基准测试\_mot_v2_runs\track_b_s3z_zeroshot_det_dev\`；流水线完成标记 `track_b_s3z_zeroshot_stage2_pipeline_completion.json` SHA **`D809B86A602EF2B4315695C286C0DA0FCD730AE015550450E56920B9DD6C6714`**。
  - 完整性报告 `integrity_report.json`：`passed=True`，`anchor_txt_sha_checked=55` 与 B2 逐字节一致，`anchor_max_abs_diff_d=0.0`、`anchor_max_abs_diff_m=0.0`，`blind_seals_verified=true`，`blind_tracking_executed=false`、`blind_trackeval_executed=false`、`blind_gt_read=false`、`blind_images_used=false`；结束后独立复核 41 缓存/封存清单/密封 GT zip 哈希仍全部一致。`blind_candidate_from_this_dev_run_only=null`（`blind_nomination_allowed=False`）。
- **结果总览（`selected_tag = zs_yolo26x__l1_w00_n0_m3__zs_only`，4/4 主配对全部过门，门禁沿用 §10.7 原值未改）**：

| tag | D HOTA (COMBINED) | D meanSeqHOTA | D AssA | D DetA | D IDF1 | D MOTA | D IDSW | D Frag | M meanHOTA5 | M minA2 | M 总 IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anchor_cm_qfix_z1`（旧共识锚点） | 47.018 | 44.137 | 32.019 | 69.358 | 47.376 | 80.625 | 1520 | 3142 | 53.110 | 51.754 | 805 |
| `old__l1_w00_n0_m3`（旧框+同目标ReID） | 53.210 | 50.716 | 40.586 | 69.987 | 56.289 | 81.128 | 1263 | 3067 | 53.982 | 52.125 | 597 |
| `old__l1_w00_n1_m3`（旧框+同目标ReID） | 53.142 | 50.677 | 40.683 | 69.658 | 55.842 | 80.915 | 1311 | 3089 | 53.791 | 52.137 | 684 |
| **`zs_yolo26x__l1_w00_n0_m3__zs_only`（选中）** | **57.806** | **54.638** | **47.317** | **70.824** | **60.954** | 79.358 | **1189** | **2689** | **55.629** | **54.506** | 756 |
| `zs_yolo26x__l1_w00_n0_m3__zs_plus_extra` | 57.784 | 54.820 | 47.293 | 70.804 | 60.951 | 79.351 | 1172 | 2674 | 55.649 | 54.611 | 755 |
| `zs_yolo26x__l1_w00_n1_m3__zs_only` | 57.680 | 54.373 | 47.387 | 70.415 | 60.727 | 78.979 | 1265 | 2718 | 55.567 | 54.842 | 795 |
| `zs_yolo26l__l1_w00_n0_m3__zs_only` | 56.106 | 53.215 | 44.433 | 71.045 | 59.063 | 80.422 | 1195 | 2760 | 54.647 | 53.438 | 674 |

  - 4 个 `primary_det_only` 配对（`zs_only` vs 同 `st` 的 `old` 同 ReID 基线，门禁 `D meanSeqHOTA≥+0.20 / 折胜≥3 / M mean5≥+0.10 / D IDSW增幅≤2%`）**4/4 全过**：
    - `zs_yolo26x` `n0_m3`：D meanSeq **+3.922**（HOTA Δ+4.596、AssA +6.731、IDF1 +4.665、IDSW −74、Frag −378）、折胜 3/5，M mean5 **+1.647**、minA2 **+2.381**；
    - `zs_yolo26x` `n1_m3`：D meanSeq **+3.696**（HOTA Δ+4.538）、折胜 4/5，M mean5 **+1.776**、minA2 **+2.705**；
    - `zs_yolo26l` `n0_m3` / `n1_m3`：D meanSeq **+2.498 / +3.929**，M mean5 **+0.666 / +0.658**，亦全过。选中规则（各过门候选的 D meanSeq Δ + M mean5 Δ 之和最大）选出 `zs_yolo26x__l1_w00_n0_m3__zs_only`。
  - 次要角色 `extra`（pool95 `extra_dets` 松 NMS 池）增益接近零且对 `l1_w00_n1_m3` 微负（`n1` 下 `zs_plus_extra` D meanSeq Δ−0.443 未过非主门）；选中格 `zs_only` 不使用 `extra` 通道，结构更简洁。
- **必须如实写明的口径边界（防 dev 数字误当 test 预期）**：
  1. 本轮目标域 ReID（`reid_dt_traindev_rn50` / `reid_mot17_rn50`）是在各自目标 train GT（含本地 `train_dev` / `half_dev` 所属 train 序列身份）上训练的，**在本地 dev 评测时存在同身份记忆红利**（AssA/IDF1/IDSW 偏乐观，`old` 基线也已因此受益达 D HOTA 53.2）。官方 test 身份与 train 不相交，**在官方 test 上使用目标域 ReID 本身 100% 合规且是标准做法**（测试身份对 ReID 同样陌生），但 test 的 AssA/IDF1/HOTA **不能直接按本地 `57.8` 预估**。
  2. **检测框对比完全无身份泄漏**：`yolo26x`/`yolo26l` 是 COCO 零微调模型，从未见过任何 MOT/DT 图像或标注；`zs_only` vs `old` 配对中 ReID 模型与跟踪器参数逐字相同，只换检测框，因此 **D meanSeq +3.92 / M mean5 +1.65 的检测升级增益是干净真实的**，不受 ReID 记忆影响。同时 M 总 IDSW 虽比 `old` 基线增（596/684→756/795，因低置信框池召回更密），但选中格 M 总 IDSW `756` 仍低于旧共识锚点 `805`，且 `minA2` 显著提升 `+2.38`。
  3. `blind_reserved` 20 条盲测依旧 100% 封存、零跟踪零评测，本轮候选**不自动进入盲测，也不自动上传**；若用于 DanceTrack 官方 test 首提，须按 §3.4 写独立上传预注册并取得用户对该次的明确同意，如实标注 `online_only` / `full_system` 口径与训练来源声明。

### 10.14 路线 1 后续 A 双验证完成：身份干净 cross ReID 2/2 过门、离线默认连接正增益而插值被门禁拦下（1.1.13）

- **用户决策**：用户在路线 1 首批结果后回复 **`A`**，批准在允许 dev 上执行：① 身份不相交 `cross` ReID 干净复核；② 离线后处理 `full_system` 用模块默认参数做预注册验证并与 `online_only` 分开报告（我提出的选项 A 同时约定：完成后冻结候选、生成官方 test 推理与自检 zip 呈报，**等用户单独同意才上传**）。全程仓库代码零改动，冻结基线全套件实测 **`2303 passed, 2 skipped`**（59.10s）。

#### 10.14.1 A1：身份不相交 `cross` ReID 干净复核（2/2 主门全过，剥离同身份记忆红利）

- **设计与执行**：D `train_dev` 使用 **MOT17 训练的 ReID `last.pt`**（训练身份仅 MOT17 GT 509 类，与 DanceTrack `train_dev` 身份零交集）；M `half_dev` 使用 **DanceTrack `train_dev` 训练的 ReID `last.pt`**（与 MOT17 身份零交集）。`zs_yolo26x` `zs_only` 新框缓存用上述 cross ReID 重嵌特征（D 372,494 行、M `A2_orig` 118,125 行，重嵌耗时 441.6s），`old_cross` 基线直接复用 S2 已生成的 cross 旧框缓存（M `A1_orig` 公共框缓存经核验 `xyxy/conf` 与 `zs` 完全一致后共用）。A1 跟踪预注册先于任何 cross 跟踪指标写出（门禁先于重嵌入已在 `track_b_a1_cross_reid_job_prereg.json` 锁死，阈值与 S3z 原 §10.7 门禁完全相同：`D meanSeq ≥+0.20 / 折胜≥3 / M mean5 ≥+0.10 / D IDSW增幅 ≤2%`）。原样未改的 `run_unified_dev_ablation.py` 跑 5 tag（275 任务，退出码 0）。
- **哈希证据链**：
  - A1 job 预注册 SHA `7B7E6F20…E81A`；A1 cross 缓存摘要 SHA **`C2492A6DCAA8B9B154E43067AD564F09369A7B30337E08133E99EBE91731900F`**；
  - A1 跟踪预注册 `track_b_a1_cross_reid_det_prereg.json` SHA **`1C47429FB95243348FAE5A1CC747928E68A200500279FA901752BEF9B9FEC9B7`**；
  - `selection.json` SHA **`DE3C2E0A4F4D902286852A16BEA5454A8788C13BA28EBF2C084F780967EF4FAC`**；运行目录 `G:\基准测试\_mot_v2_runs\track_b_a1_cross_reid_det\`；
  - `integrity_report.json`：`passed=True`，55 锚点 txt SHA 全对、`anchor_max_abs_diff_d=0.0`、`anchor_max_abs_diff_m=0.0`、盲测 `tracking/trackeval/gt_read/images_used` 全为 `false`。A1+A2 后再次独立复核 41 盲测缓存 + 封存清单 + 密封 GT zip 哈希未变。
- **A1 结果表（D `train_dev` 20 条 + M `half_dev` 五条件）**：

| tag | D HOTA | D meanSeq | D AssA | D DetA | D IDF1 | D MOTA | D IDSW | D Frag | M mean5 | M minA2 | M 总IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `old_cross__l1_w00_n0_m3`（旧框+cross ReID） | 47.613 | 44.944 | 32.816 | 69.382 | 49.465 | 80.708 | 1542 | 3078 | 53.119 | 51.426 | 695 |
| `zs_yolo26x_cross__l1_w00_n0_m3`（A1 选中） | **50.960** | **46.855** | **37.312** | 69.874 | **51.873** | 78.927 | 1531 | **2757** | **54.636** | **53.912** | 885 |
| `old_cross__l1_w00_n1_m3` | 47.528 | 45.156 | 32.732 | 69.315 | 49.147 | 80.572 | 1597 | 3122 | 53.072 | 51.288 | 759 |
| `zs_yolo26x_cross__l1_w00_n1_m3` | **51.192** | **46.992** | **37.777** | 69.620 | **52.553** | 78.602 | 1527 | **2788** | **54.506** | **53.856** | 1004 |

  - 两个主配对 **2/2 过门**（`selected_tag = zs_yolo26x_cross__l1_w00_n0_m3`，`blind_candidate=null`）：`n0` D meanSeq **+1.911**、HOTA **+3.347**、AssA +4.496、IDF1 +2.408、IDSW −11、折胜 3/5，M mean5 **+1.517**、minA2 **+2.486**；`n1` D meanSeq **+1.836**、HOTA **+3.664**、折胜 4/5，M mean5 **+1.434**、minA2 **+2.568**。
  - **定量揭示记忆红利与真实泛化**：同一跟踪器同一批旧框下，`target` 目标域 ReID 在 dev 比身份干净 `cross` ReID 高出约 **5.6 HOTA**（`53.210 → 47.613`）——证明上一轮 `oldboxes` 53.21 主要是同身份记忆红利。换用零微调 `yolo26x` 检测框后，**在完全没有身份记忆红利的 `cross` 特征上 D HOTA 仍从 `47.61` 跃升至 `50.96`（+3.35）/ `51.19`（+3.66）**，在本地 `train_dev` 上超过本地参考 `tt_mot_fixed`（D HOTA 48.792、IDF1 48.993）约 **+2.17 / +2.40 HOTA**，IDF1 也超过它（51.87 / 52.55 vs 48.99）；M 侧 M 总 IDSW 随密集候选召回上升（695→885），但 HOTA/minA2 显著改善。检测器升级结论彻底去掉了身份泄漏疑虑。

#### 10.14.2 A2：离线后处理（`link_tracklets` / `interpolate_gaps` **模块默认参数零调参**）预注册验证

- **口径与恢复记录**：两个固定在线基线 `tgt_sel`（S3z 选中的目标域 ReID 在线 `zs_only`）与 `cross_sel`（A1 的 identity-clean cross ReID 在线 `zs_yolo26x_cross__l1_w00_n0_m3`），各自跑 `online_only` → `full_link`（`link_tracklets(track_reid=None, max_gap=20, max_cost=0.55, w_iou=0.6, w_app=0.4, min_iou_mid=0.05, min_frames=1)`）→ `full_link_interp`（再叠加 `interpolate_gaps(max_gap=20, enabled=True)`）。参数通过 `inspect.signature` 断言等于模块默认值，**未做任何离线参数调节**。`online_only` 重写 txt 与来源 txt **逐字节 SHA 相等**且 TrackEval 指标差 **0.0**（`D_max_diff=0.0, M_max_diff=0.0`）。
  - 工程小插曲（零指标泄漏）：A2 v1 在离线 txt 写完（`online_only` 逐字节断言通过）后、**任何 TrackEval 指标尚未计算**前，因动态加载模块名 `unified_runner_lib_a2` 在 spawn 子进程不可 import 触发 `PicklingError` 退出；部分目录隔离归档（未删除），原 v1 预注册（SHA `C7140247…C42BB`）与脚本不动，v2 脚本把顶层 `_eval_part_job_a2` 放本文件并调用 `benchmark.mot_v2_eval.run_trackeval_for_tags`（参数与统一运行器逐字一致），写 **v2 预注册**（SHA **`038014A496DB1EE30D24B93457C0AD8A937708B0C668DA36042123F30F5A9C21`**，`supersedes` 链向 v1，断言 `tags/bases/offline_defaults/pairwise_comparisons/selection_rule` 100% 相同）后重跑，81.5s 退出码 0。
  - `selection.json` SHA **`5A0A4B08282C4BC6D2073ACD57BCDF3E048454A2A031DEBA0676205CAAF3BC4D`**；运行目录 `G:\基准测试\_mot_v2_runs\track_b_a2_offline_postproc_dev\`。
- **A2 精确结果表**：

| base / stage | D HOTA | D meanSeq | D AssA | D DetA | D IDF1 | D MOTA | D IDSW | D Frag | M mean5 | M minA2 | M 总IDSW | promote 门 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tgt_sel__online_only` | 57.806 | 54.638 | 47.317 | 70.824 | 60.954 | 79.358 | 1189 | 2689 | 55.629 | 54.506 | 756 | — |
| `tgt_sel__full_link` | **58.125** | **54.853** | **47.861** | 70.802 | **61.408** | **79.360** | **1185** | 2689 | **55.779** | **54.712** | **742** | 副步进过（主 promote 针对 link_interp） |
| `tgt_sel__full_link_interp` | 57.760 | 54.785 | 47.846 | 69.960 | 60.787 | 77.794 | 1015 | 1953 | 56.534 | 55.946 | 700 | pass=True（仅本 base pair 过） |
| `cross_sel__online_only` | 50.960 | 46.855 | 37.312 | 69.874 | 51.873 | 78.927 | 1531 | 2757 | 54.636 | 53.912 | 885 | — |
| **`cross_sel__full_link`** | **51.505** | **47.200** | **38.114** | **69.876** | **52.663** | **78.934** | **1519** | 2757 | **54.784** | **54.051** | **872** | **link 步进全指标正增益** |
| `cross_sel__full_link_interp` | 50.956 | 47.026 | 37.993 | 68.650 | 52.037 | 76.764 | 1306 | 2056 | 55.312 | 55.090 | 838 | **pass=False（卡在 `d_fold_wins` 2/5）** |

- **机选与冻结决策说明（如实披露）**：
  1. `full_link`（纯默认离线连接、不插值）在 target 与 cross 两套特征下**同步提升 D HOTA（+0.319 / +0.545）、D meanSeq（+0.214 / +0.346）、AssA、IDF1、MOTA、M mean5（+0.150 / +0.148）、M minA2，同时降低 IDSW（−4 / −12）与 M IDSW（−14 / −13），Frag 不增**——是干净的离线连接增益，论文消融核心证据。
  2. `interpolate_gaps`（补帧插值）虽大幅降 IDSW/Frag 并升 M `mean5`，但牺牲 D COMBINED HOTA（−0.046 / −0.004）、DetA 与 MOTA（**−1.564 / −2.163**），且在 identity-clean cross 下折胜仅 2/5 **未过预注册 promote 门**。注意 runner 全局 `selected_tag` 字段显示为 `tgt_sel__full_link_interp` 是因为其选择循环按 `candidate_tag` 各自匹配所属 pair（两个 base 的 promote pair 候选 tag 不同），故 `tgt` 单 pair 过门即入选——**如实披露此细节，冻结决策按逐 base `pair_results` 与跨口径一致性做出：主冻结采用 `online_only` 与 `full_system_link`（不加插值）两个分开标注的口径，不把未在 cross 过门的插值塞入主冻结候选。**

### 10.15 B3 DanceTrack 冻结候选官方 test 前向与双 zip 完成（1.1.14：已生成自检候选包，未上传）

- **前置 dev 逐字节复现门 100% 通过**：B3 独立前向管线（主 NMS0.80 + `compute_sequence_gmc` + `extract_reid_into_new_cache` + `SystemMotTracker` + 读回在线 txt 后跑 `link_tracklets`）在 4 条 `train_dev` 序列（`dancetrack0001/0006/0008/0012`）上与 S3z/A2 已评测产物 **`xyxy/conf/feat_reid(2048)/gmc` 全部 `np.array_equal`**，且 `online_only` txt 与 S3z、`full_system_link` txt 与 A2 **SHA-256 逐字节相等**、打包器 `format_and_validate_rows` 字节与写盘 txt 相等；证明写入证据 `dev_repro_bitwise_proof.json` 后才进入 test 阶段。v1 曾因 `scale_boxes` 缩进在 `inference_mode` 块外于首个 dev 批次中止（未碰 test），已隔离归档并走 `supersedes` 写 B3 v2 预注册 `track_b_b3_dancetrack_freeze_prereg_v2.json`（SHA **`587CB166244A380116DA8E9839C58AC42125F90490979519D5DEBEFB632239F8`**，参数与门禁设置与 v1 完全一致）。
- **官方 test 前向执行（15:19:37–16:24:37，总 wall 4380.6s，退出码 0，stderr 零报错）**：仅在 `G:\基准测试\DanceTrack\test_input`（35 序列、38,551 帧）上跑前向，前后及阶段中反复断言 `gt.txt=0`、`gt` 目录=0（无 GT 可读）、盲测 41 缓存/封存清单/密封 GT zip 哈希全不变。产物根目录 `G:\基准测试\_mot_v2_runs\b3_dancetrack_freeze\`，完成报告 `b3_freeze_report.json` SHA **`A6B80C0EC45E6735A4073941961B1FB9CD2CD420657AE59520A7964C27B1E51E`**。
- **两个候选 zip（均用 `build_submission_zip` 生成，独立复核 CRC、根目录平铺 35 个 `.txt`、10 列与尾列 `-1,-1,-1`、宽高>0、zip 成员字节与磁盘 txt 一致；`min_box_area=0, max_aspect_wh=None` 与 dev 口径完全一致；`upload_performed=False, upload_authorized=False`）**：

| 模式 | zip 文件名 | 字节数 | 总行数 | SHA-256 | 本地允许 dev 参考指标（train_dev） |
|---|---|---:|---:|---|---|
| `online_only`（纯在线） | `dancetrack_b3_online_only_v1.zip` | 4,866,816 | 278,266 | `9F4AD837076397957143F4894D541607F0286641DE822E195A495C40D4CD81AE` | target ReID HOTA 57.806 / IDF1 60.954；cross HOTA 50.960 / IDF1 51.873 |
| `full_system_link`（在线+默认离线连接，无插值，**推荐首选**） | `dancetrack_b3_full_system_link_v1.zip` | 4,864,390 | 278,266 | `3820C724B3C243897C30066429EA0633C069B68902D814693D4594B2A2C029FA` | target ReID HOTA 58.125 / IDF1 61.408；cross HOTA 51.505 / IDF1 52.663 |

- **上传门禁状态（不变铁律）**：
  - DanceTrack `Submission Format` 页面原文（已 pin `codabench_pages_text.json` SHA）明确要求“`.txt` 直接放 zip 根目录（`Important`: not inside a subfolder）”，35 个真实 test 序列名直接来自本地 `test_input` 物化清单（SHA `B586F1CD…DD15`），DanceTrack **0 个 dummy 文件**。`prepare_upload_candidate_pack` 额外要求的“用户从已登录浏览器 `结果` 页下载的公开参考 zip”尚未取得；上传前可由用户决定是否补一份参考 zip 走该防呆门，或直接以官方页面格式哈希证据写 §3.4 上传预注册。
  - **必须取得用户对“哪一次、哪一个 zip”单独明确同意**后，写 `open('x')` 上传预注册（`track_b_submission_<name>.json`），在用户已登录浏览器 `我的投稿` 界面上传（不绕过登录/验证码直接 POST 接口），传后只读保存 submission id、原始返回指标与 zip SHA，标记为已消耗 test 评估，**分数绝不进入任何调参**。DanceTrack 对标已发表最高线 SAM2MOT `75.8`（公开页 90.50 异常线不作目标），MOT17/MOT20 审核未过前不上传。仓库代码自全套件 `2303 passed, 2 skipped` 后零改动。

### 10.16 DanceTrack 首次官方提交已执行（Submission ID `1194565`：已消耗 1 次 test 评估，排队待分）（1.1.15）

- **用户逐次授权与执行经过**：用户明确回复 **`同意提交 full_system_link 这一次`**（仅限 `full_system_link` 这一个 zip、这一次提交）。先写 `open('x')` §3.4 上传预注册 `track_b_submission_dancetrack_b3_full_system_link_20261227_01.json`（SHA **`9B8CC36E36207A07CDC772559C8E7E75E85DF8B53D5FE38128CE262650F0DD74`**，pin git `9db4fb3b3ca6c0324f924ffed1ffaf9aa122e35f`、全部权重/ReID manifest/L2/L3 配置/本地 dev 证据/zip 成员与自检 SHA/训练声明）。
  - 浏览器自动化准备阶段：确认 Edge 已登录（账号“黄轴”），DanceTrack 投稿表原本 `0` 条、额度 `0/3` 与 `0/100`；将“提交方式如下”从误停的“`+ 添加新组织`”纠正为 **`你自己`（`None`）**。Playwright `chooser.setFiles` 因 ChatGPT Edge 扩展未开“允许访问文件网址”权限在设文件前失败（未改任何浏览器安全设置；失败后确认页面文件框为空、投稿数 0，已写未提交记录 `track_b_upload_attempt1_not_submitted_record.json` SHA `07DD44D7…`）。
  - 随后**由用户在原生文件对话框手动选择该 zip 完成上传**（用户回告“我已经提交了”）。只读核验浏览器 `我的投稿` 表确认：新增且仅有 **1 条**投稿——**Submission ID # `1194565`**，文件名 **`dancetrack_b3_full_system_link_v1.zip`**，日期 `2026-12-27 16:48`，额度变为 **今日 `1/3`、累计 `1/100`**（无重复提交）。
- **当前状态与证据**：
  - 上传 zip：`dancetrack_b3_full_system_link_v1.zip`，字节 `4,864,390`，SHA-256 **`3820C724B3C243897C30066429EA0633C069B68902D814693D4594B2A2C029FA`**；模式 `full_system`（在线 `l1_w00_n0_m3` + 默认 `link_tracklets` 离线连接，**无插值**）。
  - 初始回执 JSON（`open('x')`）：`G:\基准测试\_mot_v2_runs\official_submissions\dancetrack_1194565\initial_submission_receipt.json`（SHA **`38F15CFEF143B8307A12F4A3E67F05CA830FA3CA7042BB34BF8D0FD23A4A449A`**）。
  - **状态**：提交后持续只读轮询并手动刷新表格至约 17:03，服务器状态仍为 **`Submitted` / `提交`（默认队列排队中）**。平台横幅明确提示“默认队列负载过重，意味着提交会显示在‘已提交’状态等待处理。**请不要取消您的投稿**”（竞赛 `execution_time_limit=600s` 为进入容器后的执行上限，排队时间另计）。`enable_detailed_results=True`、`show_detailed_results_in_submission_panel=True`（出分后可只读查看面板评分与详细结果文件）。
- **硬纪律（下一棒必守）**：
  1. **`1194565` 已是“已消耗的 test 评估”**：排队期间**严禁取消、严禁重新上传**；出分后必须把 `submission_id`、返回原始指标 JSON（或详细结果文件）与 SHA-256、时间戳、zip SHA 归档到 `official_submissions\dancetrack_1194565\`，并标记 `scores_consumed=True`。
  2. **服务器返回分数绝不进入任何训练、早停、选参或权重选择逻辑**；即使本次分数未达预期，也只能回到本地允许 dev 做全新预注册实验，下一次上传还须再次取得用户单独明确同意并遵守冷却/每日限额（当前 DanceTrack 今日剩余 `2/3`）。
  3. `online_only` zip（SHA `9F4AD837…`）**没有**被本次授权覆盖——未经用户新的单独明确同意不得上传，更不得拿 `full_system_link` 的 test 分数去决定要不要传 `online_only`“对比”。
  4. MOT17（10049）/ MOT20（10050）仍为 `已申请待审核`（用户最后确认）；审核通过前不上传，MOT20 还需用户在 `我的投稿` 确认入口。20 条 `blind_reserved` 继续 100% 封存。

### 10.17 S4 SAM2 因果掩码线索在路线 1 `zs_yolo26x` 输入上的正交预实验（1.1.16：已预注册启动）

- **用户最新决策**：`不用定时查，我自己看着，要做 S4`。
  - **DanceTrack `1194565` 查分方式**：不设任何定时心跳或自动查分任务，由用户本人查看；后续仅在用户主动要求时做只读查询与归档（出分后仍严禁用返回指标调参或决定补传其他候选）。
- **S4 正交性与复用契约（为什么在路线 1 下仍 100% 合规）**：
  - S4 的三份掩码预计算 job 预注册（`track_b_s4_cue_smoke_job_prereg.json`、`track_b_s4_cue_full_d_job_prereg.json`、`track_b_s4_cue_full_m_job_prereg.json`）早在 **2026-12-25 15:30:46**（早于任何路线 1 结果与 S4 指标）就以 `open('x')` 写好，本次**原文件与 SHA 一字不改**直接执行（worker `run_s4_cue_precompute.py` 及其依赖脚本也保持原 pin SHA 不变，用 G 盘独立 SAM2 venv 运行）。
  - 这三份 job 的参考轨迹来自冻结 `SystemMotTracker`（B2 `l1_w00_n1_m3`）在允许 dev 旧缓存上的因果轨迹，不依赖已暂停的 S3 微调检测器；M `half_dev` job 的 `seq_length` 就是 `H`（合计 2,657 帧），且 worker 只把第 `1..H` 张图像放入 `LazyFrameList`，物理上杜绝读取 `H+1` 之后的帧。所有 `.npz` 输出目录与摘要文件启动前均已核验不存在、以 `open('x')`/`exist_ok=False` 排他创建。
  - 因果锚点契约（worker 代码断言）：每窗口 `W=30` 帧仅在窗口首帧 `t0` 用参考框做 prompt，帧 `t0+1..t0+W-1` 纯由 SAM2 记忆传播；**所有 `t % W == 0` 锚点帧强制 0 行掩码输出**（防止当帧自证）。BF16 autocast + TF32，参数 `window_len=30, max_cohort_objects=4, min_mask_area_px=16, keep_noncond=24`。
- **预先锁定的 S4 执行预注册（先于任何掩码/跟踪指标 `open('x')` 写出）**：
  - `G:\基准测试\_mot_v2_runs\specs\track_b_s4_zs_exec_prereg.json`（SHA-256 **`9ADF024B9E1132D019127BC4429469C4292B51E9D66D5A5F18F93C3DD1DBC70A`**），pin 编排器、预注册生成器、worker、统一运行器全部脚本 SHA 与所有输入/权重 SHA。
  - **掩码消融面板**：固定输入缓存为路线 1 的 `zs_yolo26x` 零微调主框 + 目标域 S2 ReID 缓存（因 S3 微调检测器已按用户决定暂停、对应缓存不存在，仅把 `build_s4_mask_dev_prereg.py` 的输入缓存来源替换为 `track_b_s3z_zeroshot_caches_manifest.json` 中 `zs_yolo26x` 的 `main_cond_caches`/`d_main_cache`，其余面板结构逐行保留）：
    - 固定 7 个 tag：1 个 B2 完整性锚点 + 2 个 B2 原配置（`l1_w00_n0_m3`、`l1_w00_n1_m3`）×（`mask_mix=0` 的 `maskoff` + `mask_mix=0.25` + `mask_mix=0.40`；开启格 `mask_assign_min_iou=0.05, mask_min_cue_score=0.0` 与 §10.7 原脚本一致）。
    - **门禁完全沿用 §10.7 原 S4 门禁原值**：`D meanSeqHOTA ≥ +0.15`、`D 折胜 ≥ 3/5`、`M meanHOTA5 ≥ +0.08`、`D IDSW 增幅 ≤ 2%`；`selection_rule` 同原脚本（`required_pair_roles=["primary_mask_effect"]`，`blind_nomination_allowed=False`）。
    - 额外完整性断言（跑完后独立核验，不改统一运行器）：`maskoff` 两组 tag 的所有 D/M 输出 txt 必须与 S3z 对应 `zs_only` 逐字节 SHA 相同且指标差 `0.0`；55 个 B2 锚点由统一运行器强制逐字节核对。
  - 全流程编排器：先跑 Stage B0 35 帧冒烟 fail-fast → B1-D `train_dev` 全量 21,597 帧掩码预计算 → B1-M `half_dev` 前 H 帧 2,657 帧掩码预计算 → 写 `track_b_s4_zs_mask_dev_prereg.json`（断言门禁与执行预注册逐字相等）→ 原样 `run_unified_dev_ablation.py --validate-only` 再完整运行 → 写出 `track_b_s4_zs_pipeline_completion.json`（`open('x')`）。只在允许 dev 跑，不碰任何 test 图像或 `half_val`/MOT20 train/旧 DT `val`/盲测，不上传任何官方提交。

### 10.18 两个关键结果落盘归档：DanceTrack 官方 test `1194565` = 54.7 HOTA（已消耗）与 S4 掩码预实验 0/4 `null`（1.1.17）

> 本节取代 §10.15/§10.16 的“未上传/排队待分”时点描述（对应时点快照原文仍保留于 §10.15/§10.16 与交接 1.1.14/1.1.15 块中，不回改历史）。本节**没有**使用官方返回分数去调整任何参数、权重或 S4 门禁（S4 门禁与执行预注册早在 12-25/17:09 即已锁死，远早于官方分数返回）。

#### 10.18.1 DanceTrack 官方 test 首次评分结果（Submission ID `1194565`，已完成并归档）

- **评分状态与用户下载证据**：用户自行在浏览器查看已出分，并提供了两个下载 zip：
  - `D:\Edge\scoring_result (1).zip`（335 B，SHA-256 **`367E969F728307D461A1D3A287726D42F3CD26CAAB0388E7766C95B3D70AF8F7`**）：内含 `metadata`（原文 `elapsedTime: 47.16325855255127\nexitCode: 0\ningestionElapsedTime: null\ningestionExitCode: null\n`）与 **`scores.json`（70 B，SHA-256 `52FADAA73ED4A1621FCE2767A5C208189257E997306A22AA8817F2F7722BE6A4`）**；
  - `D:\Edge\prediction_result (1).zip`（159 B，SHA-256 **`DBE8FDCC9D7FEF7372354F395FDCF325A82E06458F44F5F4D0803B37E5CD07A9`**）：仅含 `metadata`（`elapsedTime: null\nexitCode: null...`）。**说明**：本竞赛只有单一 `scoring_program`、无独立预测子程序，因此 `prediction_result` 元数据字段为 `null` 属正常平台结构，**不是失败**；真正的成功证据是 `scoring_result` 的 **`exitCode: 0`** 与 `scores.json`。
- **归档位置与证据哈希（原文件不动，排他复制/排他写出）**：
  - 目录 `G:\基准测试\_mot_v2_runs\official_submissions\dancetrack_1194565\`；原始 zip 逐字节复制为 `scoring_result_original_1194565.zip` 与 `prediction_result_original_1194565.zip`（SHA 与源完全相同）；另存独立 `scores_raw_1194565.json`（SHA `52FADAA7…`）与 `scoring_metadata_1194565.txt`；
  - 汇总最终记录 `final_score_record.json`（`open('x')`，SHA-256 **`9714C190BC9341D5A882A60AAB355B4B72A2F6C8BAFE48DB134D8C10EFC6C651`**），其中 `consumed_official_test_evaluation=True`。
- **官方 test 指标与已发表 SOTA 线对比（口径 `full_system`：在线 + 默认离线连接无插值；检测器 COCO 预训练零微调 + 仅 `train_dev` 199 身份训练的 R50 ReID）**：

| 方法 / 来源 | 口径与发表 | HOTA | MOTA | IDF1 | AssA | DetA |
|---|---|---:|---:|---:|---:|---:|
| **VisionBata TrackB 首提（CodaBench `1194565`）** | **官方 test（`full_system_link`）** | **54.7** | **84.3** | **58.3** | **41.0** | **73.2** |
| SAM2MOT (Grounding-DINO-L) | AAAI 2026 已发表最高线 | **75.8** | 88.5 | **83.9** | **72.2** | 79.7 |
| SAM2MOT (Co-DINO-L) | AAAI 2026 | 75.5 | 89.2 | 83.4 | 71.3 | 80.3 |
| MOTIP | CVPR 2025 | 73.7 | 92.7 | 79.4 | 65.9 | **82.6** |
| ColTrack / MOTRv2 | ICCV/CVPR 2023 | 72.6 / 69.9 | 92.1 / 91.9 | 74.0 / 71.7 | 62.3 / 59.0 | — / 83.0 |
| TrackTrack | CVPR 2025 | 66.5 | 93.6 | 67.8 | 52.9 | — |
| 公开页异常榜首 `atomscott` | 不作目标 | 90.50（异常 AssA 90） | — | — | — | — |

  - 相对 SAM2MOT 75.8 线的差距：**HOTA −21.1、MOTA −4.2、IDF1 −25.6、AssA −31.2、DetA −6.5**；也明显低于 TrackTrack 66.5（−11.8 HOTA）。**如实结论：首提远未达到已发表 SOTA，未创任何名次；它只是把“本地冻结 → 官方 test 推理 → zip 格式 → CodaBench 评分（exitCode 0）→ 证据归档”整条链路完整打通的第一个官方 test 锚点。**（是否将该私有投稿设为榜单公开由用户本人决定，代理未点击任何公开/榜单开关。）
- **机制诊断（仅作机理与文献分析，绝不用于拿 test 分回调参数）**：
  1. **外观泛化（AssA 41.0 / IDF1 58.3）是最大短板**：本地 dev 上同域目标 ReID 的 AssA 为 47.3（`maskoff`/`zs_only`），官方 test 陌生舞者上降到 41.0，印证了此前“`train_dev` 仅 199 个舞者身份的 ReID 在 dev 有强同身份记忆红利、跨身份泛化弱”的判断（对比 cross-dataset ReID dev AssA 37.3，官方 test 41.0 合理居于二者之间）。文献中 SAM2MOT 靠 SAM2 掩码传播记忆拿到 AssA 72.2，MOTIP 靠端到端身份建模拿到 AssA 65.9，**靠小数据自训 ReID + 框 IoU/余弦关联无法跳到 70 AssA**。
  2. **检测召回与假阳性（DetA 73.2 / MOTA 84.3）同样偏弱**：对比 MOTIP `DetA 82.6 / MOTA 92.7`、TrackTrack `MOTA 93.6`，零微调通用 COCO 检测在舞蹈人体姿态/遮挡/相似服装场景下的 MOTA 基线明显偏低。提高域适配检测质量（在允许 train GT 固定轮次微调）与开放词汇/更强行人检测先验是文献共同方向。

#### 10.18.2 S4 SAM2 因果掩码线索预实验结果：0/4 主门未过，`selected_tag = null`（如实归档负结果）

- **运行完整性（全部核验通过）**：S4 编排器于 **18:22:53** 全部正常结束（退出码 0，总 wall `4412.3s`）：原 12-25 S4 job 预计算 D（`train_dev` 21,597 帧，`3730.3s`）与 M（`half_dev` 前 H 帧 2,657 帧，`462.9s`）全部完成，S4 跟踪预注册 `track_b_s4_zs_mask_dev_prereg.json` 自动落盘并断言门禁等于执行预注册，`--validate-only` 与统一运行器完整消融（`207.2s`）均成功。
- **SHA 证据链**：`track_b_s4_zs_pipeline_completion.json` SHA **`742940EA40F3C2A66E4BA94BFE2F662D245322E8C9B35F5344894F1EA8F00096`**；归档摘要 `official_submissions\s4_zs_dev_negative_result_archive.json` SHA **`2A27AFC91CDBE04FF013968F8E3301C56C99E0521A5D502018554FC8ADD0EB86`**。统一运行器 `integrity_report.json` `passed=True`（55 锚点 txt 逐字节一致、指标差 0.0，盲测未跟踪/未评测/未读 GT/未用图像）；编排器额外断言通过：**两组 `maskoff` 的全部 D/M 输出 txt 与 S3z `zs_only` 逐字节 SHA 相同且指标差 0.0**；盲测封存哈希归档时再核全过。
- **S4 面板结果（D `train_dev` 与 M `half_dev` 五条件，门禁为 §10.7 原值）**：

| 候选 vs 各自 `maskoff` | D HOTA | ΔD HOTA | ΔD 等权HOTA | ΔD AssA | ΔD IDSW | D 折胜(/5) | ΔM mean5 | ΔM minA2 | 未过门 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n0_m3` `mmix025` vs `maskoff`（`57.806`） | 57.248 | −0.558 | −1.004 | −0.966 | −36 | 3 | +0.046 | +0.127 | `d_mean_seq_hota_gain`, `m_mean_cond_hota_gain` |
| `n0_m3` `mmix040` vs `maskoff` | 57.283 | −0.523 | −0.983 | −0.794 | +9 | 3 | +0.004 | +0.009 | `d_mean_seq_hota_gain`, `m_mean_cond_hota_gain` |
| `n1_m3` `mmix025` vs `maskoff`（`57.680`） | 57.687 | +0.007 | −0.775 | +0.026 | +3 | 3 | −0.020 | +0.073 | `d_mean_seq_hota_gain`, `m_mean_cond_hota_gain` |
| `n1_m3` `mmix040` vs `maskoff` | 57.924 | +0.244 | −0.465 | +0.353 | +30 | 2 | −0.040 | −0.002 | 四项全挂（含折胜 2/5 与 IDSW 超 2%） |

  - **结论**：**0/4 过门，`selected_tag=null`、`blind_candidate=null`**。简单把 SAM2 掩码外接框 IoU 与卡尔曼预测 IoU 做线性混合（`blend_geometry_cost`）在已很强的 `yolo26x` 检测输入上未能提分：D 等权 HOTA 一致下跌（−0.46～−1.00），即便部分配置 COMBINED HOTA 微升也只是集中少数大序列且伴随折胜率下降或 IDSW 超门。
  - **机制解释（供论文消融/分析）**：① 掩码来自旧弱参考轨迹（`yolo26s`）的锚点 prompt 传播，在舞者密集、服装高度相似场景下锚点身份本身可能漂移；② `mask_assign_min_iou=0.05` 较松，按 IoU Hungarian 分配掩码框给不同来源的候选轨迹时易错配；③ 用当帧掩码框 IoU 替换卡尔曼运动预测 IoU，削弱了快速非线性舞蹈运动中的运动外推先验。
  - **`no_escape` 纪律**：严格接受 0/4 负结果，**严禁**为了追门继续在同一 dev 上扫 `mask_mix`、`mask_assign_min_iou`、`mask_min_cue_score` 或 `w_app`。所有 S4 掩码配置（含未过门格）严禁拿去跑盲测、`half_val`、MOT20 train 或旧 DanceTrack `val`。

---

## 9. S2 ReID 训练契约与预检记录（1.1.3，训练前锁定）

### 9.1 `io_workers` 有序并发解码裁剪契约（默认 1 完全不变）

- **改动位置**：`benchmark/mot_v2_reid.py` 的 `train_reid_sgd` 新增 keyword-only 参数 `io_workers: int = 1`（位于 `num_workers` 之后），`io_workers < 1` 直接抛 `ValueError`；`_FrameCache` 抽出 `img_path()` 路径解析方法与 `get_rgb()` 共用；新增纯函数 `_decode_crop_rgb`（只做 Unicode 安全读图 → BGR 转 RGB → `_crop_rgb_clamped`，**零 Python/torch RNG 消耗**）。
- **默认逐位不变**：`io_workers=1`（默认）时走与原代码逐行相同的 `frame_cache.get_rgb` → `_crop_rgb_clamped` → `tf_train` 循环路径。
- **`io_workers > 1` 等价机制**：
  1. 训练循环前在主线程为 `samples` 涉及的全部 `seq_name` 预建只读 `seq_fmaps`（`_resolve_seq_frame_paths`），并对全部样本帧做一次性存在性预检（缺失即在任何 GPU step 之前抛 `FileNotFoundError`）；线程内只做只读字典查表，无共享可变字典写入竞争；
  2. `ThreadPoolExecutor(max_workers=io_workers)` 只通过 `pool.map(_decode_crop_rgb, work_items)` 执行——**`map` 严格按输入顺序返回结果**，且 `_decode_crop_rgb` 不消耗任何 Python/torch RNG；全帧 RGB 在线程内裁剪完即释放，主线程只收小尺寸 crop（128 框 crop 内存仅数 MB，而非数百 MB 全帧）；
  3. 主线程按原 `batch_idxs` 顺序对 `crops` 依次调用 `tf_train`（含 `RandomHorizontalFlip`/`ColorJitter`/`RandomErasing`），torch RNG 抽取顺序与顺序模式完全相同，随后 SGD 前向/反向完全一致；`finally` 中 `pool.shutdown(wait=True)` 保证异常时也干净关闭线程池；`last.pt` 内额外记录 `io_workers` 字段（并已由 `manifest_sha256` pin 住）。
- **等价性单测与真实图验证**：
  - 新增第 6 项单测 `test_train_reid_io_workers_bitwise_equivalence`（位于含中文的非 ASCII 目录、8 位图像文件名）：同一固定 seed、2 epochs × 2 batches CPU 训练，`io_workers=1` 与 `io_workers=4` 的 `last.pt` `backbone_state_dict` **所有张量逐一 `torch.equal` 为 True**，且 `train_loss_log.jsonl` 中 `epoch/lr_end/train_ce_mean/train_triplet_mean` 四项逐行完全相等（仅 `elapsed_sec` 墙钟允许不同）。
  - 全套件实测 **2283 passed, 2 skipped**（74.34s）。
  - 真实 1080p 解码吞吐预检（MOT17 train 图像 256 个 crop，纯内存解码对比、无权重训练、无评测、不写数据集）：顺序 **1.4295 s** vs `io_workers=8` **0.4069 s**（加速 **3.51×**，测量时后台尚在跑 pytest；128 crop/批折合约 `0.2034 s` 纯解码裁剪），且 256 个 crop 顺序与并发结果逐像素相等。
- **1.1.3 文件新 SHA-256**（替代 §8.4 所列中间哈希，正式 S2 pin 以本节为准）：
  - `benchmark/mot_v2_reid.py`：`9751D135BF928EF36470380C71E547DA32AF3D19F90F63D75931C3E05E844990`
  - `tests/test_mot_v2_reid.py`：`B905731256F4AE0FA1F04ABB1EE9F74F944B3E964B0209E1795D341CA7CFD917`

### 9.2 S2 训练数据预检与固定超参训练 manifest 契约

- **预检统计 JSON（只读 GT 计数与样本采集统计，零跟踪/零 TrackEval/零 blind 触碰）**：`G:\基准测试\_mot_v2_runs\specs\track_b_s2_reid_preflight_stats_20261225.json`，SHA-256 `645C9EBC87C88D9613F5C23EC63DF3DC658D736DE0F86BE27FC0494F66EFC538`；预检脚本 `G:\基准测试\_mot_v2_runs\s2_reid_scripts\s2_reid_preflight_stats.py`。
- **训练 GT 白名单与样本统计（采集参数固定 `min_track_frames=4, max_crops_per_identity=3000, min_visibility=0.2, seed=20261225`）**：

| 域 | 训练 GT 来源（严格白名单） | `num_classes` | `num_samples` | 丢弃短轨身份数 | 说明 |
|---|---|---:|---:|---:|---|
| MOT17 | `G:\基准测试\MOTChallenge\MOT17\train` 下 7 个 `-FRCNN` 序列（`02/04/05/09/10/11/13`）的 `gt/gt.txt` | **509** | **89,682** | 13 | 绝不采集 `-DPM`/`-SDP` 三重复；`seq_image_roots` 的值为父目录 `...\MOT17\train`（因代码内部拼接 `<root>/<seq_name>/img1`，`seq_name` 已带 `-FRCNN`） |
| DanceTrack | `G:\基准测试\DanceTrack\train_dev` 下角色分配文件 `dev_sequences_sorted` 的 **20 条 dev 序列** `gt/gt.txt` | **199** | **169,332** | 0 | 逐路径 `resolve()` 断言在 `train_dev` 内，与 `blind_reserved_sequences_sorted` 交集 = 0，路径不含 `train_blind`/`_sealed` |

- **两域训练固定超参（先验固定，写入各自 `open('x')` manifest，训练中不改、不按任何指标早停/选模）**：

| 超参 / 参数 | 两域共同固定值 | MOT17 域专有 | DanceTrack 域专有 |
|---|---|---|---|
| 预训练骨干 | `G:\基准测试\_models_trackb\reid_pretrained\resnet50-11ad3fa6.pth`（SHA-256 `11AD3FA62CA79E40ADDFD354A8EC4B7C75143B3038B8D2A807FBC68DEAB379CA`，D6，禁自动下载、禁 `_finetune`） | 同左 | 同左 |
| `epochs` | **30** | 同左 | 同左 |
| PK batch | `num_classes_per_batch=32`、`num_instances_per_class=4`（每批 128 样本） | 同左 | 同左 |
| `batches_per_epoch` | **80**（固定总步数 = `30 × 80 = 2400` optimizer steps，等价处理样本 307,200 个/域） | 同左 | 同左 |
| 优化器/学习率（沿用 `train_reid_sgd` 内部 AdamW + CosineAnnealingLR(T_max=epochs) + AMP） | `lr=3e-4`、`weight_decay=5e-4`、`triplet_margin=0.3` | 同左 | 同左 |
| 输入尺寸 / 设备 / I/O / 种子 | `img_hw=(256,128)`、`device="cuda"`、`io_workers=8`、`num_workers=0`（保持函数原签名值）、`seed=20261225`、`allow_random_init_for_smoke=False` | 同左 | 同左 |
| 样本采集参数 | `min_track_frames=4`、`max_crops_per_identity=3000`、`min_visibility=0.2`（`collect_tracklet_samples` 也用同一 `seed=20261225`） | 预期 `num_classes=509`、`num_samples=89682`（运行器硬断言精确相等） | 预期 `num_classes=199`、`num_samples=169332`（运行器硬断言精确相等） |
| 训练 manifest 路径（`open('x')`） | 必须先于 `train_reid_sgd` 写入且绝对不存在同名旧文件 | `G:\基准测试\_mot_v2_runs\specs\track_b_reid_train_mot17_manifest.json` | `G:\基准测试\_mot_v2_runs\specs\track_b_reid_train_dancetrack_train_dev_manifest.json` |
| `out_dir`（`train_reid_sgd` 内部排他 `exist_ok=False`） | 事先必须不存在 | `G:\基准测试\_models_trackb\reid_mot17_rn50_e30_p32k4_b80_s20261225` | `G:\基准测试\_models_trackb\reid_dancetrack_train_dev_rn50_e30_p32k4_b80_s20261225` |
| 唯一有效权重 | 只用固定第 30 轮写出的 `last.pt` | `<out_dir>\last.pt` | `<out_dir>\last.pt` |

- **运行器硬契约（S2 runner 放 G: 独立脚本目录，pin 入 manifest）**：
  - pin 运行时的 git commit（必须为干净受控树的已提交 commit）、`benchmark/mot_v2_reid.py` 与测试文件 SHA-256、D6 预训练权重 SHA-256、角色分配 JSON SHA-256；
  - 调用 `train_reid_sgd` 前**逐项断言**所有传入超参与 manifest 对应字段严格相等（因为 `train_reid_sgd` 自身只哈希 manifest 不比对参数），并断言 `best.pt` 不存在、只读返回的 `last_pt_path` 且其文件名确为 `last.pt`；
  - 训练过程只记录 train loss 日志与墙钟/步数，**不运行任何跟踪或 TrackEval**；完成后核验 `last.pt` 内嵌 `manifest_sha256` 与 `pretrained_weights_sha256` 与 manifest/实测一致；盲测 41 缓存文件、缓存封存清单与密封 GT zip 容器哈希在训练前后保持不变（只哈希密封 zip 文件字节，绝不打开 zip 或读 GT 条目哈希；`train_blind_input` 仅断言无 `gt`/`gt.txt`）。

### 9.3 S2 重嵌入与双 dev 预注册消融原则（训练前锁定设计，防事后挑数）

- **重嵌入输出契约**：
  - 全部写入 G: 全新缓存根 `G:\基准测试\_mot_v2_cache_trackb\reid_s2\` 下按 `<reid_variant>` 与条件子目录排他创建的目录（调用 `extract_reid_into_new_cache`，每次输出目录必须事先不存在）；
  - MOT17 `half_dev` 5 个条件源缓存（`A2_orig`、`A2_pow18`、`A2_lin06`、`A2_pow06`、`A1_orig`）各自生成对应的 2048 维 ReID 重嵌入缓存，`image_root = G:\基准测试\MOTChallenge\MOT17\train`（缓存只含前 H 帧检测，`t+1` 取图精确对应），`xyxy/conf/gmc` 逐位保持源条件缓存值（保留各 `pow18/lin06/pow06` 的 conf 缩放差异）；
  - DanceTrack `train_dev` 源缓存 `G:\基准测试\_mot_v2_cache\dancetrack\train_dev\yolo26s_i1280_c03` 的 `image_root = G:\基准测试\DanceTrack\train_dev`（8 位帧名已支持）。
- **特征变体与身份泄漏控制（核心科学设计）**：
  - `old_osnet512`：源缓存自带旧 OSNet-x0.25 512 维特征（`train_dev` 与 `half_dev` 五条件原缓存，不动一字节）；
  - `reid_mot17_rn50`：MOT17 域训练 `last.pt` 提取的 2048 维特征；
  - `reid_dt_traindev_rn50`：DanceTrack `train_dev` 训练 `last.pt` 提取的 2048 维特征；
  - **身份不相交跨域干净消融对（primary clean evidence，主报告重点）**：
    - Pool D（DanceTrack `train_dev`）：用 **`reid_mot17_rn50`（只在 MOT17 train 训练，从未见过任何 DanceTrack 图像/身份）** 对比 `old_osnet512`（同池同检测框）——这是完全无身份记忆混杂的 ReID 特征净增益测试；
    - Pool M（MOT17 `half_dev` 五条件）：用 **`reid_dt_traindev_rn50`（只在 DanceTrack `train_dev` 训练，从未见过任何 MOT17 图像/身份）** 对比各条件对应的 `old_osnet512`（同条件同 conf 缩放同检测框）——同样零身份泄漏。
  - 同域目标 ReID 特征（`reid_dt_traindev_rn50` 在 `train_dev`、`reid_mot17_rn50` 在 `half_dev`）同时报告作为目标域部署口径参考，但明确注明其训练 GT 与 dev 序列同源（序列内身份在 SGD 中见过），**算法晋升与跨域干净结论以身份不相交跨域对为主证据**。
- **固定跟踪器对照（防止把调参当 ReID 增益）**：在同一预注册中冻结少量固定 `SystemMotTracker` 结构配置（直接沿用 B2 已公开的 4 个代表性格：`l1_w00_n0_m3`、`l1_w00_n1_m3`、`l1_w00_n1_m2`、`l0_w00_n1_m3`，超参数值逐字取自 B2 预注册 `track_b_b2_sys_core_dev_prereg.json` 的 `configs` 对应条目，不改一个数字）加 1 个真实旧锚点 `anchor_cm_qfix_z1`（仅跑 `old_osnet512` 特征，用于与 B2 历史 D/M 指标和 txt 逐字节核验证明评测链路零漂移）。所有 4 个 `SystemMotTracker` 配置分别在同池的 `old_osnet512` 与对应 `reid_*` 特征上各跑一遍——**每个 `SystemMotTracker` 配置的对比都在其自身 `old_osnet512` 结果与 `reid_*` 结果之间做配对比较**，绝不拿 `reid` 最好格去比 `old_osnet` 最差格。
- **正式 `open('x')` dev 预注册 JSON 将在特征缓存生成后、任何 dev 跟踪启动前单独写入** `G:\基准测试\_mot_v2_runs\specs\`（pin 两个 `last.pt` 的 SHA-256 与训练 manifest SHA-256、所有代码/缓存 meta/参考指标文件 SHA-256、固定网格与硬门公式、盲测封存核验参数、`run_dir` 排他不存在守卫）。晋升硬门在预注册 JSON 中一次性写死（配对比较原则：同一固定 tracker 配置下跨域 ReID 相对 `old_osnet512` 的提升需满足 HOTA/等权 HOTA 增益、折/条件一致性、IDSW/Frag 约束，且设 `selected_tag` 机选规则；不过门则如实写 `selected_tag=null`，不放宽硬门、不回头改网格）。

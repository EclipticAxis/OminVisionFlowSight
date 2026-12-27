# 当前最新执行进展块（2026-12-27，协议 1.1.17：1194565 官方 test 出分 54.7 HOTA 已归档已消耗；S4 0/4 null 负结果已归档；无后台进程；先读此块再读下方历史块）

> **PR 提交记录（2026-12-27 用户指令）**：用户要求按仓库 PR 规则提交 PR 且先不合并。已推 `codex/mot-v2-tracker` 到 `public`（`EclipticAxis/OminVisionFlowSight`）并创建 **Draft PR #45**：`https://github.com/EclipticAxis/OminVisionFlowSight/pull/45`（`base=main`、`draft=true`、未开启 auto-merge、未合并；PR 模板与 CI 预检全过）。GitHub 记录 JSON `G:\基准测试\_mot_v2_runs\specs\track_b_github_pr_record_20261227.json`。

> **1.1.17 最新时点（2026-12-27 约 18:30，优先于下方所有时点块；协议 §10.18）**：
> - **DanceTrack 官方 test `1194565` 已完成评分并归档（已消耗一次 test 评估）**：用户提供 `scoring_result (1).zip`（`exitCode: 0`，耗时 47.16s）与 `prediction_result (1).zip`（仅 null 元数据，单评分程序模式正常现象）。**官方指标：HOTA `54.7` / MOTA `84.3` / IDF1 `58.3` / AssA `41.0` / DetA `73.2`**。`scores.json` SHA `52FADAA7…`，原始 zip SHA `367E969F…`；已原字节归档至 `G:\基准测试\_mot_v2_runs\official_submissions\dancetrack_1194565\`，`final_score_record.json` SHA **`9714C190…C651`**（`consumed_official_test_evaluation=True`）。zip SHA `3820C724…` 与上传预注册 `9B8CC36E…` 一致。
> - **诚实对标**：54.7 远低于已发表 SOTA 线（SAM2MOT `75.8`、MOTIP `73.7`、TrackTrack `66.5`），**未创任何榜面名次**。它是首条走通官方格式的 test 锚点。短板在 AssA（41.0，`train_dev` 仅 199 身份的 ReID 泛化弱）与 DetA/MOTA（73.2/84.3 vs MOTIP 82.6/92.7）。**严禁拿 54.7 这组分数去调任何参数、权重或决定补传 `online_only`**（`online_only` 未经授权禁止上传；任何下次上传必须新本地 dev 预注册冻结 + 新上传预注册 + 用户新的单次明确同意）。是否把 `1194565` 设为公开榜单条目由用户自己决定（代理未点公开开关）。
> - **S4 结果：0/4 `selected_tag=null` 负结果**：S4 于 18:22:53 全部跑完（退出码 0，`track_b_s4_zs_pipeline_completion.json` SHA `742940EA…`），4 个 `mask_mix` 配对**全部未过预注册门禁**（D 等权 HOTA Δ −1.004 / −0.983 / −0.775 / −0.465；`n1_m3 mmix040` COMBINED HOTA +0.244 但折胜 2/5、IDSW 超门）。`maskoff` 与 S3z `zs_only` 逐字节一致、55 锚点一致、盲测封存哈希复核未变。归档 JSON SHA `2A27AFC9…`。**S4 `no_escape`：禁止继续在同一 dev 扫 `mask_mix` / `mask_assign_min_iou` 追门，未过门配置严禁碰盲测与已暴露集。**
> - **当前进程与 Git**：无任何后台实验进程、GPU 空闲。仓库代码零改动（全套件基线 `2303 passed, 2 skipped`），未 push。后续方向必须由用户拍板：只能靠**允许 dev 上预注册的新正交机制**（如跨数据集多身份 ReID 泛化训练、允许 train GT 固定轮次检测器微调但需改用 commit 安全的 `workers=0`、或经用户另行批准下载的更强检测/关联先验），绝不靠服务器分数试错调参。

> **1.1.16 最新时点（2026-12-27 约 17:12，优先于下方所有时点块；协议 §10.17）**：
> - **用户指令**：`不用定时查，我自己看着，要做 S4`——**禁止创建任何定时心跳/自动查分任务**。DanceTrack `1194565` 由用户本人查看（若用户主动让查，只读查询归档；出分绝不调参、绝不自动传第二次；`online_only` 不在授权内；`1194565` 严禁取消/重传）。
> - **S4 正交预实验已预注册并启动**：执行预注册 `track_b_s4_zs_exec_prereg.json`（SHA **`9ADF024B9E1132D019127BC4429469C4292B51E9D66D5A5F18F93C3DD1DBC70A`**，`open('x')` 先于一切掩码/跟踪指标）。原样执行 12-25 15:30 预注册的 3 份 S4 job JSON（**一字未改**；M `half_dev` 仅前 H 帧 2,657 帧；G 盘 SAM2 venv 跑未改的 `run_s4_cue_precompute.py`）：B0 35 帧冒烟 → B1-D `train_dev` 21,597 帧 → B1-M `half_dev` 前 H 帧。完成后自动跑固定 7 tag `mask_mix` 面板（输入为 `zs_yolo26x` `zs_only` 主缓存；`mask_mix` 0 / 0.25 / 0.40 × `l1_w00_n0_m3` / `l1_w00_n1_m3` + B2 锚点），门禁为 §10.7 原值（`D meanSeqHOTA ≥+0.15, 折胜 ≥3/5, M mean5 ≥+0.08, D IDSW 增幅 ≤2%`），`blind_nomination_allowed=False`。
> - **运行位置与脚本**：编排器 `G:\基准测试\_mot_v2_runs\s4_zs_scripts\run_s4_zs_full_pipeline.py`，日志在 `G:\基准测试\_mot_v2_runs\s4_zs_scripts\logs\`；完成标记 `track_b_s4_zs_pipeline_completion.json`（`open('x')`，含 `maskoff` 与 S3z `zs_only` 逐字节相等断言）。运行期间**不要改动仓库受控文件**（需要改文档须立即提交保持 `dirty == ""`，且严禁碰 4 个 pin 代码、`system_tracker.py`、`offline_link.py`、S4 脚本）。若 `1194565` 已出分，由用户告知后只读记录到 `official_submissions\dancetrack_1194565\final_score_record.json` 并把分数与 S4 结果分开汇报、绝不混用调参。未做任何新上传、未 push。

> **1.1.15 最新时点（2026-12-27 约 17:05，优先于下方所有时点块；协议 §10.16）**：
> - **已发生真实官方上传（用户逐次明确授权“`同意提交 full_system_link 这一次`”）**：上传预注册 `track_b_submission_dancetrack_b3_full_system_link_20261227_01.json`（SHA `9B8CC36E…0DD74`）已 pin 全部证据；自动选文件被扩展权限拦住（未发生上传，原预注册未动）后，**用户手动在原生对话框选了该 zip 完成上传**。只读确认 CodaBench **Submission ID # `1194565`**，文件 `dancetrack_b3_full_system_link_v1.zip`（SHA `3820C724B3C243897C30066429EA0633C069B68902D814693D4594B2A2C029FA`），时间 `2026-12-27 16:48`，额度 **今日 1/3、累计 1/100**。初始回执在 `G:\基准测试\_mot_v2_runs\official_submissions\dancetrack_1194565\initial_submission_receipt.json`（SHA `38F15CFEF1…`）。
> - **当前状态**：截至约 17:03 经刷新核实服务端状态仍为 **`Submitted / 提交`（默认队列排队中）**——平台横幅明示队列负载重、请勿取消。**尚未拿到官方 test 分数**。出分后下一棒须只读记录原始指标（`评分` 与详细结果）+ SHA 到同目录 `final_score_record.json`（`open('x')`），并标记 `consumed_official_test_evaluation=True`。
> - **硬红线**：① **绝不取消 `1194565`、绝不重传**；② **官方返回分数绝不用于任何参数/权重/checkpoint 调整或决定是否补传 `online_only`**（`online_only` 不在本次授权内）；③ 任何第二次上传都必须新写 `open('x')` 上传预注册并取得用户**新的单独明确同意**（DanceTrack 今日上限 3 次，剩余 2 次，但须守“不按 test 分挑配置”原则）；④ MOT17/MOT20 仍待审核、未授权任何上传；20 条 `blind_reserved` 继续 100% 封存。

> **1.1.14 最新时点（2026-12-27 16:30，优先于下方所有时点块；协议 §10.15）**：
> - **B3 已于 16:24:37 全部正常完成（退出码 0，无后台进程）**：dev 4 序列全链逐字节复现门 100% 过（框/conf/feat_reid/GMC 全等，online txt 与 S3z、link txt 与 A2 逐字节 SHA 相同），随后完成 DanceTrack 官方 `test_input` 35 序列 0 GT 前向并打出 2 个根目录平铺 35 成员自检 zip。完成报告 `G:\基准测试\_mot_v2_runs\b3_dancetrack_freeze\b3_freeze_report.json`（SHA `A6B80C0E…1E51E`），B3 v2 预注册 SHA `587CB166…39F8`。
> - **两个 zip（均 278,266 行、`upload_performed=False`、`upload_authorized=False`，尚未上传）**：
>   - 推荐首选 `full_system_link`：`zips\dancetrack_b3_full_system_link_v1.zip`（4,864,390 B，SHA `3820C724B3C243897C30066429EA0633C069B68902D814693D4594B2A2C029FA`）；
>   - 纯在线备选 `online_only`：`zips\dancetrack_b3_online_only_v1.zip`（4,866,816 B，SHA `9F4AD837076397957143F4894D541607F0286641DE822E195A495C40D4CD81AE`）。
> - **下一棒红线**：必须等用户明确指定**哪一个 zip、同意这一次 DanceTrack（14885）上传**后，写 `open('x')` 上传预注册 `track_b_submission_<name>.json`，在用户已登录浏览器 `我的投稿` 上传（不绕过登录/验证码 POST，排队期间严禁取消重传），保存 submission id 与原始返回指标 JSON；分数绝不回头调参。若用户要先走 `prepare_upload_candidate_pack` 防呆门，请其从已登录浏览器 `结果` 页下载一条公开提交 zip 到 `G:\基准测试\_downloads\`。MOT17/MOT20 仍待审核、MOT20 还需核 `我的投稿` 入口；盲测封存已独立复核未变；未 push。

> **1.1.13 最新时点（2026-12-27 15:10，优先于下方所有时点块；协议 §10.14）**：
> - **用户选 A 已完成全部允许 dev 验证，盲测封存独立复核未变、代码零改动（全套件 2303 passed, 2 skipped）**：
>   - **A1 cross ReID（身份不相交）2/2 过门**（`track_b_a1_cross_reid_det`，`selection.json` SHA `DE3C2E0A…FAC`）：剥离目标 ReID 同身份记忆红利后（旧框 cross 仅 47.53–47.61，证明目标 ReID 在 dev 含 ~5.6 HOTA 记忆红利），换零微调 `yolo26x` 框仍使 cross D HOTA 升至 **50.960（`n0_m3`）/ 51.192（`n1_m3`）**（D meanSeq Δ **+1.911 / +1.836**，折胜 3/5 / 4/5，M mean5 Δ **+1.517 / +1.434**，均过 §10.7 原门禁）；本地超过 `tt_mot_fixed` `train_dev` HOTA 48.792 与 IDF1 48.993。
>   - **A2 离线默认参数验证**（`track_b_a2_offline_postproc_dev`，`selection.json` SHA `5A0A4B08…C4D`）：**`full_link`（`link_tracklets` 默认参数、不插值）在 target 与 cross 下全指标正增益且 MOTA 微升/不降**（D HOTA 58.125 / 51.505，cross Δ **+0.545**、AssA +0.802、IDF1 +0.790、IDSW −12；M mean5 +0.150 / +0.148）；**插值 `full_link_interp` 在 cross 下未过 promote 门（折胜 2/5，D HOTA −0.004、MOTA −2.163）**，runner 全局 `selected_tag` 单字段局限已如实披露——**冻结不采用插值**，采用分开标注的 **`online_only`（纯在线）** 与 **`full_system_link`（在线 + 默认离线连接，无插值）** 双口径。
> - **正在推进 B3（按选项 A 约定，做完 zip 呈报用户、绝不自动上传）**：先写 `open('x')` B3 冻结与前向预注册 → 在 `train_dev` 4 条确定性序列上做**检测框/ReID/GMC/在线 txt/离线连接 txt/打包字节全链逐字节复现断言**（不过则在碰 test 前直接中止）→ 通过后对 DanceTrack 官方 `test_input`（35 序列、38,551 帧、0 GT）推理并用 `build_submission_zip` 生成 `online_only` 与 `full_system_link` 两个根目录平铺 35 `.txt` 自检 zip → 呈报用户。上传预注册还须用户单次明确同意；若要走 `prepare_upload_candidate_pack` 防呆门需用户从已登录浏览器 `结果` 页下载一份公开参考 zip（不绕过鉴权）；MOT17/20 仍待审核、MOT20 还需核 `我的投稿` 入口。未 push。

> **1.1.12 最新时点（2026-12-27 14:50，优先于下方所有时点块；协议 §10.13）**：
> - **路线 1 全流程已跑完且退出码 0（当前无后台实验进程）**：v2 缓存构建 14:39:21 完成（manifest SHA `232B0B52…`），跟随器自动完成 Stage 2 预注册与统一运行器消融（308.4s，14:45:33 完成）。`selection.json` SHA **`802A5D39…E0078`**，运行目录 `G:\基准测试\_mot_v2_runs\track_b_s3z_zeroshot_det_dev\`。
> - **核心结果**：`selected_tag = "zs_yolo26x__l1_w00_n0_m3__zs_only"`，**4/4 主配对（`primary_det_only`，§10.7 原门禁）全部过门**，`blind_candidate=null`。选中格 D `train_dev` COMBINED HOTA **57.806**、meanSeqHOTA **54.638**、AssA **47.317**、IDF1 **60.954**、IDSW **1189**（同 ReID 同跟踪器 `oldboxes` 为 53.210 / 50.716 / 40.586 / 56.289 / 1263；主配对 Δ：D meanSeq **+3.922**、HOTA +4.596、AssA +6.731、IDF1 +4.665、IDSW −74，折胜 3/5；M mean5 **+1.647**、minA2 **+2.381**）。`integrity_report.json`：55 锚点 txt 与 B2 逐字节一致、指标差 0.0，盲测未跟踪/未评测/未读 GT/未用图像，独立复核封存哈希未变。
> - **口径纪律（必读）**：目标域 S2 ReID 在 dev 有**同身份记忆红利**（`old` 基线也因此拿 53.21，而身份干净的 cross ReID 在 R3 只有 ~48），所以 **57.8 绝不能当官方 test 预期**；官方 test 用目标域 ReID 完全合规（test 身份 ReID 没见过），但 test 分数会低于 dev。检测器 `yolo26x` 零微调从没见过 MOT/DT 数据，**配对增益（D meanSeq +3.92 / M mean5 +1.65）本身干净无泄漏**。`extra` 松 NMS 池增益≈0，选中格 `zs_only` 不依赖它。
> - **下一棒等待用户拍板**：可先做 ① 身份不相交 cross ReID 干净复核（纯 CPU ~5min）与/或 ② 离线后处理 `full_system` 在允许 dev 的预注册验证（L3 `offline_link.py` 已有单测，与 `online_only` 分开报告），随后冻结候选 → DanceTrack 官方 test 推理打包（test 图像本地已就绪 0 GT）→ 呈报用户**逐次同意后才上传 DanceTrack（14885，对标已发表 SAM2MOT 75.8）**；MOT17/20 仍待审核、未做任何上传、未 push。

> **1.1.11 最新时点（2026-12-27 13:05，优先于下方所有时点块；协议 §10.12）**：
> - **用户最新拍板（最高优先级，覆盖下方 1.1.10/1.1.9 的 S3 微调重启与页面文件计划）**：用户问“这些是冲世界第一必须的吗”后明确指示：**① 恢复刚才对注册表的修改；② 改用路线 1（不微调训练、不重启，用本地 COCO 预训练 `yolo26x.pt`/`yolo26l.pt` 零微调强检测框 + 已训好的 ReID 在允许 dev 验证冲冻结候选）**。
> - **注册表已 100% 恢复原值**：`AutomaticManagedPagefile=True`、`PagingFiles=["?:\pagefile.sys"]`、`PagefileOnOsVolume=1`、`Win32_PageFileSetting` 为 0 项，已与改动前 `.reg` 备份逐项核对（恢复日志归档 `G:\基准测试\_mot_v2_runs\specs\pagefile_config_evidence\`）。F 盘从未生成过 `pagefile.sys`；当前运行期页文件为 C: 8 GB（稳定），下次自然重启回到原系统托管，**本项目不再要求重启**。当前**没有任何训练/守候后台进程在跑**。
> - **路线 1 执行口径（协议 §10.12）**：复用 S2 目标域 ReID `last.pt` 与 `oldboxes` 重嵌入缓存作同 ReID 配对基线；零微调检测器为本地 `yolo26x.pt`（SHA `9FDD44A3…E92`）与 `yolo26l.pt`（SHA `9FE3C544…26`），推理参数/NMS 双池/`classes=[0]`/五条件结构与 §10.7 完全一致；**两阶段 `open('x')` 锁**（先锁缓存构建参数+内嵌锁死跟踪门禁，再建缓存、再出跟踪 prereg 跑原样 `run_unified_dev_ablation.py`）。门禁沿用 §10.7 原阈值，`blind_nomination_allowed=False`，未过门记 `null` 不逃逸。任何官方上传仍须用户对该次单独明确同意（DanceTrack 可传但未获单次授权，MOT17/20 仍待审核）。

> **1.1.10 最新时点（2026-12-27 12:50，优先于下方所有时点块；协议 §10.11）**：
> - **关键真相：S3 第二次运行在 12-25 22:19:29 已因主机 commit 上限 OOM 崩溃**（非一直活到后来的关机）：22:11:56 跑完第 1 轮（801s，0 验证指标），22:19:06 事件 2004（主进程 Private Bytes 19.18 GB + 6 workers 各 ~2.1 GB + 空闲基线 15.9 GB ≈ 47.7 GB 需求 > 系统上限 40.62 GB = 32 GB RAM + 9.5 GB 系统托管页面文件），22:19:29 `cv2.imdecode` 报 `(-4:Insufficient memory)` 退出。Post-S3 队列次日 07:57:47 10h 超时退出（0 输出）；12-26 17:07 合盖睡眠、20:31:55 又一次开始菜单关机（S3 早已死），12-27 12:19:20 开机后用户回到对话。
> - **已完成隔离与配置**：① 第 1 轮残留目录（含 epoch 0 `last.pt`/`best.pt`，**从未加载/使用**）已 `shutil.move` 隔离归档并写事故 JSON（SHA `4808E8B6…A1CC`），所有 `open('x')` 前置产物仍不存在；② 查明 **G/H 是 USB 外接 NVMe 硬盘盒（BusType=USB，不能放页面文件）**，内置 NVMe 有 C/D/E/F；③ 经用户批准与一次 UAC 提权（已导出 `.reg` 备份到 `G:\基准测试\_mot_v2_runs\specs\pagefile_config_evidence\`），已将 `AutomaticManagedPagefile=False`、`PagingFiles` 固定设为 **`C:\pagefile.sys 8192 8192` + `F:\pagefile.sys 32768 32768`**（预计重启后 commit 上限 ~72 GB，对比需求 47.7 GB 余量 24 GB+）。**当前尚未重启，新页面文件尚未生效**。
> - **12:50:56 第一次重启实测发现 `F:` 页面文件未建出**：注册表 `PagefileOnOsVolume=1`（只允许系统卷 C: 建页面文件）把 F: 静默跳过（无报错），导致 commit 上限仅 39.12 GiB；已于 **12:55:02 改为 `PagefileOnOsVolume=0`**（`.reg` 备份在 `pagefile_config_evidence/`，未自动重启），**需用户再做一次手动重启**使 F: 32 GB 生效。
> - **下一棒（第二次重启后）第一步**：用户手动重启回来（保持 G/H 外接盘接着）后：① 只读验证 C:/F: `pagefile.sys` 磁盘真实大小（应 8GB+32GB）与 commit 上限 **~71 GiB**（若未到 >60 GB **严禁启动训练**）、`G:` 盘符正常与盲测封存哈希全过；② 确认 `git status --porcelain --untracked-files=no` 为空；③ 直接启动已有恢复链 `run_s3_det_chain_v2_resume_after_shutdown.py`（**`workers=6` 等全部原超参与原 MOT17 manifest 逐字节不变**，SHA `423F4328…` 不变，无需再写新链预注册）与原样 `run_post_s3_gpu_queue.py`（SHA `AAAE1524…` 不变）。提醒用户训练期间插电开盖、勿睡眠/关机。

> **1.1.9 最新时点（约 21:55，优先于下方所有时点块；协议 §10.10）**：
> - **S3 链 v2 首次运行被外部系统关机打断（非代码/显存故障）**：17:32:52 启动的 S3 链 v2（会话 `6581`）与 Post-S3 守候队列（会话 `94442`）在 **17:36:58 被 Windows 开始菜单正常关机终止**（事件 1074，`StartMenuExperienceHost.exe` 代表用户 `YiLei` 关机；17:37:13 事件 6006；17:38:24 重开机），此后机器空闲至 21:51。中断时 MOT17 仅跑至第 1/7 轮约 4 分钟，**0 checkpoint、0 `results.csv`、0 验证指标**（残留目录只有 `args.yaml` 与空 `weights/`）。
> - **已完成只读核验与隔离恢复**：① 盲测 41 缓存哈希、封存清单哈希、密封 GT zip 容器哈希与明文 0 GT 全过；Python 3.11.16 / ultralytics 8.4.148 未变；② 残留目录已用 `shutil.move` **隔离归档（未删除）**到 `G:\基准测试\_models_trackb\_quarantine_interrupted_runs\..._os_shutdown_20261225_173658` 并写事故 JSON（SHA `3C66CBF2…2ECA8BB`）；③ 恢复链脚本 `run_s3_det_chain_v2_resume_after_shutdown.py`（SHA `423F4328…60CB`）**逐字节复用原链 v2 预注册（`F655EC83…`）与原 MOT17 manifest（`C4212A7F…`）**，三域全部从初始 `yolo26l.pt` 重新固定轮次训练（batch=4，epochs=7/4/3），调用原 pin runner（SHA 未变）；`--dry-check` 已全过；④ **Post-S3 总队列 `run_post_s3_gpu_queue.py` 原代码零改动重新守候**（所有 `open('x')` 前置文件/目录均不存在）。
> - **运行期硬纪律**：① **切勿在 GPU 训练/后处理长链运行期间关机或重启电脑**（本次中断即开始菜单关机所致）；② `run_s3_one_det_train.py` 在**每个域启动前**断言受控树 `dirty == ""`（不 pin HEAD，但 pin `mot_v2_det_train.py`/`mot_v2_reid.py`/`mot_v2_cache.py`/`mot_v2_types.py` 四个代码 SHA 与 runner SHA；S4 另 pin `system_tracker.py` 与 S4 脚本），故训练期间改文档必须**立即本地提交**，改代码文件则会触发 pin 失败；③ 解冻账号状态不变：MOT17/MOT20 仍待审核，DanceTrack 可提交但**未经用户对单次上传明确同意绝不上传**，未做任何上传、未 push。恢复前全套件实测 3 passed, 2 skipped\（代码零改动）。

> **1.1.8 最新时点（约 17:40，优先于下方所有时点块）**：
> - **三域 ReID 与 18 份重嵌入已全部完成**：MOT20 ReID 训练早已完成 30 轮，原链仅在写摘要字典时因 `KeyError('git_commit')`（manifest 里叫 `git_commit_at_manifest_write`）退出；已通过 `run_s2b_mot20_reembed_recovery.py` **零重训**恢复：校验 `last.pt`（SHA `5F1A7F05391B7CD5E4064E87B7C5B9E32E96D1C66450012BE6D230BD1B35997E`）、补写结果 JSON、跑完 6 份重嵌入并写出 `track_b_s2b_mot20_reembed_completion.json`（SHA `ECEAFA07…46E5C`）。三域 ReID `last.pt` 与 18 份 2048 维重嵌入全部就绪（MOT17 `5449023C…`、DanceTrack `D6DA0935…`、MOT20 `5F1A7F05…`）。
> - **S3 微基准踩坑与修复（已实测解决）**：v1 链微基准用 `YOLO(pt).model` 的 EMA 推理张量（`requires_grad=False`）且没对 `[3]` loss 向量 `.sum()` 导致首步 backward 报错退出（未训任何检测器）；修正微基准 `s3_det_gpu_benchmark_v2.py` 用新建 `DetectionModel(cfg, nc=1)` + `model.load(src)` + `.sum()` 跑通。实测发现 **`yolo26l` 在 `imgsz=1280` 下 `batch=6` 峰值显存分配 `16,164 MiB` 超物理显存引发 Windows WDDM 换页**（每步 7.19s、0.83 图/秒，比 `batch=4` 慢 14 倍；`batch=8` 卡死超 4 分钟已被终止）——预注册的 `≤12,500 MiB` 规则成功在训练前拦截，最终 `batch=4`（`10,911.9 MiB`、0.336s/步）入选。微基准 JSON `track_b_s3_det_gpu_benchmark.json`（SHA `A54DFB78…8044`）已验证落盘。
> - **S3 链 v2 已启动（新会话 ID 由本批操作记录/进程查询确认）**：`mot_v2_det_train.py` 加了 `warmup_epochs`（默认 `1.0`，新 SHA `93E60DCF…A4D3`），链脚本 `G:\基准测试\_mot_v2_runs\s3_det_scripts\run_s3_det_chain_v2.py` 自写 `track_b_s3_det_chain_prereg_v2.json`（`open('x')`，固定 `batch=4` 与图像浏览预算 `epochs`：`MOT17=7`、`MOT20=4`、`DanceTrack=3`），顺序在 `G:\基准测试\_models_trackb\det_s3_yolo26l_runs\` 下训三域检测器 `last.pt`（每域独立 manifest `track_b_det_train_<domain>_manifest.json` 与 result JSON），最后写 `track_b_s3_det_chain_completion.json`。
> - **Post-S3 总队列会话 `94442` 仍在正常守候（千万不要重复启动或杀掉）**：它等 `track_b_s3_det_chain_completion.json` 出现后自动做 Stage A（S3 dev 双 NMS 缓存 → `track_b_s3_dev_dual_nms_caches_manifest.json`）→ S4 冒烟 → S4 全量 D/M 掩码线索（`track_b_s4_cue_full_d_manifest.json`、`track_b_s4_cue_full_m_manifest.json`）。后续 S3/S4 纯 CPU 预注册消融按协议 §10.7 的一键脚本执行即可。全仓库当前冻结文件：`mot_v2_reid.py`、`mot_v2_cache.py`、`mot_v2_types.py`、`mot_v2_det_train.py`（链 v2 pin 哈希校验用），受控树改动须立即测试提交保持 `dirty == ""`。

> **1.1.7 最新时点（约 16:42，优先于下方所有时点块）**：
> - **R3 预注册已完成并提交文档（紧随 1.1.6 `ddb360d` 之后的 docs 提交，全套件 2303 passed, 2 skipped，代码零改动）**：在身份不相交 `cross` 特征上固定 2×2×2（`w_app {0.5,0.7}` × `normalize {F,T}` × `init_match_thr {0.70,0.80}`）对实时旧特征锚点的**未放宽 B2 原 8 门**——**0/8 过门、`selected_tag=null`、`blind_candidate=null`**（预注册 SHA `E5C80D47…4F0`，`selection.json` SHA `47BCA95F…B1A6`，55 锚点 txt 逐字节一致/指标 0 差/blind 哈希不变，运行目录 `G:\基准测试\_mot_v2_runs\track_b_r3_cross_reid_calib`）。亮点与边界：① `c_w07_n0_t070` **过了 7/8 门**（D HOTA 48.128、等权 +1.187、4/5 折胜、IDSW 1508<1520、Frag 3076<3142、M mean +0.161、M IDSW 805→664），**仅卡 `m3`（minA2 51.296 vs 51.754）**；② `c_w07_n1_t070` D HOTA 48.627、IDF1 50.354 超 tt IDF1 但 IDSW 1679 与折胜 3/5 未过；③ 非归一化 `n0` 比 `n1` 稳、放宽 `thr` 到 0.80 一致变差。
> - **R 系列 `no_escape` 停止线（硬纪律）**：**禁止再开 R4/R5 扫 `w_app` 或 `init_match_thr` 去追 `m3`**（防对已多次使用的 dev 池过拟合）；R3/S2 所有未过门配置严禁拿去跑 `blind_reserved`、`half_val`、MOT20 train、旧 DanceTrack `val`。后续只等已布防的**正交强机制**结果。
> - **当前后台 GPU 队列状态与后续纯 CPU 步骤**：
  1. 当前 `18572`（S2b MOT20 ReID，16:22 开训 30 轮 2,178 类，预计 ~16:55 出 `last.pt` 后 6 份跨域重嵌入 → 写 `track_b_s2b_mot20_reembed_completion.json`）。
  2. `76406`（S3 检测器链自动接力：等 S2b 标记+进程退出 → 合成微基准 → 按预注册公式定 `batch`/`epochs` → 顺序训三域 `yolo26l` `last.pt` → 写 `track_b_s3_det_chain_completion.json`）。
  3. `94442`（Post-S3 队列：等 S3 完成 → 构建 S3 dev 双 NMS 缓存写 `track_b_s3_dev_dual_nms_caches_manifest.json` → S4 冒烟 → S4 全量 D/M 掩码线索写 `track_b_s4_cue_full_d_manifest.json` 和 `..._full_m_manifest.json`）。
  4. **S3 缓存清单出来后（纯 CPU）**：运行 `unified_dev_scripts\build_s3_det_dev_prereg.py` 并用 `run_unified_dev_ablation.py` 先 `--validate-only` 再正式跑 S3 检测器/候选池预注册（13 tag，固定门已写好，与 S2 的 ReID 模型保持一致隔离检测框贡献）。
  5. **S4 全量 D/M 清单出来后（纯 CPU）**：运行 `build_s4_mask_dev_prereg.py` 再 `--validate-only` 与正式跑 S4 掩码消融（7 tag，`mask_mix {0.25,0.40}` 对 `0` 配对）。
  6. 跑所有统一运行器时从 prereg JSON 算 SHA-256 传给 `--prereg-sha`，且正式运行几分钟内**不要修改其 `code_pin_sha256` 中的仓库文件**；`selection.json` 无过门如实写 `null`。

> **1.1.6 最新时点（约 16:35，覆盖下方 1.1.3/1.1.4/1.1.5 的时点描述；已提交至 `888eaad` 之后的文档提交，未 push）**：
> - **S2 两个 ReID `last.pt` 与 12 份重嵌入全部完成**：MOT17 `last.pt` SHA `5449023C…59D`，DanceTrack `last.pt` SHA `D6DA093525B231483A7D0ACDA48AFB510F2536C9D1C1A06E0AFD874487AFE1B2`（v2 manifest SHA `2AFA3689…A1B0`，commit `d8d4eb7`），均固定 30 轮 2400 步、零 `best.pt`、训练期零评测。12 份重嵌入在 `G:\基准测试\_mot_v2_cache_trackb\reid_s2\`（`reid_mot17_rn50` 与 `reid_dt_traindev_rn50` 各 6 份），规范标记 `track_b_s2_reembed_completion.json` 已于 16:21:49 落盘。
> - **S2 跨域身份不相交 ReID 预注册结果（已跑完，退出码 0，387.2s）**：预注册 SHA `95FAE9A9…F3162`，`selection.json` SHA `29814D2B…A04BB`。55 个 B2 锚点 txt 逐字节一致、指标差 0.0，blind 封存前后不变。**正式判定：0/4 过门、`selected_tag=null`。** 正向事实：跨域 ReID 在全部 4 个固定 tracker 上 D `meanSeqHOTA/AssA/IDF1` 齐升且 D `IDSW` 齐降（`l0_w00_n1_m3` D 等权 HOTA +1.066、IDF1 +1.039、IDSW −14、4/5 折胜，仅卡 M 总 IDSW 693→712 +19；`l1_w00_n0_m3` 仅卡折胜 3/5 和 Frag +21，其 M HOTA +0.366、minA2 +0.341、M IDSW −69）；M `meanHOTA5/IDF1_5/Frag` 也 4/4 向好。未过主因是折间方差与固定代价权重未适配新余弦相似度分布（M `pow18`/`minA2` 小降）。**同域 `in` 出现 D HOTA +6.1 的虚高（身份记忆通胀），严禁当泛化证据外推 test。** 完整表在协议 §10.6。
> - **当前后台自动 GPU 队列（仍在跑，严禁重复启动）**：当前 `18572`（S2b MOT20 ReID：2,178 类 / 962,954 样本，16:22 开训，预计 ~16:50 出 `last.pt` 后 6 份重嵌入 → 写 `track_b_s2b_mot20_reembed_completion.json`）；`76406`（S3 检测器链：等 S2b 标记自动跑合成微基准并按显存/墙钟公式写各域 manifest → 顺序训 `mot17_train`、`mot20_train`、`dancetrack_train_dev` 三个 `yolo26l` 检测器 `last.pt` → 写 `track_b_s3_det_chain_completion.json`）；`94442`（Post-S3 总队列：等 S3 完成 → Stage A 构建 S3 允许 dev 双 NMS 缓存并写 `track_b_s3_dev_dual_nms_caches_manifest.json` → S4 冒烟 → S4 全量 D/M 掩码线索并写 `track_b_s4_cue_full_d_manifest.json` 和 `track_b_s4_cue_full_m_manifest.json`）。
> - **后续纯 CPU 一键预注册消融脚本已全部备好（在缓存清单出现后执行，运行期间勿改 `code_pin_sha256` 的仓库文件）**：
  - S3 检测器消融：先跑 `E:\Vision Bata\venv\Scripts\python.exe -B -X utf8 G:\基准测试\_mot_v2_runs\unified_dev_scripts\build_s3_det_dev_prereg.py`，再读 `track_b_s3_det_dev_prereg.json` 的 SHA-256 调用 `run_unified_dev_ablation.py --prereg <路径> --prereg-sha <sha> --validate-only` 预检，再去掉 `--validate-only` 正式运行（13 tag，固定门与机选预注册已内置）。统一运行器 `--validate-only` 已实测 1.77s 通过且不建目录。
  - S4 掩码线索消融（待 `track_b_s4_cue_full_d_manifest.json` 和 `..._full_m_manifest.json` 都有后）：跑 `build_s4_mask_dev_prereg.py`，再同样 `--validate-only` 后正式跑（7 tag，`mask_mix {0.25,0.40}` 对 `mask_mix=0` 配对，预注册门已内置）。
  - 两个 builder 与统一运行器都在 `G:\基准测试\_mot_v2_runs\unified_dev_scripts\`。严禁在 S3 训练时让仓库受控树处于未提交 dirty 状态（S3 子进程启动检查 `dirty == ""`）；严禁改动各链 pin 住的 `mot_v2_reid.py`、`mot_v2_cache.py`、`mot_v2_types.py`、`mot_v2_det_train.py`、`system_tracker.py`。

> **1.1.5 时点快照（约 15:35，覆盖下方关于“DanceTrack 尚未启动/待运行构建器”的旧句）**：
> - **已提交**：1.1.4 代码与模块提交 `d8d4eb7`（`d8d4eb72d7675f9b574db7637d0bcf68ff1b11a6`），DanceTrack v2 manifest 已生成（`track_b_reid_train_dancetrack_train_dev_manifest_v2.json`，SHA `2AFA368958A23BB3BDC618F471CCFEFB51BEC686264E6B12950A9564A861A1B0`）并于 **15:28:59 通过全部启动前检查开始训练**（runner `run_s2_reid_train_v2.py`，当前受控树干净 commit 之后只会有本 1.1.5 打包器提交——不影响已在跑的训练，其运行期 `verify_pins` 只核对 `mot_v2_reid.py` 等 4 个未改文件哈希）。
> - **当前后台四个串行/守候会话（严禁重复启动）**：`13162` = S2 resume（正在跑 DanceTrack ReID 30 轮训练 → 12 份重嵌入 → 写 `track_b_s2_reembed_completion.json`）；`18572` = S2b MOT20 ReID 链（等 S2 标记）；`76406` = S3 三检测器链（等 S2b 标记）；`94442` = Post-S3 总队列（等 S3 标记与进程退出 → S3 dev 双 NMS 缓存 `build_s3_det_dev_caches.py` → S4 35 帧冒烟 → S4 全量 D 池 20 序列线索 → S4 全量 M 池 7 序列前 H 帧线索，全部写规范 manifest/标记到 `specs`）。接手时先用 `Get-CimInstance Win32_Process` 和 `G:\基准测试\_mot_v2_runs\specs\track_b_*completion*.json` / `track_b_s2_reembed_completion.json` 等标记文件判断推进到了哪一棒。
> - **已完成可并行的 CPU 工作**：S2 ReID 双 dev 预注册脚本已备好在 `G:\基准测试\_mot_v2_runs\s2_reid_dev_scripts\`——一旦 S2 的 `track_b_s2_reembed_completion.json` 出现（预计 ~16:10 前后），主会话或下一棒即可**纯 CPU**先运行 `build_s2_reid_dev_prereg.py`（`open('x')` 写 dev 预注册）再运行 `run_s2_reid_dev_prereg.py`（825 个跟踪任务 + 分组 TrackEval，几分钟左右，结果写 `run_dir/s2_reid_dev_report.md` 与 `selection.json`，55 个 B2 锚点 txt 与指标 `diff=0.0` 硬核验失败则不产 ranking 并退出码 2）。注意运行该 runner 的几分钟内不要改动 `code_pin_sha256` 里的 `benchmark/` 文件（运行器会前后核对哈希）。
> - **S5 打包器已就绪**：新增 `benchmark/mot_v2_submission_pack.py`（协议 §10.5），新增 4 项单测，全套件实测 **2303 passed, 2 skipped**（提交前最终树实测）。上传候选包必须经 `prepare_upload_candidate_pack` 并绑定用户在已登录浏览器下载核对的公开提交 zip 的实测 SHA-256；打包器本身绝不执行上传。

> **1.1.4 最新进展与关键执行状态（优先于下方所有时点描述；详见协议 1.1.4 §10）**：
> - **S2 MOT17 ReID `last.pt` 已完成**：`G:\基准测试\_models_trackb\reid_mot17_rn50_e30_p32k4_b80_s20261225\last.pt`，SHA-256 `5449023C82BC7CB49044F8E3A33D77A795902D4FCCEA10A2CF5FE6C37DF4659D`（30 轮固定 2,400 步，`best.pt` 不存在，训练期零跟踪评测，blind 前后核验通过）。
> - **DanceTrack 首启事故与不可变处置（已排障清楚）**：原 `run_s2_reid_train.py` 第 108 行把 `str(g)` 与 `Path.resolve()`（`WindowsPath` 对象）用 `==` 比较（`str==Path` 恒 False），导致 DanceTrack 在**创建 `out_dir` 之前、训练之前**直接 AssertionError 退出（零权重、零 `out_dir` 残留），原编排器会话随之退出，原 S2 完成标记未生成（S2b/S3 守候链仍在安全等待）。**已保留原 runner 与 manifest 不动**，新建 `run_s2_reid_train_v2.py`（SHA `C9D9173FB803C5DA3BF1BE8CFEE3FB4910F865D3C86DF1192EBC46A7D8E6DA5B`，`Path.relative_to` 结构比较）与 `build_dt_reid_manifest_v2.py`、`run_s2_resume_dancetrack_and_reembed.py`（均在 `G:\基准测试\_mot_v2_runs\s2_reid_scripts\`，AST 全过）：commit 本 1.1.4 干净树后立即运行 `build_dt_reid_manifest_v2.py` 写 `track_b_reid_train_dancetrack_train_dev_manifest_v2.json`（`open('x')`，超参/GT/样本数/`out_dir` 与原 manifest 硬断言相等并记 `supersedes`），随后后台启动 `run_s2_resume_dancetrack_and_reembed.py`（复用 MOT17 `last.pt` → 训 DanceTrack 30 轮 `last.pt` → 跑 12 份重嵌入 → 写规范 `track_b_s2_reembed_completion.json`）。
> - **后台已布好的自动 GPU 串行队列（不要重复启动！先用 `Get-CimInstance` 与标记文件检查是否已在跑）**：① S2 resume（DanceTrack 训练+重嵌入）→ 写 `track_b_s2_reembed_completion.json`；② 已在守候的 S2b MOT20 ReID 链（会话 18572，等①标记 → 训 MOT20 ReID `last.pt` + 6 份重嵌入 → 写 `track_b_s2b_mot20_reembed_completion.json`）；③ 已在守候的 S3 检测器链（会话 76406，等②标记且 S2/S2b 进程全退出 + 15s 冷却 → 合成微基准按显存/墙钟预算定 `batch`/`epochs` → 写链预注册与每域 manifest → 顺序训 `mot17_train`、`mot20_train`、`dancetrack_train_dev` 三个 `yolo26l` 检测器 `last.pt` → 写 `track_b_s3_det_chain_completion.json`）。
> - **可立即并行做的 CPU 任务（不占 GPU，避免拖慢训练）**：① ①完成后先跑 `build_s2_reid_dev_prereg.py` 再跑 `run_s2_reid_dev_prereg.py`（脚本在 `G:\基准测试\_mot_v2_runs\s2_reid_dev_scripts\`，已 AST 通过；8 条跨域身份不相交配对硬门、55 个 B2 锚点 txt/指标完整性铁证，预计几分钟 CPU），如实归档 `selected_tag`（或 `null`）；② 后续 S3 训练完成后运行 `build_s3_det_dev_caches.py`（只跑允许 dev 的 `half_dev` 五条件与 `train_dev` 双 NMS 池，**绝不提前推理官方 test 图像**）。
> - **本批已提交的新仓库模块**：`benchmark/mot_v2_det_train.py`（S3 零验证 `last.pt` 训练与 YOLO 标签构建，CPU 端到端 smoke 已过）、`benchmark/mot_v2_proto/mask_cues.py`、`benchmark/mot_v2_dual_pool.py`；`system_tracker.py` 新增默认 `mask_mix=0.0` 与可选 `mask_cues` 参数（1,200 次对改前快照 `np.array_equal` 对拍全过）。全套件 **2299 passed, 2 skipped**。
> - **S4/S3 血泪源码坑（务必牢记，详见协议 §10.3/§10.4）**：
  - YOLO26 做双 NMS 候选池必须 `model.end2end = False`（否则 `non_max_suppression` 的 end2end 分支忽略 `iou_thres`）；`non_max_suppression` 会原地改输入 `xywh→xyxy`，**每次 NMS 必须各传 `raw.clone()`**；NMS 放在 `torch.inference_mode()` 块内执行。官方方形 letterbox 用 `LetterBox(new_shape=(imgsz,imgsz), auto=False, scaleup=True, stride=32)`（不是 `auto=True`）配 `ops.scale_boxes`。
  - 当前 `venv` 的 PyTorch `2.11.0+cu128` **编译时没带 FlashAttention**（且 cuDNN SDPA 默认关），SAM2 跑 FP32 慢约 6 倍——**SAM2 推理必须包 `torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16)`（并开 TF32）**，绝不为此修改 `venv`。S4 采用 `W=30`、首帧参考框 `B_max=4` 的**批量窗口 cohort**（G: `sam2_batched_cohort.py`，锚点帧 `t0` 不发掩码线索，只有 `t>t0` 纯传播帧输出，前缀逐位因果已证，与官方 BF16 平均掩码 IoU 0.9996）；全量 D+M dev 线索估算 GPU 约 80 分钟。严禁“参考轨单帧缺输出就立刻 remove 再下帧重建 cond”（会导致 cond 帧无限膨胀卡死速度）。正式 S4 线索生成脚本须基于 `sam2_batched_cohort.py` 开 BF16 autocast 运行。
  - S3 训练中 `results.csv` 出现 `metrics/*` 零占位列的根因是 `trainer.py:439` 预填 `self.metrics`——`FixedLastEpochDetectionTrainer` 已通过 `get_validator` stub + `label_loss_items(val)->[]` 根治，实测 `results.csv` 纯 8 列 train loss/lr。Ultralytics 首次运行自动下载了绘图字体 `Arial.ttf`（约 755 KB，非数据集/权重）到 G: `_yolo_cfg_trackb\Ultralytics\Arial.ttf`，已缓存后续不再下载。

> **定位**：本块是第八次交接之后的**最新状态增量**，与下方第八次交接共同构成当前完整上下文。凡第八次交接中的“用户尚未批准下载 D1–D6”“MOT20 test 本地缺失”等时点描述，均已被本块取代；红线、目标水位、授权边界与预注册 SOP 不变。完整证据、哈希与源码契约见 `docs/mot-trackb-system-sota-protocol.md` **1.1.2 §8**。
> **红线复核**：20 条 `blind_reserved` 连图像/GT/缓存 100% 未触碰（仅按 SOP 核验容器哈希、41 缓存哈希与 0 GT 元数据）；`ai/`、`rust/`、产品 golden 零改动；未做任何官方上传，未 push；未往 E: `venv` 安装/修改任何包。

> **1.1.3 增量（最新）**：上一批 5 文件已本地提交 `9312446c4f8f1395bf5ada814478c7bf3f90bb1b`（未 push）。随后 `mot_v2_reid.py` 按协议 §8.4/§9.1 加入 `io_workers`（默认 `1` 逐行不变；`>1` 用 `ThreadPoolExecutor.map` 并发纯解码裁剪、工作线程零 RNG、主线程按原顺序串行跑增广），新增第 6 项单测证明 `io_workers=1` 与 `4` 的 `backbone_state_dict` 全张量 `torch.equal` 且损失日志逐项相等，全套件实测 **2283 passed, 2 skipped**（74.34s）。当前 `mot_v2_reid.py` SHA-256 为 **`9751D135BF928EF36470380C71E547DA32AF3D19F90F63D75931C3E05E844990`**（下方 §C 旧哈希为 1.1.2 时点），`tests/test_mot_v2_reid.py` SHA-256 为 `B905731256F4AE0FA1F04ABB1EE9F74F944B3E964B0209E1795D341CA7CFD917`（6 项全过）。
> **S2 训练前预检与固定超参已锁定（协议 1.1.3 §9）**：预检 JSON `G:\基准测试\_mot_v2_runs\specs\track_b_s2_reid_preflight_stats_20261225.json`（SHA `645C9EBC…FC538`）确认 MOT17 7 个 `-FRCNN` train GT 得 509 类/89,682 样本、DanceTrack `train_dev` 20 序列得 199 类/169,332 样本（采集参数 `min_track_frames=4, max_crops_per_identity=3000, min_visibility=0.2, seed=20261225`）。两域固定超参为 `epochs=30`、PK `32x4`、`batches_per_epoch=80`（共 2400 固定步）、`lr=3e-4`、`weight_decay=5e-4`、`triplet_margin=0.3`、`img_hw=(256,128)`、`io_workers=8`、`seed=20261225`，骨干只用本地 D6（SHA `11AD3FA6…379CA`），只用 `last.pt`；训练 manifest 路径、`out_dir`（两目录当前均不存在）见协议 §9.2 表。ReID 消融采用“同固定 `SystemMotTracker` 配置（直接取 B2 预注册 `l1_w00_n0_m3`、`l1_w00_n1_m3`、`l1_w00_n1_m2`、`l0_w00_n1_m3` 四格原参数）下配对比较 + 身份不相交跨域 ReID（MOT17 ReID→DanceTrack `train_dev`、DanceTrack ReID→MOT17 `half_dev`）为主证据 + 旧 `anchor_cm_qfix_z1` 在 `old_osnet512` 上与历史逐字节核对”，正式 runner 预注册 JSON 在重嵌入缓存完成后、跟踪启动前 `open('x')` 写入。

## A. 当前 Git / 测试 / 账号 / 授权快照

- 分支 `codex/mot-v2-tracker`；上一轮交接基线 HEAD 为 `e78b550582cf333096f975df2547aeac701fe58b`。本进展块对应的提交为纯文档 + `benchmark/mot_v2_reid.py` + `tests/test_mot_v2_reid.py` 的本地提交（短 sha 见 `git log -1`，未 push）。用户未跟踪文件（`.mavis/`、`yolo*.pt`、cutover repeat JSON）原样未动。
- 全套件 `venv\Scripts\python.exe -m pytest tests/` 实测 **2282 passed, 2 skipped**（65.20s；较第八次基线净增 1 个 ReID 非 ASCII/8 位回归测试）。
- **账号状态（用户原话确认）**：MOT17 `10049` = **已申请待审核**，MOT20 `10050` = **已申请待审核**，DanceTrack `14885` = **已通过审核，页面可提交**。MOT20 页头曾显示“当前活跃阶段：无”，且尚未经用户截图确认 `我的投稿` 上传入口（注册仍在待审核，审核通过后再请用户确认）。
- **授权状态**：用户批准了 **Q4 方案甲全包下载**；**没有批准任何一次上传**（DanceTrack“已经可以提交”只是状态说明）。后续任何上传必须单独 `open('x')` 预注册并取得用户对该次的明确同意；MOT17/MOT20 审核通过前不上传。

## B. 已完成下载、物化与 S1 SAM2 沙箱（全部核验通过）

1. **Q4 不可变证据链**：
   - 下载前批准 manifest：`G:\基准测试\_mot_v2_runs\specs\track_b_q4_plan_a_download_approval_20261225T061719Z.json`（SHA-256 `5CFD238BEE8BAF11A2A8D29EE17D991BB0D03A8C5ACEEDEA2F1616F413DE006E`）。
   - 下载后完成 manifest：`G:\基准测试\_mot_v2_runs\specs\track_b_q4_plan_a_download_completion_20261225T063152Z.json`（SHA-256 `61CE0D6B5A58C42F5A096E0BA897BE8A12A03E91A6832DB80E13AD729E22E7E1`）。含 10 个外部文件精确字节与 SHA-256、G: venv freeze、E: venv 零变化证明。
   - 外部文件合计 **5,911,584,258 B** + PyPI 约 **0.65 MB**（总计约 **5.913 GB**）：
     - D1 `G:\基准测试\_downloads\MOT20_full_5gb.zip`（`5,028,926,248` B，SHA `EBCF0E3D…BDD7`）；原 5,242,880 B 残卷 `MOT20.zip` 未覆盖未读取。
     - D2 Small `.pt`（`184,416,285` B，SHA `6D1AA6F3…C4D38`）+ yaml，位于 `G:\基准测试\_models_trackb\sam2\sam2.1-hiera-small\`；D3 Base+ `.pt`（`323,606,802` B，SHA `A2345AED…04C5`）+ `sam2.1_hiera_b+.yaml`，位于 `...\sam2.1-hiera-base-plus\`（URL 的 `+` 用 `%2B`）。两个 `.pt` 均与 HF LFS `X-Linked-ETag` 完全一致。
     - D4 Meta `sam2` 源码 zip（commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`，`55,952,852` B，SHA `FE93082A…D137`）解到 `G:\基准测试\_external_trackers\sam2-2b90b9f5ceec907a1c18123530e92e794ad901a4\`（Apache-2.0）。
     - D5 YOLO26 m/l/x（`yolo26m.pt` SHA `401CEA9A…0B7`、`yolo26l.pt` SHA `9FE3C544…26`、`yolo26x.pt` SHA `9FDD44A3…92`，精确匹配 `v8.4.0` 资产字节），位于 `G:\基准测试\_models_trackb\yolo26_pretrained\`（AGPL-3.0 研究用，绝不入 git）。
     - D6 `G:\基准测试\_models_trackb\reid_pretrained\resnet50-11ad3fa6.pth`（精确 `102,540,417` B，SHA `11AD3FA62CA79E40ADDFD354A8EC4B7C75143B3038B8D2A807FBC68DEAB379CA`）。
2. **三大官方 test 图像已 100% 本地就绪（全部 0 GT）**：
   - MOT17 test `G:\基准测试\MOTChallenge\MOT17\test`（7 个 `-FRCNN` 共 **5,919** 帧）；
   - MOT20 test 新物化到 `G:\基准测试\MOTChallenge\MOT20\test`（`MOT20-04/06/07/08` = `2080/1008/585/806` 共 **4,479** 帧；只抽 `img1/*.jpg` 与 `seqinfo.ini`，train 8,960 项和其他 `gt`/`det` 等 18 项字节从未打开，0 `gt`/`det`；manifest SHA `A6974438…CDEE5`）；原 `MOT20\train` 未动；
   - DanceTrack test `G:\基准测试\DanceTrack\test_input`（35 序列 **38,551** 帧）。
3. **S1 G: SAM2 环境已就绪且 smoke 三项逐位证明全过**（细节与参数见协议 §8.3）：
   - 独立解释器：`G:\基准测试\_venvs\sam2\Scripts\python.exe`（调用加 `-B -X utf8` 并设 `PYTHONDONTWRITEBYTECODE=1`，工作目录用 `G:\基准测试\_mot_v2_runs` 等非 `sam2` 仓库父目录）。
   - 只装 G: venv：`hydra-core==1.3.8`、`omegaconf==2.3.1`、`antlr4-python3-runtime==4.9.3`、`iopath==0.1.10`、`portalocker==4.5.0`、`tqdm==4.70.2` 与本地源码 `SAM-2==1.0`（`SAM2_BUILD_CUDA=0`，`_C` 未编译故 hole-fill 打一次警告跳过，确定一致）；`torch 2.11.0+cu128`/`cv2`/`numpy` 由 `.pth` 把 E: `site-packages` 追加到 `sys.path` 末尾只读复用。E: `venv` `pip freeze` diff=0、47,294 文件数不变、最大写入时间 `2026-12-24T03:03:50Z` 不变。
   - 调用方式：`import sam2` 后 `from sam2.build_sam import build_sam2_video_predictor`，传 `config_file="configs/sam2.1/sam2.1_hiera_s.yaml"`（Base+ 为 `sam2.1_hiera_b+.yaml`）+ 本地 `.pt` `ckpt_path`，`vos_optimized=False`。Meta `.pt` 配 G: 包内 Meta 原生 yaml（HF 同名 yaml 有少量行差异）。
   - Smoke（纯合成 36 帧，`G:\基准测试\_mot_v2_runs\sam2_s1_smoke_result_v2.json`，SHA `244C47BF…86BC`）全过：① 自研 `LazyFrameList` 与官方解码像素逐位等（**严禁用官方 `async_loading_frames=True`**，其后台线程缓存全帧会吃 ~19 GB RAM）；② O(1) 懒加载 + 有界剪枝（每轨 non-cond 峰值恒 25）在“仅出生 prompt”和“每 4 帧已跟踪帧 re-prompt”下均与官方无剪枝 **36/36 帧 `torch.equal`**；③ 只跑前 24 帧停止与全长 36 帧的前 24 帧 **24/24 帧 `torch.equal`（严格因果）**。`video_res_masks` 是 logits（`>0.0` 为前景），`non_overlap_masks=False`。峰值显存 3.20 GiB，Small 加载 0.95s。

## C. `mot_v2_reid.py` 1.1.2 修复（正式训练用新 SHA，勿用 §6.5 旧哈希）

- 根因与修复详见协议 §8.4：DanceTrack 图像为 **8 位零填充**（`00000001.jpg`），且 `G:\基准测试` 中文路径下 `cv2.imread` 返回 `None`——旧版硬编码 `{frame:06d}.jpg` + `cv2.imread` 在真实数据上必挂。现改为 `_resolve_seq_frame_paths`（按 `int(stem)` 每序列建一次表，拒绝重复数字主干歧义）+ `_read_bgr_unicode`（`np.fromfile` + `cv2.imdecode`），并让输出 `meta.json` 保留源 `dataset/split/det_key/has_p3/has_gmc` 等键。写后框/conf/GMC/P3 逐位不变与特征 L2 归一校验保持不变。
- **新 SHA-256**：`benchmark/mot_v2_reid.py` = `11416354487F132019C9A400F0B01275BE0DF352F98A4B09A824F5E191DD0774`；`tests/test_mot_v2_reid.py` = `B6AE9B64B5A30DC0A366E777F36DFBDC833545FBFDA4A96693CE03F4488D5CE2`（5 项测试全过）。
- **Windows OpenCV 通用铁律（本会话新踩实）**：Windows 上 `cv2.imread` / `cv2.imwrite` 遇到非 ASCII 路径（含 `G:\基准测试`）会静默失败；写图一律用 PIL 或 `cv2.imencode` 后 `Path.write_bytes`，读图用 `np.fromfile` + `cv2.imdecode`（或仓库 `mot_v2_features.read_frame_bgr`）。

## D. 下一步立即执行顺序与已查明的源码坑（S2 → S3 → S4 → S5）

1. **S2 目标域强 ReID `last.pt` 训练 + 重嵌入 + 双 dev 预注册**：
   - 训练前先处理读图 I/O 瓶颈：`train_reid_sgd` 的 `num_workers` 是死参数，单进程 `_FrameCache` 对 PK 随机采样命中率极低；可加默认 `io_workers=1` 参数保持原默认逐位不变，用 `ThreadPoolExecutor.map` 按序并发解码 RGB（不碰 RNG），以 `io_workers=1` 对 `io_workers=4` CPU 短训 `backbone_state_dict` 逐参数 `torch.equal` 单测锁定，再固定写进 manifest。任何代码改动后跑全套件、更新文档再提交，pin 新提交与新文件哈希。
   - 固定超参 manifest（`open('x')` 到 `G:\基准测试\_mot_v2_runs\specs\track_b_reid_train_<domain>_manifest.json`）写死 `epochs/lr/weight_decay/PK batch(如32x4)/batches_per_epoch/triplet_margin/img_hw=(256,128)/seed/min_visibility/min_track_frames/io_workers`；运行器**显式逐项断言调用参数 == manifest 字段**（`train_reid_sgd` 只哈希 manifest 不比对参数）。
   - MOT17 ReID 训练只用 7 个 `-FRCNN` train GT（`G:\基准测试\MOTChallenge\MOT17\train\<seq>\gt\gt.txt`，`seq_image_roots` 的 key 为 `MOT17-XX-FRCNN`），骨干只用本地 D6（严禁 `_finetune` 的 `best.pt`）；DanceTrack ReID 只用 `train_dev` 20 序列 GT（严禁 `train_blind_input`）；MOT20 ReID 若训练只用 `MOT20\train` 4 序列 GT 固定轮次（绝不评测选模）。只使用 `last.pt`。
   - 重嵌入到 G: 全新缓存根（排他创建）：MOT17 `half_dev` 5 个条件缓存各出一个对应目录，`image_root` 传 `G:\基准测试\MOTChallenge\MOT17\train`（按缓存帧数 `t+1` 取前 H 帧图）；DanceTrack `train_dev` `image_root` 传 `G:\基准测试\DanceTrack\train_dev`（8 位名已支持）；如生成 NMS 0.95 `extra` 缓存也单独重嵌入（该函数对所有框提特征、不设 conf 阈值）。
   - 双 dev 预注册只在 `train_dev`（20 条）+ `half_dev`（五条件）评测；预注册写清“同新 L1 特征下的关联消融”与“对旧 OSNet 基线的系统级对照”两种对比关系，严禁把换输入带来的提升冒充关联机制本身增益。严禁拿未过门配置跑 `blind_reserved`、`half_val`、MOT20 train、旧 DanceTrack `val`。
2. **S3 强检测器固定轮次微调（严格零验证）与双 NMS 池**：
   - **Ultralytics `val=False` 仍会跑最后一轮验证、`best.pt` 和 `final_eval`**（`trainer.py:628, 675, 801, 977-990`），且 `data.yaml` 必须有 `val` 键并构建 `test_loader`（`data/utils.py:590-599`、`trainer.py:303`）。必须继承 `DetectionTrainer` 覆写 `validate()` 返回 `({}, None)`（不调用 `super()`）+ `final_eval()` 为 `pass`，传 `val=False, plots=False, save=True, exist_ok=False, deterministic=True` 与固定 `epochs`：`EarlyStopping` 遇 `None` fitness 恒不早停，`results.csv` 只有 train loss/lr，`best.pt` 与 `last.pt` 字节完全相同（训后断言 `sha256(best.pt)==sha256(last.pt)` 证明零按指标选模），推理**只取 `weights/last.pt`**。`data.yaml` 的 `val:` 指向同一 train 图像目录仅为满足加载器构建（永不迭代），绝不放 `half_val` 或任何 dev/test。
   - 标签严格 `class==1` 且 `conf>0`，label 文件名用实际图像 `stem`（兼容 DanceTrack 8 位），MOT17 只用 7 个 `-FRCNN`；图像硬链接到 G: 新目录，训练 run 与标签全在 G:。
   - `SystemMotTracker.update(..., extra_dets=...)` 的 `extra_dets` 必须传 **`DetFrame`**（带 `.xyxy/.conf/.feat_reid`，维度与主池一致 2048）；给了非零 ReID 特征就会参与余弦外观。`dets_95` 与主池 `dets` 分别建独立 `det_key` 缓存（默认 `det_key` 不含 NMS 值，必须显式区分防覆盖），差集去重规则（如 IoU 阈值或精确坐标 conf 匹配）预先 pin 进预注册（tracker 内部不去重）。用 15 行 adapter 包装 tracker 的 `update(dets, *, gmc=None, dt=1.0)` 把第 `t` 帧 `extra` `DetFrame` 传进去，即可原样复用 `run_tracker_sequence`（`mot_v2_eval.py:57` 本身不支持 `extra_dets`）。
3. **S4 因果 SAM2 掩码线索（预计算解耦优先）**：按固定不随候选关联权重变化的 prompt 规则逐帧因果跑 SAM2（用 §8.3 的 `LazyFrameList` + 每轨出生 1 次 cond + 有界 `prune_state` + 每帧单步新生成器模式），预计算每帧掩码框与候选框的 mask IoU/IoA/质量分 `.npz` 到 G:；仓库 `SystemMotTracker` 加默认 `"off"` 的 `mask_mem_mode` 开关消费缓存（关闭时 `np.array_equal` 逐位等价单测锁定），再写 `open('x')` 双 dev 预注册。非因果双向 mask 传播若做，只能归入 `full_system` 离线口径单独报告。
4. **S5 离线后处理与打包上传**：`offline_link.py`/`interpolate_gaps` 只在允许 dev 预注册调参；论文表分开 `online_only` 与 `full_system`。打包 zip 根目录平铺 10 列 `.txt`（MOT17 7 个 `-FRCNN` 复制成三后缀 + 非测试编号 dummy 的处理，优先用用户已登录浏览器在 `结果` 页下载开放下载的公开提交 zip 核对成员清单后 pin 进打包预注册，参考 `TrackTrack_official/tt_src/gen_test_file.py`；`starting_kit=None` 不要再找）。MOT20 上传前先让用户在登录态 `我的投稿` 确认按钮可用且指向正确阶段；平台排队显示“已提交”时绝不取消重传。

---

# 历史交接快照（第八次交接：赛道 B 系统级刷榜论文攻关总快照，2026-12-25；其中 Q4 未批/MOT20 test 缺失等时点状态已被上方 1.1.2 进展块取代）
> **写给下一位 Agent**：用户把本项目交给新会话继续完成。**请先严格按顺序只读以下文件再采取任何行动**：
> 1) 根目录 `AGENTS.md`（子代理纪律、双实现等价、文档沉淀与测试硬约束；用户级规则要求子代理模型为 `kimi-for-coding`、思考强度仅 high/max、spawn 时不得覆盖模型或低档位）；
> 2) 本文件本节（第八次交接，自包含最高优先级；下文第七次交接已降级为历史记录，冲突一律以本节和 Track B 专项协议 1.1.1 为准）；
> 3) `docs/mot-trackb-system-sota-protocol.md`（1.1.1，赛道 B 完整契约与首轮工程实现记录 §6）；
> 4) `docs/dancetrack-train-dev-blind-protocol.md`（1.4.0，盲测与 dev 隔离物理/密码学契约）；
> 5) `PROJECT_BIBLE.md` 的 §16、§17（以及 §11.2/§11.3 最新行）。
> **当前停住状态**：没有任何后台实验或下载进程在跑；没有等待收割的后台任务；**用户尚未批准任何外部下载（D1–D6 全部处于待批状态）**；未做任何官方服务器上传。下一棒开局**不要自动开跑训练/下载/上传**，先向用户确认 Q4 下载审批与 CodaBench 账号审核进展（见本节第 6 节）。

---

## 1. 五分钟环境快照（交接前已实测核验）

- **仓库与分支**：`E:\Vision Bata`（Windows，PowerShell 7），分支 `codex/mot-v2-tracker`（`main` 停在 `e8cb5a1`），**全部本地提交均未 push**。
- **本会话提交链**（时间从早到晚）：
  - `3412448` `docs(benchmark): 记录选项 A 双 dev 结构消融 0/7 负结果`
  - `906b8f0` `feat(benchmark): 增加关联结构开关并完成 B-算法双 dev 消融`（B-算法 0/12 `selected_tag=null`）
  - `28f29f0` `docs(benchmark): 建立赛道 B 系统级冲榜协议并核实官方渠道`（Track B 协议 1.0.0）
  - `2c47073`（完整哈希 `2c470736f47376dbe120a23fd990f1dadeab1a13`）`feat(benchmark): 增加系统级在线与离线及 ReID 模块并完成 B2 初筛`
  - 本次交接文档还有一个最终 `docs` 提交（短 sha 由本次会话最终回复告知用户，不在提交内容内自引用自身哈希）。HEAD 父提交即 `2c47073`。
- **全套件基线**：`venv\Scripts\python.exe -m pytest tests/` 在最近一次代码未变时实测 **`2281 passed, 2 skipped`**（约 57s，离线无需数据集可跑）。本次交接为纯文档改动，提交前会在最终树上再跑一次全绿并写入状态头（各文档状态头已写 `2281`）。
- **Python 与硬件（`venv` 不可变铁律）**：固定用 `E:\Vision Bata\venv\Scripts\python.exe`（Python `3.11.16`，`torch 2.11.0+cu128` CUDA 可用，`ultralytics 8.4.148` **严禁升级**）。`venv` 里**没有** `transformers`、`sklearn`，**不要往 `venv` 里 pip install 任何新包**（需要时放 G: 盘独立 venv）。硬件：RTX 5080 Laptop GPU（15.89 GiB 显存）、Ryzen AI 9 HX 370（24 线程）、33.4 GB 内存。
- **进程状态**：交接前用 `Get-CimInstance Win32_Process` 核实与实验相关的 Python 进程数为 **0**（仅有系统常驻 blender MCP / comfy-mcp / kimi-proxy，不要动它们）。
- **用户未跟踪文件（严禁 `git add`、严禁删除/修改）**：`.mavis/`、`models/yolov8m.pt`、`models/yolov8s.pt`、根目录 `yolo11n-obb.pt`、`yolo26n-cls.pt`、`yolo26n-depth.pt`、`yolo26n-obb.pt`、`yolo26n-pose.pt`、`yolo26n-seg.pt`、`yolo26n.pt`、`yolov8n.pt`、`benchmark/results/cutover/20261208_visioncore_perf_repeat*.json`。提交一律 `git add -- <显式文件列表>` 后用 `git diff --cached --name-only` 核对。
- **磁盘与临时垃圾**：G: 空闲约 302 GB，H: 空闲约 282.5 GB（H: 大量目录是用户个人 CAD/游戏/照片文件，**不要动 H: 上任何已有内容**，大数据优先放 `G:\基准测试\` 下新目录）。G: 上 6 个纯冗余下载垃圾目录（约 22.6 GiB，路径见下文第七次交接 §7）可由用户在资源管理器删除，shell 策略拦截 `Remove-Item -Recurse` 不要绕过。`_downloads\MOT20.zip`（5 MB）是断掉的残卷（PK 头、无中央目录），**不是有效数据，不要读取使用也不要覆盖**；D1 正式下载请用新文件名或先向用户说明后清理。

---

## 2. 最终目标与当前主赛道（用户已拍板：赛道 B 系统级路线）

- **最终目标**：在**主流 MOT 测试集官方榜单**上取得**史无前例的成绩**，供用户撰写 **SOTA 刷榜论文**。这意味着最终交付必须包含**官方服务器评测的 test 指标与 CodaBench 提交 ID**，而不只是本地 dev 分数。
- **路线转向已定**：赛道 A（纯在线同输入 tracker-only）共做了 **5 轮预注册 dev 实验全部未过门**（首轮 `blind_candidate=null`，第 2–5 轮分别 0/15、0/15、0/7、0/12 过门且 `selected_tag=null`）。用户明确放弃继续在 tracker-only 局部开关网格上磨参，批准了 **选项 2：赛道 B 系统级完全体路线**（用户原话：“没问题，就按你的推荐来”）：
  - **L1 强系统底座**（提 DetA/MOTA）：在公开训练集 GT 上训练的强 ReID（固定轮次 `last.pt`）与强检测器（高召回候选池 `dets` 与 NMS 0.95 池 `dets_95` 差集 `extra_dets`）；
  - **L2 自研在线跟踪核心**（提 AssA/IDF1，论文方法主角）：clean-room 的在线关联内核（模块已建：`benchmark/mot_v2_proto/system_tracker.py`），并计划融合**因果 SAM2 掩码传播记忆**（见下方文献证据）；
  - **L3 clean-room 离线后处理**（冲榜面高分 + 消融）：离线轨迹段连接与插值（模块已建：`benchmark/mot_v2_proto/offline_link.py`），论文中 `online_only`（纯在线）与 `full_system`（含离线后处理）**分开报告、做双口径消融表**。
- **主攻战场与两档目标水位（“已发表 SOTA 线”与“CodaBench 公开页榜线”必须分开设定）**：
  - **主冲榜双战场：MOT17（CodaBench `10049`）+ MOT20（CodaBench `10050`）**；**DanceTrack（`14885`）为第三数据集对比已发表线**。
  - **MOT17**：官方存档（2026-04-16 官方 CSV `OVERALL`）已发表私有检测最高 **SPAM `67.544` HOTA**（公开检测最高 `FastTracker` `66.442`；TrackTrack `67.131`）；当前 CodaBench 公开页第 1 `bestmodel` **`71.09` HOTA**（原始 `71.088`，第 2 `70.06`、第 3 `69.43`），指标比例自洽（DetA 69.65 / AssA 72.84），超过去即“公开页第 1 + 已发表第 1”双料第一。
  - **MOT20**：存档已发表最高 **TIFTrack `67.469` HOTA**；当前公开页前 3 为 **`71.75` / `71.65` / `70.51`**（DetA 68–69 / AssA 74.5–75.5，比例自洽、真实可达），第 4 骤降到 `67.49`。先超 `67.47`（Tier-1），再冲超当前公开榜首（Tier-2）。
  - **DanceTrack（重要勘误）**：已发表最高 HOTA **不是 66.5**，而是 **SAM2MOT `75.8`（AAAI 2026，arXiv `2504.04519`，DOI `10.1609/aaai.v40i7.37455`）** 与 **MOTIP `73.7`（CVPR 2025）**。66.5 只是 TrackTrack README 自家对比子集表里的数。**SAM2MOT 官方 Table 1 显示其 DetA（79.7）比 MOTIP（82.6）低 2.9，但 AssA 达 `72.2`**（MOTIP 65.9、TrackTrack 52.9）——核心杠杆是 **SAM2 分割掩码传播记忆**。而 CodaBench 公开榜首 **`90.50` HOTA（AssA `90.0`）属异常高水位，严禁作为对标目标**，严禁为追它用服务器试参或任何非公开信息。

---

## 3. 绝对红线与用户授权边界（逐条锁定，下一棒必须无条件遵守）

### 3.1 `blind_reserved` 20 序列：**连图像也 100% 封存（用户 Q3 明确批准）**

- 20 条 `blind_reserved` 序列名单见下文第七次交接 §4.1。用户在 Track B 路线确认时明确同意最保守方案：**不仅禁止跟踪/TrackEval/读 GT，连 `train_blind_input` 的图像都严禁用于检测器或 ReID 训练**，把它们留作未来终极纯在线算法的干净盲测。
- 交接前实测复核（原生 PowerShell）：
  - `G:\基准测试\DanceTrack\train_blind_input` 下 `gt.txt` 数 = **0**、`gt` 目录数 = **0**，目录 `LastWriteTime` 仍为 **`2026-12-24 21:35:38`**（本会话从未写入或训练用过它）；
  - 密封盲测 GT zip `G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_gt.zip` SHA-256 = **`A214D172AC724BD54F65EAE8539EE9C8F5AFE0E229206E389B665A5CAC7DD96A`**（未变；严禁解压/读取其内容）；
  - 盲测缓存封存清单 `dancetrack_train_blind_cache_seal.json` SHA-256 = **`12DBC12A565FBBA0BCD4ADA7E04EAD725F6CFDB9AC251A648F9EB90266050A14`**（未变；41 个缓存文件逐一哈希匹配、目录文件数恰 41，严禁 `--overwrite` 重建或修改）。
- 未来若用户主动要求启用 `blind_reserved` 做一次性盲测，也必须：① 候选在允许 dev 按预注册过门并冻结；② 全新 `open('x')` 独立盲测预注册 pin 全部哈希/参数/判据；③ 用户明确同意这一次运行。跑完即标记已暴露，绝不回头重刷。

### 3.2 训练、checkpoint 与本地 dev 调参分权（用户 Q2 批准 + Track B 协议细化）

- **已暴露 train GT（MOT17 train、MOT20 train 4 序列）**：
  - **只允许**在**固定超参、固定训练轮次**的 SGD 训练循环里做网络权重学习（超参、epoch、数据过滤规则事先写进 `open('x')` 的 manifest）。
  - **只准使用固定最后一轮 `last.pt`（或预注册事先指定的固定 epoch 快照），严禁使用 `best.pt`！** 严禁在这些序列上跑跟踪/TrackEval 指标来选 epoch、选 checkpoint、调学习率/阈值或早停（历史 `G:\基准测试\_finetune` 里的 `best.pt` 属于旧验证指标挑出的权重，**禁止使用**）。
  - DanceTrack 上用于 SGD 训练 ReID/检测器 GT 的只能用 **`train_dev` 20 序列**（`G:\基准测试\DanceTrack\train_dev`），**严禁碰 `train_blind_input`**。
- **允许本地跟踪/关联/后处理调参与选模型的 dev 池（仅这两个本地池）**：
  1. DanceTrack **`train_dev`**（20 序列明文 GT 允许 dev 评测；TrackEval 用 `benchmark="DanceTrack", split="val"` + 显式 20 条 `SEQMAP_FILE` + `SKIP_SPLIT_FOL=True` + `DO_PREPROC=True`，`run_trackeval_for_tags` 已内置；缓存 `G:\基准测试\_mot_v2_cache\dancetrack\train_dev\yolo26s_i1280_c03`；固定 5 折 CV 名单在专项协议 1.4.0 §3.2，勿改）；
  2. MOT17 **`half_dev`** 五条件（7 条 `-FRCNN` 序列，预裁半长缓存 `G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\cache_A2\{orig,pow18,lin06,pow06}` 与 `cache_A1\orig`，GT `...\score_calib_half_dev_exp\gt_half_dev`；内部 tracker 连续跑完 H 帧与全序列后裁前 H 帧因果等价，已多次验证）。
  - 若新增**外部公开多帧验证集**用于调参，必须先在 `mot-trackb-system-sota-protocol.md` 补登其名称、来源、许可与哈希。
- **严禁用于调参、选模型、早停或“试跑看看”的集合**：MOT17 `half_val`（后半段）、MOT20 train 全部 4 序列（`full`/`half_dev` 均禁评测调参）、旧 DanceTrack `val` 25 序列（`G:\基准测试\DanceTrack\val`）。

### 3.3 官方服务器反调参与逐次明确授权上传

- **官方 Participation 原文**（`10049`/`10050` 一致）：`The evaluation server is not to be used for training. To discourage this, you will have to wait 24 hours before you can re-submit your results. If you want to present results of your method with various settings (e.g. different features, inference method, etc.), please use the training set for this purpose and submit only one result to the test server!`
- **执行铁律**：
  1. **任何官方服务器上传每次都必须单独获得用户明确同意**，代理绝不自行 `POST` 提交接口、不代登录、不绕过验证码/审核。
  2. 每次上传前写独立 `open('x')` 上传预注册（`G:\基准测试\_mot_v2_runs\specs\track_b_submission_<name>.json`），pin 代码 commit 与 SHA-256、全部权重 SHA-256 与训练 manifest、完整超参、训练数据来源与许可声明、zip 文件 SHA-256 与根目录成员名清单、本地 dev 冻结证据 SHA-256。
  3. **只允许上传在本地 dev 已冻结的单一里程碑**，严禁把多个候选都传上去按 test 分数挑冠军。分数返回后只读落盘作为最终验收记录（附 submission id），**绝不据此回头调参或换权重重刷**。未达预期也只能回本地允许 dev 重新设计实验，下一次上传仍需满足冷却间隔并重新获用户同意。
  4. **平台队列提示（来自用户 2026-12-25 截图顶部黄条）**：CodaBench 默认队列负载过重，提交可能显示在“已提交”状态等待处理——**若上传后长时间处于“已提交”排队，不要取消或重传**（官方横幅明确提示“请不要取消您的投稿”）。

### 3.4 许可证、外部代码隔离与环境契约

- **数据集许可（已从 CodaBench API `terms` 字段核实原文）**：
  - MOT17 / MOT20：**CC BY-NC-SA 3.0**（`Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License`，署名、非商业、相同方式共享，链接 `https://creativecommons.org/licenses/by-nc-sa/3.0/deed.en`；组织者联系 `codabench@motchallenge.net`）。
  - DanceTrack：**非商业研究专用**，代码 MIT，结果须由自己的方法生成、禁用 test GT，每天最多 3 次；联系 Jinkun Cao（`jinkuncao@gmail.com`，邮件标题需含 `[DanceTrack]`）。论文中务必按要求引用 MOT17/MOT20 与 DanceTrack 并声明非商业研究用途与全部训练数据/预训练权重。
- **权重许可（已实测）**：SAM2.1 权重 **Apache-2.0**；`torchvision` ResNet50 权重 **BSD-3-Clause**；Ultralytics `yolo26*.pt` 权重为 **AGPL-3.0**（非商业学术研究可用，权重文件放 G: 盘、绝不入 git）；外部 TrackTrack 源码本身 MIT（但依赖的外部 AFLink 等需单独看许可）。仓库代码保持 **MIT clean-room 自写**，不把外部仓库源码复制进 git（外部基线继续在 G: 仓库外沙箱子进程跑）。
- 若再调用外部 TrackTrack runner `G:\基准测试\_external_trackers\runner\run_external_more.py`：`--params-json` 里**传 `"dataset"`（`"MOT17"`/`"MOT20"`/`"DanceTrack"`）**，绝不传 legacy `"data_path"` 表达预设来源（legacy 仅用于复现历史误配）。注意 TrackTrack 官方 `set_parameters` 在 `mode="test"` 下含按序列名特调的 `det/init` 阈值分支（如 MOT17 `01/03/12` 用 `0.65/0.75` 等），论文里若用自己的方法**不要照搬测试序列名硬编码特调**，用全局统一参数并在本地 dev 选参。

---

## 4. CodaBench 页面与打包规则（已把用户“找不到 starting kit”的疑问彻底查清）

- **真相：这三个竞赛的 API `starting_kit` 字段全部等于 `None`！**（`10049`、`10050`、`14885` 均实测 `starting_kit=None`，且各只有 1 个 phase。）所以 CodaBench 页面上**本来就没有 starting kit 下载按钮**，用户找不到是完全正常的——**下一棒不要再花时间寻找不存在的 starting kit**。
- **官方规范在哪里**：就在用户截图所在的 **`开始使用` → `参与`（Submission Policy / File Format / Archive structure / FAQ）和 `术语`（Terms and Conditions）两个标签页**，外加 **`阶段`** 标签页（phase 详情）。规范全文（英文原文）已经由 API 抓取保存在 `G:\基准测试\_mot_v2_runs\reference_papers_sota_tables\codabench_pages_text.json`（`terms` 原文另存在 `evaluated_seqnames_from_public_submissions.json`）。
- **用户三张截图（2026-12-25 13:53–13:55）带来的新关键事实**：
  1. **MOT17 `10049`**：页头绿字显示“当前阶段结束：永远不会”（phase `16382` `Current`、`end=None`），参与者 1458、投稿 10696。`参与` 页 `Archive structure` 示例列出了 **42 个 `.txt` 文件**（`MOT17-01`～`MOT17-14` 共 14 个编号 × `-DPM`/`-FRCNN`/`-SDP` 三种后缀），**但真正是测试序列的只有 7 个编号 `01, 03, 06, 07, 08, 12, 14`**（`02,04,05,09,10,11,13` 是 train 序列编号）。
  2. **MOT20 `10050`（重要警示）**：截图页头绿字写的是 **`当前活跃阶段：无`**（中文 UI 原文如此，与 API phase `16383` `status="Current"`、`end=None` 看似矛盾；但实时公开榜上 **2026-12-22 仍有新提交入榜 HOTA 70.51**，说明近期确有提交在评测，可能是中文本地化对 `end=None`/current_phase 的显示问题）。**因此：在制定依赖 MOT20 `10050` 的上传计划前，必须先让用户（或用户在浏览器配合）点开 `我的投稿` 标签页确认上传按钮可用、且指向正确阶段**；若实际不可提交，查看 `论坛` 或邮件联系 `codabench@motchallenge.net`，不要把宝全押在未确认入口上。`Archive structure` 示例列出 **8 个根目录文件 `MOT20-01.txt`～`MOT20-08.txt`**（其中测试序列是 `04, 06, 07, 08`，`01,02,03,05` 是 train 编号）。
  3. **DanceTrack `14885`**：页头显示结束日期 `2039年12月31日`，phase `24635` `Current`；提交格式页上方示意图画了 `tracker/dancetrackXXXX.txt`，但底部 **`Important` 文字明确写“zip 文件应直接包含根级 `.txt` 文件（而非子文件夹内）”**——**按 zip 根目录平铺 `dancetrackXXXX.txt` 打包**（35 个 test 序列的精确文件名清单已列在 Track B 协议 §6.1）。
- **通用行格式（三竞赛一致）**：单 `.zip`、`.txt` 全部在 **zip 根目录**（不带 `./` 或子文件夹前缀）、文件名与序列名大小写完全一致；每行 **10 个逗号分隔值** `<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,-1,-1,-1`，帧号/ID/坐标均为 **1-based**（框为像素 xywh 浮点），尾三列 `-1,-1,-1`。官方明确写 `For submitted results, all lines in the .txt file are considered`——所以 `min_box_area`、宽高比过滤等由我们在输出阶段控制并在本地 dev 预注册确定，不要指望服务器替你过滤。
- **文件清单与 dummy 文件怎么确定（给下一棒的可执行路线）**：
  - **匿名限制已实测**：匿名访问 CodaBench `public_data` 数据集详情返回 `403`、`/api/submissions/{数字id}/` 返回 `404`、`detailed_result` 的 MinIO 直链匿名下载返回 `AccessDenied`（XML `AccessDenied`，需登录会话 cookie）。**不要绕过鉴权、不要反复重试匿名直链**。
  - **首选核验方法（官方 FAQ 自己推荐的）**：让用户在**已登录的浏览器**里打开竞赛 `结果`（Results）标签页，按 FAQ“下载现有提交并对比存档”，下载一条已发表公开方法（如 TrackTrack）的提交 zip 到 G: 盘新目录（若该条目不开放下载就换排行榜上开放下载的公开条目；也可在 `我的投稿` 看自己提交记录里的详细结果 CSV 里的 `seq` 列名）。只查看 zip 成员文件名与行列格式（预测 txt，无 GT），据此把打包器成员集合精确 pin 死。
  - **本地已有的官方行为参照（TrackTrack 自己提交到官方榜的包结构脚本）**：`G:\基准测试\_external_trackers\TrackTrack_official\tt_src\gen_test_file.py`。它对 MOT17 生成 7 个测试序列的 `MOT17-XX-FRCNN.txt`，然后 `shutil.copy` 成 `-SDP` 和 `-DPM` 文件，再补 `utils/mot17_dummy/` 里的 dummy 文件；对 MOT20 补 `mot20_dummy/` 文件（`tt_src` 里未包含 `utils/*_dummy` 文件夹，但逻辑很清楚：**补齐 Participation 页示例列出的全集文件数，测试序列写真实跟踪结果，非测试编号写空 `.txt` dummy 文件**——TrackEval 只评测 seqmap 和 test reference GT 里存在的测试序列，train 编号的空文件不会被评分）。
  - **MOT17 本地推理只跑 7 个 `-FRCNN` 目录即可**：已核实 `MOT17-01/03/06/07/08/12/14` 各自的 `-FRCNN`、`-DPM`、`-SDP` 三个目录 `img1` 图像完全相同、帧数分别为 `450 / 1500 / 1194 / 500 / 625 / 900 / 750`（合计 5,919 帧），把 `-FRCNN` 结果复制成三后缀文件名即可满足包内多后缀要求。

---

## 5. 已完成工作与资产清单（全部已提交/落盘，可复核）

### 5.1 赛道 A 五轮 dev 预注册全负（历史背景，已封存归档）

- 详细数据表与契约见 `docs/dancetrack-train-dev-blind-protocol.md` **1.4.0**：
  - 首轮固定 6 方面板：`cm_qfix_z1` 对 `cm_r2frozen` COMBINED HOTA 仅 +0.060 且 5 折只赢 2 折，`blind_candidate=null`；正确 `dataset="DanceTrack"` 的 `tt_mot_fixed` HOTA `48.792` 最强。
  - 第二轮 2⁴（`tai_active_only`/`tai_thr`/低分线性外观/`w_angle`）：0/15 过门，`selected_tag=null`。
  - 第三轮低分非对称/门控外观融合 × `l3` × `w_angle`（双 dev）：0/15 过门；证伪混池内降代价救援（翻转互最近邻列 `argmin` 使两域 IDSW 暴涨），`min_only`/`gated_min` 只留对照。
  - 第四轮（选项 A，既有 `low_conf_mode × min_track_len × strict_new_removal` 8 格，模型代码零改动）：0/7 过门（commit `3412448` 归档）。`two_stage` 降 Frag/IDSW 但毁 AssA/IDF1/HOTA；`strict_new_removal=False` 因 legacy 未成熟分支不查 `track_buffer` 导致鬼影跨帧苏醒抢配、双域 IDSW 反升。
  - 第五轮（B-算法：Active/Lost 分池 × 有界窗口确认 × 新生低分补配，commit `906b8f0`）：12 个候选对真实 `cm_qfix_z1` 锚点 **0/12 过门**。最好 `p2_c1_t0`（Lost 池低分开外观）D 等权 +0.368、IDF1 47.906，但 IDSW/Frag 涨、M 掉。新增 6 个默认关闭沙箱字段保留在 `consensus_tracker.py`（默认全 `inherit`/`False` 逐位等价）。
- **严禁**拿 `lin_l3_w05`、`l1_w00_n0_m3`、`p2_c1_t0` 等任何 dev 未过门配置去跑 `blind_reserved` 或已暴露集“试跑”。

### 5.2 Track B 已落地工程与数据资产（本会话核心产出）

1. **B0 证据快照与协议**：
   - 快照 JSON：`G:\基准测试\_mot_v2_runs\specs\track_b_b0_channels_sota_assets_snapshot.json`，SHA-256 **`A945D4DC5896238838F8C08D0E23721EDE11C3D46421427EE2B0FBF6E2A4E1E4`**（内含 6 个原始 CodaBench API JSON、官方存档 CSV 等参考文件逐个 SHA-256）。
   - 协议文档：`docs/mot-trackb-system-sota-protocol.md`（本交接同步升 **1.1.1**，含 §6 首轮工程记录与 §7 交接前界面/许可补遗）。
2. **本地 test 图像（已就绪 2/3，零下载零 GT）**：
   - **MOT17 test**：本地 `G:\基准测试\MOTChallenge\MOT17\test` 已有全部图像（私有推理只用 7 个 `-FRCNN` 目录 `img1`，合计 **5,919 帧**）；原始整包 `G:\基准测试\_downloads\MOT17.zip`（5.59 GB）也在。
   - **DanceTrack test**：已从本地 `DanceTrack.tar.gz` 白名单物化到 **`G:\基准测试\DanceTrack\test_input`**（35 序列 38,551 帧，逐序列 `seqLength` 匹配，**0 `gt.txt`、0 `gt` 目录**；清单 `test_input\materialization_manifest.json` SHA-256 `B586F1CD919F3B4F100824F1C72D3C74442FFDB1D0EA79CC262F08013091DD15`；35 个序列名清单见协议 §6.1）。
   - **MOT20 test**：本地图像**缺失**（需 D1 审批下载）。本地 `MOT20\train` 4 序列为 `01,02,03,05`，对应 4 个 test 序列 ID 为 **`04,06,07,08`**（但 zip 清单页面列 8 个文件，见 §4 dummy 说明）。
3. **三个 clean-room 代码模块（均在仓库内，已提交 `2c47073`，全部单测通过，`ai/`/`rust/` 零改动）**：
   - **`benchmark/mot_v2_proto/system_tracker.py`**（SHA-256 `66FB95B5E3B26FE7CF65C6647543CA318DBFCFBCD12E54C4494D8E43827A6C65`）：
     - 类 `SystemMotConfig` / `SystemMotTracker`（纯 numpy/scipy 顶层 import，`reset()` + `update(dets, *, gmc=None, dt=1.0, extra_dets=None)`，与 `run_tracker_sequence` 直接兼容）。
     - 慢 EMA 外观 `beta = ema_alpha + (1-ema_alpha)*(1-score)`（默认 `ema_alpha=0.95`），纯余弦**无年龄衰减**，出生即用出生检测外观初始化；`no_app_on_low=False` 默认全列开外观；`normalize_cost_weights=False` 默认固定权重；支持 `w_angle`（`angle_conf_scale=True` 乘 `det_conf`）与 `assoc_mode`（`consensus_peel`/`hungarian`）。
     - `extra_dets`（`dets_95` 差集候选池）接口已内置：不进 `high_ids`、不出生、不进 score_calib、不更新外观 EMA、带 `penalty_extra=0.4`（低分主列 `penalty_low=0.2`）。
     - 支持 `buffer_seconds` 秒级 buffer（`>0` 覆盖 `track_buffer`）与 `max_output_misses` 未匹配预测框输出门（默认 0 首 miss 即 `lost`）；`tai_active_only=True` 默认；`_birth` 在生命周期 miss 递增**之前**执行（与旧沙箱一致）。
     - 测试 `tests/test_mot_v2_system_tracker.py`（12 项，含公式精确对拍、生命周期、TAI 池排除 Lost 等）。
   - **`benchmark/mot_v2_proto/offline_link.py`**（SHA-256 `2B124DCBE8CCC0A9E62A340E2E1F249AC3E9B7147703CEFBB3FA69937AC7A8B9`）：
     - `link_tracklets(rows, track_reid=None, *, max_gap=20, max_cost=0.55, w_iou=0.6, w_app=0.4, min_iou_mid=0.05, min_frames=1)` 与 `interpolate_gaps(rows, *, max_gap=20, enabled=True)`、`rows_to_mot_tuples(rows)`；输入/输出 `(N,7)` `[frame,id,x,y,w,h,score]`。
     - 只允许前向时间边（`start_b > end_a` 保证图无环），二分图全局一对一匹配保证入/出度 ≤1，中点最小二乘线性外推求 IoU + ReID 余弦亲和；断档线性插值不改观测帧。
     - **参数尚未在 dev 调过**：未来调参必须写新 `open('x')` 预注册、只在允许 dev（`train_dev` / `half_dev`）上做。
     - 测试 `tests/test_mot_v2_offline_link.py`（6 项全过）。
   - **`benchmark/mot_v2_reid.py`**（SHA-256 `CC2CEDC6F94921B5FE4B0D46466172C00D264B8582DF7F2FE2425C13AD6B66B4`）：
     - 顶层纯 stdlib+numpy（`torch`/`torchvision`/`cv2` 函数内延迟 import，`assert_import_clean` 锁定）。函数：`parse_gt_person_boxes`（严格 `class==1` 且 `conf>0` 剔除 `conf=0` 忽略行、`min_visibility` 默认 `0.2`）、`collect_tracklet_samples`（身份键强制 `f"{seq_name}#{gt_id}"` 命名空间防跨序列冲突、`min_track_frames` 默认 4）、`build_pk_batches`、`batch_hard_triplet_loss`、`train_reid_sgd`、`extract_reid_into_new_cache`。
     - `train_reid_sgd`：**只用固定 `epochs` 跑完并只写 `last.pt`**（原子替换写入，代码级断言无 `best.pt`），**绝不运行验证跟踪指标选模**；`pretrained_weights_path` 必须是本地存在文件（**绝不自动联网下载**；`allow_random_init_for_smoke=True` 仅供单测）；图像 BGR→RGB 转换；`last.pt` 内嵌 manifest SHA-256。使用 `torchvision.models.resnet50` 去掉 `fc` 取 2048 维特征 + `nn.Linear(2048, num_classes)` 分类头联合训练（加载 ImageNet `.pth` 时已自动跳过旧 `fc.weight/fc.bias`）。
     - `extract_reid_into_new_cache(src_cache_dir, out_cache_dir, image_root, checkpoint_path, seq_names, batch_size=128, device="cuda")`：要求 `image_root/<seq>/img1/<frame:06d>.jpg` 存在（**序列名必须与图像子目录名完全一致**，例如 `MOT17-02-FRCNN`），输出新目录排他创建（拒绝已存在目录与 `train_blind`/`_sealed` 路径），只替换 `feat_reid` 为 L2 归一化 2048 维特征，写后断言 `xyxy/conf/frame_offsets/feat_p3` 与源缓存 `np.array_equal`、`gmc` 全等、范数为 1。
     - 测试 `tests/test_mot_v2_reid.py`（4 项，含 CPU 1-epoch 随机初始化 → `last.pt` → 重嵌入端到端 smoke，全过）。
4. **重要机制根因发现（已写入协议 §6.2，可作论文动机/机制分析素材）**：
   - 旧 `consensus_tracker.py` 的 `_ProtoBank.similarity_vec` 计算 `w = max(age_decay**age, 0.05)` 并返回 `clip((w * sims).max(...), 0, 1)`：**外观相似度在匹配代价里被乘上了 `0.995^age` 时间衰减**！丢失 60 帧后 `w≈0.7397`，真实余弦 `0.90` 的距离从 `0.10` 膨胀到 `0.334`（+0.234 纯年龄惩罚）；Active 轨每帧匹配刷新 `age≈0` 不受罚。**旧原型越该靠外观找回的 Lost 轨越被外观重罚**。`SystemMotTracker` 已通过慢 EMA 纯余弦去掉了这一衰减。
5. **B2 `SystemMotTracker` 双 dev 初筛结果（`selected_tag=null`）**：
   - 预注册 `G:\基准测试\_mot_v2_runs\specs\track_b_b2_sys_core_dev_prereg.json`（SHA-256 `E6014462A00957C19BBB55FF2777B56DF7B395D21CB4EE429ECA9B49DFAD339A`）；产物目录 `G:\基准测试\_mot_v2_runs\track_b_b2_sys_core_dev\`（退出码 `0`，223.7s，锚点 110 对 txt 与两组独立历史参照逐字节一致、指标差 `0.0`）。`selection.json` SHA-256 `B19E45E371F733334129FE3E5B42832917D092512D13DEE2889AC64C03D5AE19`（`"selected_tag": null`，0/16）。
   - 最有信息量的配置 `l1_w00_n0_m3`（`no_app_on_low=False, w_angle=0, normalize_cost_weights=False, min_track_len=3`）：D HOTA `47.097`、D 等权 HOTA `44.575`（比锚点 +0.438，过 `d1`）、**D 折胜 4/5（过 `d2`）**、D IDF1 **`48.829`**（距 `tt_mot_fixed` `48.993` 仅 **−0.164**）、D Frag `3057`（<3142）、M 总 IDSW `764`（<805）；但挂在 `d3`（D IDSW `1579 > 1520`）与 `m1/m3`（M mean HOTA `52.753` 比锚点低 `0.357`、M minA2 `51.085` 低 `0.669`）。
   - 因子主效应（描述性）：全列低分外观 `no_app_on_low=False` 在慢 EMA 下去掉年龄惩罚后主效应在 D 等权（+0.514）/D IDF1（+0.55）/M mean HOTA（+0.385）向好；`normalize_cost_weights=True` 显著降双域 IDSW（M 总 IDSW 均值 967.4→790.2）。整体结论：旧 OSNet-x0.25 + YOLO26s 特征已限制在线上限，必须靠 L1 自训强 ReID/检测器与 SAM2 掩码记忆突破。
6. **外部参考文件目录（全在 G:，可复核）**：`G:\基准测试\_mot_v2_runs\reference_papers_sota_tables\`：官方 `MOT17_results.csv` / `MOT20_results.csv`（官方存档全部已发表条目 `OVERALL` 与逐序列指标）、TrackTrack README 三张结果表 PNG（已核实数值写入协议）、`sam2mot_arxiv_tables.txt`（SAM2MOT arXiv 2504.04519 HTML Table 1–3 原文表格）、`codabench_pages_text.json`、原始 API JSON、`CVPR2026_index.html` / `ICCV2025_index.html`（CVF 论文标题索引，HTML 页本身不含表格正文）。

---

## 6. 下一步任务路线与待用户确认事项（下一棒按顺序执行）

### 6.1 开局先问用户确认的两件事（在用户未回复前**禁止擅自下载或上传**）

1. **Q4 下载审批状态（当前明确未批准）**：上一棒向用户给出了两个打包方案，但用户本次只回复了“找不到 starting kit”并要求交接，**没有批准下载**。下一棒请用户明确批准以下方案之一（或勾选子集）：
   - **方案甲（全包，约 5.9 GB，推荐一次批全）**：D1 `MOT20.zip`（精确 `5,028,926,248` B = 5.03 GB，`https://motchallenge.net/data/MOT20.zip`，已实测 HTTP 200 + `Accept-Ranges: bytes`，用 `curl -C -` 断点续传下到 `G:\基准测试\_downloads\MOT20_full_5gb.zip` 新文件名，CRC 校验后**只抽 `MOT20/test/**/img1` 与 `seqinfo.ini`** 到 `G:\基准测试\MOTChallenge\MOT20\test\`，不碰原 `train`）+ D2 SAM2 Small（184.4 MB，Apache-2.0）+ D3 SAM2 Base+（323.6 MB，可选，Apache-2.0）+ D4 G 盘独立 SAM2 环境包（估 50–250 MB）+ D5 YOLO26 m/l/x（44.3/53.2/118.7 MB，AGPL-3.0 研究用）+ D6 torchvision ResNet50 ImageNet 权重（`https://download.pytorch.org/models/resnet50-11ad3fa6.pth`，约 97.8 MB，BSD-3）。完整精确字节与 URL 见 Track B 协议 §5.2。
   - **方案乙（小包，约 0.9–1.1 GB，先不批 D1 的 5.03 GB）**：只批 `D2 + D4 + D5 + D6`（可选加 D3），先用本地已有的 MOT17 test 与 DanceTrack test 图像推进。
   - 每批准一项就记录用户原话、精确文件大小与 SHA-256（下载后实测）到 G: 盘 manifest。
2. **CodaBench 账号与打包核验状态（用户浏览器操作）**：
   - 询问用户是否已在自己的 CodaBench 账号注册 `10049`（MOT17）、`10050`（MOT20）（需组织者人工审核，`registration_auto_approve=False`）与 `14885`（DanceTrack，即时过）。
   - 请用户在已登录浏览器做两件轻量只读动作（**不涉及任何上传**）：
     a) 打开 MOT20 `10050` 的 **`我的投稿`** 标签页截图看上传按钮是否可用（因截图页头显示“当前活跃阶段：无”，见 §4）；
     b) 若方便，在三个竞赛 `结果` 标签页里找一条开放下载的公开提交按 FAQ 下载其 zip 到 G: 盘（用于直接核对真实 zip 文件名列表与 dummy 规则，彻底消除 42/8 文件清单歧义）。

### 6.2 获批下载后按依赖顺序推进的工程任务（全部先写预注册/manifest，严守 §3 红线）

按此优先级推进，每一步完成后都跑相关单测 + 全套件全绿、更新 Track B 协议（版本递增、实测 passed 数写入状态头）、同步 `PROJECT_BIBLE.md`（§11.2/§16.1/§11.3）并在 `docs/mot-v2-tracker-handoff.md` 顶部加新进度块，然后**显式路径 `git add`** 提交（不 push，除非用户明确要求）：

- **S1：G 盘独立 SAM2 沙箱环境与权重（若批 D2/D3/D4）**
  - 建独立 venv（用系统 `C:\Users\asus\AppData\Local\Programs\Python311\python.exe -m venv G:\基准测试\_venvs\sam2`），**只往该 G 盘 venv 安装** `transformers`/`safetensors`/`einops`/`huggingface-hub` 等；若用 `.pth` 或 `sys.path.append` 复用 `E:\Vision Bata\venv\Lib\site-packages` 中的 `torch`/`cv2`/`numpy`，**追加到 `sys.path` 末尾**且写新包装在 G 盘 venv 自身目录，验证子进程里 `torch.__version__ == "2.11.0+cu128"` 且 E: 的 `venv` 目录没有任何新写入（记录前后 `pip freeze` diff 证明 E: `venv` 零变化）。
  - **SAM2 checkpoint 格式避坑（重要）**：HuggingFace 仓 `facebook/sam2.1-hiera-small` 里**同时存在两种格式**：`sam2.1_hiera_small.pt`（Meta 官方原生 SAM2 代码格式，配 `sam2.1_hiera_s.yaml`）与 `model.safetensors` + `config.json`（HuggingFace `transformers` 的 `Sam2VideoModel` 格式）！**若走 `transformers` 路线，下载的是 `model.safetensors` 和 `config.json`（先用 HF API / HTTP HEAD 实测 `model.safetensors` 精确字节并报用户确认，或直接用 `safetensors` 下载大小核验）**；若用 Meta 原生 `sam2` 代码包则下 `.pt`+yaml。两者不要混着加载。先用一段合成/单序列视频在 CPU/GPU smoke 跑通逐帧因果传播（验证 `Sam2VideoPredictor` 或 HF 等价接口用法）再写正式模块。
- **S2：目标域强 ReID 训练（`last.pt`）与新 ReID 特征缓存（若批 D6）**
  - 先写 `open('x')` 固定超参训练 manifest（固定 `epochs` 如 30～50、固定 `lr`、固定 PK batch 如 32×4、固定 `batches_per_epoch`、`seed`、`img_hw=(256,128)`，写死**只读 `last.pt`、不做验证指标选模**条款）到 `G:\基准测试\_mot_v2_runs\specs\track_b_reid_train_<domain>_manifest.json`。
  - **MOT17 ReID**：训练 GT 用 `G:\基准测试\MOTChallenge\MOT17\train\MOT17-XX-FRCNN\gt\gt.txt`（**只用 7 个 `-FRCNN` 序列，别把 `-DPM`/`-SDP` 三份 GT 重复采样三遍！** 只从 `-FRCNN` 目录取 GT 和图像，`seq_image_roots` 把 `seq_name` 映射到对应 `-FRCNN` 目录）。用 `mot_v2_reid.train_reid_sgd` 训 `last.pt`（存到 `G:\基准测试\_models_trackb\reid_mot17_e<fixed>\` 排他新目录）。
  - 重嵌入缓存用 `extract_reid_into_new_cache` 到 **G: 全新缓存目录**（例如 `G:\基准测试\_mot_v2_cache_trackb\mot17\half_dev\<reid_name>\...`），源缓存是 `half_dev` 五条件缓存（保留其 `xyxy/conf/gmc` 逐元素不变！注意五条件缓存 `cache_A2/pow18` 等修改的是分数缩放后的 `conf`，重嵌入只换 `feat_reid` 会正确保留各条件 `conf` 差异）。图像根映射：`half_dev` 序列名是 `MOT17-02-FRCNN` 等，因此 `image_root` 直接传 `G:\基准测试\MOTChallenge\MOT17\train` 即可匹配 `<seq>/img1` 子目录！
  - **DanceTrack ReID**：训练只用 `train_dev` 20 序列 GT（**绝不碰 `blind_reserved` 图像**），图像根 `G:\基准测试\DanceTrack\train_dev`，重嵌入 `train_dev` 缓存到新 G: 目录。
  - **MOT20 ReID**：可用 `MOT20\train` 4 序列 GT 做固定轮次 SGD 训练 `last.pt`（Q2 已批），**不在 MOT20 train 上评测选模**；本地验证用 `half_dev`（跨域）或预注册的外部公开验证集。
  - 用新 `open('x')` dev 预注册在 `train_dev` + `half_dev` 验证新 ReID 特征对在线关联的提升（可选搭配 `SystemMotTracker` 和 `cm_qfix_z1` 基线同跑锚点核验）。
- **S3：强检测器微调与双 NMS 候选池缓存（若批 D5）**
  - 用 `venv` 自带 `ultralytics==8.4.148`（不升级）做检测器微调，先写 `open('x')` 训练 manifest 固定权重基座（如 `yolo26l.pt`/`yolo26x.pt`）、固定 `epochs`、固定 `imgsz`（建议 `1280`）、固定 `batch`（16GB 显存 AMP 自适应或固定如 `batch=4/8`）、固定种子与增强超参；训练标签严格按 `class==1` 且 `conf>0`（排除 `conf=0` 忽略行，参考 `mot_v2_reid.parse_gt_person_boxes` 规则）转换 YOLO 标签文件到 G: 新目录（图像用硬链接/软链接指回原图，节省磁盘）。
  - **训练结束后只把固定最后一轮 `weights/last.pt` 作为有效权重**（记录其 SHA-256 到 manifest）；Ultralytics 即便自动写出 `best.pt` 也**绝不读取/使用 `best.pt`**，严禁用 `results.csv` 的验证 mAP 挑轮次。
  - 推理生成**两套缓存**：主池 `dets`（如 NMS 0.80）与 `dets_95`（NMS 0.95），差集 `extra_dets = dets_95 \ dets` 已能被 `SystemMotTracker.update(..., extra_dets=...)` 直接消费（`extra_dets` 对应 ReID 特征同样用我们的强 ReID 模型提取）。官方 test 推理缓存（MOT17 test 7 个 `-FRCNN` 目录、DanceTrack test 35 序列 `test_input`、获批后的 MOT20 test）只用**冻结的 `last.pt`** 推理一次落盘复用。
- **S4：因果 SAM2 掩码传播记忆融入 L2 在线核心（核心论文创新点候选）**
  - **因果性铁律**：若报告 `online_only` 模式，SAM2 视频记忆必须**严格按帧序 1→L 逐帧因果推进**（第 `t` 帧的传播状态只能用第 `1..t-1` 帧的历史观测与掩码，**严禁把整段 test/dev 视频一次性非因果双向传播后取第 `t` 帧掩码**！论文若混入非因果 mask propagation 会被审稿人判为离线方法——若做非因果掩码记忆则归入离线后处理 `full_system` 口径单独报告）。
  - 建议工程形态：在 G: 沙箱子进程里按帧顺序跑 SAM2 因果跟踪器记忆，预计算每帧每条活跃轨的 **SAM2 传播掩码框 / 掩码像素与候选框的 IoA 或 mask IoU / 掩码质量分数** 存为 G: 盘逐帧缓存（`.npz`），仓库内 `SystemMotTracker` 新增**默认关闭**的开关（如 `mask_mem_mode="off"` 默认与当前 `SystemMotTracker` 输出逐位一致，用 `np.array_equal` 单测锁定）消费该缓存作为额外关联代价项与有界遮挡找回线索。
  - 在强 L1 特征缓存上写新 `open('x')` 双 dev 预注册（池 D = `train_dev`、池 M = `half_dev`）验证 `online_only` 的 AssA/IDF1/HOTA/IDSW/Frag 增益，与 `tt_mot_fixed`（只读复用或正确 `dataset` 子进程新跑）同输入对比。
- **S5：离线后处理 dev 消融、提交 zip 生成器与系统冻结**
  - 用 `offline_link.py` + `interpolate_gaps` 写独立 dev 预注册（只用允许 dev）选 `max_gap/max_cost/w_app` 等少量先验参数；明确区分 `online_only` 与 `full_system`（在线 + 离线）两套配置与结果表。
  - 写 `track_b_submission_pack.py`（clean-room zip 打包器）：按竞赛参数化输出精确根目录 `.txt` 文件集（成员集合由预注册/已下载真实提交包核验后写死）、每行严格 10 列、frame 从 1 起、id ≥1 整数、坐标有限且宽高>0、`arcname` 为纯文件名无路径前缀；打包器自检 100% 通过后才允许进入上传审批。

---

## 7. 预注册 SOP 与工程踩坑速查（都是本会话真实踩过的坑，务必照做）

- **预注册与一次性执行 SOP**：
  1. 改代码后新开关默认关闭并用 `np.array_equal` 写逐位等价单测；跑 `venv\Scripts\python.exe -m pytest tests/` 全绿；计算被 pin 文件的 SHA-256（`Get-FileHash -Algorithm SHA256 -LiteralPath` 或 Python `hashlib`）。
  2. 写 `.py` 运行器到**运行目录之外的独立脚本目录**（如 `G:\基准测试\_mot_v2_runs\<run_name>_scripts\run_xxx.py`），这样运行目录非空守卫可以直接要求 `run_dir` **事先完全不存在**，由脚本 `run_dir.mkdir(parents=True, exist_ok=False)` 排他创建（且必须在预注册 JSON 已用 `open('x')` 写到 `G:\基准测试\_mot_v2_runs\specs\` 之后才创建）。
  3. 顶层产物（`spec_lock.json`、`metrics*.json`、`integrity_report.json`、`ranking.json`、`selection.json`、报告 `.md`）全部用 **`open('x')`** 写入（写个 `write_json_x` 辅助函数），绝不覆盖。
  4. `import numpy` 之前设置 `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS`/`NUMEXPR_NUM_THREADS` = `"1"`；16 进程任务级并行跟踪（每任务新建 tracker 实例）；TrackEval 用 `run_trackeval_for_tags` 分组并行合并（D 组 `benchmark="DanceTrack", split="val"`，M 组 `benchmark="MOT17", split="train"`）。
  5. **排名与 selection 之前先做硬完整性断言**：锚点 txt 与两组历史参照逐字节 SHA-256 相同 + 指标 `max_abs_diff == 0` + 代码/参考文件 pin SHA-256 前后不变 + 盲测 41 文件/封存清单/密封 GT zip 容器哈希前后不变（脚本**只哈希密封 GT zip 容器文件字节、绝不打开 zip、绝不读 `blind_gt_seal_manifest.json` 里的 GT 条目哈希**，并断言 `train_blind_input` 无 `gt.txt`/`gt` 目录）。任何一项失败则不写 `selection.json` 并以非零码退出。
  6. `selection.json` 无过门时 `selected_tag` 写 Python `None`（序列化即 JSON `null`）；脚本 stdout 最后一行用 `print("\n".join(md), flush=True)`（**不要用 `list.index("子串")` 匹配带后缀的元素**）；**写完 builder/runner 脚本一定记得末尾有 `if __name__ == "__main__": ...` 入口调用**（本会话有个 builder 漏写入口导致退出码 0 但没生成预注册，排查浪费了时间）。
  7. 提交前先在最终未改动树上跑完整 `venv\Scripts\python.exe -m pytest tests/`，提交后不再改文件；`git add` 只用显式路径并核对 `git diff --cached --name-only`。
- **CodaBench 网络访问实测坑**：
  - 用 Python `urllib.request.urlopen("https://www.codabench.org/api/...")` 时**绝对不要加自定义 `User-Agent` 或 `Accept` 头**——加了会被服务器 302 重定向导致 `urllib.error.HTTPError: HTTP Error 302: Found`！不带自定义头直接 `urlopen(url)` 正常，或 `curl.exe -sL --max-time 60` 正常。
  - 偶发 TLS 握手重置（`curl rc=35`）或超时（`rc=28`）：写 3 次指数退避重试，并且**已落盘的合法 JSON 直接复用**（幂等续写），不要每次从头重下。
  - 下载 `motchallenge.net` 的 Range 小分段请求实测容易超时，下载大文件直接用完整文件 `curl -C -` 断点续传更稳。
- **Windows / PowerShell / 补丁编码与长度坑（极重要）**：
  - **单条 PowerShell 命令超过约 32,000 字符会被 Windows 拒绝执行**：报 `CreateProcess ... (os error 206) 文件名或扩展名太长`，整条命令完全不执行。大文件用 **`apply_patch`**（不受 32K 限制，且直接写 UTF-8 中文）或者拆成多段 <20K 写到 G: 再用 Python 拼接；`apply_patch` 的 Add 块**每一行（包括空行）都必须带 `+`**。
  - **PowerShell 管道给 Python 传中文会乱码**：`@'...'@ | python -X utf8 -` 会把 GBK 字节交给 UTF-8 解码导致 `G:\基准测试` 变成乱码！**永远写 UTF-8 `.py` 文件到磁盘再执行 `python -X utf8 file.py`**（哈希核验优先用原生 PowerShell `Get-FileHash`）。
  - 写 UTF-8 无 BOM 文件用 `[System.IO.File]::WriteAllText($p, $txt, [System.Text.UTF8Encoding]::new($false))`；**PowerShell 单引号字符串不支持 `\'` 转义**（会直接截断字符串报语法错）；单引号字符串也不解析 `` `n ``。
- **文档与测试纪律**：
  - Markdown GFM 表格：单元格 inline code 里也不能放未转义 `|`（会被拆列）。提交前跑 `venv\Scripts\python.exe tools\check_markdown_fences.py <改动md>` + 表格列数一致性检查 + `git diff --check`（留意 EOF 不要多出空白行）。
  - 内容向改动必须更新对应 `docs/*.md`（版本/范围/状态头：`开发中（分支 codex/mot-v2-tracker，未合入 main；全套件实测 N passed, 2 skipped）` + 目标背景 + 架构 + 契约表 + 维护指南），同步 `PROJECT_BIBLE.md`（§11.2 加行、§16.1 索引、§11.3 新债），更新本 handoff 顶部交接块。**状态头回改义务**：将来若通过 PR 合入 main，必须把状态头改为 `已合入 main（PR #N → 短 sha）`。
  - import 副作用守护一律用 `tests/_runtime_checks.py` 的 `assert_import_clean` 在子进程断言（不要在进程内断言 `sys.modules` 无 torch/cv2）。
- **子代理委派经验（供参考）**：用户级 AGENTS.md 允许并要求合理委派（模型统一 `kimi-for-coding`、high/max，禁 low）。本会话中 TrackTrack 调研型 `explorer` 成功返回了有用线索（但其对 `associate` 阈值循环和 TAI 细节的部分描述经主会话读源码核实有出入，**子代理结论必须抽查源码**）；实现型 `worker` 曾长时间（>14 分钟）推理空转不写盘，主会话关闭后直接自己实现很快完成。建议若委派 `worker`，任务边界切小并要求先落盘代码再跑测试，超过 ~8 分钟无磁盘产出就由主会话接管，不要死等。
- **产品 P3 与双实现现状**：`ai/tracker.py`、`ai/tracker_backend.py`、`rust/omintrack`、产品 golden 在本会话**零改动**，P3 从未触发。注意沙箱 `ScaleDampedKalman` 默认 `scale_q_unit_fix=False` 的 legacy `Q[2:4]` 量纲 bug **严禁带进产品**；未来若官方盲测成绩与预注册确立胜出门并经用户确认要做产品双实现落地，必须另读 `docs/rust-tracker-core.md` §3 契约并重新明确 Track B 系统级与产品 P3 的衔接标准（因为 Track B 含离线后处理和 SAM2/训练权重，不能直接把“离线后处理系统”直接塞进纯在线 `DetectionTracker` 默认路径！）。

---

# 第七次交接（2026-12-24 历史记录：赛道 A 末段总快照与本会话内 A/B-算法续作过程；最新总交接见上方第八次交接）

> **交接时间与定位**：2026-12-24 深夜（分支 `codex/mot-v2-tracker`）。用户要求停下当前执行、整理任务级最终目标与全部已完成成果交给下一个 Agent 继续。**当前没有任何后台实验在跑**（已核实实验 Python 进程为 0），也没有正在等待收割的后台任务。
> **使用方式**：下一 Agent 先读本节（自包含），再按顺序读 `AGENTS.md`、`PROJECT_BIBLE.md` §16/§17、以及 DanceTrack 专项契约 `docs/dancetrack-train-dev-blind-protocol.md`（1.2.0）。下文第六、五、四次交接及更早快照仅作历史细节参考，冲突一律以本节和专项文档 1.2.0 为准。

## 1. 五分钟环境快照（已核实）

- **仓库与工作目录**：`E:\Vision Bata`（Windows，PowerShell 7）。Python 环境固定用 `venv\Scripts\python.exe`（Python 3.11.16），不要升级 `ultralytics`（保持 `8.4.148`，外部新 tracker 只在仓库外沙箱跑）。硬件：RTX 5080 Laptop（16GB VRAM，torch `2.11.0+cu128` 可用）、Ryzen AI 9 HX 370（12 核 24 线程）、内存 33.4 GB。
- **Git 状态**：分支 `codex/mot-v2-tracker`（`main` 停在 `e8cb5a1`）。交接提交前的最近 5 个本地提交（**均未 push**）：
  - `82717b3` `feat(benchmark): 增加低分非对称外观开关并完成双 dev 联合消融`
  - `3dce585` `test(benchmark): 补充关联开关测试并记录 train_dev 全因子消融结果`
  - `3ba8492` `docs(benchmark): 落地 DanceTrack train 隔离 dev 与盲测阵地契约`
  - `ef9647d` `feat(benchmark): 增加尺度动力学开关并完成 half_dev 预注册消融`
  - `2a9be35` `fix(benchmark): 勘误 TrackTrack 数据集分支解耦与 DanceTrack 基线误配`
  - 交接文档本身还有一次 `docs` 提交（交接提交短 sha 在本次会话最终回复中告知用户，不在提交内容内自引用自身哈希）。
- **测试基线**：标准全套件 `venv\Scripts\python.exe -m pytest tests/` 实测 **2249 passed, 2 skipped**（约 50 秒，离线/无需数据集即可跑通）。
- **用户未跟踪文件（严禁 `git add`、严禁删除、不要动）**：`.mavis/`、`models/yolov8m.pt`、`models/yolov8s.pt`、根目录 `yolo11n-obb.pt` / `yolo26n-cls.pt` / `yolo26n-depth.pt` / `yolo26n-obb.pt` / `yolo26n-pose.pt` / `yolo26n-seg.pt` / `yolo26n.pt` / `yolov8n.pt`、`benchmark/results/cutover/20261208_visioncore_perf_repeat*.json`。提交一律**显式路径 `git add`**。
- **G / H 盘使用与临时垃圾规则（用户最新澄清，覆盖此前“不用清理 G 盘”的误解）**：用户最初提问是误以为数据装到了 E 盘仓库目录，现已明确**“G 盘、H 盘可以随意使用”**（后续大数据集、缓存、临时产物可自由放 G: 或 H:，优先于 E: 仓库目录以保持 git 仓库干净；交接时 G: 空闲约 302.8 GB、H: 空闲约 282.5 GB）。`G:\基准测试\_downloads\ms_tar_segments` 等 6 个临时目录（合计约 22.6 GiB）经交叉核验**没有任何正式缓存 `meta.json`、角色分配或密封 manifest 引用，属于 100% 无用的下载分段/测速/早期预解压冗余，可以随时安全删除**（交接 Agent 的 shell 策略拦截非交互 `Remove-Item -Recurse` 故仍留在原位，见第 7 节清单）。它们也**绝不能被当作正式数据引用**。正式数据/缓存/密封资产见第 4 节。

## 2. 任务级最终目标（长期目标与口径定义）

总目标：**让 VisionBata 的追踪器在主流 MOT 测试集上达到全球第一（SOTA）**。为了避免“用错榜、混淆口径”，已在 `tracking-quality-benchmark.md`（0.2.6）和专项协议 §3.5 把目标拆成两条赛道与产品落地门：

1. **赛道 A（当前算法攻关主线）：纯在线、同输入的 tracker-only SOTA**
   - 定义：所有参与对比的 tracker 使用**完全相同的检测框、OSNet ReID、GMC** 输入；`dets_95=dets`；**不使用**离线 AFLink、高斯插值 `gb_interpolation` 等后处理；用 TrackEval `COMBINED` 报告 `HOTA`（主）与 `AssA / DetA / IDF1 / MOTA / IDSW / Frag`。
   - 当前最强在线对标对象：**TrackTrack（CVPR 2025，官方开源代码在仓库外沙箱运行）**，且必须让它在正确数据集语义下运行（传 `dataset` 参数，见 §3）。在 DanceTrack 域，**主标尺是 `tt_mot_fixed`**（TrackTrack MOT 全局固定参数 `det_thr=0.6, init_thr=0.7, match_thr=0.7` 配合官方 `dataset="DanceTrack"` Dance 分支），`tt_dance` 官方 Dance 预设反而弱于它，只能作附加参照。
2. **赛道 B：官方 test 榜第一（后续里程碑，须用户明确授权才可上传）**
   - 已实测核实的官方在线渠道（2026-12-24 API 复核）：
     - **MOT20**：CodaBench 竞赛 `10050`（`Testing Phase` 为 `Current`、`end=null`）。zip 根目录 `MOT20-01.txt`～`MOT20-08.txt` 八文件、每行 10 列；两次提交至少间隔 24 小时，禁止用服务器调参。
     - **DanceTrack**：已迁至 CodaBench 竞赛 **`14885`**（官方 GitHub README `(03/2026)` 与 API 实测确认；`Test Phase` `status="Current"`、`end="2039-12-31"`）。规则：**每天最多 3 次提交、每人累计最多 100 次**；主榜按 **HOTA** 排序（列 `HOTA / DetA / AssA / MOTA / IDF1`）；非商业研究许可；禁用 test GT。**公开榜首当前为 `90.50` HOTA**（第 2 名 `89.40`），公开榜混合了大量离线/系统级方案（GitHub 手工 `LEADERBOARD.csv` 仅列 OC-SORT `55.7`）——**要冲这个公开总榜第一，必须走“检测器/ReID 训练 + 离线关联/后处理”的系统级路线，不能拿 tracker-only 数字去比**。提交 zip 内 `.txt` 平铺根目录还是放子文件夹，官方页面示意图与 Important 文字有冲突，正式打包前须再核对 starting kit。
     - **MOT17**：**现行官方 test 提交渠道尚未独立核验**（旧 MOTChallenge 网站 2026-04-16 已转静态存档；不能由 MOT20/DanceTrack 外推）。
   - 铁律：**任何官方服务器上传都必须先获得用户明确授权**；返回分数只能作最终验收记录，**严禁据此回头调参重刷**。
3. **P3 产品落地门（进入产品双实现的前提，目前从未触发）**
   - 研究原型只有满足项目在预注册里写死的盲测硬门（历史定义为在留出盲测集上 `HOTA / AssA / IDF1` 同时胜出强基线且 `IDSW` 更低，具体对手与数值以每次新预注册写死为准）才允许进入产品落地。
   - 落地时必须把胜出机制 **clean-room 同步实现到 Python `ai/` 与 Rust `rust/omintrack`**，遵守 `docs/rust-tracker-core.md` §3 契约：不破坏既有默认 `DetectionTracker` 路径与既有 golden（新增专属开关/路径），改 Rust 后必须执行 `venv\Scripts\python.exe -m maturin develop --manifest-path rust\omintrack\Cargo.toml --release` 重建扩展、跑双端等价对拍与对应 golden 流程、全套件全绿并同步文档。
   - **特别注意产品量纲**：产品 `ai/`、`rust/`、`visioncore/` 目前**完全不使用**沙箱的 `ScaleDampedKalman`（沙箱 `ScaleDampedKalman` 的 legacy 默认 `Q[2:4]` 有像素尺度赋给 log 尺寸的量纲 bug，仅为复现历史而保留默认关闭修复）。未来产品落地 clean-room 新实现**严禁把该 legacy 量纲 bug 带进产品**。

## 3. 已完成工作与核心结论（全部已落盘、已提交、可复核）

| 阶段 / 提交 | 完成内容 | 关键结果与沉淀结论 |
|---|---|---|
| 历史产品基线（main 基线） | 产品级 `ai/tracker.py` + `rust/omintrack`（UKF/MCUKF/Manifold UKF、AUTO、匈牙利、NSA-KF/OCM/HMIoU/ORU/OCR/TCM 等），双端等价 | 旧 UKF 默认参数在 MOT 公开检测下 HOTA ~39.6，显著落后现代在线跟踪器；关联层与生命周期是主瓶颈 |
| V2 基建与外部沙箱（前序提交 `f38988c`/`d62bcb2` 等） | `benchmark/mot_v2_types.py`、`mot_v2_cache.py`、`mot_v2_eval.py`、`mot_v2_features.py`、`build_mot_v2_caches.py`、`run_mot_v2_ablation.py`、`run_mot_v2_official_grid.py`；外部官方开源仓库隔离在 `G:\基准测试\_external_trackers\` | 支持原子缓存（含 OSNet/P3/GMC）、`half_dev`/`half_val`/`full` TrackEval、外部子进程 runner 隔离与 `reuse` 只读复用。AGPL/Ultralytics 与外部官方仓库只在仓库外运行，仓库内全部 clean-room |
| 共识关联方向早期发现（P1，见设计 §8.5） | `consensus_peel`（互为 `argmin` 共识剥离）vs 匈牙利对照 | 共识剥离在 MOT17 `half_dev` 相对同代价匈牙利有 `+1.85～+3.57` HOTA 与 IDSW 降 40%～70% 的正增量（但后续尚未整体超越正确配置的 TrackTrack）；TAI 外观豁免、盲目 `K=4` 多原型无增量 |
| R2 选参与旧盲测（提交 `baa993f` 及之前） | MOT17 `half_dev` 1152 配置自标定五条件选参冻结 `h0.50_b0.65_l0.30_t0.38_m2_w0.35_a0.12`；旧盲测跑过 MOT17 `half_val`、MOT20 私有 `full`、DanceTrack `val` | 这三份本地旧 GT 及 MOT20 train **均已暴露一次**（见 §4 禁调参规则）。MOT20 test 官方渠道勘误为 CodaBench `10050`；MOT20 官方公开 `det.txt` 的 0/1 列经 `MOT20Labels.zip` SHA-256 证实为官方原生二值格式 |
| TrackTrack runner 勘误（`2a9be35`） | 仓库外 `run_external_more.py` 解耦 `dataset` 与 legacy `data_path`，补 `dataset` 冲突防呆与审计字段；按独立预注册只重跑外部 `tt_mot_fixed`、我方只读复用 | **原 DanceTrack `+0.019` 险胜结论作废**：原 `tt_mot_fixed` 误传 `data_path="MOT17"` 关了官方 `track.py:92` 分支。修正后 `tt_mot_fixed` 在 DanceTrack val tracker-only 达 HOTA `48.718`（我方 `48.375` 七项全落后）。**今后跑 TrackTrack 一律传 `dataset`，不要用 `data_path` 传预设来源** |
| 尺度动力学消融（`ef9647d`） | 沙箱 `ScaleDampedKalman` 4 个默认全关开关；查明 legacy `Q[2:4]` 量纲 bug；MOT17 `half_dev` 五条件 16 配置预注册消融 | 量纲修复使尺寸 `K` 从 `0.99988` 恢复到 `~0.54`、尺度速度能正常学习；修 Q 后与 `nonactive_scale_vel_zero` 有协同。但相对 `cm_qfix_z1`（=`cm_r2frozen`+量纲修复+非活跃清零）在 MOT17 五条件最高仅 +0.176 均值 HOTA，**0/15 过 `+0.20` 门，`selected_tag=null`** |
| 隔离阵地（`3ba8492`） | DanceTrack `train` 40 序列切成 20 `dev` + 20 `blind_reserved`；GT 物理隔离与盲测缓存预封存；DanceTrack 官方 `14885` 渠道与榜首核验 | 预注册在未知完整序列 ID、未解析 GT 前写入。dev 20 条明文 GT 可调参（固定 5 折各 4 条）；盲测 20 条零明文 GT、GT 密封 zip、41 个缓存文件 SHA-256 预封存。详见专项文档 §3 |
| `train_dev` 首轮固定面板（`3ba8492`） | 20 条 dev 跑固定 6 方（我方 2 个冻结配置 + 2 个正确 `dataset` 的 TrackTrack + BoT-SORT + ByteTrack） | `tt_mot_fixed` HOTA `48.792` 全场最强；唯一候选 `cm_qfix_z1` 对 `cm_r2frozen` COMBINED HOTA 仅 +0.060 且 **5 折只赢 2 折（9 胜 11 负，等权逐序列均值 −0.236）**，提名门未过 `blind_candidate=null`。**教训：COMBINED 微涨可由少数长序列拉动，必须卡折一致性** |
| `train_dev` 2⁴ 全因子（`3dce585`） | `tai_active_only` × `tai_iou_thresh{0.38,0.55}` × 低分线性外观 × `w_angle{0,0.05}`（16 格） | **0/15 过门，`selected_tag=null`**。证伪：`tai_active_only`≈0（+0.001）、放宽 TAI 到 0.55（IDSW +57）。`w_angle=0.05` 主效应强正，与低分外观有正交互；最好 `ta0_t38_la1_w05` 等权 HOTA +0.521 但 IDSW +36 且折胜 3/5，未过门（细节与脚本退出码说明见专项文档 §6） |
| 方向 1 双 dev 联合消融（`82717b3`） | `consensus_tracker.py` 新增默认 `"inherit"` 的 `low_app_fusion_mode`（`min_only` 低分 `min(c_base, d_app+penalty_low)`、`gated_min` 加 `d_angle<=0.5` 门）；同一 16 配置同时跑 `train_dev` 与 MOT17 `half_dev` 五条件 | **跨域晋升门 0/15 通过，`selected_tag=null`**，退出码 `0`，75 个锚点/次锚点 txt 逐字节复现。结论：① `min`/`gmin` 全部 8 门全挂（D 池 IDSW 均值翻倍到 2611/2242、M 池 IDSW 同涨）——**在 `consensus_peel` 互最近邻混池里下调部分边代价会翻转列 `argmin` 引起抢配连锁错位**；② `min_track_len=3` **跨域一致降低 IDSW**（M 总 IDSW 降 9~13%、D 也降）；③ 最佳 `lin_l3_w05`（`min_track_len=3, no_app_on_low=False, w_angle=0.05`）把 D 池对 `tt_mot_fixed` 的 HOTA 差距从 −1.774 缩到 **−1.046**、IDF1 差距从 −1.62 缩到 **−0.41**，但因 D 折胜仅 3/5、M mean HOTA −0.084、M minA2 −0.28 未过跨域门（完整数据见专项文档 §7） |

补充一条已核实的代码机制（解释 `min_track_len=3` 为什么损失早期 HOTA）：`history_count` 是累计匹配次数，但默认 `strict_new_removal=True` 会在 `history_count < min_track_len` 且当帧未匹配时**立即删除轨迹**（`consensus_tracker.py` 生命周期收尾段，约 542–546 行）——所以 `min_track_len=3` 配合 `strict_new_removal=True` 实际等价于**要求连续 3 帧无漏检才能活过确认期**，遮挡一下就前功尽弃；而未成熟轨（`state="new"`）本来就不进入输出列表（第 8 步只输出 `state=="tracked"`）。

## 4. 盲测、dev 与数据资产地图（含精确哈希与红线）

### 4.1 绝对禁止触碰的盲测资产（当前 100% 零暴露，已于交接前全部复核）

- **20 条盲测序列名单**（哈希排序 rank 20..39）：
  `dancetrack0002, dancetrack0020, dancetrack0023, dancetrack0024, dancetrack0029, dancetrack0033, dancetrack0037, dancetrack0039, dancetrack0045, dancetrack0053, dancetrack0055, dancetrack0057, dancetrack0061, dancetrack0062, dancetrack0069, dancetrack0075, dancetrack0082, dancetrack0083, dancetrack0086, dancetrack0087`。
- **盲测图像输入目录（零明文 GT）**：`G:\基准测试\DanceTrack\train_blind_input`（只含 `img1` 与 `seqinfo.ini`；已复核 `gt.txt` 文件数为 `0`，任何脚本严禁往里写 GT）。
- **密封盲测 GT（严禁在盲测预注册前解压/读取/哈希比对内容）**：`G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_gt.zip`
  - SHA-256：`A214D172AC724BD54F65EAE8539EE9C8F5AFE0E229206E389B665A5CAC7DD96A`（与其 manifest 一致）。
- **盲测特征缓存（已提前建好并封存，严禁重建或 `--overwrite`）**：`G:\基准测试\_mot_v2_cache\dancetrack\train_blind\yolo26s_i1280_c03`
  - 封存清单：`G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_cache_seal.json`（清单 SHA-256 `12DBC12A565FBBA0BCD4ADA7E04EAD725F6CFDB9AC251A648F9EB90266050A14`）。
  - 已复核 41 个文件（20 `detections.npz` + 20 `gmc.npz` + `meta.json`）SHA-256 与封存清单全部一致。
- **红线**：只有在 ① 候选配置在允许的 dev 上按预注册硬门通过并冻结；② 另写一份全新的**一次性盲测预注册**（pin 住候选完整参数、固定对手参数及 TrackTrack `dataset` 参数、盲测缓存封存清单与密封 GT 哈希、TrackEval 口径与判定规则）；③ **用户明确同意跑这次盲测**之后，才允许由专门盲测脚本对这 20 条运行跟踪与 TrackEval。评分后把该集合标记为已暴露，**绝不回头调参重刷**。目前三轮 dev 都没过门，**严禁拿任何已测 dev 配置去“试跑一下”这 20 条**。

### 4.2 允许调参的 dev 池（本地可用于开发，但须遵守预注册纪律）

- **DanceTrack `train_dev`（20 条，明文 GT 允许用于 dev）**：
  - GT 根：`G:\基准测试\DanceTrack\train_dev`（含 `<seq>/gt/gt.txt`、`img1`、`seqinfo.ini`；TrackEval 传 `benchmark="DanceTrack", split="val"` 预设标签 + 显式 `SEQMAP_FILE` + `SKIP_SPLIT_FOL=True`，已多次验证）。
  - 特征缓存：`G:\基准测试\_mot_v2_cache\dancetrack\train_dev\yolo26s_i1280_c03`（其 41 文件哈希记录于 `dancetrack_train_dev_cache_manifest.json`）。
  - 5 折 CV（固定，勿改；详细名单见专项文档 §3.2）：
    - `fold_0`: `dancetrack0016, dancetrack0051, dancetrack0068, dancetrack0074`
    - `fold_1`: `dancetrack0001, dancetrack0008, dancetrack0012, dancetrack0096`
    - `fold_2`: `dancetrack0049, dancetrack0066, dancetrack0072, dancetrack0080`
    - `fold_3`: `dancetrack0006, dancetrack0015, dancetrack0098, dancetrack0099`
    - `fold_4`: `dancetrack0027, dancetrack0032, dancetrack0044, dancetrack0052`
  - 当前已被 dev 查看过指标的固定参照：`cm_r2frozen`、`cm_qfix_z1`（= 锚点 `ta0_t38_la0_w00` = `off_l2_w00`）、`ta0_t38_la1_w05`（=`lin_l2_w05`）、`lin_l3_w05`（未过门候选）等。
- **MOT17 `half_dev`（前 50% 帧，允许调参）**：
  - 五条件缓存（预裁半长 `H` 帧）：`G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\cache_A2\{orig,pow18,lin06,pow06}` 与 `cache_A1\orig`；对应已物化 GT：`...\score_calib_half_dev_exp\gt_half_dev`（7 条 `MOT17-{02,04,05,09,10,11,13}-FRCNN`）。跑半长缓存直接连续跑完 H 帧与全序列跑完再裁 `half_dev` 因果等价（已多次 SHA-256 验证）。
- **禁止用于调参/试跑的已暴露集合（只能作历史确认证据，且没必要再跑）**：MOT17 `half_val`（后半段）、MOT20 train 全部 4 序列（`full` 与 `half_dev` 都禁调）、旧 DanceTrack `val` 25 序列（`G:\基准测试\DanceTrack\val`）。
- **角色分配与切分证据**：`dancetrack_train_role_assignment.json`（SHA-256 `1D7F030A…51D12`）、角色预注册 `dancetrack_train_split_and_protocol_prereg.json`（SHA-256 `FC6AFB66…75AC6`）均在 `G:\基准测试\_mot_v2_runs\specs\`，交接前已用原生 `Get-FileHash` 复核未变。

### 4.3 仓库外关键工具与许可证注意

- **外部 TrackTrack runner（不进 git，换机要单独带上）**：`G:\基准测试\_external_trackers\runner\run_external_more.py`。
  - 调用方式：`venv\Scripts\python.exe -X utf8 <runner> --adapter tracktrack_official --cache-dir <缓存目录> --seqs <逗号序列> --out-dir <新输出目录> --params-json '<JSON>' --app-source reid`。
  - `--params-json` 里**传 `"dataset": "DanceTrack"`（或 `"MOT17"`/`"MOT20"`）**；不要传 `data_path`（除非要复现历史误配）。`dataset="DanceTrack"` 时不传 `post_max_aspect` 即默认关闭宽高比过滤（`None`），`data_path` 自动解析为 `"DanceTrack/val"`、`dance_scale_vel_zero=True`（`run_meta.json` 可审计）。
  - 当前仓库测试 `tests/test_mot_v2_external_runner_semantics.py`（15 项）直接测试它的纯函数解析（无 G: 盘机器自动 skip runner 文件用例）。
- 外部开源官方 tracker 仓库位于 `G:\基准测试\_external_trackers\`（ByteTrack / BoT-SORT / TrackTrack / OC-SORT），仅通过子进程运行；仓库代码为 MIT 自写 clean-room，严禁把外部 GPL/AGPL 代码或大型第三方代码复制进仓库。

## 5. 当前停在的人工决策点（历史记录：用户已拍板 `先 A，若 0 过门自动转 B-算法` 且已执行完毕，最新状态与待决策点见顶部 §0）

用户最后一条任务指令是“准备交接，交给下一个 Agent 继续完成”。在上一条助手回复中，助手给了两个后续方向供用户选择，**用户尚未在 A / B 之间做选择**（而是要求交接）。因此下一 Agent 开局应先向用户确认走哪条路（若用户已经在新会话明确指定，则按用户指令执行）：

### 选项 A：最后一次结构型双 dev 实验（用户尚未拍板，若用户选 A 才执行）

思路：不再调代价权重，改**高低分匹配阶段结构**与**未确认轨存活规则**。现有字段即可测（一般**无需改模型代码**，但跑前必读代码确认行为）：

- 读代码再定 spec（重要，别凭聊天转述）：
  - `consensus_tracker.py` 匹配主流程（约 488–530 行）：`low_conf_mode="mixed_penalty"`（当前默认/历史所有冻结配置都用它）把 `high_ids + low_ids` 放进一个池子；`low_conf_mode="two_stage"` 的 **Pass A** 用全部 `mature`（`history_count >= min_track_len`，**注意含 `lost` 轨**）匹配 `high_ids`（不加低分罚），**Pass B** 只在 `mature` 里挑**尚未匹配且 `tr.misses == 0`（上一帧未丢失）**的轨匹配 `low_ids`（无低分罚、`extra_iou_floor=second_iou_min`，`second_iou_min` 默认 `0.5`）——所以 `two_stage` 的 Pass B **不会覆盖 `misses > 0` 的 Long-Lost 轨**，不要把它当成全 Lost 二段匹配去宣传；若新设计 Lost 专池需要新代码，那要先写机制契约和单测再预注册。
  - `strict_new_removal`（默认 `True`）：未成熟轨未匹配时 `True` 立即删除；`False` 则 `misses += 1` 保留在轨列表（`state` 仍非 `tracked`，**未成熟不输出**），有机会在后续帧累计命中达到 `min_track_len`。
- 若只做无代码改动的组合：可预注册 `low_conf_mode ∈ {mixed_penalty, two_stage}` × `min_track_len ∈ {2,3}` × `strict_new_removal ∈ {True,False}` 的 8 格结构网格（底参唯一固定在预注册里写死，例如 `cm_qfix_z1` 或 `cm_qfix_z1 + w_angle=0.05`——**选定唯一底参写死，禁止跑完后再换底参挑好看的**；`second_iou_min` 若要测也只写死 1 个先验值进预注册，不做事后扫描）。
- 运行范围：**仅限** `train_dev`（20 dev）与 MOT17 `half_dev` 五条件（预裁缓存 + `gt_half_dev`），跨域硬门可沿用“D 等权 HOTA ≥+0.30、≥4/5 折胜、D IDSW 严格更低、D Frag/HOTA/AssA/IDF1 不降；M mean HOTA 不降、总 IDSW 不增、min A2 不降”的严格标准（或新的更强合理标准，但必须**在跑前写死，跑后绝不放宽**）。若再次 `0/N` 通过，必须立即停止追加 dev 网格（防对 dev 过拟合），向用户汇报并转入选项 B。

### 选项 B：停止在 `consensus_peel` 单池上调参，转向关联架构重构或系统级赛道

- 若用户选择停止局部网格（或在选项 A 失败后触发）：
  - 纯在线算法方向：重构关联生命周期结构——**隔离 `Active` 与 `Lost` 的竞争关系**（让 Lost 轨不与当帧正常可见的 Active 轨在同一张互最近邻矩阵里抢低分框）、重构确认机制（消除 `strict_new_removal=True` 对 `min_track_len=3` 的“连续 3 帧零漏检”副作用）。这类改动属于新机制，必须先写清数学/行为契约与单测（默认保持 `"inherit"` 旧行为逐位不变），再写预注册在双 dev 上验证。
  - 系统级冲榜方向（赛道 B，冲 CodaBench 高分榜）：另立“系统完全体”协议——明确检测器权重/训练、`imgsz`/`conf` 候选池（含 TrackTrack 需要的 `NMS 0.95` 候选池 `dets_95` 来源）、ReID 来源与离线后处理（AFLink / `gb_interpolation`）口径，与 tracker-only 口径分开报告；MOT20 `10050` / DanceTrack `14885` 提交包生成器单独做，上传必须用户明确授权且接受 24h（MOT20）或 3 次/天（DanceTrack）额度约束。

## 6. 预注册实验与提交 SOP（照此做不返工）

1. **先做输入/哈希只读核验**：确认 blind 缓存封存清单与密封 GT 哈希不变、目标 dev 缓存与 GT 路径存在、`tuning` 范围确属 dev。
2. **代码改完先全绿再 pin**：沙箱新开关默认必须保持旧行为（`inherit`/关闭），用 `np.array_equal` 写逐位等价单测；跑 `venv\Scripts\python.exe -m pytest tests/`，把最终实测 `passed` 数写进文档状态头；记录被 pin 文件的 SHA-256。
3. **预注册必须先写后跑且不可覆盖**：用 `Path.open('x')` 写到 `G:\基准测试\_mot_v2_runs\specs\<新名字>.json`（名字先确认不存在）；写入 `preregistration_utc`（UTC ISO）、完整参数、参考基线文件及锚点 txt 的 SHA-256、盲测封存清单路径、硬门公式、机选排序规则和 `no_escape` 条款。预注册写完后**运行目录才创建**（若把运行脚本放进运行目录，守卫要允许 `run_xxx.py` 自身存在且其余文件为空——前面踩过一次“脚本把自己判为非空”的坑）。
4. **产物全部落盘，运行器拒绝覆盖**：优先用多进程任务级并行（每个 `(config, seq)` 新建 `ConsensusMotTracker` 实例，BLAS 线程环境变量在 `import numpy` 前设为 `1`；16 workers 在本机跑 880 任务仅 ~141s）；TrackEval 可分组并行 `run_trackeval_for_tags` 后合并（已实测与单组指标零差异，但仍必须用锚点指标与历史 `metrics.json` 做 `max_abs_diff == 0` 断言证明本次合并口径一致）。
5. **锚点与盲测双重硬校验**：先写 `integrity_report.json`（`passed: true`），通过后才算排名/生成 `selection.json`（`open('x')`）；`selection.json` 里 `selected_tag` 若无人过门必须写 `null`（JSON `null`）。跑完把 `selection.json`、`ranking.json`、`metrics*.json` 的 SHA-256 记下来写进文档。**脚本的 stdout 打印放最后且不要用 `list.index("子串")` 匹配带后缀的字符串**（用前缀 `next(...)` 或直接 `print("\n".join(md))`）。
6. **文档同步（AGENTS.md 与 §17 硬条件）**：
   - 更新对应 `docs/<topic>.md`（版本/范围/状态头 + 目标背景 + 架构 + 契约表 + 维护指南）；当前状态头在分支未合 main 时写“开发中（分支 `codex/mot-v2-tracker`，未合入 main）”；若以后通过 PR 合入 main，**必须回改状态头为“已合入 main（PR #N → 短 sha）”**。
   - 同步 `PROJECT_BIBLE.md`（§11.2 加行；改文件索引同步 §16.1；新已知问题/技术债同步 §11.3）与 `docs/mot-v2-tracker-handoff.md`（新会话快照放最顶部，旧的降级标注历史）。
7. **测试与提交**：
   - 跑完整 `venv\Scripts\python.exe -m pytest tests/`（交接实测为 `2249 passed, 2 skipped`）。
   - 提交格式 `<type>(<scope>): <summary>`，body 列契约要点；**只 `git add -- <显式文件列表>`**，用 `git diff --cached --name-only` 核对集合，确认不含用户未跟踪权重与 `.mavis/`；未经用户要求**不 push**。没有用户要求不要自动跑官方上传。

## 7. 工程踩坑速查（都是本会话真实踩过的坑）

- **PowerShell 管道给 Python 传中文路径编码坑（刚在交接核验时踩过）**：`@'...'@ | python -X utf8 -` 会把 PowerShell 默认 GBK 编码的 stdin 字节交给 UTF-8 模式 Python 解码，导致脚本里的 `G:\基准测试\...` 变成乱码并误报 `exists=False`（差点误判密封文件丢失）。**最稳做法**：哈希核验直接用原生 PowerShell `Get-FileHash -Algorithm SHA256 -LiteralPath <path>`；或设置 `$OutputEncoding = [System.Text.UTF8Encoding]::new($false)` 再管道（不加 `-X utf8` 时默认编码匹配也可）；或把脚本写成 UTF-8 `.py` 文件后用 `python -X utf8 script.py` 执行。
- **`apply_patch` 格式**：`*** Add File:` 下每一行（包括空行）都必须以 `+` 开头，否则整次补丁验证失败不落地。
- **PowerShell 单引号字符串不解析 `` `n ``**：用单引号 here-string 写 Python 后再 `.Replace('...`n...')` 不会替换换行，极易留下重复段落或缩进错位；多行替换优先用 Python `read_text/write_text` 按真实 `\n` 处理，写中文文件统一 `Path.write_text(..., encoding='utf-8')` 或 `[System.IO.File]::WriteAllText(path, text, [System.Text.UTF8Encoding]::new($false))`（UTF-8 无 BOM）。
- **import 副作用守护**：必须用 `tests/_runtime_checks.py` 的 `assert_import_clean` 在子进程检查，不要在进程内断言全局 `sys.modules` 无 torch/cv2（全套件别的测试早 import 过了，必挂）。`tests/test_mot_v2_external_runner_semantics.py` 就是子进程写法范例。
- **Markdown GFM 表格**：表格单元格的 inline code 里也不能放未转义的 `|`（例如 `` `|vlogw|` ``），GitHub 会拆错列；写成文字“绝对值”或转义。提交前可跑一遍列数一致性检查（每个 `|` 表格块列数一致 + ``` 围栏成对）。
- **外部 runner 在仓库外**：`G:\基准测试\_external_trackers\runner\run_external_more.py` 的 `dataset` 解耦修改**不在 git 提交里**（`git log` 看不到它的 diff），它只在 G: 盘原位生效；做代码归档或备份时要记得它。
- **Shell 安全策略**：沙箱策略会拦截命令里带 `Remove-Item -Recurse` 的文本和部分 `Start-Process` 组合，**不要尝试换脚本语言绕过策略过滤器**。上述 6 个纯冗余目录（共约 22.6 GiB：`G:\基准测试\_downloads\ms_tar_segments`、`train2_chunks`、`ms_speed_test`、`ms_direct_speed_test`、`ms_long_speed_test`，以及 `G:\基准测试\_dancetrack_train_staging`）属于**可安全删除的无用垃圾**（若 shell 策略允许则可删；否则留给用户在资源管理器删除即可，删不删都不影响任何实验）。注意区分：`G:\基准测试\_downloads\DanceTrack.tar.gz`（18.14 GiB）是原始整包归档备份——保留可避免重下（推荐保留），即便删除也不影响已物化并哈希核验的 `train_dev` / `train_blind_input` / 密封 GT zip / 正式缓存；用户原有的 `dancetrack_train1.zip` 与 `dancetrack_val.zip` 属用户原有资产不要删。

**交接状态核对**：全套件在本文档提交前已在最终树上实测通过（**2249 passed, 2 skipped**）；交接文档的 commit 短 sha 由本次会话最终回复告知用户（不在 commit 内容内自引用自身哈希）。交接前已用原生 PowerShell `Get-FileHash` 复核全部盲测封存（7 个核心预注册/密封哈希、41 个盲测缓存文件、密封 GT zip）完全一致，明文盲测目录 `gt.txt` 为 0，后台实验进程为 0。

---

# 第六次交接（2026-12-24，历史记录：隔离阵地建立、首轮与方向 1 等 dev 记录；最新总交接见顶部第七次交接）

## 0. 一句话状态

DanceTrack `train` 40 序列已按**先于序列名单/GT 内容的预注册哈希规则**切成 **20 `dev` + 20 `blind_reserved`** 并物化完毕；两池 `yolo26s_i1280_c03` 特征缓存已建完，**盲测 41 个缓存文件在任何 dev 跟踪前已 SHA-256 封存**。首轮 dev 只跑了预注册的固定 6 方面板，唯一候选 `cm_qfix_z1` 未过盲测提名门（`blind_candidate = null`），**20 条盲测序列至今零跟踪、零 TrackEval、零明文 GT 落盘**，产品 `ai/`、`rust/` 与 golden 零改动，P3 不触发。

## 1. 权威文档与不可变证据位置（新会话先读专项文档）

- **专项设计/契约文档（必读）**：[dancetrack-train-dev-blind-protocol](dancetrack-train-dev-blind-protocol.md)（1.0.0：全部契约表、20+20 序列名单、5 折划分、预注册与密封 SHA-256 证据链、官方渠道快照、维护指南都在里面）。
- **角色与路径速查**：
  - `dev`（20 条，可调参、可读 GT）：`G:\基准测试\DanceTrack\train_dev\<seq>\{img1, seqinfo.ini, gt\gt.txt}`；特征缓存 `G:\基准测试\_mot_v2_cache\dancetrack\train_dev\yolo26s_i1280_c03\`。
  - `blind_reserved`（20 条，一次性盲测专用）：`G:\基准测试\DanceTrack\train_blind_input\<seq>\{img1, seqinfo.ini}`（**没有 `gt`**）；特征缓存 `G:\基准测试\_mot_v2_cache\dancetrack\train_blind\yolo26s_i1280_c03\`（已封存 41 文件哈希）。
  - 密封盲测 GT：`G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_gt.zip`（SHA-256 `A214D172…96A`）；盲测缓存封存清单：`G:\基准测试\_sealed_blind_gt\dancetrack_train_blind_cache_seal.json`（SHA-256 `12DBC12A…0A14`）。
  - 预注册：`dancetrack_train_split_and_protocol_prereg.json`（SHA-256 `FC6AFB66…75AC6`）；角色分配：`dancetrack_train_role_assignment.json`（SHA-256 `1D7F030A…51D12`）。
  - dev 首轮结果：`G:\基准测试\_mot_v2_runs\dancetrack_train_dev_initial_reference\`（`metrics.json`、`blind_nomination.json`、`dev_reference_report.md`；自包含执行脚本归档在 `G:\基准测试\_mot_v2_runs\dancetrack_train_setup_scripts\`）。

## 2. 首轮 dev 固定面板结果（tracker-only，20 条 dev，0~100）

| tracker | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tt_mot_fixed`（TrackTrack MOT 全局参数 `0.6/0.7/0.7` + `dataset="DanceTrack"`） | **48.792** | **33.698** | **70.916** | **48.993** | 80.504 | **1401** | **2656** |
| `tt_dance`（官方 Dance 预设 `0.6/0.6/0.8` + `dataset="DanceTrack"`） | 47.975 | 32.939 | 70.185 | 48.302 | 79.361 | 1722 | 2879 |
| `cm_qfix_z1`（R2 冻结 + `scale_q_unit_fix=True` + `nonactive_scale_vel_zero=True`） | 47.018 | 32.019 | 69.358 | 47.376 | **80.625** | 1520 | 3142 |
| `cm_r2frozen`（R2 冻结） | 46.958 | 31.651 | 69.995 | 46.765 | 80.235 | 1533 | 3393 |
| `botsort_fixed` | 44.249 | 28.582 | 68.763 | 43.724 | 79.313 | 1622 | 2567 |
| `bytetrack_fixed` | 37.792 | 23.070 | 62.196 | 41.036 | 77.361 | 1554 | 2876 |

- **预注册提名门结果**：`c1`（对 `cm_r2frozen` COMBINED HOTA/AssA/IDF1 胜且 IDSW 低）= **True**（+0.060 / +0.368 / +0.611，IDSW -13，Frag -251）；**`c2`（≥4/5 折 HOTA 胜锚点）= False（只赢 2/5 折）**；**`c3`（胜过正确配置的 TrackTrack）= False（对 `tt_mot_fixed` HOTA -1.774、IDF1 -1.617）**。
- **关键教训**：`cm_qfix_z1` 在 20 条里 **9 胜 11 负**，等权逐序列 HOTA 均值是 **44.1375 vs 44.3733（−0.236）**——COMBINED 的 +0.060 是少数长序列拉动的。**以后 dev 选参硬门必须同时卡 COMBINED 与折/逐序列等权一致性。**
- **对标标尺更新**：`tt_mot_fixed`（`0.6/0.7/0.7` + `dataset="DanceTrack"`）在新 dev 池上再次大幅赢 `tt_dance`（+0.817 HOTA、IDSW 少 321）。后续 DanceTrack 域对标 TrackTrack 的主标尺用 **`tt_mot_fixed`（显式 `dataset="DanceTrack"`）**，`tt_dance` 仅作附加参照。外部 TrackTrack 运行一律传新 `dataset` 参数（见第五次交接 runner 解耦契约），不要再用 legacy `data_path` 传预设名。

## 3. 盲测纪律与官方 test 渠道（覆盖一切旧渠道表述）

1. **盲测池绝对禁碰**：20 条 `blind_reserved` 只有在 ① 候选在允许的 dev 上按预注册规则过门冻结、② 另写独立一次性盲测预注册并核验所有封存哈希未变之后，才能由专门盲测脚本运行一次。任何 dev 脚本都不得打开密封 GT zip。本轮提名未过，**严禁直接拿 `cm_qfix_z1` 去跑盲测池**。
2. **旧集合仍禁调参**：MOT17 `half_val`、MOT20 train 全部划分、DanceTrack `val`（25 条）均已暴露一次，只能作确认证据；本地允许调参的是 **MOT17 `half_dev`** 和新的 **DanceTrack `train_dev`**。
3. **DanceTrack test 官方渠道已核实活跃**：[CodaBench 竞赛 14885](https://www.codabench.org/competitions/14885/)（`Test Phase` `Current` 至 2039-12-31，每日最多 3 次、总上限 100 次，主榜 HOTA，非商业研究许可；上传**必须用户明确授权**）。公开榜榜首当前为 **90.50 HOTA**（公开榜混合在线/离线/系统方法，GitHub 手工 `LEADERBOARD.csv` 只收录 OC-SORT 55.7）。**“纯在线同输入 SOTA”和“官方公开总榜第一”分赛道报告**；MOT17 官方 test 现行渠道仍未独立核验。

## 4. 测试与磁盘备注

- 本次未改仓库 Python/Rust 代码（只加文档与仓库外脚本/数据）；全套件 `venv\Scripts\python.exe -m pytest tests/` 实测 **2240 passed, 2 skipped**（两次提交 `2a9be35` 勘误、`ef9647d` 尺度动力学消融已在前序完成）。
- G: 盘还留有约 **24.2 GB 纯临时冗余**（`G:\基准测试\_downloads\ms_tar_segments` 19.48 GB 分段副本、`_dancetrack_train_staging` 3.65 GB 早期预解压副本、`_downloads` 下几个测速小块目录约 1.1 GB）。沙箱策略拦截了 `Remove-Item -Recurse`，未强删；用户可在资源管理器里直接删掉这几个目录（专项文档 §5.3 列了精确清单），**不要删**正式数据目录、密封 GT 或原始归档 `DanceTrack.tar.gz`。

## 5. `train_dev` 第二轮 2×2×2×2 全因子消融已跑完（1.1.0 同步；`selected_tag=null`，盲测继续零暴露）

- 用户授权在 `DanceTrack train_dev`（20 条 dev 序列）上继续做一轮预注册 dev 消融；**G 盘用户明确说不用清理，所有临时目录保持原样**。模型代码零改动，只新增测试 `tests/test_mot_v2_assoc_flags.py`（3 项：`no_app_on_low` / `w_angle` 行为闭式契约 + 16 组合确定性），预注册前全套件 **2243 passed, 2 skipped**。
- 预注册：`G:\基准测试\_mot_v2_runs\specs\dancetrack_train_dev_tai_lowapp_factorial_prereg.json`（UTC `2026-12-24T14:16:40Z`，SHA-256 `A53D4098AA7E34601D7F2281F68C08C623C8B09E89F7BD3ADF4C8482B653CE99`）。产物目录：`G:\基准测试\_mot_v2_runs\dancetrack_train_dev_tai_lowapp_factorial\`。
- 结果与证据链：锚点 `ta0_t38_la0_w00`（=`cm_qfix_z1`）20 个跟踪 txt 与首轮逐字节 SHA-256 一致、指标最大差 `0.0`；盲测缓存 41 文件和密封 GT zip 运行前后哈希未变，盲测零跟踪/零评测/零读 GT。主流程 87.9s 跑完且全部结果与 `selection.json` 已落盘；脚本**最后一行 stdout 打印**因 `md.index` 字符串精确匹配错误抛 `ValueError`（退出码 1，发生在落盘之后），未重跑，原脚本保留并另存未执行的 `run_dev_grid_repro_fixed.py`（详情见专项文档 §6.3）。
- **正式判定**：6 道晋升门（等权逐序列 HOTA 增益 ≥+0.30、≥4/5 折 HOTA 胜、COMBINED HOTA/AssA/IDF1 不降、IDSW 与 Frag 不增）**0/15 通过，`selected_tag=null`**，`blind_worthy_count=0`，P3 不触发。
- 四个因子的清晰结论（正交主效应）：
  - `tai_active_only`（排除 Lost 鬼影 TAI 池）效应≈0（+0.001 HOTA），**假设被证伪**；
  - `tai_iou_thresh` 从 0.38 放宽到 0.55 显著负效应（等权 HOTA −0.118、IDF1 −0.335、IDSW +57），说明严 TAI 在防重复出生，**放宽假设被证伪**；
  - `no_app_on_low=False`（低分开外观）单独开大幅掉分（`w=0` 时掉到 42.8–43.1 等权 HOTA），但与 `w_angle=0.05` 组合出现强正协同（`w_angle` 主效应 **+0.918 等权 HOTA / +1.096 IDF1**，交互 `low_app×w_angle` **+0.689 / +1.057 AssA**）——方向先验约束住外观后，低分外观才能帮到匹配。
- 最好配置 `ta0_t38_la1_w05`（`no_app_on_low=False, w_angle=0.05`，其余 TAI 同锚点）：COMBINED HOTA **47.413**、等权 HOTA **44.658**（+0.521）、AssA 32.534、IDF1 47.807、Frag 3084（−58），6 门过 4 门，但 **IDSW 1556（比锚点 1520 多 36，`g5` 未过）**、**折胜 3/5（`fold_1` −1.425、`fold_4` −1.402，`g2` 未过）**，且离 `tt_mot_fixed`（48.792 / IDSW 1401）仍差 **−1.379 HOTA、IDSW +155**。不要拿它去跑盲测。

## 6. 方向 1（双 dev：非对称/门控低分外观融合 + 确认严格度）已跑完（`selected_tag=null`，盲测继续零暴露）

- 模型沙箱改动：`benchmark/mot_v2_proto/consensus_tracker.py` 新增默认 `low_app_fusion_mode="inherit"` 与 `low_app_max_angle_dist=0.5`（默认走 `_combine(app_valid)`，与历史逐位一致）；`min_only`（低分 `min(c_base, d_app+penalty_low)`，外观只降不升代价）与 `gated_min`（叠加 `d_angle<=0.5` 方向门）仅供消融。新增 `tests/test_mot_v2_low_app_fusion.py`（6 项），预注册前全套件 **2249 passed, 2 skipped**。`ai/`、`rust/` 零改动。
- 预注册：`G:\基准测试\_mot_v2_runs\specs\dual_dev_lowapp_gated_lifecycle_prereg.json`（UTC `2026-12-24T14:38:18Z`，SHA-256 `8ACEC3D4668CF4A052FCAF5295D47D5C9C3E358A9CDB1F32C28B68F7FF91B57B`）。产物：`G:\基准测试\_mot_v2_runs\dual_dev_lowapp_gated_lifecycle\`（**以退出码 0 干净完成**）。
- **三重逐字节锚点全过**：`off_l2_w00` 在 D 池 20 个 txt（对首轮 `cm_qfix_z1`）和 M 池五条件 35 个 txt（对 §13 `q1r030_s00_z1`）全部 SHA-256 逐字节一致、指标差 `0.0`；次锚点 `lin_l2_w05` 的 20 个 txt 与上轮 `ta0_t38_la1_w05` 也逐字节一致。盲测 20 序列零跟踪/零评测/零读 GT，封存哈希前后不变。880 个跟踪任务仅 141s。
- **正式判定**：跨域晋升硬门（D 池等权 HOTA ≥+0.30、≥4/5 折胜、IDSW 严格下降、Frag 不增、COMBINED 三项不降；且 M 池五条件 mean HOTA 不降、总 IDSW 不增、最差 A2 不降）**0/15 通过，`selected_tag=null`，`blind_worthy_count=0`**。
- 核心结论（强烈跨域一致）：
  1. **`min_only` / `gmin`（低分外观降代价）被彻底证伪**：8 个配置全部 **8 门全挂（`FAIL(8)`）**——D 池 IDSW 均值从 1520 暴涨到 **2611 / 2242**，M 池 IDSW 也从 805 涨到 **996 / 952**。**根因**：`consensus_peel` 是互最近邻（`argmin`）剥离，单向下调部分低分边的代价会翻转“这条低分偏好哪条轨”的列 `argmin` 顺序，让 `Lost` 轨/邻近轨抢走本属于别人的低分并连锁错位——**今后不要在混池互最近邻架构里靠降代价救援，必须改匹配池隔离结构**。
  2. **`min_track_len=3`（严格出生确认）确实跨域降 IDSW**：M 池总 IDSW 从 805 降到 **701～729（−9~13%）**，D 池 IDSW 也严格下降（如 `off_l3_w00` 到 **1453**，−67）。代价是晚 1 帧确认输出导致早期 HOTA 微降。
  3. 综合最好的 **`lin_l3_w05`**（`min_track_len=3` + `no_app_on_low=False` + `w_angle=0.05`）在 D 池大幅追近 TrackTrack：COMBINED HOTA **47.746**（等权 **44.929**，比锚点 **+0.792**）、IDF1 **48.584**、AssA 33.091、IDSW **1470**（−50）、Frag 3027（−115），**把对 `tt_mot_fixed` 的 HOTA 差距从 −1.774 缩小到 −1.046、IDF1 差距从 −1.62 缩小到 −0.41**（M 池总 IDSW 也降到 729）；**但未过 `d2`（D 折胜仍 3/5）、`m1`（M mean HOTA −0.084）、`m3`（M 最差 A2 −0.28）**，因此**不是合格盲测候选，严禁直接拿去跑盲测池或旧暴露集**。

---

# 第五次交接（2026-12-24 早些时候，历史记录：勘误与尺度动力学预注册；最新阵地状态见顶部第六次交接）

## 0. 一句话结论与覆盖声明

- **覆盖声明**：下方第四次交接第 3 节以及本文其他位置出现的“Round-2 DanceTrack 盲测我方 HOTA 以 +0.019 险胜 `tt_mot_fixed`、仅 IDSW/Frag 落后”的结论**已作废**。原因是原盲测给 `tt_mot_fixed` 误传 `data_path="MOT17"`，关掉了官方在 DanceTrack 上必开的 `track.py:92` New/Lost 宽高速度清零分支（详见 [设计](mot-v2-tracker-design.md) 0.3.2 §12）。
- **修正后真相（tracker-only，25 序列 DanceTrack val `full` COMBINED，同缓存输入）**：我方冻结 `cm_r2frozen`（48.375 HOTA / 34.056 AssA / 50.148 IDF1 / 1826 IDSW / 4152 Frag）**未重跑、未改参**；修正后的 `tt_mot_fixed` 为 **48.718 HOTA / 34.257 AssA / 50.762 IDF1 / 1605 IDSW / 3459 Frag**。我方相对它 HOTA **-0.343**、AssA **-0.201**、IDF1 **-0.614**、DetA **-0.588**、MOTA **-0.343**、IDSW **+221**、Frag **+693**——**七项指标全部落后**，DanceTrack 本集 P3 子项未过，总体产品 P3（进入 `ai/` + `rust/`）**仍不触发**。
- 修正后的 `tt_mot_fixed`（MOT 固定阈值 `0.6/0.7/0.7` + 官方 Dance 尺度速度清零，未在 DanceTrack 调参）甚至在**全部七项指标上胜过 `tt_dance` 官方预设**（48.241 / 33.999 / 50.611 / 2033 / 3763 等）。后续对标必须把“官方 Dance 分支开启的 TrackTrack”当真实强对手。

## 1. 本次代码改动（未 commit）

- 仓库内：
  - `benchmark/run_mot_v2_official_baselines.py`：`default_jobs` 的 TrackTrack `tt_params` 新增 `"dataset": "MOT20" if mot20 else "MOT17"`（保留原 `data_path`）。
  - `tests/test_mot_v2_external_runner_semantics.py`（新增 15 项测试）：覆盖纯函数解析与防呆；import 副作用在**干净子进程**检查（遵守 `AGENTS.md` 与 `tests/_runtime_checks.py` 契约），不依赖全套件 import 顺序；无 G: 盘时 runner 用例 skip、`default_jobs` 用例照跑。
- 仓库外沙箱（不进 git，注意备份/同步）：
  - `G:\基准测试\_external_trackers\runner\run_external_more.py`：新增纯函数 `resolve_tracktrack_data_path(params, seq_name)` 与 `resolve_tracktrack_post_filter(params, effective_data_path)`。
    - 三级优先级：显式 `dataset`（`dataset_param`，与序列名所属数据集冲突或非法值抛 `ValueError`）→ 显式 `data_path`（`legacy_data_path`，100% 保留历史 spec 复现）→ 按 `seq_name` 官方默认（`seq_name_default`，不再硬编码 `"MOT17"`）。
    - 默认 `post_max_aspect`：显式值优先；未传时 MOT 系 `1.6`、DanceTrack `None`（不过滤）。
    - `run_meta.json` 的 `stats[seq_name]` 新增 `data_path`、`data_path_source`、`dance_scale_vel_zero`、`post_max_aspect` 审计字段。
    - `DEVIATIONS["tracktrack_official"]` 文案同步更正。

## 2. 预注册、证据与复现入口

- **勘误预注册（先写后跑，`open('x')` 不可覆盖）**：`G:\基准测试\_mot_v2_runs\specs\round2_dancetrack_tt_mot_fixed_branch_erratum_prereg.json`
  - 写入时间 UTC `2026-12-24T09:43:16Z`；SHA-256 `E7BC0401AD8BB05810B36700B0F54D947E715B66883C6C682905111B6C896449`。
- **原盲测保护快照**：`G:\基准测试\_mot_v2_runs\specs\round2_dancetrack_original_blind_sha256_before_erratum.json`（271 个文件 SHA-256）。
- **新复评目录（唯一有效勘误结果）**：`G:\基准测试\_mot_v2_runs\round2_dancetrack_tt_mot_fixed_erratum\`
  - 编排脚本：`run_erratum.py`（用 `run_grid` 跑 `jobs=[tt_mot_fixed]` + `reuse` 四个原 `trackers/<tag>`，拒绝覆盖重跑）。
  - 结果：`erratum_report.json`（含判据、逐序列 Δ、全部哈希核验结果）、`final_erratum_report.md`、`metrics.json`（与原盲测同 schema）、`ranked_summary.json`、`leaderboard.md`、`grid_spec.json`。
- **已实测通过的核验**：
  - 复用 4 方 × 25 序列共 100 个 txt 与原盲测逐字节相同；其 `combined` 与 `per_sequence` 指标与原 `metrics.json` 零差异相等；
  - 原盲测 271 个文件与原预注册 SHA-256 全部未变；
  - 旧参数 200 帧负对照冒烟在原环境（cwd=runner、线程=1）与 `run_grid` 环境（cwd=仓库）下均与原输出 636 行完全一致；
  - 全套件 `venv\Scripts\python.exe -m pytest tests/` 实测 **2232 passed, 2 skipped**。`ai/`、`rust/`、golden 未改。

## 3. 下一步纪律与最高价值方向（覆盖下文一切冲突建议）

1. **严禁回头刷已暴露集合**：DanceTrack val、MOT17 `half_val`、MOT20 一律不得因本次勘误或任何新想法去改我方参数重刷。原 `cm_r2frozen` 输出与两次预注册永久只读。
2. **官方提交与“全球第一”口径**：
   - 当前所有优势/劣势数字都是 **tracker-only**（无 AFLink/`gb_interp`，`dets_95=dets`），**不能与官方 leaderboard 比名次**。要冲官方 test 榜，需单独规划“系统完全体赛道”（检测器/候选池 `dets_95`/ReID/后处理属性全部显式标注）与“纯在线口径赛道”。
   - MOT20 官方 test 渠道为 [CodaBench 10050](https://www.codabench.org/competitions/10050/)（活跃、24h 间隔、八序列 zip，**必须用户明确授权才上传**）；MOT17 官方现行渠道仍需独立核验，不能从 MOT20 外推。
3. **下一轮方法迭代需要的干净验证资产（本机现状）**：MOT17 train（两半均已暴露）、MOT20 train 4 序列、DanceTrack val 25 序列 GT 均已暴露。真正的一次性盲测需要**未暴露外部数据**：DanceTrack `train`（官方 GT 公开，本机尚未下载；若用于调参则必须另留盲测集）或 SportsMOT val 等新场景。下载与建缓存属于独立工程，先写协议与预注册再跑。
4. **候选 dev 假设（只在允许的 dev 上消融）**：
   - **New/Lost 期尺度速度处理解耦**：TrackTrack 的 Dance 分支仅对 `track.py:92` 做一处改动就让 `tt_mot_fixed` HOTA +0.362、AssA +0.516、IDF1 +0.637。我方 `ScaleDampedKalman` 对 `vlogw/vlogh` 与像素速度共用 `tau = vel_tau_sec * fps`（`vel_tau_sec=5.0` → 100~150 帧，单帧衰减约 1%），`miss_count` 只放大 Q 的位置方差、不衰减尺度速度；`ConsensusMotTracker` 对 New/Lost 统一 `predict` 不清尺度速度。可在 **dev** 上 clean-room 验证“New/Lost 状态相关的 log 尺寸速度阻尼/不确定度增长”假设，但必须到未暴露外部集一次性验收。
   - **连续性与低分找回**：我方修正后在 DanceTrack 的 `Frag` 比 TrackTrack 修正版高 693（4152 对 3459）、IDSW 多 221，在 MOT20 则是固定阈值切掉召回导致 DetA/IDF1 输。可在 dev 上围绕确认前容错、`low_conf_mode="two_stage"` 与 Lost 重关联代价做机制消融，禁止拿 DanceTrack 数字筛选配置。

## 4. 尺度动力学 dev 消融已完成（0.4.0，2026-12-24 晚，紧接勘误提交 `2a9be35` 后执行）

- **代码与测试（研究沙箱，默认全关）**：在 `benchmark/mot_v2_proto/kalman.py` 与 `consensus_tracker.py` 增加 4 个默认关闭的开关 `scale_q_unit_fix=False, scale_q_size_ratio=0.03, scale_vel_tau_sec=0.0, nonactive_scale_vel_zero=False`；`tests/test_mot_v2_consensus.py` 同步默认值契约，新增 `tests/test_mot_v2_scale_dynamics.py`（8 项测试，含 `np.array_equal` 逐位对拍、闭式矩阵公式、非死参数与子进程 import 守护）。产品 `ai/`、`rust/`、`visioncore/` 均不使用 `ScaleDampedKalman`，全程零改动。完整数学契约见 [设计](mot-v2-tracker-design.md) 0.4.0 §3.4.1 与 §13。
- **重大底层发现（量纲 bug）**：原 `ScaleDampedKalman.predict` 把像素单位 `std_pos = q_pos_ratio*h_px*...` 赋给无量纲 `log w / log h` 的 Q 分量，导致尺寸通道 `K_size≈0.99988` 饱和、`P[lw,vlw]` 互协方差被抹平、尺度速度根本学不出来（纯数值仿真实测 `|vlogw|` 均值仅 `0.000021`，修 Q 后 `0.00576`、尺寸预测误差缩小 10.9 倍）。因此在旧 Q 下直接调尺度速度阻尼（`stau`）或清零尺度速度（`znon`）**都是死参数**。
- **预注册与范围**：`G:\基准测试\_mot_v2_runs\specs\scale_dynamics_half_dev_ablation_prereg.json`（UTC `2026-12-24T12:11:51Z` 先写后跑，SHA-256 `27AF2777C93C60CEBE95AD0561C74EFC44334E9C3254CC1D3E9AC207F64FAA8A`）。**只跑 MOT17 `half_dev` 五条件**（预裁半长缓存 + `gt_half_dev`），16 配置固定网格（8 格核心 2×2×2 + 8 格 `s_q` 灵敏度），**未触碰 `half_val`、MOT20、DanceTrack**。
- **锚点与完整性铁证**：锚点 `q0r030_s00_z0`（Round-2 冻结参数 + 新开关默认）35 个跟踪 txt 与 Round-2 **SHA-256 逐字节一致**，`combined` 与 `per_sequence` 指标与原 `metrics.json` **最大绝对差 0.0**；原参考文件与代码 pin 哈希未变。产物在 `G:\基准测试\_mot_v2_runs\scale_dynamics_half_dev_ablation\`（含 `integrity_report.json`、`selection.json`、`ranking.json`、`dev_ablation_report.md`、事后描述性归因 `posthoc_descriptive_analysis.json`）。
- **正式预注册结论（不可改写）**：**0 / 15 个非锚点配置通过全部 6 道 dev 硬门，`selection.json` 记录 `selected_tag=null`**。`no_escape` 条款生效：不放宽阈值、不追加网格、不改 dataclass 默认值、不拿这些配置去已暴露盲测集验证。
- **真实科学信号（供下一轮未暴露盲测准备参考，非本轮胜出）**：有 **5 个配置恰好只未过 `g1`（mean HOTA 增益 ≥ +0.20）这一条**，其余 5 条（G1/G2 CV 正增益、min A2 不降、IDSW 不增、AssA/IDF1 不降）全过。条件简单效应显示强协同：`znon` 在旧 Q 下效应 `+0.0001 HOTA`（死参数），在修 Q 下效应 **+0.330 HOTA / +0.618 AssA / +0.577 IDF1 / 总 IDSW -35**。其中最简两开关组合 **`q1r030_s00_z1`**（仅开 `scale_q_unit_fix=True` + `nonactive_scale_vel_zero=True`，不改 `stau`）相对锚点：mean HOTA **+0.1618**（53.1102）、min A2 **+0.130**、AssA **+0.223**、IDF1 **+0.392**、IDSW **-16**（805）、Frag **-155**（3499，低于锚点 3654，虽比纯 `qfix` 的 `z0` 高），CV G1/G2 分别 **+0.299 / +0.273**，在 `s_q ∈ [0.015, 0.06]` 内方向稳健——但增益幅度就是没到 +0.20，**不能称为“本轮通过配置”**。
- **测试状态**：代码 pin 前与全部文档完成后，两套状态的全套件 `venv\Scripts\python.exe -m pytest tests/` 实测均为 **2240 passed, 2 skipped**。严禁直接把 `q1r030_s00_z1` 拿去 `half_val`/MOT20/DanceTrack 验证（已暴露）；下一步若要推进该方向，必须先获取**从未暴露的外部数据**并分清 dev 与一次性盲测角色、另写预注册。

---

# 第四次会话交接（2026-12-24，历史记录；其中 `tt_mot_fixed` 对比结论已被上方第五次交接勘误）

## Round-2 已完成：Step 1→3 全部执行，DanceTrack 盲测未过 P3 门

### 0. 官方评测渠道勘误（2026-12-24 复核）

- **MOT20 有现行官方 test 在线评测**：[CodaBench 竞赛 10050](https://www.codabench.org/competitions/10050/) 的 `Testing Phase` 为 `Current`、`end=null`。旧 MOTChallenge 网站存档不等于 MOT20 评测终止，此前泛化为“MOT20 无官方提交渠道”的说法作废。
- 官方规则：zip 根目录 `MOT20-01.txt`～`MOT20-08.txt`、每行 10 列；提交至少间隔 24 小时，建议一种方法设置只提交一次，服务器不得用于训练/调参。
- 后续只有在 train/dev 迭代、未暴露本地盲测与 P3 硬门全部通过后，才冻结并考虑 MOT20 test 官方提交；上传需用户明确授权，返回分数不得用于回头调参。MOT17 是否有现行官方渠道仍需独立核验，不能由 MOT20 外推。

### 1. 可核验状态与产物

- 分支 `codex/mot-v2-tracker`；产品代码 `ai/`、Rust 与 golden 未改。标准 `venv\Scripts\python.exe -m pytest tests/` 实测 **2217 passed, 2 skipped**。
- §E 两个后台缓存均已正常结束并逐一 `load_sequence` 验收：
  - DanceTrack val `yolo26s_i1280_c03`：25 序列、25,508 帧，ReID/GMC 完整，帧数与 `meta.seq_length` 一致；
  - MOT20 `public-uniform1`：4 序列、8,931 帧，ReID/GMC 完整，全部 `conf=1.0`。该缓存没有用于本轮选参或 DanceTrack 盲测。
- Round-2 预注册：`G:\基准测试\_mot_v2_runs\specs\round2_half_dev_selection.json`；完整结果：`G:\基准测试\_mot_v2_runs\score_calib_half_dev_round2\`（`ranking.json` / `selection.json` / `leaderboard.md` / 五条件分片评测）。
- 只在 `half_dev` 五条件完成 **1152 配置 × 5 条件**联合网格。选择门槛为最差 A2 HOTA≥50、双组 CV 相对 `Calib_def` 均正增益、五条件总 IDSW≤879；765 个通过最差分布门，267 个通过全部条件与双组 CV。

### 2. 冻结配置与 dev 结果

冻结 tag：**`h0.50_b0.65_l0.30_t0.38_m2_w0.35_a0.12`**。完整 dict 以 `selection.json` 为准，关键参数：`high=0.50 / birth=0.65 / low=0.30 / alpha=0.12 / tai_iou=0.38 / min_track_len=2 / w_app=0.35`，公共参数 `reid / K=1 / GMC on / ORU off / tai_app_exempt=0 / buffer=60`。

| 指标 | 结果 |
|---|---:|
| mean HOTA（五条件） | 52.948 |
| min HOTA（A2 四分布） | 51.624 |
| mean AssA / IDF1 | 61.566 / 63.367 |
| total IDSW（Calib_def=879） | 821 |
| G1 / G2 HOTA 增益 | +0.259 / +0.736 |
| A2_orig HOTA / AssA / IDF1 / IDSW | 53.046 / 61.301 / 64.210 / 159 |
| A1_orig HOTA / AssA / IDF1 / IDSW | 54.764 / 64.448 / 63.056 / 195 |

### 3. DanceTrack val 一次性纯净盲测（已完成，禁止重刷调参）

- 盲测预注册先于任何 DanceTrack tracking/eval 写入：`G:\基准测试\_mot_v2_runs\specs\round2_preregistration.json`，UTC `2026-12-24T07:10:06Z`。
- 结果目录：`G:\基准测试\_mot_v2_runs\round2_blind_dancetrack_val_full\`。25 序列 full，同检测框/OSNet/GMC；五个 tracker 的 25 份输出与 per-sequence 指标全部核验齐全。口径为 tracker-only，无 AFLink/gb_interp，`dets_95=dets`，不与官方 leaderboard 直接比较。

| tracker | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|
| 冻结 ConsensusMot | 48.375 | 34.056 | 69.101 | 50.148 | 78.652 | 1826 | 4152 |
| TrackTrack MOT fixed | 48.356 | 33.741 | 69.724 | 50.125 | 79.007 | 1539 | 3327 |
| TrackTrack Dance preset | 48.241 | 33.999 | 68.891 | 50.611 | 77.701 | 2033 | 3763 |
| BoT-SORT fixed | 45.105 | 30.345 | 67.439 | 45.484 | 77.302 | 1726 | 3016 |
| ByteTrack fixed | 39.640 | 25.743 | 61.397 | 43.920 | 75.468 | 1669 | 3344 |

相对同输入 HOTA 最佳 `tt_mot_fixed`，我方 HOTA/AssA/IDF1 只高 `0.019/0.315/0.023`，但 **IDSW 多 287、Frag 多 825**；对 `tt_dance` 的 IDF1 也低 0.463。因此 **未满足 P3“HOTA/AssA/IDF1 同时胜且 IDSW 更低”硬门，不进入产品双实现**。

### 4. 后续纪律（覆盖下文旧“下一步”）

1. 本轮 Step 1→3 已结束，不再执行下文 §F 的旧待办，也不要重复启动已完成的缓存/网格/盲测。
2. DanceTrack val 已暴露一次，之后只能作确认性证据；**严禁根据本轮结果在 DanceTrack、`half_val` 或 MOT20 上回头调参重刷**。若继续研究，只能在允许的 dev 数据上提出新假设，并引入新的未暴露外部验证集。
3. 复用本轮结果时不得覆盖两份预注册、`selection.json` 或盲测目录。任何新配置必须写入新 run 目录并独立预注册。
4. 详细契约、结果表与维护指南已同步到 `docs/mot-v2-tracker-design.md` 0.3.0 §10–11 与 `PROJECT_BIBLE.md`。

---

# 第三次会话交接（2026-12-24，历史背景；冲突时以顶部第四次交接为准）

> 本节由最新一轮（承接 P1 盲测未通过之后）写入。**本节的最新结论覆盖下文旧条目中的冲突内容**（尤其是旧文档里“MOT20 公开 `det.txt` 被截断损坏”的旧结论已被官方 SHA-256 证据推翻，详见下文 §B）。完整接口与早期基线背景仍可参考下文 `docs/mot-v2-tracker-design.md`（0.2.0）和本文件后半部分。

## A. 交接时仓库与测试状态（已核验）

- 分支：`codex/mot-v2-tracker`。前序三笔提交为 `2c453cf`（Qt 动画生命周期与测试隔离修复）、`d62bcb2`（P0 收尾与 P1 消融/盲测）、`7f4e339`（错误地拒绝二值 score 的守卫——本轮已在代码和文档中修正）。本轮新增改动已做一次显式路径快照提交，最新提交号看 `git log -1`（不通过 `git add -A`）。
- **产品代码未动**：`git diff main --stat -- ai rust tests/golden` 为空（已实测验证为 0）。距离进入 P3 产品双实现仍须满足预先声明的盲测硬门槛。
- 上一轮结束时的完整套件成绩：`pytest tests/` 不加 `-X utf8` 实测 `2211 passed, 2 skipped`（Qt 原生崩溃已由 `2c453cf` 根治）。
- **本轮改动后的测试实测**：`venv\Scripts\python.exe -m pytest tests/test_mot_v2_bench_infra.py tests/test_mot_v2_score_calib.py tests/test_mot_v2_consensus.py -q` → **`33 passed`（2.52s）**；其中自标定+共识 `17 passed`。本轮改动后**尚未重跑全套 `pytest tests/`**（改动只涉及 `benchmark/` 沙箱与 opt-in 字段），下个会话请先跑一次标准全套件 `pytest tests/` 确认。

### 本轮新增/修改的文件（均已包含在本次交接快照提交中）
- 新增 `benchmark/mot_v2_proto/score_calib.py`：因果在线置信度分布自标定器 `CausalScoreCalibrator`（纯 float64 NumPy，无随机性，可移植 Rust）。
- 新增 `tests/test_mot_v2_score_calib.py`：6 个单测（opt-in 默认关闭、高低分分布自适应、因果先验、空帧与 reset 确定性、tracker 集成与分数压缩适应）。
- 修改 `benchmark/mot_v2_proto/consensus_tracker.py`：
  - `ConsensusMotConfig` 新增 opt-in 字段（默认值保证旧配置输出不变）：`score_calib_enabled=False`、`score_calib_bins=64`、`score_calib_half_life_sec=2.0`、`score_calib_alpha=0.05`、`score_calib_high_ratio=0.50`、`score_calib_birth_ratio=0.65`、`score_calib_low_ratio=0.35`、`score_calib_min_thr=0.05`、`score_calib_max_thr=0.90`（注意字段名 `score_calib_high_ratio`/`birth_ratio` 的物理含义是 **沿两簇均值连线 `[μ_low, μ_high]` 的位置系数 `high_pos`/`birth_pos`**，不是绝对阈值乘子！）。
  - `reset()` 初始化 `self._score_calib`（关闭时为 `None`）与 `self._eff_high/_eff_birth/_eff_low`；`update()` 每帧写入有效阈值并用 `_eff_high/_eff_low` 划分高低分池；`_birth` 用 `self._eff_birth`。
- 修改 `benchmark/build_mot_v2_caches.py`：撤销对官方二值 score 列抛 `ValueError` 的错误守卫，改为 `inspect_public_conf_scores`（只拒绝 NaN/inf，返回审计 dict）与 `validate_public_conf_scores`（兼容包装，返回 dict）；新增 `remap_public_conf_rows(rows, target_conf)` 和 CLI `--binary-conf-as <float>`，并在 `meta.json` 与 `source_fingerprints` 记录 `conf_is_binary_source` / `binary_conf_as`。**完整保留了前序会话修的断点续跑不删 `need=False` 目标 `gmc.npz` 修复和 OSNet 线程收敛参数 `--osnet-threads`**。
- 修改 `tests/test_mot_v2_bench_infra.py`：原 `test_public_conf_degenerate_binary_rejected` 改为 `test_public_conf_binary_official_audit_and_remap`（验证官方二值不抛错、NaN/inf 拒绝、统一映射保框保坐标）。
- 修改 `PROJECT_BIBLE.md`：把前序“MOT20 公开 `det.txt` score 被截断（已加拒绝守卫）”的错误表述改为官方原生二值标记的勘误说明（顺手清理了该行原有的 `，，` 双逗号）。

## B. 重大事实勘误：MOT20 官方公开 `det.txt` 二值列是官方原生格式（SHA-256 铁证）

前一轮 `7f4e339` 误以为本地 `MOT20 det.txt` 的第 7 列被 `int()` 截断成 `{0,1}`，写了 `INVALID_SCORES_QUARANTINE.md` 并在构建器里加了拒绝守卫。本轮从 MOTChallenge 官网直接下载 **`https://motchallenge.net/data/MOT20Labels.zip`** 做密码学与统计双重核验，结论是前一轮判断有误：

1. 下载的官方 zip 的 SHA-256 = `95decf629c332f80ace18024bf876996e6be89908ec593f05cda000270d6d9ad`，与第三方 `trackbench/mot20` 的 `build.json` 记录完全一致。
2. 官方 zip 内 `train/MOT20-{01,02,03,05}/det/det.txt` 与 `G:\基准测试\MOTChallenge\MOT20\train\` 下本地文件 **逐字节 SHA-256 全部相等**（如 `MOT20-01` 双方 SHA-256 均为 `c1760544d0ffb236...`，大小均为 421,558 B）。官方解压留存目录：`G:\基准测试\_official_mot20_labels\MOT20Labels\`。
3. 官方 `MOT20-01/det/det.txt` 第 7 列本来就是 `{0,1}` 标记（**0 占 65.4%，1 占 34.6%**，并非“97% 变 0”的截断形态）。对 GT person（`gt[:,7]==1, gt[:,6]>0.5`）做 IoU@0.5 匹配：
   - `col6==0` 组（8,243 框）：**召回 38.13%，精度 91.46%**；
   - `col6==1` 组（4,367 框）：召回 20.35%，精度 90.37%；
   - **两组精度都超过 91%**，忽略该列用全部框时总召回 **58.48%**、总精度 **91.08%**。若是 `int()` 截断，`0` 组不可能有 91% 精度。
4. 工程处理：保留原 `INVALID_SCORES_QUARANTINE.md` 不删改（留档），在旁边新增 `G:\基准测试\_mot_v2_cache\mot20\train\public-frcnn\OFFICIAL_SHA256_ERRATUM.md` 说明证据。构建代码已撤销拒绝守卫，新增 `--binary-conf-as` 显式统一映射。
5. **新的干净 MOT20 公开框缓存**：`G:\基准测试\_mot_v2_cache\mot20\train\public-uniform1`（全部官方公开框保留、`conf` 统一映射为 `1.0`、含全量 OSNet 特征与 GMC；构建用官方路径 `G:\基准测试\_official_mot20_labels\MOT20Labels\train\<seq>\det\det.txt`）。交接时该缓存正在后台构建（见 §E），完成后用 `public-uniform1` 做 MOT20 公开协议对比。注意统一 `conf=1.0` 后 ByteTrack 等高低分阈值跟踪器的低分段自然为空（退化为单阶段 IoU 匹配），这是官方二值分布下“纯框输入”的固有性质，对比时如实披露即可，不算 bug。

## C. P1 盲测落盘子指标的再分析（本轮从 `pedestrian_detailed.csv` 和原始缓存实测得出）

盲测 `metrics.json` 里的整体 HOTA 掩盖了核心病因，拆解后非常清晰：

1. **MOT20 私有盲测（`p1_blind_mot20_full_B2_private`）**：我方 `cm_A2_LOCKED` 对比 TrackTrack MOT20 预设 `tracktrack_official_osnet`：
   - CLEAR：`FP` 我方 **24,866** 比对手 **29,867** 还少 5,001 个！但 `FN` 我方 **835,689** 比对手 **790,256** 多出 **45,433** 个；TrackTrack 比我们多输出的框中约 **90% 是真实命中**（多 45,433 TP、只多 5,001 FP），所以 MOTA 被 FN 拉低（24.08 vs 27.63）。
   - HOTA 子指标：我方 `AssRe` **46.60** 赢对手 **43.75**（+2.85）、IDSW **892** 赢 **1035**；但 `DetRe` **20.14** 输 **23.28**（-3.14）、`AssPr` **70.70** 输 **76.09**。
   - **根因是置信度标定漂移把真框饿死**：实测 YOLO26s 在 MOT20（`yolo26s_i1600_c03`）上的原始检测召回/精度为：`conf>=0.05` → 召回 **54.30%** / 精度 74.83%；`conf>=0.10` → **45.71% / 80.78%**；`conf>=0.20` → **33.76% / 85.12%**；`conf>=0.30` → **25.38% / 87.39%**；`conf>=0.50` → 召回只有 **14.95%**。而我们从 MOT17 锁死的 `track_high=0.45, birth=0.5` 让跟踪器**只能在最高那 15% 框上建轨**！TrackTrack 的 MOT20 预设 `det_thr=0.4, init_thr=0.4, match_thr=0.55` 门低得多（对比之下 BoT-SORT/ByteTrack 默认 `0.6` 在 MOT20 上 DetA 只有 11.8%）。
2. **A2 `half_val`（`p1_blind_a2_half_val_locked`）**：我方 `cm_A2_LOCKED` 对 TrackTrack `a2tt_d40_i50`：
   - 我方 `FP` **5,181** 比对手 **7,344** 少 29%（所以 MOTA **+2.30**、IDF1 **+0.62** 赢），LocA 也赢（82.26 vs 81.86），IDSW 赢（134 vs 172）；但 `DetRe` 低 **2.02**（49.92 vs 51.94）、`AssPr` 低 **1.33**（78.47 vs 79.80）、`Frag` 略高（585 vs 544）。属于“高精度低召回”体质，不是滤波器定位差。
   - 对手 dev→val 自身也会掉分：A1 `offbo_bt_buf120` dev 54.89 → val 52.49（-2.40），我方 A1_LOCKED dev 55.17 → val 51.92（-3.25），超额过拟合落差实际约 -0.85 HOTA（`oru_enabled` 有贡献）。
3. **ORU 实现存在代码缺陷，后续迭代保持关闭（`oru_enabled=False`）**：`consensus_tracker.py::_apply_matches` 里虚拟观测写的是 `vobs = 0.5 * (tr.last_obs + tr.kf.current_xyxy())`，只是固定 0.5 混合旧观测与当前预测框，**并没有往真实新观测 `box` 插值**，不是真正的线性插值回放，因此会破坏运动状态（与 `MOT17-13` 崩掉一致）。

## D. 本轮创新：因果在线置信度自标定 `CausalScoreCalibrator` 与已完成的扰动实验

### D.1 算法机制（`benchmark/mot_v2_proto/score_calib.py`）
- 维护 64 个 `[0,1]` 分箱的指数衰减置信度直方图（半衰期默认 `2.0s`，按 `fps` 与 `dt` 换算衰减系数 `0.5 ** (dt/(half_life*fps))`）。
- 用 Otsu 最大类间方差找分割点，计算**低分簇均值 `μ_low`（噪声尾水平）与高分簇均值 `μ_high`（目标置信水平）**作为两个锚点（退化单簇时回退为均值的 0.85/1.15 倍并保护区间）。**不直接把 Otsu 谷底当 `track_high`**（测试发现谷底太低，两个分布的谷底都会落在 ~0.12 而失去区分）。
- 按相对位置取门限：`track_high = μ_low + high_pos*(μ_high-μ_low)`、`birth = μ_low + birth_pos*(μ_high-μ_low)`、`track_low = track_high * low_ratio`；对三者的平滑值做 EMA（默认 `alpha=0.05`），再保证 `low < high <= birth` 的严格排序与 `[min_thr, max_thr]` 限幅。
- **严格因果**：第 `t` 帧的阈值只用 `t-1` 及以前统计出的直方图计算，随后才把第 `t` 帧的检测分数写入直方图（仅第 1 个非空帧用自身播种初始化）。纯 float64 数组操作，易在 Rust 侧逐位对齐。

真实序列上自动收敛出的阈值示例：
- A1 公开 FRCNN `MOT17-02`：稳定在 `track_high≈0.60, birth≈0.72, track_low≈0.21`；
- A2 私有 YOLO26s `MOT17-02`：自动降到 `track_high≈0.38, birth≈0.46, track_low≈0.13`。

### D.2 已完成的 `half_dev` 分数扰动实验（全部跑完，结果与脚本已落盘）

实验设计：只用 MOT17 `half_dev`（每条序列前 50% 帧，跟踪器也只跑前半段，因果上与连续运行到 `half_dev` 边界逐字节一致；**没碰 `half_val` GT**）。对检测框 `xyxy`、外观 `feat_reid`、GMC 保持不变，只对 `conf` 做 4 种保序变换：
- `orig`（原始分数）、`pow18`（`conf^1.8` 向下压缩分数，模拟 MOT20 式低分分布）、`lin06`（`0.6*conf` 线性缩小）、`pow06`（`conf^0.6` 抬升低分噪声尾）。
- 所有跟踪器在 4 种变换下都用**各自同一套固定全局参数**（模拟换检测器时不重新调参）。落盘位置：
  - 汇总 JSON：`G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\summary.json`
  - 可复现驱动脚本（含 `__main__` 保护）：`G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\run_score_calib_dev_exp.py`
  - **已经建好的 5 组临时缓存可直接复用，不需要重建**：`G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\cache_A2\{orig,pow18,lin06,pow06}` 和 `cache_A1\orig`（注意这些缓存本身只含前半段 `seq_length=H`，跑 `mode='full'` 即可，GT 用 `G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\gt_half_dev`）。
  - 对应 TrackEval 输出和官方基线结果分别在 `trk_A2_*`、`ext_A2_*`、`trk_A1_orig` 等子目录下。

表中单元格格式为 `HOTA / AssA / IDF1 / IDSW`（所有配置均 `oru_enabled=False, gmc_enabled=True, proto_bank_size=1, appearance_source='reid', track_low_thresh=0.1, min_track_len=3, track_buffer=60`）：

**A2 私有检测（`yolo26s_i1440_c03` 前半段）**：

| 配置 | `orig` | `pow18`（压缩） | `lin06`（×0.6） | `pow06`（抬升） | 四分布 HOTA 均值 |
|---|---|---|---|---|---|
| `Fix_06_07`（固定 0.6/0.7） | 50.44 / 63.46 / 59.64 / 63 | 41.49 / 61.51 / 45.12 / 42 | **0.00（零输出）** | 52.62 / 61.24 / 63.72 / 157 | 36.14 |
| `Fix_045_05`（原分布手调最优 0.45/0.5） | **52.93** / 62.24 / 64.76 / 134 | 49.91 / 63.02 / 59.36 / 64 | 39.52 / 62.10 / 41.94 / 34 | 50.53 / 56.42 / 60.55 / 293 | 48.72 |
| `Fix_03_04`（固定 0.3/0.4） | 51.70 / 58.34 / 62.36 / 217 | 51.49 / 61.85 / 62.73 / 129 | 51.32 / 62.51 / 62.03 / 93 | 48.08 / 53.36 / 56.90 / 495 | 50.65 |
| **`Calib_def`**（默认自标定 0.50/0.65/0.35） | **52.76** / 61.26 / 64.17 / 162 | **50.67** / 61.22 / 61.74 / 121 | **52.56** / 60.61 / 63.95 / 160 | **51.81** / 58.44 / 62.46 / 223 | **51.95** |
| `Calib_h35_b55`（0.35/0.55） | 51.80 / 58.45 / 62.98 / 227 | **51.72** / 61.12 / 63.44 / 142 | 51.84 / 58.40 / 62.78 / 226 | 50.91 / 57.24 / 61.12 / 314 | 51.57 |
| `Calib_h65_b8`（0.65/0.80） | 52.29 / 61.78 / 64.03 / 128 | 49.68 / 61.94 / 59.78 / 89 | 52.47 / 62.08 / 64.49 / 122 | 52.35 / 60.13 / 63.47 / 171 | 51.70 |
| 官方原版 `ext_tt`（TrackTrack 默认 0.6/0.7 未按 A2 调） | 50.50 / 62.72 / 59.24 / 79 | 41.50 / 61.64 / 44.94 / 52 | **0.00（零输出）** | 52.09 / 59.54 / 62.74 / 182 | 36.05 |
| 官方原版 `ext_bo`（BoT-SORT GMC+OSNet 默认 0.6） | 49.67 / 60.84 / 58.46 / 115 | 41.45 / 61.93 / 44.66 / 63 | **0.00（零输出）** | 52.46 / 60.09 / 62.56 / 202 | 35.89 |

（另测过 `Calib_2stage` 与 `Calib_h35_2stage`：在 `second_iou_min=0.3` 下整体略低于 `Calib_def`，数值见 `summary.json`。）

**A1 公开检测（`public-frcnn` 前半段）**：

| 配置 | `orig` | `pow18` | `lin06` | `pow06` |
|---|---|---|---|---|
| `Fix_06_07` | **54.57** / 64.31 / 62.96 / 176 | 53.93 / 63.51 / 62.23 / 151 | **0.00（零输出）** | 54.57 / 64.04 / 62.81 / 171 |
| `Fix_045_05` | 54.51 / 63.99 / 62.80 / 170 | 54.15 / 63.67 / 62.50 / 163 | **54.56** / 64.58 / 62.92 / 131 | 54.55 / 63.91 / 62.85 / 194 |
| `Calib_def` | 54.10 / 63.61 / 62.41 / 173 | 53.92 / 63.55 / 61.96 / 149 | 53.92 / 63.50 / 62.27 / 161 | **54.58** / 64.29 / 62.96 / 172 |
| `Calib_h65_b8` | 54.08 / 63.76 / 62.41 / 151 | 54.02 / 63.86 / 61.92 / 113 | 53.77 / 63.55 / 62.21 / 140 | 54.60 / 64.47 / 62.93 / 151 |
| 官方 `ext_tt`（orig） / `ext_bo`（orig） | `ext_tt`: 53.96/62.96/61.97/186；`ext_bo`: **54.54**/63.61/62.67/263 | — | — | — |

### D.3 从扰动表得出的关键判断
1. **自标定抗标定漂移已被证明非常有效**：在 A2 上，`Calib_def` 四分布 HOTA 为 `52.76 / 50.67 / 52.56 / 51.81`（均值 **51.95**、极差仅 2.09 HOTA）；相比之下原分布手调最优的 `Fix_045_05` 四分布为 `52.93 / 49.91 / 39.52 / 50.53`（均值仅 **48.72**、波动 13.4 HOTA），`Calib_def` 在四条件平均上**领先原分布手调固定阈值 +3.23 HOTA**，而官方默认阈值 TrackTrack/BoT-SORT 在 `lin06` 下直接**零输出**。
2. **还需弥合的小差距**：
   - A2 `orig` 上 `Calib_def` 的 AssA（61.26）略低于 `Fix_045_05`（62.24），IDSW 162 对 134 略高（即略偏召回、精度略散）；
   - A2 `pow06`（抬升噪声）下偏松的 `high_pos=0.35` 会放进噪声（IDSW 升到 314），而 `high_pos` 稍高（如 0.65 的 `Calib_h65_b8`）在 `pow06` 和 `pow18` 间更均衡但 `pow18` 略紧；
   - A1 上 `Calib_def` 比手调 `0.45` 固定点低约 0.45 HOTA（54.10 vs 54.51），仍需在 `half_dev` 上把比率/结构参数联合调好，争取**原分布也不输手调固定阈值、且跨分布波动最小**。
3. 注意 `ext_tt` 在 A2 上用默认 `0.6/0.7` 本来就偏低（50.50），正式对比必须同时放入**前序 P0/P1 在 `half_dev` 调好的官方对手参数**（A1 如 `offbo_bt_buf120`、A2 如 `a2tt_d40_i45` 等，结果在 `G:\基准测试\_mot_v2_runs\` 下前序网格目录里），不能只赢未调默认参数的对手。

## E. 交接时仍在后台运行的两个有限任务（留给下一个 agent 直接收割，切勿重复启动）

以下两个脚本都是**有限时长、写完自己退出**的正常任务（没有死循环、没有网络下载）。每个任务在进程列表里有两个 PID（venv `python.exe` 启动器 + 子进程实际 Python 解释器），不是重复运行！**交接会话特意让它们继续跑完**，下一个 agent 先看日志末尾判断状态：

1. **DanceTrack val 特征/检测缓存构建（GPU）**
   - 输出目录：`G:\基准测试\_mot_v2_cache\dancetrack\val\yolo26s_i1280_c03`
   - 日志文件：`$env:TEMP\build_dancetrack_cache.log`（本机展开一般为 `C:\Users\asus\AppData\Local\Temp\build_dancetrack_cache.log`）
   - 交接时 PID：`2440`（venv 启动器）与 `3484`（子解释器），跑到约 `dancetrack0073`。
   - 完成标志：日志末尾出现 **`ALL DONE in ...s`**，且 `meta.json` 中 `sequences` 长度为 **25**（DanceTrack val 共 25 序列、25,508 帧、20fps）。
   - 若已异常终止（日志无 `ALL DONE` 且 PID 已退出），断点续跑原命令：
     `venv\Scripts\python.exe -X utf8 benchmark/build_mot_v2_caches.py --dataset dancetrack --split val --gt-root "G:\基准测试\DanceTrack\val" --cache-root "G:\基准测试\_mot_v2_cache" --seqs all --modes private --imgsz 1280 --model models/yolo26s.pt --conf 0.03 --iou 0.7 --private-det-key yolo26s_i1280_c03 --with-gmc --osnet-threads 4`
   - **用途**：DanceTrack val 在 MotCore-V2 中**从未被任何一轮测试或调参碰过**，是留给我们的**纯净未暴露外部泛化盲测集**。只能用于冻结配置后的预注册盲测，**严禁在上面调参**。

2. **MOT20 公开框统一置信度缓存 `public-uniform1` 构建（纯 CPU）**
   - 输出目录：`G:\基准测试\_mot_v2_cache\mot20\train\public-uniform1`
   - 日志文件：`$env:TEMP\build_public_uniform1.log`（同 `C:\Users\asus\AppData\Local\Temp\build_public_uniform1.log`）
   - 交接时 PID：`12912`（venv 启动器）与 `13712`（子解释器），进度在 `MOT20-03`（`MOT20-01`、`MOT20-02` 已完成并通过 `load_sequence` 验证）。
   - 完成标志：日志末尾出现 **`PUBLIC-UNIFORM1 BUILD COMPLETE`**，且 `meta.json` 的 `sequences` 为 `['MOT20-01','MOT20-02','MOT20-03','MOT20-05']`、`has_reid=true`、`has_gmc=true`。
   - 脚本已备份在 `$env:TEMP\build_mot20_public_uniform1.py`（若临时目录被清理需重写：逻辑就是从 `G:\基准测试\_official_mot20_labels\MOT20Labels\train\<seq>\det\det.txt` 用 `load_mot_det_txt` 读全量框、`conf` 置 `1.0`、用 `BatchedOSNetExtractor(..., cpu_threads=2)` 算 `feat_reid`、GMC 复制自 `yolo26s_i1600_c03/<seq>/gmc.npz`，用 `save_sequence_cache`/`write_cache_meta` 原子写入）。

## F. 下一步精确执行方案（严格保持预注册与防过拟合纪律）

### Step 1（先做，10 分钟内）：确认环境与收割后台缓存
- 跑全套件 `pytest tests/`（不加 `-X utf8`）确认我们本轮小改动后依旧全绿；若出现与 P0.5 不同的新失败再单独排查。
- 检查 §E 两个任务日志：跑完则用 `load_sequence` 逐一验证 25 条 DanceTrack 序列和 4 条 `public-uniform1` 序列均可加载、帧数等于 `meta.seq_length`；没跑完就等它们跑完再动 GPU/重活。

### Step 2（只在 `half_dev` 上）：自标定比率与结构参数的多条件联合稳健选参（~1 小时）
- **数据范围硬约束**：只用 `half_dev`。直接复用 §D.2 已建好的 5 个前半段缓存（`cache_A2/{orig,pow18,lin06,pow06}` 和 `cache_A1/orig`），GT 用 `G:\基准测试\_mot_v2_runs\score_calib_half_dev_exp\gt_half_dev`（注意每个序列 GT 已裁为前 `H` 帧且帧号 `1..H`），跑 `mode='full'` 即可。
- **搜索维度**（保持 `oru_enabled=False`、`score_calib_enabled=True`、`gmc_enabled=True`）：
  - 自标定位置系数 `score_calib_high_ratio`（即 `high_pos`）∈ `{0.40, 0.45, 0.50, 0.55}`、`score_calib_birth_ratio`（即 `birth_pos`，控制出生严格度）∈ `{0.65, 0.75, 0.85, 0.95}`（`birth_pos >= high_pos` 时门槛关系自然正确；也可测试 `high_pos≈0.45` 稍松匹配 + `birth_pos≈0.8` 严出生的组合——经典“匹配松、出生严”往往能同时压低 IDSW 和 FN）；
  - `score_calib_low_ratio` ∈ `{0.30, 0.35, 0.45}`；
  - 结构参数少量联合：纯 IoU TAI 阈值 `tai_iou_thresh` ∈ `{0.38, 0.45, 0.55}`（前序 P1 已证明 `tai_iou_thresh` 本身在 A2 有正效果，外观豁免 `tai_app_exempt_sim` 固定 `0.0` 不再浪费时间）、`min_track_len` ∈ `{2, 3}`、`w_app` ∈ `{0.35, 0.5}`、`proto_bank_size` 先用 `1`（多原型未证有效）；
  - 平滑参数 `score_calib_alpha` ∈ `{0.05, 0.12}`（防止分数突跳）。
- **预先写死的选参目标（先声明公式再跑网格，避免看着结果改目标函数）**：对每个候选计算 5 个条件（`A2_orig, A2_pow18, A2_lin06, A2_pow06, A1_orig`）的 HOTA/AssA/IDF1/IDSW，选择 `mean_HOTA_5cond` 高且 `min_HOTA_A2_4tf` 不低于约 50、且 IDSW 不过高的帕累托前沿候选；**并用 `half_dev` 内的序列级交叉验证复核**（例如把 7 个 dev 序列分成两组 `{02,05,09,11}` 与 `{04,10,13}` 分别看两组上的均值增益是否同向为正，只选两组都稳的配置，防止单一 dev 序列过拟合）。
- 选参时对照的对手要包含**在 `half_dev` 上调优后的官方强基线**（A1 `offbo_bt_buf120` dev 54.89；A2 `a2tt_d40_i45` 等），而不只是默认 `0.6/0.7` 对手。

### Step 3：冻结配置 + 写预注册文件后，一次性盲测（绝不回头调参）
选出 1~2 个冻结配置后，**先把配置、对手选择规则、预注册时间（UTC）写入 `G:\基准测试\_mot_v2_runs\specs\round2_preregistration.json`**，然后按顺序执行：

1. **纯净未暴露盲测 A：`DanceTrack val`**（25 序列全量 `full`，GT 在 `G:\基准测试\DanceTrack\val`，缓存用 §E 建好的 `dancetrack/val/yolo26s_i1280_c03`）：
   - 我们的 tracker：严格使用预注册冻结的同一套全局参数（跑 `ConsensusMotTracker`；`track_low_thresh` 在自标定下由 `_eff_low` 接管）。
   - 对手在**同一批检测框、同一份 OSNet、同一份 GMC**上跑（用外部沙箱 runner + 本机 Ultralytics 参照均可，标签注明来源）：
     - 官方 TrackTrack 官方公布的 DanceTrack val 预设（源码 `set_parameters` 已核实）：`det_thr=0.6, init_thr=0.6, match_thr=0.8, tai_thr=0.55, min_len=3, min_box_area=100, max_time_lost=40`（DanceTrack `fps=20`，`run.py` 设 `max_time_lost=frameRate*2=40`），并且**必须传 `data_path="DanceTrack/val"`**——因为官方 `track.py:92` 有 `if self.state != TrackState.Tracked and 'Dance' in self.args.data_path:` 分支，`data_path` 不含 `"Dance"` 会少掉它针对舞蹈场景的清零 `w/h` 速度逻辑！
     - 同时跑一组**官方 TrackTrack MOT 固定全局参数**（如 `det=0.4, init=0.45` 或 `0.6/0.7`）和官方 BoT-SORT（`cmc_method='cache'`, `app-source=reid`, `track_buffer=30`）与 ByteTrack 官方参数作为未按 DanceTrack 调参的统一全局对照，分表清晰标注预设来源。对手同样**禁止在 DanceTrack val 上调参**。
   - TrackEval 调用参数：`benchmark="DanceTrack", split="val", mode="full"`，`gt_dir=Path(r"G:\基准测试\DanceTrack\val")`，用 `benchmark/mot_v2_eval.py` 的 `run_trackeval_for_tags`（不要改原始 GT 目录）。报告 HOTA/AssA/DetA/IDF1/MOTA/IDSW 并判定是否全面胜过同输入最佳对手。
2. **纯净未暴露盲测 B（公开协议辅助）**：MOT20 `public-uniform1`（4 序列 `full`），我方与官方基线同一输入跑一遍（结果连同“官方公开列为二值标记已统一映射为 1.0”说明一起报告）。
3. **已暴露一次的确认性复测（只能作次要证据，必须标注“非首次纯净盲测”）**：MOT17 `half_val`（A1 公开 / A2 私有）与 MOT20 私有 `full`（`yolo26s_i1600_c03`）。
   - 预期验证假设：MOT20 上自标定器应自动把 `track_high/birth` 降到 `~0.15~0.3` 的目标簇区间，把此前饿死的 ~45,000 个 TP 补回来（同时保住我方原有的低 FP、`AssRe` 与 `IDSW` 优势），看它能否在 MOT20 私有复测中从“只赢 AssA/IDSW”变成同时赢 HOTA/AssA/IDF1。
   - **严格纪律**：如果这轮仍未过 P3 硬门，就如实记录负结果，**禁止在这些集合上继续调参重刷**。后续若还要干净盲测，需再引入新的未暴露外部数据集（例如 `hf-mirror` 上 SportsMOT 的公开 GT、或 KITTI tracking 公开训练标签）。
4. 全部设计文档与 `PROJECT_BIBLE.md` 同步：在 `docs/mot-v2-tracker-design.md` 增补本轮“二值 score 勘误 + 自标定方法契约 + `half_dev` 扰动实验结果 + DanceTrack/复测结果”，提交用显式路径 `git add`（用户未跟踪的模型权重与 `.mavis/` 永远不提交），遵守 `<type>(<scope>): <summary>` 格式。

---

以下为早期交接与 P1 交接记录（保留作完整历史与接口参考；与上方最新快照冲突时以上方为准）。

# MotCore-V2 跟踪器超越计划 — 会话暂停交接快照（Handoff）

> **日期**：2026-12-23  
> **分支**：`codex/mot-v2-tracker`（从本地 `main` 的 `e8cb5a1` 切出；`main` 未做任何提交或文件修改，`main` 原本领先 `public/main` 1 个 MIT 许可证提交）  
> **配套主设计文档**：`docs/mot-v2-tracker-design.md`（接口、缓存格式、协议契约、基线审计）  
> **目标**（用户明确指定）：对现有 Track 多目标跟踪器进行改进、迭代与创新，在 **MOT17 / MOT20 上超过全部开源强跟踪器**；最终仍需遵守仓库 **Python（`ai/`）与 Rust（`rust/omintrack`）双实现等价契约** 和实时部署要求。

---

## 2026-12-24 续作更新（当前有效状态，优先于下方 2026-12-23 历史快照阅读）

> 下方 `§0～§7` 保留 2026-12-23 暂停时的原始交接快照用于追溯，其中部分结论已被本轮受控实验推翻或更新，**凡冲突处一律以本节和 `docs/mot-v2-tracker-design.md`（0.2.0）§3、§6～§9 为准**。最新分数只引用本地实测评测目录，绝不外推 MOT17 test。

### A. P0 执行状态（2026-12-24）

| P0 项 | 状态 | 产物与关键结论 |
|---|---|---|
| P0.1 修 2 个错误断言 | ✅ 完成 | `tests/test_mot_v2_consensus.py` 全绿；注意交接建议的 `cost3` 在 `reduce_step=0.05` 下也不接受 `0.68`，实际改用轮次可分矩阵 `cost4` 精确锁定降阈值行为，未改算法 |
| P0.2 导出与接入并行消融器 | ✅ 完成 | `benchmark/mot_v2_proto/__init__.py` 导出共识类；`run_mot_v2_ablation.py` 支持 `tracker_type="consensus_mot"`；带合成间谍分发测试 |
| P0.3 续跑 MOT20 缓存 | ✅ 构建与结构验收完成；⚠️ public 上游 score 截断已隔离 | 私有 `yolo26s_i1600_c03` 4 序列全部完整可用（连续 YOLO score）；`public-frcnn` 框坐标正常但上游 `det.txt` score 被整数截断成纯 `{0,1}`（`score==1` 框只覆盖 3.69% GT 召回），B1 公开框评测数字作废并已在缓存/结果目录写 `INVALID_*` 警告；新增 `validate_public_conf_scores` 守卫杜绝再次生成纯 0/1 置信度缓存 |
| P0.4 高分辨率基线榜与对手补网格 | ✅ 完成 | 新增仓库内 `benchmark/run_mot_v2_official_grid.py`（支持断点 `resume`、`reuse` 全序列输出只读复用并统一重评 TrackEval、Pareto 前沿）。A2 面板 + 69 新网格（共 74 标签）与 A1 39 新网格 + 24 复用（共 63 标签）全部完成 |
| P0.5 全套件原生崩溃核查 | ✅ 根因定位并修复 | 推翻交接“纯 GC 时机”猜测（`gc.disable()` 后仍崩）。真实原因是模块中途析构 `QGuiApplication` 叠加 `gui/animations.py` 回调解引用已析构 C++ 对象 / 延迟定时器重启死对象。修复后标准 `pytest tests/` 无原生崩溃全绿（详见 `docs/qt-animation-lifecycle-safety.md`） |

### B. 更新后的官方 dev 最强基线标尺（`half_dev`，TrackEval COMBINED）

- **战场 A1（`public-frcnn` 公开检测 + OSNet + GMC）**：补跑 `track_buffer=90/120/150` 后，原标尺 `offbo_bt_buf60`（HOTA 54.54）已被 **`offbo_bt_buf120` = HOTA 54.89 / AssA 64.40 / DetA 47.03 / IDF1 63.16 / MOTA 51.87 / IDSW 257** 取代！目录 `G:\基准测试\_mot_v2_runs\official_a1_global_tuning_v3_half_dev`。后续 A1 盲测/盲测引用必须同时带上 `offbo_bt_buf120`（不可只拿旧 54.54 当对手天花板）。
- **战场 A2（`yolo26s_i1440_c03` 私有高分辨率 + OSNet + GMC）**：
  - 未调参面板（`baselines_yolo26s_i1440_half_dev`）最高只有 TrackTrack 默认 **HOTA 50.50 / IDSW 79**（BoT-SORT GMC+OSNet 49.61）。**原因不是分辨率没用，而是 FRCNN 默认阈值错配 YOLO26s 置信度**：A2 在 `conf>=0.1` 时原始检测匹配真阳性 39,999（DetRe 59.59%），比 A1 多 +7,880 个，但按 `conf>=0.6/0.7` 召回掉到 39.07%/32.42%。
  - **全局调优后的 A2 最强对手标尺是 `a2tt_d40_i45`（TrackTrack 全局 `det_thr=0.4, init_thr=0.45`）= HOTA 52.49 / AssA 59.22 / DetA 47.05 / IDF1 63.38 / MOTA 48.59 / IDSW 187**。目录 `G:\基准测试\_mot_v2_runs\official_a2_yolo26s_i1440_tuning_half_dev`。

### C. P1 原型消融与预注册盲测结论（重要：P3 未触发，不要直接做产品落地）

1. **V2 最坚实的正资产是“共识剥离 + GMC”本身**：同代价矩阵下 `consensus_peel` 相对 `hungarian` 在 A1 默认点 +1.85 HOTA、IDSW 164 对 273；在 A2 校准锚点上更是 +3.15～3.57 HOTA，IDSW 从 426 降到 ~114–128。GMC 在 A1/A2 分别贡献约 +0.69 / +1.26 HOTA。
2. **TAI 外观豁免与多原型外观库在本轮未测出正增量（负结果，务必接受）**：
   - 默认 `tai_iou_thresh=0.55` 时 TAI 在 A1（公开框自带 NMS）**完全不触发**（所有 TAI 变体与关闭 TAI 输出 SHA-256 相同），在 A2 默认高阈值下也几乎不触发。
   - 把 `tai_iou_thresh` 降到 0.45/0.50 让 TAI 真正生效后，12 格全因子对照显示：增益来自**纯 IoU TAI 阈值本身**；外观豁免（`tai_app_exempt_sim` 0.5/0.6）相对 `exempt_sim=0.0`（纯 IoU TAI）增量 **≤0.01 HOTA、IDSW 零变化**；新加的 `tai_active_only`（排除 `lost` 轨鬼影框，对齐官方 `Tracked or New`）独立增量也 ≈0；`proto_bank_size` K=1 与 K=4 也无稳定差异。**不要在未重新设计机制前继续在这几个超参上浪费调参预算。**
3. **预注册一次性 `half_val` 盲测结果（未过 P3 门，严禁回头调参重刷 `half_val`）**：
   - **A1 正式盲测**（`public-frcnn` `half_val`，预注册锁定 `A1_LOCKED = {min_track_len:2, track_buffer:90, oru_enabled:true, proto_lr_scale:8.0}`）：`half_dev` 曾达 HOTA 55.17，但盲测掉到 **HOTA 51.92 / AssA 62.09 / IDF1 58.73 / MOTA 47.94 / IDSW 134**（11 个配置里排第 10）。盲测最高对手 `offbo_bt_buf60` 为 **52.63 / 63.42 / 43.83 / 59.99 / 48.09 / 167**，新 dev 对手冠军 `offbo_bt_buf120` 盲测为 52.49。我方只有 IDSW 更低，**HOTA/AssA/IDF1 全部未胜出**。掉分高度集中在强相机运动序列 `MOT17-13`（我方逐序列 55.27 对对手 60.46），高度怀疑 ORU 虚拟观测插值在相机运动下产生错误校正。目录 `G:\基准测试\_mot_v2_runs\p1_blind_a1_half_val_locked`。
   - **A2 补充盲测**（`yolo26s_i1440_c03` `half_val`，锁定 `A2_LOCKED = {track_high_thresh:0.45, birth_conf_thresh:0.5, min_track_len:3, tai_iou_thresh:0.38, tai_app_exempt_sim:0.0}`）：`half_dev` 53.42，盲测 **HOTA 51.11 / AssA 58.21 / IDF1 61.32（全场最高）/ MOTA 47.58（全场最高）/ IDSW 134**（第 3/8）。对盲测 HOTA 对手榜首 `a2tt_d40_i50`（51.59 / 58.68 / IDF1 60.70 / MOTA 45.28 / IDSW 172），我方 **IDF1/MOTA/IDSW 胜但 HOTA -0.48、AssA -0.47 未同时胜出**——同样**未满足 P3 硬门**。目录 `G:\基准测试\_mot_v2_runs\p1_blind_a2_half_val_locked`。
   - **纪律声明**：`half_val` 只按预注册跑了一次；后续**不得根据 `half_val` 结果回头调参再刷 `half_val`**。P3（进入 `ai/` 与 `rust/omintrack` 双实现落地）前提未满足，本轮**明确不进入 P3**；`ai/tracker.py`、`ai/tracker_backend.py`、`rust/` 与 13 个既有 golden 全程零改动。若继续算法迭代，必须换用/新增外部验证数据（新序列划分或新数据集并如实披露旧 `half_val` 已暴露一次），并重新预注册。
4. **MOT20 与 DanceTrack**：
   - **MOT20 预注册盲测已执行完毕**（预注册 `specs/p1_preregistration_mot20_blind.json`，结果汇总见设计 §9）：有效输入 B2（`yolo26s_i1600_c03` `full`）中我方预注册 `cm_A2_LOCKED` 为 **HOTA 28.77 / AssA 42.71 / DetA 19.52 / IDF1 36.49 / MOTA 24.08 / IDSW 892**（6 配置中排第 2），低于 TrackTrack MOT20 预设（**30.34 / 41.33 / 22.44 / 39.85 / 27.63 / 1035**）的 HOTA/DetA/IDF1/MOTA，但 **AssA +1.38、IDSW 少 143 次（-13.8%）**，**仍未过 P3 同时胜出硬门**。失利主因是 MOT20 的 YOLO26s 置信度更低（`conf>=0.5` 原始召回只有 14.78%），`birth=0.5` 跨域失配砍掉了召回，而非共识关联恶化。B1（`public-frcnn`）因上游 `det.txt` score 损坏全部作废（目录内已放 `INVALID_DATA_WARNING.md`，严禁引用其分数）。结果目录 `G:\基准测试\_mot_v2_runs\p1_blind_mot20_full_B2_private`
   - `dancetrack_val_full` **未测**：本地 `_mot_v2_cache` 无 `dancetrack` 缓存，且 `G:\基准测试\DanceTrack\val` 25 条 GT（20fps、约 3 万帧）**没有公开 `det/det.txt`**（`seqmaps` 是第 26 个非序列目录）。不要误调 `resolve_protocol` 后直接跑而报缓存不存在。

### D. 对下方旧交接 §1～§7 的逐条勘误索引

- **§1.1**：“只有 `mot17_train_frcnn_half_dev` 的 `tuning_allowed=true`”与 `benchmark/mot_v2_protocols.json` 实际不符（`mot20_train_half_dev.tuning_allowed` 也是 `true`，且测试 `test_resolve_protocol` 显式断言其为 True，代码只校验类型不强制）。冻结 JSON 未改动；本项目执行纪律按设计 §3.3.5 只拿 `mot17_train_frcnn_half_dev` 调参，MOT20 一律只作盲测。
- **§4.7.3**：官方 TrackTrack TAI 并非“对任何存活轨含 Lost 抑制”。读 `tt_src/trackers/tracker.py:24` 的 `init_tracks` 源码：`tracks = [t for t in self.tracks if t.state == TrackState.Tracked or t.state == TrackState.New]`，**明确排除 `Lost` 轨**（然后做轨-候选与候选-候选 NMS）。原型 `tai_active_only=False` 默认保留旧行为以对全部 `self.tracks` 抑制，`tai_active_only=True` 才是只对 `misses==0` 活跃轨抑制，但实测增量 ≈0。
- **§6-P0.5**：“纯 GC 时机导致”已被 `gc.disable()` 复现实验证伪，真实根因和修复契约见 `docs/qt-animation-lifecycle-safety.md`。
- **§6-P0.3**：`build_mot_v2_caches.py` 的 `source_fingerprints` 现在记录 `feature_imgsz` 等（历史旧缓存无该键；MOT20 `01` 私有为昨晚 i1600 原文件未动，public 因缺 `gmc.npz` 在本轮以同 `--imgsz 1600` 补算，双缓存内部特征分辨率一致）。

---

## 0. 新会话 5 分钟快速上手（按顺序读）

1. 读 `AGENTS.md` 与本文件；再读 `docs/mot-v2-tracker-design.md` §3（字段/缓存/评测契约）。
2. 看共享类型 `benchmark/mot_v2_types.py`（纯 stdlib + numpy：`DetFrame`、`SeqMeta`、`SequenceInput`）。
3. 看两个原型实现：
   - 原型 V1（已修复+向量化）：`benchmark/mot_v2_proto/tracker.py`（`MotV2Config`、`MotV2Prototype`），22 个测试全过。
   - 原型 V2 共识内核（Gauss 写完代码、测试还差 2 处断言修正，见 §6-P0）：`benchmark/mot_v2_proto/consensus_tracker.py`（`ConsensusMotConfig`、`ConsensusMotTracker`、模块级 `_consensus_peel` 纯函数）。
4. 用现成工具跑基线：
   - 一键官方基线：`benchmark/run_mot_v2_official_baselines.py`（已在 1 序列冒烟验证与官方面板数值完全一致）。
   - 多进程消融排行：`benchmark/run_mot_v2_ablation.py`（支持 `mot_v2_proto` 与 `legacy_vdp`；需按 §6-P0 增加 `consensus_mot` 分支）。
5. 严格遵守仓库硬规则：阶段 0~2 不改 `ai/tracker.py`、`ai/tracker_backend.py`、`rust/` 默认行为与既有 13 个 golden；进入产品代码必须 Python/Rust 同步 clean-room 实现并跑双端等价测试。

---

## 1. Git 状态与文件归属（防止误提交用户文件）

本次工作全部在分支 `codex/mot-v2-tracker` 上，已做快照提交保存（查看 `git log -1` 获取快照 hash）。**本次未创建任何第三方开源代码进仓库**。

### 1.1 属于本次 MotCore-V2 工作的文件（可以提交/继续修改）
- 文档：
  - `docs/mot-v2-tracker-design.md`（新）
  - `docs/mot-v2-tracker-handoff.md`（新，本文件）
  - `PROJECT_BIBLE.md`（已同步 §11.2 特性表和 §16.1 索引；状态均标“开发中”，合入 main 前按 §17 回改）
- 评测/缓存/特征/基线脚本（均在 `benchmark/`）：
  - `benchmark/mot_v2_types.py`（共享类型，顶层只 stdlib+numpy）
  - `benchmark/mot_v2_cache.py`（缓存原子写/加载/断点追加合并 `meta.json`，顶层无 torch/cv2）
  - `benchmark/mot_v2_eval.py`（`LegacyVDPAdapter`、连续运行 `run_tracker_sequence`、GT 物化 `materialize_subset_gt`、行过滤 `filter_rows_for_mode`、`run_trackeval_for_tags` 等）
  - `benchmark/mot_v2_protocols.json`（冻结协议；`mot20_*` 的 `seqs` 保持 `"auto_all"` 运行时从缓存发现，只有 `mot17_train_frcnn_half_dev` 的 `tuning_allowed=true`）
  - `benchmark/mot_v2_features.py`（`P3FeatureExtractor`、`BatchedOSNetExtractor`、`compute_sequence_gmc`）
  - `benchmark/build_mot_v2_caches.py`（带断点续跑与动态批 OSNet 转换的缓存构建 CLI）
  - `benchmark/run_mot_v2_ablation.py`（并行消融 + 外部结果合并排行，内部用 `ProcessPoolExecutor`）
  - `benchmark/run_mot_v2_official_baselines.py`（一键官方基线脚本，外部子进程用 `ThreadPoolExecutor`，主进程顺序 TrackEval）
  - `benchmark/mot_v2_proto/`：`__init__.py`（目前只导出 `MotV2Config`、`MotV2Prototype`）、`kalman.py`、`appearance.py`、`tracker.py`（V1 向量化版）、`consensus_tracker.py`（V2 共识版新文件）
- 新测试（均为新文件，未改任何既有测试）：
  - `tests/test_mot_v2_bench_infra.py`（11 测试）
  - `tests/test_mot_v2_features.py`（22 测试）
  - `tests/test_mot_v2_proto.py`（22 测试：原 15 + 向量化对拍 7）
  - `tests/test_mot_v2_consensus.py`（约 11~12 测试，目前 2 个断言需修正，见 §6-P0）

### 1.2 用户在开工前就存在的未跟踪文件（严禁加入我们的提交，也不要删除）
- `.mavis/`
- `benchmark/results/cutover/20261208_visioncore_perf_*.json`（5 个旧 VisionCore 性能 JSON）
- 模型权重：`models/yolov8m.pt`、`models/yolov8s.pt`、根目录 `yolo*.pt`（`yolo11n-obb.pt`、`yolo26n-*.pt`、`yolo26n.pt`、`yolov8n.pt`）
- **提交规则**：永远显式按文件路径 `git add <path>`，禁止 `git add -A` / `git add .`。

---

## 2. 磁盘数据与缓存资产（全部在仓库外 G: 盘）

### 2.1 原始数据集现状
- `G:\基准测试\MOTChallenge\MOT17\train`：7 个场景 × 3 检测后缀（`02,04,05,09,10,11,13` 各有 `-FRCNN/-DPM/-SDP`）共 21 目录，GT/seqinfo/公开 `det.txt` 齐全。FRCNN 7 序列总帧数约 5,313（`02:600, 04:1050, 05:837, 09:525, 10:654, 11:900, 13:750`），帧率 30fps。
- `G:\基准测试\MOTChallenge\MOT17\test`：有图片与公开检测，**无 GT**（MOT17 test GT 从未公开，MOTChallenge 已于 2026-04-16 关闭评测，无法本地算 test HOTA，切勿编造 test 分数）。
- `G:\基准测试\MOTChallenge\MOT20\train`：**全部 4 序列（`MOT20-01, 02, 03, 05`）的 `seqinfo.ini`、`gt/gt.txt`、`det/det.txt` 和全部 8,931 帧 JPG 图片已下载并 100% 校验**（逐张检查 JPEG SOI `FF D8 FF` 与 EOI `FF D9`）。帧率 **25fps**，长度：`01:429, 02:2782, 03:2405, 05:3315`（共 8,931 帧，比 MOT17 更拥挤、更长！）。
- `G:\基准测试\DanceTrack\val`：25 序列 GT 齐全（泛化盲测集，**禁止在上面调参**）。DanceTrack `train` 未下载。

### 2.2 模型与转换产物
- `models/osnet_x0_25_256x128_msmt17.onnx`：原始 OSNet-x0.25 ReID（固定 batch=1，两个输出，`outputs[0]` 是 512 维 embedding）。
- `G:\基准测试\_models\osnet_x0_25_dynbatch.onnx`：由 `benchmark/build_mot_v2_caches.py::ensure_dynamic_osnet` 生成的动态 batch 版本（修正输入/输出 `dim_param='batch'`、Reshape 常量首维 `1→-1`、清 `value_info` 重推形状）。CPU EP 下与原模型 **max abs diff = 0.0（逐位一致）**，batch=32 吞吐约 **1800 crops/s**（DirectML 融合卷积不支持动态 batch，必须用 CPU EP）。
- 模型权重现成可用：`models/yolo26s.pt`、`models/yolo26n.pt`、`models/yolov8s.pt`、`models/yolov8m.pt` 等。本机 GPU：**NVIDIA RTX 5080 Laptop（16GB）** + Radeon 890M 核显；CPU：Ryzen AI 9 HX 370（12 核 24 线程）。

### 2.3 已构建的缓存（`G:\基准测试\_mot_v2_cache\`）
缓存契约见 `docs/mot-v2-tracker-design.md` §3.2（`meta.json` + `<seq>/detections.npz` + `<seq>/gmc.npz`）。OSNet 只对 `conf>=0.1` 提取（其余行零向量占位），P3 为未白化逐框独立描述子（满足子集不变性）。

| 路径（相对 `_mot_v2_cache/`） | 检测来源 | 分辨率 / conf | 状态 | GMC |
|---|---|---|---|---|
| `mot17/train/public-frcnn` | 官方公开 FRCNN `det.txt` | 原始 conf 0.05~1 | **7 序列完整**（含 OSNet+P3） | ✅ |
| `mot17/train/public-frcnn-plain` | 官方公开 FRCNN `det.txt` | 仅框无特征 | **7 序列完整**（给纯运动官方基线用） | 无 |
| `mot17/train/yolo26s_c030` | YOLO26s 私有 | `imgsz=640, conf=0.03` | 7 序列完整（**640 分辨率漏检严重，不建议作主指标**） | ✅（已后补复制） |
| `mot17/train/yolo26s_i1440_c03` | YOLO26s 私有 | **`imgsz=1440, conf=0.03, NMS iou=0.7`** | **7 序列完整（推荐主私有候选缓存）** | ✅（已从 public-frcnn 复制同一份矩阵并设 `has_gmc=true`） |
| `mot20/train/yolo26s_i1600_c03` | YOLO26s 私有 | `imgsz=1600, conf=0.03` | **部分完成：仅 `MOT20-01` 完成，缺 `02,03,05`** | `01` 有 |
| `mot20/train/public-frcnn` | MOT20 官方公开 `det.txt` | 原始公开框 | **部分完成：仅 `MOT20-01` 完成，缺 `02,03,05`** | `01` 有 |
| `mot20/train/yolo26s_c030` | 早期 640 失败残留 | `640` | **陈旧残缺残留（`MOT20-01`），忽略或删除** | 无 |

**恢复构建 MOT20 剩余缓存（断点续跑，已完成的 `MOT20-01` 自动跳过）**：
```powershell
venv\Scripts\python.exe -X utf8 benchmark/build_mot_v2_caches.py `
  --dataset mot20 --split train `
  --gt-root "G:\基准测试\MOTChallenge\MOT20\train" `
  --cache-root "G:\基准测试\_mot_v2_cache" --seqs all `
  --modes private,public --imgsz 1600 --model models/yolo26s.pt --conf 0.03 --iou 0.7 `
  --private-det-key yolo26s_i1600_c03 --public-det-key public-frcnn --with-gmc
```
跑完后检查两个缓存的 `meta.json` 中 `sequences` 均为 `['MOT20-01','MOT20-02','MOT20-03','MOT20-05']` 且 `has_gmc=true`，并用 `load_sequence` 验证 4 序列全部可加载。

---

## 3. 外部官方开源基线沙箱（仓库外，严格隔离许可证）

### 3.1 位置与许可证
全部放在 `G:\基准测试\_external_trackers\`（不在本仓库内，不进 git）：
- `ByteTrack/`：官方 `ifzhang/ByteTrack`（MIT），源码在 `yolox/tracker/{byte_tracker.py, basetrack.py, kalman_filter.py, matching.py}`，`tools/track.py`、`LICENSE`；已补空 `__init__.py` 包垫片。
- `BoT-SORT/`：官方 `NirAharon/BoT-SORT`（MIT），`tracker/{bot_sort.py, basetrack.py, kalman_filter.py, matching.py, gmc.py}`、`tools/track.py`、`LICENSE`；补了 `tracker/__init__.py`。
- `TrackTrack_official/`：官方 `kamkyu94/TrackTrack`（CVPR 2025，MIT），`tt_src/trackers/{tracker.py, track.py, kalman_filter.py, utils.py, cmc.py}`、`tt_src/run.py`、`LICENSE`、`SOURCE.txt`。
- `OCSORT_official/`：官方真实仓库 **`https://github.com/noahcao/OC_SORT`（下划线不是连字符！）**，master 分支（2026 重构版），`ocs_src/`、`LICENSE`、`README.md`。注意 master 的 `OCSort.update` 返回 `Nx5 [x1,y1,x2,y2,id]`。
- `_shims/`：
  - `cython_bbox.py`：纯 NumPy IoU 垫片（inclusive 像素公式，与官方 cython_bbox 对齐，随机 1000 对框误差 0.0）。
  - `fast_reid/fast_reid_interfece.py`（官方文件名就是拼错的 `interfece`）：`FastReIDInterface` 占位类 + `set_inference_hook` 注入缓存特征查找（按 `dets` 坐标精确/近似查缓存行并 L2 归一化）。
  - `filterpy/`：OC-SORT 头部 import 需要的最小 `stats.logpdf` / `common` 垫片。
- 联网经验（本机网络特殊，下次拉新外部仓库直接用这些方法，别再踩坑）：
  - `github.com` 网页/直连、`raw.githubusercontent.com`、`data.jsdelivr.com`（>50MB 大仓库）经常超时或 403；
  - **最稳通道**：`https://gh-proxy.com/https://raw.githubusercontent.com/<owner>/<repo>/<branch>/<path>`（1~3 秒返回！）；小仓库文件也可试 `https://cdn.jsdelivr.net/gh/<owner>/<repo>@<branch>/<path>`（大仓库可能 403/404）；
  - PyPI JSON 可用 `https://pypi.org/pypi/ultralytics/json`（最新版已查到 `8.4.254`），但 `files.pythonhosted.org` 下载大 wheel 多次在 448KB 截断，**不要在主项目 venv 升级 ultralytics**（保持本机 `ultralytics 8.4.148` 不动）。若需跑最新 Ultralytics Tracker（AGPL-3.0），只在仓库外隔离环境解压运行。

### 3.2 外部运行器脚本
1. `G:\基准测试\_external_trackers\runner\run_external.py`
   - 支持 adapter：`bytetrack_official`、`botsort_official`、`vdp_legacy`。
   - CLI：`--adapter, --cache-dir, --seqs, --out-dir, --params-json, --app-source {none,p3,reid}`，输出 `<out-dir>/<seq>.txt`（**全序列连续输出**）与 `run_meta.json`。
   - 支持参数键（均已核实）：
     - ByteTrack：`track_thresh`(0.6)、`track_buffer`(30)、`match_thresh`(0.9)、`mot20`(False)、`post_min_box_area`(100)、`post_max_aspect`(1.6)。
     - BoT-SORT：`track_high_thresh`(0.6)、`track_low_thresh`(0.1)、`new_track_thresh`(0.7)、`track_buffer`(30)、`match_thresh`(0.8)、`proximity_thresh`(0.5)、`appearance_thresh`(0.25)、`mot20`、`cmc_method`（`"none"` 或 **`"cache"` 吃缓存 `gmc.npz`**，已实现）、`post_min_box_area`(10)、`post_max_aspect`(1.6)；`--app-source reid` 时用缓存 `feat_reid` 注入 `with_reid=True`（输出走 BoT-SORT 官方未过滤 `is_activated` + 后过滤原逻辑，与官方一致）。
2. `G:\基准测试\_external_trackers\runner\run_external_more.py`
   - 支持 adapter：`tracktrack_official`、`ocsort_official`，CLI 同上外加 `--max-frames`。
   - 已修正的关键点：`args` 补了 `img_w/img_h`；`--app-source none` 用所有框共享的**常单位向量**（避免零向量触发 TrackTrack `update_features` 的 `0/0` NaN）；`app-source reid` 加载缓存 `feat_reid`（未提取的低分零向量行替换为常单位向量保证范数非零）；GMC 走缓存 `gmc.npz`（key `"M"`）；后过滤复刻官方 `run.py:71-76`（`w/h<=1.6`、`w*h>min_box_area`）。
   - TrackTrack 官方参数已按源码核实：全局多数默认 `det_thr=0.6, init_thr=0.7, match_thr=0.70, tai_thr=0.55, min_len=3, min_box_area=100, penalty_p=0.2, penalty_q=0.4, reduce_step=0.05, max_time_lost=frameRate*2`（30fps 即 60 帧）。
   - **已知偏差（写报告时必须声明）**：当前 `run_external_more.py` 传 `dets_95=dets`，因此 TrackTrack 的 NMS 0.95 被抑制候选找回（`dets_del`）输入为空，且未跑官方离线的 `gb_interpolation` / `AFLink` 后处理。若要测“官方 TrackTrack 系统完全体”，下一步应额外生成一份 NMS IoU=0.95 的宽松候选缓存作为 `dets_95` 输入（在线单次视频检测仍可在线完成），并单列标注 `dets_95` 协议。
3. 仓库内一键入口：`benchmark/run_mot_v2_official_baselines.py`（已冒烟验证与官方面板数值完全一致）。注意它默认 BoT-SORT GMC+OSNet 的 tag 名是 `botsort_official_cachegmc_osnet`（拼接自 `cmc="cache"`）。

---

## 4. 已验证的基线数据与核心结论

### 4.1 历史口径审计（已写入 `docs/mot-v2-tracker-design.md` §5）
- 旧私有检测缓存全部是 `conf=0.25` 截断（`0.1~0.25` 低分框根本没存）。
- 旧离线 runner `run_tracking_offline.py` 不传 `frame` 也不传 `reid_backend`，历史所有 MOT 评测都是**零外观**运行。
- 官方 BoT-SORT（`tools/track.py` `--default-parameters`）与 TrackTrack（`set_parameters`）都含**按序列特调参数**；本项目公平主口径**禁止按序列调参**（统一全局参数）。实测 BoT-SORT 特调 `05→buffer14 / 13→buffer25` 在 train `half_dev` 反而比统一参数低（53.52 vs 53.64）；TrackTrack `set_parameters` 里特调编号多是 test 序列号（在 train FRCNN 上全部落到默认 0.6/0.7），其 MOT20 `'08'` 分支还被紧随的 `if...else` 覆盖成死代码。
- 官方 ByteTrack `track_thresh=0.6` 的真实语义（读源码核实）：Stage1 `score > track_thresh`；Stage2 `0.1 < score < track_thresh` 且 IoU 距离上限 0.5；新建轨要求 `score >= track_thresh + 0.1`；`match_thresh=0.9` 是距离上限且配合 `fuse_score`（IoU×score）；`mot20=True` 关 `fuse_score` 官方用 `match_thresh=0.7`。

### 4.2 检测分辨率真相（决定刷榜上限的关键）
- 线上产品默认 `ai/inference.py:470`：`self._model_imgsz = 640`。
- 官方 ByteTrack 检测配置 `exps/example/mot/yolox_x_mix_det.py`：**`test_size=(800, 1440)`**，`test_conf=0.001`，`nmsthre=0.7`；MOT20 配置 **`test_size=(896, 1600)`**（README 还写 `1600×896 / 1920×736`）。
- 在 `imgsz=640` 下，1080p MOT17 的小行人缩到只有 5~15 像素，实测：
  - 仓库旧缓存 `det_yolo26s_v1`（640, conf≥0.25）原始检测对 GT 召回在 `MOT17-02` 只有 **0.300**、`MOT17-04` 只有 **0.357**（公开 FRCNN 也只有 0.39 / 0.61）；
  - 我们的 `yolo26s_c030`（640, conf≥0.5）原始召回更是只有 **0.20 / 0.23**！这就是私有 640 缓存上官方 ByteTrack 只有 HOTA 35.56 / DetA 24.66 的原因——**低分辨率检测漏检卡死，不是关联算法问题**。
- 因此私有检测对拍已升级到 **`imgsz=1440`（MOT17）/ `imgsz=1600`（MOT20）** 的 `yolo26s_i1440_c03` / `yolo26s_i1600_c03` 高召回低分缓存。下次第一件事就是把官方面板放到这个新缓存上跑出“私有高召回”基线榜。

### 4.3 外观特征跨帧身份 AUC（真实 GT ID 验证，不要相信相邻帧表象）
- 在留出序列 `MOT17-04/11` 的 GT 行人框上，按跨帧间隔 `gap>=20` 测余弦配对 AUC（同 GT ID vs 异 GT ID）：
  - OSNet-x0.25（MSMT17 预训练，512 维）：**AUC 0.9164**（`same_mu≈0.737, diff_mu≈0.49`）。
  - YOLO26s 原生 P3（64 维池化或 512 全维）/ P4 / P3+P4 拼接：AUC 均只有 **0.75~0.78**（COCO 检测特征学的是类别/局部纹理而非身份；Ultralytics 2026 论文自己的消融里外观对 MOT17 也只贡献约 +1.6 IDF1）。
  - Worker B 初版“逐帧均值白化”相邻帧测试显得 gap 大（0.91），实测主要是**空间位置重合**假象；且逐帧减均值会随当帧人数改变描述子坐标原点、破坏子集行不变性，**不要在缓存里做逐帧白化**。缓存里 P3 统一存未白化 L2 向量，P3 仅作后续辅助轻量线索，主外观用 OSNet `feat_reid`。

### 4.4 官方面板在 MOT17 公开 FRCNN `half_dev` 上的实测榜（同输入、统一全局参数）

TrackEval COMBINED（每个官方后过滤均已复刻）：

| 方法（统一全局参数） | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|---|---|
| TrackTrack 官方 + 同一份 OSNet（`0.6/0.7/0.7`, buffer 60） | 53.96 | 62.96 | 46.45 | 61.97 | 51.37 | **186** |
| BoT-SORT 官方 + GMC + OSNet（默认 buffer 30） | 53.64 | 61.63 | 46.92 | 60.87 | 51.77 | 293 |
| BoT-SORT 官方 + GMC 纯运动 | 53.46 | 61.24 | 46.91 | 60.65 | 51.67 | 319 |
| TrackTrack 官方 纯运动（常向量） | 53.58 | 62.12 | 46.43 | 61.26 | 51.37 | 231 |
| ByteTrack 官方（默认 0.6/0.9） | 52.07 | 59.25 | 46.00 | 59.53 | 51.27 | 308 |
| OC-SORT 官方（`use_byte=True` / 默认） | 52.03 / 51.67 | 59.57 / 59.10 | 45.67 / 45.37 | 58.84 / 58.18 | 50.14 / 49.95 | 303 / 289 |
| Ultralytics 8.4.148 参照（TrackTrack 关 ReID/GMC / BoT-SORT 关 ReID/GMC / ByteTrack YAML） | 52.70 / 52.35 / 51.50 | 60.65 / 59.27 / 57.82 | - | - | - | 307 / 366 / 438 |
| 现有 VDP `DetectionTracker`（ukf, rust, 零外观） | **44.57** | 45.83 | 43.65 | 51.07 | 46.56 | 672 |
| 原型 V1 初版最好单点（`H_gmc`） | 52.55 | 59.87 | 46.33 | 59.62 | 51.27 | 399 |

### 4.5 官方对手“统一全局参数调优”后的更强基线（已完成并落盘，必须当主标尺）

目录：`G:\基准测试\_mot_v2_runs\official_global_tuning_half_dev_v2\`（完整指标见 `ranked_summary.json` / `eval/summary.md`，`trackers/` 有各基线 `half_dev` 输出文件可直接复用做对照，不必重跑！）。

| 对手配置（全局统一、只在 half_dev 选出的变体） | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|---|---|
| **`offbo_bt_buf60`：BoT-SORT + GMC + OSNet，`track_buffer=60`，其余官方默认** | **54.54** | **63.61** | **47.01** | **62.67** | 51.84 | 263 |
| `offtt_tt_len2`：TrackTrack 全局 `min_len=2`，其余默认 | 54.26 | 63.05 | 46.91 | 62.20 | **51.72** | 238 |
| `offtt_tt_m075_tai05_len2`：TrackTrack `match_thr=0.75, tai=0.5, min_len=2` | 54.14 | 62.75 | 46.93 | 61.92 | 51.74 | 244 |
| `offtt_tt_d065_i075`：TrackTrack `det=0.65, init=0.75` | 54.09 | 63.28 | 46.43 | 62.14 | 51.35 | **177** |
| `offbo_bt_def`（BoT-SORT buffer 30） | 53.64 | 61.63 | 46.92 | 60.87 | 51.77 | 293 |
| `offtt_tt_def`（TrackTrack 默认） | 53.96 | 62.96 | 46.45 | 61.97 | 51.37 | 186 |

**重要提醒**：对手的调优目前只是小网格（BoT-SORT 只测了 `track_buffer={30,60}`，TrackTrack 只测了有限几项）。为了赢得无可争议，下次在 `half_dev` 上还应补全对手的全局参数搜索（例如 BoT-SORT `track_buffer=90/120`、`track_high_thresh=0.45/0.55/0.65`、`proximity_thresh`、TrackTrack `min_len=2/3` 与 `match_thr/det_thr` 组合），确定对手在 dev 上的**真实最强全局配置**后再对比；最终盲测在 `half_val`（完全未用来选参）。

### 4.6 原型 V1 实验中学到的教训（避免重复浪费）
- V1 默认把 VDP 的 HOTA 从 44.57 提到 51.51（+6.94），但还差 TrackTrack 的关联稳定性。
- V1 的 **马氏门默认开启在 public det 上起反作用**（IDSW 从 349 升到 430）——`use_maha_gate=False` 更稳或放宽阈值。
- `qoe_occlusion_r_boost` 默认 4.0 在遮挡重叠检测上把 KF 观测噪声 R 放大 4 倍导致增益骤降（隐藏减速器），做基线对照时可设 `1.0` 关闭。
- V1 旧 `defer` 曾把延后框永久丢弃（DetA 崩到 35）；主会话已修复为“下一帧正常参与匹配、仍未匹配则正常出生”（测试 `22 passed`）。
- V1 `_pair_cost` 原来用 `(1-alpha)*cost_geo + alpha*(1-app_sim)` 加权平均会**惩罚几何好配**；主会话新增 `app_fusion_mode`：`botsort_min`（外观只降不升代价）和 `hybrid`（活跃小权重 + Lost 外观主导找回 + Lost 高外观可放宽马氏门），并接通了原先未使用的 `appear_thresh`（作为余弦相似度下限，新增字段默认值不影响原 15 测试）。V1 里 `botsort_min` 确实降低了 IDSW（最低 283），但 `hybrid` 部分高配比组合（如 `match_thresh=0.7` 的 `H_m07`）会出现 **IDSW 飙到 818 但 HOTA 看似 52.48** 的异常——不要单看 HOTA 选参，必须同时卡 `IDSW`、`AssA`、`IDF1`、`MOTA`！
- V1 的 TAI 和 `reassign` 在 public det 默认门控下触发为 0（TAI 阈值被 Pass1/3 先消化掉了重叠框；`reassign` 在 `tracker.py` 里还有一个**只改 `b.misses=1` 却不回滚 `b.kf` 状态**的逻辑 bug——**不要在 V1 里依赖 `_reassign`**）。死字段：V1 的 `motion_type`、`ocm_delta_t`、`seed` 未接线。
- V1 已经过 Herschel 的**严格数值等价向量化**：测试内 `_SlowRefTracker` 慢速参考对拍 4 组复杂序列 **box/score 误差均为 0.000e+00**，关联部分提速约 4.7~5.6 倍，22 个测试全绿。

### 4.7 官方 TrackTrack 源码核心机制（读懂后才能超越它）
从磁盘 `TrackTrack_official/tt_src/trackers/` 读源码核实的真相：
1. **主关联根本不用匈牙利**（`linear_assignment` 在 `utils.py:215-216` 被注释掉）！`iterative_assignment` 用的是 **`associate`（`utils.py:175-190`）= 互为 `argmin` 的“相互最近邻/共识”匹配**，外层 `while True` 每轮成交所有“双方互为首选 且 `cost < match_thr`”的对，成交后从代价矩阵清除行列，`match_thr -= reduce_step(0.05)` 递减收紧阈值继续撮合，直到无配对。它避免了匈牙利在两人争抢时“全局最小化妥协拉郎配”，所以 **IDSW 只有 186**。
2. **严格出生确认与淘汰**（`track.py:120`、`tracker.py:82-92`）：轨迹必须累计匹配观测 `len(history) >= min_len(=3)` 才从 `New` 变 `Tracked` 并被 `update` 返回输出；`New` 轨只要有一帧未匹配上就在当帧 `mark_removed()`（假轨迹活不过 3 帧）。丢失轨寿命 `max_time_lost = frameRate * 2`（30fps 下 60 帧）。
3. **真正的轨迹感知 NMS 出生抑制**（`utils.py:245-268` `track_aware_nms`）：`init_tracks` 在匹配和新生轨匹配之后执行，剩余高分候选与**任何存活轨（含 New、含刚更新后的轨）IoU > `tai_thr(0.55)`** 即拦截出生；剩余新候选之间也按置信分高低做 NMS。`init_thr=0.7` 控制最低出生置信度。
4. **代价与 KF**：`cost = 0.5*iou_dist(HMIoU=纵向高IoU×2D IoU) + 0.5*cos_dist + 0.1*conf_trend_dist + 0.05*angle_dist`，低分列加 `penalty_p=0.2`，`iou<=0.10` 直接置无效（cost=1），clip `[0,1]`。`conf_trend_dist` 用线性趋势外推 `score + (score - prev_score)`；特征 EMA `beta = 0.95 + 0.05*(1-score)`（低分更新更慢）；KF 状态 `cxcywh`，观测噪声内置 NSA `innovation_cov *= (1 - confidence)`。
5. **TrackTrack 可被超越的软肋（我们的创新切入点）**：
   - 它的 TAI **只看 IoU**（>0.55 一刀切拦截）——两个真实目标贴身重叠时，真实新生目标也会被压住，牺牲 `DetA`/`AssRe`（它的 DetA 46.45 甚至低于 BoT-SORT 的 47.01，这正是我们的突破口！）→ 用我们的 **`tai_app_exempt_sim` 外观原型豁免**：重叠 IoU 虽高但 OSNet 余弦相似度明显低（是不同的人）时放行出生。
   - 它每条轨只存**一个 EMA 向量**（`self.feat`）——朝向/遮挡切换后均值漂移 → 用我们的**多原型外观库（K=4 原型 + 置信度自适应学习率 + 遮挡防污染写入）**（对应 `ConsensusMotTracker` 的 `_ProtoBank`）。
   - 它的共识剥离没有显式利用 Mahalanobis 不确定度、也没有多原型外观增益；我们可在共识代价里融合 OSNet 原型相似度、尺度阻尼 KF（`ScaleDampedKalman`）和 GMC。

---

## 5. 原型 V2（`consensus_tracker.py`）现状说明

- 文件已落盘：`benchmark/mot_v2_proto/consensus_tracker.py`（37KB）和 `tests/test_mot_v2_consensus.py`（约 11~12 个测试）。子代理 Gauss 写完代码后被主会话按暂停指令关闭，**尚未通过全部测试**。
- 提供组件（已确认在文件中）：
  - `ConsensusMotConfig`（dataclass，行 41 起；含 `assoc_mode: "consensus_peel" / "hungarian"`、`init_match_thr=0.70`、`reduce_step=0.05`、`low_conf_mode: "mixed_penalty" / "two_stage"`、`min_track_len=3`、`strict_new_removal=True`、`track_buffer=60`、`birth_conf_thresh=0.7`、`w_iou/w_app/w_conf/w_angle/w_maha` 权重、`hmiou_strength`、`proto_bank_size`、`tai_enabled/tai_iou_thresh/tai_app_exempt_sim`、`ocr_enabled/oru_enabled/gmc_enabled` 等）。
  - `_consensus_peel(cost_matrix, gate_matrix, init_thr, reduce_step)`（模块级纯函数，行 156）。
  - 内部 `_ProtoBank`（矩阵化多原型库）、`ConsensusMotTracker(config=None, im_width=None, im_height=None, fps=30.0)`（实现标准协议 `update(dets, *, gmc=None, dt=1.0) -> [(tid, xyxy, score)]` 和 `reset()`）。
- 新会话若发现该文件有语法或未定义引用问题，直接运行 `pytest tests/test_mot_v2_consensus.py -q --tb=short` 按报错修即可。

---

## 6. 下一步待办清单（按优先级 P0 → P3 精确执行）

### P0：收尾小修与断点恢复（预计 30~60 分钟）

1. **修 `tests/test_mot_v2_consensus.py` 里的 2 个断言（已定位原因，属于测试写错而非算法坏）**：
   - `test_single_frame_noise_removed_strict`（约 102-104 行）：测试断言“出生当帧 `self.tracks` 里就没有 `history_count==1` 的轨”。按契约新生轨在出生当帧 `history_count=1, misses=0` 且 `state='new'`（**不输出**——测试的 `noise_out == []` 已经通过），只有下一帧未匹配才触发 `strict_new_removal` 删除。修法：在断言删除前先再跑一帧空帧（`_run(trk, [_empty_frame()])`），再断言噪声轨不在 `trk.tracks` 且 `history_count==1` 的轨不存在。
   - `test_consensus_peel_vs_hungarian`（约 170-172 行）：测试用 `cost3 = [[0.55,0.90],[0.90,0.50]]`，在 `init_thr=0.6` 时 `(0,0)` 和 `(1,1)` **都是互为最优且都 `<0.6`**，按定义第一轮就会一起成交 `{(0,0),(1,1)}`，所以函数返回 `{(0,0),(1,1)}` 是对的、测试期望 `{(0,0)}` 写错了。修法：改测试矩阵使第二对第一轮超过阈值、第二轮才过，例如 `cost3 = np.array([[0.55, 0.90], [0.90, 0.68]])`：`reduce_step=0.2` 时第二轮阈值降为 `0.4`，`(1,1)` 过不了 → `got3 == {(0,0)}`；`reduce_step=0.05` 时第二轮阈值 `0.55` 也不够 `0.68`（自己先跑 `_consensus_peel` 核对数值，或直接用断言锁定“第一轮只含 `(0,0)`、后续阈值降低时按预期包含/不包含”的明确行为）。改完跑 `venv\Scripts\python.exe -m pytest tests/test_mot_v2_consensus.py -q` 全绿。
2. **导出共识类与接入并行消融器**：
   - 在 `benchmark/mot_v2_proto/__init__.py` 追加导出 `ConsensusMotConfig, ConsensusMotTracker`（从 `.consensus_tracker` import）。
   - 在 `benchmark/run_mot_v2_ablation.py` 的 `_run_one_config` 中（现有 `elif tracker_type == "legacy_vdp":` 前/后）加：
     ```python
     elif tracker_type == "consensus_mot":
         from benchmark.mot_v2_proto.consensus_tracker import ConsensusMotConfig, ConsensusMotTracker
         trk = ConsensusMotTracker(ConsensusMotConfig(**params), meta.im_width, meta.im_height, fps=meta.frame_rate)
     ```
   - 跑一遍全部新基建/原型测试确认无回归：
     `venv\Scripts\python.exe -m pytest tests/test_mot_v2_bench_infra.py tests/test_mot_v2_features.py tests/test_mot_v2_proto.py tests/test_mot_v2_consensus.py -q`
3. **续跑 MOT20 缓存**：执行 §2.3 的断点续跑命令（已完成 `MOT20-01` 会跳过；现在后台没有任何我们残留进程占 GPU，速度会比上次快很多）。
4. **用一键脚本跑出“高分辨率私有缓存 `yolo26s_i1440_c03`”上的官方基线榜**（`half_dev`，这是新的主战场）：
   ```powershell
   venv\Scripts\python.exe -X utf8 benchmark/run_mot_v2_official_baselines.py `
     --cache-dir "G:\基准测试\_mot_v2_cache\mot17\train\yolo26s_i1440_c03" `
     --gt-base-dir "G:\基准测试\MOTChallenge\MOT17\train" `
     --benchmark MOT17 --split train --mode half_dev `
     --out-dir "G:\基准测试\_mot_v2_runs\baselines_yolo26s_i1440_half_dev"
   ```
   脚本已实测可用（1 序列冒烟 6.6 秒、数值与官方面板一致）。同时跑公开 `public-frcnn` 的 `track_buffer=90/120` 等补充对手网格，完善 §4.5 的 dev 最强基线标尺。
5. **全套测试原生崩溃核查（如实记录，已定位到触发位置与性质）**：
   - 开工前干净工作区基线：`pytest tests/` → **2137 passed, 2 skipped（47.6s，EXIT=0）**。
   - 加入本次 4 个新测试文件（`test_mot_v2_*.py`）后，跑全套 `pytest tests/` 三次均在 **约 68%~70% 的同一个位置**发生 Windows 原生访问冲突 `0xC0000005`（PowerShell 包装下退出码有时显示 `-1073741819`，有时为 `1`）。
   - `pytest -v` 日志精确定位：最后打印的通过用例是 `tests/test_squircle.py::test_squircle_asset_pngs_exist PASSED [70%]`，紧接着在 **fixture teardown（`_pytest/fixtures.py:1163 finish`）** 处原生段错误，下一个用例为 `test_stylesheet_border_image_urls_exist`。
   - 即使加 `--ignore=tests/test_mot_v2_features.py`（排除我们的 GPU P3/ONNX 测试文件）也在同一位置复现；而单独跑 `pytest tests/test_squircle.py`（10 passed, 0.17s）和 `pytest tests/test_sidebar_options_animation.py tests/test_squircle.py`（16 passed, 7.9s）都正常通过。
   - **性质判断**：这是新增纯 Python 测试文件插入测试顺序后，改变了 Python 循环 GC 的触发时机，在 `test_squircle` 附近的 fixture teardown 阶段回收前序 Qt/C++ 测试遗留对象触发的原生析构崩溃（PyQt 混合测试隔离问题），不是 MotCore-V2 逻辑代码断言失败（我们的新模块完全不创建 Qt 对象）。详细日志在 `$env:TEMP\\handoff_pytest_verbose.log`（重启机器会清临时目录，可用 `pytest tests/ -v --tb=no` 复现）。
   - **已实测验证**：刚跑完“排除全部 4 个 `test_mot_v2_*.py` 的原始套件”，结果为 **`2137 passed, 2 skipped in 41.50s`（EXIT=0）**，与开工前基线完全一致——证明原有生产代码、Rust 扩展和原有测试均未受影响。
   - **下个会话处理建议**：需要全套件一起绿时，可在 `tests/test_squircle.py` 的 `qapp` fixture（或全局 Qt 测试 conftest）teardown 后显式 `gc.collect()` + `QCoreApplication.processEvents()` 把 Qt 对象销毁提前到确定位置（单独小改动+测试验证，勿掩盖其他断言）。在我们完成双实现落地前，日常迭代验证用新增的 `tests/test_mot_v2_*.py` + 跟踪器专项 `test_tracker_rust_equivalence.py` / `test_tracker_snapshot.py` 即可。

### P1：公平对标与消融（只在 `half_dev` 上选参）

在 `half_dev` 上对比三类同输入设置（所有参数全局统一、TrackEval COMBINED）：
- 战场 A1（公开检测 + OSNet + GMC）：`public-frcnn` 缓存，对手最强基线 `offbo_bt_buf60` = **HOTA 54.54 / AssA 63.61 / IDF1 62.67 / IDSW 263**（补全 BoT-SORT buffer 90/120 后若对手更高则取更高者）。
- 战场 A2（高分辨率私有检测 `yolo26s_i1440_c03` + 同一份 OSNet + 同一份 GMC）：把 §6-P0.4 跑出的官方面板和全局调优网格跑全，确立私有高召回下最强对手 HOTA/AssA/IDF1/IDSW 门槛。
- 在 A1 和 A2 上都跑 `ConsensusMotTracker`（`tracker_type="consensus_mot"`）的第一轮系统消融：
  1. 关联引擎机制对照：`assoc_mode="consensus_peel"` vs `"hungarian"`（同一代价矩阵，直接量化共识剥离贡献）；`reduce_step=0.05`（递减收紧）vs `0.0`（固定阈值纯共识剥离）vs `init_match_thr` ∈ `{0.6, 0.7, 0.8}`。
  2. 我们的核心创新 A/B（每次只开一个变量验证增量）：
     - **外观豁免 TAI**：`tai_app_exempt_sim=0.45` vs `0.0`（纯 IoU TAI）vs `tai_enabled=False`，观察拥挤序列 DetA/AssRe 是否提升且 IDSW 不升；
     - **多原型记忆**：`proto_bank_size=4` vs `1`；`proto_lr_scale` / `w_app`（外观权重占比）网格；
     - **确认与寿命**：`min_track_len` ∈ `{2,3}`、`strict_new_removal` True/False、`track_buffer` ∈ `{30,60,90}`；
     - **低分模式**：`low_conf_mode` `"mixed_penalty"` vs `"two_stage"`、`penalty_low` ∈ `{0.15,0.2,0.3}`、`second_iou_min` ∈ `{0.3,0.5}`；
     - **运动与恢复**：`gmc_enabled` True/False（MOT17 运动序列 05/10/11/13 上 GMC 已证明提升大）；`nsa_conf_enabled` True/False；`vel_tau_sec` ∈ `{2,5,20}`；`ocr_enabled`、`oru_enabled` 逐个叠加。
  3. **选参纪律**：只根据 `half_dev` 指标与 `IDSW`/`AssA`/`DetA`/`IDF1`/`MOTA` 综合表现选配置；**严禁为了 HOTA 好看选 IDSW 暴涨/MOTA 掉分的配置**（V1 已踩过这个坑）。锁定一个候选后，才**一次性**在 `mot17_train_frcnn_half_val`、MOT20（`full` 或 `half_val`）和 `dancetrack_val_full` 上做盲测泛化验收（不得根据盲测结果回头调参再刷同一盲测集，若调参必须换用新的外部验证数据并如实披露）。

### P2：补充更强的对手与系统级能力（口径 B）

- **Deep OC-SORT / Hybrid-SORT / BoostTrack++**：若网络方便可用 `gh-proxy` 拉官方源码到 `G:\基准测试\_external_trackers\` 按现有隔离模式扩 adapter（注意 Deep OC-SORT 官方 repo 名可能是 `GerardMaggiolino/Deep-OC-SORT`，StrongSORT 为 GPL-3.0 绝不进 MIT 仓库）。也可用本机 Ultralytics 8.4.148 内置 `DeepOCSORT`/`Hybrid` 等作为补充参照（标签明确标“Ultralytics 内置实现”）。
- **TrackTrack `dets_95` 完全体**：用 YOLO26s 在 `imgsz=1440` 下额外输出一份 NMS IoU=0.95 的宽松候选（`conf=0.03`）作为 TrackTrack 的 `dets_95` 输入，并同步测试我们原型的“特权低分/被抑制候选池只延寿不出生”（已在 `MotV2Config` 通过 `track_low_thresh` + `birth_conf_thresh` 体现核心思想：低分只匹配已有轨不新建）。
- **ROI 局部重检测（我们产品独有的检测器内能力）**：纯 tracker 测试冻结后再做系统级增强——对丢失成熟轨在阻尼预测框处调局部 ROI 检测并用外观原型过滤找回，能同时提升 AssA 和 DetA；评测时与纯 `update(dets)` 口径分表报告。

### P3：胜出后落地 Python + Rust 双实现（严格遵守仓库契约）

只有当 Python 原型在 `half_dev` 调优后、且在 `half_val`/MOT20 盲测上明确压过同口径最强官方开源基线（HOTA、AssA、IDF1 同时胜出，IDSW 更低）后，才进入产品落地：
1. 先读 `docs/rust-tracker-core.md` §3 全部契约。新增独立模块（如 `ai/mot_v2/` + `rust/omintrack/src/mot_v2*.rs`），通过显式 opt-in profile/参数接入，**保持现有 `DetectionTracker` 默认行为与旧 13 个 golden 完全不变**。
2. Rust 全 `f64`，矩阵求逆用显式 LU/Cholesky 保持一致路径，所有并列 tie-break 规则确定性固定（`track_id` / 索引升序）。外观相似度只对通过几何门的候选对计算以省算力。
3. 改 `rust/` 后必须执行：
   `venv\Scripts\python.exe -m maturin develop --manifest-path rust\omintrack\Cargo.toml --release`
4. 新增 `mot_v2` 双端等价测试（目标坐标容差远小于 `1e-6`、ID/状态精确一致）与专属新 golden；运行：
   - `pytest tests/test_tracker_rust_equivalence.py`
   - `pytest tests/test_tracker_snapshot.py`（老快照不应变）
   - 全套件 `pytest tests/`（并解决 P0.5 记录的原生 teardown 崩溃隔离问题）
5. 同步 `docs/` 设计文档状态头与 `PROJECT_BIBLE.md`（§11.2、§16），按 `<type>(<scope>): <summary>` 提交，body 列契约要点。

---

## 7. 工程踩坑备忘（下次少花一小时排错）

1. **Windows 多进程 fork 炸弹（本次真实发生过，务必牢记）**：
   - 任何包含 `ProcessPoolExecutor` 的脚本（包括调用了内部用 `ProcessPoolExecutor` 的 `benchmark.run_mot_v2_ablation.run_experiment` 的脚本）**必须写 `if __name__ == "__main__": main()` 保护**，绝不能把主流程裸写在模块顶层。Windows spawn 会让每个子进程重新执行主脚本顶层代码，瞬间递归派生成百上千个进程把 CPU 打满并导致 `BrokenProcessPool`（本次我犯过一次，已通过 `taskkill` 精准清理，并已安全重跑出正确结果）。
   - 调外部官方运行器时**只用 `ThreadPoolExecutor` + `subprocess.run`**（像 `benchmark/run_mot_v2_official_baselines.py` 那样），主进程顺序跑 `run_trackeval_for_tags`，最稳。
2. **不要按名字滥杀进程**：机器上还有用户自己的 `comfy-mcp.exe` 进程（PID 27124、30728）和其他目录（如 `E:\论文\Vision Bata\...`）的实验任务。停后台任务时只用 `Get-CimInstance Win32_Process -Filter "Name='python.exe'"` 匹配我们精确的脚本路径/参数并核对 PID 后 `taskkill /PID <pid> /T /F`（不要用 `/T` 杀 `pwsh.exe` 外壳）。
3. **Python 脚本路径**：把临时 `.py` 放在 `%TEMP%` 运行时，Python 把脚本目录而非当前目录放进 `sys.path[0]`，脚本第一行必须写 `sys.path.insert(0, r'E:\Vision Bata')`。永远写临时 `.py` 文件用 PowerShell `@'...'@` 单引号 here-string + `Set-Content -Encoding UTF8` 落盘，不要在 PowerShell 里用双引号 `python -c "..."` 嵌套引号。
4. **PowerShell 输出混排**：不要在一条管道里混用 `Select-Object` 对象和裸字符串（Format-Table 会把后续字符串渲染成空白）；分开写或用 `Write-Output`。PowerShell 重定向日志用 `*> $env:TEMP\xxx.log` 后，读日志确认进程退出码（`EXIT` 写入文件末尾）。
5. **网络与下载**：
   - Windows `curl.exe` 必须加 `--ssl-no-revoke`（否则报 `schannel CRYPT_E_REVOCATION_OFFLINE` 直接失败），并加 `--max-time 25` **硬墙钟超时**（Python `requests` 的 `read timeout` 只要慢流每 20 秒来 1 字节就不会超时，曾把下载吊死十几分钟）。
   - 多线程下载文件时不要跨几十线程共享一个默认 `HTTPAdapter`（默认 `pool_maxsize=10` 会把 48 线程卡成 10 并发）；用每线程独立 Session 或直接 `requests.get`/`curl`。
   - 记录下载进度时，**必须统计真实成功且通过文件完整性校验的数量**，不能用 `as_completed` 完成数（本次因此漏了 157~511 张 JPG，靠 EOI 校验 + curl 重试才补齐）。
   - hf-mirror 的 API `/api/datasets/<repo>` 返回 `siblings` 全量文件列表（注意限流 429，单次拉取不要循环猛刷）；大 zip 走 `cas-bridge.xethub.hf.co` 只有 ~0.1MB/s，小文本 `/resolve/main/` 几 MB 走 hf-mirror 很快（1~2 秒）。
6. **工具使用细节**：同一文件不要并行发多个 `apply_patch`（会互相覆盖行号导致部分 hunk 丢失）；`apply_patch` 遇到中文箭头/标点可能匹配失败，此时用 Python 读行、`assert` 原内容后按索引替换并 `ast.parse` 校验最可靠。
7. **License 红线**：本仓库现为 MIT（`e8cb5a1`）。Ultralytics 为 AGPL-3.0、StrongSORT 为 GPL-3.0，其代码只能在仓库外隔离沙箱算基线分数，**严禁复制粘贴进 `ai/` 或 `rust/`**。ByteTrack / BoT-SORT / OC-SORT / TrackTrack 虽为 MIT，但为了架构干净与自研创新，同样只作外部基线，产品代码按算法原理 clean-room 自写。
8. **PowerShell 后台日志缓冲（2026-12-24 实测踩坑）**：在本机 PowerShell 7 里，`cmd *> log.txt` 会把原生子进程的 stdout/stderr 转成流对象送进 `Out-File`（有内部 `StreamWriter` 缓冲），即使 Python 用 `print(..., flush=True)`，前几百行也可能十几分钟不落盘，导致误判进程假死或误读断点状态。后台长任务统一用 **`cmd > log.txt 2>&1`**（直接字节重定向）或在 Python 驱动里 `open(log_path, 'wb')` 后把文件句柄传给 `subprocess.run(..., stdout=fh, stderr=subprocess.STDOUT)`。
9. **父 pytest 不要乱加孤立 `-X utf8`**：`tests/test_visioncore_e2e_evidence.py::test_cli_end_to_end_via_subprocess` 用 `subprocess.run(text=True)`（未指定 `encoding`）按父进程 locale 解码子进程输出。父进程加 `-X utf8` 后父端按 UTF-8 解码，但 `sys.executable` 是 venv 重定向器、子进程不继承 `-X utf8`、按 GBK 输出中文 JSON，导致子进程 stdout 读取线程抛 `UnicodeDecodeError` 返回 `None`。全套件用仓库标准 `venv\Scripts\python.exe -m pytest tests/`；独立中文脚本自己加 `-X utf8` 即可。
10. **ORT / torch 线程池不认进程绑核掩码**：ONNX Runtime `SessionOptions` 默认 `intra_op_num_threads=0` 按物理机核数建线程池，绑到 2 核进程里会 24 线程自旋卡死吞吐（实测默认组 150s 跑不完 35 个 batch，改 2 线程后 738 crops/s）。凡是限制 CPU 亲和性的实验/特征提取，ORT `cpu_threads` 与 `torch.set_num_threads` 都要对齐实际可用核数（仓库已内置 `available_cpu_count()`）。
11. **与机器上其它目录的用户计时实验共存规范（2026-12-24 实测）**：机器上有 `E:\论文\Vision Bata\experiments\...` 的正式 CPU 吞吐/时延矩阵，worker 绑在逻辑 CPU `0..7`（物理核 `0–3`）。**绝对不要杀、暂停、重命名或修改这些进程/目录**。需要并行推进本仓库实验时：
    - 用亲和性启动器（`SetProcessAffinityMask` 后 `subprocess.call` 继承，退出码用有符号 32 位传回，避免 `0xC0000005` 无符号溢出 `OverflowError`）把本仓库进程限制在逻辑核 `8..23`（物理核 `4–11`）内，且错开各子任务的物理核；
    - 定期检查对方 `matrix_run.log` 是否出现 `FAILED` 及完成轮次 `wall` / `inference_output_ratio` 是否漂移（本轮并行期间对方几十轮全部 `ok`、wall 稳定在 35.1–36.1s）；
    - 停本仓库自己的进程时，必须同时核对命令行子串（注意 `'build_mot_v2_caches.py' in cmd_list` 对带 `'benchmark/'` 前缀的元素会因精确相等失败，要拼接字符串或逐元素子串匹配）和当前 CPU 亲和性集合双重确认后才按 PID 停；优先只杀子工作进程，不要用 `/T` 带掉外层 `pwsh` 外壳。
12. **工具调用纪律**：`apply_patch` 单次调用中同一文件只能出现一次 `*** Update File:`（内部用多个 `@@` 段分隔多处修改），且不要留空的尾部 Update 块；需要“先生成/写入脚本或 spec JSON、再立即执行”的两步操作时，**绝不能放在同一个并行工具批次里**（后发的执行会先于文件落盘运行，实测已踩两次），必须串行或放在同一 shell 命令内顺序执行。

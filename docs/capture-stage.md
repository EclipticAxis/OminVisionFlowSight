# CaptureStage 与 CoreFrame 入口契约

> **版本**：1.3.1（2026-12-09）<br>
> **范围**：`visioncore/pipeline/stages/capture_stage.py`、`visioncore/pipeline/frame_context.py`、`ai/inference.py`、`visioncore/pipeline/stages/inferworker_postprocess_stage.py`、`tests/test_capture_stage.py`、`tests/test_core_frame_submission.py`、`tests/test_frame_context_decision_cache.py`、`tests/test_core_frame_replay_integration.py`、`PROJECT_BIBLE.md`<br>
> **状态**：1.3.x 已合入 main（PR #42 → `91b866b`）；1.2.x 已合入 main（PR #38 → `cfde995`）

## 目标与背景

FileFrameSource 已能产出带 `frame_id/timestamp/source_id` 的 CoreFrame，但旧
`submit_frame(np.ndarray)` 只接收图像，Worker 另起编号和到达时间。源身份与
时序因此在入口丢失。本阶段增加 CaptureStage 和 `submit_core_frame`，把
Frame 信封完整送入 InferWorker，同时保持裸数组入口兼容。

本阶段不改默认 Legacy/Pipeline 开关，不接入真实 CameraFrameSource。

## 架构

```text
FrameSource
  → CaptureStage.process
      context.frame / context.timestamp / capture.* metadata
  → InferWorker.submit_core_frame
      Worker frame_id + submitted_ts + source_ts/source_frame_id/source_id
  → Legacy / Pipeline
      detection.source_frame_id / source_ts / source_id
```

## 契约

| 项 | 约定 |
|----|------|
| CaptureStage.initialize | 调用 source.open；失败时 close 并原样抛出 |
| CaptureStage.process | 非 EOF 写 `context.frame` 与 `context.timestamp=frame.timestamp`；写 `capture.source_id` 和 `capture.eof=False` |
| EOF | `context.frame=None`、`capture.eof=True`；不 close、不把正常耗尽当异常，health_check 不因此变 False |
| CaptureStage.shutdown | 调用 source.close，幂等且异常仅记录，不向外抛 |
| 线程安全 | CaptureStage 与 FrameSource 实例非线程安全，由单 Pipeline owner 线程驱动 |
| submit_core_frame | 接收 slot_id + CoreFrame；保留单槽位覆盖和注册语义 |
| frame_id | 每次接受提交后由 Worker 自增并决定 should_infer 相位；CoreFrame 与裸数组一致，源重开不得重置 |
| source_frame_id | 保存 CoreFrame.frame_id，仅用于输出/Pipeline 内部溯源，不参与调度相位 |
| submitted_ts | 始终为到达时的 `time.monotonic()`；用于 PipelineContext、TargetManager.last_seen、Legacy bypass 和 latency，不另设 arrival_ts 副本 |
| source_ts | 保存 CoreFrame.timestamp，仅用于 det.source_ts 和 Pipeline 内部 CoreFrame.timestamp 元数据；不得进入 last_seen 或 stale/removal 计算 |
| 裸数组 source_ts | 裸数组没有外部源时间戳，采集源时间就是到达 monotonic；与 CoreFrame 的自定义源域是明确的入口差异 |
| 时钟域 | 生命周期只使用 arrival monotonic；源时间允许 monotonic、wall-clock 或会话相对值，但只能作为元数据，不得参与生命周期 |
| source_id | Pipeline 使用传入值；表示**检测来源**而非最近 submit 渠道，只有 CoreFrame 来源的检测才写该键 |
| 裸数组入口 | `submitted_ts=now`，`source_ts/source_frame_id/source_id=None` 并回退到 Worker 值；输出结构与 Legacy/Pipeline 旧行为不变 |
| 跳帧 | 继续复用上一命中帧检测，predicted/source_frame_id 语义不变 |

## 测试契约

- CaptureStage 用真实 Pipeline 驱动 Dummy/FileFrameSource，验证生命周期、像素、
  身份、时序、EOF metadata 和资源清理。
- CoreFrame 入口用真实矩形处理链，分别验证 Legacy/Pipeline 的源 ID、源帧号、
  源时间与 TargetManager 时间一致。
- 文件回放覆盖双 slot、stride=2、EOF、另一 slot 继续处理；观察值深拷贝。
- 裸数组命中帧与 CoreFrame 混用后不得残留 source_id；旧提交/处理签名保持兼容。
- 极老或未来的 frame.timestamp 不得改变 throttle；latency 只按 submitted_ts 计算。
- 兼容层必须按 stub 实际签名逐字段传递 source_ts/source_frame_id/source_id；
  **kwargs 才全传，零字段走旧调用，禁止识别一个字段就全传所有字段。
- 源时间为会话相对 0、wall-clock epoch、monotonic 三类时，last_seen 均只能
  落在到达 monotonic 区间；不得出现“刚到就 LOST”或“永不过期”。
- Worker frame_id 决定 stride；源 frame_id 可重置/重复/不从 0 开始，但不得
  改变首帧相位或 Worker 的连续调度。
- 裸数组命中帧不得残留 source_id；裸数组触发跳帧时若只是复用上一
  CoreFrame 命中检测，则保留该检测的 source_id 是合法且必要的来源语义。
- 旧签名插桩兼容通过 `inspect.signature` 预先选择调用，函数体只执行一次；
  不允许通过捕获 TypeError 重试，避免吞异常和重复副作用。
- 签名选择决策按稳定 callable 弱引用缓存：绑定方法以 `__func__` 为键，
  普通函数、实例 lambda、partial 等以自身为键；缓存只保存“旧调用 /
  `**kwargs` 全传 / 声明子集”，不保存帧数据或调用参数。不可弱引用或不可
  哈希的 callable 回退为每次现算；锁只保护缓存读写，签名分析在锁外执行。
- 替换 callable / monkeypatch 必须产生新缓存键；不支持原地修改同一
  callable 的 `__signature__` 后继续沿用旧决策。缓存命中与否都必须保持
  窄签名筛选、函数体恰好执行一次和内部 TypeError 原样传播。
- `inspect.signature` 抛 TypeError/ValueError 时，本次仍按旧调用回退，但
  失败决策不得写入缓存；下一次必须重新分析，签名能力恢复后自愈并缓存
  成功决策。只有成功分析得到的“无上下文字段”旧调用才可缓存。

## 维护指南

1. 不得把 frame.timestamp 用于 throttle、stride 或 TargetManager.last_seen；
   也不得把 source_frame_id 当 Worker 调度序号，避免源控制生命周期。
   submitted_ts 同时是到达时间与 latency 基准，不再保留冗余 arrival_ts。
2. 新输出字段只允许出现在 CoreFrame 入口；裸数组路径不得增加 dict 键。
3. CaptureStage EOF 由 metadata 表达，调用方在继续 Detector 前必须检查
   `context.frame` / `capture.eof`，不得把 EOF 当设备故障。
4. 当前 orphan `ai/inference_controller.py` 不在本阶段镜像范围；未来接管时
   必须补齐同等 CoreFrame 语义和测试。
5. 本阶段不代表真实摄像头、MainWindow 显示或 CaptureStage 自动接入生产
   主窗口已落地。
6. 修改签名缓存键或决策值时，必须运行
   `tests/test_frame_context_decision_cache.py` 与 CoreFrame 提交/回放测试；
   不得用捕获函数体 TypeError 后重试来代替签名预选。

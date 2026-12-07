# CaptureStage 与 CoreFrame 入口契约

> **版本**：1.0.0（2026-12-07）<br>
> **范围**：`visioncore/pipeline/stages/capture_stage.py`、`ai/inference.py`、`visioncore/pipeline/stages/inferworker_postprocess_stage.py`、`tests/test_capture_stage.py`、`tests/test_core_frame_submission.py`、`tests/test_core_frame_replay_integration.py`、`PROJECT_BIBLE.md`<br>
> **状态**：已实现并验证，待评审；CaptureStage/CoreFrame 联合相关 203 项通过，全套件 1816 项通过、1 项跳过（2026-12-07）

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
      frame_id + submitted_ts + source_id + arrival_ts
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
| frame_id | 使用 CoreFrame.frame_id，不再由 Worker 自增 |
| submitted_ts | 优先 CoreFrame.timestamp；非正值回退到达 monotonic。用于 source_ts、Pipeline ctx 和 TargetManager.last_seen |
| arrival_ts | 到达时的 `time.monotonic()`，仅用于 throttle 与 latency 基准，不覆盖源时间 |
| 时钟域 | CoreFrame.timestamp 必须与 `time.monotonic()` 同域；wall-clock 不得进入生命周期 |
| source_id | Pipeline 使用传入值；表示**检测来源**而非最近 submit 渠道，只有 CoreFrame 来源的检测才写该键 |
| 裸数组入口 | `submitted_ts=arrival_ts=now`、`source_id=None`；输出结构与 Legacy/Pipeline 旧行为不变 |
| 跳帧 | 继续复用上一命中帧检测，predicted/source_frame_id 语义不变 |

## 测试契约

- CaptureStage 用真实 Pipeline 驱动 Dummy/FileFrameSource，验证生命周期、像素、
  身份、时序、EOF metadata 和资源清理。
- CoreFrame 入口用真实矩形处理链，分别验证 Legacy/Pipeline 的源 ID、源帧号、
  源时间与 TargetManager 时间一致。
- 文件回放覆盖双 slot、stride=2、EOF、另一 slot 继续处理；观察值深拷贝。
- 裸数组命中帧与 CoreFrame 混用后不得残留 source_id；旧提交/处理签名保持兼容。
- 极老或未来的 frame.timestamp 不得改变 throttle；latency 只按到达时刻计算。
- 裸数组命中帧不得残留 source_id；裸数组触发跳帧时若只是复用上一
  CoreFrame 命中检测，则保留该检测的 source_id 是合法且必要的来源语义。
- 旧签名插桩兼容通过 `inspect.signature` 预先选择调用，函数体只执行一次；
  不允许通过捕获 TypeError 重试，避免吞异常和重复副作用。

## 维护指南

1. 不得把 frame.timestamp 用于 throttle；也不得把 arrival_ts 写入
   TargetManager.last_seen，避免回放时间与处理延迟混用。
2. 新输出字段只允许出现在 CoreFrame 入口；裸数组路径不得增加 dict 键。
3. CaptureStage EOF 由 metadata 表达，调用方在继续 Detector 前必须检查
   `context.frame` / `capture.eof`，不得把 EOF 当设备故障。
4. 当前 orphan `ai/inference_controller.py` 不在本阶段镜像范围；未来接管时
   必须补齐同等 CoreFrame 语义和测试。
5. 本阶段不代表真实摄像头、MainWindow 显示或 CaptureStage 自动接入生产
   主窗口已落地。

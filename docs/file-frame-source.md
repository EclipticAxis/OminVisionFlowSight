# FileFrameSource 与录像回放契约

> **版本**：1.0.0（2026-12-07）<br>
> **范围**：`visioncore/source/file_source.py`、`visioncore/source/__init__.py`、`tests/test_file_frame_source.py`、`tests/test_file_source_replay_integration.py`、`docs/inferworker-pipeline-parity.md`、`PROJECT_BIBLE.md`<br>
> **状态**：已实现并验证，待评审；FileFrameSource/回放相关 89 项通过，全套件 1785 项通过、1 项跳过（2026-12-07）

## 目标与背景

VisionCore 的 FrameSource 已有统一生命周期和 Dummy 实现，但缺少可重复的
真实文件输入。`FileFrameSource` 用磁盘中的 RGB 帧序列或常见视频文件提供
生产可用的回放入口，使采集接入前先具备确定性的集成测试底座。

本阶段只交付文件源与回放测试，不接入真实摄像头、不改变 Legacy 默认
开关、不把临时测试资产提交进仓库。

## 架构

```text
.npz（RGB） ─┐
             ├─ FileFrameSource → CoreFrame(RGB) → InferWorker.submit_frame
视频（BGR） ─┘    open/read/close       Legacy / Pipeline
                                              → Qt detection_ready
                                              → TargetManager / EventBus
```

文件源是 `visioncore.source` 中唯一需要 OpenCV 视频读取的实现；cv2 只在
打开视频时懒导入，导入包本身不加载 cv2。

## 契约

| 项 | 约定 |
|----|------|
| 构造 | `FileFrameSource(path, source_id=None, loop=False)`；路径必须存在且为文件 |
| 格式 | `.npz` 支持 `frames` 数组；视频支持 mp4/avi/mkv/mov/m4v/wmv，其他扩展名拒绝 |
| NPZ 数组 | 必须 `N,H,W,3`、uint8、N>0，`allow_pickle=False`，内容已经是 RGB |
| 视频色彩 | OpenCV 输出 BGR，边界统一转 RGB；不改变现有 InferWorker RGB 契约 |
| open | 幂等；资源初始化失败抛 FrameSourceError，失败后 close 仍安全 |
| read | 未 open 抛 RuntimeError；EOF 返回 None，之后重复 read 仍为 None |
| close | 幂等、绝不抛异常，释放 NPZ/VideoCapture 资源 |
| reopen | close 后重新 open 开始新会话，position 与 frame_id 重置 |
| frame_id | 同一会话从 0 严格递增；loop 回绕不重置，close/open 才重置 |
| position | 当前会话累计交付帧数；NPZ 读游标与视频解码位置独立，loop 回绕不重置 |
| timestamp | 使用 `time.monotonic()`，保证递增；不得使用视频录制时间或 wall-clock |
| loop | 默认 False；True 时循环位置，视频允许通过 reopen 保证容器兼容 |
| health_check | 资源打开且可用；EOF 本身不是故障，close 后为 False |
| 图像所有权 | NPZ 读出复制，视频色彩转换生成新数组，调用方不得改写源缓存 |
| factory | 注册 kind=`file`，可用 `create_frame_source("file", path=...)` 构造 |

## 回放测试契约

- 测试用 `tmp_path` 生成小型 NPZ，不依赖摄像头、GPU、模型文件或视频编码器。
- 两 slot 各 8 帧交错输入，`infer_stride=2`，真实运行 InferWorker QThread。
- Legacy 与 Pipeline 使用独立 Worker 跑同一文件，比较逐帧检测、track、
  predicted 标记、TargetManager 终态与生命周期事件。
- 一个 slot EOF 后另一个 slot 必须继续处理；EOF 断流后由真实 tick 推进
  目标生命周期，不用 fake TargetManager。
- 时序字段 `source_ts` / `latency_ms` 不参与跨模式逐值比较；观察值必须深拷贝。
- 真实视频仅在小 MJPG 用例中验证 BGR→RGB 与回绕；编码器不可用时明确跳过，
  不影响确定性 NPZ 主路径。

## 维护指南

1. 新格式必须补充构造校验、色彩契约和对应小文件测试，禁止引入大媒体资产。
2. 新 Source 必须保持 read 的 None 语义、close 幂等和 monotonic 时间域；
   不得把录制时间直接用于 TargetManager.last_seen。
3. 修改 loop 时不得让 frame_id 在会话内回退；只有新会话才能重置。
4. 回放测试不得 fake RectangleDetector、RectangleTracker、TargetManager
   或整个 `_process_slot_frame`；只允许屏蔽 YOLO 初始化与主推理。
5. 本阶段不代表真实 CameraFrameSource 或 MainWindow 显示已接入；这些仍是
   后续里程碑，不能借回放结果宣称完整采集→显示端到端已覆盖。
6. 回归命令：

   ```powershell
   venv\Scripts\python.exe -m pytest tests/test_file_frame_source.py tests/test_file_source_replay_integration.py tests/test_frame_source.py -q
   ```

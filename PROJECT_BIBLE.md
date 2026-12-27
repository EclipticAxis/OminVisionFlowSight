# VisionBata（VisionDataPlatform）项目白皮书

> **版本**：1.3.2
> **最后更新**：2026-12-08
> **文档类型**：项目全量技术白皮书（PROJECT BIBLE）  
> **目标读者**：新开发者、AI Agent、项目维护者  

---

## 目录

1. [项目概述](#1-项目概述)
2. [项目目标](#2-项目目标)
3. [核心功能](#3-核心功能)
4. [技术栈](#4-技术栈)
5. [系统架构](#5-系统架构)
6. [模块说明](#6-模块说明)
7. [数据流](#7-数据流)
8. [算法设计](#8-算法设计)
9. [配置系统](#9-配置系统)
10. [构建部署](#10-构建部署)
11. [当前状态](#11-当前状态)
12. [技术债务](#12-技术债务)
13. [风险分析](#13-风险分析)
14. [未来规划](#14-未来规划)
15. [开发建议](#15-开发建议)
16. [Agent 接入指南](#16-agent-接入指南)

---

## 1. 项目概述

### 1.1 系统定位

VisionBata（内部代号 VisionDataPlatform，简称 VDP）是一个**桌面级实时多路摄像头视觉检测平台**。它是一站式的视频监控智能分析工具，在一台普通 PC 上即可同时接入最多 4 路摄像头，实时执行 AI 目标检测、目标跟踪、手势识别、矩形物体检测、头部属性分类等多维度视觉分析。

### 1.2 适用场景

| 场景 | 说明 |
|------|------|
| **安防监控** | 实时人体检测与跟踪，多路画面同时监控 |
| **工业质检** | 矩形金属件/标牌检测、边缘完整性分析 |
| **人机交互** | 手势识别（举手、挥手、OK、点赞等）用于无接触控制 |
| **行为分析** | 摔倒检测、蹲下检测、人物姿态估计 |
| **出入口管理** | 人脸/头部属性（帽子、口罩、墨镜）检测 |
| **轻量部署** | 单台 PC + USB 摄像头即可运行，无需 GPU 集群 |

### 1.3 解决的核心问题

1. **多路摄像头同时 AI 分析**：共享一个推理线程，避免 GPU/CPU 资源争抢。
2. **检测与跟踪一体化**：YOLO 检测 + 卡尔曼跟踪形成完整的目标生命周期管理。
3. **多模型后端灵活切换**：同一工程内支持 YOLOv8、YOLO26、ONNX Runtime（DirectML GPU 加速）、UHD 轻量人体检测等多种后端，通过文件名自动识别。
4. **跳帧预测降低算力需求**：推理帧间隔（infer_stride）机制 + 卡尔曼预测填充，在维持视觉流畅度的同时大幅降低推理频率。
5. **目标消失后重找回**：基于卡尔曼预测的 ROI 裁剪重检测，自动找回被遮挡后重新出现的目标。
6. **异常检测自适应恢复**：_FilterAdaptor + _HealthMonitor 双重机制，运行时自动检测并修正算法异常。

---

## 2. 项目目标

### 2.1 主要目标

- 构建一个可扩展、模块化的视觉检测桌面应用
- 支持多种 AI 模型后端（PyTorch / ONNX / ONNX+DirectML）的无缝切换
- 提供企业级的卡尔曼跟踪能力（UKF/MCUKF/Manifold UKF + AUTO 自适应）
- 在 CPU 设备上保持实时性（≥15fps 推理 + 显示）

### 2.2 次要目标

- 支持多维度识别能力：目标检测、姿态估计、OBB 旋转框、矩形检测、手势识别、头部属性分类
- 提供完整录像能力（H.264 MP4）
- 提供专业级暗色主题 GUI
- 保持配置的持久化与可调整性

---

## 3. 核心功能

### 3.1 功能矩阵

| 维度 | 功能 | 状态 | 依赖 |
|------|------|------|------|
| **采集** | 多路 USB/IP 摄像头同时接入（最多 4 路） | ✅ 完整 | PyAV DirectShow |
| **检测** | YOLOv8/YOLO26 通用目标检测（80 类 COCO） | ✅ 完整 | ultralytics / ONNX |
| **检测** | OBB 有向目标检测（旋转框） | ✅ 完整 | YOLO26 .pt / ONNX |
| **检测** | UHD 64x64 轻量人体检测（CPU 优先） | ✅ 完整 | PINTO0309 ONNX |
| **跟踪** | 多目标卡尔曼跟踪（UKF / MCUKF / Manifold UKF） | ✅ 完整 | 纯 NumPy |
| **跟踪** | AUTO 自适应滤波器切换 | ✅ 完整 | _FilterAdaptor |
| **跟踪** | OBB polygon 关联跟踪 | ✅ 完整 | 第二阶段 |
| **跟踪** | 跳帧预测填充（predicted detections） | ✅ 完整 | tracker.py |
| **重检测** | 卡尔曼预测 ROI 裁剪重检测 | ✅ 完整 | tracker + 回调 |
| **姿态** | 17 点 COCO 人体骨架 + 绘制 | ✅ 完整 | YOLOv8-pose |
| **手势** | 身体姿态手势（举手/摔倒/蹲下/双臂展开等） | ✅ 完整 | 纯几何 |
| **手势** | 手部手指手势（OK/点赞/数字 1~5/握拳等） | ✅ 完整 | MediaPipe 0.10.14 |
| **矩形** | Canny + 轮廓矩形检测 + 线性卡尔曼跟踪 | ✅ 完整 | OpenCV |
| **头部属性** | 帽子/口罩/墨镜/眼睛开闭/嘴巴开闭 | ✅ 完整 | PINTO0309 CHC ONNX |
| **ReID** | OSNet-x0.25 行人重识别（256×128→512 维 embedding，匹配外观加权 0.4；mock 止损门控） | ✅ 完整 | PINTO0309 OSNet ONNX |
| **去噪** | 双边滤波 / NL-Means 预处理 | ✅ 完整 | OpenCV |
| **超分辨率** | ESPCN x4 小目标增强 | ✅ 完整（可选） | cv2.dnn_superres |
| **深度** | 单目深度估计实时预览（yolo26s-depth，Inferno 伪彩，与检测互斥） | ✅ 完整 | ultralytics |
| **录像** | H.264 MP4 多路同时录制 | ✅ 完整 | PyAV |
| **GUI** | 暗色主题 Fusion 风格 + 动画系统 | ✅ 完整 | PyQt6 |

### 3.2 功能开关

大部分高级功能可通过 GUI 独立开关：
- 人体检测、骨骼绘制、手势模式
- 矩形检测（含灵敏度/颜色阈值）
- 去噪方法与强度
- 滤波器类型选择
- ROI 重检测参数
- 头部属性分类
- 跟踪增强六开关 NSA-KF / OCM / HMIoU / ORU / OCR / TCM（默认全部关闭 opt-in，[设计](docs/tracker-nsa-ocm-hmiou.md)、[设计](docs/tracker-oru-ocr-tcm.md)）
- 深度视频预览（与检测推理互斥，[设计](docs/depth-video.md)）

---

## 4. 技术栈

### 4.1 核心依赖

| 类别 | 库 | 版本要求 | 用途 |
|------|-----|---------|------|
| **GUI 框架** | PyQt6 | ≥6.2.0 | 主窗口、摄像头网格、设置对话框、信号槽、Fusion 风格 |
| **推理引擎** | ultralytics | ≥8.0.0 | YOLOv8/YOLO26 .pt 推理 |
| **推理引擎** | onnxruntime-directml | ≥1.24.0 | ONNX 推理 + DirectML GPU 加速 |
| **推理引擎** | onnx | ≥1.22.0 | ONNX 模型解析 |
| **深度学习** | torch | ≥2.0.0 | PyTorch 后端 |
| **数值计算** | numpy | ≥1.21.0 | 卡尔曼滤波、数组运算、几何计算 |
| **图像处理** | opencv-python | ≥4.5.0 | Canny/轮廓/CLAHE、去噪、颜色转换、超分辨率 |
| **摄像头采集** | av (PyAV) | ≥10.0.0 | DirectShow 摄像头采集 + H.264 录像 |
| **手部手势** | mediapipe | ≥0.10.14,<0.10.15 | 手部关键点（旧式 Solutions API） |

### 4.2 技术选型理由

| 选型 | 理由 |
|------|------|
| **PyQt6** | Windows 原生体验、丰富的信号槽机制、成熟的 Fusion 主题、QThread 线程模型 |
| **PyAV (av)** | 比 OpenCV VideoCapture 更稳定的 DirectShow 支持、原生 H.264 编码、帧级控制 |
| **纯 NumPy 卡尔曼** | 无外部滤波库依赖（不依赖 filterpy）、完全可控的参数调优、三种 UKF 变体统一接口 |
| **ONNX Runtime DirectML** | Windows 原生 GPU 加速、无需 CUDA、AMD/NVIDIA/Intel 通用 |
| **PINTO0309 模型** | 社区广泛验证的轻量 ONNX 模型、64x64 超低分辨率输入、CPU 友好 |

### 4.3 语言与运行环境

- **语言**：Python 3.11（venv 虚拟环境）
- **操作系统**：Windows 10/11（DirectShow 依赖）
- **硬件最低要求**：CPU 4 核、8GB RAM、USB 摄像头
- **推荐硬件**：带 DirectX 12 GPU（用于 DirectML 加速）

---

## 5. 系统架构

### 5.1 分层架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                      GUI 表现层 (gui/)                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  MainWindow  │  │  CameraCell  │  │  SettingsDialog      │   │
│  │  主窗口调度   │  │  画面+叠加   │  │  QSettings 持久化     │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  theme.py    │  │ animations   │  │  safe_widgets/splash │   │
│  │  暗色主题     │  │  动画系统     │  │  交互辅助             │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                      推理引擎层 (ai/)                            │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              InferWorker (QThread)  ← 核心推理线程         │   │
│  │  双缓冲 → 去噪 → 多后端推理 → 跟踪 → 手势/矩形/头部属性     │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌───────────┐ ┌──────────┐ ┌──────────┐ ┌────────────────┐   │
│  │ OnnxYolo  │ │ Yolo26   │ │ Uhd      │ │ HeadClassifier │   │
│  │ Backend   │ │ Backend  │ │ Backend  │ │ Backend        │   │
│  ├───────────┤ ├──────────┤ ├──────────┤ ├────────────────┤   │
│  │ ONNX+     │ │ ultralyt │ │ 64x64    │ │ Hat/Mask/      │   │
│  │ DirectML  │ │ .pt      │ │ ONNX     │ │ Eye/Mouth      │   │
│  └───────────┘ └──────────┘ └──────────┘ └────────────────┘   │
│  ┌───────────────┐  ┌──────────────┐  ┌────────────────────┐   │
│  │DetectionTrack │  │ Rectangle    │  │ Gesture/Hand       │   │
│  │UKF/MCUKF/     │  │ Detector +   │  │ GestureRecognizer  │   │
│  │Manifold+AUTO  │  │ Tracker(KF)  │  │ (17点几何/MediaP)  │   │
│  └───────────────┘  └──────────────┘  └────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                     数据模型层 (ai/)                             │
│  ┌──────────────────┐  ┌──────────────────┐                     │
│  │  Detection       │  │  ModelTask       │                     │
│  │  (统一检测容器)    │  │  (DETECT/POSE/   │                     │
│  │  + polygon IoU   │  │   OBB 枚举)      │                     │
│  └──────────────────┘  └──────────────────┘                     │
├─────────────────────────────────────────────────────────────────┤
│                    摄像头采集层 (camera/)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │ CameraCapture│  │ VideoRecorder│  │ CameraInfo/scan      │   │
│  │ 多 worker 管理│  │ H.264 MP4    │  │ 三级设备枚举           │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                    硬件/系统层                                    │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │ 摄像头   │  │ 摄像头   │  │ 摄像头   │  │ 摄像头        │   │
│  │ USB #0   │  │ USB #1   │  │ USB #2   │  │ USB #3       │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 线程模型

```
┌─────────────────────────────────────────┐
│         QApplication 主线程 (GUI)         │
│  MainWindow → CameraCell × 4 → paintEvent│
│                    ▲                      │
│    detection_ready (QueuedConnection)     │
│                    │                      │
├────────────────────┼──────────────────────┤
│                    │                      │
│  ┌─────────────────┴───────────────────┐ │
│  │   InferWorker 线程 (推理线程)         │ │
│  │   共享1个，服务全部 4 个槽位           │ │
│  └─────────────────────────────────────┘ │
│                    ▲                      │
│      submit_frame (DirectConnection)      │
│                    │                      │
├────────────────────┼──────────────────────┤
│                    │                      │
│  ┌─────────────────┴───────────────────┐ │
│  │ SingleCameraWorker × N (采集线程)     │ │
│  │ 每个槽位 1 个 PyAV DirectShow 线程     │ │
│  └─────────────────────────────────────┘ │
└─────────────────────────────────────────┘

录像: ThreadPoolExecutor(max_workers=4) 守护线程池
```

### 5.3 架构特点

| 特点 | 说明 |
|------|------|
| **共享推理** | 1 个 InferWorker 服务全部槽位，避免 GPU 争抢和多模型多实例内存爆炸 |
| **双缓冲** | 每槽位独立的 `_FrameSlot`，采集线程无锁写入，推理线程快照读取 |
| **信号槽解耦** | 采集→显示用 `QueuedConnection`；采集→推理用 `DirectConnection`（跨线程零拷贝） |
| **统一数据模型** | `Detection` dataclass 是所有后端输出的统一容器，`to_dict()` 兼容旧模块 |
| **自适应** | _FilterAdaptor + _HealthMonitor 双重运行时自适应，无需人工介入 |
| **纯 NumPy** | 所有跟踪算法不依赖外部滤波库，完全可控 |

---

## 6. 模块说明

### 6.1 入口与引导

#### `main.py` — 应用入口

| 属性 | 内容 |
|------|------|
| **职责** | 全局异常钩子注册 → 高 DPI 配置 → QApplication 创建 → SplashScreen → MainWindow → 事件循环 |
| **输入** | 命令行参数（未实际使用） |
| **输出** | 退出码（0 成功，1 异常） |
| **依赖** | PyQt6, logging |

关键函数：
- `setup_global_exception_hook()`：捕获所有未处理异常写入 `error.log`
- `configure_high_dpi()`：启用 `QT_ENABLE_HIGHDPI_SCALING`
- `create_application()`：QApplication（Segoe UI 字体 + Fusion 风格）
- `main()`：启动序列编排

#### `start.bat` — Windows 启动脚本

通过 `cd /d "%~dp0"` 切换到脚本所在目录，并调用 `"%~dp0venv\Scripts\python.exe" main.py`。项目目录移动后无需修改脚本；仅启动失败（非零退出码）时暂停以保留错误输出。仓内 `venv` 不存在时（如 GitHub 新克隆），脚本打印纯 ASCII 提示（避免 cmd 中文代码页乱码）并回退到 PATH 上的 `python`。

---

### 6.2 GUI 层

#### `gui/main_window.py` — 主窗口 (1282 行)

| 属性 | 内容 |
|------|------|
| **职责** | 应用 UI 布局 + 信号槽调度中心 + 配置应用 |
| **UI 结构** | 顶栏（品牌+设置） + 侧栏（概览卡片/设备选择/运行控制/存储配置） + 2×2 CameraCell 网格 |
| **关键信号槽** | 摄像头选择 → worker 启动 → frame_ready → 分发到显示+推理+录像 |
| **输入** | 用户交互（按钮、下拉框、双击） + QSettings |
| **输出** | UI 状态更新 + 配置下发到 InferWorker/CameraCapture/VideoRecorder |

核心方法：
- `_on_camera_selected(slot_id, device_name)`：停旧启新 worker，建立信号槽链路
- `_on_ai_toggled(checked)`：动态 connect/disconnect 推理链路
- `_apply_ai_settings(cfg)`：从 SettingsDialog 获取配置并完整应用
- `closeEvent()`：有序关闭录像→摄像头→推理→阻断信号

#### `gui/camera_cell.py` — 单路画面显示 (1348 行)

| 属性 | 内容 |
|------|------|
| **职责** | 单路摄像头画面显示 + 检测框/骨架/多边形/标签叠加绘制 |
| **输入** | `update_frame(slot_id, rgb_ndarray)` + `update_detections(slot_id, list[dict])` |
| **输出** | Qt paintEvent → GPU 合成叠加层 |
| **缓存策略** | 背景缓存 / 占位缓存 / 叠加缓存 / 文本宽度缓存，避免无效重绘 |

绘制功能：
- 检测框：按实例着色（冷蓝系 8 色调色板）+ 预测/重检框虚线区分
- OBB 旋转框：polygon 叠加 + 发光边缘
- 人体骨架：分区着色 + 半透明填充 + 方块关键点 + 实例编号
- 标签：类别 + track_id + 置信度 + 手势 + 头部属性
- 覆盖信息：FPS、目标数、在线/离线徽章

#### `gui/settings_dialog.py` — 设置对话框 (976 行)

| 属性 | 内容 |
|------|------|
| **职责** | GUI 配置编辑 + QSettings 持久化管理 |
| **配置域** | 录像存储、AI 检测参数、模型切换、功能开关 |
| **配置键** | 约 30 个 QSettings 键（`org=VisionBata, app=VisionDataPlatform`） |

#### `gui/theme.py` — 暗色主题

| 属性 | 内容 |
|------|------|
| **职责** | 冷蓝灰暗色 Fusion QSS 主题定义 |
| **颜色系统** | 4 层背景 + 3 层边框 + 强调色 + 3 层文字 + 3 种状态色（约 30 色常量） |
| **STYLESHEET** | 约 720 行 QSS，覆盖所有组件 |

#### `gui/animations.py` — 动画系统

12 种常用动画快捷创建：淡入、滑入、序列动画、脉冲、呼吸灯、缩放脉冲、骨架屏微光效果。

#### `gui/safe_widgets.py` — 防滚轮抢焦点控件

Mixin 模式：仅在控件获焦时才响应滚轮事件，防止滚动面板时误改参数。

#### `gui/splash_screen.py` — 启动闪屏

2.2 秒动画：暗色卡片 + 信号线 + "VDP V1.1" + 进度条 + 脉冲指示器。

---

### 6.3 摄像头采集层

#### `camera/enumerator.py` — 摄像头枚举

三级枚举策略：
1. `QMediaDevices.videoInputs()`（Qt6 现代设备拓扑）
2. PyAV DirectShow 实际拉流验证（亮度 > 1.0 排除虚拟设备）
3. OpenCV `CAP_DSHOW` 索引回退

去重按 `(index, name)` 键。

#### `camera/capture.py` — 摄像头采集

每路摄像头对应一个 `SingleCameraWorker(QThread)`：
- `av.open("video={name}", format="dshow", ...)` → 循环解码 → `frame_ready.emit(slot_id, rgb_frame)`
- `CameraCapture` 管理所有 worker（停旧启新、全部停止）

#### `camera/recorder.py` — 录像器

- 每路独立 `_RecorderThread(threading.Thread)`：消费队列帧 → RGB→yuv420p → H.264 编码 → mux → MP4
- `VideoRecorder`：`ThreadPoolExecutor(max_workers=4)` 守护线程池
- 编码参数：`preset="ultrafast", tune="zerolatency", crf="23"`
- 命名格式：`slot_{slot_id}_{YYYYMMDD_HHMMSS}.mp4`

---

### 6.4 推理引擎层

#### `ai/inference.py` — InferWorker 核心推理线程 (~2500 行)

**这是整个项目最核心的模块。**

| 属性 | 内容 |
|------|------|
| **职责** | 共享推理线程：调度多后端推理 → 跟踪 → 手势/矩形/头部属性 → 输出 |
| **输入** | `submit_frame(slot_id, rgb_frame)` |
| **输出** | `detection_ready.emit(slot_id, detections)` |
| **线程** | QThread（独立于 GUI 线程） |

推理管线（每帧命中 stride 时）：
```
submit_frame → _buffers[slot]
    ↓
run() 快照所有槽位
    ↓
if frame_id % stride == 0:
    1. 可选去噪预处理 (_denoise_frame)
    2. 多后端推理 (_run_inference)
       ├─ OnnxYoloBackend (ONNX/DirectML)
       ├─ Yolo26Backend (.pt Detect/Pose/OBB)
       └─ UhdBackend (64x64 ONNX, CPU优先)
    3. DetectionTracker.update()
       + ROI 重检测回调
       + HSV 颜色直方图更新
    4. _attach_head_attributes (CHC 头部属性)
    5. _attach_gestures (身体姿态手势)
    6. _run_rectangle_detection (Canny + 轮廓)
    7. _run_hand_gesture_detection (MediaPipe, 可选)
    8. final_dedupe() 去重
    9. _HealthMonitor 健康检查 → 异常自动回退保守配置
else:
    tracker.predict_step() 卡尔曼填充
    + 复用上次非 person 检测结果
    
detection_ready.emit(slot_id, detections)
```

配置方法（约 20 个 setter）：
- `set_conf()`, `set_infer_stride()`, `set_smooth_alpha()`
- `set_filter_type()`, `set_denoise()`
- `set_person_redetect()`, `set_head_classifier()`
- `set_rectangle_detection_enabled()` 等矩形参数
- `register_slot()/unregister_slot()` 槽位管理

内部类：
- `_HealthMonitor`：3 秒滑动窗口监控人物置信度，连续低于 0.35 → 回退 denoise=none + filter=ukf + redetect=0
- `_FrameSlot`：双缓冲槽位（帧 + 元数据 + 锁）
- `SuperResEngine`：ESPCN x4 超分辨率引擎（可选）

模型识别函数：
- `_is_uhd_model(path)`：文件名含 `uhd`/`ultratinyod`
- `_is_yolo26_model(path)`：文件名含 `yolo26`/`yolov10`
- `_infer_model_task_from_path(path)`：`obb`→OBB, `pose`→POSE, 默认 DETECT

#### `ai/onnx_yolo_backend.py` — ONNX Runtime YOLO 后端

| 属性 | 内容 |
|------|------|
| **职责** | ONNX Format YOLO 推理（支持 DirectML GPU 加速） |
| **任务类型** | DETECT, POSE |
| **预处理** | letterbox 缩放 + 填充 + 归一化 [0,1] + CHW 转置 |
| **后处理** | 解码 cx/cy/w/h + NMS（DETECT）或 56 通道关键点（POSE） |
| **Provider** | DirectML 优先，CPU 回退 |

#### `ai/yolo26_backend.py` — YOLO26 .pt 后端

| 属性 | 内容 |
|------|------|
| **职责** | Ultralytics YOLO26 .pt 模型封装 |
| **任务类型** | DETECT, POSE, OBB |
| **OBB 输出** | `xyxyxyxy` 四边形 + 映射到归一化坐标 |

#### `ai/uhd_backend.py` — UHD 64x64 轻量人体检测

| 属性 | 内容 |
|------|------|
| **职责** | PINTO0309 UHD ONNX 后端（64x64 输入） |
| **模型** | `uhd_n_64x64_static.onnx`（含后处理） |
| **输入** | 64x64 RGB，INTER_NEAREST 拉伸 |
| **输出** | 仅 `person` 类别 |

#### `ai/head_classifier.py` — 头部属性分类

| 属性 | 内容 |
|------|------|
| **职责** | PINTO0309 CHC ONNX 后端 |
| **模型** | `chc_s_wo_fiqa.onnx`（无 FIQA 分支） |
| **输入** | 基于 person box 裁剪 head/eyes/mouth 三个 ROI |
| **输出** | hat, mask, sunglass, eye_open(L/R), mouth_open |
| **性能** | CPU 单目标 ~16-17ms，通过跳帧控制多目标延迟 |

---

### 6.5 跟踪与滤波层

#### `ai/tracker.py` — DetectionTracker（纯 NumPy 多目标跟踪器）

**这是项目算法核心。**

| 类 | 职责 |
|-----|------|
| `_DetectionUKF` | 基础无迹卡尔曼（8 维状态，17 sigma 点，Cholesky 分解） |
| `_DetectionMCUKF` | 创新域 IRLS-MCC UKF（标准 UT 矩、R 白化逐通道降权、有效观测噪声 R_eff、真实不动点迭代） |
| `_DetectionManifoldUKF` | 流形 UKF（eigh 特征分解 + SPD 投影，P 永久正定） |
| `_FilterAdaptor` | AUTO 自适应切换（监控 NIS/缺失率/P条件数/Cholesky 失败） |
| `_Track` | 单条轨迹（滤波器 + 外观直方图 + OBB polygon 管理） |
| `DetectionTracker` | 主跟踪器（匈牙利匹配 + 轨迹生命周期管理） |

跟踪流程：
```
detections (list[Detection])
    ↓
1. 推进所有 track.predict() 卡尔曼预测
2. 计算 cost 矩阵 (IoU + 外观 + 中心距)
   优先 polygon IoU > bbox IoU
3. 匈牙利匹配 (scipy.optimize.linear_sum_assignment)
4. 匹配成功 → track.correct(detection) + 重置 miss
5. 未匹配检测 → 新建 track
6. 未匹配 track → ROI 重检测或 miss+1
7. 清理超期 track (miss > max_misses)
8. AUTO 模式评估 → 可能切换滤波器
9. 按 hits + max_output_misses 过滤输出（内部 track 不提前删除）
   输出 list[dict] (含 track_id, track_state)
```

关键参数（已保守化）：
- `α=1e-3, β=2.0, κ=0`（UKF sigma 点参数）
- `P_MAX_POSITION=0.05, P_MAX_SIZE=0.02, P_MAX_VELOCITY=0.01`（按分量协方差上界）
- 自适应 Q/R（基于 NIS + 目标尺度）
- 速度限幅 `[-0.3, 0.3]`（归一化坐标）
- `max_misses=4` 控制内部轨迹过期；`max_output_misses=0` 控制预测输出，首次推理 miss 后隐藏但保留原轨迹供重关联；两参数相等恢复旧可见性（[设计](docs/prediction-output-gating.md)）

#### `ai/rectangle_detector.py` — 矩形检测与跟踪

| 属性 | 内容 |
|------|------|
| **检测算法** | 灰度化 → CLAHE → 高斯模糊 → Canny 边缘 → 形态学闭合 → 轮廓检测 → 四边形近似 → 几何评分（角度 46% + 填充率 24% + 平行度 18% + 边缘 12%） |
| **跟踪算法** | 线性卡尔曼（8 维），IoU 62% + 中心距 26% + 尺寸 12% 匹配 |
| **灵敏度预设** | low / medium / high 三档 |

---

### 6.6 手势识别层

#### `ai/gesture_recognizer.py` — 身体姿态手势

基于 17 个 COCO 关键点的纯几何规则识别：
- `hands_up`（双手举起）、`left_hand_up`/`right_hand_up`
- `fallen`（摔倒）、`squat`（蹲下）
- `arms_spread`（双臂展开）、`arms_crossed`（手臂交叉）
- `hand_near_head`（手靠近头部）、`sideways`（侧身）

#### `ai/hand_gesture_recognizer.py` — 手部手指手势

基于 MediaPipe Hands 21 个关键点分类：
- `ok`、`thumbs_up`、`one`~`five`、`fist`、`open_palm`

**当前状态：可用**。`requirements.txt` 将 mediapipe 限定为 `>=0.10.14,<0.10.15`，保留代码使用的 `mp.solutions.hands` API；当前验证的 0.10.35 与 1.0.1 已移除该 API，升级前必须迁移至 Tasks API。兼容性契约与守护测试见 [MediaPipe Hands 兼容性约束](docs/mediapipe-hands-compatibility.md)。
已知问题：非连续 ROI 切片会触发 MediaPipe c_contiguous 错误并被误恢复 writeable，修复见该文档 1.1.0（已随 PR #4 合入 main → `b4286d3`，2026-11-20）。

---

### 6.7 数据模型层

#### `ai/detection.py` — 统一检测类型

```python
@dataclass
class Detection:
    class_id: int           # COCO 类别索引
    label: str              # 类别名称
    confidence: float       # 置信度 [0,1]
    bbox: tuple[float,...]  # (x1, y1, x2, y2) 归一化
    polygon: list | None    # OBB 四边形 [(x,y),...]
    keypoints: list | None  # 17 个 Keypoint
    track_id: int | None    # 跟踪 ID
    track_state: str | None # normal/predicted/redetected
```

几何工具函数：
- `polygon_iou(a, b)`：优先 shapely 精确 IoU，回退 bbox
- `polygon_center(poly)`：顶点平均值
- `polygon_to_bbox(poly)`：外接矩形

#### `ai/model_task.py` — 任务类型枚举

```python
class ModelTask(Enum):
    DETECT = auto()  # 通用目标检测
    POSE = auto()    # 姿态检测（17 关键点）
    OBB = auto()     # 有向目标检测（旋转框+多边形）
```

---

## 7. 数据流

### 7.1 端到端数据流图

```
┌──────────┐
│ USB 摄像头 │ 物理设备
└────┬─────┘
     │ PyAV dshow (DirectShow)
     ▼ BGR → RGB ndarray (640×480, uint8)
┌──────────────────┐
│ SingleCameraWorker│ QThread (每路1个)
│ frame_ready(slot, │
│   rgb_ndarray)    │
└───┬──────┬───────┘
    │      │
    │      ├──→ CameraCell.update_frame  [QueuedConnection]
    │      │      → QImage → paintEvent (~30fps GPU 合成)
    │      │         ├─ 背景缓存
    │      │         ├─ 视频帧 (支持水平翻转)
    │      │         └─ 检测叠加层
    │      │              ├─ 检测框 (实线/虚线)
    │      │              ├─ OBB polygon
    │      │              ├─ 人体骨架 + 填充
    │      │              ├─ 矩形 polygon
    │      │              └─ 标签信息
    │      │
    │      ├──→ InferWorker.submit_frame  [DirectConnection, AI开]
    │      │      → _buffers[slot].frame = frame (双缓冲)
    │      │
    │      └──→ VideoRecorder.push_frame  [录制开]
    │             → queue → ThreadPoolExecutor
    │                → H.264 encode → .mp4
    │
    ▼
┌─────────────────────────────────────────────┐
│            InferWorker.run()                 │
│  for each slot with buffered frame:         │
│                                              │
│  if frame_id % infer_stride == 0:           │
│    ┌─ _denoise_frame() [none/bilateral/nl]  │
│    ├─ _run_inference()                      │
│    │    └→ backend.predict() → list[Detection]
│    ├─ DetectionTracker.update(dets)         │
│    │    ├─ UKF/MCUKF/Manifold predict+correct│
│    │    ├─ _redetect_person_in_roi() [丢失]  │
│    │    └─ _FilterAdaptor 评估              │
│    ├─ _attach_head_attributes() [CHC]       │
│    ├─ _attach_gestures() [身体姿态]          │
│    ├─ _run_rectangle_detection()            │
│    ├─ final_dedupe()                        │
│    └─ _HealthMonitor.update()              │
│  else:                                      │
│    └─ tracker.predict_step() [卡尔曼填充]    │
│                                              │
│  detection_ready.emit(slot_id, detections)   │
└────────────────────┬────────────────────────┘
                     │ [QueuedConnection]
                     ▼
          CameraCell.update_detections()
            → 缓存 + 签名比对 + TTL 2.0s
```

### 7.2 坐标约定

- **全程归一化** `[0, 1]`：所有检测框、关键点、多边形顶点均归一化
- **绘制映射**：绘制时乘以控件宽/高还原像素坐标
- **水平翻转**：开启时 `x = 1.0 - x`
- **OBB polygon**：`[(x1,y1), (x2,y2), (x3,y3), (x4,y4)]` 四边形顶点

### 7.3 配置持久化

```
QSettings (org=VisionBata, app=VisionDataPlatform)
  ├─ recording/output_dir
  ├─ ai/conf_threshold, ai/infer_stride, ai/smooth_alpha
  ├─ ai/hide_delay_ms, ai/model_path
  ├─ ai/person_enabled, ai/skeleton_enabled
  ├─ ai/gesture_enabled, ai/gesture_mode
  ├─ ai/filter_type, ai/mcukf_kernel_sigma
  ├─ ai/denoise_method, ai/denoise_strength
  ├─ ai/person_redetect_max_retries, ai/roi_pad
  ├─ ai/head_classifier_enabled, ai/head_classifier_path, ai/head_classifier_stride
  └─ ai/rectangle_* (enabled/sensitivity/max_count/target_color/...)
```

---

## 8. 算法设计

### 8.1 算法矩阵

| 算法 | 位置 | 作用 | 复杂度 | 性能影响 |
|------|------|------|--------|----------|
| **无迹卡尔曼滤波 (UKF)** | `tracker.py::_DetectionUKF` | 非线性状态估计，跟踪 person bbox | O(n³) 8维 | 中等（Cholesky 分解） |
| **最大相关熵 UKF (MCUKF)** | `tracker.py::_DetectionMCUKF` | 创新域 IRLS-MCC，R 白化逐通道 R_eff 抗离群 | O(k·n³) | 较高（最多 3 次 IRLS） |
| **流形 UKF (Manifold UKF)** | `tracker.py::_DetectionManifoldUKF` | P 矩阵永远正定，SPD 投影 | O(n³) + 2·eigh | 较高（特征分解） |
| **AUTO 自适应切换** | `tracker.py::_FilterAdaptor` | 运行时自动选择最优滤波器 | O(1) 评估 | 几乎为零 |
| **线性卡尔曼** | `rectangle_detector.py::_RectangleKalman` | 矩形框线性跟踪 | O(n³) 8维 | 低 |
| **匈牙利匹配** | `tracker.py::DetectionTracker` | 检测-跟踪最优分配 | O(n³) | 低（n 通常 < 20） |
| **NMS (非极大抑制)** | `onnx_yolo_backend.py::_nms` | 去除重叠检测框 | O(n²) | 低 |
| **Canny 边缘检测** | `rectangle_detector.py::RectangleDetector` | 矩形轮廓提取 | O(W·H) | 低（灰度图） |
| **多边形 IoU** | `detection.py::polygon_iou` | OBB 匹配的面积交并比 | O(n) shapely | 低 |
| **NL-Means 去噪** | `inference.py::_denoise_frame` | 非局部均值图像去噪 | O(W·H·patch²) | 高（>720p 降采样） |
| **双边滤波** | `inference.py::_denoise_frame` | 保边去噪 | O(W·H·d²) | 低 (~5ms) |
| **17 点姿态分析** | `gesture_recognizer.py::GestureRecognizer` | 几何规则手势分类 | O(1) 17点 | 几乎为零 |
| **HSV 颜色直方图** | `tracker.py::_Track` | 外观特征用于匹配 | O(W·H) 裁剪区域 | 低 |
| **SPD 投影（特征值裁剪）** | `tracker.py::_DetectionManifoldUKF` | 保证协方差正定 | O(n³) eigh | 高 |

### 8.2 UKF 滤波器族设计

```
_DetectionUKF (基类)
  ├─ 8维状态: [cx, cy, w, h, vx, vy, vw, vh]
  ├─ 17 sigma 点 (n=8, n+2n+1)
  ├─ 匀速运动模型 (dt=1)
  ├─ Cholesky 分解生成 sigma 点
  ├─ 自适应 Q/R
  ├─ 按分量 P 上界限制
  └─ 速度/尺度限幅

_DetectionMCUKF (_DetectionUKF)
  ├─ z_pred/Pzz/Pxz 保持标准 UT（Wm/Wc）
  ├─ R 对角白化当前量测残差，逐通道 c_j = clip(exp(-y_j²/(2σ²)), 1e-4, 1)
  ├─ R_eff = R·C⁻¹，先验锚定 IRLS（默认最多 3 次，位移 < 1e-6 收敛）
  ├─ K = Pxz·(Pzz + R_eff)⁻¹，Joseph 使用同一 R_eff
  └─ AUTO/NIS 使用原始 S0 = Pzz + R；默认无量纲 σ = 1.0

_DetectionManifoldUKF (_DetectionUKF)
  ├─ eigh 特征分解 P = V·diag(λ)·Vᵀ
  ├─ SPD 投影: λ ← clip(λ, 1e-8, P_MAX_i)
  └─ P := V·diag(λ)·Vᵀ

_FilterAdaptor
  ├─ 监控信号: NIS, miss_rate, P_cond, chol_fail
  ├─ 决策逻辑:
  │   cond>1000 或 chol_fail>2 → manifold_ukf
  │   NIS>8.0 或 miss_rate>50% → mcukf
  │   否则 → ukf
  └─ 迟滞: 连续 2 次评估一致才切换
```

### 8.3 ROI 重检测算法

```
person track 丢失 (IoU 匹配失败)
  ↓
卡尔曼预测框 (bbox_pred)
  ↓
扩展 ROI: pad = roi_pad × max(w, h)
  ↓
裁剪原图 + 低置信度 (conf × 0.7) 重跑 YOLO
  ↓
质量门控:
  ├─ IoU(pred, redet) > 0.3
  ├─ conf > original_conf × 0.6
  └─ scale_ratio ∈ [0.5, 1.5]
  ↓
通过 → track.correct(redet)
失败 → miss += 1 (等待下次重试或过期)
```

### 8.4 矩形检测评分系统

```
几何评分 = 0.46·angle_score + 0.24·fill_score + 0.18·parallel_score + 0.12·edge_score

angle_score:   四边夹角与 90° 的偏差
fill_score:    凸包面积 / 轮廓面积
parallel_score: 对边平行度
edge_score:    四边长度标准差
```

### 8.5 OBB Polygon 外推

```
跳帧时 polygon 跟随 bbox 变化外推：
  scale_x = w_new / w_old
  scale_y = h_new / h_old
  delta_cx = cx_new - cx_old
  delta_cy = cy_new - cy_old

for each vertex (vx, vy):
    vx' = (vx - cx_old) × scale_x + cx_new
    vy' = (vy - cy_old) × scale_y + cy_new
```

---

## 9. 配置系统

### 9.1 配置来源

| 来源 | 内容 | 优先级 |
|------|------|--------|
| QSettings | 用户通过 GUI 调整的持久化配置 | 最高（覆盖默认值） |
| 代码默认值 | 各模块的类常量/构造函数默认参数 | 最低 |
| 环境变量 | `QT_ENABLE_HIGHDPI_SCALING=1` | 启动时设定 |

### 9.2 关键可调整项

| 参数 | 默认值 | 范围 | 影响 |
|------|--------|------|------|
| `ai/conf_threshold` | 0.5 | 0.1–0.9 | YOLO 检测置信度阈值 |
| `ai/infer_stride` | 1 | 1–10 | 推理跳帧间隔（越大越省算力但跟踪预测多） |
| `ai/max_misses` | 4 | 1–10 | 内部轨迹保留帧数（仅控制内部过期，不控制预测输出） |
| `ai/max_output_misses` | 0 | 0–10 | 预测输出保留帧数；首次推理 miss 数超过该值即隐藏，内部轨迹仍按 `max_misses` 保留 |
| `ai/smooth_alpha` | 0.85 | 0–1 | 显示框平滑系数 |
| `ai/hide_delay_ms` | 2000 | 500–5000 | 目标消失后延迟隐藏时间 |
| `ai/filter_type` | ukf | ukf/mcukf/manifold_ukf/auto | 卡尔曼滤波器类型 |
| `ai/denoise_method` | none | none/bilateral/nl_means | 推理前去噪方法 |
| `ai/denoise_strength` | 1 | 1–10 | 去噪强度（保守映射） |
| `ai/person_redetect_max_retries` | 2 | 0–5 | 目标丢失后重检测尝试次数 |
| `ai/roi_pad` | 0.15 | 0–0.5 | ROI 裁剪扩展系数 |
| `ai/mcukf_kernel_sigma` | 1.0 | 0.5–3.0 | MCUKF 白化残差无量纲核带宽；旧越界配置回退 1.0 |
| `ai/head_classifier_stride` | 2 | 1–10 | 头部属性推理跳帧 |
| `ai/nsa_enabled` | false | bool | NSA-KF：观测噪声随检测置信度缩放（opt-in） |
| `ai/ocm_enabled` | false | bool | OCM：观测中心动量方向一致性进关联代价（opt-in） |
| `ai/hmiou_enabled` | false | bool | HMIoU：高度 1 维 IoU 调制 2D IoU（opt-in） |
| `ai/oru_enabled` | false | bool | ORU：丢失恢复时回滚重放（观测中心重更新，opt-in） |
| `ai/ocr_enabled` | false | bool | OCR：丢失态 track 用最后观测二次关联（opt-in） |
| `ai/tcm_enabled` | false | bool | TCM：置信度一致性奖励进关联代价（opt-in） |

### 9.3 配置传递路径

```
SettingsDialog (QSettings)
    ↓
MainWindow._apply_ai_settings(cfg)
    ↓
InferWorker.set_*() 方法
    ↓
遍历 _trackers[slot_id] 设置参数
    ↓
_clear_slot_caches() 清除缓存
```

---

## 10. 构建部署

### 10.1 依赖安装

```bash
# 创建虚拟环境（需 Python 3.11 / 3.12；mediapipe 0.10.14 暂无 3.13+ 预编译包）
python -m venv venv

# 激活虚拟环境（Windows，按终端二选一）
venv\Scripts\Activate.ps1   # PowerShell（策略受限时先 Set-ExecutionPolicy -Scope CurrentUser RemoteSigned）
venv\Scripts\activate.bat   # CMD

# 安装依赖（未激活时：venv\Scripts\python.exe -m pip install -r requirements.txt）
pip install -r requirements.txt

# 额外：ESPCN 超分辨率模型（可选）
# 下载 ESPCN_x4.pb 放入 models/ 目录
```

### 10.2 模型准备

| 文件 | 必须 | 说明 |
|------|------|------|
| `models/yolo26s.pt` | ✅ | 默认检测模型（YOLO26，Yolo26Backend；缺失时回退 yolov8n） |
| `models/yolov8n.pt` | 推荐 | YOLOv8 检测模型（默认回退项） |
| `models/yolov8n-pose.pt` | 推荐 | 姿态估计（骨骼+手势） |
| `models/yolov8n.onnx` | 可选 | ONNX 版本（DirectML 加速） |
| `models/yolo26n.pt` | 可选 | YOLO26 检测模型 |
| `models/yolo26n-obb.pt` | 可选 | OBB 旋转框检测 |
| `models/yolo26n-obb.onnx` | 可选 | OBB 旋转框检测（ONNX / DirectML，[设计](docs/obb-onnx-backend.md)） |
| `models/uhd_n_64x64_static.onnx` | 可选 | UHD 轻量人体检测 |
| `models/chc_s_wo_fiqa.onnx` | 可选 | 头部属性分类 |
| `models/osnet_x0_25_256x128_msmt17.onnx` | 可选 | OSNet-x0.25 行人重识别（ReID） |
| `models/ESPCN_x4.pb` | 可选 | 超分辨率模型 |
| `models/yolo26s-depth.pt` | 可选 | 单目深度估计（深度视频，[设计](docs/depth-video.md)） |

### 10.3 启动流程

```
1. python main.py (或双击 start.bat)
2. main() → setup_global_exception_hook()
3. configure_high_dpi() → QT_ENABLE_HIGHDPI_SCALING=1
4. create_application() → QApplication (Fusion 风格, Segoe UI 字体)
5. SplashScreen → 2.2s 动画
6. MainWindow → 扫描摄像头 → 恢复上次配置
7. 用户选择摄像头 → _on_camera_selected()
   → SingleCameraWorker 启动 → frame_ready 信号建立
8. 用户开启 AI → InferWorker 启动 → detection_ready 信号建立
9. app.exec() → Qt 事件循环
```

### 10.4 关闭流程

```
MainWindow.closeEvent()
  1. 停止所有录像 (VideoRecorder.stop_all)
  2. 停止所有摄像头 (CameraCapture.stop_all)
  3. 停止推理线程 (InferWorker.stop, wait 3s)
  4. blockSignals(True) 阻断残余信号
```

### 10.5 目录结构要求

```
<仓库根目录>\
├── main.py              # 入口（必须）
├── start.bat            # 启动脚本（自动定位项目目录与 venv；venv 缺失时提示并回退 PATH python）
├── venv/                # 虚拟环境（必须）
├── models/              # 模型文件（默认检测器需 yolo26s.pt；缺失时回退 yolov8n.pt 自动发现/下载）
├── ai/                  # 推理模块（必须）
├── gui/                 # GUI 模块（必须）
├── camera/              # 采集模块（必须）
├── requirements.txt     # 依赖清单
└── recordings/          # 录像输出（自动创建）
```

---

## 11. 当前状态

### 11.1 版本信息

- **版本号**：1.2.0
- **最近重大更新**：2026-11-29（默认检测器 yolov8n→yolo26s 切换，[设计](docs/detector-upgrade-eval.md) §6）

### 11.2 已完成的重大特性

| 日期 | 特性 | 状态 |
|------|------|------|
| 2026-07-07 | 卡尔曼 ROI 重检测机制 | ✅ |
| 2026-07-08 | UKF 替换线性卡尔曼 | ✅ |
| 2026-07-08 | MCUKF + Manifold UKF | ✅ |
| 2026-07-08 | AUTO 自适应滤波器切换 | ✅ |
| 2026-07-08 | 图像去噪（双边/NL-Means） | ✅ |
| 2026-07-08 | 性能下降恢复（参数保守化） | ✅ |
| 2026-07-09 | PINTO0309 UHD + CHC 集成 | ✅ |
| 2026-07-09 | YOLO26 Detect / OBB 集成 | ✅ |
| 2026-07-09 | 识别失效修复（np.diag bug） | ✅ |
| 2026-07-10 | OBB Tracker 第二阶段（polygon 关联） | ✅ |
| 2026-11-17 | Squircle 连续曲率圆角 GUI（PR #1，[设计](docs/squircle-capsule-widgets.md)） | ✅ |
| 2026-11-18 | omintrack Rust 跟踪内核（PR #2，[设计](docs/rust-tracker-core.md)） | ✅ |
| 2026-11-19 | 守护测试修复（子进程隔离 + UTF-8，全套件 1277 通过） | ✅ |
| 2026-11-19 | MediaPipe Hands 依赖兼容性修复（[设计](docs/mediapipe-hands-compatibility.md)） | ✅ |
| 2026-11-19 | 应用版本与启动文档元数据校正（[维护契约](docs/runtime-maintenance.md)） | ✅ |
| 2026-11-20 | MediaPipe Hands 数组布局与 writeable 生命周期修复（[设计](docs/mediapipe-hands-compatibility.md) 1.1.0，8 项专项测试通过） | ✅ PR #4 → `b4286d3` |
| 2026-11-20 | InferWorker 单槽位单帧异常防火带（[设计](docs/inferworker-resilience.md)，本地 6 项新增 + 38 项关联专项测试通过） | ✅ PR #4 → `b4286d3` |
| 2026-11-20 | InferWorker Legacy 行为基线测试（[设计](docs/inferworker-pipeline-parity.md) 0.1.0，Legacy 基线 8 项通过） | ✅ PR #4 → `b4286d3` |
| 2026-11-20 | InferWorker 核心 Pipeline 接缝对齐（[设计](docs/inferworker-pipeline-parity.md) 0.2.0：生产 schema 统一、扩展字段无损往返、redetect 单点回调工厂、TargetManager 按帧单写；8 scenario × Legacy/Pipeline 双模式对拍 + run 级单写证明转绿，专项 149 项通过） | ✅ PR #4 → `b4286d3` |
| 2026-11-20 | InferWorker 共享后处理抽取 + run 级双槽位 slot 信号契约（[设计](docs/inferworker-pipeline-parity.md) 0.3.0：Legacy/Pipeline 后处理链合并为单一 `_postprocess_slot_detections`，行为与文案差异契约化；`detection_ready` 首参数 slot_id 双模式 run 级锁定；对拍专项 70 项、含 Pipeline/core 扩展命令 157 项通过） | ✅ PR #4 → `b4286d3` |
| 2026-11-20 | InferWorker Pipeline runtime 复用与生命周期收口（[设计](docs/inferworker-pipeline-parity.md) 0.4.0：每 slot 懒创建并复用已 initialize 的 `_SlotPipelineRuntime`，Legacy 零 runtime；redetect 回调逐帧重设、异常 runtime 淘汰重建、运行中 unregister 走 retirement 由 run 循环清理、stop 批量至多一次 shutdown；新增 11 项生命周期测试，五文件专项 137 项、含 Pipeline/core 扩展命令 168 项、全套件 1336 项通过） | ✅ PR #4 → `b4286d3` |
| 2026-11-22 | 侧栏 AI 子选项面板动画性能修复（[设计](docs/sidebar-options-animation.md)：瞬时几何 + 淡入替代逐帧高度动画、滚动条常驻消抖、目标状态 no-op 守卫；新增 5 项契约测试含陈旧钳制挤压回归） | ✅ PR #6 → `4111e24` |
| 2026-11-22 | omintrack 外观数组 FFI 零拷贝优化（py_api 多路径提取 ndarray f64/f32 + list 回退，core 不变；[设计](docs/rust-tracker-core.md) §5.4） | ✅ PR #7 → `3ee6a61` |
| 2026-11-22 | 接入真实 OSNet ReID 模型 + mock 止损门控（[设计](docs/reid-osnet-backend.md) 1.0：预处理契约 256×128 ImageNet 归一化→512 维自适应、推理异常返回 None 不回退 mock、tracker 双侧 is_mock 门控、GUI 配置链 QSettings `ai/reid_model_path`；新增 9 项测试，全套件 1350 项全绿） | ✅ PR #8 → `1e636e8` |
| 2026-11-22 | 默认行为变更：跟踪后端 auto 默认 + ReID 默认启用（[设计](docs/default-backends.md) 1.0：backend 缺省 python→auto 含 OSError 回退、GUI `ai/tracker_backend` 键与 Rust 项 find_spec 门控、ReID 三态默认加载尊重主动关闭、推荐恢复=随仓库模型；既有测试 Python 对拍侧显式 `backend="python"` 适配，新增 16 项） | ✅ PR #9 → `7f78651` |
| 2026-11-22 | OnnxYoloBackend 完整支持 OBB（[设计](docs/obb-onnx-backend.md) 1.0：20 通道布局 angle 末通道弧度 + xywhr2xyxyxyxy 逐行对齐 ultralytics、逐点反映射、bbox=polygon 外接矩形、外接矩形 NMS≈rotated NMS 近似、label 取 onnx metadata names、`_load_onnx_detect_model` 任务推断接通、预处理 BGR→RGB 修正；同帧对拍 valid 165/178、IoU mean 0.989、polygon dev<0.014；新增 12 项，全套件 1378 项全绿） | ✅ PR #10 → `95f9ac9` |
| 2026-11-22 | 精确 Polygon IoU 双側自实现（[设计](docs/precise-polygon-iou.md) 1.0：Sutherland-Hodgman 凸裁剪 + shoelace 面积替换 shapely/外接矩形静默降级，消除 §3.4 shapely 环境分歧；双側逐行同算法 1e-9 对拍，新增 13 项测试；13 场景 golden 重生成逐字节不变） | ✅ PR #14 → `e43c46c` |
| 2026-11-25 | MCUKF 创新域 IRLS-MCC 修复：[设计](docs/mcukf-irls-correction.md)（标准 UT 矩 + R 白化逐通道 R_eff + 真实迭代 + 同 R_eff Joseph；Python/Rust 同步，默认无量纲 σ=1.0；新增 IRLS 11 项，全套件 1554 项通过，MOT17 对照无额外退化） | ✅ 已合入 main（PR #18 → a81ce34） |
| 2026-11-26 | 预测输出门控与轨迹生命周期解耦：[设计](docs/prediction-output-gating.md)（新增 `max_output_misses=0`，首次推理 miss 后停止输出但保留内部轨迹；Python/Rust/InferWorker/GUI 同步，新增 10 项双端门控 + 9 项 GUI + 1 项 InferWorker 测试，当前工作树全套件 1429 项通过；历史行统计提交与依赖收集环境不同，不作数量递推；MOT17 FRCNN 七序列全 stride HOTA/MOTA/IDF1 改善） | ✅ 已合入 main（PR #19 → `0e9d959`） |
| 2026-11-26 | README 四反引号围栏修复 + Markdown 围栏配对检查固化（[设计](docs/markdown-fence-check.md)：`tools/check_markdown_fences.py` 实现 CommonMark §4.5 闭合三规则 + EOF 未闭合检测，单实现供 pytest 守护与 markdown-fences workflow 复用；修复 PR #17 引入的 4 处起始围栏；新增 17 项测试，全套件 1446 项通过） | ✅ 已合入 main（PR #20 → `1b5f199`） |
| 2026-11-26 | 跟踪质量量化基准定型 + M0 基建与基线：[方案](docs/tracking-quality-benchmark.md) 0.2.0（MOT17/MOT20/DanceTrack 三基准角色分工；数据根 `G:\基准测试`；MOTChallenge 已停止运营，test 改为存档 leaderboard 横向参照；私有检测缓存复用；HOTA 主指标 + IDF1/IDSW + stride 1/4 矩阵；重建 `benchmark/` 四脚本 prepare/run_detection_cache/run_tracking_offline/evaluate_trackeval + 34 项测试，TrackEval NumPy 2.x shim 与 seqmap 交集修复；基线落盘：DanceTrack val HOTA 0.2045/AssA 0.084/IDSW 8470、MOT17 FRCNN HOTA 0.3961/AssA 0.377/IDSW 1131，双后端逐位一致；MOT20 可后补） | ✅ 已合入 main（PR #21 → `341d363`） |
| 2026-11-27 | 跟踪增强包 NSA-KF + OCM + HMIoU：[设计](docs/tracker-nsa-ocm-hmiou.md) 0.1.0（NSA 观测噪声随置信度缩放且 NIS/AUTO 监控仍用名义 R；OCM 观测中心动量方向代价叠加 score；HMIoU 高度调制替换 IoU 项与门控；三特性默认全关 opt-in，默认路径 golden 未变；Python/Rust 同步 + release 重建，新增 21 项增强测试，全套件 1501 项通过；MOT 对照无回归：DanceTrack val HOTA 0.2045→0.2130、MOT17 FRCNN auto HOTA 0.3984→0.4298、IDSW 均下降；修复 trackeval e2e 进程内 import 副作用改子进程隔离） | ✅ 已合入 main（PR #21 → `341d363`） |
| 2026-11-27 | PR #21 事后审计修复：[设计](docs/tracker-nsa-ocm-hmiou.md) 0.2.0 + [方案](docs/tracking-quality-benchmark.md) 0.2.1（P0-1 OCM 负代价改 accepted 布尔掩码双端；P0-2 NSA 改回上游分段语义 conf>0.6 缩 R/否则 interval_sec=2.0 放大 R、conf 缺省 None 中性；P0-3 评测口径护栏 fail-loudly + evaluated_sequences + seqmap 不覆写（--allow-seqmap-rewrite 除外）；P1 补 s4+full 与 auto 消融对照、evaluate 修正 revision 逻辑（执行时 HEAD + 各 run 溯源 tracker_revisions）并记 iou_threshold、回归门槛统一 0.002；P2 trackeval_version/弱断言/引用修复；全套件 1508 项通过，默认路径 golden 未变；v2 对照：DanceTrack +nsa IDSW 8470→7995、+full s4 HOTA 0.2221 全场最佳、MOT17 auto_full 0.4288） | ✅ 已合入 main（PR #22 → `3994421`） |
| 2026-11-27 | PR #22 复核四点闭环：[设计](docs/tracker-nsa-ocm-hmiou.md) 0.2.0 §4.2（12.1 stride-4 IDSW 回归（DanceTrack 6730→7020、MOT17 1371→1390）补归因与取舍说明，触发 §6 门槛已书面解释，ID 敏感场景建议 stride≥4 关 OCM；12.2 修正 PROJECT_BIBLE 夸大声明——revision/iou_threshold 此前未入报告，现已真正实现；12.3 修正 evaluate revision 逻辑：报告记执行时 HEAD 不再被基线 summary 污染，另存 tracker_revisions 溯源各 run，重出 v2 报告；12.4 如实披露 OCM 在 MOT17 仍轻微负收益（ukf 0.4152→0.4142、auto 0.4270→0.4261），低速场景方向约束区分度低） | ✅ 已合入 main（PR #23 → `5a62600`） |
| 2026-11-27 | PR#22 复核元数据闭环（15.1–15.3）：[方案](docs/tracking-quality-benchmark.md) 0.2.2 + [设计](docs/tracker-nsa-ocm-hmiou.md) 0.2.0（git_revision 工作区脏指纹（代码路径、排除 results/模型/数据产物）；报告 report_schema_version=2 + §4 字段定义（revision=执行时 HEAD / tracker_revisions=各 run 产出代码）；iou_threshold 收为 per-tracker 集合+不一致告警；全部落盘报告在干净 commit 816a1c2 上重跑重出为 schema v2，tracker_revisions pin 真实修复代码、数字与初版逐位一致；M0 基线语料统一） | ✅ 已合入 main（PR #25 → `f9cd0d4`） |
| 2026-11-27 | 跟踪增强批次 3 ORU/OCR/TCM：[设计](docs/tracker-oru-ocr-tcm.md) 0.2.0（ORU 丢失恢复回滚重放纠外推漂移；OCR 用最后观测二次关联（先于 ROI 重检测）；TCM 置信度一致性奖励（第一阶段，二阶段不加）；三特性默认全关 opt-in，默认路径 golden 未变；Python/Rust 同步 + release 重建，新增 16 项测试，全套件 1524 项通过；对照：stride1 边际改进（DanceTrack IDSW 7982→7822、MOT17 1064→1028），stride4 全特性最优（DanceTrack HOTA 0.2337/IDSW 6261）并消解批次1+2 遗留的 stride4 IDSW 回归；结论：跟踪收益趋缓，下一数量级提升靠检测器升级；含 PR#26 审查修复：P0-1 Rust last_observation 漏 ocr_enabled 致 OCR 单开双端发散（已修+对拍）、P1-1 OCR scipy 回退排序方向、P1-2 删 TCM 死代码、P1-3 报告落 tracker_flags、P1-4 IDSW 上升逐条披露、P2 文档状态头/顺序/rust-tracker-core 登记/双后端对拍一致；全套件 1527 通过；复核 N-1 双后端逐位一致措辞修正（3/4 逐位一致、MOT17 auto HOTA 差 ~1.4e-6 系 AUTO 阈值放大浮点噪声，限定仅在 ukf 成立） + N-2 删写-only 死状态 tcm_conf_prev（双端） + N-3 设计文档版本 0.2.0） | ✅ 已合入 main（PR #26 → `9d7c27c`） |
| 2026-11-28 | 深度视频（yolo26s-depth 单目深度估计）：[设计](docs/depth-video.md) 0.2.0（独立 DepthWorker 懒加载、多路最新帧公平轮询；固定 0–20 m Inferno 整幅替换；PR27 审查修复：真实 Qt 信号先全量断开再单连接、深度切换只暂停提交并保留 tracker/track ID、错误计数统一加锁、NaN/±Inf 低端映射、非连续帧防护、dashboard 时间窗节流、parent + 协作式停止；33 项深度专项通过，完整套件 1560 项通过、1 项跳过） | ✅ 已合入 main（PR #27 → `876dc07`） |
| 2026-11-28 | 深度视频观看质量优化：[设计](docs/depth-video.md) 0.3.0（运动自适应米制 EMA + 稳定量程 + 近暖远冷 Turbo/disparity/gamma 0.5；PR28 审查修复：色标按实际量程逐像素一致并锚定视频区、选项随开关展开、per-slot tombstone 代际、cmap 切换作废旧帧、disparity 就地计算降低约 25% 耗时；新增可复现 benchmark 工具；不同实时样本波动下降 56.2%–78.4%，核心链路 30.15fps；63 项相关专项通过，完整套件 1590 项通过、1 项跳过） | ✅ 已合入 main（PR #28 → `d4d0111`） |
| 2026-11-29 | 默认检测器 yolov8n→yolo26s（[设计](docs/detector-upgrade-eval.md) 0.2.0 §6：默认入口 `_load_detect_model(None)` 优先发现随仓库 `models/yolo26s.pt` → Yolo26Backend，dict schema 不变；yolo26s 缺失回退各后端 yolov8n 默认（pytorch 自动下载/onnx 发现），显式路径行为不变；依据 M4 对照：DanceTrack HOTA 0.2153→0.2612、MOT17 私有检测 0.3184→0.3352、GPU 102fps/CPU 23fps、19.5MB；新增 8 项契约+冒烟测试，全套件全绿） | ✅ 已合入 main（PR #29 → `574c4e0`） |
| 2026-12-02 | 修复运行时 RGB 帧的模型边界通道顺序回归（[设计](docs/obb-onnx-backend.md) 1.1：采集/GUI/几何模块统一 RGB；OnnxYoloBackend 删除 PR #10 引入的二次 `BGR2RGB`；Ultralytics `.pt` 路径在边界显式 `RGB→BGR`；UHD/头部属性/ReID 同步 RGB 契约；跟踪器 HSV 直方图改为 `RGB2HSV`，Python/Rust facade 共用同一 helper；新增 7 项色彩契约测试，OBB 对拍改为运行时 RGB 输入；相关专项 36 项通过，全套件 1605 项通过、1 项跳过） | ✅ 已合入 main（PR #30 → `19c481b`） |
| 2026-12-03 | MOT 基准自动回归网 P2-7（[方案](docs/tracking-quality-benchmark.md) 0.2.4 §6.2：`benchmark/check_regression.py` validate/validate-dir/compare 三子命令——schema v2 校验（缺字段/越界/空序列 fail、-dirty 仅 warning）、按 det 协议+缓存版本+stride+filter+backend+六开关+iou 对齐键同配置回归对比（HOTA/AssA 回退>0.002 fail、IDSW 上升零容忍 fail、DetA 仅 warn、零对比退出码 2 防静默通过）；CI `benchmark-regression.yml` 对入库报告静态校验，真实重测需数据集不在 CI 跑；新增 39 项测试） | ✅ 已合入 main（PR #31 → `f83e390`） |
| 2026-12-03 | MOT17 行人域微调管线 #1（[设计](docs/detector-upgrade-eval.md) 0.3.0 §7：`benchmark/prepare_mot17_yolo.py`——GT class==1 且 conf==1 筛选 → YOLO 单类数据集（序列级 5 train/2 val 互斥划分，5316 帧/112297 框，硬链接零拷贝+空帧空标签+manifest 审计）；`benchmark/train_mot17.py`——yolo26s 微调（epochs 40/imgsz 640/batch AutoBatch/cos_lr/早停 15，--smoke 1 epoch+2% 数据冒烟，train_manifest.json 落盘）；`benchmark/compare_mot17_ft.py`——跨 det_cache_version 显式 A/B（归一该键、其余对齐键与 HOTA/AssA 0.002+IDSW 零容忍门槛不变，复用 check_regression）；冒烟端到端跑通：smoke 模型 HOTA 0.3215 vs yolo26s 基线 0.3352（FAIL 属预期，正式训练待 GPU 启动），评估链路/对齐/退出码全部验证；新增 25 项测试，全套件 1669 项通过） | ✅ 已合入 main（PR #32 → `e623967`）；**微调暂搁置**（MOT17 公开 FRCNN 检测已最优、微调假设未验证、训练退化未解决；管线保留，freeze/lr0 参数已补齐） |
| 2026-12-03 | 跟踪增强六开关 GUI 化（NSA-KF/OCM/HMIoU/ORU/OCR/TCM 从评测 runner 专属暴露到设置面板 AI 区“跟踪增强（高级）”子区，默认全部关闭 opt-in；QSettings `ai/nsa_enabled` `ai/ocm_enabled` `ai/hmiou_enabled` `ai/oru_enabled` `ai/ocr_enabled` `ai/tcm_enabled` 六键默认 False；配置链 SettingsDialog → MainWindow._apply_ai_settings → InferWorker.set_tracker_params（新增六开关透传，register_slot 构造携带，启动时恢复持久化状态）→ DetectionTracker Python/Rust 双端；“恢复推荐参数”同步复位为全关；新增 23 项 GUI/配置链测试（`tests/test_settings_dialog_tracker_toggles.py`），全套件 1692 项通过、1 项跳过） | ✅ 已合入 main（PR #33 → `43a2265`） |
| 2026-12-03 | 高级 AI 参数持久化修复（Issue #34）：`_on_confirm` 调用 `_save_ai_settings` 补上 matching_strategy/iou_threshold/velocity_clip/high_conf_thresh/redetect_budget/reid_min_tracks/reid_stride 七形参（此前漏传被存成默认值，GUI 控件修改不保留）；新增 test_confirm_persists_advanced_params 持久化用例（修复前失败、修复后通过） | ✅ 已合入 main（PR #35 → `d524e62`） |
| 2026-12-06 | VisionCore 真实图像帧双模式对拍 + 最终检测单写 + 目标生命周期加固（[Pipeline 契约](docs/inferworker-pipeline-parity.md) 0.5.2、[tick 契约](docs/targetmanager-tick.md) 1.2.0、[source 契约](docs/target-track-source.md) 1.1.0、[StatePublisher](docs/state-publisher.md) B6.1）：真实合成图像经 QThread / InferWorker / RectangleDetector / RectangleTracker / Qt 信号 / TargetManager 对拍；共享后处理移至 Target/Event 前，最终检测的 tracked 子集双模式同源且每帧单写；TargetManager 以 `(slot_id, source, track_id)` 消除人轨/矩形轨碰撞与 zombie；tick 以 monotonic 处理时刻只清扫断流 slot，活跃帧仍由 submitted_ts 维护，避免高延迟 lost/recovered 抖动；StatePublisher 接受默认与带 source 的 Target ID；无 track_id 的手部手势仅 GUI 输出。本轮扩展专项 409 项及全套件 1751 项通过、1 项跳过） | ✅ 已合入 main（PR #36 → `8e9a0a4`） |

| 2026-12-07 | FileFrameSource 与双模式录像回放（[设计](docs/file-frame-source.md) 1.1.0、[Pipeline 契约](docs/inferworker-pipeline-parity.md) 0.6.1）：新增 NPZ RGB 序列与常见视频源，统一 RGB、monotonic 时间戳、会话 frame_id、EOF/loop/close/reopen 与工厂注册；NPZ 非 NpzFile 统一 FrameSourceError、数组物化即关句柄；磁盘文件驱动双 slot、stride=2 的 Legacy/Pipeline 对拍，覆盖单路 EOF 隔离、predicted_only、TargetManager 终态与真实 tick 断流；源/回放相关 91 项及全套件 1787 项通过、1 项跳过） | ✅ 已合入 main（PR #37 → `c57f17b`） |

| 2026-12-07 | CaptureStage 与 CoreFrame 信封接缝（[设计](docs/capture-stage.md) 1.2.0、[Pipeline 契约](docs/inferworker-pipeline-parity.md) 0.7.2）：CaptureStage 将 FrameSource 的 CoreFrame 写入 PipelineContext 并标记 EOF；新增 `submit_core_frame`，源 frame_id/timestamp/source_id 仅作元数据，Worker 自增 frame_id 决定推理相位，submitted_ts 统一负责 last_seen/throttle/latency，不再保留 arrival_ts 副本；裸数组入口 schema 与行为不变，兼容实现按 stub 实际签名逐字段传参；联合相关测试 219 项及全套件 1832 项通过、1 项跳过） | ✅ 已合入 main（PR #38 → `cfde995`） |
| 2026-12-08 | VisionCore 接管准备与真实硬件验收（[设计](docs/visioncore-cutover-readiness.md) 1.0.0、[Pipeline 契约](docs/inferworker-pipeline-parity.md) 0.8.0）：新增默认关闭的实验性 Pipeline 开关、默认开启的连续 3 帧失败下一帧 Legacy 回退与 generation 防迟到覆盖；新增 Legacy/Pipeline 性能 A/B、确定性有界 soak 和真实摄像头 MainWindow E2E；修复录制动画 Qt6 `state()` 与池化 RecorderThread `_done` 停止契约。单摄像头真实硬件双模式/录制 2 项通过，全套件 1879 项通过、2 项跳过；默认 Legacy 与 InferWorker 宿主架构不变 | ✅ 已合入 main（PR #39 → `41a6f2f`） |
| 2026-12-08 | PR #39 审查修正（[设计](docs/visioncore-cutover-readiness.md) 1.0.1、[Pipeline 契约](docs/inferworker-pipeline-parity.md) 0.8.1）：真实 `_run_pipeline_mode` 三类故障变异验证；多 slot 独立 frame_id 相位；重复设置幂等；阈值单一轻量常量；git dirty 未知态；聚合摘要替代大体量逐帧产物；Recorder 5s 总预算与锁外停止；明确失败帧活动时刻与 orphan controller 边界。全套件 1895 项通过、2 项跳过，真实硬件复跑 2 项通过 | ✅ 已合入 main（PR #39 → `41a6f2f`） |
| 2026-12-08 | PR #39 复审 N1-N3（[设计](docs/visioncore-cutover-readiness.md) 1.0.2、[Pipeline 契约](docs/inferworker-pipeline-parity.md) 0.8.2）：新增独立录制控制锁串行化 start/stop/stop_all/shutdown，消除重启窗口停止请求丢失，字典锁仍仅短操作且停止总预算 ≤5s；过渡期 `is_recording=False` 显性化；同步 setter 幂等与阈值常量 docstring。全套件 1896 项通过、2 项跳过，真实硬件复跑 2 项通过 | ✅ 已合入 main（PR #39 → `41a6f2f`） |
| 2026-12-08 | VisionCore 生产验收分层与自动门槛（[设计](docs/visioncore-production-acceptance.md) 0.1.0）：新增 A2 required label/bbox/stable track/Target/Cell 语义、多设备 `VDP_E2E_DEVICES` 验收入口、warmup 后 RSS 采样与 FPS/p95/内存/时长 gate；单摄像头 A2 双模式通过，A3 多路因缺第二块摄像头未签收；真实模型 30 帧与 10 秒 soak gate 通过，60 帧编排 gate 因 FPS/p95 回归保留失败证据；全套件 1913 项通过、2 项跳过 | ✅ 已合入 main（PR #40 → `c5a9635`） |
| 2026-12-08 | PR #40 审查修正（[设计](docs/visioncore-production-acceptance.md) 0.2.0）：开发依赖声明 psutil；gate 默认校验 schema、clean/revision provenance 与 p95 最小样本，CI 在干净 PR 头执行 benchmark→gate→artifact；required label 跨模式断言恢复无条件执行；稳定 track 排除 predicted_only 并拆分 observed/pass/verified；旧证据保留、新证据按被测代码 commit 单独留痕。全套件 1918 项通过、2 项跳过，真实 A2 复跑 2 项通过、1 项跳过 | ✅ 已合入 main（PR #40 → `c5a9635`） |
| 2026-12-08 | VisionCore 编排性能回归调查（[设计](docs/visioncore-performance-regression.md) 0.1.0）：新增 Stage/Worker 分阶段耗时、独立重复 A/B 与中位数聚合；功能/provenance 每次校验，FPS/p95 按重复中位数判定；墙钟与帧时延统一 perf_counter、detection_ready 事件唤醒；CI 改为 3 次重复；非 DEBUG 不再逐 Stage 计算 context.summary。最终 5 次干净提交验收通过：FPS 回归约 2.71%、p95 增幅约 1.00%，共享后处理成本两路基本相同；全套件 1922 项通过、2 项跳过 | ✅ 已合入 main（PR #41 → `b1de891`） |
| 2026-12-08 | 性能门禁复审修正（[设计](docs/visioncore-performance-regression.md) §8）：每次独立 A/B 的全部检查必须通过，禁止中位数吸收灾难性回退；探针只包装 `Pipeline.add_stage`/Stage.process 与 Worker 方法去重，生产 `Pipeline.run` 原样测量；soak 时钟纪元分离、顶层聚合字段一致、logger 级别恢复、CI 覆盖 `visioncore/pipeline/**`；父提交自指证据移除，当前签收以 PR 头 CI artifact 为准。全套件 1925 项通过、2 项跳过 | ✅ 已合入 main（PR #41 → `b1de891`） |
| 2026-12-08 | 性能门禁最终审查修正（[设计](docs/visioncore-performance-regression.md) R3/R9/R10）：实例/类级探针去重键分离，slots-only Stage 不再嵌套；CI 冒烟预算与预发布严格预算分离；重复 A/B 交替首发并记录 mode_order，降低同进程顺序偏差。全套件 1927 项通过、2 项跳过 | ✅ 已合入 main（PR #41 → `b1de891`） |
| 2026-12-08 | VisionCore 预发布加固与等价性性能修复（[生产验收](docs/visioncore-production-acceptance.md) 0.3.0、[性能调查](docs/visioncore-performance-regression.md) 0.2.0、[CaptureStage](docs/capture-stage.md) 1.3.0、[Pipeline 契约](docs/inferworker-pipeline-parity.md) 0.9.0）：cutover CI 双触发覆盖 `ai/inference.py`；新增 `--min-fps` 双模式逐次+聚合绝对下限；C1 对齐 YOLO 关闭时的 denoise/模型/tracker 门控并消除 rectangle-only 无效工作；C3 弱引用缓存签名决策且保持 TypeError 单次执行；C4 提升已证明无新增副作用的 import 并删除死 import；校正历史证据引用。main `4654928` 的 60 帧严格基线失败后，开发工作区 5 次 4 slot × 600 帧复测全部非 provenance 检查通过（FPS 502.96/503.22、p95 2.842/2.952ms），dirty provenance 仍正确拒签；全套件 1967 项通过、2 项跳过 | ✅ 已合入 main（PR #42 → `91b866b`）；默认 Legacy，A3/A4 未签收 |
| 2026-12-09 | VisionCore 清洁提交严格复测（[生产验收](docs/visioncore-production-acceptance.md) 0.3.1、[性能调查](docs/visioncore-performance-regression.md) 0.2.1）：功能提交 `4a7967b` 上 clean/revision provenance 与聚合 FPS/p95/min-FPS 通过（FPS 418.03/397.83、p95 3.875/4.182ms），但 5 次中 2 次 FPS/p95 失败，R1 总 verdict 仍为 FAIL；保留完整证据，不按成功子集或中位数签收 | ✅ 已合入 main（PR #42 → `91b866b`）；默认 Legacy，A3/A4 未签收 |
| 2026-12-09 | PR #42 审查修正（[生产验收](docs/visioncore-production-acceptance.md) 0.3.2/G15、[性能调查](docs/visioncore-performance-regression.md) 0.2.2、[CaptureStage](docs/capture-stage.md) 1.3.1）：CI 在重型依赖前真实执行轻量 workflow+gate pytest 并加 `--min-fps 15`；签名失败不缓存且可自愈；单次/聚合统一严格有限数值口径；真实模型报告记录 SHA-256 并复核运行前后一致，gate 新增 `--expected-model-sha256`；补齐 C4 与 import 时机说明。全套件 2036 项通过、2 项跳过 | ✅ 已合入 main（PR #42 → `91b866b`）；默认 Legacy，A3/A4 未签收 |
| 2026-12-09 | PR #42 后续审查留档（[生产验收](docs/visioncore-production-acceptance.md) 0.3.3、[接管准备](docs/visioncore-cutover-readiness.md) 1.0.4）：N1 `--no-require-clean-git` 既有语义缺陷单独登记 Issue #43，不在本 PR 暗改 G11；N2 三份历史 PASS 标注现行 gate 下失效且不改写原证据；N3 增加模型路径 preflight 示例；N4 明确绝对路径会进入报告，公开入库推荐相对路径 | ✅ 已合入 main（PR #42 → `91b866b`） |
| 2026-12-09 | VisionCore 生产证据阶段与 Issue #43 修复（[E2E 证据](docs/visioncore-e2e-evidence.md) 0.1.0、[生产验收](docs/visioncore-production-acceptance.md) 0.4.0）：开发 `--no-require-clean-git` 放行 dirty/unknown 并记 not_measured，expected_revision 仍强制；新增真实摄像头 single/multi JSON artifact、UTC/git/model SHA provenance、stdlib-only verdict 与 CI 轻量守护，逐 slot 校验语义和链路计数；CI 另在重型依赖后执行 benchmark 兼容测试。真实单路 chain-only 落盘及拒签验证完成，严格 A2 因画面无 person 未通过；全套件 2137 项通过、2 项跳过 | ✅ 已合入 main（PR #44 → `d783059`）；默认 Legacy，A3/A4 未签收 |
| 2026-12-23 | MotCore-V2 跟踪质量评测与原型沙箱基建（[设计](docs/mot-v2-tracker-design.md) 0.1.0）：新增共享类型契约、原子写检测/特征/GMC 缓存与加载器、不污染原始 GT 的 full/half_dev/half_val TrackEval 评测器、多进程并行消融排行工具、YOLO P3 描述子/动态批 OSNet 外观/GMC 相机矩阵构建器；修复离线评测零外观与低分检测被 conf=0.25 截断两类历史口径盲区；不改 `ai/tracker.py` 与 `rust/` 默认行为 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main） |
| 2026-12-24 | Qt 动画回调生命周期防护与 PyQt 测试隔离（[设计](docs/qt-animation-lifecycle-safety.md) 1.0.0）：用 `sip.isdeleted` 存活守卫修复动画未结束关窗时回调解引用已析构 C++ 控件/效果与延迟定时器重启死对象的隐患；测试会话共享单一 session 级 `QApplication` 并同步冲刷模块 `DeferredDelete`；定位并消除 MotCore-V2 新测试加入后全套件在 `test_squircle` teardown 的 `0xC0000005` 原生崩溃（证伪循环 GC 猜测）；全套件标准 `pytest tests/` 最终实测 2211 通过、2 跳过 | ✅ 开发分支验证通过（分支 `codex/mot-v2-tracker`，未合入 main） |
| 2026-12-24 | MotCore-V2 P0 收尾与 P1 共识原型消融/盲测（[设计](docs/mot-v2-tracker-design.md) 0.2.0）：修正共识原型两处错误测试期望并导出 `ConsensusMotConfig`/`ConsensusMotTracker`、接入 `consensus_mot` 消融分发；修复缓存构建器断点重写 `need=False` 目标删 `gmc.npz` 的 bug 与 ORT 绑核 24 线程自旋问题、补 `feature_imgsz` 等指纹；新增 `run_mot_v2_official_grid.py`（外部 runner 子进程隔离 + 断点/复用 + 统一 TrackEval + Pareto 前沿）；`half_dev` 上共识剥离相对匈牙利大幅正增益（同代价 +1.85～+3.57 HOTA、IDSW 降 40%～70%），但 TAI 外观豁免与多原型 K>1 未测出增量；预注册一次性 `half_val` 盲测未满足“HOTA/AssA/IDF1 同时胜”P3 硬门（A1 仅 IDSW 更低，A2 胜 IDF1/MOTA/IDSW 但 HOTA/AssA 略输），MOT20 私有 `full` 预注册盲测同样未过该门（赢 AssA/IDSW，HOTA/IDF1/MOTA 落后 TrackTrack MOT20 预设），曾误判 MOT20 公开 `det.txt` 二值列为截断损坏并加拒绝守卫，后经官方 `MOT20Labels.zip`（SHA-256 校验一致）逐字节比对证实为官方原生二值标记格式（两组精度均 >91%），已撤销拒绝守卫改为审计 + `--binary-conf-as` 显式统一映射，故未进入产品双实现 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；`ai/` 与 `rust/` 未改动） |
| 2026-12-24 | MotCore-V2 Round-2 因果自标定联合选参与纯净外部盲测（[设计](docs/mot-v2-tracker-design.md) 0.3.0）：仅在 MOT17 `half_dev` 五个扰动条件完成 1152 配置联合网格，以最差 A2 HOTA、双组序列级 CV 和总 IDSW 硬门冻结 `h0.50_b0.65_l0.30_t0.38_m2_w0.35_a0.12`（均值 HOTA 52.948、最差 A2 51.624、总 IDSW 821）；DanceTrack val 25 序列在同检测/OSNet/GMC 下一次性预注册盲测，HOTA/AssA/IDF1 对 TrackTrack MOT fixed 仅 +0.019/+0.315/+0.023，但 IDSW 1826 对 1539、Frag 4152 对 3327，未过 P3 门，禁止在该集及已暴露 `half_val`/MOT20 回头调参；DanceTrack 25 序列与 MOT20 `public-uniform1` 4 序列缓存均通过加载验收，全套件 2217 通过、2 跳过，产品代码/Rust/golden 未改 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；不进入 P3 产品双实现） |
| 2026-12-24 | MOT20 官方在线评测渠道勘误（[设计](docs/mot-v2-tracker-design.md) 0.3.1、[基准协议](docs/tracking-quality-benchmark.md) 0.2.5）：经页面与公开 API 复核，旧 MOTChallenge 网站存档不等于 MOT20 评测终止；现行 [CodaBench 竞赛 10050](https://www.codabench.org/competitions/10050/) 的 Testing Phase 为 Current、end=null。MOT20 test 纳入最终冻结后的一次性官方盲测，遵守八序列提交包、24 小时间隔和禁止服务器调参规则；上传需用户明确授权，MOT17 渠道另行核验 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main） |
| 2026-12-24 | TrackTrack 数据集分支与超参预设解耦及 DanceTrack `tt_mot_fixed` 基线勘误（[设计](docs/mot-v2-tracker-design.md) 0.3.2 §12）：查明原 Round-2 DanceTrack 盲测给 `tt_mot_fixed` 误传 `data_path="MOT17"`，关掉了官方在 DanceTrack 上对所有超参必开的 `track.py:92` New/Lost 宽高速度清零分支；仓库外 runner 解耦 `dataset`（显式参数、与序列名冲突抛错）/ `data_path`（仅 legacy 复现）/ `seq_name_default`，默认 aspect 过滤对齐官方，补 `run_meta` 审计字段与 15 项单测（子进程 import 副作用守护）。按独立基线勘误预注册（UTC 09:43:16Z 先写后跑）只重跑外部 `tt_mot_fixed`，我方与另 3 个对手只读复用原文件（100 个 txt 哈希逐字节一致、指标零差异、原 271 文件未变）：修正后 `tt_mot_fixed` 为 HOTA 48.718 / AssA 34.257 / IDF1 50.762 / IDSW 1605 / Frag 3459，我方冻结 48.375 相对其七项指标全部落后（HOTA -0.343、AssA -0.201、IDF1 -0.614、IDSW +221、Frag +693），原“+0.019 险胜、仅输 IDSW/Frag”结论作废；总体产品 P3 仍不触发，全套件实测 **2232 passed, 2 skipped**，`ai/`/`rust/`/golden 未改 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；不进入 P3 产品双实现） |
| 2026-12-24 | 尺度动力学开关与 MOT17 `half_dev` 预注册消融（[设计](docs/mot-v2-tracker-design.md) 0.4.0 §13，勘误提交 `2a9be35` 后执行）：查明沙箱 `ScaleDampedKalman.predict` 将像素尺度 `std_pos` 赋给无量纲 `log w/h` 的 Q 分量导致 `K_size≈0.99988` 饱和、尺度-速度互协方差被抹平、尺度速度失效；新增 4 个默认全关开关 `scale_q_unit_fix` / `scale_q_size_ratio` / `scale_vel_tau_sec` / `nonactive_scale_vel_zero`（默认逐位复现旧行为，8 项新单测）。先写预注册（SHA-256 `27AF2777…FAA8A`）并 pin 代码哈希，**只在 MOT17 `half_dev` 五条件**跑固定 16 配置（核心 2×2×2 + `s_q` 灵敏度），锚点 35 个 txt 与 Round-2 SHA-256 逐字节一致、指标零差异。预注册硬门（含 mean HOTA 增益 ≥ +0.20）**0/15 通过，`selected_tag=null`**，未触碰 `half_val`/MOT20/DanceTrack；事后描述性分析显示强协同：修 Q 后 `znon` 条件效应 +0.33 HOTA / +0.62 AssA / -35 IDSW，最简组合 `q1r030_s00_z1` 对锚点 HOTA +0.162 / IDF1 +0.392 / IDSW -16 / Frag -155，5 个配置仅差 `g1` 一条幅度门——作为下一轮未暴露验证的方向线索，不改默认值、不触发 P3。全套件实测 **2240 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；沙箱 dev 实验完成，不进入 P3 产品双实现） |
| 2026-12-24 | DanceTrack `train` 隔离 dev/盲测阵地与官方 test 渠道契约（[专项协议](docs/dancetrack-train-dev-blind-protocol.md) 1.0.0、[基准协议](docs/tracking-quality-benchmark.md) 0.2.6、[设计](docs/mot-v2-tracker-design.md) 0.4.1）：在未知其余序列 ID、未读 GT 内容前预注册固定盐值 SHA-256 切分规则（预注册 SHA-256 `FC6AFB66…75AC6`），把官方 train 40 序列切为 **20 `dev`**（`G:\基准测试\DanceTrack\train_dev` 明文 GT，5 折 CV 各 4 条）与 **20 `blind_reserved`**（明文目录零 GT，GT 仅存密封 zip，特征缓存 41 文件 SHA-256 在任何 dev 跟踪前预封存）；从 ModelScope 官方镜像整包按 LFS SHA-256 校验后单遍流式物化（本地原有 `train1.zip` 亦已 LFS 校验）。按预注册首轮只跑固定 6 方 dev 面板（TrackTrack 两个对手均正确传 `dataset="DanceTrack"` 并核验官方 Dance 分支开启）：最强对手 `tt_mot_fixed`（MOT 全局参数 + Dance 分支）HOTA 48.792 领先；唯一候选 `cm_qfix_z1` 对锚点 COMBINED HOTA +0.060、IDF1 +0.611、IDSW -13、Frag -251，但 **5 折只赢 2 折（等权逐序列均值 -0.236，9 胜 11 负）**，预注册提名门 `c2/c3` 未过，正式记录 **`blind_candidate=null`**，盲测 20 序列零跟踪/零评测/GT 零读取，哈希前后未变。另经 API 核实 DanceTrack test 官方渠道已迁至 [CodaBench 14885](https://www.codabench.org/competitions/14885/) 活跃开放（每日≤3、总计≤100、主榜 HOTA；公开榜首 90.50，在线/离线混排，须与纯在线口径分赛道）。仓库代码与 `ai/`/`rust/` 零改动，全套件实测 **2240 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；dev/blind 阵地就绪，盲测未触发，P3 不进入） |
| 2026-12-24 | `DanceTrack train_dev` 第二轮 2×2×2×2 全因子 dev 消融（[专项协议](docs/dancetrack-train-dev-blind-protocol.md) 1.1.0 §6）：模型跟踪代码零改动，只补 `tests/test_mot_v2_assoc_flags.py` 3 项开关行为/组合确定性测试。先写预注册（SHA-256 `A53D4098…E99`）并 pin 与首轮一致的模型代码哈希，锚点 `ta0_t38_la0_w00` 20 个 txt 与首轮逐字节一致、指标差 `0.0`。固定 16 格（`tai_active_only` × `tai_iou_thresh{0.38,0.55}` × 低分外观 × `w_angle{0,0.05}`，底参 `cm_qfix_z1`）仅在 20 条 `train_dev` 上跑完，盲测 20 条继续零暴露。晋升硬门（含等权逐序列 HOTA ≥+0.30、≥4/5 折胜率、IDSW/Frag 不增）**0/15 通过，`selected_tag=null`**，主流程与落盘完成后仅脚本末尾 stdout 打印报错（未重跑，另存未执行的修正复现脚本）。正交结论：`tai_active_only` 与放宽 TAI 到 0.55 两假设均被证伪（前者效应≈0，后者 IDSW +57）；`low_app` 单独开掉分但与 `w_angle` 强正交互（交互 +0.689 等权 HOTA / +1.057 AssA），最好配置 `ta0_t38_la1_w05`（COMBINED HOTA 47.413、等权 +0.521、IDF1 +0.43）仍因 IDSW +36 与折胜 3/5 未过 `g5/g2`，且落后 `tt_mot_fixed` 1.38 HOTA，未触发盲测。全套件实测 **2243 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；dev 负/部分正结论如实记录，P3 不进入） |
| 2026-12-24 | 方向 1 双 dev 联合消融：低分非对称/门控外观融合 × 确认严格度（[专项协议](docs/dancetrack-train-dev-blind-protocol.md) 1.2.0 §7、[设计](docs/mot-v2-tracker-design.md) 0.5.0）：沙箱 `consensus_tracker.py` 新增默认 `low_app_fusion_mode="inherit"`（逐位保持历史），补 `min_only`（`min(c_base, d_app+penalty_low)`）与 `gated_min` 及 6 项新单测；按预注册（SHA-256 `8ACEC3D4…B57B`）以**同一全局 16 配置同时跑 `train_dev` 与 MOT17 `half_dev` 五条件**，三重逐字节锚点（D 20 txt、M 35 txt、次锚点 20 txt）全部逐字节复现、指标差 `0.0`，退出码 `0`，盲测 20 序列零暴露。**跨域晋升门 0/15 通过，`selected_tag=null`**。核心机制发现：① `min_only`/`gmin` 降代价救援全部 8 门全挂，因扰动 `consensus_peel` 互最近邻 `argmin` 顺序引发抢配，D 池 IDSW 均值翻倍（1520→2611/2242）、M 池 IDSW 同涨——证明混池互最近邻下不可靠降边代价救援；② `min_track_len=3` 严格确认跨域降 IDSW（M 池 −9~13%、D 池严格下降），最好格 `lin_l3_w05`（l3+线性低分外观+w_angle=0.05）在 D 池把对 `tt_mot_fixed` 的 HOTA 差距从 −1.774 缩小至 −1.046（IDF1 差距缩至 −0.41）且 IDSW 少 50，但因晚 1 帧确认输出导致 M 池 HOTA 微降 −0.084 / 最差 A2 −0.28 及 D 折胜 3/5 而未过跨域门，不作盲测候选。全套件实测 **2249 passed, 2 skipped**，`ai/`、`rust/` 零改动，P3 不触发 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；沙箱开关默认 inherit，盲测未触发，P3 不进入） |
| 2026-12-25 | 选项 A 双 dev 既有结构开关 2×2×2 消融（[专项协议](docs/dancetrack-train-dev-blind-protocol.md) 1.3.0 §8）：模型代码零改动，在固定底参 `cm_qfix_z1` 上交叉 `low_conf_mode{mixed_penalty,two_stage}` × `min_track_len{2,3}` × `strict_new_removal{True,False}`，双锚点 110 个 txt 逐字节复现（D 对首轮/上轮、M 对 §13/上轮，指标差 0.0），预注册（SHA-256 `99C22F49…1F501`）后单次执行退出码 0。跨域晋升硬门 **0/7 通过，`selected_tag=null`**：`two_stage` 虽降 D Frag（均值 3129.8→2760.2）与双域 IDSW，但因 Pass A 仍 Active/Lost 混池抢高分且 Pass B 排除 `misses>0` 轨，导致 AssA/IDF1 与 HOTA 显著回退（如 `ts_l3_s1` D HOTA −1.55、AssA −1.83、折胜 0/5）；`strict_new_removal=False` 因未成熟轨不受 `track_buffer` 过期约束而滞留苏醒抢配，双域 IDSW 反升（M `805→906` / `701→825`）。盲测 20 序列继续零暴露；按用户预授权 `先 A，若 0 过门自动转 B-算法` 转入 B-算法结构重构。代码未变，全套件基线 **2249 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；Option A 负结果如实沉淀，盲测未触发，P3 不进入） |
| 2026-12-25 | B-算法关联结构重构双 dev 预注册消融（[专项协议](docs/dancetrack-train-dev-blind-protocol.md) 1.4.0 §9、[设计](docs/mot-v2-tracker-design.md) 0.6.0 §14）：沙箱 `consensus_tracker.py` 新增默认 `"inherit"`/`False` 的 `mature_pool_mode`（Active/Lost 分池及 Lost 池低分外观）、`confirm_mode`（有界窗口累计确认）、`tentative_low_match`（新生轨 T1 高分后 T2 低分补配）与 `no_app_on_low_override`，新增 10 项单测与 12 格非退化单测；全套件 **2259 passed, 2 skipped**，12,000 帧跨模块默认对拍零位差，预注册（SHA-256 `9C1F3851…C9D42FF`）四束历史参照 **220 次 txt SHA-256 全部逐字节一致**、指标差 `0.0`，盲测 20 序列保持 100% 零暴露。12 个 `min_track_len=3` 候选对真实锚点 `cm_qfix_z1` 跨域硬门 **0/12 通过，`selected_tag=null`**：纯分池 `active_first` 在低列无外观下让 Active 按几何抢 Lost 找回框导致 M mean HOTA 均值降 0.30；`active_first_low_app` 虽使 D 等权最高 +0.368、IDF1 差距缩至 −1.09，却推高 D IDSW/Frag 并掉 M；窗口确认主效应≈0 且 M IDSW 微升，新生低分补配推升双域 IDSW。按 `no_escape` 契约已**停止自动追加 dev 网格**，不触发盲测或 P3，等待用户选定后续方向 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；沙箱新开关默认 inherit 逐位等价，盲测未触发，P3 不进入） |
| 2026-12-25 | 赛道 B 系统级冲榜路线协议与三大官方渠道核验（[协议](docs/mot-trackb-system-sota-protocol.md) 1.0.0、[基准口径](docs/tracking-quality-benchmark.md) 0.2.7）：用户明确最终目标为官方测试集刷榜与 SOTA 论文，拍板放弃继续在 tracker-only 局部开关网格调参（前 5 轮 dev 预注册全负），转向**强系统底座 + 自研在线跟踪核心 + 标准离线后处理双口径消融**的系统级路线。独立核实 MOT17 官方 test 渠道为 [CodaBench 10049](https://www.codabench.org/competitions/10049/)（旧站存档页明文指向，phase `16382` Current，日限 1 次，`registration_auto_approve=False` 需人工审核），并实测 MOT20 `10050`（日限 1 次、需审核）与 DanceTrack `14885`（日限 3/累计 100、即时通过）实时公开榜（榜首分别为 `71.09`/`71.75`/`90.50` HOTA）；纠正文献线（DanceTrack 已发表 HOTA 最高是 AAAI 2026 SAM2MOT **75.8** 与 CVPR 2025 MOTIP **73.7**，而非 TrackTrack 表里的 66.5；MOT17/20 存档最高 `67.54`/`67.47`）。锁定用户授权边界：`blind_reserved` 20 序列连图像训练也 100% 封存；train GT 仅限固定超参 SGD 训练并用 `last.pt`（禁 `best.pt`）；本地选参只在允许 dev；每次上传逐次预注册并获用户明确同意，严禁服务器调参。本提交纯文档协议，全套件 **2259 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；B0 协议与核验完成，未开始训练/下载/上传） |
| 2026-12-25 | Track B 首批 clean-room 模块落地、DanceTrack test 图像本地物化与 B2 在线核心初筛（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.0 §6）：新增独立模块 `benchmark/mot_v2_proto/system_tracker.py`（慢 EMA 无年龄衰减外观记忆、全列外观、固定/归一化权重、`extra_dets` 通道、秒级 buffer/可见性门，12 项单测）、`offline_link.py`（前向无环全局二分图轨迹段连接 + 断档线性插值，6 项单测）、`mot_v2_reid.py`（PK+CE/triplet 固定轮次训练只写 `last.pt` 禁 `best.pt`、命名空间身份键、重嵌入新目录保持框/GMC 逐元素不变，4 项含端到端 CPU smoke 单测）；全套件实测 **2281 passed, 2 skipped**。DanceTrack test 图像从本地 tar 白名单物化到 `G:\基准测试\DanceTrack\test_input`（35 序列 38,551 帧全部核对 `seqLength`、0 GT，与本地 MOT17 test 5,919 帧共两测试集图像就绪零下载）。发现并量化旧 `_ProtoBank.similarity_vec` 的 `age_decay` 时间衰减在匹配代价里对 Lost 轨的系统性外观重罚。B2 16 候选双 dev 预注册初筛（锚点 110 对 txt 与历史逐字节一致）**0/16 过门、`selected_tag=null`**（最好格 `l1_w00_n0_m3` D 折胜 4/5、IDF1 48.829 距 `tt_mot_fixed` 仅 −0.164，但 IDSW/M HOTA 未过），进一步证实需转向强 L1 特征与 SAM2 掩码记忆。盲测 20 序列零跟踪/零评测/零读 GT/零用图，未下载外部数据、未上传 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；模块默认独立不影响既有跟踪器，等待 Q4 下载审批与账号审核） |
| 2026-12-25 | 第八次交接整理与 CodaBench 界面/许可交接前补遗（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.1 §7、[交接](docs/mot-v2-tracker-handoff.md) 顶部第八次交接）：核实三竞赛 `starting_kit=None`（页面本无 starting kit 下载按钮，官方规范在 `参与` 与 `术语` 标签页），MOT17/MOT20 `terms` 许可为 **CC BY-NC-SA 3.0**；用户截图显示 MOT20 页头“当前活跃阶段：无”（与 API `Current` 并存，需登录态 `我的投稿` 确认上传入口）及平台“默认队列负载过重、请勿取消投稿”提示；明确**截至交接用户尚未批准任何外部下载**，下一棒先确认 Q4 审批与账号审核再推进。全套件基线 **2281 passed, 2 skipped**（纯文档交接） | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；等待用户交接给下一 Agent） |
| 2026-12-25 | Track B Q4 方案甲批准下载与 MOT20 test 物化、S1 SAM2 沙箱因果 smoke 与 ReID 取图修复（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.2 §8）：用户确认 MOT17 `10049`/MOT20 `10050` 已申请待审核、DanceTrack `14885` 已通过审核可提交，并批准**方案甲全包**（D1–D6 含 D3、D5 m/l/x 全项，SAM2 Meta 原生 `.pt` 路线 A；下载批准 manifest 先于下载 `open('x')` 落盘，`upload_authorized=False`）。10 个外部文件共 5.912 GB + G: venv PyPI 小包约 0.65 MB 全部下载并 pin SHA-256（D2/D3 与 HF LFS `X-Linked-ETag` 一致、D6 符合官方哈希前缀、D5 锁 release `v8.4.0`）；D1 白名单只抽 `test` 图像与 `seqinfo.ini` 到 `G:\基准测试\MOTChallenge\MOT20\test`（`04/06/07/08` 共 **4,479** 帧、CRC/SOI/`seqLength` 全过、0 GT/0 `det`、train 与其他成员字节未打开，5 MB 残卷未覆盖），三大官方 test 图像至此 100% 本地就绪。S1 在 G: 建独立 `_venvs\sam2`（复用 E: torch 只读追加 `sys.path` 末尾，`--no-deps --no-build-isolation` 与 `SAM2_BUILD_CUDA=0`，E: `venv` 经 `pip freeze` diff=0、文件数 47,294 不变与最大写入时间不变三重证明零变化），用 O(1) 懒加载视图与有界记忆剪枝跑通合成 36 帧因果 smoke：**像素逐位等价、出生/中途校正下剪枝与无剪枝逐帧 `torch.equal`、前 24 帧前缀与全长前 24 帧逐位相等**三项证明全过，峰值显存 3.20 GiB。修复 `mot_v2_reid.py` 在 DanceTrack 8 位文件名（`00000001.jpg`）与中文路径下失效的硬阻塞（按整数文件主干每序列建一次映射 + `np.fromfile`/`cv2.imdecode` Unicode 安全解码 + 新缓存 `meta.json` 保留源元数据键），新增非 ASCII+8 位端到端回归测试，全套件 **2282 passed, 2 skipped**；`ai/`/`rust/`/golden 零改动，盲测零触碰，零上传 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；下一步 S2 ReID `last.pt` 训练与双 dev 预注册） |
| 2026-12-25 | S2 ReID 训练前 `io_workers` 有序并发解码与训练/跨域消融契约锁定（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.3 §9，前置提交 `9312446` 已完成方案甲下载物化与 S1）：`train_reid_sgd` 新增默认 `io_workers=1` 参数（默认路径逐行不变），`io_workers>1` 时用 `ThreadPoolExecutor.map` 并发执行纯函数解码+裁剪（工作线程零 RNG 消耗且保序返回，主线程仍按原样本顺序串行跑含 RNG 的增广），第 6 项单测证明 `io_workers=1` 与 `4` 的 `backbone_state_dict` 全张量 `torch.equal` 且训练损失日志逐项完全相等；真实 1080p 预检并发解码裁剪加速 3.51×。只读预检确认 MOT17 7 个 `-FRCNN` train GT 为 509 身份/89,682 样本、DanceTrack `train_dev` 20 序列为 199 身份/169,332 样本（blind 交集 0）；两域固定超参（`epochs=30`、PK 32×4、`batches_per_epoch=80` 共 2400 固定步、`lr=3e-4`、`img_hw=(256,128)`、`io_workers=8`、`seed=20261225`、只用本地 D6 ImageNet 骨干与 `last.pt`）与“同固定 tracker 配置下配对比较、身份不相交跨域 ReID（MOT17 ReID→DanceTrack `train_dev` 与反向）为主证据”的防泄漏消融原则在训练前写入协议锁定。全套件 **2283 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；S2 训练 manifest 随后 `open('x')` 写入执行） |
| 2026-12-25 | S2 MOT17 ReID `last.pt` 训完与 DanceTrack v2 manifest 替代、S3 零验证检测训练模块、S4 `mask_mix` 默认关闭接入（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.4 §10）：S2 MOT17 ReID 按原 manifest 固定 30 轮 2400 步完成且只用 `last.pt`（SHA `5449023C…59D`，无 `best.pt`、训练期零跟踪评测）；DanceTrack 首启在 `out_dir` 创建前因 runner 将 `str(g)` 与 `Path` 对象直接 `==`（恒 False）断言失败退出（零权重/零训练副作用），按不可变 SOP 保留旧 runner/manifest，新建 runner v2（`Path.relative_to` 结构比较）与参数逐项相等的 manifest v2 并写 resume 编排器复用 MOT17 产物、补齐 DanceTrack 与 12 份重嵌入后唤醒已守候的 S2b（MOT20 ReID）→ S3（三域 `yolo26l`）串行 GPU 链。新增 `benchmark/mot_v2_det_train.py`（`FixedLastEpochDetectionTrainer` 覆写 `validate`/`final_eval`/`get_validator`/`label_loss_items` 使全程零验证指标、`results.csv` 纯 train/lr 列，`best.pt` 仅哈希字节验证与 `last.pt` 全同；真实 `yolo26m.pt` CPU smoke 全过）与三域 YOLO 训练数据集（MOT17 5,316、DanceTrack 21,597、MOT20 8,931 图，全硬链接在 G:）；S3 链预注册只看显存/墙钟预算的固定 `batch`/`epochs` 规则。S4 新增 `mask_cues.py`、`mot_v2_dual_pool.py` 并在 `SystemMotTracker` 加默认 `mask_mix=0.0` 的掩码几何凸组合（`mask_cues` 可选参数），改前 600 帧基准快照经 **1,200 次 `np.array_equal`** 对拍逐位全同；查明当前 `venv` PyTorch 未编译 FlashAttention（严禁改动 `venv`），SAM2 推理必须开 BF16 autocast（不开慢约 6 倍），固定 `W=30, B_max=4` 窗口批量 cohort 传播在锚点帧不发线索保证纯时序因果（前缀逐位相等、与官方 BF16 平均掩码 IoU 0.9996）；记录 YOLO26 双 NMS 三铁律（`end2end=False` 否则忽略 `iou_thres`、`non_max_suppression` 原地改输入必须各传 `raw.clone()`、NMS 放 `inference_mode` 块内）。新增 16 项单测，全套件 **2299 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；S2/S2b/S3 训练链后台串行推进中） |
| 2026-12-25 | 官方提交 zip 打包器与上传候选防呆门（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.5 §10.5）：新增 `benchmark/mot_v2_submission_pack.py`（纯 stdlib 顶层），行格式与 `write_mot_results` 逐字节一致，`min_box_area`/`max_aspect_wh` 在打包端显式过滤计数，固定 `ZipInfo` 元数据保证同输入 zip SHA-256 完全确定，排他 `open('xb')` 且成员集合不符在创建文件前拒绝，写后做 CRC `testzip` 与逐成员字节/格式回读自检；`prepare_upload_candidate_pack` 强制要求用户浏览器下载的公开提交参考 zip 实测 SHA-256 与 `dummy_rule_verified_from_public_reference=True` 才生成候选包报告，且显式 `upload_authorized_by_this_function=False`。DanceTrack ReID v2 训练已按 manifest v2 正常开训，四级串行 GPU 队列（S2 resume→S2b→S3→Post-S3 S3 dev 缓存与 S4 掩码线索）全部布防自动衔接。新增 4 项单测，全套件 **2303 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；后台训练链推进中） |
| 2026-12-25 | S2 两域 ReID `last.pt` 训练与重嵌入全完成，跨域配对双 dev 预注册 0/4 `selected_tag=null` 如实归档（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.6 §10.6）：DanceTrack ReID v2 固定 30 轮 2400 步完成（`last.pt` SHA `D6DA0935…E1B2`），MOT17/DanceTrack 各 6 份 2048 维重嵌入全部完成且框/conf/GMC 逐位不变，S2b MOT20 ReID 已自动接力上 GPU。S2 预注册实验（15 tag、825 任务）完整性铁证全过（55 个 B2 锚点 txt 逐字节一致、指标差 0.0、blind 封存不变）；身份不相交跨域主门 **0/4 过门、`selected_tag=null`**：但跨域 ReID 在全部 4 个固定 `SystemMotTracker` 上实现 D `mean_seq_HOTA`/`AssA`/`IDF1` 上升且 D `IDSW` 下降（最好格 `l0_w00_n1_m3` D 等权 HOTA +1.066、D COMBINED HOTA 47.904、4/5 折胜，仅卡 M 总 IDSW +19），M `meanHOTA5`/`IDF1_5`/`Frag` 亦 4/4 向好；未过主因是折间方差（部分格折胜 3/5）与对新 ReID 相似度分布未重校准导致的 M `pow18`/`minA2` 小降或 M IDSW 微涨。同域 `in` 特征出现 D HOTA +6.1 的虚高，证实**同序列训练身份被 ReID 记住导致严重身份记忆通胀**（方法论警示：目标域 ReID 迁移收益须以身份不相交跨域对或官方一次性冻结 test 验收衡量，严禁拿 `in` 数字外推 test）。代码零改动（纯文档与实测归档，沿用代码未变时全套件基线 **2303 passed, 2 skipped**） | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；S2b→S3→Post-S3 后台队列继续自动推进） |
| 2026-12-25 | R3 身份干净跨域 ReID 关联代价校准预注册（固定 8 格）0/8 `selected_tag=null` 与 R 系列停止线（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.7 §10.8）：在两个 dev 池均零身份泄漏的 `cross` 特征上测 `w_app {0.5,0.7} × normalize {F,T} × init_match_thr {0.70,0.80}` 对实时 B2 旧特征锚点的未放宽 B2 原 8 门，完整性铁证全过（55 锚点 txt 逐字节一致、指标差 0.0、blind 封存不变）。结果 **0/8 过门、`selected_tag=null`**，但 **`c_w07_n0_t070`（`w_app=0.7, normalize=False, thr=0.70`）同时通过 7/8 门**（D HOTA 48.128、等权 HOTA +1.187、4/5 折胜、IDSW 1508<1520、Frag 3076<3142、M meanHOTA +0.161、M IDSW 805→664 大降），仅卡 `m3`（M minA2 51.296 vs 51.754，−0.458）；另一格 `c_w07_n1_t070` D HOTA 48.627、IDF1 50.354 超 tt 但 IDSW/折胜未过。机制显示非归一化固定权重比逐对归一化更稳、放宽 `init_match_thr` 一致推升 IDSW。**按防过拟合 `no_escape` 原则立即停止纯关联权重小修网格（不开 R4 追 m3）**，只推进已布防的正交强机制队列（S2b MOT20 ReID → S3 `yolo26l` `last.pt` 强检测与 `extra_dets` → Post-S3 S4 SAM2 掩码线索及预注册消融）。代码零改动（全套件基线 **2303 passed, 2 skipped**） | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；等待正交强杠杆预注册结果） |
| 2026-12-25 | S2b MOT20 ReID `last.pt` 完成（三域 ReID 与 18 份重嵌入全就绪）及 S3 微基准修复与 WDDM 换页实证（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.8 §10.9）：MOT20 ReID 固定 30 轮训练已完成且训后核验全过，原 runner 仅在写结果摘要时因 manifest 键名 `git_commit_at_manifest_write` 抛 KeyError（结果文件未写、未重嵌入）；恢复脚本零重训校验 `last.pt`（SHA `5F1A7F05…5997`）补写 `open('x')` 结果记录并跑完 6 份重嵌入，三域 ReID `last.pt` 与 18 份缓存全部就绪。S3 微基准查明 `YOLO(pt).model` 为 EMA 推理张量（`requires_grad=False`）且 YOLO26 loss 需 `.sum()`，并实测 **`batch=6` 在 1280 下显存分配 16,164 MiB 超物理显存触发 Windows WDDM 换页**（7.19s/步、0.83 图/秒，比 batch=4 慢 14 倍，batch=8 挂起）——预注册的 `≤12,500 MiB` 规则成功拦截；修正微基准（新建可训练 `nc=1` 模型）确认 `batch=4`（10,911.9 MiB、0.336s/步）入选。`mot_v2_det_train.py` 增加 `warmup_epochs` 参数（默认 1.0），链 v2 预先写死图像预算 `epochs` 规则（MOT17 7 / MOT20 4 / DanceTrack 3）进入三域训练。全套件 **2303 passed, 2 skipped** | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；S3→Post-S3 后台串行推进中） |
| 2026-12-25 | Track B S3 外部系统关机中断取证与不可变预注册恢复（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.9 §10.10）：S3 链 v2 于 17:32:52 启动后在 17:36:58 被开始菜单正常关机（事件 1074）终止，第 1/7 轮约 4 分钟处中断、0 checkpoint/0 验证指标；将仅含 `args.yaml` 的残留 run 目录 `shutil.move` 隔离归档并落盘事故 JSON（SHA `3C66CBF2…2ECA8BB`），恢复链逐字节复用原链预注册 v2 与原 MOT17 manifest、三域从初始 `yolo26l.pt` 重新固定轮次训练并原样重启 Post-S3 总队列；仓库代码与 pin 文件零改动，20 条盲测封存哈希复核未变 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；S3 恢复链与 Post-S3 队列重启执行中） |
| 2026-12-27 | Track B S3 主机 commit 上限 OOM 取证与 F 盘固定页面文件扩容（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.10 §10.11）：恢复链于 12-25 22:19:29 在第 2 轮因 commit 上限 40.62 GB（32 GB RAM + 9.5 GB 系统托管 pagefile）不足崩溃（主进程 19.18 GB + 6 workers 12.6 GB + 基线 15.9 GB ≈ 47.7 GB，事件 2004 + `cv2.imdecode` 6.2MB 分配失败），第 1 轮权重从未使用并隔离归档；查明 G/H 为 USB 外接盘不宜放页面文件，经用户批准固定 `C: 8GB + F: 32GB`（内置 NVMe，commit 上限提升至 ~72 GB），保留全部原预注册超参 `workers=6` 不变 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；待一次重启生效页面文件后重启 S3） |
| 2026-12-27 | Track B 页面文件注册表改动全量还原与路线 1 零微调强检测快速验证切换（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.11 §10.12）：经 UAC 将 `AutomaticManagedPagefile=True`、`PagingFiles=?:\pagefile.sys`、`PagefileOnOsVolume=1` 精确恢复原值并与事前 `.reg` 备份逐项核对（F 盘无残留）；按用户拍板暂停 S3 微调训练与重启计划，改用本地 COCO 预训练 `yolo26x`/`yolo26l` 零微调检测框 + 已完成 S2 ReID `last.pt` 在允许 dev 走两阶段 `open('x')` 锁定预注册验证，门禁沿用 §10.7 不放松 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；路线 1 预注册与缓存构建推进中） |
| 2026-12-27 | Track B 路线 1 零微调强检测双 dev 预注册 4/4 主门全过（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.12 §10.13）：本地 COCO 预训练 `yolo26x` 零微调检测框（`classes=[0]` NMS0.80）+ S2 目标 ReID `last.pt` + 固定 `SystemMotTracker l1_w00_n0_m3`（`zs_only`）在允许 dev 通过全部 4 个预注册主配对门禁，`selected_tag=zs_yolo26x__l1_w00_n0_m3__zs_only`（D `train_dev` COMBINED HOTA 57.806，相对同 ReID `oldboxes` D meanSeq +3.922、HOTA +4.596，M 五条件均 HOTA +1.647）；55 锚点逐字节一致、盲测 100% 封存未用；如实记录目标域 ReID 在 dev 有同身份记忆红利，test 分数预期须单独评估，任何官方上传待用户逐次同意 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；dev 正结果已冻结记录，待 B3 与上传授权） |
| 2026-12-27 | Track B 路线 1 A 双验证：cross ReID 2/2 过门与离线默认连接验证（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.13 §10.14）：身份不相交 cross ReID 下零微调 `yolo26x` 框仍使 D `train_dev` HOTA 从 47.61 升至 50.96/51.19（D meanSeq +1.911/+1.836、M mean5 +1.517/+1.434，量化目标域 ReID dev 记忆红利约 5.6 HOTA）；`offline_link` 模块默认连接在 target/cross 双口径全指标正增益（cross D HOTA +0.545 至 51.505），默认插值在 cross 下未过 promote 门（折胜 2/5、MOTA −2.16）故不纳入主冻结；主冻结 `online_only` 与 `full_system_link` 双口径分开标注 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；B3 DanceTrack 冻结候选包准备中，未上传） |
| 2026-12-27 | Track B B3 DanceTrack 冻结候选双 zip 生成与逐字节复现证明（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.14 §10.15）：独立前向管线先在 4 条 `train_dev` 上通过框/ReID/GMC/两口径 txt 全链逐字节一致验证，再在官方 `test_input`（35 序列 0 GT）推理生成 `online_only` 与推荐 `full_system_link`（SHA `3820C724…29FA`）两个根目录平铺 35 成员 zip（格式/10列/CRC/回读全过，未做任何上传） | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；候选包就绪，等待用户单次上传明确同意） |
| 2026-12-27 | Track B 首次官方 test 提交：DanceTrack Submission ID `1194565`（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.15 §10.16）：用户单次明确授权 `full_system_link` 并经手动原生对话框上传，zip SHA `3820C724…29FA` 与上传预注册 `9B8CC36E…` pin 一致，今日额度占用 `1/3`、累计 `1/100`；状态 `Submitted` 排队中，已标记为已消耗 test 评估，严禁取消重传或拿返回分数调参，任何下次上传须重新预注册与用户单独同意 | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；`1194565` 排队待分） |
| 2026-12-27 | Track B S4 SAM2 因果掩码线索在路线 1 输入上的正交预实验启动（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.16 §10.17）：用户明确不用定时查（自看 `1194565`）、要做 S4；执行预注册 SHA `9ADF024B…` 先锁原 S4 job（一字未改）与 §10.7 S4 原门禁，在允许 dev 预计算因果掩码后在 `zs_yolo26x` 缓存上跑固定 7 tag `mask_mix` 预注册消融（额外断言 `maskoff` 与 S3z 逐字节一致） | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；S4 预计算与消融执行中，`1194565` 由用户自看） |
| 2026-12-27 | Track B DanceTrack 首次官方 test 结果归档与 S4 掩码预实验负结果（[协议](docs/mot-trackb-system-sota-protocol.md) 1.1.17 §10.18）：Submission `1194565`（`full_system_link`，zip SHA `3820C724…`）官方评分成功（exitCode 0），**HOTA 54.7 / MOTA 84.3 / IDF1 58.3 / AssA 41.0 / DetA 73.2**，已归档至 `official_submissions/dancetrack_1194565/final_score_record.json`（SHA `9714C190…`）并标记已消耗 test 评估（远低于 SAM2MOT 75.8 已发表线，严禁用其调参）；S4 SAM2 掩码线性混合 0/4 未过预注册门（`selected_tag=null`，`maskoff` 逐字节复现一致、盲测未动），锁定 no_escape | 🚧 开发中（分支 `codex/mot-v2-tracker`，未合入 main；官方 test 首锚点与 S4 负结果均已归档） |

### 11.3 已知问题

| 问题 | 严重程度 | 状态 |
|------|----------|------|
| Windows 开始菜单正常关机/重启会直接终止数小时 GPU 训练与守候链（`exec_command`/后台进程均不跨重启存活）；且 S3 runner 在每域启动前断言 `git dirty == ""` | 中（运维/流程风险，已发生 1 次） | 2026-12-25 17:36:58 事件 1074 关机中断 S3 第 1 轮，已按协议 1.1.9 §10.10 隔离恢复；长链期间禁止关机重启、文档改动须立即本地提交保持 `dirty == ""`，中断后严禁删改 `open('x')` 证据、须走隔离+复用原预注册的恢复脚本 |
| 32GB RAM + 9.5GB 系统托管 pagefile 的 Windows commit 上限（~40.6GB）不足以支撑 `yolo26l` batch=4/workers=6（WDDM 显存与 prefetch=4 队列均计 commit，峰值 ~47.7GB），导致 DataLoader `cv2.imdecode` 低内存崩溃 | 高（已发生 2 次事件 2004） | 已在用户授权下将页面文件固定为 C: 8GB + F: 32GB（内置 NVMe；G/H 为 USB 外接盘不可用），重启后 commit 上限 ~72GB，原 `workers=6` 超参不变（协议 1.1.10 §10.11） |
| DirectML 某些 ONNX 模型可能 fallback CPU | 低 | 取决于 GPU 驱动 |
| `--no-require-clean-git` 与 dirty 判定语义不一致 | 中 | 已修复并合入 main（PR #44 → `d783059`），[Issue #43](https://github.com/EclipticAxis/OminVisionFlowSight/issues/43) 已关闭；开发关闭时 dirty/unknown 记 not_measured，expected_revision 仍强制；正式 clean 默认不变 |
| UHD 64x64 模型在随机噪声上假阳性较多 | 低 | 依赖 tracker 置信度过滤 |
| Rust 扩展未构建时 rust 跟踪后端不可用 | 低 | 默认 python 后端不受影响；构建见 [omintrack 设计文档](docs/rust-tracker-core.md) |
| MediaPipe Hands 对非连续 ROI 切片抛 c_contiguous 错误且误恢复 writeable | 中 | 已修复并合入 main（PR #4 → `b4286d3`，[设计](docs/mediapipe-hands-compatibility.md) 1.1.0） |
| 动画进行中销毁父控件时回调访问已析构 C++ `effect/widget`、延迟 `singleShot` 重启已删动画；测试中途反复析构 `QGuiApplication` 触发原生崩溃 | 高 | 已修复（分支 `codex/mot-v2-tracker`，待合入；`sip.isdeleted` 守卫 + session 级 `_shared_qapp` + 模块内冲刷 `DeferredDelete`，契约见 [qt-animation-lifecycle-safety](docs/qt-animation-lifecycle-safety.md)；全套件最终 2211 通过、2 跳过） |
| `benchmark/mot_v2_protocols.json` 调参标记与已暴露数据纪律不一致（`mot20_train_half_dev` 标 `tuning_allowed=true`、`mot17...half_dev` 描述仍写“唯一允许调参”） | 低 | 未改代码行为；当前一律按设计 0.3.2 §11.4/§12.5 与交接顶部执行“MOT20 / `half_val` / DanceTrack 禁止回头调参”，后续协议文件升版本时收紧标记并补校验测试 |
| 沙箱 `ScaleDampedKalman` 默认（`scale_q_unit_fix=False`）的 `Q[2:4]` 使用像素尺度 `std_pos` 而非无量纲 log 尺寸标准差，导致尺寸增益饱和、尺度速度学不出 | 中（仅原型沙箱） | **仅影响 `benchmark/mot_v2_proto/`**（`ai/`、`rust/`、`visioncore/` 均无引用）；为 100% 复现历史冻结结果故意保留默认关闭，已加显式 `scale_q_unit_fix` 修正开关并在设计 0.4.0 §13 量化证明；未来产品 P3 clean-room 实现必须使用正确量纲，禁止把 legacy 量纲 bug 移植进产品 |
| 沙箱 legacy `strict_new_removal=False` 分支对未成熟轨不做 `track_buffer` 过期清理（`state` 保持 `new`、无限期滞留并参与 `tai_active_only=False` 的 TAI 池） | 低（仅原型沙箱，默认 `strict_new_removal=True` 不触发） | 属 legacy 逐位复现行为，不直接改默认；已在专项协议 1.3.0 §8 与 1.4.0 §9 用双 dev 证实其跨帧苏醒抢配推升 IDSW（M 805→906 等）。本轮新增默认 `"inherit"` 的 `confirm_mode="windowed"`（有界窗口/连续 miss 上限）虽消除了滞留本身，但双 dev 晋升 0/12 未过门，故保持 legacy 默认不变 |
| CodaBench MOT17（`10049`）与 MOT20（`10050`）参赛注册 `registration_auto_approve=False`，需组织者人工审核且禁止服务器调参/多设置对比上传 | 中（外部行政流程依赖） | 截至 1.1.2 用户已确认 MOT17/MOT20 均为**已申请待审核**（DanceTrack `14885` 已通过审核）；无 starting kit（`starting_kit=None`）无需下载；本地训练与开发照常并行，MOT17/MOT20 审核通过前不上传，任何竞赛上传均须用户逐次单独同意且 MOT20 上传前先核 `我的投稿` 入口可用 |
| CodaBench 三个 MOT 竞赛 `starting_kit=None`（页面无 starting kit 下载按钮）且 MOT20 页头中文 UI 显示“当前活跃阶段：无”（API 却为 `Current`） | 低（认知/流程核验项） | 已核实无 starting kit 属正常；规范在 `参与`/`术语` 标签页；真实 zip 文件清单优先用用户已登录浏览器在 `结果` 页下载公开提交对比或参考 TrackTrack `gen_test_file.py`；MOT20 上传前在 `我的投稿` 确认入口可用 |
| CodaBench DanceTrack 公开页榜首（`90.50` HOTA，`AssA 90.0`）显著高于已发表学术 SOTA（AAAI 2026 SAM2MOT `75.8` HOTA / `AssA 72.2`、CVPR 2025 MOTIP `73.7`） | 中（对标口径风险） | 严格区分“已发表 SOTA 线”与“公开页异常高分线”；DanceTrack 以超越已发表最高纪录为目标，严禁为追 90.50 触碰 test GT 或服务器调参；MOT17/MOT20 为主冲榜战场 |

---

## 12. 技术债务

### 12.1 代码层面

| 问题 | 位置 | 影响 | 建议 |
|------|------|------|------|
| **`Detection` 双重形式** | 全局 | Detection 是 dataclass 但系统中同时使用 dict 形式（to_dict()），造成类型不统一 | 统一使用 Detection 对象，仅在序列化边界转换 |
| **`InferWorker` 过大** | `ai/inference.py` ~2500 行 | 单类承担推理/跟踪/手势/矩形/健康监控全部职责；帧处理与后处理已提取，Pipeline runtime 已按 slot 收口 | 继续拆分为调度器 + 独立管线（detection_pipeline, tracking_pipeline, attribute_pipeline） |
| **魔法字符串** | 各处 | 滤波器类型识别用字符串比较（如 `"manifold_ukf"`） | 引入 FilterType 枚举 |
| **DirectML/CPU provider 切换硬编码** | `ai/inference.py` | 多后端 provider 选择逻辑散落 | 引入 BackendFactory |
| **重复的 `_debug_report()`** | `gui/camera_cell.py`, `ai/inference.py` | 两个独立副本 | 抽取到公共工具模块 |
| **GUI 和逻辑未完全分离** | `gui/main_window.py` | 信号槽连接与业务逻辑混合 | 引入 ViewModel/Controller 层 |

### 12.2 测试层面

| 问题 | 说明 |
|------|------|
| **真实多路、长稳与正式发布证据仍缺失** | 单摄像头 A2 已完成 required label/bbox/stable track/Target/Cell 双模式验收（[生产验收](docs/visioncore-production-acceptance.md)）；A3 多路因当前只有一块摄像头未签收，A4 长时 soak 未签收。main `4654928` 的 60 帧严格复测未过；C1/C3 修复后 dirty 开发复测的全部非 provenance 检查通过，但清洁功能提交 `4a7967b` 的严格 600 帧复测仍有 2/5 次 FPS/p95 失败，严格性能未签收。全套件 2137 项通过、2 项跳过（2026-12-09）。 |
| **性能测量仍有顺序与抖动边界** | gate 已自动化并接入 CI，支持重复 A/B、中位数汇总、单次完整检查、可选绝对 FPS 下限和 PR 头 provenance；小样本/平台抖动仍需关注，CI 冒烟预算与预发布严格预算分离，重复运行交替首发并采用更长样本降低顺序与短跑噪声。 |

### 12.3 文档层面

| 问题 | 说明 |
|------|------|
| 设计文档分散在 `docs/` + 根目录多个 markdown | 可整合为统一的设计文档索引 |
| 部分文档已过时（如 `架构梳理报告.md` 日期为 2026-07-08） | 本白皮书为最终权威版本 |

---

## 13. 风险分析

### 13.1 当前优点

- **模块化良好**：采集、推理、跟踪、GUI 各层职责清晰，依赖方向单向
- **解耦合理**：通过信号槽实现采集→推理→显示的解耦，线程安全
- **易扩展**：新增模型后端只需实现 `predict(frame, conf) → list[Detection]` 接口
- **自适应强**：_FilterAdaptor + _HealthMonitor 双重自动恢复
- **参数保守化**：性能恢复后默认参数稳定可靠
- **纯 NumPy**：不依赖外部滤波库，零额外依赖引入
- **丰富的 GUI**：专业暗色主题 + 动画系统 + 骨架屏

### 13.2 当前风险

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|----------|
| **InferWorker 单点故障** | 中 | 推理线程崩溃 → 全部摄像头无检测结果 | 已缓解并合入 main（PR #4 → `b4286d3`，单槽位单帧异常防火带，见 [inferworker-resilience](docs/inferworker-resilience.md)）；线程级自动重启仍未做 |
| **PyAV DirectShow 稳定性** | 低 | 特定摄像头驱动可能导致采集中断 | `camera/enumerator.py` 三级枚举 + 拉流验证 |
| **ONNX 模型兼容性** | 中 | 非标准 ONNX 模型（如 PINTO0309 后处理）可能在新版 ORT 上行为变化 | 锁定 onnxruntime-directml 版本 |
| **无 GPU 时的性能** | 中 | CPU 下多路全功能推理可能低于实时 | 跳帧机制、UHD 64x64 轻量模型、功能开关 |
| **配置漂移** | 低 | QSettings 累积陈旧配置 | QSettings 本身稳定，键命名规范 |

### 13.3 单点故障点

| 组件 | 故障影响 | 严重程度 |
|------|----------|----------|
| InferWorker 线程 | 全部槽位无 AI 检测结果 | 高（已缓解并入 main：PR #4 → `b4286d3`；见 docs/inferworker-resilience.md） |
| MainWindow | 整个应用崩溃 | 高 |
| 单个 SingleCameraWorker | 对应槽位无画面 | 低（不影响其他槽位） |

---

## 14. 未来规划

### 14.1 短期（1-2 周）

1. **补充测试**：为 DetectionTracker、UKF 族、RectangleDetector 补充单元测试
2. **代码清理**：消除重复的 `_debug_report()`、统一 Detection dict/object 使用
3. **引入 FilterType 枚举**：消除魔法字符串

### 14.2 中期（1-2 月）

1. **InferWorker 拆分**：将 ~2500 行的单类继续拆分为独立管线模块
   - `DetectionPipeline`（去噪 + 推理 + 后处理）
   - `TrackingPipeline`（跟踪 + 重检测 + 外观）
   - `AttributePipeline`（手势 + 矩形 + 头部属性）
2. **健康监控增强**：增加推理线程自动重启机制
3. **模型热加载**：不重启推理线程即可切换模型
4. **性能基准测试**：建立自动化性能回归测试套件
5. **GPU 优先级调度**：DirectML provider 共享策略优化

### 14.3 长期（3-6 月）

1. **Web 远程监控**：新增 Flask/FastAPI 服务端，支持浏览器远程查看
2. **录像回放分析**：对已录制的 MP4 进行离线 AI 分析
3. **多人脸识别**：集成人脸检测 + 识别模型（如 ArcFace）
4. **事件报警系统**：自定义规则（如"区域入侵"、"人员倒地"）触发通知
5. **分布式部署**：多台 PC 的摄像头统一接入到中心管理端
6. **跨平台支持**：探索 Linux/macOS 兼容（需替换 DirectShow 为 V4L2/AVFoundation）

---

## 15. 开发建议

### 15.1 新模型接入指南

添加一个新的 AI 模型后端只需 3 步：

1. **实现后端类**（在 `ai/` 下新建文件）：

```python
class MyNewBackend:
    def __init__(self, model_path, ...):
        # 加载模型
        pass

    def predict(self, frame: np.ndarray, conf: float) -> list[Detection]:
        # 推理 → 返回 Detection 列表
        pass
```

2. **注册到 InferWorker**（在 `ai/inference.py` 中添加识别函数）：

```python
def _is_mynew_model(path: str) -> bool:
    return "mynew" in path.lower()

# 在 _initialize_backend() 中添加分支
if _is_mynew_model(path):
    return MyNewBackend(path)
```

3. **更新模型自动发现**（无需修改，models/ 目录扫描自动包含）

### 15.2 新功能接入指南

添加新的分析功能（类比头部属性分类的接入方式）：

1. 实现功能模块类
2. 在 `InferWorker` 中添加 `_attach_xxx()` 方法
3. 在 `SettingsDialog` 中添加配置控件
4. 在 `CameraCell` 中添加标签绘制
5. 在 `MainWindow._apply_ai_settings()` 中添加配置下发

### 15.3 编码规范

- 坐标统一归一化 `[0, 1]`，不混用像素坐标
- 检测结果统一使用 `Detection` dataclass 或 `to_dict()` 序列化
- 配置持久化使用 `QSettings(org=VisionBata, app=VisionDataPlatform)`
- 推理线程参数设置走 `InferWorker.set_*()` 方法
- 卡尔曼滤波保持纯 NumPy 实现，不引入外部滤波库

### 15.4 调试技巧

- `error.log`：所有未捕获异常自动记录（含时间戳 + traceback）
- 推理线程日志：`logging.getLogger("ai.inference")`
- 跟踪器日志：`logging.getLogger("ai.tracker")`
- CameraCell 调试报告：每 300 帧输出一次重绘统计

---

## 16. Agent 接入指南

### 16.1 关键文件索引

| 文件 | 必读 | 说明 |
|------|------|------|
| `main.py` | ✅ | 入口与启动流程 |
| `ai/inference.py` | ✅ | **核心**：InferWorker 推理线程 |
| `visioncore/target_manager/manager.py` | 推荐 | 目标生命周期协调、EventBus 事件、跨 source 复合键与全 slot 周期清理（[source](docs/target-track-source.md) / [tick](docs/targetmanager-tick.md) 契约） |
| `visioncore/core/track.py` + `visioncore/core/target.py` | 推荐 | Track/Target 数据模型与 `source` 命名空间字段 |
| `visioncore/protocol/publisher/state_publisher.py` | 推荐 | Event→TargetState 桥接；解析默认与带 source 的 Target ID（[契约](docs/state-publisher.md) B6.1） |
| `visioncore/source/file_source.py` | 推荐 | NPZ/视频 FileFrameSource：RGB、monotonic、会话 frame_id、EOF/loop/资源生命周期（[契约](docs/file-frame-source.md)） |
| `visioncore/pipeline/stages/capture_stage.py` | 推荐 | FrameSource→PipelineContext 捕获阶段，CoreFrame 与 EOF metadata（[契约](docs/capture-stage.md)） |
| `docs/visioncore-cutover-readiness.md` | 推荐 | VisionCore 可逆灰度、generation 防迟到覆盖、性能 A/B、有界 soak 与真实硬件接管验收契约 |
| `docs/visioncore-production-acceptance.md` | 推荐 | 下一阶段真实语义、多路并发、内存趋势与自动发布门槛验收契约 |
| `docs/visioncore-performance-regression.md` | 推荐 | 编排性能回归调查、Stage/Worker 分阶段耗时与重复中位数验收契约 |
| `visioncore/pipeline/policy.py` | 按需 | Pipeline 灰度阈值轻量单一常量，Worker 与设置 UI 共享，无 Qt/模型依赖 |
| `tests/test_core_frame_replay_integration.py` | 推荐 | CaptureStage→submit_core_frame 的源 frame_id/timestamp/source_id 精确传播与双模式回放对拍 |
| `tests/test_file_source_replay_integration.py` | 推荐 | 文件驱动的双 slot、跳帧、Legacy/Pipeline 与断流回放对拍 |
| `ai/tracker.py` | ✅ | **核心**：DetectionTracker + UKF 族（Python 参考实现） |
| `ai/tracker_backend.py` | ✅ | **核心**：Rust/Python 双后端适配层 |
| `rust/omintrack/src/tracker.rs` | ✅ | **核心**：Rust 跟踪核心（等价契约见 [rust-tracker-core](docs/rust-tracker-core.md)） |
| `docs/mot-v2-tracker-design.md` | 推荐 | MotCore-V2 重构计划、缓存/评测/原型字段契约（含 0.6.0 关联结构开关契约表 §3.4.1 与 §14 B-算法实测）与官方强基线实测审计（开发中） |
| `docs/dancetrack-train-dev-blind-protocol.md` | **必读（涉及新 dev/盲测前）** | DanceTrack `train` 20 dev / 20 `blind_reserved` 隔离切分、盲测 GT 密封与缓存预封存哈希证据链、首轮 dev 面板及第 2–5 轮双 dev 预注册（2⁴ 因子、低分外观融合、选项 A 结构开关、B-算法结构重构，全部未过门）与 CodaBench `14885` 官方渠道口径契约（**1.4.0**） |
| `docs/mot-trackb-system-sota-protocol.md` | **必读（赛道 B / 官方冲榜前）** | 系统级冲榜路线契约：三层架构、官方渠道、两档目标水位、train GT 固定 `last.pt` 规则、`blind_reserved` 全封存、Q4 下载审批与逐次授权上传契约；§8–§10 记录方案甲下载物化、S1 沙箱、S2 两域训练与跨域消融 0/4（含同域身份记忆通胀警示）、R3 校准 0/8（7/8 擦边）与 R 系列停止线、S3 零验证训练与打包器、S4 `mask_mix` 接入与 S3/S4 一键执行脚本（**1.1.7**） |
| `docs/mot-v2-tracker-handoff.md` | **必读（新会话接手先读顶部）** | MotCore-V2 会话交接快照；**最顶部 1.1.2 执行进展块**记录方案甲下载/物化、S1 沙箱与 S2–S4 最新避坑要点（优先于下方历史时点状态），其下**第八次交接**为赛道 B 自包含总快照（最终目标、授权红线、`blind_reserved` 连图像封存、官方渠道与无 starting kit 真相） |
| `benchmark/mot_v2_types.py` | 按需 | MotCore-V2 共享类型契约（纯 stdlib+numpy：DetFrame/SeqMeta/SequenceInput 与 GMC 方向） |
| `benchmark/mot_v2_cache.py` | 按需 | 检测/OSNet/P3/GMC 缓存原子写入与校验加载（顶层无 torch/cv2，供外部隔离环境复用） |
| `benchmark/mot_v2_eval.py` | 按需 | 连续因果序列评测、half-split GT 物化、TrackEval COMBINED 汇总（不修改原始 GT） |
| `benchmark/mot_v2_features.py` | 按需 | YOLO P3 原生描述子（hook 共享一次前向）、批处理 OSNet 提取器与稀疏光流 GMC 计算 |
| `benchmark/build_mot_v2_caches.py` | 按需 | 可断点续跑的私有低分/官方公开双检测缓存构建 CLI（动态批 OSNet 转换内置） |
| `benchmark/run_mot_v2_ablation.py` | 按需 | 多进程并行参数消融与外部基线结果合并 TrackEval 排行（限制 BLAS 单线程防争抢） |
| `benchmark/run_mot_v2_official_grid.py` | 按需 | 外部官方基线全局参数网格运行器（ThreadPool+subprocess 隔离、精确 resume、reuse 全序列输出统一重评、主进程 TrackEval 与 Pareto 前沿） |
| `benchmark/run_mot_v2_official_baselines.py` | 按需 | 一键官方基线面板；`default_jobs` 的 TrackTrack 参数显式声明 `dataset`（与 `data_path` 一致），外部 runner `run_external_more.py` 按 `dataset`→legacy `data_path`→`seq_name_default` 解耦官方数据集分支（`track.py:92` Dance 速度清零与 `run.py:72` aspect 过滤），测试见 `tests/test_mot_v2_external_runner_semantics.py` |
| `benchmark/mot_v2_proto/consensus_tracker.py` | 按需 | 共识关联原型 `ConsensusMotTracker` / `ConsensusMotConfig`（`consensus_peel`/`hungarian`、多原型外观库、TAI；`low_app_fusion_mode` 默认 `"inherit"`，`min_only`/`gated_min` 已证伪仅留对照；0.6.0 新增 `mature_pool_mode`/`confirm_mode`/`tentative_low_match` 结构开关，默认 `"inherit"`/`False` 逐位等价，B-算法双 dev 0/12 未过门仅作对照） |
| `tests/test_mot_v2_struct_isolation.py` | 按需 | `consensus_tracker.py` 结构开关契约测试（10 项纯合成：`np.array_equal` 默认逐位、Active/Lost 分池与防抢配反例、`windowed` 双上限边界、T1/T2 新生补配、override 公式与守护、12 格非退化、`assert_import_clean`） |
| `benchmark/mot_v2_proto/system_tracker.py` | 按需 | Track B 自研在线核心 `SystemMotTracker` / `SystemMotConfig`（纯 numpy/scipy；慢 EMA 无年龄衰减外观、`no_app_on_low` 默认 False、`extra_dets` 候选池接口、秒级 `buffer_seconds` 与 `max_output_misses` 可见性门；测试 `tests/test_mot_v2_system_tracker.py`） |
| `benchmark/mot_v2_proto/offline_link.py` | 按需 | Track B 离线后处理（纯 numpy/scipy）：`link_tracklets`（前向时间有向无环、全局一对一匹配、中点外推 + ReID 亲和）与 `interpolate_gaps` 断档线性插值；测试 `tests/test_mot_v2_offline_link.py` |
| `benchmark/mot_v2_reid.py` | 按需 | Track B clean-room ReID 训练与缓存重嵌入（顶层无 torch/cv2 延迟 import；固定轮次只写 `last.pt` 禁 `best.pt`、身份命名空间隔离、`class==1 & conf>0` 过滤、重嵌入到新目录且框/GMC 逐元素不变并保留源 meta 键；整数文件主干查帧支持 6/8 位命名与 `np.fromfile`+`imdecode` Unicode 路径解码；`io_workers` 默认 1 不变、`>1` 有序并发纯解码裁剪与默认逐位等价；测试 `tests/test_mot_v2_reid.py` 6 项） |
| `benchmark/mot_v2_det_train.py` | 按需 | Track B 零验证固定轮次检测器训练与 YOLO 行人标签构建（`FixedLastEpochDetectionTrainer` 使 `val=False` 下也零验证指标、`best.pt` 与 `last.pt` 字节相等可证、只取 `last.pt`；标签 `class==1 & conf>0`、整数主干查帧支持 6/8 位、硬链接图像与 label stem 对齐、禁用 blind/val/test 路径；测试 `tests/test_mot_v2_det_train.py`） |
| `benchmark/mot_v2_proto/mask_cues.py` | 按需 | Track B S4 纯 numpy 因果掩码线索数学（IoU 矩阵、Hungarian 掩码框与轨道一对一匹配、`mask_mix` 凸组合几何代价回退 KF；默认零副作用 import；测试 `tests/test_mot_v2_mask_cues.py`） |
| `benchmark/mot_v2_dual_pool.py` | 按需 | Track B 双 NMS 池差集 `extra_dets` `DetFrame` 构建（按 `dedup_iou_thr` 去重并同步切片 `feat_reid`）与 `run_tracker_with_cues`（无通道直接委托 `run_tracker_sequence`，有通道传 `extra_dets`/`mask_cues`；测试 `tests/test_mot_v2_dual_pool.py`） |
| `benchmark/mot_v2_submission_pack.py` | 按需 | Track B 官方提交 zip 打包器（10 列格式与 `write_mot_results` 逐字节一致、显式过滤计数、固定 zip 元数据确定性 SHA、排他创建、CRC/字节/格式回读自检；`prepare_upload_candidate_pack` 要求参考公开提交 zip 哈希与 dummy 规则核验标记且永不执行上传；测试 `tests/test_mot_v2_submission_pack.py`） |
| `benchmark/mot_v2_proto/kalman.py` | 按需 | 原型沙箱 `ScaleDampedKalman`（8 维 `[cx,cy,log w,log h,vx,vy,vlogw,vlogh]`）；4 个尺度动力学开关默认全关且逐位复现 legacy（含 legacy `Q[2:4]` 量纲 bug 复现契约），契约与 `half_dev` 消融结论见设计 0.4.0 §3.4.1、§13，测试 `tests/test_mot_v2_scale_dynamics.py` |
| `gui/animations.py` | 按需 | 动画辅助与 `sip.isdeleted` 生命周期守卫（回调/延迟启动安全契约见 [qt-animation-lifecycle-safety](docs/qt-animation-lifecycle-safety.md)） |
| `gui/squircle.py` + `gui/theme.py` | 推荐 | squircle 圆角基础设施与资产清单 |
| `tools/gen_squircle_assets.py` | 按需 | squircle 资产再生成 |
| `tools/check_markdown_fences.py` | 按需 | Markdown 围栏配对检查（pytest 守护与 CI markdown-fences 同源，契约见 [markdown-fence-check](docs/markdown-fence-check.md)） |
| `ai/detection.py` | ✅ | **核心**：Detection/Keypoint 数据模型 |
| `ai/model_task.py` | ✅ | ModelTask 枚举 |
| `ai/depth_worker.py` | 按需 | 深度视频工作线程（懒加载 yolo26s-depth，契约见 [depth-video](docs/depth-video.md) §3） |
| `gui/main_window.py` | ✅ | 主窗口 + 信号槽调度 |
| `gui/camera_cell.py` | 推荐 | 画面显示 + 叠加绘制 |
| `tests/test_inferworker_real_frame_integration.py` | 推荐 | 真实图像内容的 Legacy/Pipeline run 级对拍、Qt 信号与最终检测单写证明 |
| `gui/settings_dialog.py` | 推荐 | 配置对话框 + QSettings 键 |
| `camera/capture.py` | 按需 | 摄像头采集 |
| `camera/recorder.py` | 按需 | 录像功能 |

### 16.2 快速理解路径

如果要让 AI Agent 快速理解项目，建议按以下顺序阅读：

1. 本白皮书（PROJECT_BIBLE.md）
2. `ai/detection.py`（理解核心数据类型）
3. `ai/tracker.py` 前 80 行 + [omintrack 设计文档](docs/rust-tracker-core.md)（理解 UKF 基类、跟踪接口与双后端契约）
4. `ai/inference.py` 的 `run()` 方法（理解推理管线）
5. `gui/main_window.py` 的 `_on_camera_selected()` 方法（理解信号槽链路）

### 16.3 常见任务切入点

| 任务 | 切入文件 | 重点关注 |
|------|----------|----------|
| 添加新检测模型 | `ai/inference.py::_initialize_backend` + `_run_inference` | 模仿 `_is_uhd_model` 模式 |
| 添加文件采集源 | `visioncore/source/file_source.py` + `visioncore/source/base.py` | 保持 FrameSource 五方法、RGB 与 monotonic 时间戳；用小型 NPZ 做无硬件回放测试 |
| 接通采集源到 Pipeline | `visioncore/pipeline/stages/capture_stage.py` + `ai/inference.py::submit_core_frame` | submitted_ts 统一为到达 monotonic，负责 last_seen/throttle/latency；source_ts 仅作元数据；裸数组入口不得新增 source_id 键 |
| 修改跟踪算法 | `rust/omintrack/src/tracker.rs` + `ai/tracker.py`（**两侧同步**） | 契约见 [rust-tracker-core](docs/rust-tracker-core.md) §3；改完跑等价性对拍，行为变更用 `--update-golden` 再生成快照 |
| 切换跟踪后端 | `ai/tracker_backend.py` + `DetectionTracker(backend=...)` | 默认 python；`OMINTRACK_BACKEND=rust` 全局切换 |
| 调整 GUI 布局 | `gui/main_window.py::_build_control_panel` | QVBoxLayout 结构；圆角为 squircle 贴图体系 |
| 修改控件圆角/颜色 | `gui/theme.py::SQUIRCLE_ASSETS` → 重跑 `tools/gen_squircle_assets.py` | 单一事实源，禁止手改 PNG；见 [squircle 设计](docs/squircle-capsule-widgets.md) |
| 修改检测框绘制 | `gui/camera_cell.py::_rebuild_overlay_cache` | QPainter 绘制逻辑；叠加 chip 走矢量 squircle 路径 |
| 调整配置项 | `gui/settings_dialog.py::__init__` | QSettings 键 + 控件创建 |
| 添加手势 | `ai/gesture_recognizer.py::detect` | 17 点关键点的几何规则 |
| 调整深度视频 | `ai/depth_worker.py` + `gui/main_window.py` 深度开关槽 | 暂停提交保留 tracker、真实 Qt 单连接、错误回退；契约见 [depth-video](docs/depth-video.md) §3–§4 |

### 16.4 关键设计决策

| 决策 | 原因 | 不应轻易更改 |
|------|------|-------------|
| 1 个共享推理线程 | 避免 GPU 资源争抢和多模型实例内存爆炸 | ✅ |
| 跟踪双实现（Python 参考 + Rust 性能） | 默认 auto（omintrack 可用即 Rust），Python 保留参考实现与无构建回退；等价性测试锁定行为 | ✅（禁止只改一侧，见 [契约](docs/rust-tracker-core.md) §3.3 与 [默认行为](docs/default-backends.md)） |
| 预测输出与内部轨迹生命周期分离 | `max_output_misses` 只控制可见性，`max_misses` 只控制内部过期；避免 stride 放大幽灵预测，同时保留重关联原 ID | ✅（禁止用提前删除轨迹代替输出门控，见 [设计](docs/prediction-output-gating.md)） |
| squircle 资产单一定义源（theme.SQUIRCLE_ASSETS + 生成器） | 样式一致性机器可查（契约测试三方比对） | ✅ |
| 归一化坐标 | 分辨率无关，跨摄像头一致 | ✅ |
| 运行时帧统一 RGB | 采集、GUI、矩形检测与外观特征保持一致；仅 Ultralytics 等 BGR 模型边界显式转换 | ✅（新增后端必须锁定输入色彩契约，见 [设计](docs/obb-onnx-backend.md) §2.5） |
| 文件回放与实时采集共用 Frame 契约 | FileFrameSource 统一 RGB、monotonic 时间戳和会话内递增 frame_id；录制时间不得进入 last_seen，EOF 不得伪装成设备异常 | ✅（见 [契约](docs/file-frame-source.md)） |
| 源时间与生命周期/调度分离 | CoreFrame.timestamp/frame_id 仅作元数据；TargetManager.last_seen、stride 与 latency 统一使用 Worker submitted_ts 和自增序号，禁止源时间/源编号控制生命周期 | ✅（录制时间不得进入 last_seen，见 [契约](docs/capture-stage.md) 1.2.0） |
| QSettings 持久化 | 跨会话配置记忆 | ✅ |
| 信号槽解耦 | 线程安全，独立生命周期 | ✅ |
| Pipeline 共享后处理位于 Target/Event 前 | TargetManager 与 `detection_ready` 共享最终检测的带 track_id 子集；矩形轨进入 TargetManager，手部手势无 track_id 仅 GUI 输出；每帧单写 | ✅（见 [契约](docs/inferworker-pipeline-parity.md) 0.5.1） |
| Target 跨来源身份键 | 使用 `(slot_id, source, track_id)`，不同跟踪子系统的同数值 ID 不覆盖，消失来源可独立 LOST/REMOVED | ✅（禁止仅靠 ID 偏移，见 [契约](docs/target-track-source.md)） |
| TargetManager 帧清扫与周期清扫分离 | `update_targets` 用 submitted_ts 清扫活跃帧 slot；InferWorker.run 每秒以 monotonic 处理时刻清扫无 pending 且无近期成功活动的断流 slot，避免高延迟回拨/抖动；异常隔离并限频 | ✅（见 [契约](docs/targetmanager-tick.md) 1.2.0） |
| Target ID 生成与协议解析一致 | 默认 `S{slot}-T{NNNN}` 不变；无状态非默认 source 为 `S{slot}-{source}-T{NNNN}`，StatePublisher 同步支持两种格式 | ✅（见 [source](docs/target-track-source.md) 与 [StatePublisher](docs/state-publisher.md)） |
| Detection dict 兼容层 | 旧模块（手势/矩形/头部属性）仍使用 dict | 可逐步迁移为 Detection 对象 |

### 16.5 模型文件命名约定

| 命名模式 | 识别为 | 后端 |
|----------|--------|------|
| `*yolov8*` | YOLOv8 检测/姿态（默认回退项） | OnnxYoloBackend 或 ultralytics |
| `*yolo26*` / `*yolov10*` | YOLO26（自动推断任务类型；yolo26s 为默认检测器） | Yolo26Backend |
| `*obb*` | OBB 旋转框任务 | Yolo26Backend (OBB) |
| `*pose*` | 姿态估计任务 | OnnxYoloBackend/Yolo26Backend (POSE) |
| `*uhd*` / `*ultratinyod*` | UHD 人体检测 | UhdBackend |
| `*chc*` | 头部属性分类 | HeadClassificationBackend |

## 17. 文档沉淀规范（PR 契约）

> 任何**内容向 PR**（功能、行为变更、缺陷修复）都必须把其**隐性契约显性化**：按本节规范将设计意图、行为约定、维护要点沉淀进仓库文档体系，使其对人与 AI Agent 机器可读。

### 17.1 适用范围

| 类型 | 例子 | 是否要求沉淀 |
|------|------|--------------|
| 内容向 | 新功能、行为/语义变更、缺陷修复、契约调整 | ✅ 必须 |
| 非内容向 | 纯格式化、注释/文档 typo、无行为变化的机械重命名、依赖补丁升级 | 可豁免（PR 描述中注明即可） |

### 17.2 沉淀物清单

内容向 PR 必须至少包含：

1. **设计文档**：`docs/<topic>.md`（新主题）或更新既有文档；
2. **PROJECT_BIBLE.md 同步**：§11.2 特性表加行；如改变架构决策/切入点/文件索引，同步 §16；如引入新已知问题/技术债，同步 §11.3 / §12；
3. **README.md 同步**：仅当改变面向用户的门面信息（特性清单、快速开始、文档索引）。

### 17.3 文档格式契约

- 头部引用块：**版本**（版本号 + 日期）、**范围**（触及的文件/模块）、**状态**（合并位置 + 测试状态）；
- **状态头回改义务**：起草时可写“待合并”，合并后必须把**状态**改为“已合入 main（PR #N → 短 sha）”，不得遗留“待合并”；
- 正文顺序：目标与背景（为什么）→ 架构（是什么）→ **契约**（隐性规则显性化：数值/行为/修改契约）→ 维护指南（怎么改）；
- 命名约定：设计 `<topic>.md`、计划 `<topic>-plan.md`、审计 `<topic>-audit(-report).md`、报告 `<topic>-report.md`、流水线阶段 `<stage>-stage.md`；
- 语言：中文为主，术语保留英文原词。

### 17.4 特殊域的额外契约

| 域 | 额外要求 | 索引 |
|----|----------|------|
| 跟踪器 | Python/Rust 两侧同步 + 等价性对拍 + golden 再生成 | [rust-tracker-core](docs/rust-tracker-core.md) §3.3 |
| 控件样式 | 只改 `SQUIRCLE_ASSETS` + 重跑生成器，禁手改 PNG | [squircle-capsule-widgets](docs/squircle-capsule-widgets.md) §3 |

### 17.5 机器保障

- PR 模板（`.github/PULL_REQUEST_TEMPLATE.md`）内置本清单，开 PR 即见；
- CI 检查 `pr-docs-check`（`.github/workflows/pr-docs-check.yml`）：内容向 PR 未触碰 `docs/` / `PROJECT_BIBLE.md` / `README.md` 且未声明豁免（`[docs-skip]`）时，自动评论并将检查置为失败。

---

> **本文档为 VisionBata 项目的权威技术白皮书。所有新开发者、AI Agent 和维护者应首先阅读本文档以理解项目全貌。**
>
> 文档维护者：项目架构师（通过 WorkBuddy 自动生成）  
> 生成日期：2026-07-10

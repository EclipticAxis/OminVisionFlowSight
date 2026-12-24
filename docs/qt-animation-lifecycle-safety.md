# Qt 动画回调生命周期防护与 PyQt 测试隔离

> **版本**：1.0.0（2026-12-24）
> **范围**：`gui/animations.py`、`tests/conftest.py`、`tests/test_squircle.py`、`tests/test_sidebar_options_animation.py`
> **状态**：开发分支验证通过（分支 `codex/mot-v2-tracker`，未合入 main；`pytest tests/` 最终实测 `2211 passed, 2 skipped`，EXIT=0）

## 1. 目标与背景

MotCore-V2 沙箱新增 4 个纯 Python 测试文件（`tests/test_mot_v2_*.py`）后，全套件 `pytest tests/` 曾 3 次在约 68%～70% 处以 Windows 原生访问冲突 `0xC0000005`（进程退出码 `-1073741819`）中止；排除这 4 个文件后原套件恢复 `2137 passed, 2 skipped`。暂停交接文档据此推测是“Python 循环 GC 触发时机改变，在 `test_squircle` fixture teardown 回收前序对象”。

本轮用受控复现（固定顺序组合 + `gc.disable()` 反证 + faulthandler 栈）查明：**该猜测不成立，根因不是 GC，也与 MotCore-V2 逻辑无关（新测试模块不创建任何 Qt 对象）**。实际是两类独立的 PyQt6/Qt 原生生命周期缺陷叠加暴露：

1. **模块级 Qt 应用在中途析构**：`tests/test_squircle.py` 是全仓唯一不查 `.instance()`、直接 `QGuiApplication([])` 且模块结束销毁的 fixture。`test_mot_v2_bench_infra.py` 在进程内 `import trackeval`（连带 scipy/OpenBLAS 等约 663 个原生模块加载与堆分配）后，模块级 `QGuiApplication` 在测试会话中途析构（offscreen 图像插件清理路径），稳定触发 `0xC0000005`。实验证据：
   - `gc.disable()` 后仍按相同顺序复现崩溃 → 排除循环 GC；
   - 排除 `test_mot_v2_features.py`（torch/DirectML/onnxruntime 所在文件）仍崩 → 排除 GPU/ONNX DLL；
   - `bench_infra + squircle` 单独组合即可复现（退出码 `-1073741819`）；
   - 临时副本将 `qapp` 改为常驻后，原崩溃组合通过；但**仅**让 `squircle` 的 `QGuiApplication` 常驻而不让会话共享一个 `QApplication`，会阻碍后续 `QWidget` 模块拿到完整 `QApplication`。
2. **动画回调在底层 C++ 对象析构后访问悬垂指针**：保留单一 `QApplication` 常驻后，原崩溃点消失，但全套件在 88% 处（`test_visioncore_cutover_benchmark.py` 的嵌套 `QEventLoop`）再次触发访问冲突，faulthandler 栈顶为 `gui/animations.py` 的 `_cleanup`。根因链：
   - `AnimationHelper.fade_in` / `fade_slide_in` / `pulse_opacity` / `fade_swap_label` 的 `_cleanup` 闭包捕获 `effect` 与 `widget` Python 包装器，信号触发时无条件调用 `effect.setOpacity(1.0)`、`widget.setGraphicsEffect(None)`；
   - `test_sidebar_options_animation.py` 的 `window` fixture teardown 只调用 `win.close(); win.deleteLater()` 而不冲刷 `DeferredDelete`，使待销毁 `MainWindow` 与其子动画/定时器延迟到后续无关测试的事件循环中析构；
   - `staggered_fade_in` / `staggered_slide_in` 使用 `QTimer.singleShot(delay, anim.start)`，窗口在延迟间隔内销毁后，定时器到期仍会对已析构的 `anim`/`effect` 调用 `start()`，随后触发 `finished` → `_cleanup`；
   - 在 PyQt6 中，信号槽内抛出的未捕获 Python `RuntimeError`（如“wrapped C/C++ object has been deleted”）会被绑定层转为 `qFatal` 快速失败（实测探针退出码 `-1073740791` / `0xC0000409`），而在 C++ 析构中途直接解引用已析构成员则表现为 `0xC0000005` 访问冲突。**该问题在真实应用中“动画未结束用户关窗”时同样可能发生，属于生产级生命周期缺陷。**

## 2. 架构（是什么）

采用与 `pytest-qt` 一致的“会话级单 `QApplication`”隔离模型，并在 `gui/animations.py` 统一提供基于 `PyQt6.sip.isdeleted` 的 C++ 存活守卫：

```text
tests/conftest.py: _shared_qapp (session fixture, 持有全局强引用到解释器退出)
        │  创建一次完整 QApplication（已有 .instance() 则复用）
        ├──► tests/test_sidebar_options_animation.py::qapp (module fixture 委托)
        │        └── window teardown: close → deleteLater → sendPostedEvents(DeferredDelete) → processEvents
        ├──► tests/test_squircle.py::qapp (module fixture 委托，返回共享 QApplication)
        └──► 后续 Qt 测试模块通过 QApplication.instance() 复用同一实例

gui/animations.py: _qt_alive(obj) = (obj is not None and not sip.isdeleted(obj))
        ├── _clear_opacity_effect / _set_label_text_if_alive / _start_animation_if_alive / _reverse_and_restart_if_alive
        └── 所有 finished / valueChanged / staggered singleShot 闭包统一经守卫后再触碰 C++ 对象
```

## 3. 契约

| # | 契约 | 行为与边界 |
|---|------|-----------|
| Q1 | 同一 pytest 会话只共享一个完整的 `QApplication`（不是 `QGuiApplication`），不在模块 fixture teardown 中途析构 | `_shared_qapp` 为 `scope="session"`；若 `QApplication.instance()` 已存在则复用；conftest 模块全局 `_SHARED_QAPP` 持有强引用直到解释器退出，保证后续控件测试可安全创建 `QWidget` |
| Q2 | 模块内 `deleteLater()` 的测试对象由本模块 fixture 同步冲刷 | `window` teardown 顺序固定为 `win.close()` → `win.deleteLater()` → `QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)` → `qapp.processEvents()`，禁止把本模块 `MainWindow` 的延迟删除留给后续测试事件循环 |
| Q3 | 动画回调不得解引用已析构的 C++ 对象 | 所有 `_cleanup` / 文本更新 / 定时启动 / 循环重启动 / 值变化回调必须先通过 `_qt_alive`（`not sip.isdeleted(obj)`）检查；任一相关对象已析构则本次回调为 **no-op**，不抛异常、不发射新信号 |
| Q4 | 存活对象的正常动画行为完全不变 | `_clear_opacity_effect` 先 `effect.setOpacity(1.0)` 再 `widget.setGraphicsEffect(None)`（Qt 接管并删除旧 effect）；`fade_slide_in` 收尾仍 `widget.move(end_pos)`；`staggered_*` 存活时仍按 `index * stagger_delay` 延迟启动；`breathe_effect` / `scale_pulse` 存活时仍往返重播 |
| Q5 | 新动画辅助回调必须默认接入 `_qt_alive` | 新增闭包捕获 `QObject`/`QWidget` 时不得直接解引用，也不得把无守卫的 `anim.start` 直接交给 `QTimer.singleShot` |
| Q6 | 全套件命令使用仓库标准 `pytest tests/`（父进程不加孤立 `-X utf8`） | 部分既有测试用 `subprocess.run(..., text=True)`（未显式指定 `encoding`，按父进程 locale 解码），而 `sys.executable` 是 venv 重定向器、不继承父进程 `-X utf8`：父加 `-X utf8` 会让父按 UTF-8 解码子进程的 GBK 中文 JSON 并抛 `UnicodeDecodeError`。需要中文输出的独立脚本可自行加 `-X utf8`，不要把父 pytest 的编码模式与子进程 locale 混用 |

## 4. 维护指南

### 4.1 验证命令与已测结果

```powershell
venv\Scripts\python.exe -m pytest tests/test_sidebar_options_animation.py tests/test_squircle.py tests/test_mot_v2_bench_infra.py -q
venv\Scripts\python.exe -m pytest tests/ -q
```

- 原崩溃组合在修复前实测退出码 `-1073741819`；修复后连同后续 `test_visioncore_cutover_benchmark.py`、`test_default_backends.py` 组合 `97 passed`、EXIT=0。
- 全套件标准命令实测：初次修复验证 `2206 passed, 2 skipped in 61.49s`；含后续新增用例的历次全量复跑 `2210 passed, 2 skipped in 74.52s` 与最终加缓存守卫后 `2211 passed, 2 skipped in 63.16s`，EXIT=0，无访问冲突。

### 4.2 回归测试说明

`tests/test_sidebar_options_animation.py` 新增 `test_animation_callbacks_safe_after_cpp_destroy`：

1. 验证存活路径 `_clear_opacity_effect` 仍清除 `graphicsEffect`（`sip.isdeleted(effect)` 为真）；
2. 用 `sip.delete(w)` 立即销毁控件、子 `effect` 与子 `anim`，再直接调用模块级守卫函数（`_clear_opacity_effect`、`_set_label_text_if_alive`、`_start_animation_if_alive`、`_reverse_and_restart_if_alive`），断言安全返回；
3. 将 `staggered_slide_in` / `staggered_fade_in` 排入事件队列后立刻销毁 `holder` 并冲刷 `DeferredDelete`，再 `QTest.qWait(150)` 让真实延迟定时器到期，端到端验证不会在窗口销毁后重启动画。

### 4.3 中期收敛方向（非本次硬要求）

`tests/` 下仍有若干历史模块各自定义 `module` 级 `qapp`（多数已用 `QApplication.instance() or QApplication([])`，靠本 session 常驻实例维持存活）。后续若要全面统一，可让各模块 `qapp` 统一委托 `conftest.py::_shared_qapp`；注意不要在仍使用 `QGuiApplication` 的代码与使用 `QWidget` 的代码之间混用应用类型。

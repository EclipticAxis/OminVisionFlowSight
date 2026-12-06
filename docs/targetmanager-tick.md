# TargetManager 周期维护与全 slot 清理契约

> **版本**：1.2.0（2026-12-06）<br>
> **范围**：`visioncore/target_manager/manager.py`、`visioncore/eventbus/events.py`（仅注释）、`ai/inference.py`、`tests/test_target_manager.py`、`tests/test_target_manager_events.py`、`tests/test_inferworker_resilience.py`、`docs/targetmanager-tick.md`（本文件）、`PROJECT_BIBLE.md`<br>
> **状态**：已合入 main（PR #36 → `8e9a0a4`）；1.2.0 活跃 slot 排除与高延迟回归完成；本轮扩展专项 409 项、全套件 1751 项通过、1 项跳过（2026-12-06）

## 目标与背景

`TargetManager.update_targets()` 由单帧检测结果驱动，只清扫产生该帧的
slot。摄像头停止出帧后，该路径不再执行，目标可能长期停留在 ACTIVE 或
LOST。`tick()` 是与其互补的**外部时钟驱动维护入口**：即使没有新帧，也能
对全部 slot 执行超时转换，并复用既有 EventBus 生命周期事件。

1.0.0 实现维护原语；1.1.0 将其接入 `InferWorker.run()` 的既有循环；
1.2.0 将 tick 限定到已断流的 slot，避免处理时刻覆盖活跃帧的旧时间戳。
不新增 GUI QTimer 或维护线程，不改变默认 Legacy/Pipeline 模式，也不
引入指标聚合 API。

## 架构与职责划分

```text
每帧有输入                              InferWorker.run 周期驱动
update_targets(slot_id, submitted_ts)   tick(now_mono, active_slot_ids=...)
  创建 / 更新 / 恢复当前 slot 目标         遍历全部 slot 的快照
  清扫当前 slot 的过期目标                 ACTIVE -> LOST -> REMOVED
                └──────────┬───────────────┘
                           v
              mark_lost / mark_removed
                状态机 + last_seen
                EventBus + Store
```

`update_targets()` 负责按帧协调身份与状态；`tick()` 只负责时间驱动的兜底
清理。二者必须经由 Manager 的 `mark_lost()` / `mark_removed()`，不得直接
改 `Target.state`，以保留事件、时间戳和 Store 删除语义。

## 契约

| 项 | 约定 |
|----|------|
| 调用方式 | `tick(timestamp, stale_threshold=5.0, removal_threshold=30.0) -> None` |
| 时间源 | 必须与 `update_targets()` / `last_seen` 同时钟域；本应用统一使用 `time.monotonic()`，禁止向生产 tick 传 `time.time()` |
| 时间语义 | 帧处理使用 submitted_ts 更新 last_seen；tick now_mono 仅用于断流清扫。二者同域但不保证同值，不得用 max(last_seen, now) 掩盖延迟 |
| 活跃排除 | pending frame 或最近成功处理活动时间距 now 小于 stale 阈值的 slot 进入 active_slot_ids，tick 完整跳过这些 slot |
| 断流接管 | 无 pending 且成功处理活动已超过 stale 阈值的 slot 才由 tick 清扫；持续处理失败不刷新成功活动，故仍可过期 |
| 非正时间戳 | `timestamp <= 0` 直接返回，不做任何转换 |
| ACTIVE 清理 | `timestamp - last_seen >= stale_threshold` 时调用 `mark_lost()` |
| LOST 清理 | `timestamp - last_seen >= removal_threshold` 时调用 `mark_removed()`，随后从 Store 删除 |
| 默认阈值 | stale 5 秒、removal 30 秒，与 `update_targets()` 一致；比较均包含边界 `>=` |
| 状态范围 | 只处理 ACTIVE / LOST；LOCKED 与 RECOVERED 不由 tick 清理 |
| 删除计时 | `mark_lost()` 将 `last_seen` 刷新为丢失时刻，removal 从该时刻重新计时 |
| 幂等性 | 已 LOST 的目标不会重复发 lost；已删除目标不会再次进入快照或重复发 removed |
| 事件 | 复用 `TargetLostEvent` / `TargetRemovedEvent`，不增加事件类型 |
| 事件失败 | 状态转换是权威结果；发布失败由既有 `_emit_lifecycle_event()` 隔离，不回滚状态 |
| 删除顺序 | 先完成 LOST→REMOVED 并尝试事件发布，再从 Store 删除；非法转换不得删除 |
| 并发 | 在 Manager 的可重入锁内遍历快照；EventBus 回调也在该锁内同步执行，订阅者不得阻塞或跨线程等待正在调用同一 Manager 的线程 |
| 调度 | `InferWorker.run()` 在每批帧处理后判断每秒到期；无输入帧也执行；异常不终止推理线程；连续失败在第 1 次及每 30 次记录，成功后复位 |
| 停止语义 | Worker 停止后不运行 tick；目标可保留到下次启动后的首次到期清理 |

## 测试契约

- 覆盖 stale / removal 的阈值两侧与 `>=` 边界。
- 覆盖多 slot 同时清扫，fresh 与 LOCKED 目标不受影响。
- 覆盖非正时间戳、重复调用、自定义阈值和与 `update_targets()` 交错恢复。
- 覆盖 lost / removed 的字段、顺序、恰好一次、无 EventBus 和发布异常。
- 覆盖无输入帧的生产调度、monotonic 时间区间、ACTIVE→LOST 与
  LOST→REMOVED 实际清理，以及 tick 连续异常后的线程存活。
- 覆盖处理延迟大于 stale 阈值的活跃 slot：旧 submitted_ts 正常更新，
  tick 不得产生 target.lost / target.recovered 抖动；只有撤去活跃状态后
  才允许 tick 接管。
- 保留返回 `None`，避免把维护入口意外变成新的统计接口。

## 维护指南

1. 修改生命周期规则时，先同步 `TargetLifecycleManager.TRANSITIONS`、
   `update_targets()` 与本文件，禁止只在 tick 中增加特殊转换。
2. 生产 scheduler 位于 `InferWorker.run()`，必须与 `submit_frame()` 一样使用
   `time.monotonic()`；不得把 `time.time()` 与 `time.monotonic()` 混用。
   同域不代表可同时写同一目标：活跃 slot 必须由 update_targets 独占清扫。
3. `create_target(track=None)` 可产生 LOST 且 `last_seen=0` 的占位目标；
   若未来采用预注册占位语义，需先定义其免清扫或初始化时间戳策略。
4. 若需要指标聚合，新增独立只读快照接口，不改变 tick 的返回类型和清理语义。
5. 回归命令：

   ```powershell
   venv\Scripts\python.exe -m pytest tests/test_target_manager.py tests/test_target_manager_events.py -q
   ```

# Target 跨来源轨迹命名空间契约

> **版本**：1.1.0（2026-12-06）<br>
> **范围**：`visioncore/core/track.py`、`visioncore/core/target.py`、`visioncore/target_manager/`、`tests/test_target_manager.py`、`tests/test_core_models.py`、`tests/test_inferworker_pipeline_contract.py`、`tests/test_inferworker_real_frame_integration.py`、`docs/target-track-source.md`（本文件）、`PROJECT_BIBLE.md`<br>
> **状态**：已合入 main（PR #36 → `8e9a0a4`）；1.1.0 不再改写调用方 Track，来源冲突快速失败；本轮扩展专项 409 项、全套件 1751 项通过、1 项跳过（2026-12-06）

## 目标与背景

主检测跟踪器与 RectangleTracker 各自从 1 分配 `track_id`。Legacy 后处理会
把两类结果合入同一列表，而 TargetManager 原先只用 `(slot_id, track_id)`
识别目标。同 slot、同数值 ID 的 person 与 rectangle 因而会互相改写；若
Store 中已存在两个同键 Target，旧 `current_keys` 守卫还会让未被索引选中的
目标永远跳过 stale / removal，形成 zombie。

本版把 `source` 提升为 Track / Target 的一等字段，用结构隔离代替不可靠的
数值 ID 偏移。主跟踪器与矩形跟踪器的计数器无需修改，Fake、回放和手工
构造的检测也遵守同一契约。

## 架构

```text
主检测 / 矩形 / 其他跟踪子系统
  detection dict: track_id + track_source/source（显式优先）
                  label=rectangle（兼容回退）
                    ↓ detection_to_track
Track(source, track_id)
                    ↓
TargetManager reconciliation key
  (slot_id, source, track_id)
                    ↓
Target(source, 独立单调 target_id, lifecycle)
```

## 契约

| 项 | 约定 |
|----|------|
| Track.source | 新增默认字段 `source="tracker"`，位于原字段末尾，保留既有构造兼容性 |
| Target.source | 新增默认字段 `source="tracker"`，创建时与 Track 的命名空间保持一致 |
| 显式来源 | 检测 dict 的 `track_source` 优先，其次为 `source`；用于新跟踪子系统或回放 |
| 兼容回退 | 未显式给来源时，`label="rectangle"` 映射为 `rectangle`；其他标签默认 `tracker` |
| 身份键 | 建索引、当前帧集合和未匹配清扫守卫必须统一使用 `(slot_id, source, track_id)` |
| 生命周期 | 某来源消失只影响该来源目标；另一来源同数值 ID 不得阻止其 LOST / REMOVED |
| source 一致性 | `create_target` 在 track 非空时仅接受 source=None 或与 track.source 相同的显式值；不一致抛 ValueError，且不修改 Track/Store。track=None 时可显式指定或回退 tracker |
| 调用方副作用 | 创建 Target 不再就地改写调用方 Track；Target.track 保持原对象与来源 |
| Manager ID | 继续使用内部单调计数器与 `S{slot}-T{NNNN}` 默认格式，不把 track_id 当全局 ID |
| 无状态转换 ID | `create_target_id(..., source="tracker")` 输出逐字节不变；其他来源输出 `S{slot}-{source}-T{NNNN}` |
| Created 事件 | payload 增加 source；既有 target_id / slot_id / event_type 结构不变 |
| 未跟踪输出 | 无 `track_id` 的手部手势仍被 converter 跳过，不建立 Target 生命周期 |

## 测试契约

- 同 slot、同数值 track_id 的 tracker 与 rectangle 目标共存，更新互不串写。
- 只保留 person 输入时，rectangle 正常 LOST→REMOVED；person 的
  `last_seen` 继续推进，rectangle 不被 `current_keys` 错放行。
- 同 source、同 track_id 保持原有单目标身份；不同 slot 隔离继续有效。
- 显式 `track_source` / `source`、rectangle 标签回退与默认 tracker 均有覆盖。
- 默认 ID 输出不变，非默认 source 的无状态转换 ID 不撞名。
- Legacy / Pipeline 的 person+rectangle 同 ID 夹具必须断言**最终两个独立
  ACTIVE Target**，不能只比较 converter 调用参数。

## 维护指南

1. 新跟踪子系统必须提供稳定、唯一的 source；不要用大数偏移代替命名空间。
2. 修改 TargetManager reconciliation 时，索引、current_keys 与 stale 守卫
   三处必须同时变更，缺一即可能重新引入 zombie。
3. source 是目标身份的一部分，不应在一次生命周期内变化；create_target
   对不一致输入必须快速失败，禁止通过修改调用方 Track 来“修复”输入。
4. 若新输出需要 Target 生命周期，必须同时提供稳定 source 与 track_id；
   只有 GUI 瞬时输出时可无 track_id，但文档不得宣称其进入 TargetManager。
5. 回归命令：

   ```powershell
   venv\Scripts\python.exe -m pytest tests/test_target_manager.py tests/test_core_models.py tests/test_inferworker_pipeline_contract.py tests/test_inferworker_real_frame_integration.py -q
   ```

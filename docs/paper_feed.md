# Phase 22 · 模拟行情流

[行情接口](../src/qfe_infra/paper/feed.py)一次交付一帧。
[运行宿主](../src/qfe_infra/paper/operations.py)负责选择时钟、保存已确认前缀、
记录告警和恢复游标。每个账户使用一条连续编号的流。使用项目的 `.[tools,risk]` 环境，
读取历史快照时另需 `.[research]` 中的交易日历。

## 时钟和恢复

每条 `Delivery` 包含不可变的 [Frame](../src/qfe_infra/paper/contract.py) 和接收时刻。
`frame.at` 是行情发布时间，`received_at` 是接收时刻，`as_of` 由宿主提供。
三个时刻都需时区，统一转为 UTC。`admit(history, delivery, as_of=..., max_age_seconds=...)`
以已验证的连续帧元组为历史，返回下列状态，不写账户。

| 状态 | 场景 |
| --- | --- |
| `accepted` | 下一帧按顺序到达，两个时刻均已可见，行情有效 |
| `future` | 收到时间晚于宿主时钟 |
| `duplicate` | 已确认序号和帧内容完全相同，接收时刻可以不同 |
| `conflict` | 已确认序号的内容改变，包括容量或发布时间 |
| `gap` | 越过预期序号 |
| `invalid` | 消息、时钟、交易日、开收盘次序或标的集合异常 |
| `stale` | 当前待接受帧从发布时间算起超过允许秒数 |

只有 `accepted` 可以推进游标。序号从 1 开始，开盘后必须跟同日收盘，
随后是更晚日期的开盘。发布时间严格递增。固定标的按代码排序。
普通 JSONL 的序号只能检测跳号，无法发现上游漏掉一整个交易日又重新编号的情况。
历史转换另用完整交易日历检查共同缺失。

`freshness(frame, as_of=..., max_age_seconds=...)` 检查从发布时间起的年龄，
有效范围含 0 和正整数秒上限。按接收时钟拦截未来消息之后再去重。
重传已确认帧会得到 `duplicate`，即使它已经过期。重传不会刷新价格年龄，
也不会触发第二次成交。宿主另行检查时钟和新帧接收次序。
重启后可重新读取同一份流，或从已确认帧的下一个序号恢复。

## 文件和生成器

`read_stream(path)` 逐行解析有限 UTF-8 JSONL。每行含换行符至多 65,536 字节，
允许文件末行无换行。以下仅为合成的开盘示例。

```json
{"frame":{"seq":1,"kind":"open","at":"2025-01-06T14:30:00Z","prices":[["AAA",10000]],"capacity":[["AAA",5]]},"received_at":"2025-01-06T14:30:01Z"}
```

价格为正整数美分。可选的开盘容量为非负整数股，省略的标的没有额外容量约束。
文件时间格式为 ISO 日期、大写 T、时分秒、可选的 1 至 6 位小数，再加 Z 或带冒号的时区偏移。
拒绝重复键、空行、未知字段、接收早于发布、无时区、推断纪元单位或超微秒精度。
解析错误抛出带行号的 `ValueError`，不回显原始行情，也不跳过坏行。

下面仅验证合成流的顺序和去重，不创建账户。

```python
from qfe_infra.paper.feed import admit, synthetic_stream

history = ()
for delivery in synthetic_stream(seed=21401, periods=22):
    clock = dict(as_of=delivery.received_at, max_age_seconds=1)
    assert admit(history, delivery, **clock) == "accepted"
    history += (delivery.frame,)
    assert admit(history, delivery, **clock) == "duplicate"
assert len(history) == 44
```

合成器复用 [Phase 21D](strategy_books.md) 的三股样本。工作日固定在 UTC 14:30
和 21:00 发布，模拟接收延迟 1 秒。日期不扣交易所假日，也不调整夏令时。

## 本地历史核验

`historical_stream(path, start="2023-11-16", end="2024-01-03")` 读取
[MarketPanel](../src/qfe_infra/universe/panel.py) 的美股原始美元 v2 快照目录，
两端均须是交易日，含首尾。校验清单、文件摘要和行数。缺行、分红、拆股、
缺公司行动列或价格含分以下尾数即停止。沿用项目的 XNYS 常规交易日历，
按开盘和收盘分别读取价格。不会用当日总成交量推断开盘容量。
快照载入会验证完整文件，迭代器只向宿主交付当前帧。没有依据供应商原始发布日志
还原时点或历史修订，开收盘时刻和一秒接收延迟均为模拟假设。

本地三只美股的离线窗口按数据完整、无公司行动、可精确表示为美分筛选。
在 Pydantic 2.14.4 和 exchange-calendars 4.13.4 下，32 个交易日生成 64 帧，
逐帧 JSON 往返、首次验收和重复判定均通过。2023-11-24 提前收盘为 UTC 18:00。
按每帧 `model_dump_json()` 的 UTF-8 字节追加 LF，依次计算 SHA-256 得到
`b57e3316caae55361935032d3b4ec139683f4c9a5e91693cc04df9cb43d50ffb`。
核验仅覆盖本地模拟输入，不包含在线行情、流动性验证或实盘接入。

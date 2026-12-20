# Phase 22 · 本地模拟经纪商

[PaperBroker](../src/qfe_infra/paper/broker.py) 实现 [Broker 协议](../src/qfe_infra/paper/contract.py)。
每个模拟账户使用独立的 SQLite 文件。宿主单独保管任务授权、决策与发送意图，
检查行情时效并根据经纪商回报[独立重算账本](../src/qfe_infra/paper/ledger.py)。
可在同一进程调用，也可通过[本地子进程](paper_transport.md)验证断线恢复。
没有外部交易接口、凭据或实盘路由。

## 离线示例

安装 `.[tools]` 后，下列代码在临时目录创建一个模拟账户，注入合成交易时钟，
在同一收盘重连查询，随后以开盘容量限制产生一次部分成交。

```python
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Frame, Order

with TemporaryDirectory() as root:
    path = Path(root) / "example.sqlite3"
    broker = PaperBroker(path, "demo", create=True, initial_cash=100_000)
    for seq, kind, hour in [(1, "open", 15), (2, "close", 21)]:
        broker.advance(Frame(seq=seq, kind=kind, prices=(("A", 100),),
                             at=datetime(2025, 1, 6, hour, tzinfo=timezone.utc)))
    buy = Order(client_id="buy_A_2", frame_seq=2, symbol="A", signed=75)
    broker.submit(buy)
    recovered = PaperBroker(path, "demo")
    assert recovered.lookup(buy.client_id) == buy
    assert recovered.snapshot().cash == 100_000
    recovered.advance(Frame(seq=3, kind="open", prices=(("A", 110),), capacity=(("A", 61),),
                            at=datetime(2025, 1, 7, 15, tzinfo=timezone.utc)))
    account = recovered.snapshot()
    assert [u.status for u in account.updates] == ["accepted", "partial", "cancelled"]
    assert account.positions == (("A", 61),)
    assert account.cash == 100_000 - 61*110 - 122 and account.fees == 122
```

## 委托与风控

行情按序从 1 开始，时间戳严格递增，统一转为 UTC。同一 UTC 日先开盘后收盘，
下一开盘必须属于后续日期。标的集固定，价格必须齐全。经纪商仅校验帧的逻辑顺序，
交易所日历与行情到达时间由[数据源和宿主](../src/qfe_infra/paper/feed.py)负责。
当前仅支持整股美元现货、无公司行动的场景。价格、现金、佣金均以整数美分表示。

- 每个标的每个收盘最多一笔委托，拒单也占用该名额。只受理当前收盘的委托。
  `signed` 为带符号股数，正买负卖。委托按提交顺序逐笔处理。
- 佣金为 `max(101, 2*abs(signed))`。提交时对所有未成交委托和新委托逐笔预留
  `max(0, signed*收盘价 + 佣金)`，预留总额不能超过现金。卖出净收入不能预支，
  若卖出款不抵佣金也需预留差额。此时尚未扣款。
- 依次检查预计持股非负、现金充足、预计总市值不超过收盘净值的 48%、
  单股不超过 42%。分母使用交易前现金及持股的收盘市值。预计持股包含所有在途委托。
  违反时记录 `rejected` 及首个原因，依次对应 `shares_limit`、`cash_limit`、
  `gross_limit`、`symbol_limit`。协议冲突则抛出 `Conflict`，不改写委托记录。
- 仅在下一个开盘按印价撮合。容量按标的以股计，缺省不限，零容量直接撤单。
  对容量允许的数量和实际佣金复核持股及现金，任一不足则整笔撤单。成交才收费。
  回报 `filled` 或 `partial` 的股数为本次增量，部分成交后同一开盘立即撤销剩余量，
  原因为 `capacity`。跳空或其他委托未成交均可能使实际敞口超过收盘目标。
- `halt()` 在最新一帧撤销所有在途委托，原因为 `halted`，永久停止该账户的新写入。
  不主动平仓。若与开盘并发，按实际先提交的数据库事务决定成交或撤单。

## 重试与持久性

首次开户显式传入 `create=True`，在同目录初始化权限为 0600 的文件，提交后以硬链接独占发布。
同名文件已存在时开户失败。重新连接只读入原账户的本金及历史，文件缺失、账户不符、
末端符号链接或校验和异常均拒绝继续。请使用受信任的本地目录且仅通过指定路径访问。

写入使用 [SQLite 的 BEGIN IMMEDIATE](https://www.sqlite.org/lang_transaction.html)
和 `synchronous=FULL`，单次事务同时提交命令日志与账户快照。读取在同一事务中核验
事件序号、SHA-256 链和关联快照摘要。每条命令都保留完整历史，读取、查单及更新成本
随历史长度线性增长，适合有限规模的本地演练。校验和用于发现意外损坏，无法防御整库替换
或拥有写权限的篡改。持久性依赖[文件系统的原子提交条件](https://www.sqlite.org/atomiccommit.html)，
测试只覆盖进程退出，未验证主机断电或网络文件系统。

相同 `client_id` 和完整委托、相同序号和完整行情以及重复停机均可幂等重放，停机后仍有效。
同一键绑定不同内容会引发 `Conflict`。遇到 `Disconnected` 应先重连，用 `lookup(client_id)`
查委托原文并从 `snapshot().updates` 核对结果，拒单和撤单也能查到。查询为空时，宿主还需
复核原意图的授权及行情时效，重试沿用原键。查不到经纪商状态时停止发送。

```bash
.venv/bin/python -m pytest -q tests/test_paper_broker.py
```

[测试](../tests/test_paper_broker.py)使用 Python 3.12.3、SQLite 3.45.1 和 Pydantic 2.14.4
验证并发开户与重试、停机竞态、事务提交前后进程退出、异常记录、跳空和容量约束。
另用种子 2201 的 24 个合成工作日，与 Phase 15 现金账户在无限容量下逐笔核对股数、
成交价、佣金与期末现金。两套账本应精确到美分。

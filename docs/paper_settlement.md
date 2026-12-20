# Phase 23B · 整股结算与退市所得

[settle](../src/qfe_infra/paper/settlement.py) 接收上一账户余额、已准入的单帧
[Tick](../src/qfe_infra/paper/market.py) 和有效的待成交委托，返回新余额和按顺序产生的回报。
它不读取系统时钟、行情源或数据库。调用方管理帧的时序和去重、收盘授权、风险限额、
委托到期和持久化。每笔有效委托只参与下一开盘一次。重复应用同一分红帧会再次派息，
因此必须先按序号与内容核验输入。

金额均为整数，每美元 `USD = 10**12` 个原子，每美分 `CENT = 10**10` 个原子。
从美元金额构造输入用 `units("3.125")`，展示用 `dollars(atoms)`。
[Phase 22 经纪商](paper_broker.md) 仍以美分通信。

## 示例

下例按开盘事件演示未知所得如何阻止新增风险，随后确认退市所得。实际接入应经由
[账户](paper_accounts.md)的完整连续行情序列。

```python
from datetime import datetime, timezone

from qfe_infra.paper.market import Action, Tick, USD, units
from qfe_infra.paper.settlement import Balance, Ticket, settle

def opening(seq, day, **fields):
    t = datetime(2025, 1, day, 15, tzinfo=timezone.utc)
    return Tick(seq=seq, kind="open", at=t, received_at=t, **fields)

prior = Balance(cash=100*USD, positions=(("A", 10), ("B", 6)))
first = opening(1, 6, prices=(("A", 30*USD), ("C", 5*USD)), exits=(("B", None),),
                actions=(Action(symbol="A", dividend=units("0.005"), numerator=2),))
pending, notices = settle(prior, first, (Ticket(client_id="buy_C", symbol="C", signed=1),))
assert pending.positions == (("A", 20), ("B", 6))
assert pending.cash == units("100.05") and pending.nav is None
assert notices[-1].reason == "unpriced_holdings"

next_open = opening(3, 7, prices=(("A", 31*USD),), exits=(("B", units("3.125")),))
resolved, (payout,) = settle(pending, next_open)
assert payout.signed == -6 and payout.cash == units("18.75")
assert resolved.positions == (("A", 20),) and resolved.nav == units("738.8")
```

## 结算顺序

1. 每帧只保留当前报价用于盯市。收盘不处理委托、不更新股数和资金。只要还有持仓缺价，
   `Balance.nav` 就是 `None`。停牌时有报价可盯市，无报价不推断退市，成分变化本身不清仓。
   开盘收到新成分名单时，名单外标的只允许减仓。空名单禁止全部买入。
   `members=None` 表示本帧未更新名单，保留提交时的准入判断。
2. 开盘逐标的按前一持仓派息，再按分子与分母的比例拆股。当日买入无权领息，
   开盘卖出仍享有红利。遵循[原组合整股规则](../src/qfe_infra/portfolio.py)，
   若结果包含碎股则整帧抛出 `Conflict`，保留原余额。拆股使该标的旧单失效，空仓挂单也撤销。
3. 处理退市。每股所得为 `None` 时保留股份，不确认现金。确定为零时注销股份、现金不变。
   正值按持股数结算，不收成交佣金。此前未知可在后续开盘确认。同一所得重复发布不会重复入账，
   已确认金额变更、恢复未知、退市后重新报价或发生其他公司行动均构成冲突。
   无持股标的仍记录退出，避免以后重新成交，但不影响净值。
4. 按 `working` 顺序逐笔撮合。成交量取订单与该标的剩余容量的较小值，缺省容量不限。
   复核可用股数、成交金额和费用。若不足，整笔撤单。只有实际成交才消耗容量。
   佣金沿用每股 2 美分、每笔最低 101 美分。即使卖出，所得扣费后也不能透支。
   部分成交后同一开盘立即撤销余量。

开盘撤单原因按下表顺序匹配。持仓缺价限制在公司行动和退市结算之后判定。

| 原因 | 条件 |
| --- | --- |
| `delisted` | 已知退市，包括所得尚未确定 |
| `split` | 当日发生非等比拆并股 |
| `suspended` | 本帧明确暂停交易 |
| `missing_price` | 委托标的无开盘报价 |
| `not_member` | 开盘名单已发布，买入标的未列入其中 |
| `unpriced_holdings` | 任一在持标的缺价时禁止新买入，其他可报价标的仍可减仓 |
| `capacity` | 零容量或部分成交后的剩余量 |
| `shares_limit` | 实际卖出数量超过持股 |
| `cash_limit` | 本笔成交后现金为负 |
| `notional_limit` | 开盘可成交金额超过当前授权上限 |
| `exposure_limit` | 按实际开盘价与佣金复核，买入后总额或单证券超限 |

最后两项由持续账户调用时传入 `max_order_atoms` 开启。独立的纯结算示例未指定授权上限。

## 按回报复核

`Notice.signed` 为持股增量，`cash` 为已含费用的现金增量，`fee` 单独计入累计费用。
`dividend` 与 `exit` 的 `price` 是每股金额，`split` 只报告股数变化。空仓标的不产生
红利或拆股回报。每次新退出或所得确认都会产生 `exit`，即使当时空仓，也需更新退出记录。
`filled`、`partial` 和 `cancelled` 携带委托标识。只有撤单附原因且无资金或持股变动。
用回报更新持股、现金、费用与退出记录，再以当帧价格替换盯市表即可复原余额。

```bash
.venv/bin/python -m pytest -q tests/test_paper_settlement.py
```

[测试](../tests/test_paper_settlement.py)用种子 2302 生成 80 个开盘，在超过有符号 64 位的
账户总额下与有理数美元账本逐日核对。另以三日美分报价与 Phase 22 经纪商逐帧比较成交、
费用、持股、现金与撤单原因。均为离线合成场景，按整数精确相等验收。

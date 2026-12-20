# Phase 23D · 按历史身份绑定模拟行情

[with_history](../src/qfe_infra/paper/securities.py) 把[原始开收盘数据](paper_market.md)
中的交易代码转换为稳定证券 ID，生成可供[模拟结算](paper_settlement.md)使用的 `Tick`。
持仓和委托从一开始就使用稳定 ID。历史研究面板和本模块共享
[SecurityHistory](historical_universe.md) 的可见日期、终止日期和版本优先级。

## 使用约定

- 每消费一帧才读取这帧对应的历史状态。以发布时间的 UTC 日期调用
  `history.as_of(tick.day)`，同日复用结果。一条事实需同时满足生效日已到、
  发布日和可得日均早于当日。延迟收件不改变所属交易日。帧序号、发布时间、
  收件时间和开收盘类型保持不变，账户层校验先后顺序。
- 只接收未绑定历史状态的输入。已有成员名单（包括空名单）、暂停或退市记录时拒绝处理。
  价格、容量和公司行动都按当日活跃代码转换，再按稳定 ID 排序。
  多个活跃身份共用代码，或者任一输入代码缺少活跃身份，均在消费该帧时报错。
  这比允许统计未匹配行数的研究面板更严格，避免遗漏应处理的公司行动。
- 开收盘都给出当前已明确入选且未退市的证券 ID。未提供成员事实的证券不进入名单。
  缺报价不会自动判定暂停、退市或成分移除。已暂停标的可有估值，不能同时设正成交容量。
  交易代码可在旧身份退市后由新身份接手，原持仓不会转给新身份。
- 每个开盘都带有当时可见的全部退市记录。从中途重新开始读取，仍得到相同内容的帧。
  `None` 表示金额未明，显式零表示确定无所得。结算按稳定 ID 对已确认金额只入账一次，
  已付金额出现修订时停止自动处理。每帧全部证券 ID 仍受 256 个上限约束。
- 历史事实中的每股退出所得以美元计，沿用现有整数或浮点字段，按
  `units(str(value))` 转换。对浮点数采用 Python 最短可往返的十进制表示，无法恢复导入
  浮点前已损失的精度。超出 12 位小数精度或每股范围的结果直接拒绝，例如
  `0.1 + 0.2` 的字符串值 `"0.30000000000000004"`。

## 离线核验

以下代码接收原始 v2 快照目录，逐帧核对历史面板与模拟行情的成分名单。此处为便于
比较才保留完整结果，运行中的账户可直接迭代生成器。

```python
from hashlib import sha256

from qfe_infra.paper.market import ticks
from qfe_infra.paper.securities import with_history
from qfe_infra.universe.historical import djia_sample, historical_universe

def verify(snapshot):
    history = djia_sample()
    panel = historical_universe(snapshot, history)
    bound = list(with_history(ticks(snapshot), history))
    checksum = sha256()
    for raw, current in zip(ticks(snapshot), bound, strict=True):
        rows = panel.cross_section(current.day)
        assert current.members == tuple(rows.index[rows.member])
        assert current.model_copy(update={"members": None}) == raw
        checksum.update((current.model_dump_json()+"\n").encode("utf-8"))
    return len(bound), checksum.hexdigest()
```

本地 [DJIA 三股存续样本](historical_universe.md) 从 2022-01-03 至 2024-12-31
共 753 个交易日。1,506 帧与面板的名单全部一致。前 1,076 帧列入 AAPL、MSFT，
2024-02-26 开盘起的 430 帧另列入 AMZN。三只证券的稳定 ID 恰与交易代码相同，
原始 4,518 个报价和 25 条公司行动均原样保留。按上述算法计算的 SHA-256 为
`2322cd7ca93abd6078763b59695f29bbd41971ce7b8c0097040c96e29ba3f492`。
该样本不覆盖道指全部成分或退市收益，代码复用、暂停和清算通过合成测试验证。

```bash
.venv/bin/python -m pytest -q tests/test_paper_securities.py tests/test_paper_market.py \
    tests/test_paper_settlement.py tests/test_historical_universe.py
```

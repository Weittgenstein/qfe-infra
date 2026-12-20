# Phase 23D · 按历史时点重建研究股票池

[历史股票池](../src/qfe_infra/universe/historical.py)把当时可见的证券身份、代码、
成员资格和停复牌记录，与本地美股原始价格快照按日关联。结果沿用
[MarketPanel](universe.md)，列为稳定证券 ID。只读取本地文件，不调用行情 API。

## 从快照生成审计报告

在 `.[research]` 环境执行。将 `SNAPSHOT` 指向项目导出的原始美元
[快照目录](datasets.md#csv-snapshot-contract)，`HISTORY` 指向拥有使用权的事实文件。

```bash
.venv/bin/python examples/historical_universe.py --snapshot "$SNAPSHOT" --history "$HISTORY" \
    --as-of 2024-02-23 --min-history 20 --output outputs/universe/through-feb23.json
.venv/bin/python examples/historical_universe.py --snapshot "$SNAPSHOT" --djia-sample
```

`--history` 和 `--djia-sample` 二选一。默认截至快照末日，要求连续 20 个有记录的交易日。
报告打印为 JSON。可选的 `--output` 只创建新文件。报告保留行情文件摘要、
已纳入事实的摘要、日期范围、进出事件和覆盖计数，不复制价格。

```python
from qfe_infra.datasets.history import SecurityHistory
from qfe_infra.universe.historical import historical_universe, audit_universe

history = SecurityHistory.read(history_path)
panel = historical_universe(snapshot_path, history, min_history=20, as_of="2024-02-26")
pool = panel.eligible_symbols("2024-02-26")
today = panel.cross_section("2024-02-26")
audit = audit_universe(panel, as_of="2024-02-26")
```

函数的 `min_history` 默认值与 `MarketPanel` 一致，为 1。构建和审计的截止日必须是快照中的交易日，
包括日历预期有交易但全市场缺行的日期。可用 `SecurityHistory.read(path, coverage=(start, end))`
显式限制资料覆盖期，两端均用 `datetime.date` 且含首尾。查询或面板越界会拒绝。
历史面板的 `symbols` 是截至构建截止日的 ID 并集。对更早的日期，使用
`identity_known` 筛选当时可见的 ID，或指定更早的 `as_of` 重新构建。
完整文件清单与哈希仅供复现，不作特征。

## 事实和时点

[SecurityHistory](../src/qfe_infra/datasets/history.py) 接受 JSON 数组。
下例是合成记录，两条独立事实把稳定 ID 关联至当日代码和成员状态。

```json
[
  {"security":"EQ1","field":"ticker","value":"AAA","effective":"2024-01-02","published_at":"2023-12-20T19:00:00Z","available_at":"2023-12-21T02:00:00Z","source":"fixture","revision":"1"},
  {"security":"EQ1","field":"member","value":true,"effective":"2024-01-02","published_at":"2023-12-22T19:00:00Z","available_at":"2023-12-22T20:00:00Z","source":"fixture","revision":"1"}
]
```

- 追加变更和更正，保留原版本。每条事实从生效日与两个时间戳中较晚者的 UTC 日期次日
  取较晚日期。例中两条都在 1 月 2 日生效。当日披露不改写当日开盘或收盘。
  每个 ID 的每个字段独立按生效日、发布时间选最新可见版本。相同生效日和发布时间的冲突拒绝。
  迟到的旧生效日记录不能覆盖新状态。用 `history.versions(days)` 依次查看严格递增日期的
  入选事实及来源，用 `history.as_of(day)` 查看值。
- `ticker` 控制当天从哪个文件取行情。每个活跃代码只能关联一个 ID。
  更名后延续该 ID 的价格历史。旧代码分给新证券时，后者独立从头积累，不能继承前任收益。
  不用今天的代码向前补映射。要求原快照按历史当日的代码归档。
- `member` 和 `suspended` 是独立布尔值，可分别撤销。未知资格按池外处理。
  沿用项目约定，未有明确停牌记录时不阻断交易。用 `membership_known` 和
  `suspension_known` 区别未知与明确的否定记录。
- `delisting` 是终态。从已知退出日起不再分配该 ID 的行情或允许重新入池。
  `delisting_proceeds` 是每股美元所得。退市且所得未知为缺失值，明确零回收为 0，
  后续修订不追溯填充。没有将该数值自动计为卖出、清算现金或退市收益。
  `shares` 和 `industry` 沿用[已有处理](real_data.md)。
- 同一稳定 ID 下重算含拆股和现金分配的日收益及连续历史。缺行保留为空并中断历史，
  不推断停牌或退市。无公司行动列的 v1 快照继续假设无行动，涉及拆股或分红时应使用 v2。
  正成交量过滤仅可用于收盘研究。当日总成交量不能用于开盘成交判定。

`member_day_breakdown` 将每个成员日按首个排除原因分配到代码未知、缺行情、
停牌、零成交量、连续观测不足或合格。总和须等于 `member_days`。
另列停牌成员日、无停牌资料的成员日、未知资格、没有关联过行情的 ID 和未归属行情行数。
`history.changes()` 可把成员、停复牌和退市边界传入[已有回测](universe.md#daily-union-replay)。
回测需自行遵守覆盖期且行情文件必须按稳定 ID 对齐。该迭代器本身不会重命名文件或截断回测窗口。

## 真实样本的依据和边界

`djia_sample()` 只覆盖 2022-01-01 至 2024-12-31 的 AAPL、MSFT、AMZN 三只存续股票。
仅在这个窗口内用其代码作为稳定 ID。这是按本地已有行情选取的子样本，存在存续偏差。
不覆盖完整 DJIA、同期全部退出者、指数权重、停牌史或退市收益。

示例代码根据下列公开资料手工记录了三条代码映射、三条期初成员状态和一次入池事件。
复现实验时需自行提供获准使用的行情快照。项目许可不授予第三方行情、指数数据库或原始
文件的再分发权。

- 用 [S&P DJI 历史成分图](https://www.spglobal.com/spdji/en/documents/additional-material/spdji-the-changing-dow-jones-industrial-average.pdf)
  核查 AAPL、MSFT 的既有成员身份。期初依据为
  [Hennessy Funds 2021-11-01 补充资料 B-10 至 B-11](https://www.sec.gov/Archives/edgar/data/891944/000089853121000486/hft_sai-497e.htm)
  列出的 30 只成分股，其中有 AAPL 和 MSFT，无 AMZN。
  另由 [Amazon 2021 年三季度 10-Q](https://www.sec.gov/Archives/edgar/data/1018724/000101872421000028/amzn-20210930.htm)
  核对当时的 AMZN 代码。两组资料统一把 2021-12-31 UTC 日末作为期初事实的保守信息边界。
- [S&P DJI 2024-02-20 公告](https://press.spglobal.com/2024-02-20-Amazon-com-Set-to-Join-Dow-Jones-Industrial-Average-Uber-to-Join-Dow-Jones-Transportation-Average)
  明确 AMZN 在 2 月 26 日开盘前取代 WBA。公告只使用日期，发布时间和本地可得时间
  均代理为 2 月 20 日纽约时间 23:59:59。因此 2 月 23 日收盘仍在池外，2 月 26 日起入池。
  [11 月的变更公告](https://press.spglobal.com/2024-11-01-NVIDIA-and-Sherwin-Williams-Set-to-Join-Dow-Jones-Industrial-Average-Vistra-to-Join-Dow-Jones-Utility-Average)
  未改变这三股的资格。样例在已核对的变更之间延续状态。
- 上述时钟是研究假设，未恢复当年供应商接收日志。单一行情快照也不能复原历史价格修订。
  这次核验只检查资料关联和时点边界，不检验交易绩效。

在 pandas 3.0.6、NumPy 2.5.3、exchange-calendars 4.13.4 下复用本地 Tiingo 快照，
从 2022-01-03 到 2024-12-31 共 753 个交易日，2,259 条行情全部映射。
与原快照逐格核对开盘价、收盘价、成交量、拆股、现金分配和日收益，差异为零。
按 2 月 26 日手工分段复算成员资格，得到 1,721 个成员日。
20 日连续历史要求排除期初 38 个成员日，合格 1,683 个。
AMZN 可使用入池前的价格历史。全部 1,721 个成员日都缺少独立停牌记录。
单独截至 2024-02-23 重建，前 538 个交易日的面板和覆盖审计与全期切片完全一致。

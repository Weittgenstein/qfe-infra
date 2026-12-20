# Phase 9 时点化财报

## 标准化输入

`qfe_infra.fundamentals.Statement` 表示一份完整的单季版本。CSV 为 UTF-8，表头如下。

```csv
symbol,filing_id,fiscal_year,quarter,period_end,published_at,available_at,revenue,net_income,operating_cash_flow,capex,assets,liabilities,equity
DEMO,Q4-v1,2023,4,2023-12-31,2024-02-01T16:15:00-05:00,2024-02-02T01:00:00Z,100,10,12,3,200,70,130
```

每个输入使用单一来源。财政年度和季度由数据源给出，支持非自然财年。收入、净利润、
经营现金流与资本开支使用单季美元金额，资本开支按正向支出记录。资产、负债和权益使用
季末余额。缺项留空，零保留。导入前须将累计流量转换为单季，不能把全年报表直接写成第四季。

公开时间 published_at 与历史数据源实际可得时间 available_at 都必须带时区。
使用二者较晚值。禁止用报告期末或事后推算的日期代替历史披露时间。
修订用新 filing_id 和实际修订发布时间追加，整行替换，缺失字段不继承。
同一股票同一财季同一发布时间只接受一个版本。
`read_statements(path)` 读取并校验，`write_statements(rows, path)` 只新建文件，
`fingerprint(rows)` 计算与输入顺序无关的规范化摘要。真实数据放在 Git 忽略的 market_data/ 下。

Only observed disclosures belong in a filing history. In the development
checkout, panel construction and storage reject [projected statements](issuer_forecast.md)
and reserve the generated filing ID for each period, such as
`projection-2025Q2`. Preserve the filing ID through exports. A CSV row
alone cannot establish that a disclosure is authentic.

## 按交易日还原

```python
from qfe_infra.fundamentals import attach_statements, read_statements

rows = read_statements("market_data/quarterly.csv")
result = attach_statements(panel, rows, max_age_days=180)
print(result.audit.groupby("status").size())
print(result.panel.cross_section(panel.sessions[-1], eligible_only=True))
```

会话标签为 UTC 零点。选择严格晚于 known_at 的第一个会话，保守跳过披露当日，
周末等非交易日顺延。按已知版本中最新的公开时间选择每个财季，再以最新财政季度为锚。
迟到的旧版本不能覆盖已知的新版本。旧季修订从生效日重算相关历史窗口。
按季末到信号日的自然日数控制过期，修订不会重置年龄。超龄全部置空。

新面板保留行情和资格掩码，添加 fin_ 前缀的当季字段、四季流量合计（_ttm）
以及去年同季收入、净利润、资产、权益（_prior_year）。合计要求连续四个财季且对应字段完整。
审计表按日期和股票记录可用状态、年龄、当前版本可得时间、相关窗口最后更新及
从本季到去年同季的 filing_lag_0 至 filing_lag_4。只在原始输入中提供面板内的股票。

## 财报因子

`FactorEngine(result.panel)` 自动增加以下 11 个定义，普通面板仍为 30 个量价因子。
不同因子可在同一个 compute 请求中混合使用，沿用截面预处理、因子缓存、研究和模型接口。

| 名称 | 本项目计算口径 |
| --- | --- |
| ROE_TTM、ROA_TTM | 近四季净利润除以平均权益、平均资产 |
| NET_MARGIN_TTM、CFO_MARGIN_TTM | 近四季净利润、经营现金流分别除以同期收入 |
| FCF_MARGIN_TTM | 近四季经营现金流减资本开支后除以同期收入 |
| ACCRUALS_TTM | 近四季净利润减经营现金流后除以平均资产 |
| ASSET_TURNOVER_TTM | 近四季收入除以平均资产 |
| LIABILITIES_TO_ASSETS | 当季末负债除以资产 |
| REVENUE_YOY、NET_INCOME_YOY、ASSETS_YOY | 当季与去年同季之差除以去年同季值 |

平均余额取本季末与去年同季末的均值，要求两者均为正。分母非正或输入不全时留空。
无财报不会移除股票的行情资格。使用前请检查缺失覆盖率，尤其是负利润基数和新股。

## PostgreSQL

沿用[数据库配置](datasets.md)。迁移 003 添加 quarterly_statement 表。
需要先在对应交易所导入行情以建立股票标识，财报来源可以与行情来源不同。

```bash
.venv/bin/python -m qfe_infra.datasets migrate
.venv/bin/python -m qfe_infra.datasets import-statements --vendor REPORTS --exchange XNAS \
    --csv market_data/quarterly.csv
.venv/bin/python -m qfe_infra.datasets export-statements --vendor REPORTS --exchange XNAS \
    --symbols AAPL MSFT --as-of 2024-05-01T00:00:00Z --csv market_data/known.csv
```

同一来源同一股票整行相同可重复导入，同版本冲突拒绝整批。查询按交易所、来源、股票隔离，
可选 as-of 含指定时刻，保留当时已知的所有版本，映射会话仍执行严格的下一日规则。
ingested_at 是本地入库时间。导出保留足够早的历史以便计算同比和滚动指标。
`qfe_infra.fundamentals.store.StatementStore` 提供相应 ingest 和 query 接口。

## 研究、滚动训练和组合比较

```bash
.venv/bin/python examples/evaluate_factors.py --demo-statements
.venv/bin/python examples/compare_models.py --demo-statements
```

分别需要 research 和 ml 可选依赖。示例合成 30 只股票的单季报表，种子 91，
每只股票含一次旧季修订。前者研究 41 个因子，后者在原量价特征上加入 ROA_TTM、
REVENUE_YOY、ACCRUALS_TTM，固定组合对三项的权重分别为 1、1、-1。
模型使用完整样本，固定组合按可用因子评分，基准覆盖全部合格股票。
两种输出均附 statements.csv 供逐日追溯。真实输入请用
`--snapshot "$snapshot_path" --statements market_data/quarterly.csv --max-age-days 180`
替换演示选项。按需缩小数据范围，避免将无关股票传入。

单独调用 `run_comparison` 时传入 `research_panel=result.panel`，并确保配置使用同一行情、
日历、成员历史和预热要求。模型比较自动复用训练面板。模型归档绑定整份财报摘要及过期设置，
追加报表后需要用原始快照复核旧归档。修订后的历史预测是否稳定应按具体截止日逐行比较。

当前范围为离线标准化单季数据，未实现供应商下载、原始 XBRL 解析、财年变更或币种换算。
不包含时点流通股本、市值和估值倍数。使用者需核对历史数据是否已经事后重述。

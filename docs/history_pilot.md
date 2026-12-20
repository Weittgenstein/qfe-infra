# 真实数据扩充与离线复验

本轮（2026-12-15）按可核验的归档扩充研究输入。固定标的用于数据和账户校验。
所选公司有存续和选择偏差，未重建全市场历史股票池。真实行情下的模拟成交仍是模型假设。

| 数据与离线检查 | 归档范围 | 可复用产物 |
| --- | --- | --- |
| [Tiingo 日线](#daily) | 2015–2024 年 20 只股票，另有 TWTR 退出样本 | 原始响应、PostgreSQL 备份、格式 2 快照、核对后的十进制 Parquet |
| [宏观与财报](expand_public.md) | 13 个 FRED 系列的 14,739 条版本，五家公司 FY2020–2024 | 历史版本 Parquet、80 份季度申报、逐项来源和五个未通过的公司年 |
| [家庭与机构](public_surveys.md) | SCF 2022 年 4,595 户，13F 2023 年第四季度申报批次的 2,886,468 条明细 | 官方 ZIP、五个插补版本的加权统计、逐份申报差异 |
| [成交与报价](taq_sample.md) | 2026-07-01 NYSE Daily TAQ 文件前缀，25 个共同代码 | 成交、NBBO、严格按先前报价匹配的三张 Parquet 表 |

这些来源的覆盖期和可得时点各自独立。不要把 2026 年的日内样本用于校准 2015–2024
年的历史成交，也不要用当前下载的家庭或机构数据回填历史信号。原件、备份和结果均留在
本地 Git 忽略目录，重放无需 API 凭据。

<a id="daily"></a>
## 日频样本和来源核对

本轮按[现有更新机制](tiingo.md#incremental-updates)规划。原研究数据库未启用，
在独立 PostgreSQL 16.16 实例还原本地三个原始响应批次后，顺序补齐下表。
每个区间请求元数据和价格各一次，起始间隔至少两秒，单次尝试，合计 40 次。
另有两次用于 TWTR。响应未提供可核实的账户剩余额度。行情元数据中的交易所仅用来分组，
单一版本无法还原历史交易场所变更、公司身份变更或原始到达时间。

| 供应商分组 | 代码 | 覆盖 |
| --- | --- | --- |
| XNAS | AAPL MSFT AMZN | 复用 2022–2024，仅补 2015–2021 |
| XNAS | CSCO INTC GILD SBUX COST QCOM PEP AMD AMGN | 2015–2024 |
| XNYS | JPM XOM PG JNJ KO CAT T DUK | 2015–2024 |

20 只股票各 2,516 个会话，合计 50,320 条，含复用的 2,259 条。
按共享 XNYS 日历均无缺行。对照原始响应保留 722 个现金分配字段非零日和 4 个
拆股系数非一日。零缺口只证明行覆盖，不能确认每项公司行为的经济含义。

在项目根目录安装 `.[research]`。本轮原始归档位于 `market_data/raw/tiingo` 和
`market_data/expansion/tiingo`。以下路径匹配本机单次导出，若有多份快照应指定其中一份。

```bash
base=market_data/expansion
.venv/bin/python examples/tiingo_history.py "$base"/snapshots/XNAS/snapshot-*
.venv/bin/python examples/tiingo_history.py "$base"/snapshots/XNYS/snapshot-*
```

[核验脚本](../examples/tiingo_history.py)逐项比对两个响应文件的摘要和元数据、
原始价量、现金分配和拆股系数。使用[十进制基准读取器](../src/qfe_infra/paper/reference.py)
独立解析 CSV。每个会话必须有已导入的源记录，重叠记录也须一致。输出新目录的
`summary.json` 与 `reviewed.parquet`，金额和比例使用 Decimal128(32,12)，
数量用 Int64，落盘后回读核对。哈希可检测文件变化，不能认证上游事实。

只有核对过的股票拆分才进入本轮十进制表。若系数或日期与下列清单不符，
整只股票保留在原始层，在 `held_for_review` 列出。此规则仅用于该批历史输入的事后质检。
用未来公司行为筛选样本会引入选择偏差，不能把这份名单用于推断历史可交易范围。

- [Starbucks](https://investor.starbucks.com/news/financial-releases/news-details/2015/Starbucks-Announces-2-for-1-Stock-Split-its-Sixth-Split-Since-Initial-Public-Offering/default.aspx) 2015-04-09 为 2 比 1，
  [Apple](https://investor.apple.com/dividend-history/) 2020-08-31 为 4 比 1，
  [Amazon](https://www.sec.gov/Archives/edgar/data/1018724/000110465922065872/tm2215904d1_8k.htm) 2022-06-06 为 20 比 1。
- T 在 2022-04-11 报告了 1.324 倍调整。[AT&T 公告](https://investors.att.com/resources/faqs)
  说明原股数量保持不变，每股另获 0.241917 股 WBD。现有同证券拆股记账无法表示这笔分派。
  完整 XNYS 快照和备份保留供应商字段。账户和因子复验使用另导出的七股快照，排除 T。

## 账户和统计复验

两个独立快照沿用 [Phase 23E](account_integrity.md) 的固定规则和
[Phase 25](reliability.md) 的 12 个候选、两个各 500 条路径的零假设。
以下命令全部离线，账户复验还需 `.[tools]`。

```bash
base=market_data/expansion
for snap in "$base"/snapshots/XNAS/snapshot-* "$base"/replay/XNYS/snapshot-*; do
    .venv/bin/python examples/account_integrity.py --snapshot "$snap"
    .venv/bin/python examples/search_reliability.py --snapshot "$snap"
done
```

| 组 | 账户核验行数 | 公司行为 | 最大净值误差（美元） | 验证期胜出项 | DSR | PBO |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| XNAS 12 股 | 30,192 | 405 | 1.02e−10 以内 | REV_5 | 0.204 | 0.471 |
| XNYS 7 股 | 17,612 | 280 | 1.90e−10 以内 | RISK_20 | 0.275 | 0.557 |

两组都在 `9635f58` 的计算代码上复验。十进制基准与本地模拟账本逐日精确相符，
各重接 10 次，重投的指令未重复成交。统计报告验证截止为 2022-12-28，
两组都复现 12/12，研究登记库中的最后五分之一保持封闭。对账另行读取了全期行情，
不能将同一历史视作全新盲测。结果不足以证明策略有效。

## 退出案例

另取 TWTR 自 2022-07-01 至 2022-11-04 共 89 个预期交易日。核对
[2021 年报](https://www.sec.gov/Archives/edgar/data/1418091/000141809122000029/twtr-20211231.htm)的代码和交易所。
[NYSE 通知](https://www.sec.gov/Archives/edgar/data/876661/000087666122000890/ruleprovisionnotice.htm)
区分 10 月 27 日合并、28 日开盘前停牌和 11 月 8 日计划摘牌。每股现金对价为
54.20 美元，不能用最后一根行情替代。按[申报日](https://www.sec.gov/Archives/edgar/data/876661/000087666122000890/0000876661-22-000890-index.html)
纽约日末代理发布与可得时间，沿用 [Phase 23D](historical_universe.md) 的次日规则。

```bash
base=market_data/expansion/exit
.venv/bin/python examples/historical_universe.py --snapshot "$base"/snapshot-* --history "$base/history.json"
```

成员资格仅指本例的单股名单。84 行全部映射，10 月 28 日有报价但总成交量为零，
其收盘不合格。停牌事实首次作用于 10 月 31 日，从当日起五个会话均缺行，不补价。
截至 27 日单独构建的面板与全期面板前缀一致。11 月 8 日单独检查事实状态，
在价格窗口之外，未模拟实际支付。此例不提供当年实时接收时间或开盘可成交性证据。

## 本地保存

本机索引 `market_data/expansion/catalog.json` 按用途列出相对仓库根目录的路径、
字节数和 SHA-256。账户复验使用 `replay` 下列出的两个快照。完整 XNYS 和 TWTR
单列在 `audit_only`，避免误作连续可交易样本。索引和数据一起保留在本地。

`market_data/expansion/pilot.pg_dump` 为本批独立 PostgreSQL 自定义格式备份，
含 24 个导入批次、21 个代码、50,404 条日线、726 个供应商事件记录和 80 份季度财报。
恢复到专用空库后，八张表的行数和排序后内容摘要均一致。恢复到空库可使用
`pg_restore --exit-on-error --no-owner --no-privileges -d "$EMPTY_DATABASE" market_data/expansion/pilot.pg_dump`。
备份中的 T、TWTR 和财报仍受上述使用限制。快照回放不需要恢复数据库。

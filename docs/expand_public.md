# 宏观历史版本与 SEC 财报核验

[离线入口](../examples/expand_public.py)使用 `.[research]`。默认从 `market_data`
下的 `105`、`economic` 和 `expansion/macro_sec` 读取[原始归档](real_data.md)。
每个请求必须恰好匹配一份参数和 SHA-256 都通过检查的归档。日期范围不同的旧样本
会保留。若同一请求有多个版本，可用 `--root` 指向只含所选版本的目录树。

```bash
.venv/bin/python -m examples.expand_public --dry-run
.venv/bin/python -m examples.expand_public
```

第一条列出可复用项和缺失项，不写文件。第二条只在全部归档就绪时离线运行。
只有显式追加 `--max-requests N` 且预算足以覆盖全部缺失项时才联网。
使用原有的 `FRED_API_KEY` 和 `SEC_USER_AGENT`，分别只访问对应提供方。
逐项归档，相邻请求之间等待一秒，遇到错误即停止。重跑会复用已完成的归档。
预算以单进程为单位。相同参数的再次下载可能产生不同的历史版本。

每次完成后打印新目录下的 `summary.json` 路径，含输入归档、下载时点、
覆盖统计、被隔离的公司年及输出摘要。原始响应、派生文件和报告均留在本机。

## 宏观窗口

`vintages.parquet` 保存 [Observation](../src/qfe_infra/datasets/macro.py) 的全部字段。
按提供方可得时间选取时，ALFRED 的日期在纽约次日零点生效。
使用 `vintage(..., local=True)` 另要求本地已收到该数据。两个口径不能混用。
历史实际金额和价格指数可能换基期，比较水平前须核对相应版本的计量口径。

| 序列 | 观测年份 | 频率 |
| --- | --- | --- |
| [GDP 增速、工业生产和非农就业](economics.md#14b--离线-gdp-研究) | 2010–2024 | 季、月 |
| [UNRATE](https://fred.stlouisfed.org/series/UNRATE)、[CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL)、[PCEPI](https://fred.stlouisfed.org/series/PCEPI) | 2010–2024 | 月 |
| [PCEC96](https://fred.stlouisfed.org/series/PCEC96)、[DSPIC96](https://fred.stlouisfed.org/series/DSPIC96)、[PSAVERT](https://fred.stlouisfed.org/series/PSAVERT)、[FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) | 2010–2024 | 月 |
| [MORTGAGE30US](https://fred.stlouisfed.org/series/MORTGAGE30US) | 2010–2024 | 周 |
| [DGS2](https://fred.stlouisfed.org/series/DGS2)、[DGS10](https://fred.stlouisfed.org/series/DGS10) | 2022–2024 | 日 |

2026-12-15 复用三份 GDP 研究归档，新增十份 FRED 归档。两项日频请求在
15 年窗口均返回 HTTP 400，改用三年窗口成功。连同下列四份新增 SEC 归档，
共发出 16 次提供方请求，14 次成功。日频序列的 2023-05-01 观测在
2023-05-05 12:00 UTC 的值与旧的单日归档一致。

13 个序列共 14,739 条版本记录。以 2023-07-02 00:00 UTC 为界，
按有效区间直接选出的 2,984 条记录和从完整历史按时点查询的记录一致。
截至 2025-03-31 23:59:59 UTC 有 4,026 个序列与观察期组合，其中 66 个
日频空值保留为缺失。前一截面中 1,072 项的值发生变化。两截面在本地接收
口径下均为空。另复跑原 GDP 研究，截断到 2021-07-02 的 134 条预测和
2,577 条训练记录与完整 264 条预测和 7,041 条训练记录的前缀逐字节相同。

## 财报范围与限制

复用 AAPL，另取 MSFT、AMZN、JPM 和 XOM 的 [Company Facts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)。
只核验 FY2020–2024，用发行人财历和原有 [USD 映射](../src/qfe_infra/datasets/providers/sec.py)。
`statements.csv` 可用 `read_statements` 读取，`filings.json` 保存来源标签、累计数和
用于拆分的先前申报。申报日按纽约当日结束估算，无法还原实际接收时刻。

25 个公司年中，20 个有四个可匹配的季度，共 80 份申报。逐项核对了 66 个
季度之和与年累计值。部分单季数由累计数差分得到，因此该核验只说明内部一致性。
例如 JPM 缺少可拆分的季度营收，AMZN 缺少当前映射下的资本开支。缺项不补零。
五个公司年保留原件，未写入标准季度表。

- AMZN FY2020 第二季度经营现金流直接披露额与累计差分相差 100 万美元。
- XOM FY2020–2023 的两种收入标签在相同期间给出不同金额，现有映射无法唯一取值。

这份年度筛选结果用于数据质量审计。按全年完整性决定年初的可投范围会引入未来信息。
用于交易信号时需从当时可得的申报单独构造样本，并处理缺项与修订。

# CE12 · 家庭调查中的资产负债敞口

对同一份[家庭金融调查归档](public_surveys.md)中的每户余额施加相同的利率变化与股票价格变化。
这项核验只做固定数量的机械重估，单独列示期内利息现金流和即时股价损益。
模型冲击如何改变这两个价格由 CE12 均衡计算决定。调查本身没有识别货币政策冲击、合同重定价时点或消费响应。

## 离线运行

```bash
.venv/bin/python -m examples.survey_exposure --scf-root market_data/expansion/survey \
    --as-of 2026-12-15T05:37:00Z --rate-change 0.0025 --equity-return -0.10
```

上例的截止时点适用于本机原归档。默认使用当前 UTC，读取前先检查归档版本、SHA-256 和本地接收时点。
本次使用[美联储 2022 SCF](https://www.federalreserve.gov/econres/scf_2022.htm)
2026-11-18 版的摘要，金额以 2025 年美元表示。它只描述一个修订版的历史截面。
脚本只读取 SCF，无需 13F、网络或 Julia。在 Python 中将核验过的打开的 ZIP 传给
[`survey_exposure(archive, *, rate_change, equity_return)`](../src/qfe_infra/economics/survey_exposure.py)。
合成及模型情景均不把一个模型期换算为年或季度。

## 暴露与假设

[美联储构造程序](https://www.federalreserve.gov/econres/files/bulletin.macro.txt)定义了下列变量和财富组。
调查提供的余额和分类含插补值，EQUITY 还含估算的间接持股。所有组使用相同的简单股价收益率
`equity_return` 和单期名义利率绝对变化 `rate_change`。传入模型结果时应使用内生价格变化，
不能把政策方程里的对数冲击直接当作实际利率差。

| 输出 | 每户计算 | 情景假设 |
| --- | --- | --- |
| `rate_cashflow` | Δi × (LIQ − CCBAL − HELOC) | 交易账户余额、信用卡余额及房屋净值信用额度已用余额均对本期利率变化完全传导 |
| `all_debt_cashflow` | Δi × (LIQ − DEBT) | 反事实地令全部负债重设利率，检验口径敏感性 |
| `rate_loss_share` | 窄口径净利息变动小于零的指示量 | 反映同一组内的异质性 |
| `equity_revaluation` | 股价收益率 × EQUITY | 全部直接和间接股票敞口按相同比例变动 |
| `direct_revaluation` | 股价收益率 × STOCKS | 仅对直接持有的股票重估 |
| `marked_networth` | NETWORTH + equity_revaluation | 固定债务本金，不加入期内利息 |

两种利息方案和两种股价方案分别互为敏感性对照，不叠加。真实调查没有提供每笔存贷款的利率传导系数。
[交易账户](https://www.federalreserve.gov/econres/files/Networth%20Flowchart.pdf)
包括可能不计息的余额。22,975 行中有一行 LIQ 与 EQUITY 合计超过 ASSET 的数值容差，
保留计数，不把这两种口径当作互斥资产相加。

## 分组与加总

按调查给定的 NWCAT 分组，1 至 5 对应净资产的 0–25、25–50、50–75、75–90 和 90–100 百分位。
每个插补版本保持各户原组别和权重，冲击后不重新排序。
[分版本加权](https://www.federalreserve.gov/econres/scf_faqs.htm)后等权平均五个点估计。
`implicates.csv` 给出每个版本的五组与总体，`wealth.csv` 给出跨版本平均。
`share` 为人口权重份额。普通金额列为组内户均值，`_contribution` 列在每个版本内
先乘当版组权重份额再跨版本平均，因此可直接相加还原全体户均值。
分别平均的组份额和组均值的乘积一般无法满足这个恒等式。

本机独立情景中令单期利率增加 25 个基点，另令股票价格下降 10%。
窄口径利息变动户均 **+156.61 美元**，其中 18.50% 的加权家庭净利息减少。
全债务重定价假设下户均变动为 **−178.69 美元**。全部股票重估户均 −31,063.65 美元，
只计直接持股为 −9,201.91 美元。第 5 组占全部股票重估损失的 81.70%。
上述默认参数是人为设置的压力测试，未使用政策模型的内生价格结果。

各版本分组贡献与直接加权、加权余额乘共同冲击之间的最大差为 2.33e−10 美元以内，
预设容差为 1e−7 美元，分组质量误差上限 1e−12。另用标准库 CSV 与 Decimal
逐行独立重算五组及总体的变动和重估后净资产，金额最大差低于 1.4e−10 美元
（NumPy 2.5.3、pandas 3.0.6）。未估计抽样误差、组间因果效应或福利损失。

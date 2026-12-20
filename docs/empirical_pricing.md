# Phase 24 · 广截面组合与样本外风险价格

在共同留出的 49 个行业上，市场模型的月度定价误差为 **20.52 bp**，另加 SMB、HML
后为 **24.70 bp**。三因子减市场模型的差是 +4.18 bp，配对 95% 区间为
[−4.19, +8.69] bp。这个样本没有提供增量定价改善的明确证据。

## 离线复现

从项目根目录使用 `.[econometrics,research]` 环境。默认运行可核对真值的合成样本。
历史模式读取本地 ZIP。下列第二条命令包含额外的日频对照，只有月度归档时可省略
`--daily-audit`。命令打印新建的 `summary.json` 路径。

```bash
.venv/bin/python examples/empirical_pricing.py
.venv/bin/python examples/empirical_pricing.py --french market_data/french_24 --daily-audit
.venv/bin/python examples/empirical_pricing.py --french market_data/french_24 --end 2000-12
```

从 [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
获取以下美国组合文件，原样保存到同一个本地目录。首四个必需。程序不联网。
表内为本次归档 SHA-256 前 12 位，报告保留完整摘要、文件长度、代码摘要和库版本。

| 用途 | 官方 CSV ZIP | SHA-256 前缀 |
| --- | --- | --- |
| 已发布因子与 RF | [F-F_Research_Data_Factors_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip) | `f1a8f8fbe751` |
| 复原两条多空因子 | [6_Portfolios_2x3_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/6_Portfolios_2x3_CSV.zip) | `9b2df595953a` |
| 风险价格训练及年度参考 | [25_Portfolios_5x5_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip) | `2620276e6c6b` |
| 留出行业 | [49_Industry_Portfolios_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip) | `13935b0f6e09` |
| 日频诊断 | [6_Portfolios_2x3_daily_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/6_Portfolios_2x3_daily_CSV.zip) | `4cd6e9aa63b9` |

[读取器](../src/qfe_infra/asset_pricing/french.py)要求各文件声明相同的 CRSP 版本。
本次均为 **202610**。只选含分红的价值加权收益表，百分数除以 100，先把 −99.99
和 −999 识别为缺失，不填零。月份用 UTC 月末零点标记，代表整月收益。
训练组合和因子需要完整窗口，缺月、重月、混合版本或不匹配的年度参考会失败。

该库[每次更新均重建历史](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)。
2025 年 1 月发布起改用 CIZ，月度收益基于日复利和除息日再投资。
本研究是**固定单一版本的滚动回测**。即使截止于 2024 年末，仍使用后来修订的历史。
一个整月的发布滞后是显式假设，没有恢复逐月初发版本。重复下载可能更换版本。
[历史归档说明](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/six_portfolios_archive.html)
可用于核查不同批次的覆盖，不能用当下的版本替代真实的历史接收日志。

## 预设组合与核验

- [2×3 组合](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/six_portfolios.html)
  采用 NYSE 规模中位数、账面市值比 30% 与 70% 分位，
  [5×5 组合](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/tw_5_ports.html)
  两个维度都按 NYSE 五分位。每年 6 月末根据当时规模、上个日历年结束的财年账面权益和
  上年 12 月市值分组，随后从 7 月持有到次年 6 月。这里直接使用已发布组合，无个股层面的独立排序。
- 年度参考组合在每年年初向 25 个 5×5 组合各投 1/25，年内按各自月总收益复利，
  不在组合之间重新平衡。完整日历年逐腿对照同文件的独立年度表，再比较 25 腿平均值。
  用月率上下各 0.0000005 复利，并为年率另留相同半单位的舍入空间。每条腿均须通过。
  1964–2024 年共 61 个完整年度，1,525 条腿均在区间内，最大绝对差 0.03975 bp，
  参考组合最大绝对差 0.00685 bp。1963 年下半年只参与月度估计。
- [三因子定义](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html)
  给出六个组合的权重。SMB 为小盘三腿均值减大盘三腿均值。HML 为高账面市值比两腿均值
  减低比率两腿均值。每个多空组合两侧各为一个单位，无须再扣 RF。
  六腿月表的精度为百分数四位，官方因子为两位。容差为 0.50 + 2 × 0.005 = 0.51 bp。
  738 月的两条重构因子最大绝对差各 0.50 bp。实际定价用重构值。
- 附加日频诊断把同版六腿的 15,481 个交易日按月复利，对日表百分数两位和月表四位
  分别施加半单位舍入区间。4,428 个组合月中 **60 个超出区间**，最大差 61.145 bp。
  超界项分布在 48 个月，最大偏差来自 1998 年 10 月的 ME2 BM2 组合。仅靠数值舍入
  解释不了这些差异。保留逐项误差，不据此替换月表、删除样本或修改主比较。
  这里的参考组合和因子核对均使用同源资料，不能排除共同的数据错误。

## 风险价格与评分日历

[滚动估计](../src/qfe_infra/asset_pricing/empirical.py)复用
[Phase 12](asset_pricing.md) 的两步估计和秩检查，遵循
[Fama–MacBeth 截面回归](https://www.journals.uchicago.edu/doi/pdfplus/10.1086/260061)
的逐期定价思路。研究问题是新增的规模与价值风险价格能否降低后续行业组合的定价误差。

1. 25 个规模与账面市值比组合用于估计截面价格。
   [49 个行业组合](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html)
   每年 6 月末按四位 SIC 分类，只用自身过去的收益估计暴露，始终不参加风险价格回归。
   两组总收益均减去同月 RF。按[官方说明](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html)，
   一月期国库券序列截至 2024 年 5 月来自 Ibbotson，随后为 ICE BofA 指数。
   Mkt-RF 已扣除该项。两种模型都不再重复扣除。不同组合可能持有相同股票。
2. 用连续 60 个月的已实现因子和组合超额收益估计含截距的时序 OLS。
   在每个训练月 u，用截至 u−1 月的 β 对 u 月超额收益做截面 OLS，约束零 β 超额收益为零。
   这得到当月风险价格 λ。时序截距不进入预测。
3. 在 t−1 月末形成 t 月预测。默认只使用截至 t−2 月的资料。
   把最近 60 个已成熟的 λ 取平均，与截至 t−2 月的行业 β 做内积。
   因子和模型规则固定，β 和风险价格随窗口更新。
   共同评分月三因子风险价格预测均值为 56.40、14.60 和 28.52 bp/月。
4. 先发布各行业预测，随后合并实际收益。行业历史缺值令该窗口的 β 不可用，
   不跳过缺失月份向前拼接。两个模型只在所有行业均有预测及实际值的共同月份评分。
   逐期记录剔除原因和未评分的预测，以便核查是否先按未来结果选样。
5. 主指标先对每个行业取实际超额收益减预测的时间均值，再对这 49 个均值取均方根。
   辅助指标对所有逐月误差直接取均方根，包含不可预测冲击。单位为月收益小数。
   差值均按三因子减市场模型，负值表示定价改善。

1963 年 7 月至 2024 年 12 月共 738 月。行业表有 96 个缺失单元。
两个 60 月窗口加一个发布间隔消耗 121 月。1973 年 8 月起有 617 个候选月、
30,233 个行业月。12 个行业月缺历史 β，按共同月份再排除 576 个行业月。
从 1974 年 8 月起共 605 个月、29,645 个行业月纳入比较。
截至 2000 年 12 月独立重建，329 个候选月的估计时钟、留出 β、两模型预测风险价格与
逐行业预测均与全样本前缀精确一致。

按 [Politis–Romano 循环区块法](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)
对候选日历抽取连续 12 个月，保留两模型与所有行业的配对，再应用原有缺失掩码。
种子 2401，2,000 次，逐次重算两种误差差值，报告 2.5% 和 97.5% 分位。

| 误差，月 bp | 市场 | 三因子 | 差值 | 配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 行业平均误差的均方根 | 20.522 | 24.699 | +4.177 | [−4.189, +8.694] |
| 逐月收益预测误差的均方根 | 682.082 | 682.492 | +0.411 | [−0.756, +1.618] |

改用 60 或 120 月区块，主指标区间分别为 [−4.634, +10.652]、
[−4.350, +9.937] bp。区间以实际产生的预测路径为条件，没有重新拟合估计器，
未消除 β 测量误差或修正多模型选择。窗口重叠、弱识别和跨时期结构变化都会影响推断。
没有计入交易成本、可实施的换仓时差或做空限制，不能据此推断可交易利润。

### 发布时间敏感性

另用 `--release-gap 0`、`1` 和 `2` 检查发布时间假设。先在各自的
`forecasts.csv` 中选取 `scored` 行，再按目标月、行业取三次运行的交集。
共同样本有 604 个月、29,596 个行业月。下表单位为基点/月，第三列减第二列为增量。

| 最晚观测 | 市场模型 | 三因子 | 增量 |
| --- | ---: | ---: | ---: |
| t−1 | 21.072 | 25.275 | +4.202 |
| t−2 | 21.177 | 25.445 | +4.268 |
| t−3 | 21.284 | 25.615 | +4.330 |

增量在舍入前计算。交集比主比较少一个月，默认滞后的误差随评分样本改变。
这项事后诊断只检查误差方向，不以误差最小的滞后替换主设定。
零间隔假设上月收益在该月末立即可见，不能证明真实发布时点满足这一假设。

## API 与证据

- `read_french(root, start="1963-07", end="2024-12", daily=True)` 返回
  `MonthlySample`。传给 `run_empirical(sample)`，再用 `save_empirical(study, root)`
  保存。默认输出目录为 `outputs/empirical_pricing`。
- 自有月度超额收益可直接调用 `paired_pricing(training_excess, test_excess, factors,`
  `baseline=("Mkt-RF",), design=Design(), as_of=cutoff)`。期末标签需为 UTC 月末零点，
  三个表的列名互不重叠。测试资产允许缺失。默认市场与全部因子比较。
- `summary.json` 留存口径、样本损耗、误差区间和输入身份。`reference*.csv`、
  `factor_differences.csv`、可选的 `daily_differences.csv` 核查复现结果。
  `calendar.csv`、`forecasts.csv`、`pricing_errors.csv` 记录实际比较。
  两模型各自导出行业 β、风险价格预测、训练截面和截面系数均值的 HAC 推断，
  默认 Bartlett 11 阶。HAC 表仅作回顾性诊断，不参与预测。
- 合成验证使用 25 个训练组合与 49 个测试组合，种子 2400。
  三个周期冲击在完整 60 月均值为零，真实价格为 50、20、30 bp/月。
  180 个目标月中最大风险价格误差为 5.25×10⁻¹⁷，三因子主指标低于 10⁻¹⁴。
  [故障测试](../tests/test_empirical_pricing.py)另用手工正规方程验证两步估计，
  并检查混合版本、错月、秩不足、迟到修订、留出数据隔离、缺失损耗与配对重抽。

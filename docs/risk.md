# Phase 10 组合风险与权重优化

## 10A 收益矩阵和协方差

```python
from qfe_infra.risk import estimate_risk
risk = estimate_risk(panel, as_of=day, window=60, minimum=40, half_life=20,
                     shrinkage=.1, periods=252)
print(risk.coverage, risk.effective_samples)
```

复用 MarketPanel 的分红拆股日收益，仅使用截至信号收盘的最近 window 个会话。
symbols 可指定候选顺序。先剔除当日不合格或观测不足的股票，再取其余股票共同有效的日期。
缺失不补零，共同样本不足则报错。历史只要求存在可计算的价格收益，允许入池前的价格。
默认等权，可设按交易会话衰减的半衰期。归一化权重 p 下，以 1−Σp² 修正加权协方差，
有效样本数为 1/Σp²。按 periods 年化后向对角矩阵收缩，0 保留样本协方差，1 消除相关项。

## 10B 风险暴露与分解

`attribute(covariance, weights, exposures=loadings, benchmark=reference)` 使用与矩阵轴
同序的股票权重 Series。现金为剩余权重，假设现金波动为零。可选 loadings 为逐股行业哑变量、
风格等当时已知的暴露矩阵，组合暴露为各列的持仓加权和。可选参考组合用于计算事前年化跟踪
误差和相对该组合的 beta。单股边际波动为 (Σw)ᵢ / σ，乘以权重得到波动贡献，允许为负，
加总等于组合波动 σ。零波动时贡献为零，边际值与贡献占比未定义。

## 10C–10D 权重优化

使用项目可选依赖 `.[risk]` 或 `.[ml]`。优化器用 SciPy SLSQP。

```python
from qfe_infra.risk.optimizer import Limits, optimize
limits = Limits(budget=.9, max_weight=.3)
weights = optimize(risk.covariance, method="min_variance", limits=limits)
```

- min_variance 最小化年化方差，允许半正定矩阵。
- risk_parity 最小化组合波动的对数减个股权重的平均对数，需要正定协方差。
  自由内点解等分风险贡献，约束绑定时贡献可能不同。
- mean_variance 接收同序年化预期收益 Series 作为 expected，最大化预期收益减去
  risk_aversion × 年化方差 / 2。风险厌恶系数须为正。

仅做多，权重合计固定为 budget。预算和单股上限无法同时满足时拒绝出单。

## 10E 联合约束

Limits 还可设 max_sector（任一行业占净值上限）、max_volatility（目标组合年化波动上限）
及 max_turnover（买入和卖出两侧取大）。行业限制要求 sectors 为截至当时可知且与矩阵同序的
行业 Series。换手约束需要 current 为收盘实际持仓权重，含所有候选，额外持仓按全部退出计。
现金建仓也计换手，固定预算不可行时抛出异常。求解器用非负辅助变量逐股覆盖买入变化，
求解后按真实权重变化复核。持仓、行业和风险限制作用于目标权重，整手、费用、停牌、
开盘跳空和订单取消均可导致实际组合偏离目标。

## 10F 样本外预测与事件驱动回放

```python
from qfe_infra.risk.replay import replay_optimized
study = replay_optimized(config, run, engine, method="mean_variance",
                         limits=Limits(budget=.9, max_weight=.15, max_turnover=.25),
                         window=60, minimum=40, half_life=20, risk_aversion=5)
```

使用 [Phase 8](ml.md) 的 union 配置、滚动预测和原始因子引擎。
验证模型与预测后，仅在调仓收盘计算风险，按当时可预测且满足历史要求的股票优化。
预测按 periods_per_year / horizon 线性折算成年化收益，这是一种近似。
风险使用收盘到收盘收益，预测标签为开盘到开盘毛收益。可选 sectors 为与面板日期和股票
完全同序的历史行业表，仅读取决策日一行，不对未知行业自动填充。

Use actual closing positions after opening fills and corporate actions.
Apply the tighter of the account and optimizer turnover limits. Starting
from cash, cap exposure at the smaller of the budget and the sum of
permitted turnover and the weight that can be retained after required
exits, single-name limits and sector limits.

In [the development checkout](integrated_investment.md), an empty forecast
cross-section records `ABSTAIN` and leaves holdings intact. Turnover is
zero and volatility is unavailable if the account is invested. Earlier
versions targeted cash on these dates. On dates with forecasts, ineligible
holdings can still require an exit. Insufficient shared history or
infeasible constraints stop the replay.

Orders use the account's lot and fee rules and trade at a later open.
`decisions` records targets and planned and realized turnover. `assets`
records opening weights, forecasts, target weights and contributions to risk.

## 10G 六账户比较和事后归因

从根目录使用已安装 ml 依赖的环境。以下配置用固定种子生成 30 只股票、600 个工作日，
模拟五个行业。可添加 `--demo-statements` 联合验证财报因子。

```bash
.venv/bin/python examples/compare_models.py --risk --max-sector .35 \
    --max-volatility .2 --output-dir outputs/risk
```

`--risk-window` 和 `--risk-minimum` 分别为风险估计窗口和最小样本数（默认 60、40），
独立于模型重训的 `--window`。默认风险厌恶系数 5，半衰期 20 个会话，对角收缩 10%。
真实行情使用 `--snapshot`。若指定行业上限，需提供 `--sector-history` CSV，首列
datetime 为 UTC 会话标签，股票列与面板同序，每个会话一行。必须使用当时已知的行业分类。
示例不会对真实股票自动编造行业或把最新分类回填到过去。

```python
from qfe_infra.risk.study import compare_risk
from qfe_infra.risk.report import save_risk_study
study = compare_risk(config, run, engine, weights={"REV_5": 1}, k=5,
                     limits=Limits(budget=.9, max_weight=.2), half_life=20)
folder = save_risk_study(study, "outputs/risk", source="合成验证")
```

六账户共用样本外区间、日历、频率、资金和执行成本。例子中预算为 90%，单股目标上限
20%，单次计划换手上限 25%。预测 Top-K、固定因子 Top-K、全部合格股票等权沿用原有构建规则。
三种优化方法共用可预测且风险历史足够的候选，只有均值方差使用预测值决定权重。
行业和目标年化波动上限仅约束优化账户。参考策略的目标可能因换手上限而分多次执行。

打开 report.html 对比表现。各优化子目录的 decisions.csv 记录决策和执行，assets.csv
包含逐股风险贡献，summary.json 保存配置，references/ 含预测归档和参考账户。
realized.csv 汇总六账户的逐股净损益、累计收益贡献和实现波动贡献。按每日市值变动加现金
分红、减净买入成交额和佣金还原损益，成交价已含滑点。逐日核对账户净值变动后，
除以前一日总净值得到日收益贡献。该序列与账户日收益的样本协方差乘年化期数、
再除以账户年化波动，得到单股实现波动贡献。贡献加总等于账户年化波动，
样本不足或总波动为零时留空。事前目标风险与事后账本归因分开报告。

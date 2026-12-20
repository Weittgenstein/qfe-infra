# Phase 25 · 固定候选族的统计可靠性

在同一验证段挑出 Sharpe 最高的策略，再用单策略门槛判断它，会忽略筛选过程。
这里把[阶段 13 的试验登记](experiments.md)、[统计核与参考公式](search_diagnostics.md)和
可复核的开盘收益序列连起来。只研究固定候选族的验证表现。

## 离线运行

使用 `.[research]`。以下命令依次在合成样本上登记、冻结，再对本地快照作独立演示。

```bash
py=.venv/bin/python
"$py" examples/search_reliability.py --declare-only
"$py" examples/search_reliability.py
"$py" examples/search_reliability.py --snapshot market_data/snapshots/snapshot-xr6p5un6
```

默认将前 40% 会话用于训练，中间 40% 用于验证，剩余部分封闭。合成数据有
12 只股票、600 个工作日，种子 42。两个示例均登记 REV_5、MOM_20、五档波动率和
五档线性衰减收益，窗口为 3、5、10、20、40。第一列 REV_5 是固定的正序比较基准。
样本、公式、成本、假设、模拟次数或实现版本变化会改变登记 ID。

可用 Python 显式分离登记、运行和历史查验。这里的 `panel` 是已加载的 MarketPanel。

```python
from qfe_infra.experiments import Registry, FactorTrial
from qfe_infra.experiments.reliability import ReliabilityPlan, declare, freeze, verify_frozen

db = Registry("outputs/reliability")
key = declare(db, panel, [FactorTrial("REV_5", 1), FactorTrial("MOM_20", 1)],
              hypothesis="Positive validation Sharpe after fixed costs",
              train_end=panel.sessions[239], validation_end=panel.sessions[479],
              plan=ReliabilityPlan(paths=500))
folder = freeze(db, key)
report = verify_frozen(db, key, expected_sha256=folder.name)
```

## 时间边界和记录

- [登记入口](../src/qfe_infra/experiments/reliability.py)先固定 2 至 512 个不同名字的因子、
  共同期限 h、完整试验数、验证日程摘要和两个零假设。每个假设下重新做全族筛选。
  接受附加的 JSON 预注册文件。固定族之外的人工试错和跨登记搜索不在校正范围内。
- 受信任的数据加载器会读取本地源文件。研究库仅归档截至验证末日的字段值，
  后续只保留日历和源文件元数据。已有历史样本可能曾被其他实验使用。
  本流程无法把已知的历史数据变成全新留出样本。
- 在 t 收盘按当时可见信号分组。最高组等权，t+1 开盘买入，t+h+1 开盘退出，
  计入期间拆股和现金分红。每期扣完整往返成本，默认 10 bp，现金基准为零。
  这是研究组合的单期净收益，未模拟成交容量、资金约束与账户账本。
- 切分处清除跨界标签，默认另隔离两会话。自首个合格验证信号起每 h 个会话取样，
  不因缺失移动日程。按到期日索引。日期、覆盖、有限性、候选成功状态或重放不符时
  停止出分，保留失败记录。所有候选使用第一次完整尝试。
- 全段 Sharpe 与 CSCV 使用事后信息。正序对照单列，按半窗滚动重选，拟合结尾另清除
  `ceil((embargo + 2) / h)` 个收益观测，确保所有已知标签早于下一测试块的首个信号。
  等长分块丢弃的头部余数只影响分块结果，完整样本仍用于 DSR。
- 在 `reliability/<实验 ID>/<清单 SHA-256>/` 查阅日程、收益矩阵、逐候选统计、
  各分割、正序对照、每条零假设路径和 `summary.json`。发布时登记库存入唯一清单摘要，
  重复冻结会核对登记、原始表、重放及报告。跨任务使用时另保存外部摘要。
  本地散列检查依赖可信的登记库或外部摘要，不能防止二者同时被改写。
  此报告没有开启阶段 13 留出集的权限。

## 2026-12-15 离线复核

环境为 Python 3.12.3、NumPy 2.5.3、pandas 3.0.6、PyArrow 26.0.1。
使用 8 个时间块、70 个对称分割、5 阶 Bartlett 核，夏普比率按单期报告。

| 样本 | 验证期数 | 最高者 | Sharpe | PSR | DSR | HAC 敏感性 | 联合敏感性 | PBO |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 合成 | 236 | MOM_20 | 0.0181 | 0.6094 | 0.2277 | 0.2083 | 0.2237 | 0.2857 |
| 三股历史快照 | 297 | RISK_40 | 0.0858 | 0.9365 | 0.6260 | 0.6488 | 0.7680 | 0.1143 |

历史快照的验证截止于 2024-05-24，三个存续标的每期只选一只。候选收益平均相关
0.668，存在明显的共同市场暴露和幸存者偏差。这些结果不足以支持策略有效性。

以下按合成设计的 236 期、12 列生成零均值高斯路径，独立情形种子 2501，
相关情形种子 2502。每个数字表示 500 条独立路径中，胜出候选的相应统计量
达到 0.95 的次数，括号内为误报率的 95% Wilson 区间。

| 路径 | PSR | DSR | 联合敏感性 |
| --- | ---: | ---: | ---: |
| 独立 | 226 (40.89%–49.58%) | 0 (0%–0.76%) | 5 (0.43%–2.32%) |
| 同期相关 0.5，AR(1) 系数 0.3 | 242 (44.05%–52.78%) | 29 (4.07%–8.21%) | 23 (3.08%–6.81%) |

独立高斯近似下，至少一次越过单侧 5% 门槛的概率为 `1 − 0.95^12 ≈ 46%`，
与未校正的模拟相符。DSR 的经验误报率随依赖结构改变。零次越界仍有模拟误差，
这些诊断不保证在其他分布下控制家族错误率，也不能替代独立检验。

### 追加的模拟精度检查

首轮独立路径中，500 次没有出现 DSR 越界。为区分小概率与零概率，
另换种子各模拟 10,000 次。保持 236 期、12 个候选、8 块、4 期正序间隔、
5 阶带宽及 0.05 门槛不变。以下为补充模拟，未改变前述登记、原报告或评价门槛。

| ρ | AR | 种子 | PSR 越界 | DSR 越界及 95% Wilson 区间 | HAC 越界 | 联合敏感性越界 | 平均 PBO |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 25011 | 45.65% | 0.09% (0.05%–0.17%) | 0.15% | 1.01% | 0.5032 |
| 0.5 | 0.3 | 25012 | 46.96% | 6.31% (5.85%–6.80%) | 2.86% | 4.10% | 0.4922 |

在指定的相关路径下，主 DSR 的误报率区间超过了名义 5%。区间只衡量给定数据生成过程
下的蒙特卡洛误差，未覆盖真实收益分布的不确定性。不能据此挑选最接近 5% 的方法，
再对同一批数据声称检验有效。

```python
from qfe_infra.experiments.diagnostics import calibrate

for seed, rho, ar in [(25011, 0., 0.), (25012, .5, .3)]:
    check = calibrate(periods=236, candidates=12, trials=12, paths=10000, seed=seed,
                      rho=rho, ar=ar, blocks=8, embargo=4, lags=5, alpha=.05)
    print(check["mean_pbo"], check["rates"])
```

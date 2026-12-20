# Phase 14 · 宏观与微观经济学

14A–14E 已在 Python 中实现。下文的[计算经济学工具选型](#计算经济学工具选型)
用于规划结构模型研究。现有预测、政策响应和投资者需求研究均可独立运行，无需 Julia。

[第二轮 CE9–CE14](roadmap.md#computational-economics-with-julia)已实现
[企业投资和融资约束](investment.md)、[资产需求和资金流](asset_demand.md)、
[信息不对称与流动性](liquidity.md)、[宏观金融](macro_finance.md)和
[结构推断与区间覆盖](structural_inference.md)，以及[冻结预测的实证比较](empirical_validation.md)。
复用 14E 的时点持仓与识别诊断，CE6 的估计检验，
以及 CE7–CE8 的市场出清与偏离检验。以相同的历史信息和损失日期比较结构模型与简化模型，
分别报告经济机制、识别强度、数值误差和样本外表现。

## 14A · 逐次发布的混频预测

`qfe_infra.economics.replay_nowcast` 接受[带版本的 Observation](real_data.md#eh--宏观数据利率与公告)、
正值月频水平序列名 `monthly`、季度增速序列名 `target`、事先指定的首发覆盖区间
`first_quarter` 至 `last_quarter` 和带时区的研究截止点 `as_of`。观察期统一标记期初，
只接收期末之后可见的记录。使用公告与供应商可得时间的较晚者，重建供应商历史，
不要求研究者当时已下载。每个时点先原子地应用所有更新与失效，再预测最后已发布季度的下一季。
若目标历史断档，不回填预测。每季只锁定第一次可见的非空值，供后续训练和评分共用。
必须事先确认原始版本覆盖，否则首个归档值可能已经修订。

月度观测为相邻月份的对数差分，缺月不跨越。每次用当时版本中目标季之前的月度样本
分别估计均值和样本标准差。假设标准化增长率同向加载于共同因子，载荷固定为 1，
测量误差独立且方差为 1。因子为零均值平稳高斯 AR(1)，默认持续性 0.6，创新方差
为 1−ρ²，初始方差为 1。`filter_factor` 只做前向更新，缺测月仅预测。最近有观测
月份的后验负值概率超过一半标为 weak，否则为 strong。它描述相对该次估计均值的
状态，不对应官方衰退日期。滤波方差未包括参数不确定性。

季度信号是季内三个月滤波均值的平均，未到月份按状态方程递推。用带截距的最小二乘
桥接至季度增速。只用已成熟且三个月各至少有一条有效测量的历史季度，默认至少 12 季。
同一训练样本的目标均值是基线。各次重估可利用当时已经收到的历史修订。
`changes` 给出每个时点的变动及版本来源，`forecasts` 记录配对预测、训练边界、
状态和同季预测变化，`scores` 仅含截止时已成熟的配对结果。变化包含参数重估和修订，
不能直接解释为某条新闻的因果效应。模型参考[纽约联储对混频滤波的说明](https://www.newyorkfed.org/research/policy/nowcast/)，
这里采用固定参数的单因子和独立桥接方程。

## 14B · 离线 GDP 研究

安装 `.[econometrics]` 后在项目根目录运行。第二条命令的变量分别指向三个本地
[FRED 归档](real_data.md#eh--宏观数据利率与公告)目录。两种模式均不联网。

```bash
.venv/bin/python examples/nowcast.py
.venv/bin/python examples/nowcast.py --fred "$GDP_GROWTH" "$INDPRO" "$PAYEMS"
```

若本地缺少归档，对缺失的序列各运行一次下面的命令，将 SERIES 替换为对应代码。
每次执行会联网并打印新目录。

```bash
.venv/bin/python -m examples.economic_data fred SERIES 2010-01-01 2024-12-31 2010-01-01 2025-03-31
```

目标是 [A191RL1Q225SBEA](https://fred.stlouisfed.org/series/A191RL1Q225SBEA)
实际 GDP 季环比折年增速，单位为百分数。月度输入是季调后的
[工业生产指数](https://fred.stlouisfed.org/series/INDPRO)和
[非农就业人数](https://fred.stlouisfed.org/series/PAYEMS)。版本采用纽约次日零点，
不能据此模拟发布瞬间的成交。归档中 2014 年 9 月集中补录此前的 GDP 增速，
故目标窗口为 2014Q3 至 2024Q4，首个样本外季度为 2017Q3。
`--as-of` 默认为 2025-03-31T23:59:59Z。每次写入新目录，包含来源、规则和误差
汇总 summary.json，以及 changes、training、forecasts、scores 和 last_per_quarter 五张 CSV。
training 以预测时点和训练季度为键，包含当时重建的季度信号、已成熟的初值、可得时点、
版本与来源。按 as_of 分组，用 signal 加截距回归 value 可复核每次估计，
组内 value 的均值可复核基线。
保留尚未成熟的预测。季度末次预测是事后按目标分组的评价口径，不能用于预判下一次公告时间。

2026-12-13 在线补取上述三个序列后离线重放，共 4,324 条版本记录。按 2021-07-02
00:00 UTC 截断重建，前 134 条预测与 2,577 行训练记录均与完整回放逐字节一致。
用完整的 7,041 行训练记录独立复算全部 264 次回归及基线，最大绝对误差低于 1e−10。
下表为 2017Q3 至 2024Q4 的
平均绝对误差和均方根误差，单位为百分点。

| 口径 | 配对数 | 模型 MAE | 基线 MAE | 模型 RMSE | 基线 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 所有更新 | 264 | 4.689 | 3.816 | 15.782 | 9.098 |
| 每季最后一次 | 30 | 3.050 | 3.802 | 5.250 | 9.020 |

各季末次的绝对误差差值按四季循环区块重抽 2,000 次，种子 14，
均值为 −0.752，95% 百分位区间 [−3.208, 0.965]。季度少且有结构突变，
区间只作敏感性诊断。同季多次预测共用一个目标，不能当作独立样本。
2020Q2 的四次原始线性预测突破 −100% 下界。事后另报截断的 floor_forecast，
全更新 MAE 为 3.924，仍高于基线。原始结果完整保留。种子 1401 的合成研究另有
360 对预测，仅检验工作流。以上结果没有识别政策冲击，也没有检验交易收益。

## 14C · 政策意外与状态依赖响应

`qfe_infra.economics.policy.policy_responses` 用[公告日历](real_data.md#eh--宏观数据利率与公告)
和[局部投影](econometrics.md)估计条件响应。传入按真实收盘时刻索引的结果序列、
单个政策序列的完整首次公告、预期快照及 14A 的 forecasts。示例见[合成检验](../tests/test_policy.py)。

```python
from qfe_infra.economics.policy import policy_responses

study = policy_responses(outcome, events, estimates, nowcast.forecasts,
                         as_of=cutoff, max_horizon=5, lags=2, bandwidth=10,
                         identification="Descriptive conditional responses only")
```

- 首个收盘仅建立初始状态。之后每个收盘用**前一收盘**已经可见的最近状态。
  检查 sample.state_at 的时效性。提供者须保证整段公告、交易日与状态历史完整。
  仅非公告日的意外默认为零。缺预期、精确发布时间缺失、预期污染、
  同日多次发布或供应商延迟跨过首个受影响收盘均拒绝。
- 公告值和预期都以基点给出。announcements 保存原值、公告前最后预期、时钟及来源。
  responses 为意外上调 25 bp 对第 h 个会话结果水平的响应，沿用结果单位。
  回归含状态截距差、冲击和交互项，以及共同的结果和冲击滞后项。
  更换参照组直接取得两组斜率与 HAC 标准误。置信区间逐点计算。
- **识别假设单独记录。** 若要作因果解释，须论证给定前定状态和控制变量后，
  意外与潜在响应误差正交，无提前反应、预期测量偏差和同期混杂。
  [央行信息效应](https://pubs.aeaweb.org/doi/10.1257/mac.20180090)可能使利率意外
  同时包含经济前景新闻。默认研究解释为条件关联。当前只验证了合成冲击，
  未将日期精度的 ALFRED 版本充作高频货币政策冲击。

## 14D · 企业定价能力的会计代理

沿用 [SEC 示例](real_data.md#bd--证券历史sec-与估值)的实际财季边界、归档与原始行情面板。

```python
from qfe_infra.datasets.providers.sec import fiscal_year
from qfe_infra.economics.firms import firm_margins

rows, trace = fiscal_year(path, "AAPL", 2023, date(2022, 9, 25), ends, include_margins=True)
margins = firm_margins(panel, rows, trace, as_of=panel.sessions[-1])
```

可合并多财年的 rows 和 trace。显式开启后，USD 流量额外解析 GrossProfit 和
CostOfGoodsAndServicesSold，仍以披露时已知的季度金额拆分累计值。收入与销售成本
同时可得时按差额核对或推算毛利。矛盾则报错。原有 Statement、CSV 和数据库结构保持兼容。
按证券和 accession 对应财报，以[历史可得版本](fundamentals.md)计算单季毛利率、
连续四季合计毛利除以合计收入、单季毛利率同比差值，均用小数。保留各季版本号。
非正收入、缺项或过期时相关指标为空。季度毛利率上升可能来自产品组合、投入成本、
规模或存货核算变化。仅凭此不能识别价格对边际成本的加成或成本转嫁率。

2026-12-13 离线复用了 AAPL SEC 归档与三股 Tiingo 日历。FY2023 四季毛利之和
与 10-K 年度值一致，2023-11-06 首次显示四季毛利率 44.13%。单财年不足以做同比。
另用原有 real_data_study 核对 753 个会话、3 笔成交和 25 条公司行为，
最大净值误差低于 1e−9 美元。该账户仅验证执行兼容性，研究指标没有驱动订单。

## 14E · 投资者需求与信息不对称

### 需求的识别条件

`qfe_infra.economics.demand.Holding` 记录在同一拆股口径上的正持股数量、美元价格、
外部供给变化、持仓日、发布与可得时间、来源和版本。两个时钟须覆盖整条记录的所有字段。
`estimate_demand(holdings, as_of=cutoff, identification=assumptions)` 只选截止前
可见的最新披露，要求同证券同日的价格和供给变化一致。示例见[合成需求面板](../tests/test_demand.py)。

用对数股数对对数价格回归，控制投资者与资产配对的固定效应以及日期效应。
`descriptive` 为 OLS 对照，`iv.regression.params["log_price"]` 是以供给变化为
排除工具的 2SLS 有符号弹性。两者均按资产和日期双向聚类。显式构造虚拟变量，
适用于小面板。查看 `iv.first_stage` 中的偏 R²、统计量及其分布，聚类 Wald
统计量不能直接套用同方差 F 临界值。弱工具、少数聚类或非正方差下，常规区间可能失效。

[资产需求系统](https://www.nber.org/papers/w21749)研究中的价格内生性同样存在于此。
因果解释需要供给变化在控制固定效应后仍影响价格，与需求误差正交，且不通过
财富、流动性、指数纳入约束或基本面信息直接影响持仓。还假定共同弹性以及其他资产
价格和预算变化不会造成遗漏变量偏差。这里只估计正持仓的数量边际，不能外推到
进入退出、异质需求系统或一般均衡。种子 1415、28 项资产、36 期、两名投资者
的合成样本中，真值 −1.2，OLS −0.458，IV −1.258，第一阶段偏 R² 约 0.610。
缺少历史投资者持仓和可信的供给工具，未作真实需求估计。

### 逆向选择

`qfe_infra.economics.information.adverse_selection(signs, low=80, high=120,
prior=.5, informed=.4, as_of=cutoff)` 接受按可见时间严格递增的买卖方向序列
（+1 和 −1）。参照 [Glosten 与 Milgrom](https://www.sciencedirect.com/science/article/pii/0304405X85900443)，
假设固定的二元价值，知情者见高买、见低卖，其他人等概率买卖。竞争、风险中性、
无库存成本的报价者先按两个潜在方向各自的条件期望报价，随后才以实际方向更新信念。
先验等概率时初始价差等于价值差乘以知情者比例。零知情比例给出零价差。
这是[合成机制检验](../tests/test_information.py)，无真实订单簿、排队或成交假设。

## 计算经济学工具选型

Julia 已确定用于后续计算经济学研究。下表列出拟评估的库和参考实现，CE2 已按第一项示例独立复算，未引入相应软件包。
见 [CE1–CE8 验收标准](roadmap.md#computational-economics-with-julia)和[跨阶段执行顺序](roadmap.md#execution-sequence)。

| 研究问题 | 可复用的工具或参考实现 | 项目负责的部分 |
| --- | --- | --- |
| 家庭储蓄与稳态分布 | QuantEcon 的 [Python 示例](https://python.quantecon.org/aiyagari.html)和使用 [QuantEcon.jl](https://julia.quantecon.org/multi_agent_models/aiyagari.html) 的 Aiyagari 示例 | 对齐收入过程、资产网格与借贷约束，独立核算资本供需和稳态利率 |
| 连续时间最优控制 | [EconPDEs.jl](https://github.com/matthieugomez/EconPDEs.jl) 与 [Benjamin Moll 的数值示例](https://benjaminmoll.com/codes/) | 定义目标函数、状态约束和边界条件，核对分布演化与稳态 |
| 动态随机一般均衡（DSGE） | [DSGE.jl](https://github.com/FRBNY-DSGE/DSGE.jl) | 声明政策规则、参数识别方法、冲击单位及观测方程 |
| 异质主体新凯恩斯模型（HANK） | [Sequence-Jacobian](https://github.com/shade-econ/sequence-jacobian)、[SSJ.jl](https://github.com/FRBNY-DSGE/SSJ.jl) 和 [BASEforHANK](https://baseforhank.github.io/BASEtoolbox.jl/) | 区分序列空间响应分析与贝叶斯估计，检验家庭、企业和政府预算及市场出清 |

以 14E 为例，`estimate_demand` 根据披露时间选择持仓，复用项目的 `iv_2sls` 调用外部估计器。
在平衡面板上，将对数股数、对数价格和供给工具变量分别减去投资者与资产配对均值和
日期均值，再加回总体均值。记处理后的变量为 `q`、`p`、`z`，可用 `(zᵀq)/(zᵀp)`
独立核对单个排除工具下的价格弹性。[手工验证](validation.md#december-13)只覆盖这个点估计。
非平衡面板需重新求固定效应投影，聚类协方差也要单独验证。

两个跨领域问题有不同的均衡条件。HANK 需要家庭最优决策与宏观市场出清相容。
研究交易拥挤的平均场博弈（MFG）需要最优交易产生的总体订单流与参与者预期一致。
两者可以共享[连续时间数值方法](architecture.md#structural-macroeconomics-and-mean-field-games)。
14E 的二元价值报价模型只检验信息更新与条件零利润。订单排队、延迟和撮合留给 Phase 20。

## 从模型到实证

Phase 14 提供可按历史时点重建的状态与经验基准。CE4、CE5 先在给定参数下检验结构模型。
[CE6](#ce6) 在已知参数的合成样本上验证似然和估计误差，分开报告校准值与估计值。
历史回放按供应商可得时点更新后验，冻结参数更新规则，在相同预测期、目标版本和
信息集下比较样本外表现。[验收记录](validation.md#december-14)列出数值误差与耗时。
模型中的政策反事实、14C 的经验响应和 14B 的预测误差分别评价。

[CE7](equilibrium.md) 连接一般均衡资产定价和 Phase 12 的实证检验。
[Phase 18C](joint.md) 将 CE6 的冲击估计用于 CE7 情景校准，分别检验定价、预测和投资者福利。
[CE8](crowding.md) 研究平均场博弈，Phase 20–21 在交互式市场中研究有限数量的经济主体。
这些 Agent 与组织研究、调用 Julia 求解器的 [LLM Agent](architecture.md#agents-and-llm-agents) 分属不同角色。

<a id="ce1"></a>
## CE1 · 跨语言核对需求弹性

在仓库根目录安装 Python 的 `.[econometrics]` 依赖。首次联网用
[Pkg](https://pkgdocs.julialang.org/v1/environments/) 按项目内的 Manifest 构建专用 depot。
之后可离线执行第二条命令。

```bash
JULIA_DEPOT_PATH="$PWD/outputs/ce-depot:" julia --startup-file=no --project=src/qfe_infra/economics/julia -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/julia_demand.py
```

在自己的研究目录中使用已安装的 wheel 时，从安装包定位同一份 Julia 项目。
下面第一条 Julia 命令只用于首次准备依赖，已有专用 depot 时可以跳过。
最后一条命令按 [Phase 18C](joint.md#18c--结构情景与同一投资者) 的合成情景计算两个决策规则。
执行前安装 wheel 的 `econometrics` 依赖。

```bash
project=$(python -I -c 'from importlib.resources import files; print(files("qfe_infra.economics") / "julia")')
JULIA_DEPOT_PATH="$PWD/outputs/ce-depot:" julia --startup-file=no --project="$project" -e 'using Pkg; Pkg.instantiate()'
python -I -c 'from qfe_infra.joint.policy import policy_study; print(policy_study()[0]["performance"])'
```

Python 选择截至 2023-01-01 00:00 UTC 可见的版本，对 36 期、56 个资产与投资者组合
做双向固定效应 IV。每批传一份 `ce.demand.v1` JSON，内含日期、组合字典、从 1 开始的
整数键、可得时点（UTC 纳秒）和单位。Julia 用 [JSON.jl](https://github.com/JuliaIO/JSON.jl)
读取，独立去均值。Python 按键核对三列变换、矩条件和弹性，拒绝缺行、重复、超时、
求解失败和请求摘要不符。限平衡面板与单工具点估计，未核验聚类协方差。

`input_sha256` 校验本次传输的字节（含随机请求 ID）。`snapshot_sha256` 覆盖排序后的
观测值、单位、截止时点、来源、修订号、发布与可得时点，可跨请求核对。
在两个独立 depot 上按正序和逆序提交同一组持仓，快照摘要一致。输出另存 Python 桥、
估计器、Julia 求解器与锁文件摘要。

空 depot 重建后，Julia 1.13.0、JSON.jl 1.12.2 得到 −1.2581173913060284，
与 linearmodels 7.1 相差 6.26e−14（容差 1e−10）。单次本地测量中，准备和验证分别
约 10 和 13 ms，子进程 2.45 s（含启动、编译与传输），重复求解约 27 μs，分配 102176 字节。
Julia 返回结果前的峰值 RSS 约 368 MiB。首轮内核计时不涵盖进程初始化和全部编译，
这些数字仅用于评估边界开销。

<a id="ce2"></a>
## CE2 · 离散时间异质家庭

按 [CE1](#ce1) 准备 Julia。Python 只需基础包与 SciPy，CE4 只需基础包。运行
`.venv/bin/python examples/households.py`，在 `outputs/households` 查看参数、
逐状态策略、价值和概率质量。CSV 中的资产节点和劳动状态从 1 编号，取值见 JSON 的 grids。

[QuantEcon Python](https://python.quantecon.org/aiyagari.html) 与
[Julia 示例](https://julia.quantecon.org/multi_agent_models/aiyagari.html)提供模型参照。
单期为一年，对数效用、β=0.96、α=0.33、折旧率 5%，劳动状态留存概率为 0.9。
复现 Python 示例的 100 点线性网格和原始效率 (0.1, 1)，企业用工固定为 1。
离散 VFI 给出 K=7.41787，与示例二分值 7.4178 相差不到 0.001。
上界质量约 11.1%，平均效率为 0.55。此项只作数值复现。

主基准将两种效率除以 0.55，使单位人口的有效劳动等于 1。资产从 0 到 40，
使用 201 和 401 点二次网格。家庭满足 c+a′=(1+r)a+wz，禁止借款。企业按边际产出
支付净利率与工资。Julia 以单调搜索做 VFI，并用[内生网格法](https://python.quantecon.org/os_egm_jax.html)
反解 Euler 方程。离网格储蓄按相邻节点分配质量，保持资产一阶矩。向前迭代求稳态，
对储蓄供给减资本需求二分。离散策略可能跳变，因此同时报告括区和实质缺口。

Python 对教学网格全枚举，对主基准独立插值、构造稀疏转移矩阵、解稳态线性系统，
用 Brent 求 201 点 EGM 均衡。资本与净利率的跨语言容差分别为 1e−6、1e−8。
稳态 L1 残差小于 2e−12，策略估值与离散 Bellman 最大残差小于 2e−10。
EGM 的连续 Bellman 对分段线性延续价值逐段求最大值，容差 5e−3。
借贷边界按 Euler 不等式检查。VFI 和 EGM 资本缺口上限分别为 0.05 和 1e−6。

| 节点 | VFI 资本 | EGM 资本 | 净利率差（基点） | 财富 CDF 最大差 | EGM Bellman 最大残差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 201 | 9.631774 | 9.697157 | 3.272 | 0.01110 | 4.60e−5 |
| 401 | 9.677609 | 9.696039 | 0.919 | 0.00609 | 1.14e−5 |

粗网格 VFI 资本缺口 0.01464，细网格 EGM 净利率 2.2027%，资本缺口 6.63e−8。
参数为合成校准，未用家庭数据估计。计时区分请求准备、子进程总耗时、两次求解与验证，
进程总耗时包含编译和传输。重复求解的累计分配字节与峰值 RSS 含义不同。

<a id="ce4"></a>
## CE4 · RBC 与代表性家庭新凯恩斯模型

按 [CE1](#ce1) 的锁文件准备 Julia，运行 `.venv/bin/python examples/dsge.py`。
`outputs/dsge` 保存参数、根模、误差、内存和八条路径。每期为一季度，均为相对稳态的
自然对数偏离，利率列对应单季总回报。这里检验一次冲击后没有新意外的确定性路径，
未估计参数、风险修正或随机稳态。两个模型共享 β=0.99 和 400 期截断。

- **RBC** 固定劳动，Y=exp(z)K^0.33，折旧率 0.025，对数效用。由
  1/β=1−δ+αY/K 与 C=Y−δK 得稳态 K=28.348419、Y=3.015328、C=2.306617。
  给定初末资本，Julia 用 [LinearAlgebra 的三对角求解](https://docs.julialang.org/en/v1.13/stdlib/LinearAlgebra/)
  做 Newton 迭代。技术水平冲击为 0.01 对数点，持续系数 0.9。
  鞍点两根模为 0.96206 与 1.04993，资本先定，消费跳跃。
- **新凯恩斯** 无资本，Y=N，稳态产出、消费和总通胀均为 1，偏好曲率 σ 与逆 Frisch
  弹性 ν 均为 1。令 q=Π(Π−1)，价格调整成本系数 f=100，需求弹性 ε=6。
  在稳态加成归一化下，C=Y[1−f(Π−1)²/2]，
  q=(ε−1)(C^σ Y^ν−1)/f+β(C/C′)^σ(Y′/Y)q′。
  家庭满足 (C′/C)^σ=βR/Π′。政策规则 log(βR)=1.5 log Π+0.125 log Y+m。
  m 的冲击为单季 0.0025 对数点，持续系数 0.5。给定稳态终端，逆向解非线性系统。
  两个跳跃变量对应两个模为 1.13485 的不稳定根。单位根和不确定规则无法通过验收。

Python 用无限期稳定解检验线性路径，全路径最大差阈值 1e−8。
逐期重建非线性水平方程，残差上限 1e−10。保持规则与单位相同，将两个冲击分别减半，
线性与非线性路径最大绝对差之比为 4.0022 和 3.9890（允许 3.7–4.3）。
完整冲击误差分别约为 1.11e−5 和 1.36e−5。参数、模型维数和终端条件只针对上述基准，
更大型的政策模型见 [DSGE.jl](https://github.com/FRBNY-DSGE/DSGE.jl)。

<a id="ce3"></a>
## CE3 · 连续时间 Huggett 与 Aiyagari

按 [CE1](#ce1) 准备 Julia，并安装 Python 的 `.[pricing]`。运行
`.venv/bin/python examples/continuous.py`，或调用
`qfe_infra.economics.continuous.continuous_study()`。报告保留网格上的消费、价值、
概率质量和每一步瞬态分布。模型以年为单位，均为合成校准。

参照[连续时间异质家庭方法](https://academic.oup.com/restud/article/89/1/45/6149490)，
家庭最大化贴现 CRRA，γ=2，ρ=.05，两个劳动状态以年强度 .3 对称跳转。
储蓄漂移 s = ra + wz − c。Huggett 的 w=1，z=(.8,1.2)，资产区间 [−1.5,6]，
债券净供给为零。Aiyagari 的 z=(.5,1.5)，资产区间 [0,40]，单位劳动下 Y=K^.33，
折旧率 .06，资本和工资按边际产出定价。两个模型分别二分求年利率。

Julia 以迎风差分和隐式策略迭代求平稳 HJB，约束两端漂移指向域内。
稀疏生成元 A 的转置决定稳态质量。Python 改用资产优先的状态顺序独立重建 A，
按两侧斜率检查最优消费和借款边界。HJB、离散消费和两个市场的最大绝对误差上限
分别是 1e−8、1e−7 和 1e−8。稳态质量须非负，KFE 残差和概率误差上限 1e−10。
内部 Euler 指标为 |(ρ−r)u′−λ(u′_另一状态−u′)−s ∂ₐu′|/u′，
按内部质量加权的均值须小于 .05，端点单独检查约束。

| 模型 | 101 / 201 / 401 节点的年净利率 | 内部 Euler 均值 | 401 节点的借款端质量 |
| --- | --- | --- | --- |
| Huggett | .043007 / .043338 / .043512 | .00457 / .00250 / .00137 | .04183 |
| Aiyagari | .036396 / .037412 / .037961 | .01425 / .00766 / .00407 | .01755 |

Huggett 的内部最大点误差从 .0183 升到 .0307，靠近借款边界，不能据均值声称一致收敛。
其上端仍有约 3e−5 质量。固定 401 节点，从借款端各半质量出发，隐式推进一年，
逐步检查守恒和方程。对照 SciPy 的矩阵指数作用，8、16、32 步的终点 L1 误差
分别为 .176/.107/.060 和 .132/.077/.042。HJB 稳态迭代的伪时间与这个物理时间分开。

<a id="ce5"></a>
## CE5 · 生命周期 HANK 与序列空间响应

运行 `.venv/bin/python examples/hank.py` 或调用
`qfe_infra.economics.hank.hank_study()`。沿用 [CE1](#ce1) 的 Julia 环境。
`outputs/hank` 包含参数、各期家庭选择、均衡路径及每个渠道的 12×12 响应矩阵。
矩阵的行是响应期，列是政策冲击期。时间单位为抽象模型期。

这是[异质家庭世代交叠模型](https://www.federalreserve.gov/econres/feds/hank-comes-of-age.htm)
的两期寿命教学基准。每期有八种等质量年轻家庭和上期进入老年的八种家庭，
年轻人 β 介于 .91 和 .98，收入份额不同。老年收入乘数为 1±.25，个体权益转售
数量乘数为 1±.45，两者独立等概率，截面均值均为 1。不存在私人保险合约。
总量路径在初始冲击公布后确定，个体风险在进入老年时揭晓。

- 年轻家庭最大化 log c + β E log c′，约束 b,h ≥ 0。预算为
  c + b + Qh = e_y(1−d)Y − T，下一期 c′ = e_o ξ (1−d)Y′ + R′b + (Q′ζ + dY′)h。
  单资产模型 h=d=0，双资产模型总股数为 1、d=.003。检查所有四种老年消费状态。
- 先给定稳态 Y=1、实际总回报 1.01，联立求出债务 B 和双资产模型的股价 Q。
  转轨中 B 固定，政府支出 G=.1，年轻家庭承担税收 T=G+(R−1)B。归一化下
  年轻和老年收入份额均值之和为 1。商品出清要求两个世代消费之和加 G 等于 Y。
- 采用简化的黏性价格方程 π=.99π′+.08 log Y，π 是对数通胀。
  名义总利率 i=1.01 exp(1.5π+.125 log Y+m)，R′=i exp(−π′)。
  初始老年人继承稳态组合，末期之后恢复稳态产出、股价和零通胀，
  最后一期买入的债券仍按当期名义利率计息。

按[序列空间方法](https://onlinelibrary.wiley.com/doi/full/10.3982/ECTA17434)，
Julia 分别差分家庭和宏观模块，解资产市场隐函数的线性系统。
沿[直接与间接传导](https://pubs.aeaweb.org/doi/10.1257/aer.20160042)的区分，
`direct_rate` 只改变外生政策项造成的实际回报，`rate_feedback` 包含政策规则与通胀反馈。
另列劳动收入、税收、股价和股息效应，六项加总为消费变化。Python 固定稳态约束的
活跃集合，对各类家庭的 Euler 方程求导，独立验证每一列和每一分项，最大差阈值 1e−5。
预算、市场、KKT 残差上限均为 1e−9。检验小冲击时重新求解非线性家庭和均衡路径，
用正负扰动中心差对照产出、通胀、股价和消费响应，按冲击幅度归一的误差上限 1e−6。

| 模型 | B | 债券约束绑定类型数 | 最大导数差 | 最大扰动差 | 产出误差减半比 |
| --- | --- | --- | --- | --- | --- |
| 单资产 | .150426 | 1 | 5.90e−11 | 6.75e−10 | 4.0000 |
| 双资产 | .083867 | 2 | 3.26e−8 | 2.06e−9 | 3.9999 |

扰动包括首期 1e−4 对数点、持续系数 .5 的路径，幅度减半的同一路径，以及已预告的
第七期单次冲击。减半比为两次产出水平线性化最大误差之比。结果依赖有限寿命、截断、
风险与财政设定，无法单独识别改变资产数量的因果效应，也没有估计现实政策乘数。

<a id="ce6"></a>
## CE6 · 结构估计

### 观测方程与识别

采用 [CE4](#ce4) 固定劳动 RBC 的一阶稳定解。β=.99、α=.33、δ=.025、
年化对数趋势 μ=2 和独立测量误差标准差 τ=.5 均为校准值。估计季度对数技术
冲击的持续系数 ρ 和创新标准差 σ。令 k、z、y 为资本、技术、产出的对数偏离，
两类冲击为相互独立的标准正态白噪声。每期一季度。

- zₜ=ρzₜ₋₁+σεₜ，kₜ₊₁=a kₜ+b(ρ)zₜ，yₜ=αkₜ+zₜ。
- 令 g 为 [GDP 季环比折年增速](https://fred.stlouisfed.org/series/A191RL1Q225SBEA)（百分数）。
  按 [BEA 复利口径](https://www.bea.gov/help/faq/122)，观测为
  wₜ=100 log(1+gₜ/100)=μ+400(yₜ−yₜ₋₁)+τηₜ。趋势仅进入测量方程。
- 状态依次为 kₜ、zₜ、yₜ₋₁。Julia 迭代线性消费规则，更新误差低于 1e−13 后
  求单位创新的平稳协方差 P。Python 对照 CE4 的特征根解和离散 Lyapunov 方程，
  分别要求最大误差小于 1e−10。已知 τ 时，Cov(wₜ,wₜ₋₁)/(Var(wₜ)−τ²)
  消去 σ²。在候选网格上检查该比值对 ρ 严格递增，差商下限 1e−4，再由方差
  区分正的 σ。这是给定模型和网格的总体矩识别。单条 GDP 序列不足以区分任意
  结构冲击和测量误差，更不能据此识别偏好或政策效应。

按 [CE1](#ce1) 配置 Julia，并安装 Python 的 `.[econometrics]`。
[measurement.rbc_systems](../src/qfe_infra/economics/measurement.py) 只把参数网格送入
Julia。观测留在 Python，采用 [statsmodels KalmanFilter](https://www.statsmodels.org/v0.14.6/generated/statsmodels.tsa.statespace.kalman_filter.KalmanFilter.html)
的前向递推，以零均值和 σ²P 初始化，不做平滑。要求连续完整的观测。
`check_filter` 对小样本的联合正态协方差做 Cholesky 分解，逐期核对预测、方差、
滤波状态及协方差、似然增量和总对数似然，绝对误差上限 1e−8。

### 参数恢复与先验敏感性

运行 `.venv/bin/python examples/structural_estimation.py`，或调用
[recovery_study](../src/qfe_infra/economics/estimation.py)。在 `outputs/estimation` 下
查看 summary.json、observations.csv、conditioning.csv 和 recovery.csv。

在 (ρ, log σ) 上用二维梯形求积和 log-sum-exp 计算归一化后验。
主先验在这两个坐标上均匀，敏感性先验在同一区域截断两个独立正态，
标准差分别为 .15 和 .5。两个模型均固定 129 个等距对数尺度节点。

| 模型 | ρ 区间和步长 | σ 区间 | 正态中心 (ρ, log σ) | 真值与种子 |
| --- | --- | --- | --- | --- |
| RBC | [0, .96]，.02 | [.001, .06] | (.8, log .006) | σ=.006，ρ=.30/.60/.84，606/607/608 |
| CE5 单资产、双资产 | [0, .8]，.02 | [.00002, .0005] | (.4, log .0001) | σ=.0001，ρ=.5，均用 609 |

CE5 限合成实验。用已验证的 12 期产出响应矩阵乘以 (1,ρ,…,ρ¹¹)，得到一次
货币政策创新及其预期路径的响应。将历次独立创新按该响应叠加成有限移动平均，
第 12 期之后截断。观测为对数产出偏离乘 10000，独立测量噪声标准差 .1。
沿用模型期，按同一矩比值检查识别。该近似没有重新求解含总量风险的非线性 HANK。

每组从平稳状态抽样，前 32 期核验联合分布。在 24 期和 320 期分别报告网格极大似然点、
后验均值和标准差、90% 等尾区间、边界权重、对数边际似然和有效网格点数 1/Σpᵢ²。
确定性求积不存在链混合问题。用双轴步长加倍的结果检查离散化，ρ 均值绝对差须低于
.005，σ 均值相对差须低于 .015。320 期两套先验下要求 ρ 均值绝对误差低于 .15，
σ 均值相对误差低于 20%。五组合成路径实测最大值为 .1004 和 6.18%，
加密网格前后均值最大差为 .000743 和 .015%。在真值 ρ=.3 的 24 期样本中，
两套先验分别得到 .421 和 .686。有限次恢复不能证明区间具有名义覆盖率。

### 按 GDP 首发版本回放

沿用 [14B](#14b--离线-gdp-研究) 的 A191RL1Q225SBEA 归档。只用 GDP，所有模型共享相同
信息集和预测时点。以下命令仅读本地数据，`GDP_GROWTH` 指向含 manifest.json 和
response.json 的目录。Python 入口是 [vintage_study](../src/qfe_infra/economics/structural_study.py)。

```bash
.venv/bin/python examples/structural_estimation.py --fred "$GDP_GROWTH"
.venv/bin/python examples/structural_estimation.py --fred "$GDP_GROWTH" --as-of 2021-07-02T00:00Z
```

- **时点。** 从 2014Q3 起锁定每季首个可见数值，修订和失效均不替换，首发必须连续、
  逐季到达。公告与可得时点取较晚者。沿用 ALFRED 日期的纽约次日零点约定。
  这是供应商历史重建，不能还原盘中发布或研究者当时的本地数据。研究截止默认为
  2025-03-31T23:59:59Z，目标最晚到 2024Q4。更早的集中补录不进入训练。
- **规则。** 在 2017Q2 增速可见时，以前 12 季原始百分数拟合带截距 AR(1)，
  冻结系数，此后只更新滞后观测。另报相同历史的扩展均值。每季新首发可见后，
  结构模型用截至当时的似然增量累计更新后验，预测下一季首发。主结果用均匀先验，
  另一套只检验敏感性。每个网格点的预测正态均值 m、方差 v 先转换成
  100[exp(m/100 + v/20000)−1]，再按后验加权。90% 预测区间通过混合分布求分位数。
- **审计。** releases.csv 保留来源、时间、版本、增速和对数转换。prefix_sha256
  只覆盖截至当期的季度、数值、修订号和两个信息时钟。完整归档摘要另存。
  forecasts.csv 每季一行，posteriors.csv 每季每套先验一行。后者的 predictive_mean
  和 predictive_std 为年化对数百分点，forecast、p05、p95 均为原始折年百分数。
  scores.csv 单独合并已成熟的首发目标。summary.json 记录基线系数、校准、
  积分网格、软件版本、源码摘要、计时及误差。报告不覆盖既有目录。

2026-12-14，本地归档在 2017Q3–2024Q4 得到 30 个配对季度。单位为百分点。

| 预测 | MAE | RMSE |
| --- | ---: | ---: |
| RBC 均匀先验 | 3.378 | 7.616 |
| RBC 正态先验 | 3.378 | 8.037 |
| 冻结 AR(1) | 4.016 | 8.799 |
| 扩展均值 | 3.802 | 9.020 |

主预测区间覆盖 27/30，漏掉 2018Q2、2020Q1、2020Q2。主预测减 AR(1) 的平均绝对
误差差值为 −.638。按四季循环区块重抽 2000 次，种子 606，95% 百分位区间
[−1.584, .078]。样本短，疫情冲击大且存在结构突变。区间包含零，不能确认
稳定增益。最后一次预测的 ρ 后验均值为 .513，90% 区间 [.26, .76]。
这些是给定校准、测量误差与单一冲击的条件结果，不能将每次 GDP 波动解释为技术冲击。

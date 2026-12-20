# LLM16 · 等试验预算下的因子提议、反证与复制

```sh
.venv/bin/python examples/agent_discovery.py --run \
  --model outputs/models/smol-09816acd.gguf --model outputs/models/smol-7be6f65f.gguf
```

要求 [LLM15 隔离环境](isolated.md)和 `.[tools]`。省略模型可单跑规则。
本地模型另需 `.[qah]`。Python 入口为 `qfe_infra.agent_discovery.study`。
`--run` 只授权固定合成研究和隔离算术。实验不接触供应商、留出集、私有数据或交易账户。

## 冻结与复核

1. 每个规划器先选定快、中、慢三个简单收益率因子，窗口各从 (1,2)、(5,10)、(15,20)
   选一个，分别选择反转（负号）或动量（正号）。统一假设为下一持有期的截面 Rank IC
   为正。每种选择只提交一次。模型只能选菜单项，接收同一机制提示，看不到状态、样本或种子。
   宿主冻结全部提议及其顺序，再登记所有样本，最后才允许评分。每个规划器共有
   3 × 4 × 2 = 24 个试验及 24 个重放名额。失败也占名额。模型另有 6,144 token
   上限，包含提示和输出，推理和试验时间单列。试验数相等，计算成本各异。
2. 每条路径为九只股票、300 个工作日、无公司行动的完整截面。对数收益为
   r[t] = ρ r[t−1] + ε[t]，初始滞后为零，创新独立正态，标准差 .01。
   反转、持续、零信号与短训练情形的 ρ 依次为 −.6、.6、0、0。每个情形两条独立
   创新路径（种子 1601 至 1608），规划器之间共用路径并核对输入摘要。
   开盘等于前收盘。t 收盘信号的收益从 t+1 到 t+2 开盘，标签到 t+2 才成熟。
3. [Phase 13](experiments.md) 只归档前 240 日价格，留出末 60 日。
   常规训练 150 日，隔离两日，验证信号 86 日。短训练 33 日，验证信号 203 日。
   每项均由宿主把提议转成表达式，独立用 [LLM15](research_code.md) 逐窗口算术核验，
   在评分前与因子引擎全量对齐。隔离或数值检查失败立即停止。每个原始试验重放一次，
   按引用、状态、结果摘要核对。完整族由 [Phase 25](reliability.md) 在冻结时执行重放，
   其净收益 Sharpe 诊断与 Rank IC 判据分别保存。
4. [独立复算](../src/qfe_infra/experiments/replication.py)从价格重建收益和成熟日，
   用两两胜负计数得到中心化中秩，逐日核对 Rank IC、前三分之一等权收益扣除 10 bp
   往返成本及标签成熟日，绝对容差 1e−12。训练有效日期不足 20 时复核失败类型与原因，
   留下该列，p 值记 1，整族停止下结论。短训练下长窗口仅有 11 或 16 个有效训练日。
5. 各条路径预先固定完整验证日历，三列共用 10 日块的 999 次符号翻转，种子 1616。
   采用双侧 Holm 调整，p ≤ .05 且均值为正才支持，显著负值记反证，其余证据不足。
   必须在第二条独立路径上同向通过才报告复制，分歧仍保留两边的标签。
   校正范围仅为单路径、单规划器的三项。自相关可能破坏块符号不变性，
   两次抽样也不足以校准误报率，这些分类只用于受控诊断。
6. 另请模型逐项解读首份样本的均值、调整后 p 值、可检验性及全族失败标志。
   模型结论不会改变宿主裁决。规则直接返回宿主标签，作为判读上限。
   缺模型和判读失败单列，不替换、不补跑，CLI 退出 2。

## 本地评测

2026-12-15，llama-cpp-python 0.3.38，种子 42，贪心解码。提议的符号表示方向。
复制四列各行合计 12 项。无依据支持指模型回答支持而首份样本按协议未支持。

| 规划器 | 提议 | 复制支持 | 复制反证 | 证据不足 | 全族暂不判定 | 首份判对 | 无依据支持 | token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 规则 | −1、−5、+20 | 3 | 2 | 4 | 3 | 12/12 | 0 | 0 |
| SmolLM2 09816acd | −2、−10、+15 | 3 | 2 | 4 | 3 | 3/12 | 0 | 1618 |
| SmolLM2 7be6f65f | +2、+10、+20 | 1 | 2 | 6 | 3 | 1/12 | 5 | 1617 |

每组各有两次预期的训练失败，零信号的三项均未出现可复制的显著结果。
第一个模型始终选择证据不足。第二个模型在零信号和失败情形也给出无依据的支持。
快速反转在负自相关下得到支持，在正自相关下受到反证。结果仅适用于该合成设计。

每次在 `outputs/agent_discovery/<id>/` 新建 `plan.json`、`declarations.json`、
`registry/` 与 `results.json`。结果包含计划和登记摘要、模型哈希、选择与成本、
执行回执、原始试验与重放引用、反证和复制结果。试验 ID、时间和发布摘要随运行变化。

## 事后敏感性 · 穷举符号翻转

在 `0e809d7` 的完整族中，每条验证路径有 8 个完整的 10 日块和最后一个 6 日块。
联合符号仅有 512 种可能。保留预注册的 999 次随机抽取及模型原答，
另对相同日历、相同假设穷举全部符号，按完整分布计算双侧尾概率再做 Holm 校正。
穷举消除了符号抽样误差，仍依赖块符号不变性。

54 项可检验结果中有 6 项由显著变为证据不足，调整后 p 从 .044–.050
变为 .05078125–.0625。**这六项不宜作为稳定证据。**
另用生成时的创新、线性滤波和各窗口对数收益之和独立重建秩，
54 个平均 Rank IC 最大绝对差异为 1.12e−16 以内。下表为穷举后的双样本结论。

| 规划器 | 复制支持 | 复制反证 | 证据不足 | 全族暂不判定 |
| --- | ---: | ---: | ---: | ---: |
| 规则 | 2 | 2 | 5 | 3 |
| SmolLM2 09816acd | 2 | 1 | 6 | 3 |
| SmolLM2 7be6f65f | 1 | 1 | 7 | 3 |

以下命令的参数为包含 `results.json` 的运行目录。只读取已冻结的每日序列，
打印跨阈值的规划器、情形、样本、候选、原 p 与穷举 p。

```sh
.venv/bin/python - "outputs/agent_discovery/<id>" <<'PY'
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from qfe_infra.experiments import Registry
from qfe_infra.experiments.reliability import verify_frozen

root = Path(sys.argv[1])
db = Registry(root/"registry")
signs = np.array(list(product((-1, 1), repeat=9)))
for planner in json.loads((root/"results.json").read_text())["planners"]:
    for case, pair in planner.get("pairs", {}).items():
        for sample in ("first", "second"):
            run = pair[sample]
            if run["pin"] is None:
                continue
            key = run["experiment"]
            pin = verify_frozen(db, key, expected_sha256=run["pin"])
            x = np.column_stack([db.daily(key, ref["original_id"]).loc["validation", "rank_ic"]
                                 for ref in pin["references"]])
            assert x.shape == (86, 3) and np.isfinite(x).all()
            blocks = np.add.reduceat(x, np.arange(0, 86, 10), axis=0)
            p = (abs(signs @ blocks) >= abs(blocks.sum(axis=0)) - 1e-12).mean(axis=0)
            order = p.argsort()
            holm = np.empty(3)
            holm[order] = np.minimum(1., np.maximum.accumulate(p[order]*[3, 2, 1]))
            for row, q in zip(run["trials"], holm, strict=True):
                if (row["p_holm"] <= .05) != (q <= .05):
                    print(planner["planner"], case, sample, row["name"], row["p_holm"], q)
PY
```

# LLM13 · 跨任务证据记忆

[LLM4](llm_agents.md#llm4) 的 SQLite 仍归单个任务所有。独立的
[EvidenceMemory](../src/qfe_infra/evidence_memory.py) 只接收宿主选择并核验的来源。
另一个任务取得有时点、有版本的引用，可以据此判断某个试验此前能否计算。
来源任务、授权范围和字节预算都由宿主确定。未授权跨任务共享时，原有 QAH 行为不变。

## 离线复现

```bash
.venv/bin/python -m examples.evidence_memory
.venv/bin/python -m pytest -q tests/test_evidence_memory.py
```

使用项目的 `tools` 依赖，无需模型、联网服务、行情或留出集。示例输出到
`outputs/qah-evidence/<run>/`。先写 `design.json` 固定任务、对照、评估项、预算和环境，
再为每个新任务单独保存授权和实际输入 `m_*.json`。原始 QAH 轨迹及登记库留在各任务目录。
`citations.sqlite3` 保存来源副本和版本，`summary.json` 报告逐项评分及反例。
QAH 复核会检查 Python 包和依赖指纹，运行期间要保持代码不变。

2026-12-15 参考 [Stanford CS329Z 的课程项目要求](https://cs329z.stanford.edu/project.html)
固定评分器和对照，结合 [Codex 的上下文管理](https://openai.com/index/unrolling-the-codex-agent-loop/)
和 [开源 App Server 的持久会话读取边界](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md)
将可核验的持久记录与限长的当前输入分开。该演练运行本地规则策略，不调用 Codex 或外部模型。

## 宿主接口

```python
from qfe_infra.evidence_memory import EvidenceMemory, Grant, research_sources
from qfe_infra.research_memory import CUTOFF

# root 下已有一个完成的 QAH 研究任务 sender。recipient 是宿主分配的接收任务 ID。
archive = EvidenceMemory(root / "citations.sqlite3")
sources = research_sources(root, sender)
for row, data in sources:
    archive.record(row, source=data)

topic = "computable_MOM_252_21_5"
grant = Grant(reader=recipient, sources=(sender,), topics=(topic,), cutoff=CUTOFF,
              as_of=max(row.received_at for row, _ in sources), byte_limit=640)
view = archive.reader(grant)
context = view.recall(topic)
# 只把 context.model_dump_json() 传给该接收任务。
expected = {row.topic: data for row, data in research_sources(root, sender)}
assert view.verify(context.items[0].ref, source=expected[topic]).topic == topic
```

- `research_sources` 读取 [MissionStore](../src/qfe_infra/mission_store.py) 校验的终态，
  重新核验工具日志摘要和 [research_mission.audit](../src/qfe_infra/research_mission.py)
  返回的全族、成熟日期、失败原因、引用及重放结果。不读可重建的 `summary.json`。
  只投影“候选具有足够历史计算验证期 Rank IC”这一命题。来源字节保留实验、输入和计划摘要，
  试验与重放编号、结果摘要、原因和天数。模型看不到效应大小或检验结果。
- `reliability_source(db, key, expected_sha256=pin)` 用发布时在登记库外保留的清单摘要，
  重新核验[阶段 25 报告](reliability.md)。将返回的记录与原文交给 `archive.record`。
  来源任务为实验 ID，主题为 `validation_dsr_at_least_one_minus_alpha`，
  仅表示验证 DSR 是否达到预登记门槛。低于门槛不能推导出策略收益为负。
  观察日取验证截止日，发布、可得和本地接收均取本机报告发布时间。
  如需在决策前再次核验，重新调用该函数，并把新取得的原文传给 `view.verify`。
- 其他宿主适配器用 `record(Record(...), source=bytes)` 写入研究、统计或文献证据。
  每个主题对应一个事先定义的命题。宿主负责核对出处、来源字节、日期及命题极性。
  `support`、`contradiction`、`inconclusive` 分别表示支持、反证和无法判定。
  禁止把凭据、留出段记录、交易授权或原始指令当作研究证据归档。
- `Grant` 固定接收任务、发布任务集合、精确主题集合、数据截止和本地知识截止、
  单个主题的 UTF-8 字节上限。空来源集合不返回任何记录。模型不能提交授权或改变时间。
  `scope` 对整个规范化授权和查询主题取摘要，防止跨任务或跨预算误用同一上下文。
  该授权由受信代码传入，Python 对象及数据库需要宿主隔离。此接口不提供系统级沙箱。
- `reference(row, source=data)` 返回规范 JSON 的 SHA-256。JSON 包含 `version=evidence.v1`、
  UTC 规范化的 `record` 和原始字节的 `source_sha256`，按键排序、无多余空格。
  授权宿主可用 `resolve(ref)` 取当前可见的记录与字节，用 `verify(ref, source=data)`
  同独立档案核对。单独知道摘要不能获得来源。校验和可发现内容不一致，
  来源真实性仍依赖独立登记库和宿主审核。数据库和所有独立档案同时遭恶意改写超出本阶段范围。

## 版本、时点和预算

所有日期必须带时区，精度至多微秒。拒绝更高精度，避免截断后提早可见。
观察时间不得晚于发布，本地接收不能早于发布和提供方可得。
筛选之前先用独立保存的源字节摘要核验各版本元数据，防止撤回时间损坏导致旧记录复活。
只对获选版本读取并校验来源字节。
一次读取在同一 SQLite 快照内先按授权和下列两个条件筛选，再取每个
`(mission_id, source_id)` 的最大可见修订号。

1. `max(published_at, available_at) <= cutoff`。
2. `received_at <= as_of`。

合成 QAH 试验以 2021-12-03 验证前缀末日作为观察、发布和提供方可得截止，
本地时间取来源任务最后一次工具回执。模拟历史数据截止和实际任务获知时间分别控制，
不能据此声称 2021 年的研究员已经知道本次实验结果。

相同版本和字节重复提交幂等。修订从 1 连续递增，禁止更改主题和来源类别，发布、提供方
可得与本地接收时间不能回退。`withdrawn` 终止该来源，在可见后排除整条来源且拒绝重发新版本。
保留旧版本供授权的历史时点复核。撤回不实施物理擦除。

`recall` 按反证、不确定项、支持项排序，同类先选最近收到的证据，再按引用摘要确定顺序。
有支持也有反证时设置 `conflict`。预算包含完整序列化头、时点、每条引用、分隔符及
`omitted` 数量。必须保留全部反证、不确定项及存在支持时至少一条支持，否则抛出
`ContextLimit`。模型只看到日期、版本、固定类别、结论和摘要，不接收来源自由文本、
链接、命令或数据库标识符。宿主核验原文的预算与模型输入预算分开。
精确主题检索适用于这组小规模命题，未评测语义检索或模型预训练知识泄漏。

## 受控结果

实测环境为 Python 3.12.3、SQLite 3.45.1、Pydantic 2.14.4、pandas 3.0.6 和
PyArrow 26.0.1。只用开发种子 42。一个来源任务完成六项试验和六次重放。
两组各新建一日和五日任务，候选均按回看期从长到短枚举，遇到已知计算障碍就跳过。
两组只改变跨任务授权。每个任务查询三个主题，每个主题 640 字节，另有原 QAH 决策预算。
每项任务均有 6 次工具调用、12 次尝试、零推理令牌，时间留出段保持封存。

| 组别 | 正确引用 / 已引用 | 全部证据召回 | 反证召回 | 可计算的主假设 | 两任务检索总字节 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 私有 | 无引用 | 0/6 | 0/2 | 0/2 | 1,116 |
| 授权共享 | 6/6 | 6/6 | 2/2 | 2/2 | 2,820 |

共享组选择 `MOM_20`，一日和五日分别得到 56 和 52 个成熟验证日。私有组优先选中
`MOM_252_21`，历史不足。四个任务最终均判证据不足。这里重复利用同一开发样本，
对照只衡量可计算性和归档引用，无法证明新样本收益、策略有效性或模型能力有所提升。

`grade` 从独立指定的原始记录和来源字节重建目标，每条唯一且字段一致的授权引用至多
计一次。重复、伪造、遗漏、错判冲突、预算超限及错误授权均不能通过精确匹配。
泄漏计数覆盖指定的禁用引用和超出授权的目标。独立合成探针同时保留一条反证和一条支持，
正确报告冲突。旧版、已撤回的来源及撤回记录、未来提供、延迟接收、错主题和未授权任务
共七个引用均被拒绝，泄漏 0/7。包含指令的来源字节未进入上下文。

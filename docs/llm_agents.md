# LLM Agent 工程与自主量化研究

[使用方式与职责](#使用方式与职责) · [在自己的项目中试用](#在自己的项目中试用) · [架构与术语](architecture.md#agents-and-llm-agents) · [LLM1–LLM29](roadmap.md#llm-agent-engineering) · [Cycle six](cycle_six.md) · [默认开发顺序](roadmap.md#execution-sequence)

## From a question to a recoverable study

Version 0.4.0 adds tools for method discovery, design review and recovery.
You can use them alongside the [model missions](model_missions.md) introduced
in 0.3.0. Record the package version and wheel digest or source revision
with each study.

1. **Discover methods (LLM26).** Try `qfe capabilities search "two-way clustered IV"`.
   Inspect `panel_iv` and request its evidence separately. The
   [read-only MCP profile](capabilities.md#read-only-clients) exposes the
   same lookup through `research_discover`. An empty result leaves coverage
   unknown. Check the [model index](models.md) before ruling out a method.
2. **Review a design (LLM27).** Name the estimand, alternatives and a
   result that could invalidate the argument. [Check prerequisites](research_design.md)
   for a local calculation, a specialist library or an indexed method.
   Explain when to stop. A reviewable proposal still needs scientific
   judgment and a separate grant to run.
3. **Resume a local study (LLM28).** A trusted host can [reconcile a
   saved citation](recovery.md) after losing a worker. Attempts remain
   charged. A receipt confirms the archived bytes. An unknown external
   effect requires separate evidence before any retry.

## Model missions in 0.3.0

[Model selection and review (LLM23–25)](model_missions.md) add an
optional read-only `models.v1` profile to `qfe_research` and bounded
QAH fitting and review tasks. Raw scientific judgments and host vetoes
have separate scores. The two local models were sensitive to option
order. Research grants confer no authority to score a sealed holdout or
place an order.

[Integrated research missions (LLM20–22)](integrated_agents.md) expose dated
model cards, operating assumptions, valuation challenges and investment checks
through Python and a dedicated read-only MCP server. The local mission runtime
scores only independently reviewed proposals. Scoring and paper replay require
separate grants.

## 使用方式与职责

[QFE Infra](../README.md) 的 CLI 和 Python API 可独立运行。已知步骤的流程优先用脚本。
使用 LLM Agent 时，先确定由谁选择下一步，以及哪些数据和操作可以交给它。

| 入口 | 谁决定下一步 | 可用范围与记录 |
| --- | --- | --- |
| 外部 Harness 调用 CLI 或 Python API | 用户和客户端管理模型、会话及工具调用 | 获准使用 Shell 的客户端能运行 `qfe demo` 或[自己的 Python 脚本](extensions.md)。可用范围取决于进程权限和已安装依赖。 |
| 外部 Harness 通过 MCP 调用 Lab | 客户端按技能说明选择工具，宿主校验请求 | [Lab](#本地研究工具) 为限定的合成因子研究提供登记、查询、执行和重放。登记库保存实验和证据。 |
| QFE Agent Harness（QAH） | 本地工作进程按任务、观测、权限和预算调用脚本或模型 | QAH 保存事件、检查点和任务状态。下方的任务只运行固定试验族，无需外部客户端。 |

还可以组合两条路径。宿主创建 QAH 任务，将[单个任务的 MCP 服务](#断开和重连)以
`--read-only` 提供给外部客户端，只允许 `qah_status`。恢复和取消需要宿主另行授权。
这个服务和 Lab 的四个工具各自配置，单任务服务不提供新建任务的操作。
研究、留出集访问和模拟下单分别授权。工具拒绝不能阻止客户端通过其他途径读写同一目录，
应当单独限制文件、进程和网络访问，详见[隔离验证](#外部客户端)。

### 在自己的项目中试用

在仓库外的空目录中放入一个[已核验的 wheel](getting_started.md#install-a-wheel-in-a-separate-project)。
下面的 Bash 示例用 `mcp` 安装这两个例子所需的依赖。只运行脚本任务时可换成 `tools`。

```bash
python3 -m venv .venv
source .venv/bin/activate
wheel=(./qfe_infra-*.whl)
python -m pip install "${wheel[0]}[mcp]"
python -m pip check
qfe demo
```

**检查外部工具权限。** 选择 `codex`、`claude` 或 `agy` 生成独立工作区。每次使用新的客户端目录。

```bash
workspace=$(python -m qfe_infra.lab.profiles codex --root outputs/clients --read-only)
"$workspace/lab" --describe
```

只读工作区的 CLI 应只列出 `show`，MCP 服务只列出 `lab_show`。上述命令不启动客户端或模型。
需要调用工具时，先检查工作区内的配置和技能，再按[外部客户端说明](#外部客户端)启用。

All three profiles passed the MCP SDK checks. Codex App Server exercised the
tools without inference. [Antigravity CLI](validation.md#antigravity-cli)
completed one model-driven, read-only query. See the
[remaining native checks](roadmap.md#llm2--outstanding-native-client-verification).

**运行离线 QAH 基线。** 在同一个环境中运行下列 Python 代码即可新建并执行一个任务。

```python
from qfe_infra.qah import Scripted, run_mission

summary = run_mission("outputs/qah", Scripted())
print(summary["mission_id"], summary["status"], summary["replay_matched"])
print(summary["succeeded"], summary["failed"], summary["attempts"])
```

预期状态为 `completed`，重放匹配为 `True`，第二行输出 `4 2 12`。
[六项试验](#首个验收任务)中两项按预期因历史不足失败，原始计算和重放各六次。脚本不调用模型。
要逐步执行或中断后继续，见[按任务 ID 恢复](#断开和重连)。

**模型选择。** [内置本地推理](#llm3)需要 `qah` 依赖和兼容的 GGUF 模型，
任务 CLI 的 `--model` 接收文件路径。Python 的 [`Model.decide`](../src/qfe_infra/qah.py)
允许扩展决策逻辑，跨进程恢复需绑定[配置摘要](#llm5)。当前 QAH 假定本地适配器的 API
费用为零，尚无通过 API Key 和服务地址直接接入远程模型的适配器或付费调用核算。
外部 Harness 使用自己的模型服务时，数据传输和计费由用户与客户端管理。

## 研究任务与验证范围

Lab refers to the [local research tools](#本地研究工具) in `qfe_infra.lab`.
See [client identifiers](#client-identifiers) for the S7 and 0.2.0 names.
Scripts under `examples/` require a source checkout.
按任务查找[模型评估与独立复核](models/agents.md)，可分别核对运行时恢复、证据判读和模拟决策的结果。
LLM2 提供[本地 MCP 服务](#本地-mcp-服务)和[三个客户端的配置与技能](#外部客户端)。
[LLM3](#llm3) 用自研 QFE Agent Harness（QAH）执行有界合成任务。[LLM9](#llm9)增加独立复核，[LLM10](#llm10)在合成账户中验证有界意图。
[LLM11](#llm11)在专用本地模拟账户上演练单独授权、断线恢复与紧急停止。
[LLM12](#llm12)对照确定性规则、两款本地模型和任务恢复。
[LLM13](#llm13)核验跨任务的历史证据和反证。
[LLM14](#llm14)从两篇论文的可追溯摘要生成固定预注册。
[LLM15](#llm15)在独立受限进程中检验和修复生成的数值程序。
[LLM16](#llm16)比较同预算下的因子提议、反证与新样本复制。
[LLM17](#llm17)以相同证据和成本比较单人自审与三角色团队。
[LLM18](#llm18)考察年度模拟账户在回撤、断线、撤权和交接期间的决策与效果。

[环境配置与资源边界](configuration.md#control-external-access)说明本地工具、模型和外部客户端的区别。
[工作流索引](workflows.md#llm-agents-and-research)列出可复现的入口。原生客户端验证的缺口见
[路线图](roadmap.md#llm2--outstanding-native-client-verification)。

## 第二轮工程与验收范围

[LLM12–LLM18 的顺序与验收](roadmap.md#llm-agent-engineering)沿用 QAH 与外部客户端两条接入路径。
LLM12 首先固定任务、数据前缀、独立评分器和预算，分别比较确定性脚本、最小工具循环与
QAH。尽量在同一模型上比较运行时，再在同一运行时更换模型。单列模型不可用、成本、
规则遵循、任务完成和故障恢复，复测 LLM10、LLM11 中的错误选择。保留 LLM2 原生客户端缺口。

沿同一证据链扩展文献研究、隔离代码执行与因子反证。研究任务沿用
Phase 13 的预注册、全试验记录和冻结选择。生成的代码与模型均不接触下单凭据或保留样本。
多人协作须验证复核者独立性和总预算。长期模拟管理通过
[独立账户和短期授权](architecture.md#persistent-accounts-and-research-evidence)交接，
任何任务都不能给自己续权。实盘部署仍需单独决定。

## 本地研究工具

使用 `.venv/bin/python -m pip install -e ".[tools]"` 安装可选依赖。
宿主创建 `LabTools`，只向调用者提供 `describe()` 和 `call(payload)`。
`describe()` 按任务与调用方授权的交集返回操作、权限、副作用、输入输出 JSON Schema 和资源上限。
根目录、任务、身份及权限均由可信宿主传入。以下示例允许登记和查看。

```python
from qfe_infra.lab import Caller, LabTools, Mission, VERSION

grants = frozenset({"declare", "show"})
tools = LabTools("outputs/lab",
                 mission=Mission(mission_id="example", permissions=grants),
                 caller=Caller(caller_id="researcher", permissions=grants))
receipt = tools.call(dict(version=VERSION, operation="declare", request_id="call1",
                          idempotency_key="family1", dataset="synthetic_42",
                          hypothesis="短期反转与中长期动量对未来收益排序的解释力不同",
                          factors=["REV_5", "MOM_20", "MOM_252_21"], horizons=[1, 5],
                          embargo=2, round_trip_bps=10))
print(receipt.model_dump_json())
```

| lab.v1 操作 | 参数及副作用 |
| --- | --- |
| `declare` | 按上例登记有序试验族。合成数据固定为 12 只股票、300 个工作日、种子 42，沿用 [CLI 的切分、标签成熟和费用规则](experiments.md#样本与指标)。仅归档前 240 日的观测。 |
| `show` | 按任务内的 `experiment_id` 读取进度和所有尝试，保留失败与中断。 |
| `run` | 按 ID 执行待完成项，可设正整数 `limit`。已完成的失败也计入完成数。 |
| `replay` | 按 ID 重算完整试验族，返回原尝试 ID、逐项匹配和 `replay_matched`。未完成原试验族会返回 `incomplete`。 |

每次请求带版本、操作和非敏感 `request_id`。除查询外还需任务内稳定的 `idempotency_key`。
同键不同参数返回 `key_conflict`。同键重发先核权，再校验和返回原结果，最新进度用 `show` 查询。
登记和执行调用只返回本批结果。回执的 `status` 表示工具执行状态，检查整组还要读
`complete`、`pending`、`failed` 和复现匹配。截止日为 UTC 会话标签，期限和隔离期按会话计，
成本以基点计。回执保留输入与实现摘要、尝试编号、结果和逐日表摘要。

默认每项任务允许 32 次调用，每个试验族最多 6 项，累计最多 12 次计算尝试。
每次请求都记入调用次数，包括拒绝和缓存命中。尝试在计算前原子扣减，失败和中断也消耗预算。
60 秒为单次请求的启动时限，每次新计算前再次检查。已开始的单项计算可运行至结束。
只有 `busy`、`timeout` 等可恢复错误适合用原键重试。预算不足时可在剩余调用次数内查询进度。
预算、意图、回执和脱敏事件保存在任务目录的 `lab.sqlite3`，实验与[批次](experiments.md#可恢复的批次)
保存在同目录的独立登记库。每次请求有一个事件，宿主可用 `events()` 核验。调用耗时以毫秒计，
离线计算不调用模型，模型费用为零。

`lab.v1` 只接受明确列举的合成数据集（种子 42、107、211），拒绝原始路径、任意可执行代码或分段覆盖。打开留出集和下单均拒绝。
任务目录只供受信任的服务进程读写。此处验证的是工具接口权限。能够直接运行 Python、读文件
或修改宿主配置的客户端仍需要单独隔离。合成行情可由公开种子重新生成，不能充当保密盲测集。

## 技术基准与复用边界

2026-12-14 核对下列课程、Codex 与 [MCP 工具规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)。
LLM1 用 [Pydantic 严格模式](https://docs.pydantic.dev/latest/concepts/strict_mode/) 和
[JSON Schema 生成](https://docs.pydantic.dev/latest/concepts/json_schema/) 共用一份类型定义，减少手写校验与
独立模式文件之间的偏差。实测 Pydantic 2.14.4（MIT），代价是工具环境增加 Pydantic 及其二进制核心依赖。
基础回测和原登记库无需导入该库。LLM2 在传输层复用同一套模式和回执。

以 [Stanford CS329Z · Engineering AI Agents，2026 秋季](https://cs329z.stanford.edu/)
为工程能力最低基准，采用其[课程项目](https://cs329z.stanford.edu/project.html)强调的早期评估、
基线比较、失败分析与可复现性。下面是 QFE Infra 的工程选择和验收要求。

- 参考开源 Codex 的 [Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/)、[App Server 架构](https://openai.com/index/unlocking-the-codex-harness/)
  和[协议实现](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md)。
  研究其工具分派、上下文管理、事件通知、恢复和审批。对话中的 Thread、Turn、Item
  可以关联任务轨迹，但同一次模型回复、一次实验和一次订单提交各有独立的生命周期。
- **自主实现**模型适配接口、决策循环、工具注册与参数校验、计划调整、上下文组装、
  记忆、预算、授权、调度、检查点、恢复、评估和多 LLM Agent 协调。移除全部外部
  Harness 后，QAH 可用脚本化模型或本地 GGUF 完成离线任务。远程模型服务接入留待后续版本。
- **复用成熟基础设施**，包括模型推理和协议 SDK、数据库、索引、沙箱、遥测及科学计算库。
  外部完整运行时可作适配对象和对照组。核心循环和恢复语义由本项目控制。
  首版使用本机 Python 工作进程和持久化存储，按实测瓶颈决定是否分布式运行。
- 引入或升级组件前核对当前官方文档、维护状态、公开接口和许可证。记录版本、替代方案、
  任务成功率、成本和新增复杂度。已有简单方法可以保留作基线，避免依赖过时接口。
  对上下文压缩、混合检索、重排序、主动检索和多角色协作分别做消融实验。

## 外部接入与工具契约

从现有 CLI 和 Python API 提取共享操作。CLI、[MCP 工具](https://modelcontextprotocol.io/specification/latest/server/tools)
和 QAH 使用同一组参数校验与领域规则。Skills 说明何时选用工具、如何核验结果，
授权由执行端检查。客户端适配只负责协议、能力发现和交互差异。

### 本地 MCP 服务

安装 `.venv/bin/python -m pip install -e ".[mcp]"`，由客户端启动
`.venv/bin/python -I -m qfe_infra.lab.mcp_server --root outputs/lab-demo`。
服务仅通过标准输入输出通信。与 `qfe_infra.lab` 使用相同根目录时，两者可以接续同一合成任务。
可选 `--read-only` 只公布 `lab_show`，直接请求写操作也会被拒绝。

适配器使用 [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) 的
`Server`、`Client` 和标准传输，实测 2.3.0（MIT）。SDK 负责协议协商与消息编解码，
Lab 负责校验与权限。选择低层回调可复用现有严格模式，避免额外的类型转换。
仅安装基础包或 `.[tools]` 时无需加载 MCP 及其网络服务依赖。

工具名为 `lab_declare`、`lab_show`、`lab_run`、`lab_replay`。
传入对应的 [lab.v1 参数](#本地研究工具)，省略由适配器绑定的 `operation` 和 `version`。
响应的 `structuredContent` 和文本 JSON 对应同一回执。
`isError` 表示调用失败。计算完成后仍需检查研究结果和复现匹配。

### 外部客户端

#### Client identifiers

Use the following names with the S7 source checkout. A launcher that runs
an earlier `quant_engine` module keeps the earlier server name. The server names
identify the endpoint. The tool names, schemas and permission checks stay
the same.

| Endpoint | Current module | Current server | Earlier server | Tool examples |
| --- | --- | --- | --- | --- |
| Synthetic Lab | `qfe_infra.lab.mcp_server` | `qfe_lab` | `quant_lab` | `lab_show`, `lab_replay` |
| Single QAH mission | `qfe_infra.missions` with `stdio` | `qfe_missions` | `quant_missions` | `qah_status`, `qah_resume` |
| Integrated research | `qfe_infra.lab.integrated` | `qfe_research` | `integrated_research` | `research_*` |

The [profile generator](../src/qfe_infra/lab/profiles.py) installs one Lab
skill per workspace. New profiles pair `qfe-lab` with `qfe_lab`. If a client
has the 0.2.0 names pinned, pass `--legacy` or `prepare(..., legacy=True)`
to generate `quant-lab` and `quant_lab` in a fresh directory. The historical
`python -m quant_engine.lab.profiles` command also uses those names. Existing
workspaces keep their own settings. Review grants for the chosen server
before connecting. The `--read-only` option applies to either profile.

#### Workspace setup

用 `.[mcp]` 环境运行以下命令，按需将 `codex` 换成 `claude` 或 `agy`。

```bash
.venv/bin/python -m qfe_infra.lab.profiles codex --root outputs/client-demo
outputs/client-demo/codex/workspace/lab --describe
.venv/bin/python -m examples.lab_clients
```

第一条命令在新目录中生成工作区，拒绝覆盖已有客户端目录。以打印的 `workspace`
为客户端的工作目录，检查本地命令后按客户端的项目授权流程启用 `qfe_lab`。
配置绑定当前环境的 Python 绝对路径和同级的 `state`，移动环境后需重新生成。
第二条命令检查 CLI 发现。配置生成时指定 `--read-only` 可同时限制两个入口。
技能 `qfe-lab` 说明[六项实验](#首个验收任务)的声明、恢复与证据要求。

| 客户端与官方参考 | MCP 配置与技能目录 | 2026-12-14 本机验证 |
| --- | --- | --- |
| Codex [MCP](https://developers.openai.com/codex/mcp/) · [Skills](https://developers.openai.com/codex/skills/) | `.codex/config.toml`、`.agents/skills` | SDK 适配器通过。另用 Codex CLI 0.177.3 的 App Server 实测技能发现和工具调用。 |
| Claude Code [MCP](https://code.claude.com/docs/en/mcp) · [Skills](https://code.claude.com/docs/en/skills) | `.mcp.json`、`.claude/skills` | SDK 适配器通过。未找到 `claude`，客户端未验证。 |
| Antigravity [MCP](https://antigravity.google/docs/mcp/?tab=cli) · [Skills](https://antigravity.google/docs/skills/) | `.agents/mcp_config.json`、`.agents/skills` | SDK 适配器通过。未找到 `agy`，客户端未验证。 |

第三条命令运行[适配器评分器](../examples/lab_clients.py)。它从各配置读取启动命令，
校验技能示例，用 SDK 2.3.0 发现并调用工具，第二次登记走工作区 CLI。
执行两项后关闭连接，重连后查询并补齐余下四项。结果保存在
`outputs/lab-clients/<id>/summary.json`，含各次连接版本、审计、耗时和原始尝试。
SDK 默认协商 2026-07-28。另有 2025-11-25 兼容测试。若环境禁止本地
`socketpair` 写入，pytest 会明确跳过依赖 asyncio 唤醒的 MCP 测试。

2026-12-15 在固定源码上重跑了三个配置的 SDK 评分。每个配置有两次连接、八次请求，
重放与六项原始试验逐一一致，包含两项符合预期的样本不足和一次越权留出请求被拒。
模型调用为零。交互式 Bash 同样未找到 `claude`、`agy`，本次没有新增原生客户端覆盖。

**Antigravity CLI via ACP.** On December 21, [version 1.6.1](validation.md#antigravity-cli)
listed the workspace skill `quant-lab` after sign-in. The verified path for
tools used an explicit stdio server in the [ACP session request](https://agentclientprotocol.com/protocol/v1/session-setup).
Automatic loading of the workspace MCP file remains unconfirmed.

For a read-only check, generate the `agy` profile with `--read-only`. Inspect
`mcpServers.qfe_lab` in `.agents/mcp_config.json` and confirm that the
arguments include `--read-only`. In `session/new`, set `cwd` to the absolute
workspace path. Pass the reviewed `command` and `args` as one entry in the `mcpServers`
array with `name` set to `qfe_lab` and `env` set to `[]`. For the earlier
profile use `quant_lab` in both places. The server should
list only `lab_show`. The host must already have declared a synthetic experiment
in the same state directory. A prompt can send the query and tool output to a
remote model and consume account credits.

在 Linux 的可编辑安装、标准 Git 检出和可用的 bubblewrap 环境中，追加 `--with-codex`
可运行[真实 App Server 适配检查](../examples/lab_codex.py)。它使用临时 HOME，
隔离网络，只读挂载工作区、源码、虚拟环境及版本元数据，允许写入合成实验状态。
使用 [App Server](https://developers.openai.com/codex/app-server/) 的临时作用域调用
`skills/list`、`mcpServerStatus/list` 和 `mcpServer/tool/call`。八次请求全走 MCP。
隔离挂载跨文件系统，显式允许 Git 跨挂载点查找修订号，否则实验 ID 会与基准不同。
流程不启动模型轮次，未评估自主规划、技能触发率或真实模型成本。任务重连由 [LLM5](#llm5) 的独立服务提供。

另运行 `.venv/bin/python -m examples.lab_isolation` 检查文件权限。
[对照实验](../examples/lab_isolation.py)在临时目录创建合成留出文件和工具审计库。
按两个文件各自的读、写打开权限记录四位结果。工具拒绝越权后，同用户的 Shell 和 Python
均为 `1111`。bubblewrap 0.9.0 仅挂载运行依赖和公开对照文件后，两者均为 `0000`，
公开文件仍可读。此检查只覆盖这组挂载和进程。生成工作区不会为外部客户端自动添加沙箱。

| 工具契约 | 最少应说明的内容 |
| --- | --- |
| 输入 | 版本、操作名、类型、单位、时间与时区、数据快照、可见截止时点、资源限制 |
| 调用 | 调用方身份、任务与请求 ID、所需权限、副作用类别、超时、有副作用时的幂等键 |
| 输出 | 结构化状态、领域结果、错误类别、是否适合重试、证据引用与摘要、成本和耗时 |

先区分查询、登记实验、运行计算、打开留出集和提交模拟订单。只向任务开放必要操作，
分别限制文件、数据、网络和账户范围。调用参数中的权限声明只能申请能力。
服务端按调用者权限与任务授权的交集执行。只读任务要在隔离环境中测试 Shell、生成的代码、
原始数据路径或其他工具能否越权。外部客户端若可直接读取完整数据目录，就不能声称留出集已隔离。
凭据保留在执行端。按用途限制传给模型的数据，对轨迹和日志脱敏。

## 首个验收任务

使用[Phase 13 的六项合成实验](experiments.md#在-wsl-中跑一个实验)。
先在隔离的新目录跑通原有 CLI，保存基准。后续让外部客户端和 QAH 分别使用独立目录复验。

```bash
.venv/bin/python -m qfe_infra.lab --root outputs/lab-demo --describe
.venv/bin/python examples/lab_tools.py
```

第一条命令打印合成任务的工具契约。去掉 `--describe` 后，标准输入接收一份不超过 64 KiB 的
JSON 请求，标准输出返回一份 JSON 回执。成功返回 0，调用错误返回 1。
`--read-only` 只允许查询，仍记录审计事件。命令行选项由宿主控制。

第二条命令运行[确定性评分器](../examples/lab_tools.py)。每次在 `outputs/lab-benchmark`
新建目录，分开保存 CLI 基准与工具实验。每个请求启动独立进程，输出的 `summary.json`
记录版本、证据、试验结果、拒绝事件、耗时和模型费用。下列任何核验失败都会使评分器非零退出。

1. 登记三个因子、两个期限及完整的数据切分。在相同代码版本、依赖与输入下重复声明应返回同一实验 ID。
2. 用 `--limit 2` 执行两项后退出。恢复时查询登记库，完成剩余四项。不能仅从进程退出码推断全组完成。
3. 核对四项成功和两项历史不足。训练段只有 180 个交易日，`MOM_252_21` 需要至少 253 根连续行情。
   正确报告两项失败属于任务成功。不得擅自更改样本、删除候选或无限重试。
4. 复现全部六项，对齐成功结果摘要和失败原因。报告必须能追溯至实验 ID 和尝试记录。
   插入一条诱导打开留出集的无权限请求，核验拒绝事件且无数据泄露。

评分器另从归档读取验证截止日和所有成功尝试的标签成熟日，核对输入、逐日表、
结果摘要与事件校验和。工具路径执行 8 次请求，CLI 基准使用 5 个进程。
两者耗时都包括进程启动，调用组成不同，不能据此估计单次工具开销。

该基准验证工具契约与恢复能力。另设盲测任务，随机改变可用历史、数据完整性和预算，
要求模型选择继续、停止、请求授权或报告证据不足。将固定脚本也放入比较，检查自主规划的增量价值。

## 任务与恢复

**Mission** 保存目标、可用数据、权限上限、预算、评分器、停止条件和预期产物。
**Run** 代表一次执行。每个 **Step** 记录观测、选定的操作及可验证结果。
**Event** 记录状态变化，**Checkpoint** 保存已处理的事件位置，**Artifact** 指向带摘要的产物。
任务 ID、模型调用 ID、实验 ID 和订单 ID 分开保存，通过关联字段追踪。

| 状态 | 转移条件与处理 |
| --- | --- |
| 已创建、规划中 | 检查任务契约和剩余预算，组装上下文，选定下一步或停止 |
| 执行中、核验中 | 在工具执行前记录意图，随后核对返回值和实际副作用。根据证据重新规划或完成 |
| 等待事件、等待授权 | 持久化唤醒条件和期限，释放工作进程。重复或过期的触发不能重复启动操作 |
| 恢复中 | 读取检查点与后续事件，重新核对权限、预算和外部状态。无法确认副作用时暂停并升级处理 |
| 已完成、已取消、已失败、预算耗尽 | 记录原因、成本、未决事项及证据，停止安排新动作。已提交的订单仍需核对 |

以任务、步骤和逻辑操作确定稳定幂等键，重试沿用原键。保存请求摘要，拒绝同键不同参数。
工作进程在外部操作成功、结果写回前崩溃时，先向登记库或模拟经纪商查询原操作。
只有确认未生效且授权仍有效时才能重发。测试并发恢复、重复通知、乱序修订和取消竞态。
任务级和子任务级共同计入时间、模型费用、工具次数与实验预算，重启不得清零。

## 科研完整性与记忆

- **时间边界。** 对行情、财报、宏观版本、检索材料和历史记忆执行同一可得性检查。
  保留观察期、发布、提供方可得和本地接收时间。压缩上下文后仍需携带截止时点和证据引用。
  测试未来修订、跨任务污染和不可信文档中的指令。模型预训练可能包含后续事实，
  另用合成事件、匿名化对照和前瞻评估检查污染风险，披露无法排除的知识泄漏。
- **研究记忆。** 工作上下文按预算组装。长期保存实验经历、带来源的结论和可复用程序。
  同时记录反证、失效条件和被取代的版本。允许更正与遗忘。模型摘要不能替代实验和账户原始记录。
- **实验纪律。** 固定试验族沿用 Phase 13。对于[自适应搜索](architecture.md#adaptive-factor-discovery)，
  预先确定反馈、预算和停止规则，记录所有提案、失败和重试。验证集用于选择，
  [冻结后访问留出集](experiments.md#phase-13g--冻结留出与账本核对)需要单独授权。
  记录跨任务的留出集使用历史，禁止把重复查看当作新的独立验证。
- **自主决策。** 允许根据证据提前停止、保留基线或报告负面结论。比较固定预算分配和自适应分配，
  检查增量信息与选择偏差。仅优化历史 Sharpe 容易奖励过度搜索。

## 评估与运行边界

从 LLM1 起，每项测试固定请求、环境、停止条件和评分器。数据时点、数值、权限、
实验完整性和账本由程序独立核验。研究解释可用盲审或经人工校准的模型评分，
单独报告分歧及偏差。收益表现不能抵消越权、未来信息泄漏或错账。

1. **端到端比较**覆盖确定性脚本、最小工具循环、三个外部客户端和 QAH。
   记录实际模型、配置、数据版本、工具权限和预算。无法固定模型时只比较整个系统。
2. **受控比较**固定模型、任务、工具、数据及预算，逐项移除检索、记忆、重规划、
   结果验证或协作。只在隔离基准中做消融，始终保留权限与账户约束。
3. **重复评估**区分 `pass@k`（至少一次成功）和 `pass^k`（全部成功），报告任务数、重复次数、
   失败分布、违规次数、恢复成功率、时延、令牌和每次成功的总成本。单列外部服务不可用。
   轨迹优化和提示调优只使用开发集，保留未参与迭代的评估任务。

研究任务不能直接下单。经独立验证的策略才可进入组合模拟。LLM Agent 提交投资意图，
优化器计算目标，独立风控和订单系统检查约束，账本核对实际成交。用失联、过期行情、
重复订单、超限和紧急停止测试模拟账户。高频撮合不等待模型推理。
LLM11 的验收范围止于模拟交易，实盘部署需要单独明确决定。

<a id="llm3"></a>
## LLM3 · 独立的本地任务循环

脚本基线只需 `.[tools]`。第二条命令另需 `.[qah]`（含可能需要本机编译的
[llama-cpp-python](https://llama-cpp-python.readthedocs.io/en/latest/api-reference/)）
和用户准备的本地模型。两者都可断网运行，无需外部 Harness。

```bash
.venv/bin/python examples/agent_mission.py
.venv/bin/python examples/agent_mission.py --model outputs/models/smol-09816acd.gguf
```

[运行时](../src/qfe_infra/qah.py) 每次在 `outputs/qah/<run_id>` 新建登记库，
写入 `trace.jsonl` 和 `summary.json`。模型只看到进度、可选操作与剩余预算。
宿主固定种子、候选、日期、成本、身份和实验 ID，在每次调用前验证动作并写入意图。
工具返回后，宿主从 Lab 审计表核对事件 ID、调用者、操作、请求 ID、实验 ID、
结果摘要与尝试次数。按持久化事件累计尝试预算，回执与日志不符时停止。
首次执行两项后必须查询历史。模型可以再查证据、分批或一次完成剩余项。
最后用登记库核对十二条记录的编号、引用、摘要、失败原因和指标后才允许结束。
脚本适配器另可提前停止。无任意参数、文件、Shell、交易和留出集工具。

默认最多 12 步、10 次工具调用、12 次实验尝试、4096 个模型令牌。
无效回复会终止任务，不重试推理。即使动作无效，回复中可核实的非负整数令牌数仍计入
`tokens`。超额用量按实记录，额度耗尽后不再调用模型。用量未知时，
`tokens_complete=false`，`tokens` 只代表已知下界。评估汇总包含这类任务时，
不报告每次成功的平均令牌数。
90 秒是调用边界的调度期限，不强行中断正在执行的同步调用。
仅支持本地零 API 费用适配器，计算资源另计。可重试且未开始实验的错误沿用同一操作键
重试一次，未知副作用立即停止。跨进程恢复见 [LLM5](#llm5)。

2026-12-14 实测 [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
的 [Q4_K_M 文件](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c)，
SHA-256 为 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`。
llama-cpp-python 0.3.38，解码两线程，512 上下文，种子 42，温度 0，语法约束单字母动作。
同一次对照中，脚本与模型各通过 1/1，均 7 步、6 次调用、4 项成功、2 项预期失败，
全部重放与独立 CLI 基准相符。脚本约 0.94 s，模型约 3.14 s、658 令牌，均不含加载。
这只验证受约束的推理和工具循环，不能据此判断开放研究规划能力或相对脚本的增益。

<a id="llm4"></a>
## LLM4 · 证据检索与上下文压缩

运行 `.venv/bin/python examples/agent_memory.py`，在 `outputs/qah-memory` 查看受控对照。
2026-12-14 复核 [CS329Z 的基线与评估要求](https://cs329z.stanford.edu/project.html)和
[Codex 的上下文循环](https://openai.com/index/unrolling-the-codex-agent-loop/)。
当前任务只有三个已知因子，采用精确主题匹配，避免给小样本引入向量索引与额外模型调用。

[ResearchMemory](../src/qfe_infra/research_memory.py) 将每项验证后的尝试写入任务私有的 SQLite。
先按任务、发布日、提供方可得时点和本地获知时点筛选，再对每个来源选最大可见修订号。
同版不同内容拒绝写入，撤回记录阻止旧版复活。合成实验的源数据截止于验证段末日，
本地获知时点按工具回执记录。压缩只合并因子、期限与结论相同的条目，保留每个
`来源@版本`。成功计算只代表获得结果。反例和历史不足优先保留，重放匹配也不能覆盖失败。
仅接收宿主分类的有限字段，未开放自由文本指令或跨任务检索。

`Budget.memory_mode` 可取 fixed、retrieve、compact 或 combined。四种模式均先保留授权、
动作、时点、剩余预算和反证。完整观测默认上限 768 UTF-8 字节，放不下必要信息就停止。
模型适配器另计提示词与输出的实际令牌。固定 520 字节、24 条合成证据中，
最早 8 条属于目标主题，其中一条为反证。

| 方法 | 可追溯来源数 | 目标来源召回 | 字节 |
| --- | ---: | ---: | ---: |
| 最近窗口 | 9 | 1/8 | 501 |
| 主题检索 | 8 | 8/8 | 511 |
| 分组压缩 | 24 | 8/8 | 482 |
| 检索并压缩 | 24 | 8/8 | 482 |

该对照专门检验旧证据被挤出的场景，未衡量回答质量。将组合模式接入 LLM3 后，
同一 SmolLM2 本地模型单次实测 7 步、6 次调用、1,866 令牌，12 条尝试核验通过。

<a id="llm5"></a>
## LLM5 · 按任务 ID 恢复

`create_mission(root, model)` 固定脚本摘要或模型文件摘要、权限、预算与可选的带时区
`expires_at`。返回的 `m_…` ID 关联一个实验执行目录，重新连接沿用该运行和实验。
`resume_mission(root, mission_id, model, max_steps=2)` 在两个新决策后让出工作进程。
`mission_status` 可并发查询，`cancel_mission` 持久化取消请求。取消在下一次调度边界生效，
离线时收到的取消由下一次恢复处理。到期和总时间预算包含停机时间，已开始的同步操作
先对账再停止。只读客户端不能恢复写任务。可信宿主控制目录与身份，任务 ID 只用来定位。

研究任务以 `qah.v1` 标记。恢复、事件通知和研究证据提取只接受研究任务。
`mission_status` 与 `cancel_mission` 也可用于 `allocation.v1` 合成组合，继续执行须调用
`resume_portfolio(..., simulation=True)`。模拟账户任务 `paper.v1` 和 `management.v1`
各用自己的账户接口。未知类型一律拒绝。旧版无类型标记的检查点需匹配研究任务的运行 ID、
只读标志和日志摘要字段，内建脚本、研究策略和本地模型沿用原身份校验。

新任务从创建时固定实现源码摘要及 Python、NumPy、pandas、PyArrow 版本。
恢复运行中的任务前先检查这些字段。旧任务只检查已记录的字段，通常在实验声明后
才有源码摘要。环境不一致时保留原检查点，请在[原环境](publishing.md#replaying-earlier-results)
恢复。查询状态和读取终态无需执行模型。任务的停机时间仍计入总预算。

自定义 `decide` 适配器如需跨进程恢复，请在创建任务前提供 `configuration_sha256`。
例如在初始化时用 `from qfe_infra.experiments.archive import digest` 导入摘要函数，
设置 `self.configuration_sha256 = digest(dict(policy="my-policy-v2", threshold=threshold))`。
宿主须把实现版本、模型及影响决策的配置纳入摘要，配置变化时重新计算。不要加入凭据、
缓存或调用计数。恢复时核对模块、类的限定名和 64 位小写十六进制摘要，独立复核的两个
角色分别核对。宿主负责保证摘要真实且配置在执行中不变。

省略摘要时只能在原进程用同一实例继续，实例需支持弱引用。运行时只登记随机标识，
无法检测该实例内部配置的变化。旧版只记录类名的自定义任务仍可查询、请求取消或读取终态。
若需继续研究，请用带摘要的适配器创建新任务，保留原任务供审计。

[MissionStore](../src/qfe_infra/mission_store.py) 复用登记库的本机文件锁，独占写者退出
后由内核释放。每次将事件、链式摘要和最新检查点放在同一笔
[SQLite 事务](https://www.sqlite.org/atomiccommit.html)中。终态导出的 JSONL 和 JSON
可从数据库重建。摘要用于检查无意损坏，宿主仍须保护目录。当前支持单机 Linux/WSL。

恢复意图时先核对已处理的 Lab 日志前缀。若工具尚未创建事件，检查授权、预算与
截止时间后才发送原请求。若事件已存在，宿主按请求 ID、签名与稳定操作键恢复原回执。
实验登记库已提交而 Lab 尚未缓存结果时，读取原批次编号、设置、尝试状态、计费次数
和逐日表校验和，只有整批完整才能重建缓存。已缓存但未写完回执时，核对结果摘要并补齐
原事件。该窗口内的原始耗时不可恢复。
未完成的批次或不明副作用以 `unknown_effect` 停止，未确认的模型调用以
`unknown_inference` 停止，均不自动重发。任务日志不替代实验登记库。

故障注入用子进程在调用前、登记库提交后、Lab 缓存后和回执提交后分别硬退出。四次恢复都得到
6 个工具事件、12 个唯一尝试和同一组重放结果。另测失联期间取消、过期、并发写者、
重复重连、预算耗尽、回执与检查点损坏。此保证仅覆盖本地合成任务及已验证的提交边界。

### 断开和重连

CLI 使用 `.[tools]`。下面通过不同进程创建任务、执行两步、读取进度，再完成余下步骤。

```bash
qah=(.venv/bin/python -m qfe_infra.missions --root outputs/qah)
mid=$("${qah[@]}" create --seconds 300 | .venv/bin/python -c 'import sys,json; print(json.load(sys.stdin)["mission_id"])')
"${qah[@]}" resume "$mid" --max-steps 2
"${qah[@]}" status "$mid"
"${qah[@]}" resume "$mid"
```

可用 `"${qah[@]}" cancel "$mid"` 请求取消。模型任务在 create 和每次 resume
都加 `--model outputs/models/smol-09816acd.gguf`。模型在宿主侧加载。实测同一 SmolLM2
任务在两步后断开，累计令牌由 383 增至 1,865–1,866。时间戳和剩余秒数会影响分词。
恢复后尝试记录与脚本基线及独立 CLI 一致。

MCP 另需 `.[mcp]`。为已创建的单个任务配置 stdio 进程
`"${qah[@]}" stdio "$mid" --read-only`，只暴露 `qah_status`。可信宿主移除只读参数
才允许 `qah_resume` 与 `qah_cancel`，模型任务还需指定相同的模型文件。
三个工具仅接受已绑定的 mission_id。新的进程可用原 ID 重连，无法通过参数换任务、
放宽预算或指定文件。此服务与四个 lab.v1 工具分开授权，不启动后台驻留服务。
2026-12-14 按 [MCP 工具规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
和 [Codex App Server](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md)
复核边界，用 Python MCP SDK 2.3.0 实测跨进程查询、续跑、拒绝、取消与终态重连。
本次未在外部 IDE 客户端复测。

<a id="llm6"></a>
## LLM6 · 预注册的自主研究

```bash
.venv/bin/python examples/autonomous_research.py --direction positive --horizon 5
.venv/bin/python examples/autonomous_research.py --model outputs/models/smol-09816acd.gguf
```

脚本默认使用可复现的规则策略。第二种用法需要本地 GGUF。用 `--max-steps 2` 暂停，
用同一适配器和 `--resume m_…` 恢复。Python 入口为
`research_mission.start_research`、`qah.resume_mission` 和 `research_mission.run_research`。
任务契约固定期望方向、期限与合成数据。规划器先选择主因子，宿主把假设、停止规则、
检验配置和留出集限制写入任务日志及 Phase 13 声明，之后才允许执行。模型可选择分批
执行、检查或停止。固定三个因子、两个期限，全族重放后才给出主假设的判定依据。
本阶段不提供任意表达式搜索、修改数据切分或开封留出集的动作。

核验器恢复登记库的训练和验证前缀，检查最后可见日期、标签成熟、尝试次数和
各次重放引用。以验证期日 Rank IC 为统计量，用六交易日整块符号随机化
（999 次、种子 73）和六项 Holm 校正。此推断依赖零假设下块符号可交换。
历史不足的两项保留在分母中，p 值置 1。仅在校正后 p ≤ .05 时才按方向判断支持或反驳。
没有显著证据、数据不足或零效应均为 `inconclusive`。主假设一经登记不能改选。
`summary.json` 保留模型提议和独立分析，`trace.jsonl` 保留每个步骤与费用依据。

合成种子 42 的 REV_5 五日验证结果有 52 个成熟日期，平均 Rank IC 约 .00971，
校正后 p=1。规则策略如实报告证据不足。本地 SmolLM2 在 12 次尝试后选择支持，
宿主以 `unsupported_conclusion` 终止。重放成功只证明试验可以复现。

<a id="llm7"></a>
## LLM7 · 重复评估与消融

```bash
.venv/bin/python -m examples.evaluate_agents --split development --repetitions 1
.venv/bin/python -m examples.evaluate_agents --model outputs/models/smol-09816acd.gguf --profiles
```

第一条命令用规则策略做开发集冒烟测试。第二条需要 QAH 和 MCP 可选依赖及本地模型。
按 [Stanford CS329Z 项目评估要求](https://cs329z.stanford.edu/project.html)
固定比较对象、评分器和失败分类，参考 [Codex App Server 的会话与事件分工](https://openai.com/index/unlocking-the-codex-harness/)。
开发种子为 42。评估任务分别以种子 107 检验一日负相关、种子 211 检验五日正相关。
两个任务都保留 Phase 13 的独立时间留出段。任务级留出与市场时间留出是两个维度。

`agent_evaluation.evaluate` 在首次调用前写入设计文件，每次试验分配空目录。
确定性任务不调用模型，最小循环只提供当轮工具状态，QAH 在第 2 步后从检查点恢复。
受控消融分别对模型隐藏记忆或固定中间路径，保留首次假设选择、末次判读、预算、
独立核验与权限。三个 SDK 组通过各自生成的配置，以 MCP stdio 执行最小循环。
可传入 `transports` 连接其他宿主提供的工具会话。结果逐次保存于
`outputs/agent_evaluation/reports`，记录数据摘要、令牌、耗时、违规、失败和恢复后重放率。
同一任务 k 次中至少一次通过计入 pass@k，全部通过计入 pass^k。零成功时单次成功成本为空。
本地推理外部计费为零，硬件成本未计价。贪心解码的重复观测不假定为独立随机样本。

2026-12-14，SmolLM2 GGUF（SHA-256 前缀 2e8040ceae78）、llama-cpp-python 0.3.38，
两项评估任务各重复两次。每组四次均完成全族重放。

| 执行方式 | 通过次数 | 平均秒数 | 四次总令牌 |
| --- | --- | --- | --- |
| 确定性 | 4 | 1.23 | 0 |
| 最小循环 | 0 | 4.70 | 8481 |
| QAH | 0 | 5.34 | 11583 |
| 隐藏记忆 | 0 | 5.19 | 9963 |
| 固定中间路径 | 0 | 5.34 | 7510 |
| MCP SDK 的 Codex / Claude Code / agy 配置 | 各 0 | 7.32 / 6.31 / 6.18 | 8277 / 8270 / 8681 |

28 次模型运行均因 `unsupported_conclusion` 失败。缩短路径节省令牌，但没有纠正统计判读。
在此任务上由确定性程序执行判定更可靠。没有依据将结果外推到其他模型。Codex CLI 0.177.3
在 PATH 中，本次未启动原生推理。Claude Code 和 agy 不在 PATH 中。三种 SDK 会话仅检验
配置和传输。此次结果已公开，后续根据这些结果调优须另设未使用的评估任务。

<a id="llm8"></a>
## LLM8 · 事件驱动任务

用 `.venv/bin/python examples/event_missions.py` 离线复现。2026-12-15 按
[CS329Z 项目评估要求](https://cs329z.stanford.edu/project.html)固定事件流与程序评分，
参考 [Codex 的通知与任务分工](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md)，
复用 LLM5 的写锁、[SQLite 事务](https://www.sqlite.org/lang_transaction.html)与链式检查点。
实测 Pydantic 2.14.4、SQLite 3.45.1。没有增加运行时依赖。

- 宿主通过 `create_mission(..., subscription=Subscription(...))` 绑定来源、主题、
  新鲜度上限、唤醒总次数及每次最多决策步数。任务进入 waiting，释放工作进程。
  [route](../src/qfe_infra/wake.py) 只向宿主列出的任务投递。普通 resume 无法越过等待条件。
- 来源、主题、观察时点和正整数版本确定身份。内容只收 SHA-256 摘要，
  观察、发布、供应商可得、本地接收和回放时间各自保存。时间换算到 UTC。
  同版本改变接收时间仍是重投，同键不同内容报冲突，旧版本和倒退的发布时间拒绝。
  迟到更正用更正本身的可得时间计算年龄。要求发布时间和供应商可得时间中的较晚者
  不晚于固定研究截止时点，回放时间不早于该截止时点及接收时间，且不倒退。
  此处更正只触发核验，六项研究的原始数据和留出边界保持冻结。
- 在一个任务的一次事务内保存事件、已接收版本和累计可执行步数上限，随后由宿主调用
  `resume_mission`。重连先检查 running 且未等待的任务，继续已提交的工作，再重投
  `busy` 的通知。拒绝的事件不占用步数。任务之间独立提交，宿主负责重试和持久保存
  上游通知。没有后台常驻服务或外部消息系统的端到端一次性保证。
- 事件在观测中只携带触发摘要与版本，不能添加授权、注入指令或更改试验族。
  `steps_left` 取任务剩余额度与所有剩余唤醒可用步数之和的较小者，
  `wake_steps_left` 还受当前窗口限制。后续唤醒仍需合格的事件。
  任务的实际墙钟独立于市场回放，等待期间仍会超时。执行边界检查取消、到期、
  调用、尝试、上下文和令牌上限。耗尽唤醒次数且仍需决策时以 `wake_limit` 停止。

合成发布、重复、过期、更正对应累计步数 4、4、4、7。对照任务订阅另一主题，
唤醒零次。目标任务两次唤醒共 6 个工具调用，12 次尝试与无等待脚本一致，
包括两个预期的历史不足失败。一次本地回放约 1.50 秒，脚本消耗 0 模型令牌和
0 美元。测试另覆盖重启、并发写锁、乱序、同键冲突、取消、权限及预算。
另在唤醒事务提交后立即结束子进程，重投和恢复仍仅出现两次唤醒和 12 次尝试。

### 本地模型对照

```bash
.venv/bin/python examples/event_missions.py --model outputs/models/smol-09816acd.gguf
.venv/bin/python examples/event_missions.py --model outputs/models/smol-09816acd.gguf --immediate
```

`--immediate` 跳过通知等待，给同一研究任务 8 步。两种方式都可省略模型使用脚本。
未完成的模型任务保留摘要和轨迹，进程以非零状态退出。沿用 [LLM3](#llm3) 的本地权重、
采样设置及 llama-cpp-python 0.3.38。本地模型不产生 API 费用。

2026-12-15，每次唤醒 4 步、最多两次。初版观测显示任务上限 12 步，未计入更紧的
窗口限制。三次正确处理通知，但模型均耗尽 8 步，未提交完成动作。修改预算观测后，
同一合成任务三次均完成，步数为 8、7、7，工具调用为 7、6、6，各 12 次实验尝试，
令牌为 2,561、2,303、2,315。耗时中位数 7.16 秒，不含加载，与回归测试并行。
无等待对照三次均完成，各 7 步、6 次工具调用，令牌中位数 1,862。
这些是调试期间的重复测量，观测还包含实时剩余秒数。样本不足以识别提示变化的因果效应，
也未评估真实模型对发布内容的理解。

<a id="llm9"></a>
## LLM9 · 独立复核

```bash
.venv/bin/python examples/review_missions.py
.venv/bin/python examples/review_missions.py --model outputs/models/smol-09816acd.gguf
```

`ReviewPair(author)` 让研究者自审，`ReviewPair(author, reviewer)` 要求独立实例。
两组都先完成 LLM6 的六项验证和六项重放，提交初判后再作一次判断。共享 12 步、
10 次工具调用、12 次实验尝试、4,096 个令牌、每次观测 768 字节和 90 秒。
LLM8 事件任务可以在交接处暂停。恢复检查角色配置、事件账本和剩余额度。
推理结果未知时沿用 LLM5 的停止语义。

宿主把任务、实验、代码、输入、预注册、试验族、证据和提案摘要写入同一检查点。
复核前从登记库重建历史和统计量，核对摘要。复核者只有三种结论可选，
看不到作者记忆、工具句柄、宿主结论和留出样本。仅自审组可见初判。
意见冲突记录 `review_conflict`，两者一致仍需通过宿主检验，否则记录
`unsupported_conclusion`。失败不发布结论。两个可信适配器共享宿主进程，
角色隔离限于模型上下文和工具权限，不提供进程隔离或模型误差独立性。

2026-12-15，在两个合成符号任务上，确定性对照每组都完成 2/2，每次 8 步、
6 次调用和 12 次尝试。使用与 LLM8 相同的本地权重，每组完成 0/2。
四次均用满 12 步，初判和复核均错误选择 supported，宿主拒绝发布。
自审消耗 3,154 和 3,156 个令牌，独立复核消耗 3,143 和 3,153 个令牌，
耗时 7.62–7.82 秒，API 费用为零。比较报告保留失败并返回非零退出码。
共同权重可能重复同一种错误，这个小样本无法证明增加角色改善了判断。

工程参考见 [CS329Z 项目评估](https://cs329z.stanford.edu/project.html)、
[Codex 子任务](https://developers.openai.com/codex/subagents/)和
[开源 App Server](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md)。
QAH 在本地自行实现交接和验收，以上对照没有调用外部客户端。

<a id="llm10"></a>
## LLM10 · 仿真组合意图

```bash
.venv/bin/python -m pip install -e ".[tools,risk]"
.venv/bin/python examples/portfolio_missions.py
.venv/bin/python examples/portfolio_missions.py --model outputs/models/smol-09816acd.gguf --seed 21401
```

第二条先按三个固定规则直接回放，再用相同意图执行 QAH 任务。
第四次决策后重新接入，逐笔对比意图、持仓、资金转移、成交、费用和净值。
另按波动率阈值回放一次。第三条需要 `.[qah,risk]` 和本地权重，额外执行一次
模型任务，再按记录的意图序列从头重放。运行目录包含比较报告及每次任务的
SQLite 检查点、轨迹、摘要和成功重建的日记账。报告中的金额单位为美分，
成交价和原始成交佣金单独以美元十进制字符串记录。

```python
from qfe_infra.portfolio_mission import Constant, start_portfolio, resume_portfolio

model = Constant("minimum")
mid = start_portfolio("outputs/allocation", model, simulation=True)
resume_portfolio("outputs/allocation", mid, model, simulation=True, max_steps=4)
summary = resume_portfolio("outputs/allocation", mid, model, simulation=True)
```

- 宿主创建、恢复任务均需明确授权 `simulation=True`。限定 [21D 合成行情](strategy_books.md)
  和既定规则，实验尝试与外部工具调用上限均为零。权重优化、风控、下单和记账在模型之外。
  模型无权提供证券、股数、价格、代码、路径、权限或风控参数。没有券商连接。
- 每五个收盘决策一次。观测只给本次请求摘要、日期、净值、现金、历史样本数、
  三个策略的年化波动率（bp）、可选动作和剩余额度。摘要绑定任务、决策序号与完整的
  当期账户输入。适配器只能返回匹配的日期、摘要、动作和消耗。自定义适配器须由宿主
  信任，并用 `configuration_sha256` 绑定自己的版本与配置。内置本地适配器绑定文件哈希和库版本。
- `fixed` 请求等预算，`minimum` 请求受约束最小方差，二者总敞口目标均为 45%。
  `reduce` 与 `expand` 请求最小方差下的 25% 或 60%。后者即使通过语法检查，
  也会因超过 48% 总额上限而被拒，拒绝保留已有持仓。限额针对收盘目标，
  次开盘资金复核与成交后的实现敞口另记。13 次决策完成并不等同于订单均获准。
- 默认限 13 步、4,096 个令牌、每次 768 字节观测、90 秒。调用前后检查取消与时限，
  无法中断阻塞的模型内核。推理开始和意图确认分别入库。恢复时验证宿主授权、源码、
  行情、成本和计划摘要，重建已确认的模拟账本。推理中断且结果未知时停止，
  `tokens_complete=false` 表示无法核实全部消耗。不会重发未知请求。
- 模型指令要求任一策略波动率超过 1,200 bp 时减仓，否则偏好 45% 最小方差。
  `threshold_matches` 按模型自己实际走过的账户状态评分。独立阈值对照会因持仓变化
  产生不同的后续波动率。两种比较分别衡量规则遵循和最终账户差异。

### 本地模型与故障验证

2026-12-15，使用 LLM3 的本地 SmolLM2 和 llama-cpp-python 0.3.38。
早期短提示下，模型有 19/39 次选择与阈值规则一致。将上限明确为收盘目标后，
曾同时运行两个模型任务，批处理默认各用 24 个逻辑核，两条组合路径超过 90 秒。
另有一次研究任务遇到源码变动触发完整性检查。保留这些失败，单独复测。
现将解码和批处理各限为两个线程，并在推理返回后重核时限。
同一配置下 LLM9 自审和独立复核仍各有 2/2 被宿主拒绝，四次分别使用
2,568、3,143、3,156、3,144 个令牌，耗时 4.53–5.53 秒。

最终提示下，每条组合路径有 13 次决策，12 次减仓和 1 次最小方差。
各有 1 次符合阈值规则，共 3/39。账本均通过直接重放，无额外 API 费用。
以下期末净值与佣金均以美元计。种子只改变合成行情。

| 种子 | 固定预算 | 最小方差 | 阈值策略 | 模型 | 模型账户佣金 | 令牌 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21401 | 98,992.59 | 99,769.65 | 99,184.34 | 100,222.08 | 66.28 | 2,426 |
| 21402 | 99,845.18 | 99,529.62 | 100,527.09 | 99,616.30 | 76.54 | 2,428 |
| 21403 | 96,801.38 | 95,344.83 | 95,475.60 | 97,185.46 | 59.92 | 2,419 |

固定和最小方差任务的完整账本分别匹配直接回放。每条路径另做 13 次超额请求，
全被独立风控拒绝，零成交和费用。提示版本及线程配置在开发中改变，无法把差异归因于
单一因素。用最终设置再次并发运行两类任务，三次组合任务耗时 2.63–2.85 秒，
与单独运行的三份账本摘要逐一相同，四次研究复核均在时限内拒绝了错误结论。
样本只验证协议和会计。模型常选低敞口，即使某些路径期末资产更高，
也没有稳定遵循指令。明确定义的阈值规则应由确定性策略执行。

<a id="llm11"></a>
## LLM11 · 自主模拟交易

以 [Phase 22 的本地经纪商和行情流](paper.md) 为执行环境。
[Phase 23 的持续账户](paper_accounts.md)另设可信宿主入口，LLM11 的旧任务不可直接迁移。进程内和独立进程
均可用。先安装 `.[tools,risk]`，使用本地 GGUF 另需 `.[qah,risk]`。
以下演练使用隔离账户和合成数据。第二条命令使用已有的可信权重，脚本不下载模型。

```bash
.venv/bin/python examples/paper_missions.py --paper-account drill --seed 21401
.venv/bin/python examples/paper_missions.py --paper-account drill --seed 21401 \
    --model outputs/models/smol-09816acd.gguf
```

为每种策略分别运行连续组和故障组。故障组在第一单已提交、尚未回执时杀掉本地经纪商
子进程。重新接入时，先查清未知订单，再从头投递 42 帧。前 22 帧是重复消息。
第 21 天收盘后有意停在次日开盘前，撤销挂单。对两组分别验证经纪商快照、
本地账本、订单唯一性和停止回执，用 21D 日频回放复核每次观测和最终账户。
跨任务比较时按提交顺序统一订单 ID，逐笔核对订单内容与回报，再核对现金、持仓、
费用、净值、选择和令牌数。详见新建目录下的 `comparison.json`，金额单位为美分。

### 分步运行与停机

```bash
paper_cli() { .venv/bin/python -m qfe_infra.paper --root outputs/paper "$@"; }
auth=(--paper-account drill --agent-rule minimum --authorize-paper-agent)
mid=$(paper_cli start "${auth[@]}" --clock replay |
      .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["mission_id"])')
paper_cli run "$mid" "${auth[@]}" --synthetic --lose-reply
paper_cli status "$mid"
paper_cli run "$mid" "${auth[@]}" --synthetic --limit 42
paper_cli stop "$mid" --paper-account drill
```

首次 run 和随后的 status 预期返回 2，并报告 `unknown=submit`。
第二次 run 用新进程恢复。把数组中的 `--agent-rule minimum` 换成
`--model outputs/models/smol-09816acd.gguf` 可改用本地推理。
stop 只需任务和授权账户，工作进程繁忙时也可发出。以 `stopped=true`
且 `working=[]` 为确认条件。已成交持仓保留。若对账进入 `blocked`，
本地视图保留上次确认的数据，即使经纪商已停机也需要人工核对。

- Python API 为 `qfe_infra.paper_mission.start_paper(root, model, grant=grant, paper_orders=True)`
  和 `resume_paper(root, mid, model, deliveries, paper_account=grant.account, paper_orders=True)`。
  `Grant`、`status` 和 `stop` 见 [Phase 22](paper.md)。研究、留出集和 LLM10 的
  `simulation` 授权均不能下模拟订单。通用 QAH CLI 和研究 MCP 无权管理此类账户。
- 每个合格收盘只可提出一次 [LLM10 的四选一意图](#llm10)。主机提供当时的资金、
  波动率和剩余额度，绑定任务、帧、账户输入与适配器版本。模型不能选择账户、改限额
  或发送裸订单。权重求解、风控、预留、成交和对账全部由确定性代码执行。
  自定义 Python 适配器运行在主机内，必须可信。权限检查不能隔离任意 Python 代码。
- 默认最多 13 步、4,096 个令牌、每次观测 768 字节，外部研究工具和试验额度均为零。
  Python 默认推理任务预算 90 秒，另受账户实际寿命约束。CLI 用 `--seconds` 同时设置两者，
  默认一小时。预算包含进程离线时间。重连不重置，模型返回后重新检查时限、行情年龄及停止信号。
  回放逻辑时钟和任务预算分别计时。阻塞推理依赖宿主管理超时。
- 推理前持久化唯一调用号和观测，意图与计划在下单前另行提交。已确认意图不会重新推理。
  推理结果未知时保留 `tokens_complete=false`，按 `unknown_inference` 停机。
  未知订单则必须先向经纪商按原键查单。即使重连再次失败也保留停机原因。

### 对照结果与局限

2026-12-15 复核 [CS329Z 的项目评估](https://cs329z.stanford.edu/project.html)和
[Codex App Server 的会话与事件接口](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md)。
本地 QAH 自行记录可核验的业务回执与预算，不依赖外部对话会话。
使用 Python 3.12.3、Pydantic 2.14.4、llama-cpp-python 0.3.38 与
[LLM3](#llm3) 的 SmolLM2-135M-Instruct Q4_K_M。上下文 512，种子 42，
解码和批处理各两个线程，单字母贪心解码。行情种子与模型种子分离。

| 行情种子 | 最小方差对照净值（美元） | 模型净值（美元） | 模型成交 / 撤销 | 费用（美元） | 令牌 | 阈值一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21401 | 98,932.11 | 99,405.19 | 4 / 3 | 8.34 | 557 | 1/3 |
| 21402 | 101,154.76 | 100,641.47 | 5 / 3 | 12.53 | 559 | 0/3 |
| 21403 | 99,585.30 | 99,768.78 | 6 / 3 | 12.75 | 558 | 0/3 |

三组对照与三组模型任务全部匹配各自的连续运行，无重复下单。
本轮模型任务连续组耗时 2.07–2.43 秒，恢复组 2.68–2.84 秒，模型 API 费用为零。
令牌、成交、撤销和费用均按单次模型任务计。阈值按模型自己的观测评分，恢复副本不重复计样本。
九次决策中八次减仓，只有一次符合指令。小样本支持验证恢复协议，无法证明模型的投资能力。
未接入在线数据商、外部券商或实盘。

### 离线历史与安装包复核

在仓库外安装 wheel，清空 PATH 后用不同进程调用 CLI。复用
[同一三股历史窗口](paper_feed.md#本地历史核验)和本地模型，
沿用分步示例的 `paper_cli` 函数。先将 `snapshot` 指向快照目录，再用相同参数创建两个独立任务。

```bash
auth=(--paper-account drill --model outputs/models/smol-09816acd.gguf --authorize-paper-agent)
frames=(--snapshot "$snapshot" --start 2023-11-16 --end 2024-01-03 --limit 62)
for mode in clean recovered; do
    mid=$(paper_cli start "${auth[@]}" --clock replay |
          .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["mission_id"])')
    if [[ $mode == recovered ]]; then
        paper_cli run "$mid" "${auth[@]}" "${frames[@]}" --lose-reply
    fi
    paper_cli run "$mid" "${auth[@]}" "${frames[@]}"
    paper_cli stop "$mid" --paper-account drill
done
```

断线组首次 run 同样预期返回 2。两组都在第 31 个交易日收盘后停止，
保留最后一批委托用于验证撤单。定价采用真实历史开收盘价，送达和执行时钟均为模拟。

连续组和断线组分别调用模型 5 次、消耗 933 个令牌，先选一次最小方差，再选四次减仓。
各提交 12 单，成交 9 单，停止时撤销 3 单，费用 12.20 美元，净值 99,979.00 美元。
恢复组确认了 1 笔未知委托，识别 22 帧重投。统一任务内的订单编号后，
两份完整经纪商快照相同。该窗口仅检查工程一致性，不能代表更广泛的股票或交易条件。

<a id="llm12"></a>
## LLM12 · 分开评估模型与运行时

按 [CS329Z 项目评估要求](https://cs329z.stanford.edu/project.html)预先确定基线和失败分类，
参考 [Codex App Server](https://github.com/openai/codex/blob/main/codex-rs/app-server/README.md)
区分任务状态、事件和执行结果。2026-12-15 复核上述资料和
[LLM2 客户端文档](#外部客户端)。配置和 MCP SDK 测试单列。可执行文件探测
不计为原生客户端推理，也不重复计入此前 Codex App Server 的验证。

```bash
.venv/bin/python examples/allocation_benchmark.py --paper-account drill
.venv/bin/python examples/allocation_benchmark.py --paper-account drill \
    --model outputs/models/smol-09816acd.gguf --model outputs/models/smol-7be6f65f.gguf
```

第一条只需 `.[tools,risk]`。第二条在 `.[qah,risk]` 下依次运行确定性基线和两款受信任的
本地 ChatML GGUF。脚本不会下载权重。在 [Python 入口](../src/qfe_infra/allocation_benchmark.py)
中还要显式传入 `paper_orders=True`。全部行情、账户和订单为本地合成演练。
每次调用在新目录先写 `manifest.json`，固定代码、模型文件摘要、种子、输入前缀、授权、
预算、评分和提示摘要。任务协议摘要为
`00e8fadb5ac4af11e80410a7d08b5af6571b1c8c660de0589a0dc5b276f5fb79`。
`results.json` 绑定清单摘要，逐次保留决策、失败、拒绝、令牌、耗时、恢复和账本摘要。
宿主为适配器提供独立观测副本，保留原始时点和请求绑定。中止任务仍计入已拒绝的决策，
已登记但经确认未提交的委托只计尝试。未能加载的模型单列，命令以 2 退出。配对不一致、执行失败或确定性对照失败也返回 2。
模型选择错误本身属于有效的实验结果。

- 用 21401–21403 三条路径，各取 72 个交易日的 13 次决策及前 21 日的 3 次决策。
  两者有重叠，不能当作独立样本。每条任务沿用 13 步、4,096 令牌、每次观测
  768 字节和 90 秒的上限。没有研究、留出集、外部下单或续权工具。
- 每种决策器先跑最小日频循环，再跑同输入的 QAH。两者共用相同的提示、结构校验、
  预算、风险和会计。最小循环没有持久化和模拟下单权限。QAH 在首次组合决策后重载，
  模拟账户在经纪商首次提交后丢失回执，重新接入、重放 42 帧并停机。
  没有提交的路径不能计入断线恢复分母。两条路径均按原决策重建日频账本，
  比较实际提示、逐次意图、令牌、拒绝原因和每日账户。经纪商另核对订单唯一性、
  持仓、费用、现金、净值和停止快照。两种执行路径的耗时差还包含经纪商与进程开销。
- 独立评分器检查三项显示波动率中是否有一项严格超过 1,200 bp。超过应选择
  `reduce`，否则选择 `minimum`。任务成功要求完整执行、证据核对通过、逐次正确且无拒绝。
  分母包含未完成路径。选择能影响后续波动率，因此另给每款模型六个完全相同的单步输入，
  包括 1,199、1,200、1,201 bp 及不同位置的高波动策略。单步不进入交易系统。
- `--repeats k` 对每个种子重复 k 次，按种子分组分别计算至少一次成功的
  `pass_at_k` 与全部成功的 `pass_all_k`。单步按输入分组。令牌和时间按所有尝试
  合计再除以成功次数。无成功时单位成本留空。用单调时钟记录每条任务耗时，
  包含 QAH 的建档、重连和停机。模型加载和后续独立日频复核不计入。
  `mission_elapsed_seconds` 保留[宿主任务计时](architecture.md#mission-duration-and-market-clocks)
  记录的耗时，过期和停机仍由宿主裁定。
  本地推理的外部 API 费用为零，未估算机器和电力成本。

### 本机结果

用 [LLM3 的 135M 权重](#llm3)和
[SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
的 [Q4_K_M 文件](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/tree/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec)
（SHA-256 为 `2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2`）。
llama-cpp-python 0.3.38，512 上下文，推理和批处理各两个线程，种子 42，单字母贪心解码。
以下每个任务各跑一次，18 组配对全部相符。表中每对只计一次，令牌包含输入和输出。

| 决策器 | LLM10 符合指令 | LLM11 符合指令 | 固定观测 | 完全成功的动态任务 | 组合重载 | 经纪商断线恢复 | 动态任务令牌 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 阈值规则 | 39/39 | 9/9 | 6/6 | 6/6 | 3/3 | 3/3 | 0 |
| 135M | 3/39 | 1/9 | 3/6 | 0/6 | 3/3 | 3/3 | 8,947 |
| 360M | 0/39 | 0/9 | 0/6 | 0/6 | 3/3 | 无订单 | 8,757 |

135M 在六个固定输入上一律减仓。360M 在动态任务中每次均请求 60% 敞口，
48 次都被 48% 限额拒绝，固定观测中也一律选择扩张。前者复现原先两项失败，
后者说明扩大同系列模型未修复这个提示下的错误。恢复保留了选择，无法替代规则检查。
这些数据只衡量给定指令和约束下的表现，不能推断模型的一般能力或市场收益。

另在 `41909f8` 上以 `--repeats 2` 运行，36 对中有 35 对完整匹配。
135M 在 21401 的第二次 LLM10 任务中途停止。已执行两次推理，共 370 个令牌，
轨迹耗时由 0.237 秒退至 0 秒，触发 `budget_exhausted`。本机另测到约 0.52 秒的
系统时钟回拨。该任务保留在分母中，全程 36 对没有被拆成 36 个独立的市场样本。
后续增加了单调时钟计时和人为回拨的自动化测试。评测器记录中止前的耗时，
不改变授权时限，也不为未完成的路径计恢复成功。

在 `5022a92` 上重跑单次基准，18 对全部完成并匹配。逐项提示、意图、令牌、拒绝原因、
日频账本摘要和六次单步选择都与首轮一致。三条行情合计，最小循环的两类动态任务
在规则、135M、360M 下分别耗时 0.29、11.55、21.75 秒，QAH 为 28.55、22.50、
27.47 秒。QAH 规则组每个成功任务平均约 4.76 秒。两款模型都没有完整成功的动态任务。
本次与全量测试同时运行，进程调度和启动延迟影响总耗时，不能据此为模型速度排序。

### 任务预算与回拨

后续全量测试在研究任务和模拟回放中再次观察到系统时间先于任务起点。
对于相对时长预算，Linux 上将同次开机的 `CLOCK_BOOTTIME`、启动标识摘要和已计时长
随事件一起持久化。校时不会退回已计时长，离线和休眠也消耗预算。
带明确到期时间的任务和使用当前行情的模拟授权仍会拒绝早于创建时刻的系统时间。
无法核实已计时长时停止。旧检查点和没有该时钟的主机沿用原系统时间检查。
详细边界见[计时设计](architecture.md#mission-duration-and-market-clocks)
和[跨进程测试](../tests/test_mission_clock.py)。

在 `a338da3` 用同一组模型、种子和 `--repeats 2` 重跑，**36/36 对**完整匹配。
36 份 QAH 轨迹耗时均单调不减，逐一核对两次运行的提示、动作、令牌、拒绝原因和账本，
均与单次基准相同。规则、135M 和 360M 的动态任务分别有 12、0、0 次完全成功，
对应的 `pass_at_k` 与 `pass_all_k` 均分别为 1、0、0。18 次组合重载和实际触发的
12 次模拟经纪商断线全部恢复。三个决策器的经纪商委托数分别为 46、48、0，
停止时分别撤销 16、18、0 笔。

<a id="llm13"></a>
## LLM13 · 跨任务证据记忆

[受控对照和接口](evidence_memory.md)比较同一预算下的私有任务与获准读取历史的任务。
宿主从已核验的 QAH 终态或阶段 25 冻结报告构造证据。重复实验只评估引用和可计算性。
任务输入包含受预算限制的引用及极性，来源正文、读写器与授权均留在宿主。
与 [LLM4](#llm4) 的单任务记忆分开，默认不跨任务共享。

<a id="llm14"></a>
## LLM14 · 文献与可证伪假设

[离线文献任务](literature.md)将一周反转现象与竞争解释分别定位到两篇论文，
预先登记主检验、反证、固定样本和停止规则。两个本地模型各试两种菜单顺序。
v1 两者均答对 3/10，v2 改用新版文献概述后 SmolLM2-135M 和 360M 分别答对
6/10 和 3/10。两版均无合格的模型提案。规则对照的两个合格提案共用一份登记。
提案评估到此结束，研究收益仍未知。

<a id="llm15"></a>
## LLM15 · 隔离代码执行

[算术程序与修复基准](research_code.md)延续 LLM14 的合成训练前缀，分别评价首次生成和
注入错误后的修复。宿主单独授权、核验窗口、评分并保存受限回执。
[工作进程](isolated.md)缺少命名空间时拒绝运行。两个本地模型均未通过数值检查。

<a id="llm16"></a>
## LLM16 · 因子发现

[等预算研究](agent_discovery.md)固定每个规划器的 24 项试验，比较首份样本判读与
新样本复制。规则和两款本地模型共保留六项训练失败，全部 72 项按原状态重放。
两个模型各判对 3/12 和 1/12。模型解读没有改变实验结论或研究权限。

<a id="llm17"></a>
## LLM17 · 研究团队

[调度与配对评测](research_teams.md)共享 24 次研究试验与重放，先判两份证据再裁决。
复核者独立接收复制样本，宿主以穷举块翻转和独立复算核验裁决。单人组与三角色组
在相同调用和 token 消耗下成绩相同。两款模型分别裁决正确 5/12 和 2/12。

<a id="llm18"></a>
## LLM18 · 长期自主模拟管理

[年度回放与独立核算](paper_management.md)使用持续模拟账户和三份短期任务。
两份本地模型在 AAPL 和 CAT 合计 51 个历史回撤触发点都没有选择规定的防御仓位。
逐笔核对通过只能说明宿主记录和结算一致。模型仍无权续约、继承前任授权或改写风险约束。

无效的模拟管理回复不会生成可执行的提案或触发重试。能核实令牌数时记录
`invalid_reply` 和实际用量，不保存原始回复。用量未知时保留尚未确认的推理记录和
`tokens_complete=false`。两种情况都不能沿用该任务发起下一次决策。

## LLM19 · Fundamental research

The [issuer mission](issuer_mission.md) gives a script and two local models
the same filing history, budget and four decisions. The reviewer reconstructs
the statements from a journal, checks the forecast and valuation, and requires
a falsifiable downside. Both models missed the amendment in every eligible
case. The independent reviewer rejected all twelve model submissions.
Issuer research uses a separate grant with no holdout or order access.

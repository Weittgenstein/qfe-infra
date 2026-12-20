# QFE Infra 开发指引

与用户用中文交流。项目以命令行、Shell 脚本和 Python API 为主要入口，保留离线报告。
不建设 GUI、Web 前端、TUI 或交互式菜单。项目全称为 Quantitative Finance & Economics Infrastructure，
展示名为 QFE Infra，发行包名为 `qfe-infra`。新示例使用 `qfe_infra` 导入、
`python -m qfe_infra` 或 `qfe`。保留 `quant_engine` 的导入和 CLI 兼容性，
两种名称共享同一份实现和类型，见[包名迁移说明](docs/publishing.md#project-identity)。
实现与包资源放在 `src/qfe_infra/`，`src/quant_engine/` 仅维护旧导入与命令入口。
新增工作区采用[当前客户端标识](docs/llm_agents.md#client-identifiers)，保留历史协议和授权边界。

遵循[基础设施与用户项目的分工](docs/architecture.md#infrastructure-and-user-projects)。
项目提供可执行的金融与经济模型、参考校准和独立验证。用户自托管，自行控制数据、算力、
拟合结果、策略和账户。跨模型研究须注明时点、单位和额外假设，分别验证定价、预测和决策结果。

[参考模型与研究项目](docs/architecture.md#reference-models-and-research-projects)分开维护。
通用模型提供可执行实现、参考校准和独立核验，公开估计快照须有单独版本和数据截止时间。
旗舰示例是使用公开 API 的参考研究项目，行业设定、合成环境与策略留在示例中。
更换行业或数据提供者时，核验信息集与账户，禁止研究程序读取模拟器私有状态。

## 新对话从这里开始

1. 先运行 `git status -sb`、`git log -5 --oneline`，核对未提交改动并保留用户工作。
2. 阅读 [README](README.md)、[路线图](docs/roadmap.md) 和[架构决策](docs/architecture.md)，
   再按任务核对源码、测试和专题文档。用户明确指定的任务优先。
3. 用户只说“继续”时，从路线图的 **Next milestone** 检查第一个尚未完成的验收项。
   完成后按[默认执行顺序](docs/roadmap.md#execution-sequence)推进 Phase、CE、LLM 三条路线，
   同步唯一的下一验收项。已实现范围以代码、测试与 Git 为准，按编号和名称核对。

## 文档分工与对话交接

- 本文件维护开发规范和长期协作偏好。README 介绍项目能力和快速上手方式。
- 架构文档记录技术选型、模块边界与决策理由。路线图维护阶段进度、下一步和验收标准。
- [使用指南](docs/getting_started.md)和[工作流索引](docs/workflows.md)链接到各专题文档。
  增加模型族时同步[模型索引](docs/models.md)，将代表性结论与[研究证据](docs/research_evidence.md)中的数据、检验和局限对应。
  在[验证记录](docs/validation.md)中注明版本、环境、范围和局限。跨文档引用时优先链接原文。

新对话可直接按上述步骤接手。用户要求交接时，在对话中生成简短的可复制提示词，
仅补充从仓库和 Git 无法得知的必要信息，如未提交改动的意图、临时约束或尚未记录的验证结果。
若无额外信息，只需提示按本文件继续。交接提示词不写入仓库，不包含凭据或个人信息。

## 开发与验证

- 在项目根目录使用现有 `.venv/bin/python`。先跑相关测试，复用已有模块，小步实现。
  重要功能或修改补自动化测试及必要文档，阶段完成时同步路线图的状态与下一验收项。
- 保持 Python API、CLI 和回测行为兼容。Python 基础流程应能独立运行。按[架构分工](docs/architecture.md#languages-and-dependencies)，
  Julia 用于计算经济学，C++20 仅用于有基准支持的原生模块。模型、资产类型与仿真频率分别建模。
- 优先[复用成熟库的公开接口](docs/architecture.md#library-reuse)，由项目定义模型假设、时点和验收标准。
  对关键结果用解析解、独立公式或小型参考实现交叉验证，记录依赖版本与数值误差。
- 保留时点可得性、标签成熟、滚动样本外预测、收盘生成信号和后续开盘成交等约束。
  新数据要验证未来修订不改写历史，用账本核对成交、持仓、现金和净值。
- 全量测试使用 `.venv/bin/python -m pytest -q`。数据库集成测试仅使用独立可丢弃的
  `quant_test_*` 数据库，见[数据库指南](docs/datasets.md#tests-and-current-limitations)。
  区分合成、离线历史和真实在线验证，不把跳过的测试记为通过。
- 按[治理规则](GOVERNANCE.md)在功能分支开发，维护者的变更同样通过 PR 合并到 `main`。
  通过测试后及时创建本地 Git 提交。执行 `git diff --check`，仅暂存相关文件，
  复查暂存差异并执行 `git diff --cached --check`。未获明确指示不要推送远程。
- 项目采用 [Apache-2.0](LICENSE)。按[贡献指南](CONTRIBUTING.md)核对拉取请求的 DCO 签署，
  不代他人签署。变更版本时同步包元数据、回测版本和 [CITATION.cff](CITATION.cff)。
- 不提交凭据、真实行情或财报、数据库备份、缓存、训练产物或生成报告。
  汇报功能、验证结果、提交哈希、设计选择和未解决事项。

## LLM Agent 工程

- [术语与职责](docs/architecture.md#agents-and-llm-agents)中，Agent 指经济或仿真中的决策主体，
  LLM Agent 指由语言模型驱动、能使用工具的任务执行者。项目服务于人类研究员和 LLM Agent。
- 让 Codex、Claude Code、Antigravity（`agy`）和自研 Harness 复用同一套领域工具。
  自研任务循环、状态恢复、上下文管理、权限与评估，聚焦长期自主研究和模拟交易。
  保持 QFE Infra 的基础流程无需 LLM 即可运行，不建设对话产品。
- 以 Stanford CS329Z（2026 秋季）为 LLM Agent 工程最低基准，参考开源 Codex Harness。
  按[工程与评估规范](docs/llm_agents.md)核对当前官方资料、版本和实测结果。
  从首个工具开始验证时点、失败恢复、权限边界、成本和可复现性。
- 研究、留出集评估、模拟下单分别授权。模型不得自行放宽约束或绕过独立风控。
  任何实盘部署都需要单独的明确决定。

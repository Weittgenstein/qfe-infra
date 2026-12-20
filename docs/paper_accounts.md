# Phase 23C · 跨任务模拟账户

[账户](../src/qfe_infra/paper/account.py)持有行情游标、现金、持仓、挂单和停止状态。
短期任务只获得一份有截止时刻的授权。没有任务时可以持续送入行情，直至策略有足够的
历史信息。可信宿主负责审核策略并持有写权限。可由人工、规则或经过独立审核的程序提出
指令。模型不能直接取得账户对象、CLI、文件系统或续权功能。

## 使用方法

安装 `.[tools]`，从原始美元日线快照回放另装 `.[research]`。金额输入用十进制美元。
以下示例使用新目录和已有的 2022–2024 三股快照。将 `snapshot` 指向快照目录。

```bash
root=$(mktemp -d)
ledger_cli() {
  .venv/bin/python -m qfe_infra.paper.manage --root "$root" --account demo "$@"
}
ledger_cli create --clock replay
ledger_cli advance --snapshot "$snapshot" --limit 22
key=$(ledger_cli authorize --task allocation --allow-paper-orders \
     --expires-at 2022-01-22T00:00:00Z --max-orders 1 |
     .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["key"])')
ledger_cli submit --task allocation --key "$key" --close-seq 22 --changes '{"AAPL":7}'
ledger_cli advance --snapshot "$snapshot" --limit 24
ledger_cli revoke --task allocation --key "$key"
ledger_cli stop
ledger_cli verify
```

第二次 advance 重投 22 帧并接受两帧。提交数量是带符号的整股变动。也可以
`advance --input deliveries.jsonl` 逐条送入 [Tick](paper_market.md)，用 status
读取最近确认的检查点。对未绑定的输入可在 advance 添加 `--history facts.json`
或 `--djia-sample`，按[时点映射](paper_securities.md)写入稳定 ID。
同一账户应始终使用相同的身份约定。只有授权和续权命令返回任务标识 key，仅用于匹配本机任务。
`--expected-checksum` 放在子命令之前，核对外部留存的上次确认摘要。
成功返回 0 和 JSON。操作或访问失败返回 1，参数错误返回 2。
批次失败时已提交的前缀仍保留，检查状态后从源头重投。

## 时钟与授权

- `wall` 默认使用主机 UTC，禁止外部改写。离线 `replay` 随接收时间或显式
  `as_of` 单调推进，不能进入未来。重复通知不会重置行情年龄。观察到更晚时刻的重投
  或拒绝也不能回滚时钟。先后顺序按开盘、同日收盘、后续日期开盘校验。
- 授权绑定账户、任务、唯一标识、截止时刻、订单数和单笔金额。一次只能有一个有效任务。
  到期时刻不含在授权内。到期、撤权和永久停机均撤销余单。新任务不能继承旧令牌。
  停机后仍可估值、接收公司行动和处理退出。可启用[定时监督](paper_supervision.md)，未启用时宿主须在空闲时调用
  `heartbeat` 使过期进入日志。status 展示的是上次检查状态。重启后的首个开盘会先检查时限。
- 每个收盘至多一次原子批量提交。同一有效授权和相同参数的重试不产生第二批。
  订单 ID 绑定账户、收盘序号和证券。默认行情有效 60 秒，每份授权 64 单、
  每单最多 42,000 美元。买入时按总敞口 48% 和单证券 42% 独立复核，
  不预支其他卖单的资金或减仓效果。次日按开盘可成交额和扣费后净值再检查。
  跳价超限则撤单，既有持仓的市值变化不会触发强制抛售。缺报价持仓导致净值未知时停止新批次。
- [结算规则](paper_settlement.md)先按前持仓派息再拆股。收盘缺日量时，上游应明确
  提供可交易状态。仅开收盘价格无法证明流动性。当前无实盘、外部券商、滑点或冲击模型。

## 恢复与边界

`Account.create(root, account, ...)` 仅用于首次开户，`Account(root, account,
expected_checksum=...)` 重新接入。授权和提交分别用 `authorize(..., paper_orders=True)`
和 `submit(mandate, close_seq, changes)`。用 `advance(tick)` 推进行情，
`history()` 重放验证，`revoke(mandate)` 交接，`stop()` 永久锁住下单。
Python 中金额均用每美元 10¹² 个单位的整数。CLI 的 `*_usd` 为无损十进制字符串，
回报中的 `price`、`cash` 和 `fee` 保留整数单位。

一个本地 SQLite 事务提交每个命令、回报、哈希链和当前检查点。启动、显式校验
和发现其他写入者时重放日志。进程运行中只向数据库追加新指令并更新当前检查点，
没有每次传输全部历史的要求。完整校验耗时和读取空间随历史增长。哈希链检测不一致，
无法自行证明重启后整库未被旧副本替换。需在账户目录之外保留可信摘要并在接入时提供。
目录仅供同一可信操作系统用户使用，授权标识不构成跨用户身份认证。

[Phase 22](paper.md) 的美分账户和 [LLM11](llm_agents.md#llm11) 的独立经纪商
进程仍保留原协议。v2 本地账本使用单库事务，不能直接重开 v1 任务或据此推断跨系统交付保证。

# Phase 28 · Alpaca 模拟账户只读核对

[外部适配器](../src/qfe_infra/paper/external.py)供可信宿主核对一个已知模拟账户和
一笔已存在的订单。它只发两种 GET，请求失败不会重试。没有提交、撤单、替换或实盘路径。
本项目仅用合成响应和离线传输替身做过验证，**未验证外部账户连通性**。

## 核对协议

按 [Alpaca 的环境划分](https://docs.alpaca.markets/us/docs/paper-trading)和
[Trading API 认证说明](https://docs.alpaca.markets/us/docs/authentication)，
模拟账户使用独立凭据，唯一允许的站点为 `https://paper-api.alpaca.markets`。
适配器使用系统信任库验证 TLS 证书和主机名，直接连接，忽略代理设置，不跟随重定向。
若环境变量 `APCA_API_BASE_URL` 已设置，必须与上述地址完全相同。
若设置了 `ALPACA_PAPER_TRADE`，其值须为 true，大小写不限。

1. 用 [GET /v2/account](https://docs.alpaca.markets/us/reference/getaccount-1)
   核对账户 UUID、币种 USD、ACTIVE 状态、现金和账户权益。账户冻结、交易受限或
   用户暂停交易均中止核对。现金与权益须非负，以[账户原子](paper_market.md)精确比较，
   一美元为 10¹² 个原子。请求中不带账户号码。
2. 仅在账户核对通过后，按原有客户订单号调用
   [GET /v2/orders:by_client_order_id](https://docs.alpaca.markets/us/reference/getorderbyclientorderid)。
   用[官方订单字段](https://alpaca.markets/sdks/python/api_reference/trading/models.html#order)
   核对订单 UUID、客户订单号、证券、买卖方向、委托股数、累计成交股数、成交均价和
   [生命周期状态](https://docs.alpaca.markets/us/docs/orders-at-alpaca)。
   客户订单号沿用 `Ticket.client_id`，必须与外部原键完全相同，不截断或生成替代键。
   两次请求共用同一对凭据。订单响应如含账户 ID，也须匹配。
3. 每次接收都要求 HTTP 200、独立的
   [X-Request-ID](https://docs.alpaca.markets/us/docs/getting-started-with-trading-api)
   和 GMT 格式的 HTTP Date。服务端日期与宿主接收时间相差至多 5 秒。
   订单提交不晚于更新，更新不晚于接收后 5 秒，终态时间须落在提交与更新之间。
   事件时间必须含时区，最多保留九位小数秒。每次套接字操作超时为 5 秒，
   响应正文上限 64 KiB。拒绝重复 JSON 字段、非有限数值和无法精确换算的数量或价格。

仅核对普通交易时段、整股、按股数指定的美国股票 DAY 市价单。状态限于
`accepted`、`new`、`partially_filled`、`filled`、`canceled`、`expired`、`rejected`。
部分成交后撤单或到期仍可保留累计成交。外部累计股数不能当作
[本地经纪商](paper_broker.md)的逐笔成交增量入账。两次查询期间账户可能变化，
不提供跨端点的原子快照，也不校验全部持仓、逐笔成交或费用。
本接口不会推进[持久模拟账户](paper_accounts.md)、变更授权或解除停机。

## 宿主接口

安装 `.[tools]`。宿主先从独立记录构造 `PaperCheck`，字段包括显式 `mode="paper"`、
带时区的 `expires_at`、`account_id` 和 `order_id` 两个 UUID、原子单位的
`cash_atoms` 和 `equity_atoms`、既有 `Ticket`、`status`、非负累计整股数
`filled_qty` 和原子单位的 `average_atoms`。订单方向由带符号的 `Ticket.signed` 决定。
尚未成交时预期均价填零。每次读前及接收时均检查授权到期和宿主时钟回退。

- **离线**调用 `confirm_paper(expected, allow_paper_lookup=True, transport=reader)`。
  可信测试函数 `reader(target)` 只获得相对请求路径，返回
  `Reply(status, request_id, date, body)`，正文为 UTF-8 JSON 字节。
  适配器不加载凭据，回执的 `source` 固定为 `offline`。
- **外部**查询需宿主单独获得明确授权。省略 `transport` 且显式传入
  `allow_paper_lookup=True` 才允许使用专用的 `QUANT_ALPACA_PAPER_KEY_ID`
  和 `QUANT_ALPACA_PAPER_SECRET_KEY` 环境变量。只在内存中构造认证头。
  禁止将凭据写入预期对象、脚本、命令行参数、报告或模型上下文。
  适配器不读取通用交易凭据，也不通过密钥前缀推断账户类型。
- **证据**包括预期内容 SHA-256、两次接收时刻、请求 ID 和响应正文各自的 SHA-256。
  仅当可信宿主经内置 HTTPS 通道确认两次响应后才返回 `source="paper_https"`。
  摘要只能辅助复核，不能单凭一份可复制的回执证明在线访问、持续可用或实盘能力。
- **失败**时，授权不足或时钟回退抛出 `PermissionError`，明确冲突抛出 `Conflict`。
  超时、重定向、404、鉴权失败和响应无法核验均按 `Disconnected` 处理。
  宿主应暂停依赖此证据的操作，保留原意图并独立调查。查无回报不能证明订单未提交。

## 离线复核

```bash
.venv/bin/python -m pytest -q tests/test_paper_external.py
```

[测试](../tests/test_paper_external.py)使用 Python 3.12.3、Pydantic 2.14.4、
pandas 3.0.6 和 OpenSSL 3.0.13。所有网络连接由测试替身拦截。
覆盖授权缺失及中途到期、地址错配、账户不符、买卖与部分成交、终态时间冲突、
纳秒级更新倒序、请求 ID 复用、失效响应、失败脱敏与重定向拒绝。
测试密钥和账户均为虚构，未访问任何经纪商账户或行情。

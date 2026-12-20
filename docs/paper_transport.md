# Phase 22 · 本地模拟经纪商进程与断线演练

[ProcessBroker](../src/qfe_infra/paper/transport.py) 在单独的 Python 进程中运行
[PaperBroker](../src/qfe_infra/paper/broker.py)，复用相同的[账户和消息契约](../src/qfe_infra/paper/contract.py)。
适用于 Linux 或 WSL 下的本地演练。数据只写入宿主指定的专用 SQLite 文件。
依赖项目的 `.[tools]` 可选包。使用受信任的解释器、项目安装目录和账户目录，
一个账户由一个宿主控制。进程分离能演练连接中断，双方仍拥有同一操作系统用户的权限。
没有网络服务、实盘路由或外部经纪商凭据。

## 复现丢失确认

以下示例使用一次性目录，直接给模拟经纪商提供合成历史时钟。它只检验传输与持久化。
上层的实时性检查、信号授权、订单意图日志和独立对账仍由宿主负责。

```python
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from qfe_infra.paper.contract import Disconnected, Frame, Order
from qfe_infra.paper.transport import ProcessBroker

with TemporaryDirectory() as root:
    path = Path(root) / "demo.db"
    order = Order(client_id="buy-1", frame_seq=2, symbol="AAA", signed=5)
    with ProcessBroker(path, "demo", create=True, initial_cash=500_000) as broker:
        for seq, kind, hour in [(1, "open", 15), (2, "close", 21)]:
            broker.advance(Frame(seq=seq, kind=kind, prices=(("AAA", 10_000),),
                                 at=datetime(2025, 1, 6, hour, tzinfo=timezone.utc)))
        broker.lose_next_reply()
        try:
            broker.submit(order)
        except Disconnected:
            pass
        else:
            raise AssertionError("Expected a lost acknowledgment")

    with ProcessBroker(path, "demo") as reconnected:
        assert reconnected.lookup(order.client_id) == order
        snapshot = reconnected.snapshot()
        assert snapshot.orders == (order,)
        assert [u.status for u in snapshot.updates] == ["accepted"]
        assert not snapshot.positions and snapshot.cash == 500_000
```

- `create=True` 只用于首次开户。重接时指定原文件和原账户，默认拒绝创建缺失账户。
  `initial_cash`、成交价与佣金均以美分计。
- `lose_next_reply()` 让子进程在下次正常完成 `submit` 后、写回确认前对自身发送
  `SIGKILL`。查询不会消耗该开关。委托已被记录，成交仍要等到下一交易日开盘。
- `Disconnected` 表示调用方未能确定最终状态，不能据此判断委托失败。适配器不重发。
  重接后先按持久化的 `client_id` 查单，再用完整快照核对订单内容、更新、现金、持仓和费用。
  查到订单也可能已被拒绝或撤销。若找不到订单，须由宿主重新判断能否发送原意图。
  同键更改内容会引发 `Conflict`，不能换新键重试同一个经济意图。
- 使用 `with` 或显式调用 `close()` 回收进程。断开不撤单。只有 `halt()` 才持久停机并撤销挂单。

## 通道约束与测试

宿主通过 [subprocess](https://docs.python.org/3/library/subprocess.html) 启动当前解释器和
固定的已安装模块文件，使用隔离模式、精简环境和私有标准输入输出管道。账户文件由宿主
在启动时指定。协议 `paper.stdio.v1` 按行发送 UTF-8 JSON 数组，含版本、递增序号、操作
或回复状态、消息体。首包绑定账户。后续只允许查快照、查委托、推进时钟、提交委托
（含故障演练）和停机。协议不接受程序、端点、文件路径、SQL 或动态方法名。
双方核对序号，拒绝重复键并用 [Pydantic](https://docs.pydantic.dev/latest/concepts/json/)
验证结构。每包上限 4 MiB，包含换行。完整快照超过限制时连接失败，无法通过此通道继续
对账，需离线检查账户。当前实现适合有限规模的验收演练。

单连接同一时间只允许一项调用。[非阻塞管道](https://docs.python.org/3/library/selectors.html)
读写共用一个单调时钟截止时间。每次交换默认 5 秒，允许设置 `0 < timeout <= 60` 秒。
初始绑定包括等待子进程导入依赖。创建操作系统进程、编解码及回收时间另计，
终止后最多等待 1 秒。超时、连接中断或错误回包导致当前连接失效。

```bash
.venv/bin/python -m pytest -q tests/test_paper_transport.py tests/test_paper_broker.py
```

[传输测试](../tests/test_paper_transport.py) 实际杀死提交前和提交后的子进程，用
`SIGSTOP` 模拟无响应，对照直接读取的经纪商状态。另核验大快照分段读写、拒绝非法操作、
同键重放、部分成交和撤余。未连接第三方交易系统。

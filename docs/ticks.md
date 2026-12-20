# Phase 19 · 逐笔数据的序列检查

[Python 接口](../src/qfe_infra/ticks.py)按本地接收顺序检查单个会话内的消息头。
Phase 20A 负责将通过检查的行情内容映射到交易、报价、价位和订单。
日线回测、逐条检查及默认批处理均无需构建原生库。

## 时钟和序号

按 `(venue, channel)` 隔离序号域，同一域内一次增量应使序号加一。
供应商解码器必须先将证券代码、场所和频道映射到正确的流，按源协议处理分包、
会话切换和序号重置。跨域共享本地接收时钟，同一接收时刻按输入行序处理。
本模型要求交易所与本地时钟已同步。不能按交易所时间重排迟到消息。

| v1 消息头 | 类型 | 含义 |
| --- | --- | --- |
| `venue`, `channel` | 各 uint32 | 场所和频道的非负整数 ID |
| `sequence` | 非负 int64 | 域内序号，可从零开始 |
| `exchange_ns`, `receive_ns` | 各非负 int64 | 自 Unix 纪元起的纳秒数，接收不早于交易所 |
| `snapshot` | uint8 | 完整快照为 1，增量为 0，创建 `Tick` 时用布尔值 |

`TICK_DTYPE` 逐字段小端，无填充，每条 33 字节。序号推进时该频道的交易所时间
必须非递减。重复或迟到的低序号消息可携带较早的交易所时间。每个域只保存所见
最大序号、对应交易所时间和是否可用，状态空间随频道数增长。

- `SNAPSHOT` 安装新快照。未就绪时允许快照等于当前最高序号，也可直接覆盖缺失区间。
- `APPLY` 接受已有快照之后的连续增量。
- `GAP` 在正常接收时发现缺口，立即使本地状态失效。
- `WAIT` 初始或失效后继续记录新序号，等待覆盖所见最大序号的完整快照。
- `STALE` 忽略旧包及重复包。序号相同的消息按重复处理，不检查负载一致性。

```python
from qfe_infra.ticks import SequenceTracker, Status, Tick, pack, scan

events = [Tick(1, 0, 40, 100, 110, True), Tick(1, 0, 42, 105, 120),
          Tick(1, 0, 42, 106, 120, True), Tick(1, 0, 43, 107, 121)]
tracker = SequenceTracker()
assert [tracker.update(t) for t in events] == [
    Status.SNAPSHOT, Status.GAP, Status.SNAPSHOT, Status.APPLY]
rows = pack(events)
assert scan(rows).tolist() == [1, 3, 1, 2]
```

逐条或跨文件连续读取时复用一个 `SequenceTracker`。每次批处理调用从空状态开始，
必须传入完整会话或以独立快照开头的分段。无效字段和时间逆序触发异常。
批处理校验失败时不返回部分结果。调用者在接收时点截断输入，再进行时点研究。

## 可选 C++20 批处理

The S7 build produces `libqfe_ticks.so` and the compatibility library
`libquant_ticks.so` from the same scanner. Both export `qfe_ticks_scan_v1`
and `quant_ticks_scan_v1`. The Python loader prefers the new symbol and
accepts an older library with only the original v1 symbol.

`NativeScanner("outputs/ticks-release/libqfe_ticks.so").scan(rows)` 通过标准库
`ctypes` 一次调用[版本化 C 接口](../native/ticks.h)。显式传入可信本地构建的路径。
调用者持有一维、连续的输入数组，调用期间不得并发修改或撤销映射。
NumPy 为输出分配每行一个字节，C++ 按字节复制未对齐的标量，函数返回时释放频道状态，
不持有 Python 对象、回调或跨调用指针。该版本仅在小端 Linux 上验证。

```bash
.venv/bin/python examples/tick_benchmark.py

cmake -S native -B outputs/ticks-release -DCMAKE_BUILD_TYPE=Release
cmake --build outputs/ticks-release
ctest --test-dir outputs/ticks-release --output-on-failure
.venv/bin/python examples/tick_benchmark.py --native outputs/ticks-release/libqfe_ticks.so
.venv/bin/python -m pytest -q tests/test_ticks.py

cmake -S native -B outputs/ticks-check -DCMAKE_BUILD_TYPE=Debug -DTICK_SANITIZERS=ON
cmake --build outputs/ticks-check
ctest --test-dir outputs/ticks-check --output-on-failure
```

保留启用 AddressSanitizer 和 UndefinedBehaviorSanitizer 的独立测试程序。
调试库仅供配套 CTest 使用。2026-12-15 Release 和调试测试均通过，后者因
LeakSanitizer 与 ptrace 冲突在沙箱外运行。pytest 在独立临时目录编译 Release 库，
对随机交错、重复、过期快照、断档、极值序号及非法记录检查逐行结果和首错位置。

## 固定输入基准与决策

[离线基准](../examples/tick_benchmark.py)默认使用 65,536 条合成消息、2 个场所、
每处 8 个频道。每个频道每 128 条重复一个固定模式。按位置直接构造独立期望值。
共 1,024 条快照、62,976 条连续增量，缺口、等待与过期各 512 条。
输入 SHA-256 为 `08e473f7fd0306490ea7a5e1d79f61ae1df77b971cb17047b20d1567b8823fda`。
`outputs/ticks/<运行编号>` 下的 JSON 和 CSV 记录环境、摘要与各轮原始纳秒数。

每个组合在独立进程预热 2 次后重复 101 次，每次校验全部输出。计时含重建频道状态、
输入检查和分配结果。文件打开、磁盘读取预热、组装数组、校验结果和加载动态库在计时外。
延迟是整批耗时，吞吐量取批大小除以中位耗时。峰值 RSS 包括解释器、依赖及校验数组。
输入占 2,162,688 字节，输出占 65,536 字节。

本地一次测量使用 AMD Ryzen AI 9 HX 370、WSL2 x86-64、Python 3.12.3、NumPy 2.5.3、
CMake 3.28.3、GCC 13.3.0，编译选项 `-O3 -DNDEBUG -std=c++20 -fPIC`。

| 后端和存储 | 百万条/秒 | p50 毫秒 | p95 毫秒 | p99 毫秒 | 峰值 RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 数组 | 2.70 | 24.228 | 38.841 | 49.424 | 105.00 |
| Python 只读内存映射 | 2.68 | 24.482 | 31.382 | 44.470 | 105.56 |
| C++ 数组 | 246.03 | .266 | .301 | .315 | 105.56 |
| C++ 只读内存映射 | 397.64 | .165 | .195 | .268 | 105.56 |

普通数组中位加速约 91 倍，因此保留可选的批量序列检查内核。逐条更新仍用 Python。
内存映射支持直接读取预打包的 `.npy` 会话。工作集很小，未绑定 CPU，测量受缓存和
调度影响，不能据此断言映射比普通数组更快。结果仅涵盖消息头检查，未测量供应商解码、
订单簿更新、交易撮合或网络延迟。

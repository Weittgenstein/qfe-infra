# LLM15 · 隔离计算数值因子

[`execute`](../src/qfe_infra/isolated.py) 接受一段算术源码和一批独立窗口。
调用方须先获得执行授权，按时点构造窗口，并决定哪些输出可以交给模型。
表达式可原样返回某一列，不能向运行器提供凭据、未获授权的数据或未来标签。

```python
from qfe_infra.isolated import execute

result = execute("def factor(x): return -(x[-1] / x[0] - 1.0)",
                 ((2., 4., 6.), (8., 4., 2.)))
assert result["status"] == "ok" and result["isolated"]
assert result["values"] == [-2., 0.75]
```

每行是从旧到新的正有限收盘价，使用等宽的非空元组，元素限 Python `int` 或 `float`，
以双精度传送。仅接受单一 `def factor(x)` 和一条 `return`，允许整数和浮点字面量、
带整数常量下标的 `x`、括号、一元正负号及四则运算。负下标从末尾算起。
禁用注释、调用、导入、属性、切片、赋值、循环和其他语法。
固定[工作进程](../src/qfe_infra/_isolated_worker.py)在隔离后用
[`ast.parse`](https://docs.python.org/3/library/ast.html) 转为受限栈指令，
不对生成代码调用 `eval` 或 `exec`。每行独立计算，任一中间结果非有限、
除零或越界都会使整批失败。

## 运行条件与隔离范围

本机验证使用 Linux x86-64、系统 CPython 3.12 和 `/usr/bin/bwrap` 0.9.0。
依赖 Ubuntu 式系统目录、与调用端同主次版本的系统 Python、可封存的 Linux memfd
及非特权用户、网络等命名空间权限。缺少运行时或权限时返回 `isolation_unavailable`，
不回退执行。受限容器可能禁止嵌套命名空间。在支持的宿主上运行
`.venv/bin/python -m pytest -q tests/test_isolated.py`，分别核对通过和跳过的数量。

- 按 [Bubblewrap 隔离说明](https://github.com/containers/bubblewrap)及
  [参数定义](https://manpages.debian.org/testing/bubblewrap/bwrap.1.en.html)，
  每次新建命名空间，禁用内层用户命名空间，移除进程能力，清空环境。
  网络只见独立回环接口。只读根仅映射系统解释器、标准库、动态加载器、必要共享库和
  固定入口。无宿主项目树、数据目录、主目录、设备目录或 procfs。
- 解释器使用 `-I -S -B`。stdin 为封存的匿名输入，stdout 为有界二进制响应，
  stderr 丢弃。解析前按 [resource 限制](https://docs.python.org/3/library/resource.html)
  将地址空间限为 96 MiB、CPU 时间限为 2 秒、文件描述符上限设为 3，
  核心转储、普通文件写入大小和新增进程额度均为零。交换超时 5 秒或响应过长时，
  宿主终止进程组并回收子进程。
- 信任宿主、内核、系统运行时、安装目录和固定入口。没有独立虚拟机或系统调用过滤，
  仅支持上述算术子集。资源额度按单次调用计算，任务并发、累计试验成本、研究授权、
  修复次数和结果披露由上层控制。

## 单次预算与回执

| 项目 | 上限 |
| --- | --- |
| ASCII 源码 | 2,048 字节，禁止 NUL |
| 窗口 | 12,000 行 × 64 列 |
| 表达式 | 深度 48，128 条指令，指令数乘行数至多 1,000,000 |
| 输入 | 6 字节头部、源码及每个价格 8 字节，共至多 6,146,054 字节 |
| 成功响应 | 3 字节头部及每行 8 字节，共至多 96,003 字节 |

`source_sha256` 覆盖原始源码字节，源码在外层被拒时为空。`elapsed_ms` 为整次调用
耗时，`input_bytes` 记录构造完成的输入，`output_bytes` 记录读取量，超限时最多多读
一个字节。仅收到格式合法的工作进程响应时 `isolated` 为真，包含在隔离内被拒的情形。
仅 `status="ok"` 返回按输入顺序核对长度和有限性的 `values`，失败不回传原始异常或路径。

失败区分输入或语法错误（`invalid_input`、`invalid_source`）、禁用操作（`forbidden`）、
下标越界（`out_of_bounds`）、算术错误（`arithmetic_error`）、资源或输出超限
（`resource_limit`、`output_limit`）、超时（`timeout`）、隔离启动或运行失败
（`isolation_unavailable`）和工作进程或协议异常（`worker_error`）。

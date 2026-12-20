# Phase 20A · 历史订单簿回放

[订单簿](../src/qfe_infra/microstructure/book.py)按接收顺序解释单一场所、频道和证券的
规范化消息，输出不可变的本地视图。支持逐笔成交、L1 最优价量、L2 分价位深度（MBP）、
L3 分订单队列（MBO）。历史回放只重建已记录的事件，不能推断插入假想订单后其他交易者的反馈。
单场所回放用手工设计的合成消息验收。另有 [NYSE 成交与 NBBO 样本核验](taq_sample.md)，
合并最优报价无法还原单场所的深度或订单队列。

## 离线运行

```bash
.venv/bin/python examples/book_replay.py
.venv/bin/python examples/book_replay.py --depth L3 --as-of 912
.venv/bin/python examples/book_replay.py --depth L2 --input "$NORMALIZED_JSONL" --window-ns 1000000000
```

第一条一次运行三个深度，第二条在检测到缺口时截断。第三条读取用户提供的 UTF-8 JSONL。
每行一个 `Message` 对象，快照内 `entries` 是 `Entry` 对象数组。默认 `venue`、`channel` 均为 0，
`instrument` 为 DEMO。用规范化的证券 ID 标识单个合约，价格、数量分别以正整数 tick、lot 表示。
订单 ID 是正整数。以下示例为一次 L2 报价更新。

```jsonl
{"seq":1,"exchange_ns":100,"receive_ns":112,"kind":"snapshot","entries":[{"side":"bid","price":99,"qty":4},{"side":"ask","price":101,"qty":3}]}
{"seq":2,"exchange_ns":110,"receive_ns":120,"kind":"level","side":"bid","price":99,"qty":7}
```

默认写入 `outputs/book_replay/<运行编号>/`。JSON 记录截至接收时点的规范化消息摘要、
同步状态、快照核验次数与成交量。各深度分别保存逐条状态、有效特征及成交 CSV。
用从 0 起的输入行号关联各表，同一序号可能出现多次。
CLI 报告在内存中汇总，长流可逐条消费 Python 迭代器。

```python
from qfe_infra.microstructure.book import Entry, Message, replay
from qfe_infra.microstructure.flow import features

messages = [
    Message(1, 100, 112, "snapshot", entries=(Entry("ask", 101, 4, 7),)),
    Message(2, 110, 120, "execute", order_id=7, qty=2),
]
assert list(replay(messages, "L3", as_of=115))[-1].asks == ((101, 4),)
assert list(features(messages, "L3"))[-1].signed_lots == 2
```

## 时钟、状态与校验

复用 [Phase 19](../src/qfe_infra/ticks.py) 的序列跟踪。交易所和接收时间为同一时基的
非负纳秒，要求接收时间不早于交易所时间。输入按接收时间非递减，同一时刻按输入顺序。
`as_of` 包含指定接收时间，读取到首条超过上限的消息即停止。不同深度和不同标的单独回放。
若原始频道按多证券共同编号，须先核对原始序列完整性，再为分流后的消息建立连续序号并保留缺口。

- 首条完整 `snapshot` 覆盖当前序号高水位后，才能应用后续连续增量。允许空簿和单边簿。
  跳号立即清空订单簿与特征历史。旧序号和重复增量忽略，不能补洞。仅接受覆盖已见最高序号
  的新快照恢复。恢复快照与失步时的最高序号可以相同。
- `check` 是独立给出的已知全簿，按正常序号递增。逐价核对，L3 还核对同价队列顺序。
  校验不改变簿面，也不产生新特征。失步期间的校验不计入成功次数。禁止锁价、交叉、
  重复有效订单 ID、重复价格档位和负剩余量。状态转移失败抛出异常并清空簿面。
- `trade` 单独报告成交，不扣减显示深度。主动方 `side` 取 bid（买）或 ask（卖），可缺省。
  仅逐笔成交的流可以空 L1 快照开始。
- L1 的 `quote` 一次替换全部最优档。L2 的 `level` 给定方向、价格与该档更新后的**总量**，
  零删除已有档。L3 的 `add` 加到对应队尾，`cancel` 和 `execute` 以订单 ID 与**减少量**更新。
  成交必须取该侧最优价的队首，部分成交保留优先权。`execute` 同时产生一笔成交，
  输入端须避免再以 `trade` 重复报告同一笔。

本例约定连续竞价、显示数量、价格时间优先。供应商原生格式（例如
[Databento MBO](https://databento.com/docs/schemas/mbo)）需先映射动作、复合事件与价格单位。
未覆盖隐单、集合竞价、比例分配或跨频道合并。参考实现对变化后的全簿稳定排序并生成视图，
适合小规模差分验证。Phase 19 的序列扫描吞吐量不代表完整回放速度。

## 订单流特征

[features](../src/qfe_infra/microstructure/flow.py) 在每条接收事件后返回一行观测。
缺口、等待、重复与校验行只保留状态。方向优先使用报告的主动方或 L3 执行对应的对手方
（high）。未给方向时参考 [Lee 与 Ready](https://ideas.repec.org/a/bla/jfinan/v46y1991i2p733-46.html)
的报价和逐笔规则，先比较成交价与**成交前**已见的双边中价（medium）。恰在中价或缺少报价时
用最近一次非零成交价变化（low），仍未知记为 0（none）。置信等级是规则标记，未经概率校准。
符号 +1 表示主动买。逐笔方向状态从同步快照起累计。

- `signed_lots` 和 `unknown_lots` 在接收时间区间 (t−W,t] 内分别汇总带符号量和未知方向量。
  默认 W 为一秒。有效快照开启新窗口。
- 双边 L1 即可计算最优档数量不平衡 (B−A)/(B+A)。按
  [Cont、Kukanov 与 Stoikov](https://arxiv.org/abs/1011.6402) 计算逐事件 OFI。
  最优买价上移计新量，下移计负旧量，不变计数量差。卖侧以相反符号和相反价格方向计算。
- `realized_volatility` 为窗口内相邻中价对数收益平方和的平方根，双端点都须在窗内。
  按消息采样，不年化。缺少双边报价时清空中价序列。没有可用收益时留空。

合成三条流各接收 13 条，序号 7 后跳至 9，迟到的 8 不能恢复。序号 10 快照后最优买卖档
分别为 98×2 和 100×1。每条流记录 3 笔、12 手，其中恢复后 4 手方向未知。
三条流的非零 OFI 依次为 −2、3、6。另用种子 2001 将 500 条逐单增撤与独立汇总的
逐档更新逐条比对，种子 2002 的 200 次报价与窗口内直接计算的波动率误差小于 1e−13。

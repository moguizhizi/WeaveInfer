# 性能对比汇总

本目录长期汇总不同模型、硬件、并行方式和工作负载下的性能对比，作为查看与追加结果的固定入口。

## 已有对比

- [KV 分层缓存性能对照](kv_hierarchical_cache.md) · [Excel 明细](kv_hierarchical_cache.xlsx)
  - Qwen3-1.7B，V100，TP1/2/4，Eager 与 CUDA Graph。另含写入、淘汰及压力回放。
  - [第十四轮正式实现](kv_hierarchical_cache.md#tp1-formal)单卡复验通过 10/10。513 和 1920 Token 各全量回载 35 次，其中 31 次依据估时，4 次默认回载。相对强制重算，命中 TTFT 中位数分别降低 87.692% 和 82.044%。
  - 第四轮 TP1 Eager 连续回放时，最长回载为 51.919 tok/s，原版动态回载为 33.169 tok/s。
  - [单卡估时诊断](kv_hierarchical_cache.md#tp1-cost)中，第六轮独立副本改用整组采样后，动态全量回载从 0/35 增至 35/35，命中请求 TTFT 中位数从 161.334 ms 降到 20.310 ms。第七轮排除单 Token 速率样本后，预计重算从 637.351 ms 降至 159.974 ms，决策未变。
  - [第八轮跨配置复验](kv_hierarchical_cache.md#tp-cost)通过 25/25。五组 E3 的 CPU 命中均全量回载，吞吐较同组 E1 高 13.470% 至 44.964%。
  - [第九轮 1920 Token 对照](kv_hierarchical_cache.md#tp1-1920)通过 5/5。TP1 Eager 诊断副本实际复用 62720 Token，E3 吞吐较 E1 高 61.580%。[逐请求复核](kv_hierarchical_cache.md#tp1-1920-pairs)显示，35 对同序号请求的首 Token 延迟节省中位数为 384.375 ms。
  - [第十轮排除 128 Token 速率样本](kv_hierarchical_cache.md#tp1-skip128)通过 5/5。E3 预计重算中位数从 693.029 ms 降到 425.772 ms，仍全量回载 35/35。吞吐下降 5.714%。[整轮耗时拆解](kv_hierarchical_cache.md#tp1-replay-timing)显示增加的 221.938 ms 中有 56.354% 发生在首 Token 回调之后。
  - [第十一轮 ABBA 交错复测](kv_hierarchical_cache.md#tp1-abba)通过 20/20。排除短样本后两对预计重算时间都缩短，E3 吞吐分别变化 +4.307% 和 −1.595%。四组 E3 均全量回载。
  - [第十一轮 GPU 监控复核](kv_hierarchical_cache.md#tp1-abba-gpu)覆盖 E3 的 20 次回放。采样最低频率相同的窗口中，收尾耗时仍有较大差异。秒级采样无法确认毫秒级波动原因。
  - [五种策略收尾耗时](kv_hierarchical_cache.md#tp1-abba-tail)覆盖第十一轮全部 100 次回放。四组 E1 相对 E0 的收尾中位数增加 63.083 至 65.426 ms。E2、E3 的组间差异更大。
  - [第十二轮收尾分段计时](kv_hierarchical_cache.md#tp1-tail-breakdown)通过 5/5。E3 全量回载 35/35，吞吐 26.403 tok/s。每 12 个请求收尾中位数 100.631 ms，较 E2 高 0.587 ms。

- [Attention DP/EP：旧路径与批次不变模式](attention_dp_ep_batch_invariant.md)
  - 模型：Qwen1.5-MoE-A2.7B-Chat，FP16。
  - 硬件与并行：4 × V100-SXM2-32GB，Attention DP=4 / EP=4。
  - 当前覆盖：每请求输入 1024 Token、输出 128 Token，请求并发 1/4，Eager/CUDA Graph，前缀缓存关闭。
  - 可比结果：并发 1 的 Eager 加速比为 1.199，CUDA Graph 为 1.179；方向为旧路径耗时 / 批次不变模式耗时。
  - 并发 4 的两项保留耗时和不可比原因，不给出加速比。
  - 补充数据：[JSON](attention_dp_ep_batch_invariant.json)、[CSV](attention_dp_ep_batch_invariant.csv)。

## 后续记录方式

分批后台验收生成的当前版本性能报告保存在 `runs/<独立运行目录名>/summary.md/json/csv`。
对应原始证据、XLSX 与完整执行记录仍在 `test/distributed/results/`，汇总包含直接证据路径。
每次运行独立保存，不覆盖此前记录；缓存一致性问题未关闭时，报告明确标记最终交付未完成。

同一对比主题的新场景追加到对应报告；新的对比主题新建报告，并在本页登记。不同硬件或版本的重复测量保留各自记录，不覆盖历史结果。

每条结果至少记录以下内容：

- 模型名称、精度、GPU 型号与数量、并行配置、请求并发数。
- 每请求输入和输出 Token 数、Eager/Graph、缓存状态、采样与 EOS 设置。
- 对比双方的模式或后端、计时范围、Median、P95、吞吐、加速比及其计算方向。
- 是否满足可比条件；不满足时保留原因，加速比留空。
- Warmup、迭代及重复次数、CV、原始样本、运行日期、Git 提交、CUDA 和编译配置。
- 完整运行命令和原始结果目录，便于追溯。

尚未取得的字段标明“未提供”，区分用户粘贴的结果、配置推断与原始日志证据。需要分析性能变化来源时，再补充首 Token 延迟、逐 Token 延迟、显存占用及 Prefill/Decode 分段耗时。

KV 分层缓存主题固定维护一份 Markdown 汇总和一份 XLSX 工作簿。每次运行的原始报告、日志与诊断证据保存在测试端的 `test/distributed/results/`。Attention DP/EP 的历史汇总保留 Markdown、JSON 和 CSV。

# ClassifyUnion 预热结果归档与 MergePair 索引预取

> 历史归档：本文实验接口及编译开关已从生产删除；旧命令仅适用于旧 commit。
> 最新构建、默认算法与绑核要求见 [DU 生产基线](remote_du_merge_sibling.md)。

## 1. 已有结果归档

来源：用户服务器实测回报；probe 实现基线为 `1b0e26cf3`。
下表为近似时延，不是从原始 CSV 重新计算的统计量；不补写未记录的完整命令、
绑核、样本数或误差范围。底座为 `DU_FLAT_LOOKUP=1`，尚未引入 MergePair 索引预取。

| DU_PRECOMPUTE_SLOTS | 计时前的工作 | 计时内查找 | classify_union（μs） |
| --- | --- | --- | --- |
| 0 | 无 | 真实 flat | 约 118 |
| 1 | 完整预计算真实 slot | 顺序读取 preparedSlots | 约 40 |
| 2 | 同 1 | 真实 flat | 约 50 |
| 3 | 只读 TopK | 真实 flat | 约 120 |
| 4 | TopK＋两次 MergePair | 真实 flat | 约 90 |
| 5 | TopK＋8192 次 flat 查询 | 真实 flat | 约 60–70 |

解释边界：

- 单独 TopK 预读没有明显收益；索引预热取得较大的单项改善。
- MergePair 预热也有帮助，但混合了 scratch、代码、分支等执行前状态，不能全部归因于某一级 cache。
- 模式 2 表明预热后的真实查表可以接近 50μs，不支持“flat 查找天然需要约 80μs”的结论。
- 预计算成本仍在端到端服务时间内；模式 1 端到端未见改善，不属于生产优化收益。
- 各组差值不能相加；全 hit mock、`slot=i+j`、删除输出后被编译器消除分类的版本不作为等价对照。

## 2. 历史预取实现（82694e9cb）

服务器后续回报（近似值，非重新解析 CSV）：MergePair 预取 locality=1 为 110–120μs，
locality=3 为约 70μs，locality=2 为约 60μs；当时端到端暴露时间约 140μs。
这些数据尚不包含下面新增的 Commit 后预测预取，不代表该新增优化的收益。

该历史版本默认构建为：`DU_FLAT_LOOKUP=1 DU_INDEX_PREFETCH=1 DU_PRECOMPUTE_SLOTS=0 DU_NEXT_LAYER_PREFETCH=1`。
ClassifyUnion 的两次 MergePair 每产生一个合法 token，就发出只读索引预取：

```cpp
out[n++] = token;
__builtin_prefetch(index + token, 0, 2);
```

最终 union 仍执行真实 `tokenSlots[token]` 读取；marks/misses、计数、slot 分配、Commit
和外部通信不变。MergePair 中没有额外遍历、slot 预计算或同步等待。
预取位于 ClassifyUnion 的原计时区内，不预取 HBM/GVA 或 payload。

地址提前量来自两次 MergePair 与最终 union 的执行间隔，不保证请求已经完成；
参数 2 是 locality 提示，预期 AArch64 为 `PLDL2KEEP`，需检查服务器反汇编；不是锁 cache。
两组 pair 之间可能重复预取，
额外指令和缓存压力是否抵消收益必须实测。

历史 `DU_PRECOMPUTE_SLOTS=1..5` 自动关闭这一新预取，避免改变归档 probe 的语义，
特别是模式 4 仍只做归并而不碰索引。扫描回退也不发 flat 索引预取。
State 和平常索引访问都是请求/层私有 CPU DRAM；generation、APPLIED、CQE、
注册区和 worker 同步不变。不需修改客户端或重新编译 NPU/hcomm。

### Commit 后预热下一层

每个 job 的历史只由其固定 worker 读写，按 layer 保存完整 union token（hit＋miss）。
每次 Commit 后复用本轮两份 pair 归并结果，整理一次完整 union 到预分配历史区；
不重新读 URMA TopK 接收区，不在 ClassifyUnion 逐 token 循环中增加历史写入。
随后使用同一 job、同一请求的下一层历史，对下一层 `tokenSlots[token]` 发出 locality=2 预取。
末层回绕第 0 层；只有一层时预热本层下一步。只计算索引地址，不读取或缓存旧 slot 值。

首次无历史跳过；请求换行或换 context 时，历史 request row 不匹配也跳过。
因此适用于当前固定请求、顺序逐层的 c2/G0/G1 编排；c1 下同一 job 交替处理不同组时，
可能因历史被另一请求替换而少预热，不会错误复用其 token。跨 worker 不分享历史，
不增加锁或 ready/generation 同步。目标 flat 表只提示预取，不访问其它 worker 的可变 union。

历史每 job/layer 最多 8192 个 int32（32KiB），仅初始化时分配。
c2、4 层总计约 4MiB；c2、128 层约 128MiB。flat 索引本身的内存占用不变。
保存 union 和预测预取发生在 Commit 后、job completed 发布前，不计入 classify；
会计入 Commit 阶段完成等待，可能延迟下一任务。必须结合 reply、pair span、Consume wait
判断是否真正利用了层间窗口，不能把计时区外工作当成免费。

`DU_NEXT_LAYER_PREFETCH=0` 关闭整个历史保存/预测流程；`DU_INDEX_PREFETCH=0`、scan 或
历史 probe 模式也自动关闭。当前不预取 KV payload、marks、HBM 或外部注册区域。

## 3. 历史服务器开关对照

每次先停止旧 Pool，再构建并按原命令重启；两组固定 `DU_PRECOMPUTE_SLOTS=0`：

```bash
# A：flat，无预取。
DU_FLAT_LOOKUP=1 DU_INDEX_PREFETCH=0 DU_PRECOMPUTE_SLOTS=0 PROFILE=1 \
  bash test/urma_mock_pool/build.sh

# B：只有 MergePair L2 预取，对应服务器约 60μs 的算法基线。
DU_FLAT_LOOKUP=1 DU_INDEX_PREFETCH=1 DU_NEXT_LAYER_PREFETCH=0 DU_PRECOMPUTE_SLOTS=0 PROFILE=1 \
  bash test/urma_mock_pool/build.sh

# C：MergePair L2＋Commit 后下一层预测预取，新的默认路径。
DU_FLAT_LOOKUP=1 DU_INDEX_PREFETCH=1 DU_NEXT_LAYER_PREFETCH=1 DU_PRECOMPUTE_SLOTS=0 PROFILE=1 \
  bash test/urma_mock_pool/build.sh
```

启动日志确认：B 为 `residency_lookup=flat classify_prefetch=merge_index`，
A 为 `residency_lookup=flat classify_prefetch=none`（字段位置可能不相邻）。
各组均为 `precompute_slots=0`；日志新增 `prefetch_locality=2 next_layer_prefetch=0/1`。
保持相同绑核、输入、warmup/iterations，分别保存 CSV。

同时比较完整 classify_union 与 Pool reply/Consume wait，不仅看局部计时；
新的预取是否改善服务器端到端仍待验证。恢复扫描用 `DU_FLAT_LOOKUP=0` 后重编。

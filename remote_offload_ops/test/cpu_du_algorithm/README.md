# CPU DU 索引更新算法对拍

这个目录把 CPU DU 抽象成一个独立的 C++17 算法题，不依赖 Torch、NPU、Hcomm 或
Ascend 工具链。候选算法位于 `cpu_du_algorithm_candidate.cpp`；输入、输出和caller-owned
scratch视图定义在 `cpu_du_algorithm.h`。

## 输入

`Input` 包含：

- `cacheBudget`：HBM slot 范围 `[0, cacheBudget)`；
- `tokenToSlot`：`int32_t* + length` 的 in/out state；其length就是candidate length；
  输入时 `-1` 表示miss，否则表示唯一HBM slot，返回前须原地提交eviction/load；
- `topkRows`：`const int32_t* + rows/columns/rowStride`，MTP的1～4路query，
  每路有效列固定为2048。

candidate 必须先使用 free slot；不足时，可以选择任意未被本轮任一路 TopK hit 保护的
resident slot。candidate 不需要复现 reference 的 victim 或遍历顺序。

## 输出

`Output`不拥有内存，所有字段都是caller预分配的裸地址、capacity或row stride：

- 每路按 `[hits][misses]` 排列的 `destinationSlots`；
- `queryMissCounts[q]`：第q路query的miss occurrence数；
- 去重后的 miss source、destination 和 query mask；
- union hit source、slot、引用次数和query mask；
- 通过 in/out `tokenToSlot` 原地提交本轮 eviction/load 后的 state。

两个request级显式count决定变长buffer的有效前缀，不再使用`std::vector::size()`：

- `*uniqueMissCount`：四路query去重后的miss数，也是Hcomm/AIV scatter的IO count；
- `*unionHitCount`：四路query去重后的pre-update hit数。

`uniqueMissSourceIds/uniqueMissDestinationSlots/uniqueMissQueryMasks`共享
`[0, *uniqueMissCount)`前缀；四个union-hit buffer共享
`[0, *unionHitCount)`前缀。caller可以直接把这两个count指针映射到生产runtime的
`hcommCounts[request]`和`unionHitCounts[request]`。

为了不让未来功能增加当前热路径写流量，输出按消费者分层：

- 核心Get路径：`destinationSlots`、unique-miss source/destination/count和in/out state；
- legacy/诊断：`queryMissCounts`；
- union-aware CopySFA：query masks和union-hit metadata；

可选buffer使用`data=nullptr,length=0`（矩阵使用`rows=0`）表示caller不请求，candidate
无需生成。Get/Gather/SFA不消费destination slot提交前的旧owner，因此公开ABI和热路径
不生成eviction journal。DU在更新`tokenToSlot`时由初始state内部找到并清除旧owner；
语义judge也由初始state和candidate选择的destination slot验证victim是否合法。尾块卸载
及其写回由独立流程管理，不复用这里的victim集合。

三个unique-miss buffer必须共享同一个ordinal：`sourceIds[m]`从远端读取，pool按该
ordinal写入staging，`destinationSlots[m]`决定AIV scatter/HBM持久化位置，
`queryMasks[m]`决定union-aware SFA需要更新的query。去重后的前缀本身保证每个miss
只持久化一次，不需要per-query owner或ordinal输出。

## 编译和运行

先验证已有 reference 和固定测试数据：

```bash
bash test/run_cpu_du_algorithm_test.sh --reference-only
```

实现 candidate 后做顺序无关的语义对拍：

```bash
bash test/run_cpu_du_algorithm_test.sh --compare
```

judge 允许 unique miss、union hit 以及 `[hits]`/`[misses]` 分区内部任意重排。victim
也允许不同，但必须满足：free slot
优先、destination slot 唯一、不能淘汰本轮 hit，且
最终 `tokenToSlot` 与输出 metadata 完全一致。

接口不输出per-query `sourceIds`。judge由最终`tokenToSlot`反建`slot -> token`，再从
`destinationSlots`恢复每个位置的token身份，因此仍能验证TopK集合、hits-first分区、
union metadata和最终state，而candidate无需额外写per-query source/ref/ordinal矩阵。

只测 candidate 性能、跳过 reference 计时和语义对拍时：

```bash
bash test/run_cpu_du_algorithm_test.sh \
  --candidate-only --benchmark \
  --case shared_miss_100 --warmup 10 --iterations 100
```

输出会标记为 `implementation=candidate_unvalidated`，表示本次命令没有执行语义校验；
正式性能结论应至少先运行一次 `--compare`。

candidate benchmark会在计时前完成输入展平、全部输出buffer分配和显式count复位。
测试每次恢复基线state后在计时区外调用`PrepareCandidate()`重建slot owner/free-list；
计时区内只调用`RunCandidate()`，不会分配、释放、扫描candidate length或清零大buffer。
生产常驻worker不重置state时只需在初始化/恢复阶段prepare一次，之后scratch随DU更新持续维护。

只跑性能上最接近当前 MTP3 的 100/200 miss case：

```bash
bash test/run_cpu_du_algorithm_test.sh --compare --benchmark \
  --case shared_miss_100 --warmup 10 --iterations 100

bash test/run_cpu_du_algorithm_test.sh --compare --benchmark \
  --case staircase_miss_0_100_200_300 --warmup 10 --iterations 100
```

当前 reference 是分配型、功能优先的 `CpuDuState::Update`，用于 golden correctness；
这里的 reference 性能不等价于生产路径中的 32 个常驻 worker。候选算法通过对拍后，
再接入 production runtime 做同输入的无分配性能比较。

## Batch 与多线程边界

一个 `Input` 表示 BS 中的一个 request，内部已经包含该 request 的 MTP3 四路 query。
BS=32 时，32 份 `tokenToSlot` 相互独立；生产路径使用32个常驻 worker 在 batch 维并行，
不要求 candidate 在一次 `4×2048` 更新内部创建线程。测试和生产都为每个request绑定独立
scratch，不依赖任务固定运行在哪个线程；热路径使用裸地址视图且不做动态分配。

默认 `batch-size=1`，保持原单 request 正确性和基础开销口径。设置
`--batch-size N` 后启用第二层并行测试；`--workers M` 指定常驻线程池大小，省略时
默认 `M=N`。一个 epoch 会一次发布 N 个独立 request，必须等本 epoch 全部完成后才发布
下一 epoch。线程池只在整个 case 开始时创建一次，warmup 和 measured epoch 均复用同一组
worker，不会按 request 或 epoch 创建线程。

```bash
# BS=32、32个常驻worker；warmup/iterations在并行模式下以epoch计数。
bash test/run_cpu_du_algorithm_test.sh --reference-only --benchmark \
  --case shared_miss_100 --batch-size 32 --workers 32 \
  --warmup 10 --iterations 100

# candidate完成后同时做并发语义校验和reference/candidate性能比较。
bash test/run_cpu_du_algorithm_test.sh --compare --benchmark \
  --case staircase_miss_0_100_200_300 --batch-size 32 --workers 32 \
  --warmup 10 --iterations 100
```

每个 epoch 的state复位、输出count复位位于计时区外；计时区只包含整批任务发布、DU执行
和epoch barrier。输出包括`epoch_p50_us/epoch_p90_us`、摊销request时间和request吞吐。
最后一个epoch逐request执行语义judge，从而检查candidate在并发重入时没有使用不安全的
全局状态。这个纯C++测试可以观察线程池调度、LLC和内存写竞争，但没有NUMA绑核、swapped
memory、LI ready polling和NPU/Hcomm流水；最终仍需在production runtime比较generation
max/group max和ready publish尾延迟。

## 查看和复用输入数据

列出内置 case：

```bash
bash test/run_cpu_du_algorithm_test.sh --list
```

把一个 case 展开为纯文本输入，并分别交给 reference/candidate：

```bash
bash test/run_cpu_du_algorithm_test.sh \
  --dump-input staircase_miss_0_100_200_300 > /tmp/cpu_du_input.txt

bash test/run_cpu_du_algorithm_test.sh \
  --stdin-reference < /tmp/cpu_du_input.txt > /tmp/reference_output.txt

bash test/run_cpu_du_algorithm_test.sh \
  --stdin-candidate < /tmp/cpu_du_input.txt > /tmp/candidate_output.txt

diff -u /tmp/reference_output.txt /tmp/candidate_output.txt
```

文本输入格式为：magic、`candidateLength cacheBudget queryCount`、带长度前缀的完整
`tokenToSlot`，然后是每路带长度前缀的 TopK。所有字段只用空白分隔，适合当作普通
ACM/ICPC stdin 数据处理。

内置输入包括：

- `shared_miss_100`：四路完全共享 hit 和 100 个 miss；
- `staircase_miss_0_100_200_300`：四路 miss 数依次为 0/100/200/300；
- `low_overlap_miss_100`：四路 hit 完全私有，miss 共享；
- `free_slots_first`：cache 只填充一半，验证不能产生无意义 eviction；
- `random_overlap_seed_20260901`：固定种子的混合 overlap。

## 与现有算子的接口映射

这个单 request 算法接口是当前 BS=32 runtime 中一个常驻 worker 所做的工作；batch
拆分、swapped-memory ready flag 和线程调度不属于索引更新算法本身。

| 算法字段 | 当前/后续消费者 | 对应关系 |
|---|---|---|
| `topkRows` | LI → DU | 对应 C8 LI 的每路 Top-2048 source token |
| `tokenToSlot`（in/out） | LIDU state | 对应 `cache_slots_pool`/CPU request state 的原地更新 |
| `destinationSlots` | 当前 SFA | 写入 `attention_slots[..., :2048]`；dense tail 256 由调用方追加 |
| `queryMissCounts` | legacy LIDU/诊断 | 每路query的miss occurrence数，不是request级unique miss数 |
| `uniqueMissCount` | Hcomm/AIV scatter | 单request四路去重后的IO数，即所有unique-miss buffer的有效长度 |
| `unionHitCount` | 后续union-aware CopySFA | 单request union-hit buffer的有效长度 |
| `uniqueMissSourceIds` | AICPU Hcomm IO | 远端 pool 的唯一 source token 列表 |
| `uniqueMissDestinationSlots` | Hcomm + AIV scatter | URMA staging 完成后写入的 HBM slot 列表 |
| union hit/miss mask | 后续 union-aware CopySFA | 区分 common/private hit，并让共享 KV tile 更新对应 query |

当前 `A5SparseTailAttentionMtpC8` 实际只消费 `destinationSlots` 加调用方补齐的 dense
tail；它尚不消费 union metadata。当前 `A5FusedLiManageMtpC8` 只暴露 legacy 子集，
因此本接口是它的语义超集。completion、staging 地址、block table、dense-tail slot、
`actual_seq_lengths_query` 和 ready flag 都由通信/SFA orchestration 提供，不应进入纯 DU
算法输入。

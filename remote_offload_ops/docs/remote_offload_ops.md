# Remote Offload 算子与协议说明

## 1. 文档目的

本文说明 `remote-offload-ops` 分支中的远端 KV 卸载原型，包括 CPU DU、
固定地址通信环、内存池协议、单算子测试和后续性能准入。文档只把已经合入当前
分支的能力写成“已实现”；需要 A5、MTE 或内存池配合的部分会明确标为“待接入”。

当前代码基线如下：

- `remote-offload`：修改前的 hotfix 基线，指向 `37742f448`；
- `remote-offload-ops`：本功能的开发分支；
- `high-bw-baseline`：历史 URMA 高带宽基线。

## 2. 术语

| 缩写 | 含义 |
|---|---|
| LI | Lightning Indexer，产生每路 query 的 TopK token ID |
| DU | Dynamic Update，根据 TopK 更新 token 到 HBM slot 的映射 |
| LIDU | LI 与 DU 组成的索引及缓存更新链路 |
| MTP3 | Multi-Token Prediction，3 个 draft 加 1 个 root；固定 `query_count=4` |
| MTE | NPU 与 Host 之间的内存搬运引擎 |
| WQE/CQE | URMA 工作请求/完成队列项 |
| generation | 环槽位和数据完成状态的单调递增代次 |

## 3. 四种执行路径

阶段 1 固定使用 656B packed C8、MTP3、Top-2048 和 256 个 dense tail token：

| 模式 | 执行链 | 当前实现 |
|---|---|---|
| `no_offload` | A5 C8 MTP LIDU（0 miss）→ 普通 MTP3 SFA | HBM resident 基线 |
| `lidu_aicpu_poll_aiv` | A5 C8 MTP LIDU → AICPU 下发并等待 IO → AIV scatter → SFA | 已实现 |
| `lidu_aicpu_defer_aiv_poll` | A5 C8 MTP LIDU → AICPU 只下发 IO → AIV poll/scatter → SFA | 已实现原型 |
| `li_cpu_du_implicit_dba` | A5 LIS（有序 TopK）→ swapped-memory polling → 32 线程 NEON merge CPU DU → 两组 AICPU IO/AIV scatter → SFA | 已实现隐式 DBA 原型 |

所有 AICPU IO 路径都强制 `host_token_gather=true`、
`scatter_after_gather=false`。AICPU 只负责命令组织、提交和可选 completion polling，
绝不执行 staging 到 packed HBM 的 scatter。后者统一由
`ScatterIoFromStagingC8` AIV 算子完成。

`lidu_aicpu_defer_aiv_poll` 当前把 completion polling 放进独立 AIV scatter，随后再
启动普通 SFA。它用于验证异步语义和流水空间；真正把 polling、source-aware copy
与 SFA 流水合成一个 C8 CopySFA kernel 是下一阶段工作，当前结果不能标记为
`copy_sfa_fused=1`。

前面三条 NPU LIDU 路径使用 `ops_a5@2802bdd` 的性能优化版 A5 C8 MTP3 算子。
隐式 DBA 路径使用同一套 FP8 E4M3 输入和仓内 A5 LIS；LIS 基于官方 QLI kernel，
只在其最终 Vector 段把每路 Top-2048 token ID 原地排成升序。为让前半 batch
更早进入 CPU DU，LI 按 request 0～15 和 16～31 拆为两个 BS16/T64 launch，写入同一个
预注册 swapped-memory TopK ring。32 个常驻 CPU worker 各自轮询一个 request 的四路
有序 TopK，默认使用 NEON 四路顺序归并完成 DU，不再在 CPU 关键路径执行 radix sort；完成 DU 后
直接写预分配 swapped-memory metadata。该路径没有逐轮 `.cpu()` D2H、`.to(device)`
H2D 或 Python wait，因此不会用 Host 中转复制绕过 MemFabric/UB.mem 地址语义。

### 3.1 当前同步与断图边界

`li_cpu_du_implicit_dba` 的热循环没有逐轮 Host synchronize、Host Event wait、D2H
或 H2D tensor copy。TopK、DU 输出和 ready flag 都是注册期固定的 swapped-memory
地址；CPU 以 `-1 → token ID` 识别四路 LI 输出完成，以 release store 发布两个 IO
group 的 ready flag。Hcomm 在 IO stream，AIV scatter 在计算 stream；两个 group
分别使用按 raw-pool block 对齐的 staging0/staging1。执行顺序为先提交 Hcomm0/Hcomm1，
再由计算流依次等待并执行 scatter0/scatter1，因而 Hcomm1 可以与 scatter0 并发。

`--execution eager` 与 `--execution graphex` 共用同一组 pool-owned 固定地址、
versioned generation、四个 staging region 和四个 completion slot。eager 逐算子提交，
用真实 NPU Event 表达 Hcomm→Scatter 以及 Scatter→同区域下一次 Hcomm 的依赖；GraphEx
把同样的依赖捕获进图。旧的“完整 BS32 LI、同一 IO stream 串行执行 Hcomm 与 Scatter、
动态获取 completion”的 CPU DU eager 路径已经作废。两条路径都没有逐 step Host
synchronize、D2H 或 H2D copy；全部 step 结束后的单次 `torch_npu.npu.synchronize()`
只用于整体校验。运行期不设
poison 恢复或失败降级：输入和地址在注册时校验，固定协议不变量
被破坏时直接失败。

## 4. CPU DU

### 4.1 输入状态

`host_offload/cpu_du.h` 提供 `CpuDuState`。每个 request/layer 保有一份状态：

- `cacheBudget`：可用 HBM slot 数，至少为 2048；
- `tokenToSlot`：候选 token 到 slot 的映射，未驻留项为 `-1`；
- `generation`：最后一次成功更新的代次；
- `topkRows`：1～4 路 query，每路固定 2048 个不重复 token ID。

PyTorch 扩展导出同一实现的 Host 接口：

```python
outputs = cpu_lidu_du_update(
    topk_indices,       # CPU int32[Q,2048] 或 [Q,1,2048]
    token_to_slot,      # CPU int32[source_capacity]，成功时原地更新
    cache_budget,
    candidate_length,
    generation=0,
    hits_first=True,
)
```

该接口返回source IDs、destination slots、每路miss counts、唯一miss
source/destination、victim、原状态alias和下一generation，共8项。它是MTE worker接入前
的同步 Host ABI，失败时不会改写调用方状态。

### 4.2 更新算法

更新遵循确定性顺序：

1. 按 packed query 顺序构造稳定 union；
2. 使用更新前的状态判定每路 hit/miss；
3. union 中首次出现的 miss 成为唯一 IO；
4. 保护 union 中全部 hit 所占的 slot；
5. 先按 slot ID 使用尚未占用的空闲 slot，再按 token ID 从小到大扫描未保护
   victim；
6. 在状态副本上完成全部更新，成功后一次性提交。

如果 victim 不足、输入越界或 TopK 内有重复 token，本次更新失败且原状态和
generation 均保持不变。

### 4.3 输出

`CpuDuResult` 包含：

- 每路 `sourceIds` 和 `destinationSlots`；
- 每路 miss 数；
- request 级唯一 miss source/destination；
- 被淘汰 token ID；
- 稳定 first-occurrence 顺序的 union hit ID、HBM slot、引用计数和 query mask；
- 每个 union miss 的 query mask；
- 提交后的 generation。

union hit 的引用计数大于1表示shared hit，等于1表示private hit。精简后的同步ABI
`cpu_lidu_du_update`返回8项；`cpu_lidu_du_update_union`在前8项之后依次返回
`union_hit_source_ids/union_hit_slots/union_hit_ref_counts/`
`union_hit_query_masks/union_miss_query_masks`，共13项。常驻worker的`wait_du`返回7项；
`wait_du_union`在其后追加同样五项，共12项。query mask的低四位分别对应四路MTP
query，SFA可以直接据此决定一个union KV tile需要更新哪些query。

这些元数据为 union-aware SFA 提供输入，但 CPU DU 本身不会改变 attention 数学量。
SFA 后续应按 union token tile 驱动，在片上保留 shared hit/union miss KV，并依据
query mask 更新对应 query；private hit 仍直接读取 HBM。不能简单增加一个独立算子
把 union KV 写到 HBM workspace，否则写一次再按 query 读取可能比当前流量更大。
不同 query 即使引用同一个 KV，仍需分别执行 QK/PV，因此该优化减少的是重复 KV
加载和离散 gather，不会减少 attention FLOPs。

CopySFA使用unique-miss数组下标作为request-local staging ordinal，并由query mask
选择需要更新的MTP query；HBM持久化遍历去重前缀，每个miss只执行一次。当前普通SFA
继续使用按`[hits][misses]`排列的destination slot；兼容当前NPU LIDU测试时，可选择
`[misses][hits]`输出顺序。

### 4.4 快照与恢复

`Snapshot()` 保存版本、generation、cache budget 和完整 token-to-slot 状态；
`Restore()` 先验证版本、slot 范围和唯一性，再原子替换当前状态。失败的恢复不会
破坏原状态。

### 4.5 批量常驻线程性能接口

`CpuDuBatchWorkerRuntime` 为矩阵提供低额外开销路径：构造时创建线程，
`register_states()` 一次性校验并保存全部 request 模板，`run()` 只发布一个批量任务。
worker 按 batch row 静态分片，输出复用同一块扁平 int32 buffer。示例：

```python
worker = CpuDuBatchWorkerRuntime(thread_count=32, first_cpu=-1)
worker.register_states(initial_states, cache_budgets,
                       candidate_lengths, query_counts)
packed_metadata = worker.run(topk_cpu, generation=1, hits_first=True)
```

BS=32 在语义上仍是 32 份相互独立的 DU 状态更新，但热路径只有一次 Python/C++
`run()` 调用。常驻线程按 request 静态分片；线程数为 32 时，每个线程通常处理一个
request。不要用同步 ABI 循环调用 32 次的结果代表当前矩阵路径。

`first_cpu>=0` 时在 Linux 上依次绑定线程；应选择 LI/URMA poll/gather 线程未占用且
同 NUMA 的 CPU。该接口消除了每轮 32 次 Python 调用、逐 request tensor clone 和
线程创建；它本身仍接收/返回普通 CPU tensor，若直接和 NPU LI 串接仍需要显式
D2H/H2D，因此端到端矩阵改用下一节的 swapped-memory runtime。

### 4.6 隐式 DBA swapped-memory 接口

`SwappedCpuDuImplicitDbaRuntime` 是端到端矩阵使用的异步接口。其固定约束为 BS=32、
MTP3/query=4、TopK=2048、cache budget=8192、32 个常驻 worker，以及每 16 个 request
发布一个 IO ready flag。注册接口一次性接收所有 generation 的 TopK ring、初始状态、
legacy DU 输出、union hit/miss 输出和 `[generation,2]` ready flags：

```python
runtime = SwappedCpuDuImplicitDbaRuntime(
    first_cpu=-1,
    state_commit_mode=0,  # 0=publish 前，1=publish 后，2=跳过
)
runtime.register_pipeline(
    topk_ring=topk_ring,
    initial_states=initial_states,
    cache_budgets=cache_budgets,
    candidate_lengths=candidate_lengths,
    source_ids=source_ids,
    attention_slots=attention_slots,
    query_miss_counts=query_miss_counts,
    hcomm_sources=hcomm_sources,
    hcomm_destinations=hcomm_destinations,
    hcomm_counts=hcomm_counts,
    evicted_source_ids=evicted_source_ids,
    union_miss_masks=union_miss_masks,
    union_hit_source_ids=union_hit_source_ids,
    union_hit_slots=union_hit_slots,
    union_hit_ref_counts=union_hit_ref_counts,
    union_hit_masks=union_hit_masks,
    union_hit_counts=union_hit_counts,
    ready_flags=ready_flags,
)
runtime.start()
```

每个 worker 只处理同一个 request 的全部 generation。四路 TopK 均完成后，它一次性
计算 legacy `[hits][misses]` destination slot、union common/private hit、union miss和
query mask。request 0～15 全部完成后发布 group 0；request 16～31 全部
完成后发布 group 1。LI 本身不感知这个拆分，因此称为“隐式 DBA”。全部 legacy 与
union 输出均保留；每个 request 的 miss/victim 映射最后一次性提交回对应 generation
的 `initial_states`，后续 CopySFA 可以在接口稳定后直接消费 union 元数据。

CPU DU 热路径使用直接寻址：`tokenToSlot[token]` 判定hit/miss，miss在该state中临时编码
unique ordinal，`hitOrdinalBySlot[slot]`完成union hit和victim保护；legacy输出尾部直接
暂存miss ordinal，slot分配后仅回填miss区间。每个worker额外常驻状态只与8192个HBM
slot相关，不再按candidate length分配`tokenEpoch/tokenOrdinal`，也不使用hash、动态分配
或逐轮大数组清零。LI、AICPU IO、AIV scatter和SFA接口均未改变。

分类循环使用函数局部的union hit/miss计数器，结束时一次性写回worker scratch，避免
caller-owned输出可能别名导致的逐token counter reload。legacy `sourceIds/attentionSlots`
先写每worker固定CPU-local数组，再按query批量flush到swapped memory，避免在随机查表
热循环中穿插大量host-mapped小粒度store；没有增加动态分配或修改对外tensor接口。

state commit使用每个worker独占的CPU-local journal。`ProcessRequest`在source、destination
和victim已位于CPU寄存器时，同时写NPU可见Hcomm metadata与local journal；`CommitState`
只读local journal并写普通CPU `tokenToSlot`，不再read-back swapped-memory。间接
`state[index]`写入支持`commit_prefetch_distance`前瞻预取，默认8；设为0可关闭，便于
对比0/4/8/16。最大journal为每worker 8192×12B，实际只访问unique miss有效前缀。

`profile_records()` 在所有 worker 完成后返回每个 request 的十六个时间戳。内部每行
占用完整的 128B，避免相邻 worker 写 profile 时共享 cache line。前十个为CPU
`steady_clock`：poll开始、TopK ready、union分类完成、victim选择完成、legacy metadata
完成、union/Hcomm metadata完成、state commit start/done和ready publish start/done；
第 10/11 个为 `CLOCK_THREAD_CPUTIME_ID` 下的 state commit start/done，第 12/13
个为整个 critical 区间的 thread CPU start/done，第 14/15 个为CPU-local legacy输出
批量flush到caller-owned swapped memory的start/done。矩阵据此输出以下
p50/p90诊断项：

- `cpu_du_classify_union_us`：单次扫描四路TopK，直接生成hit/miss、union和legacy暂存项；
- `cpu_du_victim_select_us`：优先free slot，再用slot-owner clock选择未保护victim；
- `cpu_du_legacy_metadata_us`：保持miss输入顺序并将暂存ordinal回填为destination slot；
- `cpu_du_mapped_output_flush_us`：将每worker固定CPU-local `sourceIds/attentionSlots`
  顺序批量写入caller-owned swapped memory；
- `cpu_du_union_hcomm_metadata_us`：发布显式count并按有效前缀复位slot scratch；
- `cpu_du_state_commit_us`：victim 失效与 miss token-to-slot 提交；
- `cpu_du_state_commit_thread_cpu_us`：commit期间本worker实际获得CPU的时间；
- `cpu_du_state_commit_descheduled_us`：`max(wall-thread_cpu,0)`，近似调度/抢占时间；
- `cpu_du_state_commit_cpu_ratio_pct`：thread CPU / wall比例；
- `cpu_du_publish_us`：request completion counter 和最后一个 request 的 ready 发布；
- `cpu_du_critical_us`：TopK ready 到 union/Hcomm metadata 完成；
- `cpu_du_critical_thread_cpu_us`：critical 期间本 worker 实际占用 CPU 的时间；
- `cpu_du_critical_descheduled_us`：`critical wall-thread_cpu`，用于区分算法与调度尾延迟；
- `cpu_du_request_us`：保持原口径，TopK ready 到 state commit 完成，不含 publish；
- `cpu_du_ready_publish_us`：TopK ready 到下游可见，不受 state commit 调序影响；
- `cpu_du_generation_max_us`：每代 32 个 request 中最慢 request，再对 iteration 取分位数；
- `cpu_du_group0_max_us`/`group1_max_us`：两个 16-request group 各自的尾部耗时。

需要在 msprof Host Timeline 中直接看 CPU DU 进度时，增加
`--cpu-du-mstx`。第一个 IO group 的 worker 0～15 都会调用 mstx；group 1 不打点，
避免把诊断范围扩大到全部32线程。Graph等价流水的range名称包含
request、step、layer和generation；每个worker会产生以下
四类 range：

- `cpu_du_li_ready_to_done_*`：TopK ready 到 publish 和 state commit 均完成的外层窗口；
- `cpu_du_critical_*`：分类、victim 选择和 IO/SFA metadata；
- `cpu_du_ready_publish_*`：向 AICPU 发布该 request 的 ready；
- `cpu_du_state_commit_*`：更新 CPU-local 索引状态。

默认 `after_publish` 下，`ready_publish` 先于 `state_commit`，因此本 request 的
state commit 不会阻塞本组 Hcomm。Hcomm 仍需等待该 group 的 16 个 request 全部 ready，
所以应比较16个 `ready_publish` 的最晚结束点与 AICPU `ready_wait`；同时对照
`cpu_du_ready_group*_max_p50_us` 和 `cpu_du_group_exposed_tail_p50_us`。该开关是穿刺诊断，
多线程 mstx 本身可能扰动微秒级时延，不作为最终性能准入口径。开启时 msprof
还必须带 `--msproftx=on`，matrix 会自动补上。MSTX 数据位于 msprof 的
Host/MsprofTx timeline，不会作为普通算子出现在 `task_time.csv`：

```bash
python test/run_remote_offload_matrix.py \
  --execution graphex --layers 78 --warmup 5 --iterations 10 \
  --cpu-du-mstx --with-msprof \
  --device-eid <32位EID> --pool-ip <pool控制面IPv4>
```

CPU DU 使用 32 个直接创建的常驻 `std::thread`，不经过 PyTorch intra-op/inter-op
线程池，所以 `torch.set_num_threads()`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` 不会把它
限制为单线程。多核退化优先检查进程 cpuset/cgroup quota、物理核与 SMT/NUMA 映射，并用
`--cpu-du-first-cpu`配合`--cpu-du-cpu-stride`绑定同一NUMA node上不重叠的物理核。
stride只控制逻辑CPU编号间隔，应先用`lscpu -e=CPU,CORE,SOCKET,NODE`确认SMT sibling
的实际编号。内部两个 group completion
counter、每 worker 的 state 辅助结构和 scratch 也各自按 cache line 对齐，避免热路径
在相邻 worker 之间产生伪共享。

Host profile 还会分别输出 worker 0/15 的 classify、victim、legacy metadata、union/Hcomm
metadata、critical、publish、state commit 和 `li_ready_to_done`。其中 critical 在
`PublishGraph()` 之前结束，不包含 group counter；若某个 worker 的 critical 明显更长，
应使用对应的 `critical_thread_cpu` 与 `critical_descheduled` 区分内存/算法竞争和调度。

### CPU DU kernel-only profiling

Host profile 中 `critical_thread_cpu` 接近 `critical wall` 时，长尾不是线程被调度出去，
应继续检查 `ProcessRequest` 内的指令与内存访问。profiling build 保持 `-O3`，只额外加入
调试符号和 frame pointer，并禁止编译器把 `ProcessRequest` 内联；默认构建不受影响：

```bash
CPU_DU_PERF_BUILD=1 BUILD_JOBS=32 SOC_VERSION=ascend950 \
  bash build_and_install.sh
```

使用仓内脚本采样32个常驻`cpu_du_XX`线程，并只报告`ProcessRequest`符号：

```bash
CPU_DU_PERF_EVENT=cycles:u \
  bash test/profile_cpu_du_perf.sh \
  python test/remote_offload_656_perf.py <原有参数> --cpu-du-mstx
```

缓存miss可以用相同命令把事件改为`cache-misses:u`。建议使用至少5次warmup、20次
iteration，避免单个request只有不到一个采样点。脚本打印完整复现命令并生成单个
`cpu_du_perf.data`。不要直接用无过滤的`perf report -i cpu_du_perf.data`判断CPU DU占比：
它的分母包含Python、NPU runtime以及CPU DU的TopK busy polling，`ProcessRequest`显示为
`0.01%`不代表函数内部没有热点。脚本按worker线程名和`ProcessRequest`过滤，关闭Children
累加，并同时打印绝对样本数；报告百分比只用于比较过滤后的CPU DU worker样本。若系统禁止
PMU采样，先检查`/proc/sys/kernel/perf_event_paranoid`和容器的perf权限。

脚本会连续打印函数报告和按`srcline`聚合的C++源码行报告。要得到严格的“函数内部占比”，
先从函数报告复制完整的demangle符号名，再执行local-period annotate：

```bash
CPU_DU_PERF_ANNOTATE_SYMBOL='<完整ProcessRequest符号名>' \
  CPU_DU_PERF_EVENT=cycles:u \
  bash test/profile_cpu_du_perf.sh \
  python test/remote_offload_656_perf.py <原有参数> --cpu-du-mstx

# 对已有data文件也可以直接执行
perf annotate -i cpu_du_perf.data --stdio \
  --percent-type local-period --symbol '<完整ProcessRequest符号名>'
```

`-O3`下同一源码行可能对应多条重排后的汇编，最终应以annotate中的load/store指令热点
为准，而不是只看源码行百分比。

普通`cycles:u`采样不会生成`perf report`的IPC/IPC Coverage列；该列来自branch-stack中
基本块的cycles信息。CPU PMU支持branch stack时可以加
`CPU_DU_PERF_BRANCH_STACK=1`，脚本会给`perf record`附加`-b`。若服务器ARM CPU不支持
branch stack，这两列仍不可用；此时精确的kernel-only IPC需要在`ProcessRequest`入口/出口
用`perf_event_open`门控cycles和instructions，不能用包含busy polling的进程级
`perf stat`替代。

若`cache-misses`仍集中在CPU-local `sourceIds`顺序store，可使用只面向性能归因的
compile-time A/B构建：

```bash
cd torch_extension
rm -rf build
rm -f kvcache_scatter_copy_custom_ops/*.so
CPU_DU_PERF_BUILD=1 CPU_DU_SKIP_SOURCE_IDS=1 MAX_JOBS=32 \
  python3 setup.py build_ext --inplace
```

该构建同时跳过hit/miss `sourceIds` store、miss区间reverse和最终source tensor flush，
但保留`attentionSlots`、Hcomm metadata和ready发布。当前`remote_offload_656_perf.py`
没有消费CPU DU的`source_ids_out`，所以可以用于IO/Scatter/SFA性能穿刺；其source tensor
内容无效，不能运行通用CPU DU功能正确性测试，也不能作为生产构建。恢复时清理build并
在不设置`CPU_DU_SKIP_SOURCE_IDS`的情况下重编。该A/B必须保持生产配置
`bs=32/worker=32`、相同绑核和相同warmup/iteration；单worker结果无法反映32个独占
buffer共同竞争LLC fill、write-allocate和内存带宽造成的退化。

source store去除后若热点转移到必须保留的`attentionSlots`，可继续使用16-bit local
scratch A/B；slot和miss ordinal上限均为8191，因此该压缩不受1M token序列长度影响，
对外仍顺序展开为原有int32 tensor：

```bash
cd torch_extension
rm -rf build
rm -f kvcache_scatter_copy_custom_ops/*.so
CPU_DU_PERF_BUILD=1 CPU_DU_SKIP_SOURCE_IDS=1 \
CPU_DU_COMPACT_ATTENTION=1 MAX_JOBS=32 \
  python3 setup.py build_ext --inplace
```

该A/B把每worker attention scratch的write-allocate footprint从32KB降为16KB，仍必须以
`bs=32/worker=32`比较`classify_union`、`mapped_output_flush`和critical thread CPU。
若要单独验证compact attention的完整功能，去掉`CPU_DU_SKIP_SOURCE_IDS`后编译并运行
CPU DU eager/graph单测。

compact attention若没有收益，应回到32-bit scratch并单独测试最终mapped output的
non-temporal大块store。该路径每次读取64B local数据并用两条`STNP`写出一个完整cache
line，只改变最终CPU不再回读的`sourceIds/attentionSlots` flush：

```bash
cd torch_extension
rm -rf build
rm -f kvcache_scatter_copy_custom_ops/*.so
CPU_DU_PERF_BUILD=1 CPU_DU_SKIP_SOURCE_IDS=1 \
CPU_DU_NONTEMPORAL_OUTPUT=1 MAX_JOBS=32 \
  python3 setup.py build_ext --inplace
```

`STNP`在AArch64上只是non-temporal hint，CPU仍可选择分配cache line；非AArch64构建
自动回退到`memcpy`。该A/B不改变ready release发布顺序，但必须同时检查数值正确性、
`mapped_output_flush`以及其它worker的`classify_union/critical_thread_cpu`：主要收益可能
来自减少flush对正在分类worker的共享cache污染，而不是flush自身变短。

若只替换最终flush没有收益，说明热点是分类期间覆盖整行local attention，而不是flush。
可以让分类过程只复用每query一个64B block，凑满16个hit slot后直接用`STNP`写最终
attention；miss阶段只暂存ordinal，slot分配完成后继续填满同一block：

```bash
cd torch_extension
rm -rf build
rm -f kvcache_scatter_copy_custom_ops/*.so
CPU_DU_PERF_BUILD=1 CPU_DU_SKIP_SOURCE_IDS=1 \
CPU_DU_NONTEMPORAL_OUTPUT=1 CPU_DU_STREAM_ATTENTION=1 \
MAX_JOBS=32 python3 setup.py build_ext --inplace
```

该模式不启用compact attention。每worker不再顺序写满32KB local attention，只有miss
ordinal写入其有效前缀；最终int32 attention仍严格保持`[hits][misses]`输入顺序，且在
ready发布前全部完成。由于attention仍是完整有效输出，可继续运行Remote IO/Scatter/SFA
正确性与性能测试。

### 4.1 Production CPU DU 原位A/B

`cpu_du_implicit_dba_perf.py`直接运行`SwappedCpuDuImplicitDbaRuntime`的Graph worker。
默认先用官方C8 LI生成真实TopK及与之匹配的随机residency/slot state，再让LI按两个BS16
group把结果写入swapped TopK。它保留generation polling、TopK sentinel polling、常驻
worker、group计数和ready generation发布，但不接Hcomm/SFA：

```bash
python test/cpu_du_implicit_dba_perf.py \
  --modes comm_only,kernel_local,kernel_swapped_no_commit,full \
  --workers 1,32 --input-patterns real_random \
  --producer-orders topk_then_generation,generation_then_topk \
  --lookup-prefetch-distances 0,8,16,32 \
  --misses 100 --candidate-length 131072 \
  --warmup 5 --iterations 30 --first-cpu <起始CPU或-1> --cpu-stride 2 \
  --main-cpu <协调CPU或-1> --csv cpu_du_production_ab.csv
```

`topk_then_generation`让CPU在LI完成后才观察到generation，是无并发polling的控制组；
`generation_then_topk`先发布generation，再执行两个BS16 LI，复现生产中CPU polling与LI
重叠的顺序。`--input-pattern real_li`和`--input-pattern synthetic`仍分别兼容
`real_random`和`synthetic_compact`旧命令。
`lookup-prefetch-distances`控制分类循环对`state[topk[i+d]]`的读预取；`0`为未预取基线。
该预取不改变TopK、state或任何下游metadata，仅影响CPU访问时序。
`cpu-stride=2`把worker绑定为`first_cpu + worker*2`，适用于逻辑核相邻编号为SMT sibling
的机器；若`lscpu`显示不同编号规则，应相应调整stride。

定位分类延迟究竟来自union结构还是随机寻址时，固定`kernel_local`、关闭软件预取并运行
以下正交2×2矩阵：

```bash
python test/cpu_du_implicit_dba_perf.py \
  --modes kernel_local --workers 32 \
  --input-patterns synthetic_compact,synthetic_random,real_compact,real_random \
  --producer-orders topk_then_generation \
  --lookup-prefetch-distances 0 --cpu-stride 1 \
  --misses 100 --candidate-length 131072 \
  --warmup 5 --iterations 30 --csv cpu_du_address_ab.csv
```

`synthetic/real`只改变四路TopK的重复关系和union规模；`compact/random`只改变token索引
及有效slot的地址分布。`real_compact`保留真实TopK的顺序、相等关系及每个token的hit/miss
身份，仅把token和slot重编号到紧凑区间；`synthetic_random`保留四路完全相同、固定miss数
的synthetic union结构，但把token、resident和slot随机化。结果同时输出
`union_unique_p50`、`union_hit_p50`和`union_miss_p50`，避免把union规模变化误判为地址效应。
该矩阵中只有`real_random`仍由官方C8 LI直接生产TopK，其余三项拷贝预构造TopK；因此归因
以`classify_union`和`critical_thread_cpu`为主，生产者/轮次wall time只作辅助观察。

确认随机地址是主要开销后，可在完全相同的真实union拓扑下继续拆分`token→slot`与
`hitOrdinalBySlot[slot]`：

```bash
python test/cpu_du_implicit_dba_perf.py \
  --modes kernel_local --workers 32 \
  --input-patterns real_compact,real_token_compact_slot_random,real_token_random_slot_compact,real_random \
  --producer-orders topk_then_generation \
  --lookup-prefetch-distances 0 --cpu-stride 1 \
  --misses 100 --candidate-length 131072 \
  --warmup 5 --iterations 30 --csv cpu_du_token_slot_ab.csv
```

四项依次对应`token/slot = compact/compact、compact/random、random/compact、random/random`。
它们保留相同的TopK顺序、重复关系、hit/miss身份和cache budget，只改变token下标与slot值
的重编号方式；输出中的`token_layout`和`slot_layout`可直接作为结果分组列。

确认`token→slot`随机访问是主要开销后，可以只以32KiB的`slot→token[8192]`为权威状态，
比较三个无hash的反查算法：

- `slot_scalar`（A1）：每个TopK token顺序扫描全部slot；
- `slot_neon`（A2）：与A1语义相同，AArch64每轮用4条NEON指令比较16个int32，
  非AArch64回退scalar；
- `sort_merge`（A4）：非关键路径将resident `(token,slot)`按token排序；关键路径使用
  cache-local LSD radix排序8192个`(token,original_ordinal)`，再与resident做一次顺序merge。
  Radix直方图为每worker 4KiB且不做动态分配；根据candidate length只执行必要趟数，
  131072个candidate时自适应为9+8 bit两趟，实际使用的直方图分别只有1KiB和512B。
  接口名保留`sort_merge`以兼容已有命令。

默认`dense`生产路径不变。重新编译`torch_extension`后运行：

```bash
python test/cpu_du_implicit_dba_perf.py \
  --modes kernel_local --workers 1,32 \
  --input-patterns real_random \
  --producer-orders topk_then_generation \
  --lookup-algorithms dense,slot_scalar,slot_neon,sort_merge \
  --lookup-prefetch-distances 0 --cpu-stride 1 \
  --misses 100 --candidate-length 131072 \
  --warmup 2 --iterations 10 --csv cpu_du_slot_lookup_ab.csv
```

`lookup_algorithm`会写入终端和CSV。A1/A2对重复miss使用当前request内的小型线性miss表，
A4保持原TopK顺序回填attention slot；三者均保留现有union hit/miss、victim和state commit
输出语义。可逐项运行功能测试：

```bash
for algorithm in 0 1 2 4; do
  CPU_DU_LOOKUP_ALGORITHM=$algorithm python test/test_cpu_du_implicit_dba.py
done
```

官方A5 C8 LI的caller-owned adapter仍直接调用`aclnnQuantLightningIndexer`，没有替换
TopK kernel。仓内同源TopK实现先用16-bit histogram寻找kth value，再按candidate原始位置
分别压缩`score > kth`和`score == kth`的index；它选择了TopK集合，但没有按score或token
做全局排序。单个16K trunk的两段index各自按token递增，因此保存两段边界后只需一次
merge；当前131072 candidate会进行8轮“上一轮survivor + 新trunk”的TopK选择，最终输出
不能再假定为两个有序段。若后续允许修改LI，适合在每轮保留token有序的survivor，利用
`previous-GT/current-GT/previous-EQ/current-EQ`四个有序段做一次`MrgSort4`；否则只能在
最终TopK后增加完整排序。官方ACLNN接口本身没有“输出按token排序”的开关。

端到端656B流水默认使用 LIS + `sorted_merge_neon`；无需额外参数：

```bash
python test/remote_offload_656_perf.py \
  --mode li_cpu_du_implicit_dba \
  <其余建链与测试参数>
```

GraphEx和Graph等价eager使用同一条路径，最终`REMOTE_OFFLOAD_656_WORKLOAD_OK`会打印
`lidu_impl=a5_lis_implicit_dba_neon_cpu_du cpu_du_lookup_algorithm=sorted_merge_neon`。
`dense`与`sort_merge`参数只保留为CPU DU算法A/B诊断；两者同样消费LIS输出，不代表
恢复无序QLI。

- `comm_only`：只保留generation/TopK polling、profile时间戳和group ready发布；
- `kernel_local`：执行完全相同的`ProcessRequest`，但所有output指向普通CPU预分配buffer，
  并跳过state commit；
- `kernel_swapped_no_commit`：执行实际swapped output路径，但跳过state commit；
- `full`：当前完整生产路径，默认采用`after_publish` state commit。

`active_workers`只改变测试runtime实际启动的worker数；正式调用不传该参数时仍固定为32。
不足16个worker时，测试group以实际active worker数发布，因而1T也能完成generation协议。
比较`epoch_poll_to_publish`可看完整一轮wall time，比较`critical_thread_cpu`与
`critical_descheduled`可分离实际计算和调度；`kernel_local`到
`kernel_swapped_no_commit`的差值主要反映swapped output/coherence，后者到`full`的差值
主要反映state commit及其竞争。除`full`外的模式输出不具备下游功能语义，只能用于该
独立性能脚本。

`remote_offload_656_perf.py` 的 `--cpu-du-state-commit-mode` 支持三个 A/B/C 诊断：

- `before_publish`：诊断模式，先提交 state，再发布 metadata ready；
- `after_publish`：当前默认，先发布 metadata ready，再在 worker 进入下一代前提交 state；
- `skip`：跳过逻辑state commit，只恢复热路径的临时miss标记，用于估算性能上界，
  不可作为功能实现。

三种模式都保留独立的 state commit 与 ready publish 打点。若 `after_publish` 的
`cpu_du_ready_publish_us` 接近 `skip`，说明 state commit 可以从当前 IO 关键路径移出；
若两者仍明显不同，则需继续排查 publish 前 metadata 写入的 cache/store-drain 成本。

`io_group1_minus_group0_ready_us` 为 group 1 ready 减 group 0，正值表示前 16 个
request 更早完成。这些 CPU 数据通过 workload 的 Host profile JSON 合并，不是 msprof
设备 task，也不参与设备端准入计时。

## 5. 固定地址 generation ring

`host_offload/offload_ring.h` 定义 128B 对齐槽位。默认规划 64 个槽位，明显大于
当前 raw URMA 的 8 个命令槽，避免命令发布成为瓶颈。payload 使用预分配 arena，
槽位只保存固定 offset，因此后续可以用于图重放。

`host_offload/cpu_du_worker.h` 提供常驻 C++ worker。状态按
`request_id + epoch + layer_id` 隔离，支持注册、快照和删除；worker 轮询
`LI_READY`，可绑到指定 CPU 上执行 DU，并发布 `DU_READY`。LI 和 DU payload 都是
固定大小结构，四路 TopK、三组 source/destination/ref 和最大 8192 个 union miss
不会在热路径动态改变地址。线程可以通过 `Start(cpu)` 固定到指定 CPU。

状态机如下：

```text
FREE
  -> NPU_LI_WRITING
  -> LI_READY
  -> CPU_DU_RUNNING
  -> DU_READY
  -> COMMAND_SUBMITTED
  -> DATA_READY
  -> FREE
```

任意执行阶段都可以进入 `ERROR`，消费方记录错误后再释放槽位。所有状态转换同时
校验 generation；环回后，旧 generation 不能操作被新请求复用的槽位。

PyTorch 扩展导出 `CpuDuWorkerRuntime`，用于在上层接入之前独立验证完整状态机：

```python
worker = CpuDuWorkerRuntime(slot_count=64, cpu=-1)
worker.register_state(request_id, epoch, layer_id, token_to_slot,
                      cache_budget, generation=0)
slot, li_address, du_address = worker.acquire(
    ring_generation, request_id, epoch, layer_id,
    query_count=4, candidate_length=token_to_slot.numel(),
)
worker.write_li(ring_generation, topk_indices)  # 或由 MTE 写 li_address
worker.publish_li(ring_generation)
du = worker.wait_du(ring_generation, timeout_ms=1000)
worker.mark_command_submitted(ring_generation)
worker.mark_data_ready(ring_generation)
worker.release(ring_generation)
```

`li_address` 和 `du_address` 在 runtime 生命周期内固定。当前 arena 是普通 Host
预分配内存；A5 集成时仍需按 MemFabric 要求完成注册/绑 NUMA，不能仅凭地址固定
就假设已经具备 MTE 零拷贝属性。

MTE 接入时使用 `smem_bm_copy_batch`：LI payload 走 `G2H`，CPU DU 输出走 `H2G`。
发布方必须先写 payload，最后以 release 语义发布状态；消费方以 acquire 语义读取。

PyTorch 扩展通过运行时加载 `libmf_smem.so` 暴露批量接口，因此普通 AICPU 构建
不新增 MemFabric 链接依赖：

```python
ret = cpu_du_mte_copy_batch(
    handle,          # smem_bm_t 的整数值
    sources,         # CPU uint64[N]
    destinations,    # CPU uint64[N]
    data_sizes,      # CPU uint64[N]
    direction=2,     # 2=G2H，3=H2G
    stream=0,
    async_copy=True,
)
ret = cpu_du_mte_wait(handle)
```

非标准安装位置通过 `MEMFABRIC_SMEM_LIB=/absolute/path/libmf_smem.so` 指定。异步
G2H 必须在发布 `LI_READY` 前 wait；异步 H2G 必须在 AICPU/Host 消费 DU payload
或提交数据命令前 wait。`DU_READY` 表示 CPU 已经写完 Host 侧结果，并不表示 H2G
已经完成。

## 6. 内存池协议

`hcomm_kernel/remote_offload_protocol.h` 定义独立的版本 1 协议，避免在原型阶段改变
现有 raw URMA GET benchmark 的字节 ABI。

操作码包括：

- `GET`：Pool 数据写入 HBM staging；
- `PUT_FULL`：拉取已经封闭的完整 KV block；
- `PUT_TAIL`：拉取当前 decode step 的 partial tail；
- `METADATA_COMMIT`：提交 request-step 元数据；
- `SNAPSHOT`：保存/恢复 DU 状态；
- `POOL_DU_PUSH`：远端 DU 原型。

Put 的数据方向为 Pool 发起 URMA READ：`sourceGva` 是 NPU HBM，`destinationGva`
是 Pool 内存。必须先完成所有层的 payload，再提交 request-step metadata。元数据
包含 request、epoch、generation、逻辑长度、tail 有效长度、block table 数量和
token-slot 增量数量。失败时上一 committed generation 仍然有效。

`host_offload/metadata_store.h` 已实现 Host 参考状态机：

- transaction 按 `request_id + epoch + generation` 标识；
- 所有预期 layer 都标记 payload complete 后才能 commit；
- 相同 transaction 的 Begin、Record 和 Commit 可以幂等重试；
- 旧 epoch/generation 被拒绝；
- Abort 只删除 pending transaction，不影响上一 committed snapshot；
- tail 有效长度限制为 1～127，且必须等于逻辑长度对 128 的余数；sealed full
  block 的逻辑长度必须按 128 对齐且 tail 有效长度为 0。

该状态机已进入无 NPU 单测；Pool 侧 URMA READ handler 尚待 A5/UMDK 环境接入。

## 7. 构建和单算子测试

无需 NPU 的 CPU DU/ring 测试：

```bash
bash test/run_cpu_du_host_test.sh
```

### 7.1 CPU DU 性能测试

`cpu_du_perf.py` 不访问 NPU、URMA 或 MemFabric，分别测试同步 Host ABI、ring
单 worker 和按 batch 并行的常驻 worker：

```bash
python test/cpu_du_perf.py \
  --modes sync,worker,batch \
  --batch-sizes 1,8,32 \
  --candidate-lengths 65536,131072,262144 \
  --misses 0,100,200,400 \
  --query-count 4 --warmup 10 --iterations 50 \
  --csv cpu_du_perf.csv
```

- `sync_union_abi` 包含 union 同步接口的状态导入/校验、DU、状态提交和输出 tensor
  构造；
- `worker_union_e2e` 包含 ring acquire、LI payload 写入与发布、常驻线程 DU、等待、结果
  tensor 构造和槽位释放，不包含测试用的状态重新注册；
- `batch_union_parallel` 在构造阶段创建线程并注册 BS 份状态，计时区只包含模板恢复、
  一次批量任务发布、按 request 并行 DU、等待和预分配输出写入；通过
  `--batch-threads`/`--batch-first-cpu` 控制线程数和连续绑核；
- `request_IOPS` 是每秒完成的 request/layer DU 数；
- `selected_token_IOPS` 是所有 MTP query 每秒处理的 TopK token 数；
- `unique_miss_IOPS` 是 DU 每秒产生的唯一远端 IO 数，不代表这些 IO 已经由 URMA
  完成。
- `potential_kv_ref_reduction_pct` 根据当前 TopK 重叠率计算
  `1-(union_hits+union_misses)/(query_count*2048)`，只表示 union-driven SFA 可复用的
  KV 引用上限，不等同于最终 kernel 加速比。

每个样本使用相同初始缓存状态，因此不同迭代具有相同 miss 数。同步/ring 模式在
计时区外恢复或注册状态；batch 模式为复现真实固定状态开销，在计时区内把已校验
模板复制回常驻状态。需要降低调度噪声时，可通过 `--main-cpu` 固定主线程，使用
`--worker-cpu` 固定 ring worker，或用 `--batch-first-cpu` 连续绑定 batch worker；
这些 CPU 应与 URMA poll/gather 线程隔离并位于合适的 NUMA node。脚本在每个 case
前打印等效复现命令，结束时再次打印纯性能汇总；CSV 只保存结构化性能字段，不保存
命令。

这个脚本只评价当前已经实现的 CPU DU，不包含 LightningIndexer 本身，也不包含
MTE/UB.mem、AICPU 命令下发或 URMA 数据传输。后续接入完整 NPU 标准 LI + CPU DU
链路时，应将这些阶段单独打点，避免把通信等待误记为 DU 计算时间。

CPU DU batch 与 C8 MTP LIDU 的统一单算子性能入口如下：

```bash
python test/run_remote_offload_operator_perf.py \
  --device npu:0 --bs 32 --query-count 4 \
  --candidate-length 131072 --cache-budget 8192 \
  --misses 100,200 --cpu-du-threads 32 \
  --cpu-du-first-cpu <起始CPU或-1> \
  --profile-root operator_msprof \
  --csv operator_perf_results.csv
```

CPU DU 只测试一次 `CpuDuBatchWorkerRuntime.run()` 覆盖整个 BS 的
`batch_union_parallel`，计时源为 Host `perf_counter`。其 `low_overlap` 输入让四路
query 的 hit 尽量不重叠，同时共享同一组 100/200 unique miss，比全共享 TopK 更接近
真实 MTP3 的 union 工作量。C8 MTP LIDU 不使用 Event；驱动通过 msprof task-time
提取 `A5FusedLiManageMtpC8`，忽略 pool restore。最终 CSV 只保留关键延迟、整数 IOPS、
线程数、计时源和状态，不保存命令。

两者不是端到端的直接速度对比：CPU DU 行不含 LI、D2H/H2D，C8 行是 NPU LI+DU
融合 kernel。它们分别回答“整批 CPU DU 是否足够快”和“融合 C8 LIDU 本身多慢”。

统一的阶段 1A 入口默认只运行 Host 用例：

```bash
python test/run_remote_offload_single_op_tests.py \
  --components host \
  --json /tmp/remote_offload_single_op.json
```

在已经启动 Mock Pool 并完成 A5 环境配置后，可以运行全部现有硬件组件：

```bash
python test/run_remote_offload_single_op_tests.py \
  --components host,cpu_du_extension,cpu_du_implicit_dba,aicpu,pool_get,copy_sfa,c8_aiv_scatter,c8_mtp_lidu,c8_scatter,c8_mtp_sfa \
  --json /tmp/remote_offload_single_op.json
```

脚本会先打印完整复现命令，临时构建目录退出时自动清理。测试覆盖：

- 零 miss；
- 单路 miss 与 NPU 兼容排列；
- 两路 MTP 重复 miss 去重及 query mask；
- 四路 `0/100/200/300` miss；
- 同步 CPU DU 与 64 槽常驻 worker 扩展接口；
- victim 不足时事务回滚；
- 非法重复 slot；
- generation 正常状态机、环回和 stale generation；
- 错误状态释放；
- 协议 ABI 大小和操作码。

A5 上已有算子的基础功能测试：

```bash
python test/correctness.py --device npu:0 --dtypes bf16,fp16
```

内存池链路的最小功能测试见
[`test/urma_mock_pool/README.md`](../test/urma_mock_pool/README.md)。656B 使用专用
`ScatterIoFromStagingC8`，目标张量是 `[blocks,128,656]` 的 packed byte view。
不能把旧的 BF16 拆分 KV scatter 或 BF16 remote SFA 当作 C8 CopySFA 使用。

## 8. 功能矩阵与性能准入

阶段 1 的矩阵不再展开盘模型，只固定以下口径：

- 656B packed C8；
- BS=32，LI candidate SeqLen=128K；
- MTP3，即 3 个 draft、1 个 root、`query_count=4`；
- 每路 SFA 为 Top-2048 + dense tail 256 + causal 1/2/3/4，因此四路分别读取
  2305/2306/2307/2308 个 slot；
- 每 request 的 union miss 为 100/200；
- 1 lane / 1 jetty、Host push 100%、最大聚合率；当前硬件暂不支持 4 Jetty；
- `max_subios_per_wqe=0`、`fixed_wqe_bytes=0`，不引入 64 IO command cap；
- Pool 使用 `--pipeline-mib 2`。

矩阵的每个 case 是独立 Python 进程，会在结束时 disconnect，并在下一 case 重新
建链。Mock Pool 已支持串行 session 重建：新连接到达后先停止旧 poller、释放旧
NPU reverse resource，再导入新资源。Pool 只需启动一次；当前不支持多个 active
客户端并发。

先编译仓内 C8 LIDU/SFA 与 656B AIV completion scatter：

```bash
ENABLE_C8_MTP_OPS=1 ENABLE_LOCAL_AIV=1 \
SOC_VERSION=ascend950 bash build_and_install.sh
```

远端 Pool 推荐命令如下；`poll-cpus` 和 `gather-cpus` 需按机器 NUMA 拓扑调整：

```bash
test/urma_mock_pool/urma_mock_pool \
  --device <urma-device> --blocks 4096 --jetty-count 1 \
  --control-port 19090 --poll-threads 1 --poll-cpus <cpu> \
  --gather-threads 4 --gather-cpus <cpu,cpu,cpu,cpu> \
  --gather-kernel sve2 --pipeline-mib 2 --hold-seconds 3600
```

NPU 侧 eager 一次运行 6 个 case 的纯功能矩阵（2 个 miss 数 × 3 条等价流水）：

```bash
python test/run_remote_offload_matrix.py \
  --device-eid <32位EID> --device-phy-id 0 \
  --pool-ip <pool控制面IPv4> --control-port 19090 \
  --lanes 1 --cpu-du-threads 32 --cpu-du-first-cpu <起始CPU或-1> \
  --csv remote_offload_results.csv
```

eager 与 GraphEx 矩阵都只运行 `no_offload` 与 `li_cpu_du_implicit_dba`；CPU DU 同时跑
`--aicpu-completion-mode aicpu/aiv` 两个 case，分别由 AICPU 或 AIV 等待远端
completion。
固定 BS32、MTP3，layer 可配置（整模型实验使用 78 层）；candidate 每层把
LI 按 request 0～15 和 16～31 拆成两个
BS16/T64，让 CPU DU 能尽早发布第一组 IO。no-offload 准入基线仍使用一次完整 BS32
LI，并为 LI output 与 SFA attention metadata 使用普通 HBM，避免 swapped-memory
人为降低基线。两条路径的 SFA 都保持一次完整 BS32，并在其后用 `A5AivDelay` 模拟
800 μs 全 AIV MoE 窗口：

```bash
python test/run_remote_offload_matrix.py \
  --execution graphex --layers 78 --moe-us 800 \
  --device-eid <32位EID> --device-phy-id 0 \
  --pool-ip <pool控制面IPv4> --control-port 19090 \
  --lanes 1 --cpu-du-threads 32 --cpu-du-first-cpu <起始CPU或-1> \
  --csv remote_offload_graphex_functional.csv
```

每个 parity 使用独立编译图。图通过
`torch.compile(..., backend="npugraph_ex", fullgraph=True)` 捕获；compute stream
执行 LI/SFA/MoE 与两组 AIV scatter，IO stream 只执行两组 AICPU Hcomm。图内
原生 `torch.npu.Stream/torch.npu.stream()` 使 IO stream 成为 GraphEx 可见的 scope，
Hcomm launcher 提交到 IO capture stream；Scatter 在计算流 poll 对应 completion。
Hcomm 与 Scatter 共享 mutable ordering ticket，由 GraphEx 根据跨流数据依赖生成内部
同步；Scatter 返回后同流计算才能继续。Python replay
循环中没有 Event 或 `synchronize()`。generation 在 replay 前更新到固定 swapped int64 Tensor；ready 使用
同一个 generation 值，避免把 parity 上一轮的 ready 当成本轮完成。完整设计见
[`remote_offload_graphex_plan.md`](remote_offload_graphex_plan.md)。

raw pool 注册的 staging/completion 不作为 `GraphStep` buffer 或 FX placeholder；Hcomm
与 Scatter 只在图中携带静态 group/slot/token 数，并由 C++ wrapper 从同一个 pool
connection 解析真实 view。否则 GraphEx 可能给 caller 输入绑定 shadow buffer，使远端和
AICPU 写入的地址与 Scatter 轮询地址不同。通用排查方法见
[`../experience/graphex.md`](../experience/graphex.md)。
两个连续异步提交的 parity 使用四个独立 staging region 和四个
completion slot；同 parity/group 在 layer 间用独立 ticket 循环复用，因此物理
slot 数不随层数增长。两个 group 的 ticket 不共享，保留 Hcomm1 和 Scatter0
的并行。否则
单步 debug 可通过，但 warmup 后的第二次 replay 可能覆盖第一张图仍在使用的外部状态。
两个 parity 还使用不同随机 query、remote block-table 偏移和 HBM 物理区，
避免多 step 始终重复访问同一组地址。

`--execution eager` 使用相同的 layer、LI 拆分、CPU DU graph-runtime、Hcomm/Scatter
caller-owned wrapper、staging/completion/generation 轮转和 SFA/MoE；区别只是不用
`torch.compile` capture/replay。每个 Hcomm 后记录真实 IO-stream Event，计算流等待后
提交 Scatter；Scatter 后再记录 Event，IO 流在同 parity/group 下一次复用区域前等待。
因此 eager 可作为 GraphEx 调度和功能的逐算子等价对照，而不是旧实现的另一条协议路径。

不连接远端 Pool 即可先运行最小双流穿刺。脚本只编译一张图：计算流执行三次
`A5AivDelay`，原生 IO stream 执行一次；GraphEx 自动插入 capture 闭环同步。加
`--with-msprof` 后脚本会直接解析 `task_time.csv`；最后一个测量窗口必须只有两个
stream ID，调用数分别为 `3×iterations` 和 `1×iterations`：

```bash
python test/graphex_dual_stream_probe.py \
  --device npu:0 --warmup 1 --iterations 3 \
  --with-msprof --profile-dir dual_stream_probe_msprof --dump-fx
```

`remote_offload_656_perf.py` 为 parity 0/1 分别编译一张图，所以若只沿 step 看某一个
算子，出现 `51,52,51,52` 交替通常表示两张 parity 图各自使用了不同 replay/merged
stream，并不能证明图内分出了 IO 流。双流判定必须在同一个 step 内比较 LI/Scatter/SFA
与 Hcomm 的 stream ID；预期前三者相同，Hcomm 不同。

调试 capture 时可给单个最小 case 增加 `--dump-graph`。脚本会打印 GraphEx 后端
收到的 FX Python 代码、各 target 的节点数，以及 `backend ready`、首次调用返回和
最终同步的边界。若停在 `GRAPH_INVOKE_BEGIN` 与 `FX_GRAPH_BEGIN` 之间，问题发生在
Dynamo tracing；若打印了 FX 图但没有 `GRAPH_BACKEND_READY`，问题发生在后端编译；
若调用已经返回但停在 `GRAPH_SYNC_BEGIN`，则是捕获后的设备图执行未完成。

若对端只收到第一组 1600 个子 IO，可运行 completion 单步诊断。该模式只保留
LI、Hcomm、Scatter 和跨流 wait，跳过 SFA，并为 AICPU ready/completion polling
与 AIV Scatter polling 加入五秒诊断超时。超时时诊断路径会临时补齐 completion，
使后续 Scatter 能退出：

```bash
python test/remote_offload_656_perf.py \
  --mode li_cpu_du_implicit_dba --execution graphex \
  --device-eid <32位EID> --device-phy-id 0 \
  --pool-ip <pool控制面IPv4> --control-port 19090 --lanes 1 \
  --bs 32 --candidate-seqlen 131072 --misses-per-request 100 \
  --heads 32 --cpu-du-threads 32 --cpu-du-first-cpu <起始CPU或-1> \
  --layers 1 --warmup 0 --iterations 1 --moe-us 0 \
  --dump-graph --debug-completion
```

`REMOTE_OFFLOAD_COMPLETION_LAYOUT` 中 `completion_ptr` 应等于
`expected_ptr`，`expected_gva` 应等于 Pool 打印的 completion WRITE target。
最终阶段码含义如下：`a0ff` 为 AICPU 读到 generation 0，`a101` 为 ready 已观察，
`a102/a103/a104` 分别为 completion
已 armed、命令已提交、Hcomm thread sync 已返回，`a201` 为 AICPU 已观察到远端
completion；`a1ff/a2ff` 分别为 ready/completion 超时，超时前的实际值记录在
`aicpu_timeout_value`；`b100/b101/b102/b1ff` 分别表示 Scatter 已进入 completion
polling、已观察到 completion、copy 已完成、polling 超时。`caller_status=0xc100`
表示对应 Graph Hcomm 节点进入了 AICPU，`caller_generation` 是该节点实际读取到的
generation；两者为零表示该节点没有启动。Scatter 状态由 Host 在图执行
返回后打印；若终端停在 `GRAPH_INVOKE_BEGIN` 且五秒后仍未返回，说明 Scatter 尚未启动，
或卡点已经不在其 completion polling 循环内，此时用 msprof 检查 Scatter 节点是否下发。

Graph Hcomm 在参数 ABI 末尾增加了 generation Tensor、versioned ready 和 ordering
ticket，因此必须同步重编当前扩展及匹配的 Hcomm device `ccl_kernel`；只重编 OPP 会
继续加载旧 AICPU ABI。单算子先运行：

```bash
VLLM_DSA_ROOT="$(pwd)"
cd ../hcomm-a5
HCOMM_EXTRA_CMAKE_ARGS="-DKVCACHE_SCATTER_COPY_HCOMM_SOURCE=${VLLM_DSA_ROOT}/hcomm_kernel/kvcache_scatter_copy_hcomm.cpp" \
  bash build.sh --aicpu -j32 -p "${CANN_ROOT}"
```

将该次构建的 Host Hcomm、`libccl_kernel.so` 和 `ccl_kernel.json` 一起部署后，再回到
本仓库构建扩展/OPP；不能只替换其中一个产物。

```bash
python test/run_remote_offload_single_op_tests.py \
  --components cpu_du_implicit_dba_graph,li_c8_mtp_split_bs32,c8_aiv_scatter,c8_mtp_sfa,aiv_delay
```

`remote_offload_656_perf.py` 不创建 timing Event，也不调用 `elapsed_time`。普通路径在
同一 stream 保序；隐式 DBA 路径使用一个只表达 stream 依赖的 NPU Event，让主 stream
的 SFA 等待两个 IO ubatch 完成，不在 Host 上等待或计时。最终只做一次同步。纯功能
矩阵仅验证 LIDU/LI、CPU DU、AICPU IO、AIV scatter 和 SFA 的功能及 IO-only 约束；
基于 Event 的数字不能用于准入。

每个 case 执行前打印完整 `REPRODUCE_COMMAND`，紧接着打印功能状态；全部完成后再次
打印纯 case 汇总。CSV 不保存命令，仅保存关键结构与 `ok_functional` 或 `failed_*`
状态。

性能矩阵在同一驱动中启用 `--with-msprof`。每个 case 都由 msprof 运行，脚本随即
解析该 case 的 `task_time`，最后生成一份合并性能 CSV：

```bash
python test/run_remote_offload_matrix.py \
  --execution graphex --layers 2 --moe-us 800 \
  --device-eid <32位EID> --device-phy-id 0 \
  --pool-ip <pool控制面IPv4> --control-port 19090 --lanes 1 \
  --with-msprof --profile-root remote_offload_msprof \
  --csv remote_offload_msprof_results.csv
```

`remote_offload_msprof` 下每个 case 只有一个扁平目录，目录名包含运行时间、模式和
miss 数；msprof 原始标准输出和标准错误写入该目录的 `msprof.log`，避免污染矩阵终端。
终端仍先打印可复现命令和单 case 性能，结束后再打印不含命令的性能汇总。合并 CSV
只包含关键维度、index/chain/AICPU IO/AIV scatter/SFA p50、两个 16-request ubatch 的
独立 IO/scatter p50、LI 与 IO/scatter 重叠时间、CPU DU request 时间、IOPS、有效
payload GB/s、相对同 miss `no_offload` 的 p50 比例、同步/常驻线程语义和状态，不
包含命令。
`ok_profiled` 表示 workload 和 task-time 解析均成功。GraphEx 还要求
`A5AivDelay` 的实测总时间与 `layers×moe_us` 一致（允差取每层 50 μs 与
10% 中较大值），否则标记 `invalid_moe_delay`，不得做性能结论。candidate
还要求 LI1 早于 Scatter0 下发，且 msprof 提供 stream ID 时 Hcomm/LI
必须在不同 stream；否则标记 `invalid_graph_schedule`。candidate 的完整 step p50
不高于相同 miss `no_offload` 的 1.01 倍时打印绿色 `PERFORMANCE_GATE PASS`，否则打印
红色 `PERFORMANCE_GATE FAIL`；单纯 1% 性能未过不会让功能进程返回非零，
但 MoE 校准或 Graph 调度无效会让矩阵最终返回非零。

任一 case 失败时脚本仍写完 CSV，最后返回非零；失败 profiling 的详细输出可查看其
`msprof.log`。

单独解析一个 msprof task-time CSV（也支持直接传入 profiling 目录）：

```bash
python test/analyze_remote_offload_msprof.py \
  task_time_20260831162142.csv \
  --mode lidu_aicpu_poll_aiv --warmup 10 --iterations 20 \
  --bs 32 --misses-per-request 100 \
  --json remote_offload_msprof_baseline.json
```

GraphEx candidate 数据需额外传入 `--layers 2 --li-calls-per-layer 2`，no-offload
baseline 则使用 `--li-calls-per-layer 1`。解析器会把每个 step 内各层的 LI、Hcomm、
scatter、SFA 和 `A5AivDelay` 合并后再计算 chain p50/p90。

解析结果包含端到端 chain，LI/LIDU、AICPU IO、AIV scatter、SFA 设备 task，以及
`index→IO`、`IO→scatter`、`scatter→SFA` 的 task 间 gap。隐式 DBA 还从
`msprof.log` 合并 LI/IO/scatter/SFA submit、每 request CPU DU 和两组 ready 的完成
偏斜；旧 profiling 日志中的 D2H/H2D Host 字段仍能被独立解析，但当前模式不再生成，
合并矩阵 CSV 也不保留这些废弃列。CSV 中 `index_p50_us` 对融合路径表示 LIDU task，
对 CPU 路径表示独立 C8 LI task。隐式 DBA 每轮的两个 Hcomm 和两个 AIV scatter 按
IO stream 提交
顺序配对，`io_p50_us`/`aiv_scatter_p50_us` 是两组 duration 之和，ubatch0/1 另有独立
列。`ubatch_handoff_gap_p50_us` 表示 scatter0 结束到 IO1 开始的空洞，
`ubatch1_io_to_scatter_gap_p50_us` 表示 IO1 到 scatter1 的空洞；`total_gap` 已包含两者。
NPU 时间只依赖 task-time CSV，不引入 Event；`op_summary` 缺失不会阻塞。

`bridge_device_task_p50_us` 汇总 LI/LIDU 结束到首个 AICPU IO 开始之间 msprof 可见的
device task；`bridge_non_device_gap_p50_us` 是同一窗口扣除这些 task 后的剩余时间。
隐式 DBA 允许首个 IO 在完整 LI task 结束前启动，因此 gap 可以为负；此时应结合
`li_io_overlap_p50_us` 和 `li_scatter_overlap_p50_us` 判断隐式拆批是否真正形成重叠，
不能把负 gap 当作解析错误。

AICPU 阶段由 workload 的 generation profile 合并进结果：`ready_wait` 表示等
CPU DU，`prepare/submit/synchronize` 表示组包与本地 Hcomm 提交，
`completion_wait` 表示 AICPU 为 owner 时等远端回写。CPU DU 额外输出每组
generation/TopK 到达时间展宽、group pipeline 尾部、critical wall/thread CPU
差和估算并行度，用于判断 1.7 ms 是 DU 算法、CPU 调度还是 AICPU
ready polling 引入。

比较 AICPU prepare 时还必须保持 block-table 工作集一致。旧
`urma_remote_perf.py` 的 `16×100` case 每个请求只有一个 128-token block，所有 lookup
都命中同一个表项；本矩阵的 128K 候选包含 1024 个 block，CPU DU 输出会形成随机
lookup。前者不能作为后者的等价 prepare 基线。当前 device kernel 对 token 路径跳过
block-read 临时数组清零。对 swapped source 做超前读取、再 prefetch 随机 GVA 的版本在
A5 上反而增加 prepare，已经回退；NEON 连续 load 不能解决随机 block-table gather。
该修改只需重编部署 Hcomm device `libccl_kernel.so` 与 `ccl_kernel.json`，不改变 Torch
schema、远端 Pool 协议或 Pool 二进制。

### 8.1 AICPU swapped source A/B

`remote_offload_656_perf.py` 可在 Graph 等价的隐式 DBA 路径切换三种组包 source：

```bash
python test/remote_offload_656_perf.py \
  --mode li_cpu_du_implicit_dba --execution graphex \
  --device-eid <32位EID> --device-phy-id 0 \
  --pool-ip <pool控制面IPv4> --control-port 19090 --lanes 1 \
  --bs 32 --candidate-seqlen 131072 --misses-per-request 100 \
  --heads 32 --cpu-du-threads 32 --cpu-du-first-cpu <起始CPU或-1> \
  --layers 4 --warmup 5 --iterations 10 --moe-us 0 \
  --aicpu-source-mode swapped
```

保持其余参数不变，分别把最后一项改为 `synthetic` 和 `sdma`。`swapped` 是原始逐项
source 读取；`synthetic` 使用静态 IO 数，完全去掉 source/count 解引用，并只读取一次
远端 block GVA 后供所有 entry 复用，从而跳过逐 entry block-table gather；它仍保留
WQE 组包与远端 IO，但不做 payload 正确性验证。`sdma` 先把每个 BS16
group 的 1 MiB source view 一次搬到
本地 HBM staging 再组包。主要比较 AICPU JSON 中两组的 `prepare_p50/p90`，不要把
synthetic 结果作为功能准入。该参数改变了 launcher/AICPU 参数 ABI，因此需要同时重编
当前 Torch extension 和 Hcomm device kernel；远端 Pool 与 AIV OPP 不需要重编。

`synthetic` 还会在同一条 AICPU profile 中输出 prepare 的六段打点：

- `prepare_validate_count`：固定参数检查、16 个 request 的 copy count 累加和容量检查；
- `prepare_source_setup`：取得一次复用的远端 block GVA；
- `prepare_entry_fill_first_half/second_half`：分别写前、后 800 个 16B token entry；
- `prepare_completion_arm_cache`：计算 command/completion slot、初始化 completion 并执行
  `dc civac + dsb sy`；
- `prepare_command_finalize`：填写 command header、payload/commit descriptor 和
  commit generation。

六段逐样本之和等于 `prepare`。为避免扩大 profile ABI，它们只在性能诊断用的
`synthetic` 下复用可由命令行推导出的 metadata 字段；真实 `swapped/sdma` 的 profile
字段语义不变。本次打点仅需重编 Hcomm device kernel，不需要重编 Torch extension 或
远端 Pool。汇总同时输出 `prepare_detail_sum` 和 `prepare_detail_residual`；后者应为 0，
用于确认六段没有漏掉区间。

新版 device kernel 会把 synthetic profile 的 mode 写成
`0x53594e5052455031`（ASCII `SYNPREP1`），并在 `libccl_kernel.so` 中保留字符串
`remote_offload_synthetic_prepare_profile_v1`。Python 若观察到旧 mode `0x3` 会直接报告
加载了旧 kernel。部署前后可以执行：

```bash
strings <实际libccl_kernel.so路径> | grep remote_offload_synthetic_prepare_profile_v1
```

## 9. 输出规范

- 每条命令执行前打印可复制的等效命令；
- 运行末尾再次输出仅包含 case 状态的汇总；
- CSV 不写命令，只写关键结构、性能、CPU DU 并行与同步语义和状态；
- 单算子功能结果使用 JUnit/JSON，详细阶段打点使用诊断 JSON；
- 所有新增说明文档使用中文，代码符号、协议字段和日志原文保留英文并给出中文解释。

## 10. 当前限制

- 当前已经实现 CPU DU、批量常驻线程、MTP union/query mask、快照、generation ring、
  A5 C8 MTP LIDU、官方 C8 LI 调用、656B AICPU IO-only 路径和 packed C8 AIV
  scatter；标准化融合 LIM 源码仅支持 910B/910_93；
- 隐式 DBA GraphEx 原型已使用固定 completion slot 和 versioned generation，图内没有
  显式 NPU↔Host synchronize；仍需在 A5 环境用 FX/NGE dump 确认零 graph break 和双流；
- C8 CopySFA 真融合、MTE 注册/绑 NUMA 内存、Host 命令提交和 Pool Put handler
  尚待接入 A5 环境；
- `pool_du_push` 只定义协议，不参与第一阶段 1% 性能准入；
- 现有 raw Pool 控制连接使用普通 Host TCP，仅用于资源交换，不传输 KV payload；
- Host、Hcomm device kernel 和 OPP 必须使用匹配构建，避免描述符 ABI 不一致。

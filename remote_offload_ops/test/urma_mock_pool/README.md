# URMA Mock 内存池

## 生产回包固定使用 2MiB hugetlb

生产 DU 的 `duReply`（CPU Gather 写入、URMA WRITE 读取的 Host 源区）固定使用显式
2MiB hugetlb memfd。端口内和 shared-port Gather 都生效，无 A/B 开关、无小页回退；
不更改系统预留量，不缩小 staging，不新增 bounce copy，也不改变网络分段或 CQE 策略。
每个 context 仍容纳 `16 × 4 × 2048 × 656B` 的最大 payload 加原 metadata；
BS32 使用两个 context。额外 ready scratch 及大页对齐只增加分配尾部，不改 wire offset。

这是发送源区的页类型，**不是把整个 KV Store 换成 hugetlb**：
`tools/profile_pool_inference.py` 仍默认传 `--store-thp madvise`，仅向内核建议合并
tmpfs KV backing；`--du-store-prefault read`仍负责 DU reader 的页表预触。
Store THP 是否实际形成大页须核对 `smaps`；reply 的 hugetlb 不依赖 THP 合并。
`--store-numa-nodes`只影响 Store；reply 继承 wrapper `--numa-node` 的内存策略。

| 模式 | 每端口完整分配 | 每端口 2MiB 页数 | 每 NUMA 4 端口 | 两 NUMA 共 8 端口 |
| --- | ---: | ---: | ---: | ---: |
| 普通端口，concurrency=1 | 86MiB | 43 | 172页／344MiB | 344页／688MiB |
| concurrency=2，或 shared-port 固定双 context | 170MiB | 85 | 340页／680MiB | 680页／1360MiB |

启动器当前给每端口传 `--du-concurrency 1`；启用 shared-port 后仍为每端口预留两份
完整 reply。具体预算以 wrapper `MEMPOOL_REPLY_PLAN` 为准，不按当前实际 miss 数缩减。
大页必须在对应 NUMA 节点预留；容器还须有相应 hugetlb 配额和权限。

```bash
# 在实际 Pool 所用主机/容器查看；如更换 NUMA 节点，相应修改路径。
cat /sys/devices/system/node/node0/hugepages/hugepages-2048kB/{nr_hugepages,free_hugepages}
cat /sys/devices/system/node/node2/hugepages/hugepages-2048kB/{nr_hugepages,free_hugepages}
cat /sys/kernel/mm/hugepages/hugepages-2048kB/{free_hugepages,resv_hugepages}
```

例如节点0/2各跑4个shared端口，各需至少340个可用2MiB页。管理员可在**确认其它服务
用量后**给每节点预留512页作为余量：向对应 `nr_hugepages` 写入目标总页数，例如
`echo 512 | sudo tee /sys/devices/system/node/node0/hugepages/hugepages-2048kB/nr_hugepages`。
节点2同理。该值是总量而非增量；已有更大预留不要降低，已有占用也须额外计入。
写入后重新核对实际页数，内存碎片或节点压力可能使预留达不到目标。
无需挂载 hugetlbfs，也不用把 `/dev/shm` 改成大页文件系统。

```bash
# 只重编 Pool + wrapper；无需重编 NPU OPP / Torch extension / 框架。
PROFILE=1 bash test/urma_mock_pool/build.sh

# 原整网启动命令不变；不加任何页模式参数。
python3 tools/profile_pool_inference.py --remote-config /path/to/remote-shared.json --no-perf
# 原有 --shared-port-gather 只切换任务调度，不切换页类型。

# 可选：已有共享 Host 回归，需要 Linux 和至少170个可用2MiB页。
tmp/mempool-build/test_remote_store_du --shared-gather
```

`build_store.sh`默认仍运行普通 Store/Session 回归，并明确打印共享大页用例未运行；
上面的显式入口才执行共享大页／跨进程 Gather 用例，失败不回退或自动跳过。
`interval-gather`性能工具复用生产SharedGather，发送源同样需要85页（170MiB）。

启动器先检查新 Pool/wrapper 的能力标记、各 NUMA 页数与全局未预留余量，
`/dev/shm`容量单独检查 Store＋共享控制元数据；不把 hugetlb reply 再计入 tmpfs。
`DU_REPLY_MEMORY ... pages=hugetlb-2m ... prefault=populate_write`记录实际映射；
只有整个映射的 `MADV_POPULATE_WRITE` 成功后才允许注册 MR，要求 Linux 5.14+ 或相应
backport。不支持、页数/权限/cgroup不足、MR注册失败均明确报错。
预检查只是快照；实际预触和 MR 仍可能因并发资源变化失败。

共享模式由 wrapper 持有一个 reply memfd，子进程从同一 PID namespace 的
`/proc/<wrapper-pid>/fd/<fd>`打开并核对 dev/inode/大小/2MiB页型，独立映射同一物理页。
新 `.gather` 文件只保存任务元数据；旧 IPC 格式不兼容，应同时更新 wrapper/Pool，
重启全部子进程并使用新的 backing 路径。先排空 DMA、注销 MR，再释放映射；
不能把预触完成当作发送完成，也不改变 NPU consumption/APPLIED 边界。
本机只验证了 Host 构建/普通 CPU 回归与启动计划；真实 Linux 大页、URMA 注册和
端到端带宽/尾延迟仍需服务器验证，不能由独立 probe 的收益直接保证生产收益。

## 同 NUMA 跨端口 Gather

`tools/profile_pool_inference.py`默认保持端口内Gather，加`--shared-port-gather`才启用共享：网络段仍为0.5MiB，
CPU任务为128 token，同一NUMA的端口借用已有DU workers，原端口保留DU状态和SQ/CQ。
省略开关即为端口内流水。启用共享只重编Pool/wrapper，不改NPU协议或算子。
共享文件、worker parking、预触、日志与验收见[共享Gather](../../docs/shared_gather_pool.md)。

本文主要维护旧 AICPU/带宽 benchmark 的构建、协议使用与 gather 双缓冲。
同一程序中新接入的 LISSend Remote DU 业务，请阅读
[Pool 实现](../../docs/remote_du_pool.md) 与 [共享协议](../../docs/remote_du_protocol.md)。
新路径使用静态 `[L,R,P,128,656]` 布局，支持 `--du-concurrency 1|2`，
目前固定 `--pipeline-mib 0`，DU 使用 flat 查表、MergePair locality=2 预取和持久化 sibling 并行。
实验算法及预热编译开关已移除；`--gather-cpus` 必填，sibling 默认主核+1，
`--du-sibling-cpus` 仅用于覆盖绑核列表。只需重编并重启 Pool，无需重编客户端。
收益记录、当前命令和测试见 [DU 生产基线](../../docs/remote_du_merge_sibling.md)。
可选 `--du-overlap-csv FILE --du-classify-timing` 仅恢复组间时间线和 Classify 两点计时，
结束后统一落盘；解析与真实 Pool perf 见 [最小打点](../../docs/remote_du_overlap.md)。
下述旧 benchmark 的 pipeline、布局和 CQE 策略不适用于新 DU。

默认性能模式不扫描校验 TopK；添加 `--du-validate-topk` 恢复接收端逐元素校验：
v5 检查范围、严格递增及去重，v4 Store 路径检查已绑定长度范围。
这与旧 TopK echo 穿刺的 `--no-topk-validate` 无关，后者不控制 DU 的检查。
关闭校验要求输入本身正确，不支持用越界或未排序数据测试性能。
request/row 绑定、generation/plan、busy/APPLIED 和 buffer 复用约束不受该开关影响。
使用 `urma_pool_server` 时把此开关放在 `--` 后，透传给各 DU 服务。
连接日志 `REMOTE_DU_CONFIG validate_topk=off|on`（同一行尾部）可确认是否启用。
只需重编并重启 `urma_mock_pool`，无需修改线协议或重新编译 NPU 算子。

v5 selection路径默认启用下一组对象预取，日志显示 `prefetch_next=on`；
用 `--no-du-prefetch-next` 可关闭作性能对照（wrapper同样放在 `--` 后）。
当前组最后一个payload层的最终回包CQE之后，才进入POST_REPLY：poll预取下一有效组的
Plan/Transfer/rowPlans，worker按相同row预取下一组State的数组描述字段和计数器。
DU的索引commit也在该阶段；GATHER_ONLY不做commit，但有前瞻目标时仍发布worker任务，
包括零payload。共享plan的metadata快照同样后移至CQE后，后续层须等快照就绪。
初始化时计算组间顺序，跳过无远端消费者的full层，末组回绕到首个有效组。
这是固定batch/row顺序下的只读提示；实际请求仍按新命令寻址，row变化不改变正确性。
默认不扫描token→slot/owners/merge数组，不预热KV，不提前改状态，也不新增线程唤醒；
显式启用`--du-index-memory normal|l3`时，该阶段还会复制下一组索引到固定工作区。
worker必须完成本阶段全部工作才发布Done，之后直接继续扫描任务；不再在gather Done后
隐式预加载。该隔离仅针对本命令，不能消除其它context/进程争抢带宽。
State内嵌32KiB merge工作区，预取显式覆盖其前后的描述字段，不能仅预取对象首地址。
本地CPU测试只验证生产状态机和回包字节；缓存收益需在真实Pool对照queue/classify/total时延。

### DU_AND_GATHER / GATHER_ONLY固定MiB流水（默认启用）

`--du-pipeline-mib 0/0.5/1..64`默认`0.5`（MiB），两种GET共用：
将整组miss对应的连续payload按完整656B token切段，每段再按token数量均分给已有的
全部DU worker。跨请求边界只定位一次offset并顺序推进；大请求也可由多个worker搬运，
不增加线程、不改record/payload ordinal、不增加bounce copy。

DU_AND_GATHER的ClassifyUnion/AllocateMissSlots仍由每请求原worker完成，全部Prepare结束
后才进入上述流水；本项不掩盖前面的DU计算。records与payload由相同互斥token区间生成，
包括旧victim token；State的misses/owners在这段时间只读，直到最终CQE后的原Commit。
routes由原请求owner在首段打包一次，不按payload段重复、不增加一次dispatch；每个worker
发布首段进度前完成其routes，最终metadata发布仍等待所有worker完整结束。
GATHER_ONLY则继续只读冻结的records/routes，不重新执行DU或索引更新。

0.5MiB向下取整为799个token、524,144B；尾段可以更小。每个worker每次推进一个段的
子区间后返回任务扫描，可交替处理另一个context；worker之间没有逐段barrier。
poll以release/acquire确认该段全部子区间完成后，按顺序立即提交非SIGNALED WRITE，
与后续Gather重叠。仍使用原完整注册reply源区，已发布的区间不再改写。
全部worker退出本轮Gather之后才发送metadata和最终有序completion，只有最终CQE用于
回收源区；NPU仍只等原有的一个completion，不按段提前计算。

设M为整组实际IO token数、T为粒度对应的完整token数，则M>0时payload WQE数为
`ceil(M/T)`，总WQE数再加2（metadata/completion）；M=0时不启动Gather、只有后两项。
0.5MiB、G16极限131072 token时为165段，双context加尾部仍小于当前512的SQ深度。
不开放小于0.5MiB的CLI粒度。

`--du-pipeline-mib 0`关闭新流水，两种GET都回退原按请求Gather job和1/2段策略；
非零时优先使用固定MiB，不再叠加`--du-reply-segments`。旧`--pipeline-mib`仍须为0。

wrapper的`--`后添加`--du-pipeline-mib 0.5`；使用`tools/profile_pool_inference.py`时直接
传同名选项，默认已是0.5。日志核对`du_pipeline_mib=0.5 pipeline_ops=DU_AND_GATHER,GATHER_ONLY`
以及`gather_chunk_tokens=799 gather_tasks=token_balanced`。`write_wqes`包含全部段，payload总字节不变。
SPE的GATHER ROI为该worker在一个段中实际处理的请求子区间，`io_count`为子区间token数，
不再把它当成整个请求的IO；同generation/layer/row的多个ROI是正常现象。
slow-IO的Gather窗口覆盖所有参与worker，包含段间扫描其它context的间隔；
`last_request/last_row`定位最晚结束worker最后处理的子区间，不再代表一个独占请求job。

重新编译`bash test/urma_mock_pool/build.sh`并重启Pool即可；不改wire、OPP、extension、
框架或FX参数。Host生产路径回归覆盖1/7/32 worker、跨请求段、尾段、空请求、零IO、
DU records/routes/victim逐项oracle、双context、延迟完成及真实Store的BS32缩批/重排；
真实URMA可见性与性能收益待服务器验证。

### DU按miss数量分段回包（原路径）

`--du-reply-segments 1|2` 默认1，适用于`--du-pipeline-mib 0`的两种GET，
保留原整组gather后提交一条回包链。
设置2时，Prepare后已知整条命令的union miss总数M，按完整656B token拆为
`[0, ceil(M/2))`及`[ceil(M/2), M)`，不是配置buffer数量或固定MiB大小。
worker完成对应连续区间后release发布进度，唯一poll线程acquire检查所有参与请求，
按前半、后半顺序分别提交非SIGNALED payload WRITE；不等待中间CQE。
两段不要求对齐请求边界，零miss请求不阻挡其它请求的payload就绪。
全部worker完成records/routes及gather后，发送metadata与最终有序SIGNALED completion。
DU_AND_GATHER及GATHER_ONLY均支持，NPU仍只观察原来的一个generation completion。

| 模式 | payload WRITE数 | metadata/completion WRITE数 | 总WQE数 |
| --- | --- | --- | --- |
| 1段，M>0 | 1 | 2 | 3 |
| 2段，M>=2 | 2 | 2 | 4 |
| 2段，M=1 | 1 | 2 | 3 |
| 任意段数，M=0 | 0 | 2 | 2 |

源区仍为每context现有的完整注册reply buffer，不增加双缓冲或改变wire ABI；
已发送区间不能改写，整个源区直到最终CQE才能复用。正常停止时收尾已发送部分payload的
命令并等待最终CQE；post失败、错误CQE或无法确认drain时终止进程，不释放后重连。
这是新DU路径选项，`--pipeline-mib`仍必须为0（旧benchmark双缓冲不能用于DU）。

在现有启动命令上添加 `--du-pipeline-mib 0 --du-reply-segments 2`；wrapper同样放在 `--` 后。
日志核对 `reply_segments=2`，开启overlap CSV后`write_wqes`包含全部段。
只需重新编译并重启Pool，客户端/OPP/hcomm均无需重编；真实URMA顺序、跨轮可见性和
时延收益仍须服务器验证，本地Host回调测试不等于设备验证。

## 1. 用途和数据布局

该程序是只依赖公开 UMDK 头文件和 `liburma.so` 的 Host 侧测试内存池。它创建
RM Jetty，注册远端 KV backing segment，并轮询命令环。数据面只使用普通单边
READ/WRITE，不发送 Send/Recv WQE。

每个 block 的布局如下：

```text
[ CKV：128 token × 1024B ][ KPE：128 token × 128B ]
```

内存池可以执行三类基础路径：

- NPU/AICPU 对远端 block 发起 READ；
- Pool 将选定 block 或 token 主动 WRITE 到 NPU HBM staging；
- Pool 在 Host 上用 libc、NEON 或 SVE2 聚合 token，再用大 WQE 写入 HBM。

命令页会通过 `mlock` 保持驻留。Linux 没有可移植接口保证某个分配永久驻留在
LLC，因此不能把该测试理解为 LLC 锁定测试。

## 2. 构建

推荐直接使用公开 UMDK 源码：

```bash
git clone https://atomgit.com/openeuler/umdk.git
cd vLLM-ascend-DSA/test/urma_mock_pool
UMDK_SOURCE_DIR=/absolute/path/to/umdk ./build_umdk.sh
```

`build_umdk.sh` 只配置和构建 `umdk/src/urma`，不会安装系统文件或使用
`nids_*` 组件。也可以安装 `umdk-urma-devel` 后直接执行：

```bash
./build.sh
```

非标准安装路径使用：

```bash
URMA_INCLUDE_DIR=/opt/umdk/include \
URMA_LIBRARY_DIR=/opt/umdk/lib64 \
./build.sh
```

`liburma.so` 仍然需要匹配的 UB/URMA 内核驱动和 A5 设备，不能在纯软件环境中
模拟。运行前应使用 UMDK 自带的 `urma_admin` 确认设备可见，并确认动态链接器
可以找到 provider 动态库。

## 3. 最小启动

默认 1024 个 block，约占 144MiB：

```bash
./urma_mock_pool --jetty-count 1 --hold-seconds 300
```

推荐显式选择设备：

```bash
./urma_mock_pool \
  --device <urma-device-name> \
  --eid-index 0 \
  --host-nic <host-interface> \
  --blocks 1024 --jetty-count 1 \
  --control-port 18515 --poll-threads 1 --poll-cpus 8 \
  --hold-seconds 300
```

关键参数：

- `--device`：URMA 设备名；
- `--eid-index`：设备上的 EID 序号；
- `--host-nic`：Linux 网络接口名，不是 URMA 设备名；
- `--jetty-count`：协议可创建 1～4 个独立 Host Jetty，客户端 `RAW_LANES` 必须一致；
  当前硬件测试固定为 `1`，暂不使用 4 Jetty；
- `--control-port`：普通 Host TCP 控制端口，只用于资源交换；
- `--poll-threads/--poll-cpus`：命令环轮询线程及绑核；
- `--blocks`：远端 block 数量；
- `--hold-seconds`：进程保持时间。

指定 `--host-nic` 时，程序调用公开的 `urma_get_eid_by_ip()` 验证该网卡地址确实
属于所选 URMA context。省略该参数时，由 `--device` 和 `--eid-index` 决定 UB
endpoint。这个参数不会选择 TCP 控制接口，也不参与单边数据路径。

## 4. 建链和完成语义

控制连接先发布 Host Jetty、内存池 segment 和 token，然后 NPU 返回本地 Jetty
描述符及导出的 HBM staging segment。Pool 导入反向资源后打印：

```text
HOST_PUSH_READY
```

TCP 随即关闭；命令通知、KV 传输和 completion 都使用单边 UB 操作。该控制连接
不是 RaSocket，也不传输 KV payload。AICPU 的 `dram_block_table` 只保存
`pool_gva + offset`。

控制监听 socket 在 Pool 生命周期内保持打开，支持 NPU 客户端断链后串行重建。
新客户端到达时，Pool 先停止旧 command poller，撤销旧 NPU Jetty/segment 导入并
清空 command ring，再导入新客户端资源并重启 poller。日志中的
`HOST_PUSH_READY ... session=N reconnect=1` 表示第 N 次建链已经可用。当前只允许
一个 active session，不支持多个 NPU 客户端并发共享同一套 command/bounce buffer。
因此连续矩阵不必为每个 case 重启 Pool，但 NPU 侧每个进程仍必须正常调用
disconnect；异常退出后也会在下一个客户端连接时替换旧资源。

旧 benchmark 路径的普通数据 WQE 默认不请求 CQE；每条 lane/链的末尾 WQE，以及最终 completion
WRITE，才设置 `complete_enable`。最终 completion 把 generation 写入 NPU HBM。
新 Remote DU 路径当前仍逐 WRITE 请求并等待 CQE，见共享协议。

## 5. 数据模式

- `--pool-pattern bytes`：默认模式，内容为 `byte_offset % 251`，供
  `urma_remote_demo.py` 和 `urma_remote_perf.py` 校验；
- `--pool-pattern bf16`：生成有限且随维度变化的 BF16 数据，供融合 SFA 测试。

融合 SFA 的启动示例：

```bash
./urma_mock_pool \
  --device <urma-device-name> --blocks 4096 --jetty-count 1 \
  --control-port 19090 --pool-pattern bf16 --hold-seconds 600
```

## 6. 最小端到端散拷测试

终端一启动内存池：

```bash
cd test/urma_mock_pool
./build.sh
./urma_mock_pool \
  --device <urma-device-name> --blocks 2 \
  --control-port 19090 --pool-pattern bytes --hold-seconds 300
```

终端二设置匹配的 Hcomm，并运行最小用例：

```bash
export CANN_ROOT=/usr/local/Ascend/cann-9.1.T560
export HCOMM_HOME_PATH="${CANN_ROOT}/aarch64-linux"
export HCOMM_KVCACHE_SCATTER_COPY_JSON=\
"${CANN_ROOT}/opp/built-in/op_impl/aicpu/config/ccl_kernel.json"
python test/urma_remote_demo.py
```

运行前修改脚本顶部的 `DEVICE`、`DEVICE_EID`、`DEVICE_PHY_ID`、`POOL_IP`、
`CONTROL_PORT`、`RAW_LANES`、`HOST_PUSH_PERCENT`、`HOST_TOKEN_GATHER` 和
`SCATTER_AFTER_GATHER`。成功时打印：

```text
URMA_REMOTE_SCATTER_COPY_OK
```

建议按以下顺序定位问题：

1. 先用 `RAW_LANES=1`、`HOST_PUSH_PERCENT=100`；
2. 再启用 `HOST_TOKEN_GATHER=True`；
3. 最后启用 local AIV 或 fused SFA；
4. 确认 Host `libhcomm.so`、device `libccl_kernel.so` 和
   `ccl_kernel.json` 来自同一次构建。

## 7. 散拷性能测试

为了减少反复访问少量 cache-hot 地址，性能测试建议使用 4096 个 block，并在远端
bank 间轮转：

```bash
./urma_mock_pool \
  --device <urma-device-name> --blocks 4096 --jetty-count 1 \
  --control-port 19090 --pool-pattern bytes --hold-seconds 600
python test/urma_remote_perf.py
```

脚本覆盖 BS `1/2/4/8/16/32/64`，以及每 batch `100/200/300/400` token。
源 token、目标 slot 和 block table 在计时前生成；内存池容量允许时，每次调用
轮转到不相交的远端 bank。

`URMA_IO_BYTES` 支持：

- `1152`：一个逻辑 IO 拆成 1024B CKV 和 128B KPE；
- `576`：FP8 flat IO；
- `656`：C8 packed IO。

576/656B 当前要求 `HOST_TOKEN_GATHER=True`。它们已支持 gather 和 local scatter
原型，但现有 BF16 remote SFA 不能作为 C8 CopySFA 使用。

## 9. Host gather 和 pipeline

本节仅适用于旧 benchmark；新 Remote DU 尚未接入该 gather/WRITE 双缓冲。

SVE2 示例：

```bash
ENABLE_SVE2=1 ./build.sh
./urma_mock_pool \
  --device <urma-device-name> --blocks 4096 --jetty-count 1 \
  --control-port 19090 --poll-threads 1 --poll-cpus 8 \
  --gather-threads 4 --gather-cpus 9,10,11,12 \
  --gather-kernel sve2 --pipeline-mib 2 --hold-seconds 600
```

`--pipeline-mib 0.5/1/2/4/8/.../64` 指定双缓冲每半边的聚合粒度；`0` 或
`--no-pipeline` 是非 pipeline 基线。选择 pipeline 时应比较端到端有效带宽，不能
只比较 `wire_GBps`，因为较小 WQE 会用链路效率换取 gather/WRITE 重叠。

绑核时应让 `--gather-cpus` 位于同一 NUMA node，并为 `--poll-cpus` 单独预留同一
node 的 CPU。程序会打印 `cpu:node` 和绑核失败，不会静默忽略错误。绑核不会执行
`mbind`，也不会改变注册内存的 NUMA 位置。

## 10. 限制每个 WQE 的子 IO 数

`URMA_MAX_SUBIOS_PER_WQE` 限制一个数据 WQE 可聚合的物理子 IO 数。1152B 逻辑
IO 计为两个子 IO，576/656B 计为一个。`0` 保留最大聚合率基线：

```bash
URMA_MAX_SUBIOS_PER_WQE=0 URMA_FIXED_WQE_BYTES=0 \
  python test/urma_remote_perf.py
```

固定 8KiB 存储 IO 模型：

```bash
URMA_IO_BYTES=576 URMA_SCATTER_AFTER_GATHER=0 \
URMA_MAX_SUBIOS_PER_WQE=1 URMA_FIXED_WQE_BYTES=8192 \
python test/urma_remote_perf.py

URMA_IO_BYTES=576 URMA_SCATTER_AFTER_GATHER=0 \
URMA_MAX_SUBIOS_PER_WQE=3 URMA_FIXED_WQE_BYTES=8192 \
python test/urma_remote_perf.py

URMA_IO_BYTES=576 URMA_SCATTER_AFTER_GATHER=0 \
URMA_MAX_SUBIOS_PER_WQE=4 URMA_FIXED_WQE_BYTES=8192 \
python test/urma_remote_perf.py
```

聚合率实验必须使用 `--pipeline-mib 0`。非零 pipeline 与 capped aggregation/
fixed WQE 会被拒绝，避免 pipeline 改变实际聚合率。Pool 分别统计逻辑 payload、
物理 wire bytes、整数 `subio_IOPS`、`data_wqes`、`wqe_IOPS` 和实际每 WQE 子 IO
数。bounded WQE chain 只为每条链的末尾请求 CQE。

## 可选L3固定工作区

真实DU服务支持`--topk-memory default|normal|l3`和`--du-index-memory default|normal|l3`。
前者替换固定command接收区，后者使用按worker LLC分配的固定双槽索引快照；默认路径不变，
不锁KV backing/reply，不修改设备协议或DU算法。wrapper使用时放在`--`之后。
需要`--pipeline-mib 0`，TopK L3需要poll绑核，索引L3需要worker绑核；auto分配可复用。
分配失败不回退，先单端口验证。容量、计时、编译和A/B步骤见
[L3固定工作区](../../docs/l3_probes.md)。

## 步间休眠（可选TCP控制）

框架 `remote-shared.json` 顶层增加 `"worker_parking": true`（默认 `false`）；
原有 Store、DU endpoint、NUMA和绑核配置不变，不需要新增端口或Pool命令行参数。
此选项针对整网 remote shared 路径；独立算子脚本不发送通知，保持原来的忙轮询。

时序为：Host准备输入 → `_model_forward()`提交NPU工作并返回 → 图外发送 `STEP_BEGIN`。
每个rank复用自己的DU建链TCP，发送64B控制帧：32B header和32B步号/各网络组最终generation。
不等ACK、不做设备同步或D2H；extension释放GIL并启用TCP_NODELAY。
发送仍是带超时的socket写入，不保证Host绝对零阻塞。poll每256轮检查控制面，始终忙轮询。

建链后先允许休眠；本步通知唤醒主worker和merge helper，步内继续忙轮询。
本步所有网络组末条命令完成最终CQE、索引commit和POST_REPLY预取、全部context空闲后，
两类线程一起进入条件变量等待。不在每层或每次phase之间睡眠。
真实命令先到也能唤醒，避免eager/launch blocking等待设备时形成死锁。
通知迟到时可以在整步完成后立即休眠；过期/重复通知忽略，缩批后不等待不再下发的G1。
休眠不代表NPU已消费，不替代APPLIED/REFRESH/DRAIN，也不释放任何注册区或plan。

部署需要同时更新Pool、Torch extension和框架Python；无需因本功能重编C8 OPP或hcomm：

```bash
# 算子仓：真实URMA SDK环境
bash test/urma_mock_pool/build.sh
# 使用原有CANN环境与安装路径，更新原有inplace extension
cd torch_extension
ENABLE_AICPU_KERNEL=0 MAX_JOBS=16 python3 setup.py build_ext --inplace
```

旧Pool不认识STEP_BEGIN，更新完成前不要启用。出现
`REMOTE_DU_WORKER_PARKING enabled=1 transport=tcp poll=busy` 表示Pool已接收通知。
用 `ps -L -p <DU子进程PID> -o tid,stat,pcpu,comm` 观察步间线程等待；CPU累计占比不会即时归零。
关闭选项并重启推理连接即可回退。服务器验收应同时比较Host准备时间、首层等待和整步时延，
不能仅凭CPU利用率降低判定性能收益。

本地已有真实CPU Session/Pump回归覆盖主/辅线程休眠、双组/缩批、迟到通知、最终CQE门禁；
Store测试用真实socket验证分帧、无ACK及后续DRAIN。它们不替代真实URMA/NPU端到端测试。

## 11. 常见故障

- `cannot connect to raw urma pool control port`：确认 Pool 已监听、IP/端口正确，
  且不是把 URMA 设备名当作 TCP IP；
- `invalid lane descriptors`：Pool 与客户端的 lane/jetty 数或协议版本不一致；
- `raw UB reverse resource exchange failed`：检查 NPU HBM segment 导出、CTP/EXP
  模式以及 Host/NPU Hcomm 版本；
- 建链后卡住：先观察 `HOST_PUSH_READY`、`HOST_PUSH_COMMAND_SEEN` 和 completion
  target 日志，再区分命令未到达、数据 CQE 未返回或 completion WRITE 未完成；
- `ScatterIoFromStaging`/C8 算子找不到：清理旧 OPP 后使用匹配源码重新构建安装，
  并检查 `ASCEND_CUSTOM_OPP_PATH`。

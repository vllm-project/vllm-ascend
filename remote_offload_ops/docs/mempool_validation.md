# 共享 Store 与 Pool DU 的 Host 验证

这是 `mempool-detail.md` P1 的功能验证入口，不是完整框架上线说明。
当前实际边界与未完成项见 [`mempool-issues.md`](../mempool-issues.md)。
命令在算子仓根目录执行；替换尖括号内的设备、地址及 EID。

## 1. 纯 Host 回归

不需要 CANN、NPU 或 liburma：

```bash
bash test/urma_mock_pool/build_store.sh
python3 -m unittest discover -s test -p test_remote_du_replay.py
```

前者构建 wrapper 和两个正式 Host 测试到 `tmp/mempool-build/`，分别验证双端口 Store、
真实页数据与两个生产 DU Session。DU 测试的网络回包使用 Host callback，**不验证 URMA DMA**。
预期输出 `REMOTE_STORE_TEST_OK`、`REMOTE_STORE_DU_OK`；旧回归共16项。

## 2. 服务端编译与启动

在安装 UMDK 的内存池机器构建：

```bash
bash test/urma_mock_pool/build.sh
```

先测单个 DU 端口，backing 路径每次选择一个不存在的新文件：

```bash
tmp/mempool-build/urma_pool_server \
  --backing /dev/shm/kv-poc-run01 --store-bytes 536870912 \
  --payload-layers 1 --requests 8 --source-capacity 16384 \
  --store-ports 19080 --du-ports 19090 \
  --pool-binary "$PWD/test/urma_mock_pool/urma_mock_pool" -- \
  --device <URMA设备名> --eid-index <池端EID序号> \
  --jetty-count 1 --blocks 8 --poll-cpus 2 \
  --gather-threads 1 --gather-cpus 4 --du-sibling-cpus 6 \
  --du-workers 1 --du-concurrency 1 --pipeline-mib 0
```

`--blocks` 是旧 URMA 注册区参数，不是新 Store 页容量。实际 payload 容量由 `--store-bytes` 决定。
CPU编号必须位于当前 cpuset。wrapper退出先停止子服务，再退出控制面；backing不自动删除。
确认所有进程退出后，用户可自行删除该明确文件或为下一轮换一个新名称。

## 3. NPU侧编译与无池算子回归

本轮 shared wire/runtime/LISSend 必须一起重编。没有修改 hcomm，**无需为本轮重编 hcomm**。

`ENABLE_AICPU_KERNEL` 默认 `0`：普通 OPP 不构建旧 AICPU KSC，Torch extension
不编译 Hcomm launcher、不引用 `hcomm/hcomm_res.h`、不链接 `libhcomm`，同时不注册
对应的旧 AICPU/Hcomm 接口及依赖 Hcomm 连接的 Graph Scatter/remote attention wrapper。
源码全部保留。Store、CPU DU、AIV URMA、LISSend、CopySFA、C8 KSC/SFA 和显式
staging/completion 的 ready AIV 接口仍保留。AIV 建链仍需要 CANN/HCCP/HCCL，
不是脱离 CANN 的构建；此开关也不影响框架其他模块的依赖。

```bash
SOC_VERSION=ascend950 BUILD_JOBS=32 ENABLE_C8_MTP_OPS=1 ENABLE_LOCAL_AIV=1 \
  bash build_and_install.sh

python test/test_copy_sfa_mtp_c8.py \
  --device npu:6 --bs 1 --misses 400 --layers 1 --warmup 0 --iterations 1
```

CopySFA单测使用预置回包，无需启动 Pool。它不验证 shared Store 或网络协议。

只重编 Torch extension（OPP 已安装且版本匹配）：

```bash
cd torch_extension
ENABLE_AICPU_KERNEL=0 MAX_JOBS=32 python3 setup.py build_ext --inplace --force
python3 -c 'from kvcache_scatter_copy_custom_ops import custom_ops_lib as m; print(m.__file__, "aicpu_enabled=", m.aicpu_enabled)'
```

后续恢复旧 AICPU 路径，在仓库根目录显式开启：

```bash
ENABLE_AICPU_KERNEL=1 HCOMM_HOME_PATH=<匹配修改版Hcomm的aarch64-linux目录> \
  SOC_VERSION=ascend950 BUILD_JOBS=32 bash build_and_install.sh
```

开启时仍需自行部署匹配的 Hcomm Host/device 库；本脚本不会编译外部 `hcomm-a5`。
切换开关需重新编译 extension，并重启 Python；仅改变运行时环境变量无效。
完整构建会清理旧 extension 产物；直接用 `setup.py` 切换时保留 `--force`，避免复用旧对象。
直接运行普通 OPP 的 `csrc/build.sh` 时，对应 CMake 开关为
`-DENABLE_AICPU_KERNEL=ON/OFF`，默认 OFF；C8 专用构建不包含旧 AICPU kernel。

## 5. 多服务连接检查点

wrapper可改为 `--store-ports 19080 --du-ports 19090,19091`，两个客户端共用Store端口。
在两个独立NPU进程中分别运行上面命令，第二个进程使用另一张NPU和端口19091。
两个进程应看到相同 Store ID、不同独立 DU 连接；停止一个客户端不应终止另一个服务。
也可额外开放19081：多个Store控制端口等价，不要求与DU端口一一配对。

### 多DU端口自动分配CPU

`urma_pool_server --cpu-affinity auto` 在创建Store或启动子进程前，读取Linux当前允许的
CPU集合与sysfs的SMT/NUMA拓扑，为各DU端口分配互不重叠的worker物理核；poll优先独占，
核数不足时只与本服务worker0共用逻辑CPU。用户只指定数量，
无需填写 `--poll-cpus`、`--gather-cpus` 或 `--du-sibling-cpus`。

本次poll共核回退需要同时重编wrapper与Pool子服务；无需重编OPP、Torch extension或hcomm：

```bash
bash test/urma_mock_pool/build_store.sh
bash test/urma_mock_pool/build.sh

# 先查看本机规划；不创建backing、不监听端口、不启动子进程，不要求URMA设备就绪。
tmp/mempool-build/urma_pool_server \
  --cpu-affinity auto --dry-run \
  --du-ports 19090,19091 \
  --pool-binary "$PWD/test/urma_mock_pool/urma_mock_pool" -- \
  --du-workers 32 --du-concurrency 2 --poll-threads 1
```

正式运行在现有有效wrapper命令的 `--` **之前**加入 `--cpu-affinity auto`；保留原有
backing/Store容量/端口/URMA设备及EID参数，并移除 `--dry-run`。
`--`之后使用上面的线程数量参数，删除手工CPU列表；`--gather-threads`可省略，wrapper
自动设成worker数，若显式提供则必须与 `--du-workers`相同。

分配规则：

- 每个端口 `--du-workers 32` 表示32个主worker及32个merge helper。每对使用同一物理核
  的两个不同SMT线程；两端口共64个DU物理核、128个DU线程。
- 每个端口优先额外保留一个poll物理核，其其它SMT线程不再分配给worker或另一个端口。
  两端口各32 worker在66个可用物理核时可全部独占poll；只有64个可用SMT对时仍可启动，
  两个poll分别与本服务worker0共用逻辑CPU。部分余量时尽量保留独占poll。
  不减少worker、不合并线程、不修改DU/gather/分段发送算法；普通调度下共核会增加推进延迟，
  严重时仍可能触发超时，不能与可能饿死其他线程的实时忙等调度混用。
- 当前生产DU强制单SQ/CQ poll owner，因此 `--poll-threads`只能为1（默认1），是**每端口**
  的数量。auto对大于1明确报错，避免已有Pool忽略多余poll数量却给出虚假的分配结果。
- 排除逻辑CPU0/1所在的整个物理核，即使它们的SMT兄弟编号很大也不分配。
- 尽量完整放在一个NUMA节点，优先适合整个DU的较小剩余节点；worker能单节点容纳时不因
  poll缺核拆散worker。poll可使用其它节点剩余核，跨NUMA会打印 `MEMPOOL_CPU_WARNING`。
  只有worker所需SMT对不足才因核数拒绝启动；poll共核回退另打印警告。
- 仅在当前进程允许的CPU集合中选核，不突破taskset/cgroup cpuset约束。与现有生产绑核函数
  一样，CPU编号受 `CPU_SETSIZE` 限制。auto仅支持Linux；手工模式跨平台行为保持原样。

日志 `MEMPOOL_CPU_PLAN` 列出每端口的NUMA、primary/siblings/poll CPU列表、cross_numa和
poll_shared标记（0独占、1共用worker0逻辑CPU）；
`REPRODUCE_COMMAND` 打印注入这些列表后的完整子进程命令。客户端建链创建实际worker后，
现有 `CPU_PLACEMENT` 会读回并打印线程亲和性，不能仅把规划日志当作实际绑核验证。

未指定 `--cpu-affinity` 或指定 `manual` 时保持原有手工行为：相同pool参数会传给所有端口，
**不会自动拆分CPU列表**。auto下显式CPU列表会报错，不静默覆盖。auto需要显式给出
`--du-workers`，并满足 `workers <= 16 * concurrency`，不能依赖建链后按客户端BS推断。

手工共核时，Pool子服务须显式加 `--du-poll-shared-core`，且poll CPU必须等于某个主worker
CPU；默认仍拒绝重叠，主worker之间也仍拒绝共用物理核。auto回退时自动添加此参数。
本次只改变启动绑核分配与校验，不修改算法，不设置整进程cpuset、不迁移共享Store物理页，
也不改变main/control线程、IRQ或其它进程的调度。相同NUMA内的LLC/内存带宽及共享URMA
设备仍可能竞争；跨NUMA访问需结合Store初始化/PUT的实际内存放置检查，不能宣称完全隔离。
不同wrapper实例不会相互协商CPU；需要通过外部cpuset隔离后再分别使用auto。

### Store内存跨NUMA交错，CPU核绑定保持独立

`tools/profile_pool_inference.py`默认给A/B两组传入`--store-numa-nodes 0,1,2,3`，
仅将Store tmpfs backing按`MPOL_INTERLEAVE`分散到四个节点。CPU仍按各组原来的
`--numa-node`/taskset划分，worker/poll数量、UB设备、EID和端口不变，不增加Store实例。

在原来的启动命令中可覆盖为：

```bash
# 只使用内存较充裕的两个节点；A/B两组均使用同一列表。
--store-numa-nodes 1,3

# 回退原行为：A/B各自按--numa-node/--pool-b-numa-node绑定Store内存。
--store-numa-nodes local
```

直接启动`urma_pool_server`也支持该参数，但wrapper独立使用时默认`local`，不改变旧命令。
wrapper通过`REMOTE_OFFLOAD_STORE_NUMA_NODES`将同一规范化策略传给子服务和Store reader；
后端在首次预触及长期MR注册前对共享tmpfs映射设置策略。线程私有内存继续沿用原策略，
Get/Put热路径没有新增NUMA系统调用。不能只在外面加`numactl --interleave`而保留旧内部
单节点backing绑定，否则内部策略会覆盖预期。新策略只用于新建backing，不迁移在用页。

启动打印`MEMPOOL_STORE_NUMA_PLAN policy=interleave nodes=...`以及各映射的
`MEMPOOL_STORE_NUMA_MAPPING`。真实启动检查节点online及`Mems_allowed_list`；节点不存在、
容器不允许或`mbind`失败时明确退出，不静默改为其它节点。`--dry-run`只打印规划，不验证
实际内核NUMA策略。可在真实Pool进程的`/proc/PID/numa_maps`中找到对应backing，检查
`interleave:0-3`及`N0=... N1=... N2=... N3=...`；也可用`numastat -p PID`辅助核对。

这是近似均分而不是空闲量加权：两组各128GiB仅Store就约需每节点64GiB，必须另外给
框架/共享区/系统留空间。交错分配不增加`/dev/shm`或cgroup限额，不减少MR总量，也不解决
`Store backing exhausted`的逻辑页配额。旧backing退出后仍保留，不自动清理。

部署需重新编译Pool及wrapper；`build_store.sh`只构建wrapper/Host回归，不替代Pool主程序
的重编。不修改框架Python、OPP、Torch extension、hcomm或wire。当前开发机非Linux、无NPU，
Host回归/CLI检查不能替代Linux实际页分布、URMA注册、FX隐藏地址及整网可见性验证。

### 每NUMA节点独立Store/backing，并与NPU的PUT请求匹配

`urma_pool_server --numa-node N`是一实例一节点模式；例如分别启动node0和node1两个
wrapper，分别服务NPU0/1与NPU2/3。对应关系必须按实机拓扑及EID连通性确认，不按卡号
自动推测。每个实例有独立Store ID、请求目录、backing和端口，不共享同一个文件。

该选项隐含`--cpu-affinity auto`：仅从当前taskset/cpuset与指定NUMA节点的交集中给
所有DU端口分配worker/helper/poll。资源不足直接报错，不跨节点借核；poll仍可在本node
核数不足时共享worker0。显式`manual`或手工CPU列表不与本模式混用。未传该选项时旧行为不变。

创建Store和RPC线程前限制wrapper CPU集合，并设置单节点`MPOL_BIND`线程内存策略；
后续RPC线程、DU子进程继承策略。新backing用`mbind`设置共享内存策略，PUT第一次写入
时才分配物理页，不在启动时触页全部容量。此模式仅接受tmpfs（例如`/dev/shm`），不接受
普通磁盘文件的MAP_SHARED，也不迁移旧文件/旧页。不需要预留hugetlb大页。
绑定失败不降级继续跑；容器必须允许NUMA syscalls和对应cpuset.mems。
严格单节点分配需要该node有足够可用内存；tmpfs配额不足可能写入失败，不能只看全机总空闲。

构建wrapper及Host回归：`bash test/urma_mock_pool/build_store.sh`，产物默认
`tmp/mempool-build/urma_pool_server`。也可沿用完整`build.sh`；本次NUMA能力仅需重编wrapper，
DU算法、URMA协议、OPP、extension和hcomm不变。框架需同时更新按物理卡选择Store的Python。

以下两条在不同终端执行；容量/层数沿用模型的真实参数。先在`--`之前加`--dry-run`
检查CPU规划，再正式启动。backing用每轮不存在的新路径，端口不可重叠。

```bash
./tmp/mempool-build/urma_pool_server \
  --numa-node 0 --backing /dev/shm/kv-node0-run01 \
  --store-bytes "$STORE_BYTES_PER_NODE" --payload-layers "$PAYLOAD_LAYERS" \
  --requests "$REQUESTS_PER_NODE" --source-capacity "$SOURCE_CAPACITY" \
  --store-ports 19080 --du-ports 19090,19091 \
  --pool-binary "$POOL_BINARY" \
  --du-devices "$NODE0_URMA_DEVICES" --du-eid-indices "$NODE0_EID_INDICES" \
  -- --du-workers 16 --du-concurrency 1 --jetty-count 1

./tmp/mempool-build/urma_pool_server \
  --numa-node 1 --backing /dev/shm/kv-node1-run01 \
  --store-bytes "$STORE_BYTES_PER_NODE" --payload-layers "$PAYLOAD_LAYERS" \
  --requests "$REQUESTS_PER_NODE" --source-capacity "$SOURCE_CAPACITY" \
  --store-ports 19081 --du-ports 19092,19093 \
  --pool-binary "$POOL_BINARY" \
  --du-devices "$NODE1_URMA_DEVICES" --du-eid-indices "$NODE1_EID_INDICES" \
  -- --du-workers 16 --du-concurrency 1 --jetty-count 1
```

`POOL_BINARY`取`urma_mock_pool`绝对路径，Host设备/index列表必须来自已验证的EID探测，
与各NPU条目的`pool_eid`匹配；不是NUMA编号。每实例两端口×16worker需要32个允许的SMT
物理核对（另尽量留poll核），不足时降低worker数。requests/backing按本实例承接的全部
DP请求和payload层估算，而非单卡；不在两个独立Store间共享同一request handle。

框架JSON保留全局`store_endpoint`作默认值，在原`devices`条目中增加可选
`store_endpoint`覆盖：

| 物理NPU | Store endpoint | DU endpoint | 目标NUMA |
| --- | --- | --- | --- |
| 0 | 主机IP:19080 | 主机IP:19090 | 0 |
| 1 | 主机IP:19080 | 主机IP:19091 | 0 |
| 2 | 主机IP:19081 | 主机IP:19092 | 1 |
| 3 | 主机IP:19081 | 主机IP:19093 | 1 |

worker先由HCCP解析真实物理NPU，再选择有效Store endpoint；CREATE、所有层PUT、PUT_DONE、
CLOSE均使用这一客户端。DU连接仍携带该Store ID及其handle/version，服务端用自己的
Store endpoint核对实例ID；误配不会静默从另一个Store读取同号handle。
稳定row与请求handle的关联保持原样，不能按本轮batch顺序猜测DP归属。
双机时各自加载本机JSON，两机都可以有0～7号物理NPU及相同端口号，但EID和主机地址各自配置。

启动看`MEMPOOL_NUMA_PLAN`/`MEMPOOL_NUMA_BOUND`和`cross_numa=0`，真实PUT后检查
`numastat -p <wrapper或DU_PID>`、`/proc/<PID>/numa_maps`中对应backing的`N0/N1/...`。
dry-run不改变CPU/内存策略，也不验证syscall权限、tmpfs容量或真实落页；BOUND只证明设置
策略成功，不等于已分配所有页。此改动仍使用原TCP PUT，尚未实现共享backing直达D2H。
本地非Linux环境仅通过原生Host构建及Store/DU回归；Linux NUMA落页与NPU整网待实机验收。

验证范围：本机wrapper构建、现有Store/DU Host回归以及临时分配/参数检查通过；
Linux真实拓扑读取、双端口绑核读回和URMA性能需在服务器验证。

### 真实 KV backing 使用 THP：启用、precheck 与验收

在 wrapper 的 `--` **之前**添加 `--store-thp madvise`。默认 `default` 保持原行为；
`never` 对新映射设置 `MADV_NOHUGEPAGE`，用于重新启动后的对照，不保证拆掉旧文件的大页。
不要在同一个正在服务的 backing 上切换策略或迁移页；每次测试使用新的文件。

```bash
# 完整构建，更新Store wrapper和每个DU子服务；无需重编NPU算子/extension/hcomm。
bash test/urma_mock_pool/build.sh

# 在原wrapper命令中，--之前加入：
--store-thp madvise
```

作用范围是 **Store 写映射 + 每个 DU 的真实 KV 只读映射**，均指向同一个 tmpfs 文件。
wrapper 通过 `REMOTE_OFFLOAD_STORE_THP` 传给子进程，`REPRODUCE_COMMAND` 也带此环境变量。
单独启动 DU 时也可显式设置该变量，但写侧 Store 仍须启用同样策略；仅在读侧启用通常太晚。
配置不进入协议，不改变页面的128×656B逻辑布局、layer-first偏移或NUMA绑定。

`madvise` 模式从 `hpage_pmd_size` 读取本机 PMD 大小，对足够大的文件映射做VA对齐，再于
首次PUT之前设置 `MADV_HUGEPAGE`。不假设ARM服务器的PMD一定是2MiB。
使用私有PROT_NONE窗口预留地址，再只替换该窗口，不覆盖其它映射；不全池memset/触页。
新建或REFRESH时的DU只读映射也按相同规则建立；现有lease/静止点规则不变。

显式模式仅支持Linux tmpfs，系统调用失败明确报错；`advice=accepted` **不表示已经分配THP**，
最终仍由内核、tmpfs挂载策略、NUMA节点的连续空闲内存和cgroup限额决定。
当前不修改普通malloc索引工作区、L3设备映射、URMA command/reply/staging或NPU HBM。
旧mock transport区已有匿名内存THP提示，不能用它代替真实Store backing的检查。

#### 启动前检查（只读）

在真正运行Pool的主机/容器里执行，尤其确认文件所在mount，而不是只看宿主机配置：

```bash
uname -r
getconf PAGESIZE
cat /sys/kernel/mm/transparent_hugepage/hpage_pmd_size
cat /sys/kernel/mm/transparent_hugepage/enabled
cat /sys/kernel/mm/transparent_hugepage/defrag
cat /sys/kernel/mm/transparent_hugepage/shmem_enabled
findmnt -T /dev/shm -o TARGET,FSTYPE,OPTIONS
df -h /dev/shm
numactl --hardware
rg 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
rg 'MemAvailable|Shmem|AnonHugePages|HugePages|Hugepagesize|Hugetlb' /proc/meminfo
rg 'thp_|compact_|pgmajfault|pswpin|pswpout' /proc/vmstat
```

- `FSTYPE`须为tmpfs。文件tmpfs的关键开关是mount的`huge=advise/within_size/always`；
  很多机器默认`huge=never`，即使匿名THP `enabled=[madvise]`也不能据此认定KV已启用。
  `shmem_enabled=[deny]`还会禁止所有tmpfs mount的THP。较新内核还有per-size/shmem控制，
  缺少某个新接口不直接说明老内核不支持传统PMD THP。
- `--numa-node N`时看该节点可用内存，而非只看全机free；检查服务实际cgroup的memory限额
  和cpuset.mems。容器的`/dev/shm`可能只有64MiB，与主机的tmpfs不是同一个mount。
- `defrag=always/madvise/defer+madvise`可能允许相应THP分配路径进入同步回收/规整。
  本功能不自动改全局defrag；先完成PUT/预热，再比较稳态，观察`compact_stall`和缺页增量。
  不在性能测试过程中主动drop_caches或执行全局compact_memory。
- THP不预留、不锁物理页，tmpfs仍可能swap。总容量、目标node及cgroup都要留足余量。

#### 如果现有 `/dev/shm` 不允许大页

优先在**空的新目录**挂载本实验专用tmpfs，不要直接remount共享的`/dev/shm`影响其它任务。
以下是需要管理员权限的可选配置，代码不会自动执行；64G是挂载容量上限，不是预留64G物理内存：

```bash
sudo mkdir /mnt/kv-thp-run01
sudo mount -t tmpfs -o size=64G,huge=advise,mode=0700 tmpfs /mnt/kv-thp-run01
findmnt -T /mnt/kv-thp-run01 -o TARGET,FSTYPE,OPTIONS
```

把原命令改为 `--backing /mnt/kv-thp-run01/kv --store-thp madvise`，其余容量/EID/端口不变。
非root运行时应给服务账号该目录权限；容器须可见同一挂载，Store和DU不能各看到一份文件。
如果全局`shmem_enabled`处于`deny`，还需管理员确认解除该全局禁用；不要用`force`强制影响
所有任务。挂载失败如`invalid argument`，先查本机内核是否支持tmpfs THP，不要直接改为hugetlbfs。
实验结束先关闭NPU、DRAIN并停止所有Store/DU；卸载tmpfs会丢弃其中数据，需确认不再使用。

#### PUT与预热之后检查实际大页

日志中的 `MEMPOOL_THP_MAPPING` 给出pid、store/du_reader、VA、bytes、pmd_bytes和backing。
先选一个真实DU PID，检查对应backing；不要只在启动时看smaps，此时可能还没有物理数据页：

```bash
pool_pid=12345                         # 替换为DU PID，再对Store PID检查一次
kv_backing=/mnt/kv-thp-run01/kv         # 必须与实际日志相同
sudo awk -v path="$kv_backing" '
  /^[0-9a-f]+-[0-9a-f]+ / { selected=index($0,path)>0; if(selected) print; next }
  selected && /^(Size|Rss|KernelPageSize|MMUPageSize|AnonHugePages|ShmemPmdMapped|FilePmdMapped|THPeligible|VmFlags):/ { print }
' /proc/"$pool_pid"/smaps
sudo rg -F "$kv_backing" /proc/"$pool_pid"/numa_maps
numastat -p "$pool_pid"
rg 'ShmemHugePages|ShmemPmdMapped|AnonHugePages' /proc/meminfo
```

`VmFlags: ... hg`只证明设置了提示；关注本VMA实际的`ShmemPmdMapped/FilePmdMapped`（按
内核版本提供的字段），以及系统`ShmemHugePages`增量。KV是shmem，不能只看`AnonHugePages`。
`KernelPageSize=4k/64k`也不能单独判失败；物理大页与PMD页表映射不是同一统计口径。
系统计数被其它进程影响，smaps各进程映射同一文件也不可相加当成独立物理内存。
读smaps有成本，不要在热路径或高频监控中反复读。最终比较相同IO量的Gather GB/s、
total p95/p99和缺页；THP不会解决helper竞争、worker调度或URMA排队。

#### “预留大页”是hugetlb，不是THP

THP不需要配置`nr_hugepages`。该设置预留的是另一套hugetlb页，普通tmpfs/MADV_HUGEPAGE
不会消耗它们，盲目预留反而减少本方案可用内存。下面仅供之后决定接入hugetlb时使用；
**当前`--store-thp`不能切换到hugetlbfs**，特别是`--numa-node`仍明确要求tmpfs。

```bash
# 只读：先确认本机支持的hugetlb页大小；不要假定有2MiB。
ls -d /sys/kernel/mm/hugepages/hugepages-*
ls -d /sys/devices/system/node/node1/hugepages/hugepages-*
```

仅当存在`hugepages-2048kB`、node1还有足够余量，且管理员批准从普通内存划出额外8GiB时，
可在root shell中执行下例；这里是**增加4096页**，不是把现有总额直接覆盖成4096：

```bash
hp_dir=/sys/devices/system/node/node1/hugepages/hugepages-2048kB
hp_before=$(cat "$hp_dir/nr_hugepages")
printf '%s\n' "$((hp_before + 4096))" > "$hp_dir/nr_hugepages"
cat "$hp_dir/nr_hugepages" "$hp_dir/free_hugepages"
```

运行时可能因连续内存不足只分配到一部分，必须读回实际值。当前THP实验**不需要执行这段**。
若未来确实需要“保证预留”，还需单独适配hugetlbfs/MAP_HUGETLB、页大小/文件对齐、
NUMA和生命周期，再验证；申请失败不能无声回退。撤销预留也应先确保无其它用户在使用，
按原来记录的配额恢复，不能在共享服务器上直接清零。较大hugetlb池更适合维护窗口/启动期配置。

参考：[内核THP说明](https://docs.kernel.org/admin-guide/mm/transhuge.html)、
[tmpfs挂载策略](https://docs.kernel.org/filesystems/tmpfs.html)、
[hugetlb预留与NUMA](https://docs.kernel.org/admin-guide/mm/hugetlbpage.html)。
本地只能验证默认路径的Store/DU回归及构建；Linux THP真实分配、NUMA落点和URMA整网收益待服务器验收。

### 将DU连接分配到两个Host UB设备

在同一个wrapper的 `--` **之前**指定两组Host设备/EID index：

```bash
# UB_A/UB_B替换为Host上真实的URMA设备名；0,0替换为各设备可连通的EID index。
# 这里只查看分配，正式运行应保留原命令的backing/Store容量等参数并移除--dry-run。
tmp/mempool-build/urma_pool_server \
  --dry-run --cpu-affinity auto \
  --du-ports 20000,20001,20002,20003,20004,20005,20006,20007 \
  --du-devices UB_A,UB_B --du-eid-indices 0,0 \
  --pool-binary "$PWD/test/urma_mock_pool/urma_mock_pool" -- \
  --du-workers 16 --du-concurrency 2 --poll-threads 1 --jetty-count 1 --pipeline-mib 0
```

两个列表等长、按位置配对；按 `--du-ports` 的顺序轮转选择设备，与端口数值奇偶无关：

| DU端口 | Host设备 | Host EID index |
| --- | --- | --- |
| 20000、20002、20004、20006 | UB_A | 第一个index |
| 20001、20003、20005、20007 | UB_B | 第二个index |

也可逐端口指定，例如要将前四个端口放在A、后四个放在B，使用
`--du-devices UB_A,UB_A,UB_A,UB_A,UB_B,UB_B,UB_B,UB_B`，并提供八个对应的index。
设备/index条目数不能超过DU端口数；启动前会打印 `MEMPOOL_URMA_PLAN` 和完整
`REPRODUCE_COMMAND`，先确认它们与预期一致。

此模式不要再传wrapper的 `--eid-list`，也不要在 `--` 后传 `--device`、`--urma-device`、
`--eid-index` 或 `--eid-list`，发生冲突会在启动前报错。原来的全局 `--eid-list` CSV
仍只支持一个Host endpoint，不会自动把其中的Host设备拆分给各端口。未使用新参数时，
原有单设备启动方式不变。只需 `bash test/urma_mock_pool/build_store.sh` 重编wrapper，
不需要重新编译DU子服务、OPP、Torch extension或框架。

**客户端必须同步配对。** 框架remote shared JSON的 `devices` 仍按物理NPU ID索引；
每行的 `du_endpoint` 指向所分配端口，`pool_eid` 填该端口对应Host设备/index的真实EID。
例如物理NPU0连20000时填Host A的EID，物理NPU1连20001时填Host B的EID。
客户端的 `device_eid/eid_index` 仍属于NPU，不能填成Host的index。需使用已确认可连通的
NPU—Host EID组合；wrapper的dry-run不验证设备存在或链路连通，也不替客户端改配置。

这是**按连接分流**，不是一条连接同时使用两个设备。每个DU子服务仍使用一个设备、
上例配置一条jetty；八个连接可分成A/B各四个。Store只创建一次，所有DU服务和客户端继续共用
同一 `store_endpoint`，不要为此启动两个wrapper共用同一个backing文件。

CPU分配与UB分配独立：`--cpu-affinity auto`会跨所有端口统一分核，但目前不会根据UB设备
所在NUMA节点选核，也不会迁移Store页。若使用手工CPU列表，同一列表仍会复制到所有端口，
不是自动隔离。对比单/双UB时应保持端口、线程数、CPU分配、输入和miss数一致；比较最慢rank、
CopySFA等待及端到端p95/p99，而不只看平均值。双UB能分散设备负载，但不能保证消除CPU/NUMA
竞争造成的长尾。当前本机验证覆盖wrapper构建及参数分配；实际双设备通信与尾时延待服务器验证。

## 7. 框架写侧首验补充：DP1/TP1

目前真实整网的第一步采用显式 `store_shadow`：推理保留本地 LIDU/KSC/SFA，
将框架真实 prefill/decode 满块同步写入 Store。它不替代本文已有的
LISSend→PoolDU→CopySFA 联合测试，也不表示 selection-group FETCH 已实现。

在框架仓阅读 `docs/source/developer_guide/Design_Documents/remote_store_lifecycle_validation.md`，
其中包含 DP1/TP1 裁层模型命令、同 checkpoint 对拍方式与阶段验收标准。
Store 可单独启动，不必启动 DU 服务；增加 `--trace-lifecycle` 打印整个控制面流程。
日志包含 `port/store/rpc/handle/layer/page_min/page_max`，PUT_DONE 另含 version/full_pages。
默认关闭日志；修改后运行 `bash test/urma_mock_pool/build_store.sh` 重建 server。

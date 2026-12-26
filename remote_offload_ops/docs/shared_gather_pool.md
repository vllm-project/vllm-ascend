# 同 NUMA 跨 DU 端口共享 Gather（首版）

## 目标与边界

降低某个端口 Gather 积压而其它端口 CPU 空闲造成的回包长尾，避免长 CopySFA 等待经
MoE 集合通信传导到其它 rank。不是 NPU AllGather，也不共享 DU residency 或迁移请求。
当前只共享同一 `urma_pool_server --numa-node N` 管理的端口；两个 NUMA wrapper、两台
服务器彼此独立。最多16个端口，每端口沿用1/2个命令上下文。

- [x] 复用已有 DU worker，跨端口领取 Gather 任务；不增加线程或修改原绑核配额。
- [x] `DU_AND_GATHER` 和 `GATHER_ONLY` 均接入；原 wire、NPU 算子、Torch schema 不变。
- [x] 真实 Store/Session CPU 回归、fork 跨进程字节校验、多轮/双 context/零 miss。
- [ ] Linux 真 URMA 注册及连续回包、NUMA/PTE、设备可见性与整网性能验收。

## 执行顺序

```text
原端口 DU Prepare / 冻结 selection plan
  → 原请求 owner 打包 records/routes、解析 KV 文件 offset
  → 全部 owner job 完成，poll release 发布任务
  → 同 NUMA 任意已建链端口的空闲 worker 领取一个128-token任务
  → 直接 memcpy：原 Store backing → 原端口注册的共享 reply
  → 本网络段全部任务 release 完成
  → 原端口 poll acquire，提交本段 URMA WRITE
  → 全部段完成 → 原 metadata / 最终 completion → 最终 CQE
  → 原 POST_REPLY / Commit / APPLIED 约束
```

网络段仍使用 `--du-pipeline-mib`，默认0.5MiB，即799个完整656B token。
每段拆为至多128 token的CPU任务（最多83,968B），尾任务可以更短；两种粒度独立。
端口/context轮转，每次只领取一个任务，队列里较早网络段的任务先领取，不设置全worker
barrier。单端口最多原来的两个命令在途；没有动态任务对象、逐token原子竞争或热路径RPC。

DU/Commit仍在原 Session，由原请求 owner执行；这些阶段不支持抢占或跨端口迁移。
新 Gather 准备阶段有一次按实际 miss 数的 offset 写出，不能把它当作零成本。
worker先扫描本端口任务，再尝试共享 Gather；共享调度不能解决所有端口同时带宽饱和。
未建链、已经断链的端口没有 Session workers，因此不会贡献可借用CPU。

## 进程与内存

保留每端口一个子进程。wrapper创建独占 `BACKING.gather` 文件，里面预分配任务控制和
文件offset数组；两份完整reply另用固定2MiB hugetlb memfd。各进程映射到不同VA，任务中仅保存文件offset；
不传 C++ 指针、页表指针、State地址或URMA句柄。

wrapper持有memfd直到children退出；各子进程通过metadata中的 `/proc/<wrapper-pid>/fd/<fd>`
重开并验证dev/inode/大小/大页类型。原端口仅注册自己在memfd中的reply区间；
其它进程直接填同一物理存储，不增加KV bounce copy，
也不替原端口提交SQ或回收CQ。NPU目的staging/completion地址及generation不变。
每端口双context的reply向上对齐为170MiB／85个2MiB页，初始化时全额预触，未使用部分
也预留物理页；context内部wire stride不变。wrapper的`MEMPOOL_REPLY_PLAN`单独报告大页
预算；`MEMPOOL_GATHER_PLAN ... arena_bytes=...`仅计普通tmpfs控制/offset区，启动器将
后者与Store容量一起检查`/dev/shm`空间。大页不足报错，无小页回退；
部署与页数检查见[Pool大页说明](../test/urma_mock_pool/README.md#生产回包固定使用-2mib-hugetlb)。

每进程额外只读映射同组全部KV backing，增加VMA/页表而不复制KV实体。
对默认内嵌Store，arena已经在启动时写预触；`--du-store-prefault read`时，建链阶段通过
Linux `MAP_POPULATE` 建立peer reader PTE。它不是TLB常驻保证，也不能保证绝不再缺页。
`off`不做新增reader populate；非内嵌shared Store也不预触整个稀疏arena，避免读映射
把尚未使用的backing大量实例化。大容量时建链可能比旧版慢，须核对页表内存与NUMA落点。

共享模式不启用按单端口STEP_BEGIN的worker parking，否则空闲端口无法帮助peer。
因此步间CPU占用可能增加，但线程数/绑核不增加；原通知仍可发送，不参与数据正确性判断。

## 发布与复用

每个task只写互斥的payload区间；对应段的remaining计数通过release/acquire发布。
本段提交后不再修改，最终CQE前不复用整份reply；原有强placement/completion ordering
和NPU完整消费/APPLIED不变。SharedGather段完成不表示NPU可以提前读reply。

任务领取将IPC epoch、任务上限、cursor编码在同一64位原子里；领取前不读可复用metadata。
过期worker的CAS不能领取下一轮任务，也不能在context复用时使用旧字段。
ROI收尾和计时写入在任务完成计数之前；最后完成标记后不再访问该context。
本请求lease/页源一直持有到原消费/静止点边界，不因帮助worker完成而提前回收。

控制文件和Store backing与原策略一样保留；reply memfd在全部持有者释放后回收，不永久
占用大页。异常退出后先确认所有child和DMA退出再清理明确路径。
不能拿旧 `.gather` 文件重启：创建使用O_EXCL，必须选择新的backing路径。

## 编译、运行与回退

只需要更新Pool/wrapper和Python工具，不需要重编OPP、Torch extension、hcomm或框架。

```bash
PROFILE=1 bash test/urma_mock_pool/build.sh

python3 tools/profile_pool_inference.py \
  --remote-config /path/to/remote-shared.json --no-perf --shared-port-gather
```

启动器默认保持端口内Gather，**只有加`--shared-port-gather`才启用跨端口共享**；
网络流水仍默认`--du-pipeline-mib 0.5`。原本的EID、NUMA、CPU、模型、DP/TP及两机参数
保持原用法。去掉`--no-perf`恢复原ROI/SPE流程。
启动器将该开关转换为wrapper的`--gather-scheduler shared`；关闭时不传这个新选项、
不创建`.gather`共享arena。两种调度都要求更新后的Pool/wrapper具备固定hugetlb reply能力。
手工启动wrapper时，在`--`之前加`--gather-scheduler shared`，并显式指定`--numa-node`；
`--du-workers`和`--du-pipeline-mib`仍在`--`之后。wrapper本身默认port，避免影响旧手工命令。

```bash
# 相同CPU数量、相同网络粒度；省略开关即为端口内Gather基线
python3 tools/profile_pool_inference.py \
  --remote-config /path/to/remote-shared.json --no-perf
```

`--shared-port-gather`要求`--du-pipeline-mib > 0`，与0组合时报错，不静默回退。
启用共享时内存池和wrapper须一起重编，旧版工具/二进制混用会在预检或建链失败。
`raw/commands.json`和`run-status.json`的`gather_scheduler=port|shared`记录实际选择；
共享模式还应看到`MEMPOOL_GATHER_PLAN scheduler=shared`和`REMOTE_DU_GATHER_SHARED`。

## 观测与验收

- `REMOTE_DU_GATHER_SHARED`：端口、peer数、任务粒度、reader预触、parking设置。
- `REMOTE_DU_GATHER_SHARED_SUMMARY ... foreign_tasks=...`：Session退出时输出帮助其它端口
  的任务数；这是worker所在端口的累计，不是该端口收到的请求数量。
- 原`overlap-PORT.csv`：仍按实际请求端口分析total/reply/p95/p99，不以worker所在端口归属。
- ROI CSV新增`command_port`，记录任务归属端口；`ready.json`的port仍表示采样线程的端口。
  解析器按`command_port`关联对应overlap文件，兼容旧CSV；报告有`command_port_roi_counts`。
  一条Gather ROI代表一个task内的请求子区间，不是完整请求；采一个worker不等于采全局。
- 可选slow-io中，`worker_max_us`在本模式指最慢task，`worker_start_max_us`包括task排队；
  `last_worker`编码为`执行worker的DU端口×100+worker编号`，不要按旧固定请求owner解释。

先在不采perf的相同负载下对照shared/port，确认实际IO、结果与KV校验一致，再比较最慢
端口的reply p95/p99、CopySFA长尾和同轮MoE Dispatch。最后才用ROI/SPE检查调度/访存。
共享可能增加metadata、PTE及原子竞争成本，当前没有服务器性能数据，不能预先承诺加速。

已有Host入口`bash test/urma_mock_pool/build_store.sh`运行普通Store/Session回归；
共享测试须预留至少170个2MiB页，再显式运行 `tmp/mempool-build/test_remote_store_du --shared-gather`，
覆盖真实Store、生产Session/Pump和fork共享映射。Host DMA回调不是URMA可见性、NPU图地址或性能验收；部署后仍需
核对隐藏buffer、原注册地址/GVA、流及多轮消费→复用关系。

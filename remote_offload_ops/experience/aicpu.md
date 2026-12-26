# AICPU 外部内存与异步通信经验

## 独立mirror kernel不等于Hcomm launcher

`ENABLE_MIRROR_AICPU=1`只打开独立launcher，不要求打开旧`ENABLE_AICPU_KERNEL`或链接
Hcomm。私有Args含版本、隐藏context及普通Tensor设备地址；reply/completion继续由原
connection持有，不注册第二份、不加入Torch schema。JSON与so同名，mode=1按自定义库
加载；capture前显式预加载，不把旧内置ccl_kernel.json/mode=0直接套用到新so。

Pool写completion/reply，AICPU只在对应generation确认后刷新header/records；两区不能被
AICPU写脏。mirror由此kernel独写，CopySFA必须关闭内置索引更新；每128条记录先批量
civac涉及的token/victim行再写，写后再civac+dsb发布，不依赖AIC/AIV退出刷新假设。
不访问owners、不搬KV，不引入逐token的跨设备握手。重复cache line允许多次维护，
但不能在本批store之间随意invalidate以丢失同一行的其它patch。

index_status每请求独占64B，由AICPU完整覆盖，generation最后发布；Host在kernel/Event
完成后只读。copy_status仅在明确CopySFA完成后的同流join模式由AICPU读改写；独立流
必须用None，禁止和CopySFA并发写其32B行。APPLIED前需要两支线完成且两份错误已合并，
不能把单独index_done当作数据安装或整轮消费完成。普通Tensor和connection均须持有到
全部任务drain；binary/context/连接在活跃图期间不得卸载、reset或替换。

部署只需新AICPU so及匹配extension；原C8支持update_mirror=False时不用重编，Pool/
wire/Hcomm不变。本机生产Host算法/ASAN/UBSAN检查不验证AICPU执行级别、缓存指令、
设备库加载、图捕获或DMA可见性。接口和验收在`docs/copy_sfa_mirror_aicpu.md`。

## 适用范围

本文适用于 AICPU kernel 与 CPU、AIV、URMA 或其他 DMA engine 共享 HBM 的路径，尤其是
generation、ready、command、completion、staging 和 profile ring 等固定地址控制结构。
GraphEx 下的地址所有权和多流依赖还需同时遵循
[`graphex.md`](graphex.md)。

## 外部写入不是普通 CPU 内存同步

`volatile` 只阻止编译器合并或删除访问，`__atomic_load_n(..., __ATOMIC_ACQUIRE)` 只提供
内存序；两者都不负责让 AICPU DCache 看见 CPU 或远端 DMA 对 HBM 的更新。

当前 Remote Offload 中存在三类外部更新：

- Host/CPU DU 更新 generation 和 ready generation；
- AICPU 写 command，远端 Pool 读取；
- Pool 通过 URMA WRITE 更新 staging 和 completion。

AICPU 在提交远端任务前，应对自己写过且将被其他设备读取或修改的 cache line 执行
clean+invalidate；轮询由 CPU/DMA 更新的数据前，也必须执行 cache maintenance 后再 load。
本仓库复用 hcomm-a5 `UbConnLite` 已验证的 AArch64 序列：

```text
dc civac, <cache-line-address>
dsb sy
```

不要直接换成 `dc ivac`。该指令在当前 AICPU 执行级别不保证可用，可能在 kernel 进入
命令提交前触发设备异常，Host 最终只看到 `507011: wait for compute device to finish
failed`。对纯 polling cache line 使用 `civac` 的前提是：AICPU 在开始接受外部写入后
不再把该 cache line 写脏；控制字段和频繁更新的调试字段最好分离到不同 cache line。

## Polling 顺序

成功路径遵循以下顺序：

```text
读取 generation：cache maintenance -> acquire load
等待 CPU ready：cache maintenance -> acquire load，直到 ready == generation
初始化 completion：observed=0, expected=generation
发布远端 command 前：clean+invalidate completion cache line
等待远端完成：cache maintenance -> acquire load observed
完成条件：observed == generation
```

completion 必须带 generation，不能只使用布尔 flag。buffer/slot 被复用时，旧的 `1` 无法
区分当前轮次和上一轮次。

## Debug 路径可能掩盖问题

计时调用、日志、timeout 状态写入和额外 barrier 都会改变 AICPU 的指令间隔与缓存行为。
因此以下现象不能归类为普通测量波动：

```text
debug-completion 正常
关闭 debug 后 AICPU 长时间 polling 或出现 507011
```

遇到这种情况，优先核对：

1. debug 与普通路径是否使用相同的地址和 generation；
2. 普通路径是否缺少 cache clean/invalidate；
3. debug 状态是否与远端 completion 位于同一 cache line；
4. 新增的 AArch64 指令是否已在同一 AICPU 运行环境中验证；
5. timeout 是 ready polling、command synchronize 还是 completion polling。

## 日志与状态判读

当前 `HcommKvcacheScatterCopy` 的普通 `completion observed` 日志只在
`generation == 1` 时打印。只看到一条日志不能推出第二个 group 没有完成，应同时查看：

- Pool 的 `COMMAND_SEEN`、`DATA_COMPLETED`、`COMPLETION_POSTED` generation；
- AICPU profile 中的 ready/prepare/submit/synchronize/completion wait；
- CPU DU 的 generation、ready generation、group completion 和 worker stage；
- AIV Scatter 的 completion 状态。

若远端完全没有收到 command，卡点位于远端数据面之前，依次检查 generation load、ready
polling、AICPU 指令异常、组包和 Hcomm submit。CPU DU 失败快照中的四个 worker stage 为：

```text
[poll_started, topk_ready, union_metadata_done, publish_done]
```

- `[0,0,0,0]`：worker 尚未观察到 generation；
- `[16,0,0,0]`：已进入本轮，但仍在等待 LI TopK；
- `[16,16,16,16]` 且 ready generation 正确：CPU DU 已完成，应转查 AICPU ready polling
  或 kernel 启动。

## 性能打点与 completion 归属

`HcommKvcacheScatterCopy` 的 profile 以 generation 为唯一身份，记录
`ready_wait/prepare/submit/synchronize/completion_wait/total`。其中：

- `ready_wait`：AICPU kernel 进入后等待 CPU DU 发布对应 generation；
- `prepare`：读 metadata、组 command 和 WQE；
- `submit`：Hcomm batch/submit 调用阶段；
- `synchronize`：本地 Hcomm thread 提交同步，不等价于远端 completion；
- `completion_wait`：只在 AICPU 为 completion owner 时等待远端回写；
- `total`：从 AICPU kernel 进入到当前 owner 语义完成。

CPU DU 的单个 worker range 不能代表 Hcomm 的 ready 条件。每个 Hcomm group 要等 16 个
request 全部发布；例如 worker 0 的 `li_ready_to_done=224us` 而 Hcomm 约 1ms，既可能是
另外 15 个 worker 的尾延迟，也可能是 AICPU `prepare/submit`，不能把 `224us×16` 当成
串行耗时。判别顺序是：

1. 用 `cpu_du_group_parallelism=Σ(critical thread CPU)/group wall` 判断是否真正并行；
2. 对比 `critical_thread_cpu` 与 `critical wall`，差值大表示调度/抢占，二者都大表示算法
   或共享内存访问争用；
3. 用 `group_exposed_tail` 和 AICPU `ready_wait` 判断 Hcomm 暴露了多少 CPU DU 尾部；
4. ready wait 已小时，再看 AICPU `prepare/submit/synchronize/completion_wait`。

现场若AICPU某个group的`ready_wait`很长，先对照Host profile，不要把MSTX中整个
`li_ready_to_done` range称为“发布耗时”。真正的发布函数由`cpu_du_publish`统计；若它
只有亚微秒，而`classify_union`和`critical_thread_cpu`达到数百微秒，ready长尾来自DU
计算或内存访问。`critical_thread_cpu≈critical wall`且`descheduled`很小时可以排除OS
调度等待，下一步应在保留`-O3`的符号化构建上用perf只采样`ProcessRequest`。

当前 CPU DU 是 32 个直接创建的常驻 `std::thread`，不属于 PyTorch intra-op/inter-op
线程池；`torch.set_num_threads()`、`OMP_NUM_THREADS` 和 `MKL_NUM_THREADS` 不会限制它们。
真正会限制并行度的是进程 cpuset、cgroup CPU quota、SMT/NUMA 拓扑以及是否通过
`--cpu-du-first-cpu` 绑定到了独立物理核。

`--aicpu-completion-mode aicpu` 保留 AICPU completion polling；
`--aicpu-completion-mode aiv` 让 AICPU 在本地 submit/synchronize 后返回，由
`ScatterIoFromStagingC8` 轮询远端 completion。两者都不启用 AICPU scatter。
对比时应同时看 AICPU `completion_wait` 与 msprof 上 Hcomm/Scatter 的交叠，
不能只看 Hcomm task duration。

## Token gather 的 cache 行为

相同的 `batch×miss` 不等于相同的 AICPU 组包负载。`urma_remote_perf.py` 在
`tokens=100` 时每个请求只有 `ceil(100/128)=1` 个远端 block，100 次 token lookup
反复读取同一个 block-table 项；输入又跨 warmup/iteration 复用，因此该数据主要反映
热 cache 路径。`remote_offload_656_perf.py` 固定 128K 候选，每个请求有 1024 个
block，CPU DU 新生成的 100 个 miss 会使 AICPU 对 block table 做随机 gather。两者即使
都是 `16×100`，prepare 延迟也不可直接比较。

当前 token-gather 热路径只初始化实际使用的数据：不清零 block-read 路径专用的
`requestedBlocks/requestedIndices/laneDescs`，避免每次调用无意义写入约 60 KiB 的栈
空间。不要在该路径上直接对未来 block-table lookup 使用
`__builtin_prefetch`：为了得到待预取地址，必须先额外读取一次 swapped-memory 中的
source token；现场 `16×100` 的 prepare 从约 `905/1009 us` 退化到
`1186/1100 us`。AArch64 NEON 只能合并连续 source load，不能向量化四个任意地址的 GVA
gather，因此该尝试已回退。没有 A5 实测收益的预取距离不能作为默认优化提交。

这项优化没有改变 cache-line ownership：CPU DU 写 source/count/ready，发布 ready 后
不再修改本 generation；AICPU 只读 source/count/block table，并写 caller-owned raw
command；远端 Pool 读取 command、写 staging/completion，AIV 观察 completion 后读取
staging。ABI、wire protocol 和 completion owner 均保持不变。

为隔离 swapped-memory 小读，Graph token-gather 提供三档 source A/B：

- `swapped`：AICPU 直接逐项读取 CPU DU 产出的 swapped source ID；
- `synthetic`：完全不解引用 source ID/count，直接使用图中静态 `staging_tokens/batch`；
  只读取一次远端 block GVA 并供所有 entry 复用，跳过逐 entry block-table gather，仍保留
  command 写入和远端 IO，只测性能，不校验数据正确性；
- `sdma`：AICPU 先通过 `HcommLocalCopyOnThread` 发起一次 SDMA，把一个 BS16 group 的
  完整 source view 搬到本 group 的 HBM staging，等待本地 thread 完成后再从 staging
  组包。固定 stride 为 16384 int32，因此一次搬运 1 MiB；`16×100×656B` 的 staging
  为 1,049,600B，足以容纳该临时副本。

`sdma` 的 local-copy、thread synchronize 和本地读取都计入现有 `prepare`，不另造一套
统计口径。SDMA 完成后，AICPU 只对各 batch 实际有效的 source 前缀执行
clean+invalidate，再进行 load。缓存与复用所有权为：CPU DU 在发布 ready 前写 swapped
source；SDMA 只读 source、只写当前 group staging；AICPU 同步后只读该临时副本并写
command；远端 Pool 只能在 command 发布后覆盖 staging；AIV 读取 completion/staging
完成后，ordering ticket 才允许同一 parity/group 区域被下一层复用。四个
parity×group staging 区域和 wire protocol 均未改变。

三档应只改变 `--aicpu-source-mode`，并比较
`aicpu_group{0,1}_prepare_p50_us/p90_us`：synthetic 同时去掉 source 小读和逐 entry
block-table gather，用来给纯组包开销定下界。新 synthetic 若相对旧的随机查表
synthetic 明显下降，说明逐 entry block-table gather 是主要瓶颈；若仍接近 1 ms，主要
瓶颈就在 command entry 写入、循环或固定 cache maintenance。SDMA 与 swapped 的差值只
用于判断 source 搬运方式；两者仍保留真实 block-table gather，不能再通过它们和
synthetic 的差值单独归因 source 读取。

若 synthetic 去掉逐项查表后仍接近 1 ms，不要继续猜测；它会复用原 profile record 中
可由 workload 推导的六个 metadata 字段，按时间顺序记录
`validate_count/source_setup/entry_fill_first_half/entry_fill_second_half/`
`completion_arm_cache/command_finalize`。这些时间只在 synthetic 下解释为 ns，逐样本之和
必须等于 `prepareNs`。前后半 entry fill 可以判断 1600 次 16B HBM 写是否近似线性；
`completion_arm_cache` 可以单独识别一次 completion cache-line 的
`dc civac + dsb sy` 是否异常昂贵。该做法不增加日志、参数、profile ring 大小或 Graph
placeholder，也不会改变真实路径的 cache-line 所有权。

不能只凭“编译成功”判断 AICPU binary 已更新。synthetic prepare profile v1 把 record 的
mode 标记为 `0x53594e5052455031`，并把可由 `strings` 检查的
`remote_offload_synthetic_prepare_profile_v1` 写入 device `libccl_kernel.so`。若 Python
仍观察到旧 mode `0x3`，说明运行时加载的不是本次产物；此时应检查构建时外部 source
绝对路径、实际部署位置、容器挂载和进程重启，而不是解释 detail 中的负数。

GraphEx 多层时，profile ring 按图调用序号而非物理 completion slot 索引。
当前 8192 条可覆盖 30 step×78 layer×2 group 的 4680 次调用；workload
必须按预期 generation 精确匹配记录，不能仅按 ring 中的最新值切片。

## 构建边界

`ENABLE_AICPU_KERNEL=0`（默认）同时关闭普通 OPP 的旧 AICPU KSC 和 extension 的
Hcomm launcher/注册/链接；恢复历史测试必须以 `ENABLE_AICPU_KERNEL=1` 重编。
不能只删除 `hcomm_res.h` 或 `-lhcomm`：还要关闭引用连接上下文的 Graph Scatter 和
remote attention wrapper，否则 `.so` 可能在导入时出现未定义符号。
CPU DU 使用的纯 wire/POD 头与 AIV URMA 的 HCCP 依赖不属于 Hcomm launcher，不随之删除。
该开关不修改 kernel 参数、共享内存所有者、generation/复用协议或已有图接口；关闭时
相关旧接口不注册，而不是提供空实现。开启后的部署要求仍遵循以下规则。

- 修改 `hcomm_kernel/*.cpp`：必须重编并部署匹配的 device `libccl_kernel.so` 和
  `ccl_kernel.json`；
- 修改 Torch launcher、schema 或参数 ABI：还必须重编当前仓库 Torch extension；
- 修改参数 ABI：Host Hcomm、device kernel 和 JSON 必须配套；
- wire protocol 未变化时，远端 Pool 不需要重编；
- 只重编 OPP 不会更新 AICPU Hcomm kernel。

每次部署后先确认实际加载的二进制来自本次构建，再用单步 generation 验证，最后增加
warmup/iteration 和 GraphEx replay 数量。

## CopySFA 本地回包的 AICPU 镜像

本地单测用 `copy_sfa::ReplyView` 保存两个设备地址和回包布局。Host 在创建 fixture 时
一次性写入该视图。AICPU 刷新并读取完整的 64 B 视图，按 generation 轮询对应的独占
completion 行。Host 先写回包再发布 completion，AICPU 确认代次后才读取元数据。
同一个槽位的上一代消费者全部结束后才能复用。镜像更新必须与其他写入者互斥。

参数版本为 `MIRRCPU2`。可选 AICPU 库必须与扩展和 C8 OPP 配套重编，重新捕获图。
该镜像仅服务 CopySFA 单测，Host SDMA 库不调用它。

# Mempool 实施记录与待核对项

> 本文保留历史设计和实验记录。当前分支的构建与运行方式见[Host SDMA 接入](README.md)。

## shared placement接入审计（2026-09-18）

本轮完成的是自动下发计划、外部搬运计划的CPU缓存和ScatterSFA可选mirror写入，
**不是两个远端placement的整网闭环**。汇总与部署边界见
[shared_placement_review.md](docs/shared_placement_review.md)。以下差异必须先处理：

1. 本地LIDU的初次填充不是普通union miss：可搬运整个budget（例如12288），
   包含TopK未引用的token。现有ScatterSFA仅通过query route安装会漏数据；不能直接接。
2. 16请求×16384条token/slot对有2MiB，不适合直接塞入原约520KiB的TopK命令槽；
   reply的旧最大miss容量也不能照搬。需容量协商/分段和有界信用，不允许截断。
3. 框架mirror是带metadata列和物理stride的cache_slots，不等于当前单测紧凑`[R,C]`。
   `.contiguous()`会产生第二份状态；须修改真实stride寻址而不是复制修形状。
4. 当前框架cache allocator对target层分配resident plane。HBM full策略要求完整KV，
   仅把full分支换成原生SFA会错误寻址。门禁在分配前拒绝此尚未实现的策略。
5. 旧generation解码把层和通信序号绑定。新模式只给shared层发payload，
   需显式plan/transfer标识，不能让新planner代次直接进入旧wire。
6. `update_mirror=False`仅解决唯一索引写者，不解决LIDU slots→新ScatterSFA routing、
   首填充安装、共享FETCH、full原生TopK输出或APPLIED。上述路径尚未接通。
7. 新CPU计划缓存固定`PageSource`引用；调用方仍须持有不可变页映射和其backing lifetime，
   并在worker gather完成后才记录Gathered。所有层的DMA与消费均完成才可Release。
   连接关闭必须先停止任务并drain，析构不是自动的URMA取消操作。

## GLM-5.2 ready旁路适配（2026-09-15，待实机）

- 原CopySFA的H32专用UB不能仅放宽shape到H64。新增内部32-head tile调度，只有第一个
  head tile安装和维护mirror；全部head tile完成后汇总status。128头仍未开放。
- 框架tail是256-slot ring的有效前缀，不是旧fixture的`257+q`连续槽位。新2304输入
  读取真实tail slots，旧2308输入仅兼容既有测试。跨这两种输入的时延不可直接比较。
- 首轮shadow复用真实LIDU的搬运plan，**没有运行PoolDU**；full/shared均使用各层真实
  DRAM payload，候选独立复制前状态。不能将通过当作远端选择/PD/shared FETCH已通过。
- 默认仅3次稳定BS1/MTP3调用；未覆盖全group或有任何TP rank失败，汇总不通过。
- 本地只验证CPU转换/快照所有权与配置；CANN编译、64头、动态tail、精度及零miss待实机。
  运行说明：`docs/glm52_ready_validation.md`。本轮不修改Store/DU wire或hcomm。

本文件记录实现与 `mempool.md` / `mempool-detail.md` 的差异，不替代设计正文。
以下“Host 已验证”不表示 NPU 算子、URMA 可见性、GraphEx 或整网已经通过。

## 2026-09-14：真实框架 Store 写侧接入（DP1/TP1 首验）

新增显式 `remote_store.mode=store_shadow`，接到框架真实 prepare_forward/dump/finished/
worker shutdown。推理仍是本地 LIDU/KSC/SFA，远端只接收真实满块；**不是远端 Get 接入**。
框架命令与裁层模型对拍边界见相邻框架仓
`docs/source/developer_guide/Design_Documents/remote_store_lifecycle_validation.md`。

- 首版 DP1/TP1；target 层数从实际绑定的 cache 层取得，不硬编码78或 selection group数。
- Request row 沿用框架稳定行；每个 worker 独立 namespace，CLOSE 成功后才允许复用 row。
- 复用原 dump plan；MTP 满块在下一 outer step 覆盖 parity tail 前同步上传。
- **PUT_DONE 不能在第一层 PUT 后立即等待**：Store 的连续 READY 前缀是全部 payload层的最小值。
  客户端跟踪逐层页数，到齐才等待，避免单 forward 内死等尚未执行的层。
- 本地 durable 的提前提交没有被用于远端 done/bound；shadow 的 bound 恒为0，不伪造 binding/APPLIED。
- facade/runtime 已有写侧调用；先前“facade 完全未接 runtime”仅描述本轮之前的状态。
  `local_all` 默认仍不联网；remote decode、真实 BIND/REFRESH/DRAIN 生命周期与 selection-group
  PLAN/FETCH 仍未接入，不能把 shadow 当作这些路径的静默 fallback。
- 明确同步开销：满块 dump 含阻塞 D2H＋TCP，不进入图；配置拒绝 compile/capture。
- 新 `urma_pool_server --trace-lifecycle` 打印 OPEN/CREATE/逐层PUT/PUT_DONE/SNAPSHOT/LEASE/CLOSE，
  默认关闭，不更改 wire。LEASE 日志不等于完整 DU BIND/DRAIN 已通过。
- 本机真实 CPU Store/binding 验证通过；框架/NPU 尚待服务器运行，零miss问题仍保留。

Store 仍不回收 CLOSED 请求/页、也没有异常断线自动清理；首验按有限作业容量配置。
最终未满 tail 不上传，测试要看到 `phase=prewrite` 和 done 页数递增才算覆盖 decode满块。

## 本轮落地范围

| 实施项 | 本轮代码位置 | 对应清单 |
|---|---|---|
| Store wire / CPU 数据后端 | `aiv_urma/remote_store_protocol.h`、`host_offload/remote_kv_store.*`、`remote_store_control.*` | MP-ABI-01 / STORE-01 / PUT-01 |
| 多服务启动 | `test/urma_mock_pool/urma_pool_server.cpp`、`build_store.sh`、`build.sh` | MP-SERVER-01 |
| BIND/REFRESH/全 Session DRAIN | `host_offload/remote_store_binding.*`、`remote_du_pages.h`、`remote_du_control.h`、`remote_du_session.h` | MP-DU-01 |
| 图外 Tensor 控制接口 | `torch_extension/csrc/remote_pool_binding.cpp`、`ops_def_registration.cpp`、`setup.py` | MP-CLIENT-01 |
| 框架 facade/三水位 | 框架仓 `vllm_ascend/dsa_offload/remote_store.py` | MP-FW-01 的前置部分，尚未替换运行时 |

- [x] 共享 layer-first backing、请求身份、完整页 PUT、自动推进 PUT_DONE、指定版本快照。
- [x] 多控制端口访问同一 Store；wrapper 可启动独立 URMA 服务进程。
- [x] DU 使用绑定时解析的真实 page base；不再为 shared 模式生成 fixture KV。
- [x] v4 描述符去除 tail/accepted/query length 字段；保留 v3 fixture。
- [x] 图外 native 控制客户端，CPU Tensor 输入输出；不把 socket 注册为 Torch 图算子。
- [x] 保留共享模式建链 TCP，静止点 REFRESH / 全 Session DRAIN。
- [x] 真实生产 Host DU 的双 Session、跨层、刷新、解绑、逐字节 gather 回归。
- [x] 本机用 PyTorch 2.7.1 编译真实控制 binding，并执行双端口 PUT / PUT_DONE / CLOSE。
- [x] 框架新增图外 Store facade、无本地指针的 arena 外观和 planned/done/bound 三水位。
- [ ] A5 上重编、运行真实链路；本机没有 CANN/NPU。
- [ ] 框架正式单测：当前环境没有 vLLM，pytest 在包导入阶段停止。
- [ ] 将 facade 接入 scheduler/model runner 的真实请求、dump 和释放回调。
- [ ] 动态 H、真实 tail/slot stride、共享 selection plan、FETCH、TP2/64 heads 接入。
- [ ] SQ/CQ真实跨圈与长时间replay验收、异步APPLIED、GraphEx整网验收。

## 1. 原 Pool 的重连会替换旧客户端

`urma_mock_pool.cpp` 在新连接到来时先 StopPollers、注销旧 reverse resources，再建新连接。
它不是单进程多 session server。首版 wrapper 采用“一 Store + 多个独立 URMA 子进程”，
各进程有独立 jetty/CQ/DU 状态，通过控制服务取得同一 backing 的只读映射。
同一 DU 端口仍不能同时交给两个活跃客户端；不同 NPU worker 使用不同端口。

wrapper 默认给子进程 `--hold-seconds 86400`，用户在 `--` 后可覆盖。
历史默认 0 会在首次交换后退出，不适合作为常驻服务。
多个子进程当前共用传入的 affinity 参数；性能测试应分别启动、分配不同 CPU 集合，
不能把默认复用同一组 CPU 的结果当作多服务扩展性能。

## 2. 页表更换不等于已消费

原 TCP 在建链后关闭，缺少 REFRESH/DRAIN 通道。共享模式现在保留它，图外客户端先同步
设备、核对发送 CQE，再读取隐藏 APPLIED 区，提交控制请求。Pool 继续推进 CQ/worker，
直至所有 row 的已提交 generation 与 APPLIED 对齐才刷新或解绑。

这是明确的**图外同步**：包含 `aclrtSynchronizeDevice`、APPLIED D2H、TCP ACK，
REFRESH 还包含 binding H2D；不能放进 forward/capture，也不能称为异步 APPLIED。
目前操作粒度是整个 Session，不是设计最终的任意 row 子集。
意外断开不伪造 APPLIED，引用保留到 Pool teardown；客户端需要重建失败的 Session。

## 3. shared 请求版本与 reply 版本分开

请求 v4 使用 32B `DescriptorV4`。为了不同时修改 QLI 直写 TopK 的寻址，第一版仍使用
原来的 TopK offset 1088B：64B header + 最多16条32B描述符 + 512B padding。
这不是重新传回被删除的 tail 字段；但还没有省掉最后这512B，后续可独立收紧。
reply 保留 v3 的 Install/token/slot/victim、routes 和 payload 布局；CopySFA 无须改数学流水。

## 4. C、动态可读长度和实际框架 shape 仍不等价

Pool v4 已按 binding 的 `D_bound` 拒绝越界 token。但当前 LISSend kernel 仍要求
`candidate_lens == C`，mirror 为连续 `[R,C]`，输出为 `[4B,1,2308]`；当前联合测试因此先上传整个 C。
这不代表真实 decode 的 H/D_bound、原框架 residency stride W、动态 tail 已经适配。
不能仅接上 remote facade 就让框架继续走现有本地 LIDU/KSC，再称为 LISSend+远端 DU。

当前 connect 将所有 row 一次性绑定，允许联合测试传入与预填 HBM 一致的 warm owners；
Host 回归另外覆盖全 -1 的 cold 初始化。真实 P→D 不能直接继承 producer 的 slot 编号。
Session 当前最大32 row，不等同于框架默认256活跃请求的容量，真实稳定 row 池还需适配。

## 5. 不能复用本地 durable 的提前提交语义

框架 `_prepare_dump_plan` 会在逐层实际搬运之前记录本地 durable 水位。远端必须区分
planned / PUT_DONE / BIND ACK；新增 `RemoteWatermarks` 不会在仅规划或仅发送时推进 bound。
当前 facade 的 `dump_packed_pages` 只提取选中的128×656B页，按 U8 位解释避免 FP8 cast，
但它是同步 D2H＋TCP PUT，必须在 producer 当前流或建立依赖后的流中执行。

facade 尚未注册为 model runner 的 backend，现有 `local_all` 路径没有改变。
框架 UT 需要完整 vLLM 环境，不能用空包或 mock 导入冒充通过。

## 6. 长期复用和共享层还未解决

GLM5.2 的 selection group 还需要 PLAN_READY/FETCH，不能在 shared 层额外调用本地 LIDU。
CopySFA 当前联合测试仍为32 heads，64/128 heads与真实框架 tail合同不能假定自动兼容。

## 7. 后端内存与作业生命周期

Linux 验证请使用 `/dev/shm/...` 的新路径；普通磁盘文件的 mmap 不是锁定 DRAM 性能基线。
文件以 O_EXCL 创建，不覆盖已有 backing；退出不自动删除，以免删掉仍被其它进程引用的数据。
CLOSE 仅逻辑关闭请求，首版不复用 request handle 或物理页，容量按整个作业累计计算。
目录/版本只在内存中，backing 文件保留不意味着支持服务重启恢复。

控制端口假设同一可信作业/用户；没有认证、跨租户隔离或故障后的 lease 自动回收。
OPEN 只声明真实 Store 能力（CPU PUT、packed656），URMA SELECT 能力由 DU 端口的建链握手核对；
尚未实现主文最终的统一完整 capabilities 返回结构。

## 8. 遗留：ready CopySFA 单测在零 miss 下超时

- [ ] `COPY-SFA-READY-ZERO-MISS`：待定位、待实机复验；当前暂缓，不作为
  Store/DU端口组合及整网接入工作的前置阻塞，但不能据此豁免最终零miss正确性验收。

2026-09-14用户报告：新增的 `test/test_fused_copy_sfa_c8.py` 中，
`source=ready path=remote` 在 `miss=0` 下出现算子执行超时。
该路径调用生产 `A5CopySfaMtpC8`，使用图外预置的reply/completion，不连接URMA内存池。
精确的运行参数、设备错误码和停滞位置尚待补齐。

此前同一测试还出现过verify中的32/128元素不一致，以及跳过验证后的remote超时；
这些现象是否同源尚未确认，不能直接归因于head数量、未重编、DP或内存池性能。
`--skip-verify`只跳过结果检查，既不跳过kernel等待，也不是修复方法；失败路径的
mean/p50不能作为有效性能基线。

已核对的代码行为：零miss不搬运payload、不修改mirror，但仍读取completion/header，
检查空plan，执行AIC done→两路AIV ACK和最终同步。AIC的零工作量分支仍会发布done，
未发现“仅因记录数为零就跳过通知”的直接分支；这不等于已证明核内同步正确。

后续定位顺序：

1. 在新进程中使用相同BS，分别跑旧 `test_copy_sfa_mtp_c8.py --misses 0`
   与新测试 `--paths remote --misses 0`，先单次，再warmup/多次；保留验证。
2. 核对真实链与mock的context/reply/completion地址、generation、ticket、初始化顺序
   和二进制版本，不用增加timeout掩盖问题。
3. 区分业务status `0x3402`（completion等待超时）与设备执行超时；若completion已ready，
   继续定位done/ACK、raw/L1流水及最终同步。修复后复验零miss和非零miss。

## 验证记录

### 双DU端口创建jetty失败（2026-09-14）

用户实机报告：单DU端口可启动，`--du-ports`传两个后出现`urma_create_jetty failed`，
随后wrapper因子进程退出而停止。源码发现每个子进程都使用相同device/EID参数并固定
申请`jettyConfig.id=lane+1`，这是明确的资源分配风险；现场尚无errno，不能排除其它资源限制。

- [x] 创建jetty时改为`id=0`自动分配，沿用UMDK perftest默认方式；描述符仍传实际返回ID。
- [x] 新增每端口资源就绪日志、失败errno，以及wrapper子进程PID/端口/退出码/信号。
- [ ] 服务器重编Pool后复验双DU启动及两个NPU客户端真实消费；本机无URMA设备，不能代验。

没有改Store布局、wire、NPU注册区、算子或图参数。保留一DU端口一个活跃客户端及
子服务失败时停止整个wrapper的原行为；不通过忽略启动失败伪造多服务成功。

### 已有验证

- `bash test/urma_mock_pool/build_store.sh`：Store 与双 Session DU 测试通过，`-Wall -Wextra -Werror`。
- `python3 -m unittest discover -s test -p test_remote_du_replay.py`：16项通过，旧 fixture/算法回归保留。
- 临时 CPU PyTorch 控制 binding 实测：`MEMPOOL_REAL_PYBIND_OK two_ports=1 torch_cpu=1`；
  临时注册入口与测试驱动留在忽略的 `tmp/`，不提交，也不代表完整 NPU extension 编译通过。
- Python 语法检查通过，框架新增文件 Ruff 检查通过。
  Store/DU多端口组合、DP及完整整网推理仍待验证；本机不能执行NPU/URMA验收。

编译和分步实机命令见 [`docs/mempool_validation.md`](docs/mempool_validation.md)。

### 2026-09-20：shared计划与框架表布局审查

- 原Session以physical layer索引DU状态，而shared需要以selection group索引。
  新增可选state-layer映射，默认仍是原identity映射；`SelectionSession`构造时使用SG映射，
  payload layer另传给gather worker，避免把源full层KV误回给shared层。
- job内routes和回包工作区均可被下一条命令覆盖，不能用指针充当跨层计划。
  新路径冻结有效metadata前缀；后续GATHER_ONLY仅搬运，不再分类/分配/提交索引。
  row在APPLIED前始终被占用，即使CPU commit已结束也不能开始下一轮DU。
- 原fixture仅在Store模式检查union是否超过slot容量；冷启动空residency可能令victim扫描
  无法结束。现统一在AllocateMissSlots前拒绝超预算union，不截断TopK或覆盖本轮hit。
- 框架mirror的W包含metadata/padding，不能用C当row stride。LISSend/CopySFA已经按完整
  连续行宽改写寻址；没有复制表。新增tiling字段需要配套C8 OPP/extension，待设备验证。
- 新Host共享计划组件尚未接URMA协商、server分派与NPU发送/确认，框架forward仍有门禁。
  冷启动/零miss CPU测试不等于CopySFA零miss遗留超时已修复。
- 本轮没有修改hcomm/AICPU、wire或注册区；完整FX/VA/GVA检查受本机无NPU限制尚未执行。

### 2026-09-20：LISSend双输出与选择域不能混为一谈

已添加可选caller-owned逻辑TopK输出，避免把shared的slot编号用于full HBM寻址。
但是这不会自动修正选择域：当前候选仍等于C，QLI仍是原causal sparseMode=3。
框架源full需要四query均从durable `[0,D)` 选择，singleton full才保持原生可见长度
causal选择。动态D、tail、padding行与新网络分派尚未接入，远端整网门禁不能因此移除。
新增可选输出会改变ACLNN参数列表；C8 OPP和extension必须配套，None旧调用也须重编。
这轮增加的测试只校验两份结果与发送内容的一致性，不证明新durable语义或整网精度。

### 2026-09-20：hbm_full_remote_shared整网接续

上述“wire/forward未接”在本轮已更新：v5拓扑协商、真实Store binding、DU_AND_GATHER、
GATHER_ONLY、跨层ScatterSFA/APPLIED和DRAIN均已接入代码。服务器流程见
`docs/shared_placement_review.md` §8，尚无设备运行结论。

审查中需要保留的差异/限制：

- full KV不能借用已收缩的resident plane。新增完整packed plane，计入Indexer spec字节预算，
  但只共享页生命周期，不改变Indexer key/scale接口。旧full resident和本地dump暂保留，有冗余占用。
- 框架D是动态durable prefix，不能继续要求D=C。v5改为durable非causal选择；
  full singleton保持真实V的原生causal选择。tail使用框架256容量和每query有效前缀，不加4个假token。
- 本地durable前移不代表远端所有payload层已PUT_DONE。源full执行时后续shared层可能还未PUT，
  此时若同步等待跨层PUT_DONE会死锁。本轮eager在首层prolog前集中prewrite所有target层，
  全层PUT_DONE后selection才REFRESH；仍拒绝不满足水位的GET。后续异步方案需独立设计，
  不能用经过时间代替发布完成，当前同步实现也不计为性能优化。
- 本轮入口仅固定真实MTP3 Q=4、SPARSE、DP1/TP1，动态query/padding不是开启MTP就自动满足。
  GraphEx门禁仍保留，逐层D2H ticket/status用于功能定位，不应拿其端到端时间作性能准入。
- 冷启动远端owners为空，miss可能接近四路union上限；设备零miss遗留项仍在。当前有限SQ容量
  与单进程单连接也不等于持续服务实现。其他placement不静默转成本地或此模式。

本地生产CPU完整回归、v5跨层wire适配回归、ASAN/UBSAN、Store双端口/双Session测试通过；
后者DMA仍是Host callback。无CANN/NPU/URMA SDK，不能替代实际OPP/通信/模型验收。

### 单机TP2／多DP配置扩展（待设备验收）

- 已按HCCP物理device ID选择EID/index和独立DU endpoint，不依赖DP/TP编号或逻辑卡重排。
  旧probe共享CSV使用逻辑卡号，不能直接把该列解释成物理ID；新`.json`导出取pairs.csv的phy_id。
- 每worker已有独立Store UUID namespace，故可共用Store但不共享handle、水位、DU residency。
  TP latent KV虽可相同，本轮仍重复PUT/Get，Store容量/请求数必须乘TP；不加入去重和额外collective。
- 放开单机TP1/TP2、多DP配置，不放开每DP BS1、固定真实Q=4、固定rows、GraphEx门禁。
  DP结束不齐时的框架dummy执行、TP/EP同步和所有rank关闭仍需实机核验；某rank失败不能静默回退。
- 物理卡ID只在一台NPU主机内唯一。跨机需要额外节点身份，本轮smoke明确拒绝；更换网络/设备配置
  后需要重做echo，不能认为历史pass或dry-run证明当前并发可通。
- 本次无Pool wire/内存布局/算子ABI变化。服务器流程统一见shared_placement_review.md §8.8。

### 遗留：性能调优前移除 Full 层无用 PUT

- [ ] `hbm_full_remote_shared` 的 Full 层 KV 完整驻留 HBM，不从 Pool 加载；
  当前 Prefill 和 Decode 满块仍将全部 target 层上传 Store，这是统一 dump/水位实现的遗留，
  不是算法要求。以 `full/full/full/shared/shared` 为例，L2 发送的 TopK 用于获取 L3/L4
  的 KV，并不需要上传 L2 自己的 KV。Full PUT 仅产生冗余备份，不释放 Full HBM。
- [ ] 开始性能调优前必须从实际执行路径移除 Full PUT，尤其不能让 Decode 满块时的
  同步 D2H/TCP 上传占据关键路径；不是只从统计结果中扣除这段时间。功能联调期间可暂留，
  但包含该路径的结果不能作为最终性能准入结论。
- [ ] 初始化时从同一份 execution plan 派生远端存储层集合及映射，并提供给 Store/DU。
  当前 DU 已接收 Full/source 拓扑，Store 尚按全部 target 层分配和统计完成水位。
  目标只存 L3/L4，模型层号保持不变，Store 可紧凑映射为 0/1；同步适配 PUT、快照、
  BIND/REFRESH 和 Get 的层寻址。Prefill/Decode 均不再上传 Full KV。
- [ ] PUT_DONE 仅等待远端存储层。不能单独跳过 Full PUT 而保留全层最小完成前缀：
  Prefill 跳过会阻塞首次就绪；只在 Decode 跳过则会卡住新增页面水位及后续 REFRESH。
- [ ] Shared 层的新历史 KV 仍必须完成持久化，不能为性能跳过必要 PUT 或伪造 PUT_DONE。
  如需将这部分移出 Decode 关键路径，应另行实现异步搬运及完成依赖，保证 tail 覆盖前源数据
  已安全保存、Get 不读取未完成页面；本项不宣称已实现异步 PUT。
- [ ] 验收覆盖 Prefill、Decode 满块边界和 REFRESH 后真实 Get：确认 Full 无 PUT，
  Shared 回填字节正确，且移除冗余上传后不会因全层水位停滞而卡住。Full HBM/Indexer
  生命周期不变；TP 重复副本、Full resident 冗余分配属于独立优化项。

本项仅记录方案，尚未修改运行代码或协议，未作设备性能验证。

### 下一阶段TODO：Dump plan与跨步异步化

- [ ] 区分计划水位、PUT_DONE、DU bound与实际LI候选D；明确新D的第一次消费发生在同一步
  还是下一步，不能以“dump耗时小于一个step”替代完成依赖。
- [ ] 审计源快照完成→HBM同址覆盖，以及远端写入→PUT_DONE→REFRESH ACK→首次Get的顺序。
  直读HBM的异步PUT须保留源到传输完成；先写独立staging则保留到快照完成。
- [ ] 评估保持当前选择语义的异步方案；若延后D一个step，会改变LI候选域及本地tail集合，
  必须另行对拍，不能当作纯调度优化。
- [ ] 覆盖128-token满块边界、MTP accepted prefix、full/shared各层数据、PAD/缩批及跨步复用。

本轮LISSend仅融合已有tail/PAD/最终输出操作，不改变Dump plan、D推进或PUT_DONE/REFRESH行为。

### BS32离线单批：连接保留，暂不复用row

- [x] 框架真实远端链放开每DP BS1..32；结束请求只退役，不再关闭整条DU连接，
  不释放对应Store handle/resident row；worker shutdown统一DRAIN/CLOSE。
- [x] 同一初始请求集合允许缩批/重排。行集合变化时用现有REFRESH和全row APPLIED
  确认旧plan，避免已经退出的请求无法在下一次TopK中捎带确认。
- [x] CopySFA收尾status、LISSend/GATHER_ONLY/APPLIED形状按活跃batch，
  generation解码按固定连接容量。Host回归覆盖32→31→16→1及高row重排。
- [ ] 实机验收C8编译、BS32真实URMA和多DP/TP结束不齐；当前仅Host真实Store/DU回归通过。
- [ ] 暂不支持首次BIND后新请求入队。首次decode必须覆盖预期初始批，不能仅放大
  max_num_seqs却让prefill逐个进入decode。长输入整批prefill的HBM容量仍可能是限制。
- [ ] 不实现在线row复用/请求身份再绑定；SQ/SCQ已支持批量回收，长任务仍需真实跨圈验收。

本节更新之前BS1/固定活跃rows的限制，其余eager、真实Q=4、无padding门禁不变；
部署和容量见`docs/shared_placement_review.md` §8.9。

## 2026-10-19：直通PUT/启动捕获审计发现

后续阶段状态：新增可选 `--store-mode embedded`，为每 DU 独立 Store/VMA/长期 MR，
内部 Reserve/Complete/CurrentDone 改为同进程调用。下述 parent RPC/有界 MR 成本仍
适用于默认 `shared`，不再适用于 `embedded`；设备新满页本地路由/跨步激活的后续状态见下节。
`requests` 采用向上取整的独立 CREATE 配额，不要求被 DU 数整除；目录名额不等同于
KV 字节预算，也不等同于固定图 row 容量。真实 CREATE（非 PAD）和 KV 分配分别检查。

- [x] 真实源view不一定覆盖完整注册页，禁止向storage之外取整注册。框架仅为直通packed
  源保留首尾对齐空间，producer直接写最终view；native核对实际storage范围并持有export。
- [x] 原budget在首次真实decode才确定。预留时多档预算必须显式选
  `reserve_budget_tokens`，或本身只有一个档位；首次BIND仍核对真实预算，不能默取首档。
- [x] shared尾块可能和本轮prolog覆盖同parity。Decode PUT在首层prolog前下发，并按真实
  confirmed/write_end检查，冲突先等READ_DONE；没有用“经过一个step”代替源安全。
- [x] 不能每层Prefill等全层PUT_DONE；拆出READ_DONE，本批源消费后让后续层继续。
- [x] 不能等下一次LISSend才释放旧selection plan，否则与新binding gate成环；PUT携带
  上轮APPLIED快照，Pool确认旧plan/CQE完成后原位追加。
- [x] 初始Host BIND后，device绑定表归Pool独占发布；后续缩批Host REFRESH只做控制面
  确认，不和Pool的URMA WRITE争同一张device表。
- [ ] 保留parent Store + DU child架构，Reserve/Complete还有元数据RPC与线程创建成本；
  不是KV TCP搬运，但仍需测其对满页step的暴露。writer分配不是完全无锁，短目录锁仍在。
- [ ] 有界8MiB目的MR注册会触页/pin相邻尚未使用backing；真实MR耗时、NUMA/THP分配和
  backing占用须实测。Pool计时read阶段包含注册，不应解释为纯URMA线速。
- [ ] 全层L78/B32每轮满页约199.875MiB，仍含Full层冗余PUT；本轮只改变传输路径，
  不能保证全部被首次LISSend前的计算掩盖。移除Full PUT仍是独立后续项。
- [ ] 无满页时仍有固定NOP PUT节点launch。PUT每批增加2条发送WQE；NPU SQ/SCQ已支持
  有界批量回收、多圈复用，长期真实通信和图模式仍需服务器验收。
- [x] 真实remote shared＋URMA READ已保留本地目录/水位但跳过逐层swapped payload
  arenas（框架`c168ba23a`）；local、store-shadow及TCP回退不变，设备整网仍需验收。
- [ ] 本机无CCE/NPU/vLLM；Host真实实现测试和URMA头语法通过不代表通信可见性、
  target/draft 图、错误跨核一致退出或源复用已验收。

## 2026-10-19：本步新满页本地路由 / 下一步激活

- [x] 新增显式 `put_visibility=next_step_local`，默认仍为 immediate。要求内嵌 Store、
  selection v6 和 PUT v2 配套；协商失败直接报错，不静默回退。
- [x] D_select 保持原 candidate D。新页 `[D_remote,D_select)` 仍在 HBM tail，LISSend
  SIMT 直接生成本地 slot，Pool DU 只管理 `<D_remote` 的远端前缀。无新页保留旧 merge。
- [x] 当前 PUT 的描述符接收即建立本地新页边界，但 READ/Store 完成不切 DU 目录。
  下一步用 fresh APPLIED、真实完成和 Quiescent 后才追加，且整步使用同一设备 BIND snapshot。
- [x] steady prepare 使用原 Host cache-layout；PUT 使用 batch-order I32/I64 长度输入，
  pinned plan/control 复用，各层 generation 一次 bulk H2D；缩批不再 Host synchronize/REFRESH。
- [x] Host 真实 Store/DU 回归通过，覆盖未完成新页、本地/远端边界、APPLIED 拒绝/成功追加、
  shared plan、BS32→31→16→1和重排；ASAN/UBSAN 通过，DMA 仍是 Host callback。
- [x] 新增 `--put-read-delay-us` 诊断（仅 Decode），不 sleep、不阻塞 DU poll；默认0。
  `decode_staged` 的 `bound_publish_us=0, bound_pending=1`，下一步另报 ACTIVATED，
  不把 Store 完成错误计作 DU 已可见。

审计中的意外细节及约束：

- [x] 启动 PAD 的 confirmed 地址必须从一开始就是框架 num_computed_tokens；先捕获自有
  零 Tensor、真实 replay 再换成框架 Tensor 会读错地址。现已固定，并在图外检查地址/dtype。
- [x] no-job 不等于没有上步 pending。先激活，再决定是否有新 PUT；零 active 也不能提前
  丢掉旧 PUT/APPLIED。退出可丢弃已完成但不再需要激活的 DU staging，不能丢弃在途 DMA。
- [x] “等 READ_DONE 后覆盖源”只适用于不再本地消费旧页的模式。v6 本步还从 tail 读新页，
  若异常调度撞同 parity，先报 `0x3508`，不能继续使用被 prolog 覆盖的本地 slot。
  正常连续 Q=4 满页推进不触发；v6 不作为任意大跨度调度的支持承诺。
- [ ] 实机验证扩展/CCE、registered VA/GVA、FX 参数、全 PAD→真实 replay、真实跨满页与延迟
  READ、退出 drain、多 DP/TP。当前设备测试入口已有 `--deferred-put`，未在本机执行。
- [ ] 每次激活可能暴露尚未完成的 READ/目录工作；不保证相对 immediate 零开销。
  长期 MR 的 pin/容量与启动成本仍需实测。Full 冗余 PUT、本地 DRAM arena 预留未在本轮消除。
- [ ] 默认 worker_parking=false 无稳态 StepBegin RPC；显式开启仍有原可选通知。
  单jetty共享、无row复用、非async scheduler限制均不变；发送SQ/SCQ已支持有界批量回收。

## 2026-10-21：shared2/3晚发IO的调度缺口

- [x] 已定位：原先只有首shared在Full发送，后继等本层GATHER_ONLY并确认前层消费，
  因此没有利用Full到后继层的完整掩盖窗口。新整网固定Full触发所有shared，不自动fallback。
- [x] 保留各层ready和组末APPLIED，组末检查所有层status；旧逐层ACK不进入新路径。
  自动后继复用现有Gather流水，Host回包源仍等最终CQE/POST_REPLY，计划仍等APPLIED。
- [x] Host生产Session/Pump、真实Store字节核对、普通Gather、直通PUT激活和ASAN/UBSAN
  已覆盖；不涉及真实URMA DMA、CCE编译或图可见性。另一路未提交的共享worker扩展在
  工作区做过兼容性回归，不作为本次调度提交的构建依赖。
- [ ] 设备编译和整网验收；须同时部署Pool、extension、普通/C8 OPP及框架，重新capture。
- [ ] 8槽容量上限明确为shared数×固定network groups≤8，超限拒绝而非降级。
  当前GLM三shared、BS32为6槽；扩容不属于本轮。
- [ ] CPU后继仍受context/CQE/POST_REPLY可用性约束，不承诺三层同时Gather或完全消除等待。
  性能需按新版CSV解释：后继first_seen继承Full到达时刻，queue包含内部排队。

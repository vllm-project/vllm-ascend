# GraphEx 组图与外部通信内存经验

## CopySFA 本地单测的图边界

`copy_sfa_mock_create` 在图外分配回包、完成标记和只读视图。它们由 fixture 持有，
使用固定设备地址，不注册外部通信内存。图内算子仍通过属性取得视图地址，不能把这三块内存
提升为 FX placeholder。普通输入、输出、generation 和 ticket 继续显式传递。

Host 先填充回包，再发布对应 generation。保持原有消费流与 ticket 依赖，同一物理槽要等前一代
消费者结束后再写。完成所有重放并同步后才能关闭 fixture。重建 fixture 或更新回包视图后需重捕获。
Host SDMA 库独立于这条单测路径，设备地址和复用时机由接入方管理。

## 2026-10-26：Scatter设备实现回退不改变图接口

MTE3双行安装和records双bank预取已因用户性能反馈撤销，设备头文件恢复首次收益
`ebb4b6f0b`；SIMD mirror、raw KV双缓冲及完整CopySFA→APPLIED依赖保持。
reply/completion仍由Pool写、AIV在原generation确认后读取，KV安装仍由install_bit指定
写者执行；mirror沿用原普通HBM、互斥窗口写者及下一轮LISSend的完整kernel依赖。
未改Torch/ACLNN/FX参数、隐藏runtime、注册VA/GVA、wire、stream或跨流Event。
撤销的是核内临时UB/事件实验，不释放或重建外部通信buffer，也不提前槽复用。
部署只重编C8 OPP，重启并重新capture；本机没有实际FX、VA/GVA和设备流验证，
服务器仍须检查外部buffer未进入placeholder及连续多轮消费/复用。

## 2026-10-21：远端直通删除本地 swapped payload，不删除计划元数据

框架仅在真实 `remote_shared`、packed C8、`put_transport=urma_read` 的绑定期跳过
逐层本地 MLA swapped-memory arena；`DSAHotDRAMStore` 仍持有原逻辑页表、block-id
与 durable 水位。不能把该对象整个置空，也不能用普通空 Tensor 冒充本地 KSC 源。
本地卸载、store-shadow 和 TCP 回退保持原 arena；metadata-only 误取本地 payload 报错。

删除的是不再被使用的 Host payload allocation，不是 producer HBM 或远端 Store backing。
PUT source/storage owner 与 export、隐藏 command/reply/completion 的 VA/GVA、写者和
寿命不变，仍覆盖完整图和在途 DMA；原 PUT_DONE、完整 ScatterSFA→APPLIED 与跨轮复用
边界不变。不新增 Torch/FX 参数、stream/Event 或图内分配；不更换已捕获源地址。
部署只更新框架 Python 并重启。源码核对没有新增外部 placeholder；本机无 vLLM/NPU，
真实 FX、producer 地址/注册 GVA、流归属以及 Prefill/跨满页多轮 IO 仍须服务器核验。

## 2026-10-21：Store交错内存与CPU亲和性分离

`--store-numa-nodes`只在Pool启动、首次预触和长期MR注册前对Host tmpfs backing设置
交错分配；CPU绑核和线程私有内存仍遵循原节点策略。所有Store reader继承同一策略，
不能在其它映射处再次改回单节点共享策略。只对新建backing设置，不迁移已注册/使用的页。
此功能不减少预触或MR总量，也不增加tmpfs/cgroup容量；节点列表必须在online和容器
允许集合内，失败不静默回退。wrapper单独启动默认local，profile工具默认0,1,2,3。

本次不增加Torch/FX参数、NPU注册地址、wire字段、stream/Event或完成信号。Store物理页
落点不参与图key；原command/reply/completion/APPLIED的写者、VA/GVA及跨轮复用不变。
Host页策略不是DMA/设备消费的同步，不改变CQE、PUT_DONE或完整ScatterSFA完成边界。
部署需重编Pool/wrapper并重启；不改OPP/extension/hcomm。源码检查未新增placeholder，
本机无Linux/NPU，不能生成真实设备FX或验证页分布、注册GVA及流；服务器须沿用原FX
参数、地址/流与多轮DMA验收，并通过numa_maps确认实际物理页分布。

## 2026-10-21：remote full 去除独立 resident storage

框架仅在KV分配/绑定期把full的逻辑MLA缓存改为完整packed KV的前缀view，不分配第二份
resident数据区；shared各层payload仍独立，不能因为复用选择计划就共享KV数据。full前向、
prolog及PUT仍消费原完整allocation和Indexer页表，不按resident块号读取或清零该view。
绑定期核对view与完整KV的实际data_ptr一致；通用resident块清零必须显式排除full别名。

PUT注册的是原完整producer allocation，不是缩短view；source owner/export的寿命仍覆盖
所有图与在途READ。容量改变后必须新进程、重新注册并重新capture，不能给旧图换存储。
command/reply/completion、generation/ticket、mirror写者和完整消费→APPLIED依赖不变，
不新增Torch schema、普通FX placeholder、通信stream或跨流Event。实际backend不得把原
完整source改为shadow Tensor；部署仅更新框架Python，不需重编Pool、extension或OPP。

本机只有CPU容量/真实Torch view的临时替身检查，完整vLLM回归因缺依赖未执行。未生成实际
设备FX图，也没有注册GVA/流轨迹验收；服务器须核对full producer地址/注册GVA与实际使用
一致，外部通信区仍未进入FX输入，并覆盖startup PAD、真实Prefill/PUT、动态B及连续replay。

## 2026-10-20：可选AICPU mirror支线的完成边界

新Torch节点仅接收普通rows/generation/ticket/mirror/index_status及可选copy_status，
隐藏context/reply/completion仍从同一connection或mock runtime取得，不能提升为普通
FX placeholder。mirror保持原HBM地址/完整行步长，index_status每请求64B独写，
新增状态不是外部注册区。捕获前显式加载同名JSON/so，binary及connection覆盖图寿命。

同流基线为CopySFA(update_mirror=False)→AICPU(copy_status=旧status)→APPLIED；
写者切换只发生在双方完成边界，AICPU错误回填原status。eager双流穿刺的index支线只能
传copy_status=None，计算流先发布input_ready，索引流等待后运行并发布index_done，
计算流在CopySFA后等待index_done再验收两份status；不能并发改写同一status cache line。
本轮SFA不读mirror，下一轮LISSend/回包复用仍要等计算和索引全部完成及错误门禁。

此双流目前只在独立eager单测，不自动接入整网，也不声称GraphEx已能并行两个mutable
mirror节点。后续图内接入必须补设备错误join并核对schema依赖，不能只靠graph返回或
经过时间。caller-owned Tensor必须存活至join后，普通同流kernel顺序也不替代AICPU
对DMA数据和mirror的显式cache维护。

本次没有新增注册VA/GVA或改变wire。源码已核对外部地址未进入schema；本机无CANN/NPU，
真实FX参数、设备VA/注册GVA、流归属/事件和跨轮重放仍待服务器核验。

## 2026-10-20：跨DU进程共享Host回包源区

同NUMA共享Gather不增加Torch/FX参数、NPU外部buffer、stream/Event或wire字段。
Host reply改为wrapper预分配文件中的固定区间，各进程VA可不同，原端口注册自己的VA/GVA；
帮助worker只按文件offset写同一物理存储，不传进程VA或URMA句柄。reply区间必须按实际
注册长度保留，不能沿用malloc的free，也不能在Session结束前munmap共享源区。

任务release→poll acquire只证明CPU payload段完成，不能替代DMA可见性或NPU APPLIED。
原端口仍是唯一SQ/CQ owner，全部payload、metadata之后才发布原最终generation；末条成功
CQE前不复用源区，NPU仍等原completion并在完整CopySFA之后确认消费。所有CPU参与者的
copy/ROI写在任务Done之前结束；上下文复用用包含epoch的原子领取，防止旧任务越轮。

本轮没有产生新设备图；静态检查schema/隐藏runtime未变，不等于实际FX、VA/GVA和流已验收。
本机Store/mmap/fork/Session回归不替代Linux真URMA注册、跨进程写入→DMA读取、多轮设备
消费和退出drain验证。部署仅更新Pool/wrapper及Host分析工具，不需OPP/extension/hcomm。

## 2026-10-20：CopySFA SIMD mirror窗口所有权

SIMD后端不增加Torch参数/FX placeholder、注册VA/GVA、stream或跨流Event，沿用原普通
HBM mirror完整行、stable row和行步长。4KiB窗口按query×subblock共8个lane交错独写，
仅headTile0参与；不同lane不能分别读改写同一窗口/64B行。mirror本kernel无消费者，
下一轮LISSend必须依赖整个CopySFA完成，不能以单个query或窗口结束当作APPLIED。
Pool completion之前不读取/预取header/records，只对completion维护原DCCI。

新增records/window UB与raw KV独立；窗口MTE2→V→MTE3以及bank复用保护不能删除，
也不能把索引MTE2插到raw队列ready事件之前，否则原解量化会等待无关输入。
SIMD编译分支必须同时关闭AIC索引写者和两AIV done/ACK，不能只关一端造成挂死；
`update_mirror=False`不初始化新增索引UB/事件，不发索引DMA，原数学/安装与全核收尾不变。
复用/退出前drain本lane全部写回，任何错误仍维持数学握手，统一status后走原APPLIED。

部署只重编C8 OPP并用新进程重捕获，不改Pool/extension/wire。静态核对schema和隐藏runtime
寻址没有新placeholder；本机无CCE/NPU，实际FX列表、VA/注册GVA、流归属、多轮可见性和
UB资源报告均待服务器验收，CPU解析/逻辑检查不替代设备正确性与流水/性能验证。

## LISSend的weights view不必先连续化

只读weights允许行间padding，Torch schema不变；extension从Tensor元数据读取stride，
通过ACLNN静态属性传入tiling。普通weights view仍是合法图输入，不是外部注册区域。
保留底层storage及offset，不能将stride值当成设备Tensor，或用脱离原storage的新指针
伪装Tensor；同一捕获图的shape/stride/地址必须稳定，布局变化须重建或重新编译图。

框架移除weights的contiguous后，须检查FX中weights路径没有重新插入连续化，并结合
最终设备时间线排除ACLNN/后端隐式重打包。源码检查或CPU FX只能验证前端边界，不能
代替设备编译与实际拷贝消除。query scale仍使用自己的紧凑布局，不与weights共享物理偏移。
没有新增注册VA/GVA、通信buffer、stream、Event或内存写者；原完整消费→APPLIED边界不变。
部署需匹配extension和C8 OPP，Pool/hcomm不变；实际FX、地址/流归属及多轮重放待服务器验证。

非连续weights还必须在OpDef输入上声明`IgnoreContiguous()`。仅放宽Torch连续性检查并
把stride传到kernel不足以通过ACLNN校验；漏声明会在kernel执行前被拒绝。不能使用
`AutoContiguous()`代替：它会先重打包Tensor，而静态`weight_stride`仍描述原view，可能
造成错误寻址。已部署stride版extension时，本项注册修复只需重编安装C8 OPP并重启进程，
不改变schema、外部buffer的地址/注册GVA、stream/Event、写者或复用边界。
源码检查不替代真实FX与设备时间线验收；仍须排除隐式连续化并核对原隐藏通信地址。

## LISSend完整输出融合：普通rows输出不等于通信buffer

LISSend新增的V、row_modes以及full/normalized rows均为普通caller-owned Tensor；
schema显式声明两个新输出的mutation并返回空。不能将它们包装成外部command的view。
算子内部各核从原rows/modes独立判定active前缀，normalized rows只供后续同流节点读取，
无需新增跨核屏障；CopySFA/GATHER_ONLY/APPLIED必须读取这个输出而不是原始PAD row。
非法输入不能标准化为合法全PAD，否则下游会清零status并吞掉错误；错误路径保留非法row
触发下游拒绝，并将索引清为-1，避免原生full SFA读取未初始化地址。
普通Tensor允许成为FX参数；command/reply/completion/context仍仅由原隐藏runtime定位。

捕获容量、generation、ticket、注册VA/GVA和完整消费→APPLIED复用边界不变，不增加stream/Event。
full/prepared/rows由每容量/selection group预分配并持有，PAD在kernel执行时处理，
不能将active B提升为Python图key或在回放时换地址。所有输出与输入/彼此禁止别名。
本轮只改LISSend末尾本地输出，不改变Dump/PUT_DONE/REFRESH或D生效时机。

部署匹配C8 OPP和extension并重建图，Pool/hcomm不变。新增真实LISSend测试可打印FX并
覆盖缩批/全PAD；本机没有CANN/NPU，实际FX列表、注册地址/GVA、流归属和连续重放
尚待服务器核对，Host schema/语法检查不能代替设备可见性或性能验收。

## 图外 Host MSTX 不等于设备执行区间

框架 `VLLM_ASCEND_DSA_HOST_MSTX=1` 仅在 remote target 图外准备、已有图 replay 的
Host 同步/提交和步末检查处记录 `stream=None` 的 Host 区间，不放入逐层 forward，
也不为计时新增 synchronize、Event 或 Tensor 读回。保留原有同步；长同步可能是在等
前序设备任务，不能据此认定时间花在 Python 或当前 MoE 内部。
区间结束不是设备完成，更不是 CQE/APPLIED。epoch 从 Host 读取，不读取设备 generation。
本次不改变 Torch/FX 参数、注册 VA/GVA、流及 buffer 所有权或复用周期；无新 FX 图，
本机静态/临时 Host 检查不替代服务器 MSTX 和实际设备时间线验证。使用说明在框架
`examples/dsa_demo/README.md`；部署仅更新框架 Python。

## 远端decode的Host验收与设备依赖分离

框架`remote_shared.validate`默认False；显式True或启用debug才执行ticket/status及
decode输入值的同步D2H验收。关闭时finish仅记账，不可将其视为设备成功证明。
不能随验收一起去掉设备completion、status/APPLIED传递、PUT_DONE/REFRESH、row复用
和捕获输入地址检查；这些是数据依赖或生命周期条件，而非纯诊断。
此次仅改图外Host行为，不改变Torch/FX参数、隐藏command/reply/completion的VA/GVA、
写者、流和复用周期。未生成新的FX图；本机无NPU，实际地址、流及去除中间Host等待后的
连续replay可见性仍需服务器核验。部署只更新框架Python，不重编OPP/Pool/hcomm。

## vLLM 0.23真实远端decode：延迟捕获与FULL图边界

`hbm_full_remote_shared`适配复用框架外层`ACLGraphWrapper/NPUGraph`，暂时跳过Dynamo
编译forward；不要与独立算子测试的GraphEx多流编排混为一谈。外部command/reply/completion
仍由C++ runtime隐藏管理，不新增Torch参数/FX placeholder；无新跨流Event。

真实Store未PUT、DU未BIND时不能执行startup dummy远端算子。先真实eager预热，再按精确batch
延迟capture。区别于启动预捕获，真实step捕获后必须显式replay一次才能消费本轮数据：
[CANN捕获只记录任务，执行模型才真正运行](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1alpha002/apiref/appdevgapi/aclcppdevg_03_1782.html)。
不能直接返回未执行的输出，更不能使用上轮status证明本轮完成。

generation为普通caller-owned INT64输入，每层独立存储、每step图外H2D。不能把多个层的
generation共用一个地址，也不能把Python epoch数值固化为capture时的常量。status同样逐层独立，
ordering ticket可以在同组顺序节点间复用。原注册runtime的命令槽由设备算子/Pool通信，
reply/completion由Pool写、ScatterSFA读；完整ScatterSFA后才APPLIED，下一轮才可复用。
普通mirror仍由组末ScatterSFA更新，下一轮LISSend读取；不改变既有cache-line所有权。

PUT/PUT_DONE、满块prewrite、REFRESH和检查均在模型图外；REFRESH之前必须消费完上轮图。
已捕获shape的scratch须保留到worker结束，不能缩批时释放；connection关闭后图不能再replay。
当前检查普通输入和attention metadata的指针/shape，防止使用旧buffer；实际VA/GVA和流归属
仍需服务器验证。此次没有GraphEx FX图，不能宣称通过了FX重写后的外部地址验收。

DP4时复用已有DP同步，不新增只有活跃rank才进入的collective。所有rank已预热且token数
一致才FULL，不一致或idle时一致退回eager；远端协议没有PAD请求，不能只为了凑graph shape
给它伪造请求。TP1/TP2分别绑定本rank的物理设备/EID/DU服务。延迟capture未计入启动KV
内存估算，必须留HBM余量。该流程已完成代码适配，NPU、多DP及连续回放尚待实测。

### 远端target跳过启动capture时，独立MTP图也要延迟捕获

远端target的`capture_model()`提前返回会同时跳过draft启动期capture。开放
`enable_mtp_graph`不能仅删除eager门禁，否则首次真实draft可能被启动期capture检查挡住，
或返回仅记录、尚未执行的图输出。独立GLM MTP3 wrapper现用`capture_at_runtime`：
每个key首轮执行正常预热，次轮capture后显式replay，随后复用；普通启动capture语义不变。
每轮调用前重新准备输入，不在预热后直接拿已被三步draft修改的buffer重复执行当前轮。

draft使用独立forward context与固定地址metadata，不携带`dsa_remote_runtime`。
DP继续使用既有draft模式一致性collective，idle rank也参与同key的预热/捕获/回放；
不得只在有请求rank上额外执行一次draft warmup或collective。
本轮不改变target注册command/reply/completion的VA/GVA、cache-line写者或复用周期，
也不引入新的Torch参数、FX placeholder、通信stream或Event。target的完整消费→APPLIED
边界保持不变。这里是外层ACLGraph，不是单测GraphEx；没有新增FX图可供本机验收。
Host检查不能替代实际设备地址、流归属、连续replay和DP/TP验收；延迟draft图须保留HBM余量。

## 真实模型ready旁路不进入图

框架`ready_shadow`有Host快照、D2H、独立mock创建与同步，只允许eager；配置初验和
最终capture检查均拒绝图模式。候选始终使用独立KV/mirror，不能将已被本地KSC更新的
Tensor当成候选前状态。隐藏reply/completion在seed完成后只读，close同步后释放，
不注册给Pool、不新增Torch参数或外部FX placeholder。精度错误在generate之后汇总，
不在TP层内提前退出。此模式没有设备FX图，不能宣称已验证整网GraphEx/GVA。

CopySFA的H64内部head tile仅扩大普通workspace；schema及隐藏runtime地址不变。
独立GraphEx单测仍须核对原placeholder检查、实际地址/流和完整消费后复用。
本地无设备，实际FX/设备地址尚未验收；部署需配套extension及C8 OPP，Pool/hcomm不变。

## 框架 Store 写侧穿刺不进入图

框架 `store_shadow` 在真实逐层 dump 位置复用 HBM 源页，包含阻塞 D2H/TCP PUT，
必须显式 eager；配置解析和最终图模式检查均拒绝 compilation/capture。local_all 默认路径
不增加 RPC，remote arena 只提供容量外观，不可伪装成本地 KSC 的可寻址 Tensor。
没有新 Torch Schema、FX 输入、URMA 注册地址、completion 或跨流事件；此阶段不创建 DU
connection，不能声称已检查远端整网 FX/GVA。源页当前流完成拷贝后才能继续覆盖 parity tail。
PUT_DONE 只推进 Store done，不推进 bound，也不等价于 NPU 消费确认/APPLIED。
后续把远端 Get 接入图时，仍需单独完成原有 placeholder、GVA、流与复用检查。

## Vendor Copy/SFA 参考的执行边界

`test/test_fused_copy_sfa_c8.py` 仅做 eager：源 KV 是普通 ready HBM 或显式
swapped allocation，参考四路径没有 URMA 注册地址、隐藏 completion 或新增 GraphEx 输入。
Copy→官方SFA在同一当前流执行，两者之间不插入 Host 同步；完整操作之后才验证或复用。
wrapper保留输入/output/workspace直到异步调用完成，两个新接口均为caller-owned且返回空。
不能将此测试直接视为 swapped Tensor 作为 GraphEx placeholder 已安全：后续接图仍须
单独检查 FX、真实源地址、流和存活期；尤其不能用编译器替换的 HBM 临时 Tensor
冒充 DRAM-backed 源。本次不改变既有远端图、注册 VA/GVA 或APPLIED协议。

该单测新增`remote`时仍限定eager：reply/completion由既有隐藏mock runtime持有，
Host在launch前写完整回包再写ready，kernel运行期间两者只读、不注册给Pool。
mirror是普通caller-owned HBM，kernel完成后才能重置或读取校验；mock close同步后释放。
Torch schema未增加外部buffer，未创建FX图或跨流Event；不能据此声称GraphEx或真实
URMA可见性已验证。参考fused扩展slots宽度仅影响普通输入shape/tiling，不新增外部地址。

## 共享 Store 的静止点 binding

共享模式只能在静止点更新绑定表。仍有 replay 在途时不得改写表项。

共享模式REFRESH/DRAIN是图外控制方法，明确包括设备同步、真实APPLIED快照D2H和
TCP ACK；不能放入forward，也不是常驻AICPU异步确认的替代品。DRAIN之后源页引用
才可释放；外部已捕获的图须停止使用后才能关闭connection。
源码schema未增加外部Tensor；服务器仍须检查实际FX列表、VA/GVA、流和跨轮地址。
本轮部署需Pool、Torch extension、C8 OPP配套，不涉及hcomm kernel。
业务实现状态与限制记录于[`mempool-issues.md`](../mempool-issues.md)，不在本经验中复制设计。

## 同 session 的链路性能对照

真实 LISSend＋ready CopySFA 穿刺采用两套隐藏 runtime：发送与 APPLIED 继续走真实
connection，CopySFA 走独立 mock。mock reply/completion 只由 Host 图外 H2D 写入，不注册给
Pool；真实 reply/completion 只由 Pool 写入。两套地址都不得进入普通 FX placeholder，
copy wrapper 捕获的 mock 地址必须存活到图销毁，不能在 capture 后切换数据源。
普通 mirror/KV/ticket 的依赖保持原样；mock 数据也必须满足完整安装与消费完成后才发布
APPLIED。图外等待真实 generation 并核对 install 计划后才能复用下一轮的网络槽。
首版一个 replay 的 layer×group 不超过八槽；否则预填后会发生图内槽覆盖。
实际 GVA 使用原连接日志，mock 打印未注册 VA；服务器需核对两区域不同、FX无外部
placeholder、流顺序与多轮一致性。新增图外读取仅需重编 extension，不改变 OPP/wire/hcomm。

同 session 的 LI＋SFA / LISSend＋CopySFA 对照保持相同 TND microbatch 切分
（第二段 actual_q 从4重新累计）、输入轨迹和执行模式。使用两个独立图，先运行完整基线图，
图外同步后再运行完整卸载图；同步不计入任一链，避免两个图的 replay stream 意外重叠。
同 session 不要求两个后端分配相同 stream ID，也不能用这个图外同步掩盖链内依赖错误。

基线用独立的完整历史 HBM KV、普通 block table 与 caller-owned 输出；LI TopK 到
SFA 的 tail 拼接放在图内，保留真实数据依赖，不提前做完 slots 或以重打包 oracle 代替。
它不读取或修改 command/reply/completion、generation/APPLIED；真实 Pool 仍只有一个连接。
普通 KV/slots 允许成为 placeholder，外部注册区继续由隐藏 runtime 持有。基线图检查
LI/SFA 节点数及无外部通信区，卸载图沿用原有 placeholder 检查。
两个图存活期间不更换外部 runtime；图执行完成、真实回包收齐后再回收资源。

此类测试变更不改注册地址、GVA、cache-line 所有者或跨轮复用规则；实际设备 FX、stream、
VA/GVA 仍需实机核对。msprof 按两条链的首尾节点配对、剔除 warmup 与链外 oracle，
既报告 kernel 时间，也报告完整链差值。固定执行顺序可能改变缓存状态，不能把同 session
当成消除了测试干扰。

链路测试固定 correlated/CopySFA 并默认运行上述对照，不改变原两图的外部地址和依赖。
APPLIED 目前仍为独立节点：它读取 CopySFA 的 attention/status、读写 ordering ticket，
在成功后更新隐藏 applied 区；不能仅删除调用而保留下一次 LISSend 对该区的读取。
如果后续合入 CopySFA，须证明所有安装、mirror 更新与 attention 已完成、错误不确认，
并保持下一轮 LISSend 依赖和跨请求 cache-line 独占；没有全核完成证明不能提前发布。

本文只记录可复用的组图约束、已观察的问题及排查方法，不承载业务协议或索引算法设计。
单个 AIV kernel 内的 V/MTE Event 与这里的图跨流 Event 不同，新增尾段前还需检查
[AIV 核内流水经验](aiv.md)中的双缓冲 Event 生命周期。

## caller-owned 输出转为下一算子的读写输入

外部 reply 的 wire 布局改变，即使 Torch schema 不变，也必须重建连接和图缓存。
CPU miss plan v2 增大了 reply stride/arena；新旧 OPP/runtime/Pool 不得混用。
routes 随现有隐藏 reply 地址传入，没有新增 Tensor placeholder。静态测试检查 schema，
服务器仍须用 `--dump-fx` 核对参数以及实际注册 GVA；mock 不替代 URMA 可见性验证。
协议细节维护在 [共享协议](../docs/remote_du_protocol.md)，不在本页复制业务布局。

CopySFA 的回包和 profile 由图外 fixture 持有。packed KV、mirror 和 ticket 仍显式作为读写输入。
业务设计与测试入口在[CopySFA文档](../docs/copy_sfa_mtp_c8.md)，这里不维护算法设计。

CopySFA 的 raw 双缓冲及 L1-ready 优化只改核内顺序，不改变 Torch/ACLNN 参数、外部
reply/completion/owners 地址、注册 GVA、图流或 APPLIED 依赖。completion 的就绪缓存
仅存于本次 kernel 的 AIV 对象，每次 replay 重新初始化；不能跨 replay 缓存旧就绪状态。
L1-ready 只是当前 tile 可供 Cube 消费，不是外部 completion/APPLIED，不能据此提前复用
reply、HBM victims 或启动下一轮读取 mirror。静态接口检查已覆盖隐藏地址不进入 schema；
实际 FX 参数、VA/GVA、流和多轮可见性仍需用服务器上的 mock/真实链路分别复核。

本地 hit/tail 双行 gather 仅修改上述 raw UB 的 MTE2 下发粒度；不修改 Torch/ACLNN
参数、隐藏 runtime、注册 VA/GVA、流或 APPLIED 依赖。静态接口回归仍检查外部区域
不进入 schema，设备 FX/地址核验沿用同一方法；部署只涉及 C8 OPP。

纯 miss 的 Scalar 快路径/双行 MTE2 同样不新增 FX 参数、workspace 或外部注册区域。
仍在已有 completion 确认后读取原 reply，Pool 为唯一回包写入者；本 kernel 消费期间
不得复用该 slot，APPLIED 继续依赖完整安装和计算结束。核内临时地址只属于当前 AIV，
不改变 cache-line 所有者或跨流依赖。静态 schema 回归与本机地址检查不能替代服务器
FX、VA/GVA、多轮 replay 验证；部署只需 C8 OPP，不需重编 Pool/hcomm/extension。

安装目的查址从 Load 后移至 Install 也仅改变核内顺序：复用 CPU 已发布的
ordinal/安装位和 records，不新增线协议、Torch/ACLNN 参数或 FX placeholder。
reply/completion/owners 仍由隐藏 runtime 定位，外部地址、写入者和复用周期不变；
L1-ready 不能充当 APPLIED。静态 schema 检查不替代设备 FX、注册 GVA 和跨轮复验。

CopySFA 无安装 chunk 的 raw 提前释放同样只调整核内 UB 生命周期；外部
reply/completion/owners 地址、注册 GVA、cache-line 所有者、跨步复用周期和 FX 参数
均不变。安装 chunk 与最终 drain 仍按原协议完成，不能用 raw 已释放代替 APPLIED。
本地 schema/流水约束回归不是设备 FX/地址验证；服务器复测仍需保持原有隐藏外部
buffer 及完整 CopySFA→APPLIED 顺序。只需重编 C8 OPP，不重编 Pool/hcomm/extension。

延迟完成的单测不要用一个额外AIV kernel来发布解锁信号：被测混合算子若占满AIV资源，
publisher可能无法启动。当前mock在图外用另一SDMA流发布，Host延迟只构造异步场景，
不是精确设备计时器。预置ready的mock支持GraphEx；延迟发布先限定eager。
mock地址未经过网络注册，不能据此宣称真实URMA地址/可见性已通过。

CopySFA 的本地 mirror/owners 已去掉逐 miss DCCI：本轮没有跨核读者，后续消费者必须
等待完整 kernel 结束，依赖独立 kernel 的退出发布。此次不改变 schema、FX 参数、流、
注册 VA/GVA 或 buffer 复用周期。GraphEx 不自动等于 SuperKernel；若后端将其变为
SuperKernel 子函数，需核对退出刷新是否仍成立，不能只用同流顺序替代这项检查。
服务器验证需包含无中间 Host 同步的多轮 CopySFA→LISSend，而不只是单轮 D2H 正确性。
CopySFA 回包 header 仅在本组 completion 就绪后首次读取，同一次 kernel 内 reply slot
不跨 generation 复用，因此仅保留 completion 轮询 DCCI。此规则也依赖独立 kernel 的
缓存边界；不能把多个 layer 融入一个长驻 kernel 后直接复用。外部回包地址仍由 runtime
隐藏持有，未增加 FX placeholder；实际地址、流和网络发布顺序仍须在服务器复核。

将预处理从消费算子前移到生产算子时，原来“只写”的输出 buffer 会变成读写数据依赖，
不能只改 kernel 指针：Torch schema、Meta 签名、ACLNN 输入/输出、kernel 参数顺序必须一致。
例如 LISSend 的普通 `attention_slots` 为 mutable 参数且返回 `()`；Consume 在 Torch 层
继续读写同一参数，在 ACLNN 层新增 `prepared_slots` 输入并保留输出，以显式表达读取关系。
`mirror` 同样是正常图内 Tensor：生产者只读，消费者更新，各层通过 view 定位。

这两类普通数据允许出现在 FX placeholder，不能因为需要保持依赖就把它们混入外部注册
command/reply/completion arena。后者仍由连接 runtime 隐藏持有；增加本地预处理不能改变
URMA 源地址、GVA 或资源归属。检查 FX 中生产→消费→计算→下一轮的依赖，确认读取的是
上一轮已完成的状态，而非尚未安装的数据。设备验证仍需核对真实地址与流，源码检查不够。

每请求的写入范围保持独占，跨轮复用发生在最后消费者完成之后；普通 MTE 写出的预处理
结果由后续 MTE 读取，不能添加针对外部 URMA polling 的整段 DCCI 来代替算子依赖。

## 问题结论

Remote Offload 的 staging 和 completion 是 Hcomm 注册给远端内存池的 NPU HBM。
远端通过 URMA WRITE 直接写入这些地址，因此发送端、内存池和消费端必须使用完全相同
的物理存储。

问题版本把 staging/completion 注册为 `GraphStep` buffer。Dynamo 将它们提升为 FX
输入，GraphEx replay 又为输入绑定了内部地址。现场地址证明两份存储不同：

```text
deviceControl       = 0x120073b80000
registeredCompletion= 0x120073c02000
callerCompletion    = 0x120092e02000
```

其中 `registeredCompletion - deviceControl = 0x82000`，正好等于 command 区域大小。
内存池和 AICPU 都在注册地址上观察到 generation 1/2 完成，但 AIV Scatter 轮询的是
GraphEx caller 地址，因此最终超时。增加 Event 或延长 polling timeout 都不能修复两份
地址之间的身份不一致。

## 实现约束

外部设备直接访问的 Tensor 不能作为普通 GraphEx placeholder：

- staging/completion 由 pool connection 持有，生命周期覆盖 graph compile 和 replay；
- FX 图只保存 `staging_region`、`completion_slot` 和 `staging_tokens` 三个静态整数；
- Hcomm 和 Scatter wrapper 在 capture 时从同一个、仍存活的 pool connection 解析真实
  Tensor view；当前成功路径要求进程内只有一个活跃 raw-pool connection；
- 每个 parity 的两个 group 使用独立 staging 区域；两个连续异步提交的 parity 也不能
  复用这些区域，因此当前共使用四个 staging region；
- completion slot 仍按 `(generation - 1) % command_slots` 映射；物理 slot 只按
  `parity×group` 分配，同一 parity/group 在不同 layer 上循环复用；
- 每个 parity/group 有独立 ordering ticket，保证上一层 Scatter 消费完
  staging/completion 后，下一层 Hcomm 才复用该区域；两个 group 不共用
  ticket，因此 Hcomm1 仍可与 Scatter0 并行；
- Hcomm 与 Scatter 共享 mutable ordering ticket，GraphEx 根据跨流数据依赖生成内部
  同步；当前 wheel 不显式调用存在 int/str lowering 问题的原生 Event；
- packed HBM、destination、count 和 swapped metadata 仍是正常图内 Tensor。

token-source SDMA A/B 不增加新的 GraphEx placeholder 或外部分配。AICPU 在远端 command
发布前，临时把当前 group 的完整 swapped source view 搬进同一个 caller-owned staging
region；组包读完后该内容即失效，随后才允许 Pool 用真正的 656B payload 覆盖。该模式
仍依赖四个 parity×group staging region 和 ordering ticket 的原有复用边界，不能为了
“只是临时 scratch”而跨 group/parity 共享区域。

staging 区域按 raw pool block 对齐：

```text
bytes  = staging_tokens * 656
stride = align_up(bytes, 128 * (1024 + 128))
region = parity * 2 + staging_group
offset = region * stride
```

completion 地址为：

```text
completion_slot = parity * 2 + staging_group
control + command_slot_bytes + completion_slot * 64
```

generation 必须映射到同一个静态 completion slot：

```text
generation = aligned_base
           + (step * layers + layer) * command_slots
           + completion_slot + 1
```

因此物理 `command_slots` 只需不少于 4，不随 layer 数增长。例如 78 层、
warmup=5、iterations=10 仍只使用 4 个物理 completion slot，但有
`15×78×2=2340` 个唯一 generation。只隔离单个 step 内的两个 group
仍然不够：warmup 和 iteration 会连续异步提交 parity 0/1 两张图，
所以四个 staging region 与四个 completion slot 都不能再跨 parity 共享。

AICPU 读取的 generation/ready 和 URMA 写回的 completion 都是外部更新的 HBM。普通
`volatile` 或 C++ acquire 只能约束编译器与 CPU 内存序，不能保证 AICPU DCache 看见远端
DMA 写入。提交命令前需要 clean+invalidate 本地写过的 completion cache line；polling
generation、ready 和 observed generation 前需要 clean+invalidate 对应 cache line。
AICPU 上复用 hcomm-a5 `UbConnLite` 已验证的 `dc civac + dsb sy`，不要改用在当前执行
级别可能不可用的 `dc ivac`。debug 路径
中的计时或日志可能偶然改变缓存行为，所以“debug 正常、普通路径卡住”应优先检查缓存
可见性，不能直接判定为时序问题。
完整的 AICPU 外部内存规则见 [`aicpu.md`](aicpu.md)。

普通 Hcomm 日志中的 `completion observed` 当前只对 `generation == 1` 打印；只看到一条
该日志并不表示第二个 group 未完成，必须结合 Pool 的 completion generation、AICPU
状态或 profile 判断。

## Graph 内部接口

Hcomm Graph wrapper：

```text
hcomm_kvcache_io_graph_out(
    packed_hbm, hbm_table, remote_table, sources, destinations, counts,
    ready_generation, generation, ordering_ticket,
    staging_region, completion_slot, staging_tokens, runtime_handle)
```

Scatter Graph wrapper：

```text
scatter_io_from_staging_c8_graph_out(
    packed_hbm, hbm_table, destinations, counts, ordering_ticket,
    staging_region, completion_slot, staging_tokens, runtime_handle)
```

两个接口均返回 `()`。staging/completion 不属于 FX 参数，也不增加新的 Tensor 输出。
`ordering_ticket` 只为编译器表达隐藏的外部内存副作用和跨流顺序，不能替代真实的
completion；AIV Scatter 仍必须轮询远端写回的 generation。

## 排查顺序

遇到“远端已收到命令、AICPU 已观察到 completion，但图仍卡住”时，按以下顺序检查：

1. 查看 FX Python 代码，确认 Hcomm 和 Scatter 节点齐全，且 staging、completion、
   command/control 没有成为 `forward()` placeholder；
2. 查看命名 scope，确认 Hcomm 位于 IO 流，Scatter 位于计算流；
3. 确认 Hcomm/Scatter 使用同一个 mutable ordering ticket，并在 lowering 后形成跨流
   同步；
4. 比对 pool 注册地址、AICPU `completionGva` 和 Scatter 实际轮询地址，三者必须相同；
5. 再检查 generation、completion slot 和四个 staging region 的 offset。只有地址身份一致后，延长
   timeout 才有诊断意义。
6. 多层回放要核对 generation 是否全部出现在 AICPU profile；不要用最后
   一个 completion slot 的当前值反推全部历史。

不要把“FX 节点和跨流边都正确”误判为“数据地址也正确”。GraphEx 可以捕获出逻辑正确
的双流图，同时为普通输入绑定 shadow buffer；外设仍会写原始注册地址。

## 预期流水

```text
计算流: LI0 ─ LI1 ─ wait0 ─ Scatter0 ─ wait1 ─ Scatter1 ─ SFA
IO 流:       Hcomm0 ───────── Hcomm1
             record0          record1
```

Hcomm0 与 LI1 重叠；单个 parity 内的双 staging 允许 Hcomm1 与 Scatter0 重叠，parity
隔离防止连续 replay 覆盖仍在使用的外部区域。Scatter1 返回后，同一
计算流上的 SFA 才能继续。

## 同一融合发送算子的 microbatch view

连接的完整 batch 与每次算子调用的局部 batch 不一定相同。切分调用后，数学 Tensor、
caller-owned 输出和 ticket 使用局部 view；layer/group、command slot 的解码仍须使用
连接的完整 generation 计划。不能因为局部 batch=16、局部 group=0，就把第二次调用
也发送到全局 G0，或把 generation=2 误认为下一层。

两次 TND 输入都要重置累计 query 长度；请求身份仍用原 request rows，不能重编号。
LISSend 的 TopK/command、reply/completion、SQ/CQ 继续由 runtime 隐藏持有，不进入 FX。
TopK 的 AIV 写址与 URMA 源 GVA 不变；每次调用写自己的 command slot、ticket 和
attention view，后续整批 Consume/SFA/APPLIED 完成后才允许按原规则跨轮复用。

本次双 LISSend 在同一计算流顺序调用，保持单 SQ producer；并行发生在远端 CPU 与
第二次 NPU 调用之间，不要求 NPU 双流。FX 应为每层两个同名 LISSend、一个 Consume/SFA/
APPLIED；必须用设备日志/地址及同轮 msprof 检查实际流和顺序，CPU 切片/解码单测不能
代替这些设备验证。普通 attention/ticket view 的图内更新不能被误当作外部注册地址传递。

数值失败的额外纯算子对照应放在 replay 完成后的图外校验处，并使用独立普通输出，
不能重放融合发送算子或写回新的 oracle 来“修复”当前步骤。只在失败时执行的诊断不会
进入正常 FX；已有 eager 链内检查仍明确属于诊断模式，不能用于性能准入。
诊断不得覆盖 command/reply/completion 或推进 generation/APPLIED；数据失败仍要退出。

## Graph 等价 eager 对照

排查 GraphEx 调度时，eager 对照必须与图共享算子粒度和外部内存协议，不能只保证数学
结果相同。当前等价 eager 也使用两个 BS16 LI、CPU DU graph-runtime、四个 staging
region、四个 completion slot、相同 generation 公式和 caller-owned Hcomm/Scatter
wrapper。它只不用 capture/replay。

普通 eager 不会解释图中的 ordering ticket，因此必须显式补齐两类真实 NPU Event：

- IO 流在 Hcomm 后 record，计算流在对应 Scatter 前 wait；
- 计算流在 Scatter 后 record，IO 流在同 parity/group 下一层或下一 step 复用 staging
  前 wait。

第二类依赖不能省略。仅有 Hcomm→Scatter 时，下一层 Hcomm 可能在上一层 Scatter 消费
完成前覆盖同一 staging；GraphEx 中这条边由同一 mutable ordering ticket 表达。等价
eager 与 GraphEx 的 msprof 差异因而应主要来自 capture/replay 和 Host launch gap，而
不是 LI 拆分、completion 分配或 staging 复用策略。

不要把跨 step 的 stream ID 交替当成图内双流证据。两个 parity 分别
`torch.compile` 时，后端可以为两张图分配不同的 replay/merged stream，于是同一类节点
可能按 `stream51,stream52,stream51,stream52` 交替。图内双流必须在同一个 replay 窗口
里证明 compute 节点与命名 IO scope 节点的 stream ID 不同；可先用
`test/graphex_dual_stream_probe.py` 的单图、四 delay 穿刺排除远端通信干扰。

### vLLM 0.19 与 0.23 的 GraphEx 多流差异

这里的版本号代表一整套随 vLLM 部署的 `torch_npu`/TorchAir/GraphEx 组合，不应只根据
vLLM 版本猜测接口。现场必须同时打印 `torch_npu.__version__`、实际 backend 入口和 FX
scope target。

| 部署栈 | 多流表达 | pass 实际识别的 scope | 结论 |
| --- | --- | --- | --- |
| vLLM 0.19 配套旧 TorchAir/GE | `torchair.scope.npu_stream_switch` | `air.scope_enter.default` | 旧样例可以直接复用 TorchAir scope |
| vLLM 0.23 当前栈，`torch_npu 2.10` 内置 GraphEx | 原生 `torch.npu.Stream()` 与 `torch.npu.stream()` | `npugraph_ex.scope_enter.default` | 必须使用 native stream；TorchAir scope 会被忽略并退化为单流 |

因此从 0.19 迁移到 0.23 时，FX 图里“看见 scope enter”还不够，必须确认 target 名称是
当前 pass 认识的那一种，并在同一次 replay 的 msprof 中看到两个 stream 及真实时间重叠。
本仓库的 remote 656 原型和双流 probe 均以 vLLM 0.23 的 native、隐式 Event 路径为准。
若部署栈变化，先运行 probe，不要把 0.19 或 0.23 的写法当成跨版本稳定 API。

该穿刺同时提供 `--execution eager` 对照。当前 `torch_npu 2.10` 内置的
`npugraph_ex` backend 使用原生 `torch.npu.Stream/Event/torch.npu.stream()` 表达多流，
其 pass 识别 `npugraph_ex.scope_enter.default`。不要在该 backend 下使用
`torchair.scope.npu_stream_switch`：后者生成 `air.scope_enter.default`，属于 TorchAir/GE
路径，新 pass 会报告 `No scope_enter node found` 并关闭多流。probe 默认使用新版 native
接口，同时保留 `--graphex-stream-api torchair` 复现旧 API 不匹配。
`torch_npu 2.10.0.post1.dev20260528` 的 native Event lowering 还会把整数 stream ID
传给要求 `str` 的 `npugraph_ex::tagged_event_record_on_stream`；上游 2026-06-08 版本已在
`replace_stream_event.py` 对三个 stream 字段显式执行 `str()`。因此默认穿刺不加业务
Event，只验证 GraphEx 是否生成两个 stream；`--native-events` 用于单独复现/验证该版本
问题。两种执行模式的 msprof 预期均为三次 compute delay 位于主流、一次 IO delay 位于
另一条流。若 eager 为双流而 native GraphEx 为单流，基础 runtime、custom op stream
继承均正常，应继续检查 GraphEx lowering；若 eager 也为单流，则优先检查 custom op
launcher 是否读取当前 stream，以及 msprof 的 stream 统计口径。

```bash
python test/graphex_dual_stream_probe.py \
  --execution eager --warmup 1 --iterations 5 --with-msprof
python test/graphex_dual_stream_probe.py \
  --execution graphex --graphex-stream-api native \
  --warmup 1 --iterations 5 --with-msprof --dump-fx
python test/graphex_dual_stream_probe.py \
  --execution graphex --graphex-stream-api native --native-events \
  --warmup 0 --iterations 1 --dump-fx
python test/graphex_dual_stream_probe.py \
  --execution graphex --graphex-stream-api torchair \
  --warmup 1 --iterations 5 --with-msprof --dump-fx
```

msprof 准入至少检查 `LI1.start < Scatter0.start`、Hcomm 与 LI 位于不同
stream，并报告 `Hcomm0∩LI1` 和 `Hcomm1∩Scatter0` 的重叠时间。
`A5AivDelay` 必须用 msprof 核对实测总时间；A5/Arch35 上
`GetSystemCycle` 按约 1000 tick/μs 换算，不能复用 C220 的 50 tick/μs。

## 构建与验证

### Pool 端并行不扩大 NPU 注册接口

Pool的POST_REPLY后处理仅由最终成功CQE触发：shared plan快照、索引commit、下一组控制对象
及索引预取不在本命令发送之前执行。worker的Done包含该阶段全部工作，发布后不再后台复制。
Gather完成标记仍先于设备消费确认；CQE不等于APPLIED。reply源区在CQE前保持只读，
context在后处理完成前不复用，后续GATHER_ONLY须等待快照就绪。
这仅隔离本命令的提前预取，不能保证不同context/服务之间无带宽竞争。
本次不新增Torch/FX参数、外部注册地址或stream，command/reply/completion的写者与
NPU完整消费依赖不变；本机Host回归不能代替实机FX、VA/GVA和URMA连续回包验收。
部署仅重编Pool，不需重编NPU算子、extension或hcomm。

可选`--du-reply-segments 2`将Host gather与payload发送重叠，不新增Torch参数、
FX placeholder、注册VA/GVA或stream。worker只在完整连续段填好后release发布进度；
poll acquire确认所有参与请求后由同一SQ提交非SIGNALED WRITE，各已提交源区保持只读。
所有payload提交、records/routes完成后才发送metadata和strong-placement的最终generation
WRITE，只有这一条SIGNALED。不能把段就绪当成NPU可消费或APPLIED，也不能只凭
SIGNALED推断前序WRITE可见；跨post调用的最终有序发布仍须真实URMA验证。
Host注册源区直到末条CQE才可复用；正常退出时已发送前段的命令须完成尾部提交和回收。
异常中断而没有可确认的最终CQE时，不允许释放源区后重连。
NPU仍在原completion确认后读取原reply，完整ScatterSFA/APPLIED和跨轮复用约束不变。
本次没有修改设备schema或图，源码确认外部buffer未增加FX输入；开发机无NPU，
实际FX参数列表、注册VA/GVA、流归属和跨轮可见性尚需服务器沿用原验证流程检查。
部署只重编Pool；操作与计数口径见`test/urma_mock_pool/README.md`和`docs/remote_du_overlap.md`。

Pool DU 使用末条 SIGNALED 回包链时，SIGNALED 本身不提供 placement 屏障。当前采用配套
Host Hcomm 的有序设置：payload/metadata 为 relax placement，末条 generation WRITE 为
strong placement，全部启用 completion ordering。单 SQ owner 一次提交整链，各组独立
cookie；末条成功 CQE 之前不改写任何源区、不释放 context。只有 WRITE 时不把 READ/atomic
fence 当成替代品。部分 post 失败或错误 CQE 不能作为已 drain 的证明，也不能继续重连后
释放注册源区。详细状态机与指标口径见 [Pool 生产文档](../docs/remote_du_merge_sibling.md)。

此优化的 cache-line 所有者不变：Host worker 写 payload/records，经原有 release/acquire
交给 Poll 后停止改写；Poll 写 header、提交 DMA；远端 DMA 写 NPU reply/completion，AIV
按原协议观察 generation 后读取。同 request/layer 的复用继续受 Commit、APPLIED 和
NPU ordering ticket 约束。没有新 Torch/FX 参数、注册区或流变化；客户端无需重编。
CPU WQE/状态机测试不能代替设备上的 strong-order、实际 GVA 与多轮可见性验证。

Pool 的两个 CPU 命令上下文使用两个独立的 Host 注册 reply 区间；NPU 目的地址仍由
原来的 command slot/generation 解析，不把这两个 Host 上下文编号传入 Torch schema。
单 SQ/CQ owner 用本地唯一 cookie 匹配每次 WRITE；chunk 源区在 CQE 之前不能覆写。
不同命令可以乱序完成，但只能发布本命令的数据完成标记；同 request/layer 的下一轮
还必须等 CPU 索引提交并满足原有 APPLIED 契约。CPU Commit 不是 NPU 消费确认。

此改动不改 NPU buffer 地址、FX 参数和流编排，仅需部署 Pool；服务器仍须用原来的
FX placeholder 检查、VA/GVA 日志、多层多 replay 验证，不能以 CPU 乱序仿真代替。
实现与实验矩阵属于 [Pool 性能文档](../docs/remote_du_performance.md)，不在经验中复制。

Pool 去掉性能打点时也不要顺带改 wire 布局或重新分配 NPU buffer。当前无打点基线保留
Response 的计时字段并填 0（未采集），删除的只是 Host 侧采样；command/reply/completion
地址与 FX 参数不变。CPU 热路径的合法性检查可以针对可信输入移除，但 busy/APPLIED、
worker 发布/回收和 CQE 后复用属于数据依赖，不能当作防御性检查一并删除。

G0/G1 重叠诊断应使用同一 Pool 时钟记录接受命令、completion 提交与 CQE 观察，
不可把 Pool CQE 时间视作 NPU Consume 已观察完成，也不可直接与 msprof 绝对时刻相减。
Host 本地预分配的诊断记录无需注册、无需进入 Torch schema/FX；只在 Poll 停止后输出。
组级重叠可以排查服务是否串行，不能替代 NPU 端实际流归属与计算重叠验证。

### Pool 乐观索引提交与图依赖

Pool 可以在回包后提前提交 CPU residency，但这不证明 AIV 已安装、SFA 已消费。
适用前提是同一 request/layer 的下一轮 LISSend 依赖上一轮 Consume/SFA 完成；
不能通过提前提交 CPU 索引绕过 ordering ticket、NPU APPLIED 或外部 buffer 的复用依赖。
当前仅将重的索引提交移出下一轮 DU 入口，保留 APPLIED 的一致性检查，不改 FX 参数、
注册地址、流归属和 CQE 顺序。仅改 Pool 不要求重编 NPU；服务器仍须用原 FX/地址检查
及多轮正确性验证确认该串行前提，不能将本地 CPU 单测当成设备验证。

### runtime 内部可选设备计时

LISSend Consume 的 `[layer,batch,8]` 计时记录由 connection 的 arena 持有，context
只保存固定地址；不能为了取回诊断值，把 profile Tensor 加到 graph 输入或输出中。
每请求通过 MTE 写独立 64B，Host 在原有逐步校验同步后 D2H，再复用下一步；不让不同
AIV 用 scalar cache-line 回写共享诊断区。远端不写此区域，completion/command 的
ownership 和同流依赖不变。关闭 profile 时不采集新增阶段时刻，也不写记录。

图外解析可选 profile 前先检查业务 status。不能把 kernel error、generation 错配、
时间戳倒退统一解释成“profiling 数据坏了”；失败时同时保存原始 status/profile 与预期
generation，并报告具体 layer/group/request。这样也能区分接口升级后的二进制混装与
真实的读写顺序问题。只改善 Host 诊断不改变 profile 的单 AIV 写入、链外 D2H 读取和
跨步复用边界，也不新增 FX 参数或设备同步点。

### 可写 layer view 与编译器生成的 TensorMove

LISSend→CopySFA→下一层 LISSend 之间看到 `aclnnInplaceCopy_TensorMove`，不等于
Python 传参执行了显式 H2D/D2H。普通 HBM Tensor 的 mutable schema 会经过功能化；
当可写参数是跨层大 Tensor 的切片，尤其叠加 dtype view 时，后端可能生成临时结果和
回写。不能只凭 kernel 名称将三个 TensorMove 分别认定为 KV、mirror、ticket。

检查可写 view 时遵循以下原则。

- 每层的 KV、mirror、ticket、routing 和输出各自独立分配，用 tuple 传入图；仅把
  原大 Tensor `unbind` 成 tuple 仍共享底层 storage，不能达到相同效果。
- CopySFA 的 FP8 KV 布局在图外准备，图内直接传最终 dtype/shape 的 Tensor。
- 保留真实 mutation schema、显式 ticket 与 APPLIED 顺序；不能靠删除 alias 注解
  或无条件裁剪 copy 节点来消除必要依赖。microbatch 内部 ticket/routing 切片仍保留。

本地 CPU PyTorch 2.10 的简化 AOT 对比中，旧版出现 dtype view 与 `select_scatter`，
独立逐层输入消除了这些节点；这不是服务器 GraphEx 已消除全部 TensorMove 的证明。
服务器需要同时核对最终后端图和 msprof 中 copy 的输入 shape/字节数。前端 FX 早于
reinplace/decompose，单看 `--dump-fx` 不能确认最终不存在 copy。

此修改不改变流编排，普通可写 HBM 在同一流按 LISSend→CopySFA→APPLIED 顺序使用，
跨 replay 保持各层状态。reply/completion/command/owners 仍由 connection 持有并隐藏于
runtime；FX placeholder 检查仍必须通过。不修改 wire、C++ schema、OPP 或 hcomm，
更新 Python 后用新进程重新编图即可；硬件地址与后端 copy 消除效果仍需服务器验证。

### CopySFA 内部索引流水的外部地址约束

稀疏索引流水只新增内部 UB/Event，不新增 Schema 参数或注册区。Pool仍写 reply和
completion；CopySFA只在观察本组 generation 后读取 reply，每请求 Q0/subblock0
独占 mirror/owners 更新，其他 query 使用 prepared slots和miss plan。
同一cache line不得混用旧 Scalar GM写与新 MTE3写；外部仍等待整个 CopySFA及 APPLIED
后才能消费新映射或复用 reply slot，不能把 owner 的局部完成当成整组已消费。

编译选项切换需新进程部署 C8 OPP。Schema/流编排未改不代表已完成设备验证：
服务器仍须核对 FX 没有新增 reply/completion/owners placeholder，确认实际地址、
GVA及 LISSend→CopySFA→APPLIED 依赖不变；本机无 NPU，不能代做此项验收。

索引patch改为双缓冲、解除核内MTE3→MTE2后，上述外部完成边界仍不变。最后两份
patch必须回收，status前保留原MTE3→S，不能把“索引写回已提交”当作APPLIED。
没有新Schema、placeholder或外部地址，Pool/hcomm不用重编；只部署C8 OPP并重新起
进程，实际FX/VA/GVA及多轮设备验证仍由服务器完成。

块级索引模式2同样只修改核内 UB/Event。写回过程中 mirror/owners 可能暂不一致，
不能提前运行下一次读取它们的 LISSend；仍以完整 CopySFA→APPLIED 为对外完成边界。
模式切换不改变 FX 参数、注册地址或流编排，服务器 GraphEx 验证仍检查上述不变量。

模式2双AIV将每请求mirror/owners写入归属改为两个互斥、DMA块对齐区间。外部地址
和所有Tensor/Schema保持不变，reply仍由Pool写入并受generation保护；索引写者仅为
本请求Q0的两个subblock，完整CopySFA收尾与APPLIED之前不得读取中间状态或复用回包。
没有新跨流Event/FX输入，部署仍仅C8 OPP；静态接口回归不替代设备FX、VA/GVA及多轮验证。

模式2的mirror前瞻只改变核内MTE2/V下发顺序，加载的仍是本请求已分配的本地索引表，
不是提前读取URMA reply。reply依然在completion之后读取；隐藏地址、两AIV写入区间、
FX参数及完整CopySFA→APPLIED依赖均不变。新增事件属于核内bank加载，不是图跨流事件。

可选AIC索引输入中转只经SSBuffer传描述、L1搬运数据，不新增HBM mailbox或FX参数。
Pool仍是reply写者，AIV确认completion后才授权AIC读取records；AIC写的是本kernel
的两个AIV UB，不直接修改mirror/owners。HBM索引写入归属、下一轮使用边界及完整
CopySFA→APPLIED保持不变。部署仅C8 OPP；静态schema检查不替代设备FX/VA/GVA与多轮验收。

AIV两阶段索引输入不引入新参数或注册地址：只提前读取本地owners，Pool写入的reply
仍在completion后读取。mirror/owners写者仍为本请求Q0的两个AIV互斥区间，下一轮
LISSend及buffer复用仍等待完整CopySFA→APPLIED，不以预取完成代替消费完成。
FX参数列表、VA/GVA和流编排不变；部署仅C8 OPP，服务器仍需检查真实图与多轮状态。

AIC两阶段搬运只把核内SSBuffer描述区由64B扩为128B，不新增HBM控制区、Schema参数
或FX placeholder。owners是上轮本地已完成状态，可提前读；records仍由AIV观察completion
并解析有效范围后授权读取。AIC只写原AIV UB，不直接改mirror或提交APPLIED；两次
输入ready及索引写回都排空后才可跨请求复用。部署仅C8 OPP，Pool/hcomm/extension不变。

CopySFA模式3不增加FX参数或HBM控制区：AIC通过原runtime定位reply/completion/owners，
普通mirror沿用原mutable参数。单请求索引写者改为Q0的单AIC，AIV不再写同一表，
不同请求必须保持cache-line独占。核内SSBuffer的done/ACK只保护结果复用，不是APPLIED。
Scalar GM写沿用独立kernel退出发布；实际后端若融合为SuperKernel，需要重新审计。
服务器应核对原FX隐藏地址、VA/GVA和流依赖，再验证无中间Host同步的跨轮LISSend读取；
只通过重复相同records的mock幂等测试不能证明无stale read。部署仅C8 OPP。

CopySFA模式4同样不新增FX参数或外部注册区，只把核内索引写者分配到互不相交的64B行。
mirror仍是原mutable参数，reply/completion/owners仍走原隐藏runtime地址；不是将其
作为普通placeholder重新交给图编译器。清旧通知/结果ACK只保护本次核内旧owners读取
和SSBuffer复用，不能作为外部APPLIED，也不能提前释放staging或开始下一轮LISSend。
需要在服务器检查FX参数、原注册地址、LISSend→CopySFA→APPLIED依赖，以及无Host同步
的跨轮索引读取；本地模型通过不代表真实缓存发布已通过。方案见
[混合索引](../docs/copy_sfa_index_hybrid.md)，本文件只记录组图约束。

### CopySFA v3去owners后的部署与地址检查

以上CopySFA模式0–4现为历史经验，代码保存在 `wzh/dev-with-owner`。
v3不增加Torch schema参数：reply/completion/context仍为隐藏runtime地址，
mirror是原caller-owned可写HBM Tensor，generation与mutable ticket仍显式保留。
CPU初始化owners只用于Pool建状态，不再对应一份NPU owners。

新镜像写入者只有Q0/subblock0，写回64B行按请求独占；其它query不读取更新中的mirror。
外部复用仍依赖完整CopySFA→APPLIED→下一轮LISSend，不能因mirror提前更新而拆掉此依赖。

源码审计只能确认参数设计；服务器仍须检查真实FX placeholder列表、注册VA/GVA、
LISSend/CopySFA所在流、ticket依赖和跨8槽多轮复用。只跑幂等mock不能证明远端可见性。
业务设计与命令维护在[稀疏mirror文档](../docs/copy_sfa_mirror_patch.md)，不放在本经验中。

### CopySFA：AIC mirror更新的组图边界

mirror写者改变不等于可以隐藏其图内副作用：它仍是caller-owned可写Tensor，
后续LISSend必须依赖整个CopySFA完成，而不能依赖核内SSBuffer的done。
reply/completion/context仍只能通过runtime属性绑定，不能提升为FX普通placeholder。
SSBuffer结果仅在同一AIC/两AIV间传递error/profile，两ACK收齐后复用；不新增外部注册区。
若已部署v3，此改动仅更新C8 OPP及Python profile v4解析器，用新进程重新capture。
静态签名不变不能代替实机FX、VA/GVA、流归属及跨轮索引可见性检查；
尤其不能把独立kernel退出的发布假设直接套用到未来的SuperKernel内部调用。

纯AIC索引更新扩展到同核后续query时，外部完成边界不提前：下一LISSend/APPLIED仍须等
完整CopySFA。只后移核内SSBuffer done/ACK到owner最后query，不增加图节点、Tensor参数、
注册VA/GVA或跨流事件；不得把内部query收尾当作可复用reply的许可。
静态schema约束不变，实际FX和跨轮可见性仍需服务器复验。

### 可选索引写者与共享层静态计划（2026-09-18，待实机）

ScatterSFA新增普通静态属性`update_mirror`，默认True，不是设备通信buffer。
False必须同时关闭AIC索引写者和AIV索引结果done/ACK，不能仅关闭一端。
该属性不取消completion观察、KV安装或raw UB的MTE3复用保护。
当前schema仍保守声明mirror可写，避免同流读写依赖因属性分支丢失；不返回alias。

本轮没有新增外部地址、stream或注册buffer参数；reply/completion/context继续隐藏。
共享层策略在capture前冻结，不能修改已捕获图的属性来更换索引写者。
框架自动计划只描述依赖，不能证明实际设备多流/地址/计划复用已正确实现。
本机缺少设备，实际FX参数、VA/GVA和replay检查尚未执行；应运行单测GraphEx入口并核对
placeholder继续不含reply/completion/context/owners，且mirror仍是caller-owned原地址。

### 框架residency完整行宽（2026-09-20，待实机）

mirror的token容量C不等于实际行宽W；框架可能在完整连续行中保留metadata/padding和
额外dummy row。LISSend/CopySFA从shape取得W写入tiling，使用`row*W+token`寻址，
不窄切`[:, :C]`后contiguous，不分配第二份mirror。每行要求64B对齐，更新只落在前C项。
这是普通caller-owned输入/输出布局变化，不新增外部注册buffer或FX placeholder。
command/reply/completion仍由原runtime持有，唯一写者、完整CopySFA→APPLIED依赖和
复用周期不变；dummy row的存储支持不能代替设备padding query分支。

部署须匹配C8 OPP和extension，重建进程与图。已有单测可用`--padded-mirror`验证
未覆盖metadata/padding/dummy row，并用GraphEx核对真实FX、地址、流及连续调用；
本机无设备，上述FX/VA/GVA及可见性尚未验证。Host共享计划改造没有更改设备wire。

### LISSend逻辑TopK的双消费者

可选`logical_topk`是caller-owned普通HBM输出，Torch schema声明独立mutation并返回空，
ACLNN也声明输出；不得用注册command的Tensor view返回给框架。旧调用传None时不分配
临时输出，新调用在图外预分配。每query只有一个AIV写该输出；同流full SFA依赖算子完整
结束后读取，下次复用须等消费者完成。它与shared prepared slots不是相同的地址语义。

新增输出复用查mirror时的token UB，由MTE3写出，与原slots写出共用末尾MTE3回收；
不新增MTE2、URMA传输或Event。外部command/reply/completion的VA/GVA、写者、APPLIED
与复用边界均不变。联合测试通过普通参数传入逐层输出并保留原FX外部placeholder检查；
本机无NPU，实际FX、地址、流归属与连续replay尚未验证。部署须配套C8 OPP和extension。

### selection-group整网eager接续的外部内存边界

v5拓扑与binding由connection隐藏runtime持有，不能变成普通Tensor placeholder。
command由LISSend/GATHER_ONLY同一计算流的单SQ producer写，Pool读取；reply/completion
由Pool写、ScatterSFA读；APPLIED独占行由组末设备节点写，后续发送读取，Host仅在静止点快照。
metadata/payload仍先于completion发布，不能以Host CQE替代设备消费完成。

框架首轮仅eager，逐层ticket/status D2H检查后继续；GATHER_ONLY隐式确认前层完整消费，
下轮DU/图外DRAIN捎带组末APPLIED。REFRESH前需所有组完成，ACK后才能改隐藏binding。
没有新增通信stream，不把新增逻辑TopK输出包装成外部command的alias。
本轮无FX图，不能声称已验证GraphEx placeholder、实际VA/GVA或图内复用；解开图门禁之前
仍需按本文核对完整FX参数列表、真实注册地址、流和跨层/跨replay依赖。
协议与业务流程放在`docs/shared_placement_review.md`，本节只记录可复用内存约束。

### 多DP/TP连接配置仍在图外

单机物理NPU→EID/DU端口表在worker绑定阶段解析，并与当前逻辑设备的HCCP inventory核对。
DP/TP rank不作为设备ID，`ASCEND_RT_VISIBLE_DEVICES`重排不改变表的物理索引。
每worker独立进程、一个connection及隐藏command/reply/completion/APPLIED；相同generation
值可在不同connection出现，但不得共享注册区或residency。Store仅共享服务，handle/水位
仍按worker namespace隔离。未新增Torch参数或跨rank通信Tensor，也未新增跨流Event。
当前只开放eager；因此本地无FX图可验收，不能把配置校验当作GraphEx/GVA已验证。
后续组图仍需逐rank检查实际地址、FX参数和完整消费后复用，不能只检查rank0。

### 双机独立Pool的配置边界

双机各自使用本机Pool时，图外配置按节点分别加载，`node_count`只用于本机设备数校验，
不能进入Torch schema或变成通信Tensor。两机物理device ID可重复；选址依据仍为本机
HCCP inventory/EID，DP rank只作身份，不替代物理卡号。每worker继续独立持有connection
和原注册command/reply/completion/APPLIED；不跨节点共享句柄、GVA或图，不新增Event。
配置适配不改变FX参数、实际注册方式、流或完整消费后复用边界。源码范围未改设备接口；
本地只验证Host配置/启动，双机真实地址、DP同步及连续replay仍需实机逐rank检查。
运行命令放在框架仓`examples/dsa_demo/README.md`，不在经验文档复制部署方案。

同机每NUMA独立Pool时，物理卡条目可覆盖Store endpoint；选址在worker绑定及首次PUT
之前完成，CREATE/PUT/PUT_DONE与DU BIND必须使用同一个Store实例ID和handle。
NUMA内存策略只影响Host backing的分配，不改变NPU注册地址、图内参数或完成语义。
策略建立先于PUT首次触页，DU继续只读同一backing；不在replay期间迁移页或切换Store。
源码接口无新增FX输入；Host回归不替代Linux实际页落点、逐rank地址和多轮设备验证。

### 固定连接容量与活跃batch必须分开

首次batch同样可能重排，不能把batch位置当成pool row。BIND/REFRESH的全量快照
始终按稳定row排列；候选长度按本轮rows查询PUT_DONE水位，不能直接逐位置比较。
此Host绑定修复不改query排列、图参数、注册地址或流依赖，仍在capture/replay之外执行。
本地Host诊断不代替设备地址、真实图和连续回放验证。

离线BS32连接缩批时，注册command/reply/completion/APPLIED的地址、容量和generation
解码步幅不变；算子caller-owned输入、status及workspace只按本次活跃batch访问。
CopySFA收尾不能按`ctx.init.batch`写status，否则32→16/1会访问未提供的generation和workspace。
row是稳定身份，batch位置可以重排；已退役row的APPLIED必须保留，图外REFRESH用全row快照
确认旧plan，不能依赖下一轮已经消失的请求来捎带确认。
写者、读者及cache-line归属不变；注册区只在整条连接DRAIN之后释放，不随请求结束回收。
当前改动仍限eager，未增加FX参数/跨流Event，暂无FX图和实际VA/GVA可验证；
不能把Host shrink回归通过宣称为GraphEx地址稳定性验收。

## Pool步间休眠的图外通知边界

可选`worker_parking`只在模型forward下发返回之后，通过已有TCP发送Host步号和网络组
最终generation；不要放到prepare_decode的重型Host准备之前，也不要为通知读取generation
Tensor或加入设备同步。STEP_BEGIN不是Torch算子，不进入capture/replay，不新增FX参数。
边界generation必须复用连接的固定groups/period和当步实际batch计算，不能把selection group
当成网络G0/G1，也不能假定最后一个模型层必定发远端命令。

CPU gate仅由poll写、主worker/helper读，CPU私有，不注册给URMA。所有context结束最终CQE、
commit/POST_REPLY后才休眠；真实命令先到必须兜底唤醒，不能依赖尚未返回的Host forward
一定及时发TCP。休眠不替代设备APPLIED，原staging/completion/control地址、GVA、流和Event
复用条件保持不变。默认关闭；部署更新Pool、extension和框架，不需修改OPP/hcomm。
本机仅核对图外调用位置及未新增Tensor/schema；无NPU环境，实际FX、VA/GVA、流归属仍需
服务器验收，不将CPU/socket测试表述为GraphEx可见性验证。

## Host KV backing 的 THP 边界

Store的可选`--store-thp madvise`仅在图外改变Host tmpfs KV源映射的VA对齐/THP提示，
写侧在首次PUT前设置，DU只读同一个backing。它不替换URMA command/reply/completion，
不增加Torch/FX参数、GVA、Event或stream；NPU不持有这个CPU源映射的地址。
REFRESH仍遵循静止点与lease，不在活跃Gather中切换映射，THP也不能替代PUT_DONE/APPLIED。
此次没有新的FX图；源码接口未变不代表设备验收，服务器仍须确认原注册地址、流依赖
和多轮回包正确。部署重编Pool/wrapper，不需要OPP/extension/hcomm。

## 框架 FULL 图回退诊断的日志前提

框架 demo 曾将外部 `VLLM_LOGGING_LEVEL=DEBUG` 强制覆盖为 INFO；Ascend logger
又可能因为先安装 FileHandler 而跳过 console 和 namespace level 初始化。
因此 CONNECT/PREWRITE 不出现不能直接推断未建链或未 PUT，也没有通用的 rank0 限制。
修复后在进程启动前设置 DEBUG，按 rank/epoch 关联 `DSA_GRAPH_GATE`、
`DSA_GRAPH_DISPATCH` 与 `DSA_SHARED_GRAPH_REPLAY_BEGIN/REPLAY`。
本地 FULL 经 DP 协调降为 NONE 与本地 gate 拒绝应区分；warmup/capture 也会执行
Python forward。流号变化本身不是不重放的证明，wrapper bypass 也可能是嵌套模式不匹配。

这些日志仅在 Host，读取现有 CPU metadata，不新增 Tensor 回读、设备同步或 FX
placeholder。DEBUG 中不要打印设备 Tensor 的值，其 repr 可能隐式同步；shape 可直接读取。
此次不改注册 VA/GVA、stream/event 或 buffer 生命周期，源码 diff 无图参数变化；
没有本机 NPU/FX capture 验证，实际图重放和流归属仍需服务器日志及 profiler 核验。
具体运行方式、原因字段及性能注意事项见框架仓 `examples/dsa_demo/README.md`。

## 远端 FULL graph：同容量覆盖动态真实 B

此前按active B切Tensor前缀、以`(BatchDescriptor, active B)`缓存图的实现已替换。
模型与远端算子均保留原生dispatcher选择的容量，图key只使用BatchDescriptor。
图内将普通row_modes的PAD行映射为`req_pool_entries=-1`；有效请求必须在前，PAD在后。
每次kernel执行才读这份设备输入，AIC/AIV一致缩小本次数学工作量，不改变launch核数、
workspace分配和captured Tensor shape。不能将这一步换成capture时的Python active B分支。

LISSend不为PAD写command、不查binding/APPLIED/mirror；CopySFA不为PAD初始化核间流水、
不等completion、不安装KV或更新mirror，PAD attention/status写零。GATHER_ONLY/APPLIED
同样只处理真实前缀；全PAD调用无SQ/外部状态访问。部分group回包仍按原协议真实请求数
组织，Pool无需理解PAD。真实请求的generation、ticket与完整消费依赖不能省略。

连接的groups/period、注册地址、VA/GVA和稳定row容量不随active B变化。图容量可以大于
最初真实B，但多出的组必须全部PAD，不能读取其generation对应的外部槽。
已捕获的每容量/group/layer普通buffer持续持有；generation图外H2D，PAD rows由图内
固定shape操作更新。没有新增Torch schema参数、外部FX placeholder、stream或Event。
PAD输出的局部初始化必须在数学UB/Event建立前完成；正常流水不添加全核PAD屏障。

已建链并预热的idle rank可重放相同容量图；从未建链的idle仍eager，不为启动dummy创建
远端连接。Indexer/KV写入沿用原生slot=-1的PAD语义，不能按capture时真实token数切片；
o_proj/MoE集合通信不省略。row退役、REFRESH/DRAIN规则不变，仍不支持新请求/row复用。

本次需部署框架、extension、普通AIV OPP和C8 OPP，旧图与旧进程不可继续使用；
wire/Pool/hcomm不变。本机只完成Host及源码检查，未执行CCE/NPU、实际FX参数列表、
注册地址或跨流验证。服务器需按`docs/dynamic_batch_graph.md`覆盖B变化、G1消失、
零active及H32/H64，并核对原隐藏注册地址和完整消费后复用；临时Host替身不算设备验收。

## 2026-10-20：GATHER_ONLY固定MiB流水的发布边界

仅将Pool的GATHER_ONLY分成token均衡的小段，不改Torch schema、FX参数、wire、NPU注册
VA/GVA、stream/Event或原completion地址。每context仍持有完整Host注册reply，冻结的
records/page源在全部worker及DMA结束前不可变。每段由全部worker写互斥token子区间，
各自独占CPU进度cache line，release后不再改写该子区间；poll acquire全部进度后才提交
这一段的非SIGNALED WRITE。没有中间CQE，不复用bounce buffer，不让NPU提前消费。

全部worker完成（包括ROI收尾）后才发布metadata和最终strong-placement generation；
末条成功CQE后才POST_REPLY及context复用，NPU完整ScatterSFA/APPLIED约束保持不变。
DU_AND_GATHER的请求job、records/routes及索引commit不变。新增进度仅为CPU私有内存，
不注册、不成为FX输入。正常退出仍须收尾所有已提交payload，错误仍禁止带在途DMA重连。

本机Host生产算法/真实Store回归与真实URMA头语法检查不能证明设备发布顺序或性能；
实际FX列表、原VA/注册GVA、流归属及多轮可见性仍待服务器沿用原验收。部署仅重编Pool，
启动器透传`--du-pipeline-mib`，无需重编OPP/extension/框架。

### DU_AND_GATHER复用固定MiB流水

Prepare仍按请求独占；release/acquire确认全部Prepare结束后才能让其它worker只读其
misses/owners。Gather时按互斥token区间生成records与payload，每个record只写一次；
routes保持原请求owner在首段打包一次，不随payload分段重复，不增加dispatch。
首段全部worker发布进度时routes已经完整，但metadata仍在全部Gather worker结束后才发送。
最终CQE之后才走原Commit/冻结plan/POST_REPLY，不把payload段就绪当成索引已提交或APPLIED。

没有新Torch/FX参数、注册VA/GVA、stream/Event或设备buffer；Host私有进度的cache-line
归属及完整reply到最终CQE前不可复用规则不变。部署仅重编Pool并重启；实际FX、地址/流及
多轮设备可见性仍须服务器核验，Host oracle/ASAN/TSAN不能替代真实URMA验收。

## 2026-10-21：整组提前回包不等于合并ready或提前消费

Full一次发送后，Pool依据协商拓扑自动回所有shared层；删除后继GATHER_ONLY节点并不删除
各层CopySFA对自己的generation/completion检查。ticket改为整组plan generation，而回复
仍按physical layer计代次；不能简单复用首层generation寻址所有层。8槽须容纳整组所有
network group的未消费回复，容量不足在capture前拒绝，不靠经过时间或自动降级保证安全。

command仍由Full LISSend唯一AIV写、NIC/Pool读；各reply/completion仍由Pool写、对应
CopySFA读。Host reply只有最终CQE及POST_REPLY后才复用，冻结计划直到整组APPLIED才退役。
同一请求下一组Full依赖前组完整计算，禁止外部多流绕开此模型依赖覆盖环槽。

逐层status改为图外预分配连续普通HBM分区，CopySFA写每层view，组末APPLIED读取全组，
不在图内cat/copy。必须保持这些view与组buffer的真实alias，不能让编译器各自复制成
无关Tensor。caller-owned ticket/mirror mutation依赖仍保留；APPLIED不能只看末层status，
否则删掉中间节点后会漏确认前层错误。隐藏command/reply/completion不得成为FX placeholder。

本机只核对schema/源码地址传递并运行真实CPU Session/Store回归，没有实际FX列表、
NPU VA/注册GVA或流轨迹。服务器须重编普通OPP、C8 OPP、extension和Pool，重启并重新
capture；核对实际FX/alias/流和跨组跨step复用，不能将Host/ASAN通过当作设备可见性证据。
业务协议和部署见`docs/full_triggered_group_gather.md`，不在本经验中复制调度设计。

## 2026-10-22：Scatter双行写入不改变外部完成边界（2026-10-26已回退）

CopySFA只合并同一raw chunk内两条合法安装的MTE3，不增加Tensor、Torch/ACLNN参数、
FX placeholder、注册VA/GVA、stream或跨流Event。Pool仍是reply/completion唯一写者，
确认generation后才读原回包；各KV slot仍只有原install_bit指定的query/headTile0写入。
UB padding不写回HBM；完整数学、安装和mirror结束后才允许APPLIED/下一轮消费及槽复用。
核内L1-ready和raw FreeTensor仍不表示外部消费完成。部署仅C8 OPP并重启/重捕获；
本机源码/临时地址检查不等同于设备FX、原VA/注册GVA、流归属和连续replay验收。

Scatter的records双缓冲/前瞻同样只新增核内UB与事件，不增加FX参数、GM workspace或
注册区。reply仍必须在本核确认generation之后读取；新增bank只读已完成的原回包。
正常、错误及未消费预取都排空后才复用bank，原raw安装、完整CopySFA→APPLIED及跨轮
槽复用边界不提前。没有新增Host同步、stream或跨流Event；部署仍仅C8 OPP并重捕获。
源码核对schema/隐藏runtime和原VA-GVA计算未改不等于真实FX、地址/流及设备可见性已验收。

### 生产 DU reply 固定 hugetlb 的注册边界

生产Pool将Host WRITE源区 `duReply`固定为真实2MiB hugetlb；KV Store、NPU目标staging、
completion/command地址和wire offset不变。整份映射在注册MR前完成预触，不在注册后
重映射、缩容或迁移页。普通端口持有RAII memfd；shared Gather由wrapper持有共享memfd，
子进程核验dev/inode/大小/2MiB页型后独立映射，每端口仅注册自己的大页对齐切片。
`.gather`仅保存IPC控制元数据，Host IPC版本变化不能与旧wrapper/Pool混用。

每个payload区间仍由对应Gather task唯一写入，Host poll写metadata/ready，NIC读源写HBM；
release/acquire及最终成功CQE后源复用的约束不变。预触/大页分配成功不是DMA完成证明，
也不代替NPU消费/APPLIED。销毁前先停止并排空worker/DMA、注销MR，再解除映射；
MR注销失败直接终止，不能带着存活注册继续释放或重连。wrapper持有者晚于children drain释放。

本变更无Torch/FX参数、图节点、kernel、stream/Event改动，因此不新增普通placeholder；
原隐藏的设备缓冲与注册GVA传递路径保持不变。只部署Pool/wrapper及启动器；启动器分别
检查tmpfs Store/IPC与NUMA hugetlb配额，不自动改系统预留量，不静默回退。
Host构建及普通CPU回归不能替代Linux hugetlb/URMA注册和多轮设备可见性验证；
显式2MiB backing也不应直接表述为已证实设备内部使用2MiB翻译项。

### 2026-10-31：resident免Scatter只在mock中改变静态取数语义

CopySFA新增静态`resident_input`属性，默认False；True仅允许匹配模式的mock runtime。
reply/completion/context/profile继续隐藏，不增加Tensor placeholder；现有packed KV、mirror、
ticket的mutation声明不删，避免功能化丢失依赖。每个mock固定路由编码模式，捕获后不切换；
销毁图并同步以后才关闭mock。Pool/URMA/注册GVA、stream和APPLIED均未改。

Host在launch/capture前预装普通resident KV，并把query miss routes转成slot；records仍
供mirror维护，completion仍最后发布。消费kernel只读resident KV、更新原普通mirror，
负数prepared miss不改成hit；只去掉raw安装专用MTE3和复用依赖，不能删mirror或L1同步。
真实安装计数必须为0；status成功仅代表该mock算子完成，不是Pool直写可见性验收。

源码核对没有外部buffer进入schema，单测继续输出并检查FX placeholder；本机无NPU，
实际FX、普通packed输入地址与隐藏mock地址、流及连续replay须服务器验证。需要C8 OPP
和extension配套部署，重启重捕获，不能混用旧ACLNN签名。完整kernel耗时用msprof；
预装/重置、payload独立性额外执行和Host验证均不计入性能结果。

## 2026-11-23：MTP C8独立Scatter对照不进入GraphEx

`test_copy_sfa_mtp_c8.py --benchmark-path copy|split --event-perf`只允许单层、
固定BS、ready和关闭mirror，使用同fixture适配的普通HBM Tensor作Scatter源。
没有新增URMA注册、raw GVA、共享控制区或跨流Event；参数H2D与数据恢复在计时外。
split同流依次调用真实Copy和原生SFA out接口，无中间Host同步或attention结果copy_。

该Event实验允许eager与原生`NPUGraph`固定地址捕获，仍不经过GraphEx/FX；原
`torch.compile`入口与FX外部buffer检查不变。Scatter源/目的与描述符、原生SFA静态slot、
caller-owned输出在图外分配并原地更新；融合路径的mock reply/completion仍由同一个
隐藏runtime持有，不注册给Pool、不作为Tensor参数。无新增VA/GVA注册或跨流依赖。
默认分拆Scatter使用已有`ScatterIoFromStagingC8`；其64B expected/published控制区是
普通、未注册的固定HBM，由Host在图外写入本轮generation，唯一消费者为当前流Scatter。
每轮准备完成后才replay，且图及消费完成后才能改写。source为连续ordinal，不为分拆构造
per-query miss route；`reference`诊断后端不检查ready，单列报告。

候选图与原生SFA参考图分别捕获；split的Scatter→SFA同流入一张图。首次eager初始化和
capture均在计时前，重放前恢复KV/mirror/ticket，后续新generation及ready仍在图外发布。
先完成本轮重放和校验，再复用同一地址；退出时同步并销毁两张图，再关闭mock。图外Event
只围住当前流的replay，不充当外部DMA完成协议。结果按执行模式及scope分开，不能拿
Event区间当纯kernel时长。装有原算子即可使用，不改schema/kernel；本机没有NPU，实际
设备VA、流归属和连续replay仍需服务器验收，静态检查不等价于验收。

C2多配置会话只复用进程，不复用捕获图或隐藏mock。每条路径按原流程同步、销毁候选和
参考图，再关闭mock；下一条路径重新分配并捕获，不让旧图持有已经释放的reply/ready地址。
原生ACL Graph不走FX，参数列表无新增placeholder；普通Tensor与隐藏mock的持有方式不变，
无注册GVA。混合legacy/fusion时仅用独立流串行区分legacy任务，不增加链内跨流依赖。
共享msprof的设备任务按严格调用数/顺序切分，不把Event跨度冒充设备kernel时长。本机无
设备，真实stream、捕获地址及多配置销毁/重建需用同会话设备trace和原功能校验确认。

C2复用fixture时，routing、原生slot和Scatter数据提前准备；仅在图外原地恢复安装KV行，
在上一整图结束后才重发generation，不能在捕获或重放中改地址。可选多调用诊断把同一路径
连续捕获到一张原生ACL Graph，逐调用保留独立的普通attention/statistics/status/ticket，
同图共用只读回包和已预置generation；唯一共用写目标是同流串行重装的KV。参考图在
候选之后同流消费KV，等参考Event结束再复用；跳过校验也不删这个边界。
不产生FX图或外部buffer placeholder，无注册GVA、新通信流或跨流Event。批量诊断使用
整图Event/N，不能代替逐调用独立复位的验证结果；真机仍需核对同流任务数和捕获地址。

C2的普通ready Scatter绑定改用已有`aclnnScatterIoFromStagingC8`，不经过旧ACL Op下发。
沿用graph绑定的ACLNN参数顺序及异步Tensor保活；packed KV仍为同地址的输入和输出。
原Torch schema、Meta、流和generation发布顺序不变；C2的staging/completion仍是未注册的
普通fixture Tensor，生产Hcomm graph绑定保持原隐藏地址，不引入FX placeholder或注册GVA。
普通OPP已有两个ACLNN导出时只重编extension；需真机分别验证eager和原生ACL Graph，静态
核对不能证明算子包已加载或实际设备地址及流正确。

C2的`miss-plan`对照使用`ScatterIoFromStagingC8Plan`，保留旧Scatter ABI。四个回包数组、
prepared和completion都是原生ACL Graph的普通测试Tensor；rebuild也原地刷新。Scatter
设备核检查generation后安装，split模式额外产出普通resolved slots，原生SFA在同一条流上
消费。没有FX图、外部GVA、注册区或跨流依赖，不把这条测试入口接到真实URMA回复。

ScatterSFA预取routes沿用原来隐藏的reply/completion：先观察相同generation，再读回包，
只提前MTE2提交，不提前APPLIED或扩大raw队列的MTE2→V事件。ordinals UB直到消费/错误收尾
都由同一AIV持有，独立的MTE2→S事件在首个miss或收尾配对；原始KV复用、mirror和最终发布
边界不变。无新增Torch/FX参数；真实设备须复核预取与wait的时序及p50/p95收益。

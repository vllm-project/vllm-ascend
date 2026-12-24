# AIV 核内流水与临时区经验

## 2026-10-26：Scatter合并与records预取的性能回退

用户实测MTE3双行安装与records双bank预取组合不如首次收益版本，已共同回退到
`ebb4b6f0b`的设备实现；减少DMA提交次数、增加UB前瞻不等于完整kernel更快。
本次没有拆分两项实验或定位硬件根因，不把Scalar/Event开销的猜测写成确定结论。
安装恢复逐行656B，records恢复单份2KiB按需缓存；不是去掉raw KV双缓冲或SIMD mirror。
原raw MTE2→Vector/MTE3、MTE3→同物理raw复用及最终drain必须继续保持。
下文两项2026-10-22记录仅为已撤销实验的历史约束，不是当前生产流水。

## 2026-10-21：共享发送CQ的有界回收

PUT与LISSend/GATHER_ONLY均为每条WRITE一个SQ基本块、一个CQE，复用同一单AIV发送
队列。不能继续用累计PI和depth比较容量，也不能把SQ深度与CQ深度混作同一个绕环模数。
CQ按`CI&(cqDepth-1)`定位，owner与`(CI/cqDepth)&1`相反才可读status；硬件共享CQ和
计数器沿用`ld_dev/st_dev`，不引入普通缓存load或Vector/MTE/Event。

成功prefix后一次更新CQ CI/doorbell和SQ tail；遇错误不消费失败项，超时有总等待上限。
PI、CQ CI、SQ tail均不随ring清零。图外drain也读设备CI，避免访问已回收覆盖的旧CQE；
必须先静止图内发送者。原TopK/描述符及SQE发布前DCCI、strong placement、completion
ordering均保留。SCQ完成不是READ_DONE/PUT_DONE或设备业务消费完成，不改变原槽复用。
本机临时IO模型仅检查控制流，不能验证CCE intrinsic、MMIO或NIC owner/doorbell语义。

## H32专用流水扩展到H64

不能只放宽Host shape检查：原CopySFA的UB和VF容量按每AIV16行收紧。
新增head tile时保持32-head数学块，Q/输出使用真实H stride，metadata仍用真实request。
TND累计query长度数组长度仍为真实B，不可用内部虚拟batch编号直接读它。
安装/mirror只由head_tile0拥有，status汇总每个head tile；普通workspace按tile扩容，
不增加外部回包副本。profile仅采head_tile0不能代表完整kernel时延。

动态tail已包含框架causal选择，须把有效数同时用于Cube尾tile和AIV供数，且按传入的
环形slot寻址，不能再添加`257+q`。compact结束后复用输入UB保存256个tail slots，
须在两次compact的Vector读取结束后才MTE写入；raw双buffer与安装Event保持原约束。
新增实现仍需A5编译、随机页表、环形tail、零miss、多head唯一安装及最终握手实机验证。

本文记录单核 V/MTE/Scalar 流水约束；GraphEx 的跨算子、跨流依赖另见
[GraphEx 经验](graphex.md)。两者不是同一种 Event。

## 本地索引发布与外部回包读取分开处理

### 设备时间线标记不引入新的同步

对照原生 SFA/CopySFA 的 PipeTimeline 时，用 `AscendC::MarkStamp` 标记 query 和少量
代表性 tile；不要为了对齐时间线插入 PIPE_ALL、额外 Event 或全核屏障。
Scalar 标记是下发位置；Vector/MTE 标记还会在目标流水上出现执行位置，不能把前者
当成 DMA 完成。Query 的 V0/Epilog 结束也不等于最后 V2 输出完成，必须分别标记。
PipeTimeline 是采样的活跃区间，不能按条块数量推断 DataCopy 调用数或搬运行数。

MarkStamp 用编译期开关关闭时宏展开为空，不增加 schema、tiling 或 runtime 字段。
默认标各 AIV，避免所选单核不在 profiler 样本里；按 GetBlockIdx 筛选的是 kernel AIV
编号，不是硬件物理编号。诊断部署只涉及 C8 OPP，结束后重新编译关闭标记。
具体 ID 与命令维护在 [CopySFA 单测文档](../docs/copy_sfa_mtp_c8.md#51-pipetimeline-的-markstamp-诊断)。
此改动不改变已注册地址、cache-line 所有者、外部 buffer 复用周期或图内依赖；
本地源码检查不能证明服务器工具已采到标记，也不能替代 CANN 编译和设备功能验证。

CopySFA v2 的 compact miss plan 与 payload 受同一个 completion 保护：只在确认后读取
header/query offsets，路由本体用 MTE 加载到已有 UB，并用 MTE2→S 后才做 scalar 寻址。
路由 ordinal 的局部/全组作用域必须区分；低位加请求前缀后才能访问 records/payload。
去掉核内 token 匹配不代表可以去掉 raw UB 的安装完成事件。CPU 方法穿刺可以验证
路由偏移与控制分支，但不能证明设备 DMA 可见性或释放 Event 的时序。

CopySFA 的 mirror/owners 每请求只由 query0/subblock0 更新，本轮其它核不读取更新结果。
下一轮 LISSend/CopySFA 在完整 kernel 完成后才使用它们，因此不逐 miss 手工 DCCI，
也不另加集中 flush；依赖独立 kernel 退出时的缓存处理和算子间依赖。
当前按请求独占表区，不能引入不同写入核共享 cache line 的布局。
[CANN 官方说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/opdevg/Ascendcopdevg/atlas_ascendc_10_00029.html)
区分了独立 kernel 的自动末尾 DCache 刷新与 SuperKernel 子函数；移植到后者必须重新
核对缓存机制，不能直接套用。当前 A5 二进制退出处理及连续多轮设备验证仍需服务器确认。

completion/reply 则由 URMA 在 kernel 运行期间写入。发布顺序不等于本地缓存失效：
刷新 completion 的一条 cache line 不会刷新独立的 reply header/offsets cache lines。
CopySFA 只保留 completion 的 DCCI：header/offsets 在观察到本组 generation 前不读、
不预取；同一 kernel 内每个 reply slot 只对应一个 generation，后续 query 重读的仍是
同一份已完成回包。结合独立 kernel 边界的缓存处理，header 不再单独 DCCI。
读取使用 const volatile，保留在 completion 成功分支之后；它不是通用 acquire 或
缓存失效指令。若未来提前读取 header、在单 kernel 内跨代复用 slot，或改为没有相同
退出缓存处理的 SuperKernel，必须重新审计，不能沿用此优化。
真实 URMA 延迟发布、跨轮 slot 复用及 A5 编译结果仍需服务器验证；源码顺序回归不是
设备缓存模拟器。KV 安装的 MTE Event 属于 raw UB 生命周期约束，不随 DCCI 一起删除。

## 向已有 kernel 尾段增加 MTE 时，审计完整 Event 生命周期

CopySFA 本地 hit/tail 的两行 gather 使用 HBM→UB `blockCount=2`；srcStride 是两行
656B 之间的 gap，UB 每行补16B、跨度672B，不读取 HBM gap。只合并同一区域内地址
递增且 gap 小于 INT32_MAX 的两行；逆序/重复地址退回单行，不照搬原生按较低地址
先读的重排，因为融合路径的 raw 行还可能关联安装目的。纯 miss 的读取也可按 ordinal
递增配对，安装仍逐行。
不增加 Event 或 UB，不改变 raw 最后读者与复用约束；CPU 地址模型验证不能代替 CCE
对 strided DataCopyPad 的编译和实机执行验证。

拆出纯 hit 的 Scalar 热循环时，应保持原来的 DMA 描述符顺序、行次序和 padding，
先排除逐行路由/计时/安装数组维护的成本，不同时改变配对策略。纯 hit 可以不初始化
安装地址数组，但必须先清除本 chunk 的安装标志；通用 miss 路径仍逐行初始化。
相邻地址配对失败可缓存下一行查表结果，避免重复访存。即使整块都是 hit，加载前仍
必须执行 AcquireRaw，不能绕过该物理 buffer 上一轮的 MTE3→MTE2 复用依赖。
本机描述符对照只验证寻址和控制流，不能证明 Scalar 指令数或设备时延已经下降。

纯 miss 的两行 MTE2 只依赖源 ordinal，不要求安装位相同：payload 读取顺序必须与
各行 installDst 保持一致，不能把安装者挤到 raw 前部。两条合法路由解码后即可提交，
安装目的检查不应挡在源读取前；源 ordinal 失败时只补零未提交的后缀，不能让 Vector 补零覆盖仍由
MTE2 写入的前缀。记录缓存与目的页表仍由当前 AIV 使用，不添加跨核地址共享。
跨 request 的 payload 基址须包含 union miss 前缀，不能把请求内 ordinal 当全组编号。
该优化不改变 completion 后才能读 reply 的约束，也不改变安装 Event/释放顺序。

目的查址后移时，Load 的 installDst 暂存带安装位 route/哨兵，Install 入口才转换为
64位地址；两种含义不跨 chunk 留存，非安装 chunk 不读取旧数组。调用方先下发
解量化/L1 copy，再进入目的准备；记录缓存未命中的 MTE2→S 不再挡住当前 payload
和计算供数的下发，但仍可能影响下一 chunk，不能声称已实现完整跨 chunk 重叠。
record 错误在这时不能补零 raw（Vector 可能正在读取）；只跳过安装、保留错误 status，
由调用方正常释放并完成数学流水。保留 MTE2→MTE3 和物理 raw 复用事件。
目的准备纳入 install_submit 计时，不能把计时迁移当成新增 DMA 开销。

HBM CopySFA 的 raw C8 UB 现在有两个读取者：V解量化和MTE3安装。复用前要同时满足
原队列的V→MTE2和新增MTE3→MTE2；有安装的chunk不能仅在Dequant后FreeTensor。MTE2→MTE3负责
安装源就绪；纯hit chunk不需要安装Event。UB行stride=672B，安装必须只写656B。
新增Event使用TPipe分配，不借用已有V1/V2持久化信号。

无安装 chunk 的 raw 仅被 Vector 读取，可在 Dequant 后按原生位置释放，再做独立
解量化输出 UB 的 EnQue/DeQue 与 L1Copy。判断使用 Load 解析后的实际安装标志，
不是仅看 query 是否存在 miss；共享 miss 的非安装者也只有一个 raw 读者。
需要安装的 chunk 则保留 L1Copy→Install→FreeTensor，两个分支各释放一次。
无论本次是否安装，加载前的 AcquireRaw 都不能跳过：同一物理buffer可能仍带有
上一次安装的pending。不改变安装Event配对、末chunk的L1-ready或最终drain。
MarkStamp 的 RawReleased 只标队列调用返回；不要把提前的Scalar点解释成V已完成。
收益需用设备上的query周期、Cube间距及无打点总时延验证，不能从源码顺序保证。

安装后立即 Set/Wait MTE3→MTE2 会把下一份raw buffer的加载也挡住；Wait必须放在
同一物理buffer复用处，而不是每次FreeTensor前。按GetPhyAddr识别A/B，不能假定队列
永远交替分配，UB地址0也不能兼作未初始化标记。每份buffer独立持有pending事件，
跨query继续保留；最后退出时消费剩余信号，再完成全核同步。纯hit不新增安装信号，
但复用上次miss buffer时仍需消费旧信号。不要只检查正常交替，要覆盖连续复用同一份。

UB→L1与UB→HBM共用MTE3，仅前移L1拷贝而不前移跨核ready，不能释放Cube。
CopySFA在末chunk的L1Copy之后、安装之前发布ready；空尾subblock仍发布一次。
前面chunk的安装仍在ready之前，不应声称全部安装已隐藏。query状态写回和阻塞式
MTE3→S收尾放在本轮V1/V2下发后；最终状态仍需整个数学流水、安装和索引更新都完成。

completion状态与query路由分离：每AIV缓存各slot已确认的generation，切换query或
request不重读同组completion；请求offsets仍各自解析。缓存仅在本次kernel有效，
不跨replay保留；未确认前不读reply。超时结果也缓存，避免同组每query重等一遍。
这些控制流已有抽取生产方法的CPU回归，但不能替代A5上的Event资源和异步执行验证。

新增全核收尾必须在任务分配循环外，让无任务AIV也参加；错误仍为已启动的Cube任务
提供tile并完成交接，不能在polling超时处直接return。每query/subblock独占128B工作记录，
barrier后再汇总status，避免多个query同时scalar修改同一cache line。mirror/owners只有
query0/subblock0维护，下一轮只在整个算子和APPLIED完成后复用。这些是实现约束，
当前还需要服务器验证CCE资源、事件与实际多query时序。

不能只搜索字面的 `EVENT_ID7` 判断它空闲。必须展开 `base + pingpong`，并检查
初始化 Set、循环 Wait/Set、退出 Wait 是否有跨调用保留的同步信号。

LISSend 的 token→slot 首版误用了 `V_MTE2 EVENT7`。原 QLI 的
`VEC1_V_MTE2_EVENT_QSCALE=EVENT6` 配合双缓冲，实际占用 6 和 7；`AllocEventID()`
预置两份信号，后续权重/query-scale 装载消费并重新发布，退出时统一回收。
尾段的 Set/Wait 会干扰这份状态，不能作为独立的 mirror chunk 同步使用。

修复后的约束：

| 事件 | 归属及生命周期 |
| --- | --- |
| V_MTE2 6/7 | 原 QLI query-scale 双缓冲，新增尾段不得消费 |
| V_MTE2 5 | 原 TopK padding 中局部配对 Set/Wait；返回后无未消费信号，slot 尾段才复用 |
| MTE2_V 7 | slot chunk 的装载完成，每个 chunk 内配对 Set/Wait |
| MTE3_V 7 | 约束下一行 V 对 indices 等 UB 的复用，不能单独约束 MTE2 |
| V_MTE2 4 | slot 尾段结束后才发布；下一行 score 装载必须等本行所有 V 使用结束 |
| MTE3_MTE2 0 | slot 写出后配对 Set/Wait，阻止下一行 score 覆盖 MTE3 正在读的 scratch |

事件身份包括流水方向，同编号不同方向不要混淆。增加 PIPE_ALL 不能替代排查错误消费
已有同步信号；新增动态分配也需要与原 kernel 的手工 Event 使用方式协调。

## 新增尾段改变了 scratch 的最后使用者

仅解决 Event 编号冲突不够。原 QLI 在 `SortOutputAscending()` 后就发布
`TOPK_V_MTE2`，因为原本 V 已不再使用 `mrgValueLocal_`，下一行可将 score 搬入。
新增 `BuildSendSlots()` 继续通过 V/MTE2 使用该区，并从该区 MTE3 写 slot；继续沿用旧
release 位置，会允许下一行 score 与上一行 mirror/result 相互覆盖。

修复需要同时满足两个方向：

```text
本行 Sort → slot 的 V/MTE2 查表 → slot 的 MTE3 写出
                      │                    │
                   V_MTE2 4          MTE3_MTE2 0
                      └────────┬───────────┘
                         下一行 MTE2 装载 score
```

`WaitFlag<MTE3_V>` 放在 C++ 的下一次 DataCopy 前，不表示它会暂停 MTE2 流水。
必须按“最后读写者→下一个写入者”选硬件依赖，不能把代码书写顺序当成流水串行保证。

约半数 TopK 不一致时，应先按 request/query 打印 mismatch 数，而不是直接认定是哪半核：
MTP4 每个 AIV 处理两行 query，行间复用错误可能主要影响后一行，但需要实际分布佐证。

## CopySFA：按流水区间预算索引搬运

### Reg Scatter 的单位不能沿用 LocalTensor Scatter

`6858753ce` 的索引 VF 错把 `MicroAPI::Scatter` 的 index 当作字节偏移：想写32B
间隔的 int32，传入了 `i*32`；实际间隔变成128B，部分写入越过 patch UB，导致
mirror/owners写回计划错误。应使用 `i*8`，与稀疏 owners 的 Gather 索引一致。
[官方 Reg Scatter](https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/reg_data_store/Scatter_discrete.html)
和 [Reg Gather](https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/reg_data_load/Gather_discrete.html)
都按元素索引；不能套用同名 LocalTensor API 的字节偏移约定。

之前临时 host stub 也误用了字节语义，因而未拦截此错误。更正 stub 后，旧生产代码
可复现 ASan 越界；修复后的地址/状态机检查仍不能替代真实 CCE/设备数值验证。
不要通过增加 DCCI、延时或关闭 mirror断言绕过这个确定的寻址错误。

### 流水预算

5–6μs的 KV gather 测量覆盖一个 AIV 的四个16行 chunk，不是单 chunk。
四段合计41,984B；MTE2空隙仅按300ns预算，不能据此给插空路径加入32KiB
owners整表快照。当前方案改为 records 批量预取、owners 按实际目的 slot 稀疏加载，
VF更新粒度独立调节。具体设计与构建对照放在
[索引流水设计](../docs/copy_sfa_index_pipeline.md)，本文件只记录约束。

- KV-ready 必须在新增索引 MTE2 之前发布；索引 VF 只等待前一批 owners，不能
  将当前 KV 的完整装载作为其依赖。还须用设备时间线核对实际 Event 位置。
- 稀疏 DMA 的逻辑字节小不代表耗时低：随机地址的 Scalar 描述符及事务放大仍存在。
- records 首次预取后立即返回，下一个推进点才等 MTE2→S；索引patch使用A/B双缓冲，
  只在Vector再次覆盖同一份时等待MTE3→V，正常及错误退出都回收两份pending。
  不要用MTE3→MTE2保护只由Vector写入的patch，否则会挡住无关KV加载。
- owners/records输入由原V→S确认VF读完后复用，与MTE3读取的patch分离。后批读取
  owners不等前批写回，依赖Pool本轮destination唯一；不能把此结论套用到重复slot。
- 解量化输出在最后L1/GM读取提交后就发布释放事件，不能等KV安装/索引写回后才
  FreeTensor；这些操作使用不同UB。raw安装buffer原有的MTE3→MTE2则必须保留。
- MTE3→V仍会约束共用的Vector流水，双缓冲只推迟到真正复用时等待；MTE3排队和
  小包指令开销不会消失。原V→MTE3及最终MTE3→S保证索引源和退出发布，不能全删。
- `vci` 重载报错尚缺完整定位；新 VF 采用仓内已有的有符号 int32 Arange，再解释为
  uint32索引。主机 stub 无法验证 CCE intrinsic 重载、Event容量或真实 UB/cache行为。
- 当前仍是 Q0/subblock0 更新 mirror/owners、Q0结束前 drain；9→10缩短不等于
  完整 kernel 变快，要同时看 KV供数、Cube空泡及关闭打点的整体时延。

### 块级索引实验的复用约束

模式2见[独立设计](../docs/copy_sfa_index_blocks.md)。同一个 mirror UB 块先由 MTE2
写入、再由 Vector 修改、最后由 MTE3读出；复用时 MTE3→MTE2 是真实数据依赖，
不能套用模式1的“patch仅由Vector改写，所以不需要MTE3→MTE2”。
owners快照最终也是MTE3源：正常完成和半途错误都必须排空，不能只等待镜像A/B。
Vector清旧值与Scatter写新值存在写写依赖，用 LocalMemBar STORE→STORE。
增加块数会增加 Scalar推进次数及末尾drain；“每块小”并不意味着总工作可掩盖。

插空预算要区分“每KV chunk最多推进几个状态”和“单个状态搬多少字节”。此前每次
只推进一步时，完整owners预取可能耗尽Q0窗口，27/31集中到9之后；不能据此判定
Vector更新无法掩盖。提高推进次数会连续跨越Event等待，不保证非阻塞，也不改变
Q0末尾必须完成的边界。15是owners读取后的MTE2位置标记，不是KV搬运区间的归属标签。

模式2的双AIV实验是上述“仅Q0/subblock0更新”的特例：当前H=32时，Q0两核按
DMA块边界各写mirror/owners的互斥区间；不是简单按records切半。各自保留完整
records、完整最终owners的UB副本，向量查表不读取对方正在修改的mirror。
owners读取可与另一核最终写回重叠：所有变化slot必须随后由本轮完整records覆盖，
不变化slot保持原值，因而混合快照可归一。不得把这点泛化成可随意省略跨核依赖。
无新跨核Event；两核在Q0结束前各自drain，原全核收尾后才允许外部使用新索引。
双AIV复制输入会增加总流量，步数6只是每核工作预算，不是空闲时间或性能保证。

mirror双缓冲前瞻需要两份独立MTE2→V事件：先下发下一块，再等待当前块输入并计算，
不能用同一事件重复Set，或让当前VF等待覆盖了下一块加载的统一信号。仍只在复用
对应UB bank前等待MTE3→MTE2；不能删除最后读取者的真实依赖。正常/错误收尾都要
消费两份输入pending，尤其是在已预取但未计算时退出。前瞻未增加UB和全量扫描字节，
不保证硬件实际重叠；STEP=4是当前双AIV对比预算，不是无等待或固定时间预算。

### AIC向AIV供数不能形成数学流水环路

L1→UB新增的写者是AIC MTE1，不能沿用AIV本地MTE2→V作为完成条件。AIV发布描述
后，要等对应AIC MTE1的核间ready才允许Vector读取；错误退出也须消费该ready，并
用后续V→S确认到达，避免下一请求复用UB时AIC仍在写。L1复用保护的是最后MTE1读者。

不能让AIV在当前V1下发前等待一笔排在对应PV之后的AIC搬运，否则PV等V1、V1又等
搬运。旧`e9319ea83`穿刺在tile末尾V1/V2提交后发布描述，下一tile的QK入口前服务，末tile
单独服务并drain。末tile必须先确定ready/错误再发最后描述，不能让drain临时创建
新请求。即使为空描述也配对request/ACK，禁止因零miss或fallback跳过其中一端。

SSBuffer描述区应避开原CVSharedParams，按32B独占块发布。ACK只允许覆写描述，不
表示UB数据到达。旧实验使用模式4事件10/11/12，AIC侧AIV1编号加16，与原0..8/15隔离。
增加每tile握手的实验不等于无同步开销，须用全kernel时延而非仅mirror计时评估。

新AIC两阶段路径把SSBuffer拆成owners和records两份独立描述，每份每AIV32B，
总128B；各写一次，至Q0结束不再覆写，因此去掉ACK而非在原单份mailbox上直接删等待。
owners在Q0开始交接，records在两边已知的首miss tile交接；AIV必须在该tile V0前
发布records，AIC必须在该tile QK/L1等待前搬运。避免用未验证的非阻塞Event查询、
并发SSBuffer轮询或每tile MTE1→S等待来暗中替代原握手。

模式4事件10/11分别为两阶段请求，12/13分别为两阶段input-ready，AIC侧AIV1加16。
零miss、fallback、错误以及单AIV模式的闲置索引核也各配对两次控制消息并排空ready，
但不读无效的records源。用MTE1发布、AIV PIPE_V等待，再以V→S确认后复用UB。
这仍有两次必要的描述交接，不是完全无同步；records固定晚启动可能减少掩盖窗口。
只改搬运执行者无法解决这一限制，评估时必须同时看启动tile与完整kernel时延。

### 两阶段输入的提前读取与退出

只可提前读取本地上一轮已完成的owners；reply header/records仍须completion确认。
连续owners DMA应在路由压紧的等待之后下发，避免把它串到压紧的MTE2→V依赖前面。
预取和消费分开：提交输入时不立即等MTE2→V，后续首次VF使用时才等待。两份输入
事件全部消费后，才可把这些Event复用于mirror双缓冲；没有新增事件不代表没有等待。

提前预取意味着未Bind、零miss、回包错误和fallback也可能存在在途UB写入。Finish
不能用`!initialized`直接退出，必须消费预取事件并通过V→S确认到达，避免下一请求
复用同一UB。两AIV仍依赖完整records归一owners的既有契约，不另加全核快照屏障；
读到旧/新混合值仍可归一，但此论证仅限destination唯一、变化项全部无条件覆盖。
本机延迟DMA模型只检查地址和生命周期，不能保证真实VF编译、流水重叠或时延收益。

### AIC Scalar索引更新与AIV收尾

模式3将每请求mirror/owners的唯一写者改为处理Q0的AIC Scalar，不是让Scalar访问L1。
关闭AIV对应索引UB/DMA/VF，但KV安装的raw UB、MTE3及复用Event不能删除。
AIC只在本轮QK/PV下发后推进有界工作；AIV在V1/V2下发后才等索引结果，避免形成
结果等待→尚未下发的数学任务→结果发布的循环。中间不能用阻塞poll填充所谓空泡。

SSBuffer结果只由AIC写、两个AIV读，32B对齐。逻辑事件12/13分别为done/ACK；AIC侧
AIV1加16，与模式2的AIC输入实验互斥。两ACK消费前不得为下一请求覆盖结果。
done不是GM缓存发布：索引Scalar写仍依赖独立kernel退出，当前query不读更新后的表。
只有完整CopySFA结束后，下一轮LISSend才能消费。实际CCE退出处理/连续设备执行必须复核，
不能将host裸指针模型当作缓存验证。设计和命令见[模式3](../docs/copy_sfa_aic_scalar.md)。

### AIC/AIV混合写索引：隔离写行还要保护旧值读取

模式4将mirror和owners分别按64B对齐区间分配写者，禁止Scalar脏行回写覆盖AIV
MTE3写入。但AIC清旧mirror还需读取AIV负责的旧owners：仅隔离写行不能消除读写竞争。
因此AIV可以提前更新自己的mirror，却不能提前把owners写回GM；完整records在UB生成
最终owners，不依赖AIC的新mirror可见。AIC读完旧owners后发一次clear-read通知。

owners等待放在Q0尾部、V1/V2下发之后，不能嵌入会阻断KV推进的MTE3热路径。
clear-read=10/26，done=12/28，ACK=13/29；两个数学AIV包括闲置索引核均消费通知，
零miss/错误也配对。ACK前不可复用SSBuffer；此模式与AIC_INPUT握手互斥。
超出块级容量时必须整请求退回AIC，不能让AIV旧fallback越界写同一表。
64B基址/请求stride及独立kernel退出发布须在设备核验，主机模型只能检查逻辑写行归属。
详见[混合模式设计与命令](../docs/copy_sfa_index_hybrid.md)。

### CopySFA v3：由victim三元组替代HBM owners

上面的模式0–4已归档到 `wzh/dev-with-owner`，不再进入当前生产编译。
v3中Q0/subblock0是本请求mirror唯一写者；Pool用CPU owners生成victim，NPU不再分配owners。
record变为12B后，所有record MTE字节数、标量步长、routes/payload偏移必须一起更新，
不能只修改结构体定义。安装读取不需要victim，但共用record仍须采用3个int32的步长。

64条record的patch在UB中排序，按64B目标行归组，每波4行；同一行只做一次读改写。
目标Scatter索引是元素偏移，不能当字节偏移。三元组跨批可能修改同一行，
批尾必须完成上一批MTE3后再发下一批mirror MTE2；仅保证两份UB源不被覆盖还不够。
保留独立raw安装复用依赖，不把索引bank的完成当成raw buffer可以复用。

无owners不意味着无需核内同步：仍需patch MTE2→Vector→MTE3、UB复用、原数学事件。
没有新的跨核索引握手；AIC仅执行原数学流水。所有mirror/KV写入完成后才能APPLIED。
profile v3局部VF计时增加V→Scalar观察点，会扰动流水，不能用它代替无打点msprof准入。
本机临时DMA模型不验证真实缓存/CCE；服务器须覆盖同一行跨批、连续kernel与多代复用。

### CopySFA：三元组更新移至AIC Scalar

上面的v3单AIV行RMW实现保留在 `592dafc73`，当前替换为Q0对应AIC直接更新mirror。
Pool wire仍为v3，不恢复HBM owners；AIV索引排序、行读改写与索引DMA全部删除。
每S2 tile在当前数学下发后按 `ceil(剩余records/剩余tiles)` 推进，次数包含当前tile；
最后一次常规推进处理所有余量。零miss/错误也必须发布结果并收到两AIV ACK。
SSBuffer结果占64B，放在对齐后的CVSharedParams后；done12/ACK13与第二AIV的+16成对，
下个请求覆盖结果前、kernel退出前必须收齐ACK。AIV在本轮V1/V2下发后读结果，
不能把结果等待移到当前V0的L1-ready前，防止供数与数学形成循环依赖。

核内结果握手不是GM可见性证明。mirror仍由独立kernel退出发布给下一LISSend；
本轮AIV不访问mirror，仅保留raw安装本身的MTE3复用依赖。只对completion做必要DCCI，
AIC首次读reply也要在自己确认generation之后，不借用另一AIV的cache状态。
profile v4把AIC active/tail与AIV wait分开，前两者有重叠；不能把active当端到端暴露时间。
均摊保证已ready的记录在剩余常规推进内处理完，不保证单次Scalar时间能被计算掩盖；
若completion直到最后一个tile后才到，仍必须尾部等待并完成更新。
本机生产头文件临时模型仅覆盖逻辑与ASan/UBSan，不验证CCE、GM缓存或跨核事件。

### AIC索引跨query推进：窗口不能跨越核所有权

SIMT混合实验已撤销。纯AIC的新窗口仍由Q0所在AIC独写，但不在Q0强制完成：
仅沿该AIC拥有的本请求后续query推进，使用同一个cursor；不改变数学分核或借别的请求窗口。
原连续query分核可能把一个请求拆到多个AIC，所以不能无条件预算四query、也不能让每个
AIC都Begin同一请求后扫描/写回。只有包含Q0的本地区间拥有索引；只含Q0则仍为单query窗口。
预算排除PRELOAD的两个排空循环；当前固定4 query的虚拟长度都产生19个S2 tile。

done/两ACK只在owner最后query收尾，AIV也必须同步后移等待位置；若Q0仍等done，
会阻止后续V0供数，使AIC永远到不了发布点。保持数学V1/V2下发后才读结果。
每query路由状态可以重置，跨query的AIC cursor/结果不能重置；结果ACK后才能复用SSBuffer。
本轮SFA只读prepared slots/route，不读取更新中的mirror，因此不用新增中间mirror发布。
profile marker记录实际收尾query；AIC累计时间不属于该query独有时间，不能继续只过滤Q0。

### LISSend：将 slot 查询移到数学流水外

异步 PoC 不再在每个 ProcessTopK 内扫描 mirror。原 QLI 在排序后释放 V→MTE2 credit，
所有 query 结束后 FreeEventID，再由所有 AIV 执行 PIPE_ALL/SyncAll，之后才重新使用
indices UB 和排序 scratch。无数学 task 的核也已初始化 UB，仍参加屏障和后续 query 分工。

尾段逐 token Scalar GM 查表的实验已撤销：恢复 MTE2 连续读取16KiB mirror 到 UB，
用 Vector Gather 生成8KiB结果。TopK 仍在数学结束后从 command 回读，不把查表重新
塞进 ProcessTopK；异步发送和独立 CQ 等待保持不变。

QLI 持久 credit 已回收，尾段的 EVENT0 均为方向内局部 Set/Wait：MTE2→V 保证输入
可读，V→MTE2 保护 mirror chunk 不被提前覆盖，V→MTE3 保证输出可读。
输出后的 MTE3→MTE2 阻止下一 query 提前覆盖 tokens；下一 query 的 MTE2→V 又
阻止 Vector 在旧输出搬运完成前覆写 result。不能只用 MTE3→V 代替这条跨 query 链。
result 和 mirror chunk 分占原排序 scratch，TopK 使用独立 indices UB；不新增内存或全核同步。

G0/G1 的 header/descriptor 在首次排序下发后由 AIV0/1 构造，早于等待最终 TopK 写出；
没有相应数学任务时在 Process 外补做一次。元数据只写各自64B对齐区域；ticket由AIV0
统一写，避免两个16B结果共享cache line。并行构造不授权并行修改同一SQ producer。

发送侧拆分 WQE 填充与 doorbell，一次提交 body/commit 链，flags=0x26 对应
strong placement、completion ordering、每条signaled。热路径不访问 CQE，图外检查；
不能因此删除发布前的 TopK MTE3 完成、元数据/WQE DCCI，或放宽源区复用边界。
逻辑 mirror 字节数少不保证性能更好：逐 token Scalar 的随机访问和指令下发可能
比连续 DMA＋Vector 更慢。恢复版 BS32/C=128Ki 每 query 扫512KiB、合计64MiB，
新增1MiB TopK回读仍需计入完整 kernel。实际CCE、数值、缓存及网络发布顺序待设备验证。

### LISSend：数学结束后的 SIMT 只读 Gather

SIMT 版本替换全 mirror 扫描，不改 QLI/Sort/Send/CQ 的流水位置。每 query 以1024线程
读取2048个 mirror 项，TopK和结果均在UB，GM mirror全程只读。hit=slot（包含0），
miss=-(token+1)；没有 mirror 原子写、逐 token Scalar GM 循环或额外线程间屏障。

必须先完成 QLI FreeEventID、PIPE_ALL/SyncAll，再 Reset TPipe；重新分配低地址16KiB UB，
后续不得访问旧 indices/sort LocalTensor。SIMT cache 与 UB 共用物理空间，不能因为数学
任务已结束就继续沿用高地址 scratch。Reset 是软件缓冲回收，不应声称它一定扩展硬件 cache。
内存模型参考：[官方 SIMD/SIMT 混合内存说明](https://asc.gitcode.com/guide/programming_guide/advanced_programming/advanced_ai_core_programming_model/simd_simt_hybrid_programming/memory_hierarchy.html)。

TopK MTE2→V 后下发 SIMT VF，V→MTE3 后搬出结果；跨 query 仍用 MTE3→MTE2→V
保护两块 UB。SIMT/Vector 同属 V 流水，不能删掉 V→MTE3，也不用将异步 VF 当 Scalar 调用。
不再有 mirror chunk 复用等待，QLI 数学流水和早释放 credit 保持不变。

本轮首次读取前，上一轮 Consume/CopySFA 必须已完整结束；mirror 在此次 kernel 内不变，
不需要每 query 清 cache。跨 kernel 的 SIMT 读一致性必须用更新 mirror 的多轮真实测试验证，
不能由单轮性能或软件模型证明。开发机未运行 CCE/NPU；缓存实际占用和数值均待服务器确认。

### SIMT 的 UB 分配必须同时覆盖启动时的资源声明

LISSend `0a1a1b260` 接入SIMT后现场出现 `VEC ... UB out of bounds`。
源码的明确遗漏是 Host tiling 没声明动态UB：TPipe InitBuffer/Reset只管理软件分配，
不代替 `TilingContext::SetLocalMemorySize`（新名 `SetDynUBufSize`）的启动范围。
混合kernel必须按所有阶段的最大UB访问范围声明，不能只看SIMT尾段活跃16KiB。
当前QLI高水位186880B，修复声明192KiB，按256KiB总量及8KiB预留剩余56KiB cache；
Reset不重新配置该硬件分区。改数学tile或scratch时须重新核算，而非无限扩大声明。
接口语义见[官方动态UB说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/maintenref/basicdataapi/atlasopapi_07_00250.html)。
该缺失与现场错误相符，但无故障PC和设备复测不能确认为唯一根因；低地址、线程边界正确
也不代表硬件UB范围正确。先复测独立kernel正确性，再比较性能，不能拿Pool timeout定位算法瓶颈。

## 2026-10-22：Scatter UB→GM双行搬运（2026-10-26已回退）

raw行跨度672B、有效长度656B；DataCopyPad的UB源stride按32B块计，GM目的stride按字节计。
将raw第i、j行合并时，srcStride=(j-i-1)*21，dstStride=dst[j]-dst[i]-656，不能把16B
padding误作额外源stride，也不能直接将紧凑656B跨度用于UB寻址。允许跨过无安装位的raw行，
但只配对源/目的均递增且目标不重叠的两条，不用重排行改变唯一安装归属。
配对后计数加2，逆序/大gap/奇数尾行退回单行；raw pending事件仍每chunk发布一次，
不能按单行指令数推导其Set/Wait次数。MTE3源仍为原raw双buffer，最后读者与复用边界不变。
Host临时描述符检查不能代替A5 DataCopyPad编译、656B字节对拍和设备Event/性能验收。

### 安装records预取不能扩大raw的ready事件（2026-10-26已回退）

预取输入使用独立2×2KiB records bank和MTE2→S事件；必须先EnQue raw，再发records
MTE2，否则解量化会等待无关元数据。raw的安装MTE2→MTE3事件也应在预取前Set、安装处
Wait；不能在未来records/mirror DMA之后才Set，使当前安装等待无关输入。该事件仍须在
错误/收尾路径配对消费，不等于删除源就绪条件；物理raw双缓冲的MTE3→MTE2不变。

缓存窗口以本请求begin为基准，每bank最多128条三元组，不读取下一请求的record。
已保护的当前窗口不能被前瞻替换；两bank覆盖不了时按需等待/加载，不假设所有query的
ordinal均单调。bank写入完成与Scalar读取结束是两个条件：复用先回收对应pending，再
用S→MTE2保护读取。query末尾必须排空未使用的预取，不能只清cacheBegin丢掉事件。
预取只在有实际安装者、completion/plan已确认后推进，零miss/非安装者不增加records DMA。
Scatter只取token/slot，仍按12B AoS寻址；mirror的victim支线不复用或依赖这两份缓存。
本机临时异步完成模型不替代A5 Event资源、DMA可见性、UB容量和多轮设备验收。

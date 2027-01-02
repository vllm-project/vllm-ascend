# HBM CopySFA：实现、单测与性能穿刺

当前默认索引实现见 [SIMD/MTE 窗口更新](copy_sfa_mirror_simd.md)，
[AIC Scalar 三元组更新](copy_sfa_mirror_aic.md)作为编译期回退；两者均不访问 HBM owners。
新增SIMD后端设备编译、正确性/收益待验证。
本文后续的历史优化过程不代表当前索引流水，索引以链接中的说明为准。

## 本地回包与部署

本分支仅保留独立单测的回包入口。先调用 `copy_sfa_mock_create`，再通过
`copy_sfa_mock_seed` 准备数据和完成标记。使用期间由 fixture 持有回包和完成标记的固定地址。
完成所有消费后再关闭 fixture。单测使用的回包与 Host SDMA 调用方管理的设备地址相互独立。

本地回包视图见 [copy_sfa_reply.h](../csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_reply.h)。
Torch 扩展和 C8 OPP 必须配套重编，使用可选 AICPU mirror 时还需重编对应 AICPU 库。

## 2026-10-31：无池 resident 免 Scatter 对照

基线标签 `pre-resident-sfa-ablation-20261031` 指向 `7fea83fe0`。当前新增静态属性
`resident_input=False`，默认仍为原 staging→计算＋安装路径。最初True仅允许隐藏mock；
现在也允许上述已协商的真实Pool模式，旧staging连接禁止误用True。

resident模式的KV在图外预安装完成，但mirror保持更新前状态、prepared仍含负数miss。
mock把原query miss ordinal routes转换为destination slot routes，每项仍4B；records保留
供内置mirror更新。kernel确认原completion后，从最终resident slot取miss，不再读staging
payload，不安装KV；query仍按hit→tail→miss计算，不把负数miss伪装成hit。
只删除安装目的准备及raw专用MTE3/复用事件，保留raw解量化生命周期、L1发布、mirror
流水及最终同步。两个tiling key静态分流，不在逐行gather中增加模式判断；原生SFA不改。
默认key1仍检查安装数等于union miss；resident key2检查真实安装数为零。

需要**同时重编C8 OPP和Torch extension**，不能只更新其中一端：

```bash
SOC_VERSION=ascend950 BUILD_JOBS=32 ENABLE_C8_MTP_OPS=1 \
  ENABLE_AICPU_KERNEL=0 ENABLE_MIRROR_AICPU=0 COPY_SFA_MIRROR_SIMD=1 \
  bash build_and_install.sh

# 功能：随机物理页、共享miss及非连续目标slot；另改变staging内容证明不依赖payload。
python3 test/test_copy_sfa_mtp_c8.py --bs 16 --heads 32 --misses 400 \
  --resident-input --index-slots random --resident-payload-check

# 两次运行参数保持相同，只切resident-input和输出目录。若197/155us来自其它配置，
# 请原样复用那组source-capacity、heads、tail、miss及execution参数。
python3 test/test_copy_sfa_mtp_c8.py --bs 16 --heads 32 --misses 400 \
  --perf --warmup 5 --iterations 30 --with-msprof --profile-dir copy_sfa_scatter_b16
python3 test/test_copy_sfa_mtp_c8.py --bs 16 --heads 32 --misses 400 --resident-input \
  --perf --warmup 5 --iterations 30 --with-msprof --profile-dir copy_sfa_resident_b16
```

每次运行依旧是一种CopySFA＋原生SFA配对；kernel名仍是 `A5CopySfaMtpC8`，不将两种
模式混入同一份采集。summary.csv/JSON新增 `resident_input/kv_source/scatter`及heads、
source capacity、tail等配置，比较当前版与resident版的mean/p50/p95，以及各自对native
的paired overhead。先检查两次native时延是否接近，再解释收益；42us历史差距不是保证。
离线解析resident采集时须给 `test/analyze_copy_sfa_msprof.py` 加 `--resident-input`，
不能从相同kernel名推断模式。resident结果不报告安装带宽/IOPS，不代表URMA带宽。

`--perf`本身只固定每轮miss负载；普通内置mirror模式完整算子计时仍用 `--with-msprof`。
细粒度诊断另跑 `--resident-input --profile`，需要原始JSON再加 `--profile-raw`；
不和msprof性能采集混用。必须保留内置mirror，不与 `--no-update-mirror`或AICPU组合。
resident-payload-check额外执行真实kernel，只用于eager功能验证，不用于计时。

单测resident budget仍为8192，source capacity默认16384，可显式设置为整网对应值；
这与12288-slot整网预算不同，尤其mirror扫描量受source capacity影响。性能前每轮恢复
相同mirror/KV/负数miss负载，预装和H2D不在kernel计时内。应补测BS1/7、miss0/300/500、
H64、乱序records、tail回绕及固定图容量的PAD/动态B；GraphEx仍输出FX供隐藏地址审计。
本机无CCE/NPU，Host语法与解析检查不能替代设备编译、数值、KV/mirror或流水验收。

## 2026-10-26：恢复首次收益ScatterSFA基线

用户反馈加入下述两项实验后性能退化，观测为217.654→265.659μs，恢复benefit版本后更快。
据此共同撤销`47658e254`的MTE3双行安装和`7ab21a7cb`的安装records双UB bank预取；
这次反馈没有拆开两项实验的独立影响，不据此认定具体瓶颈或其它配置下的收益。

两个设备头文件恢复为`remote-offload-first-benefit-20261022`（`ebb4b6f0b`）的内容：
安装恢复每条有效记录一次656B MTE3，records恢复单份2KiB按需缓存。
raw KV双缓冲、既有双行MTE2 gather、SIMD mirror更新及其独立缓冲不回退。
现有跨slot、交错安装者和乱序records的真实算子测试覆盖保留，不构成实验实现开关。

Torch/ACLNN接口、隐藏runtime、wire、Pool整组提前Gather及分析工具均不变。
只需重编安装C8 OPP，用新进程重新capture；若之前切到了`opp_c8_benefit`，需确认运行
仍加载本次实际构建目录。生产默认`COPY_SFA_MIRROR_SIMD=1`，不是删除mirror更新。
本机仅核对代码与标签一致、接口未变并运行Host解析回归；没有CCE/NPU、真实FX或
VA/GVA/流轨迹验收，服务器仍沿用完整CopySFA→APPLIED和连续replay检查。

## 1. 状态与范围

- [x] `A5CopySfaMtpC8` 与 caller-owned Torch 接口、标准 C8 构建注册。
- [x] V0 的 hit/tail/staging 路由、656B 安装、单个请求写入者更新 mirror。
- [x] 固定 H32 的 UB 容量收紧；原 C8 SFA 数学/模板 stride 不变。
- [x] 独立 mock reply 单测。
- [x] 单算子 msprof 配对解析、固定 miss 性能穿刺、1% 红绿准入提示。
- [x] raw 双缓冲按物理地址等待复用；末 chunk 先发布 L1-ready，再提交安装。
- [x] 每 AIV 缓存已确认的 group/generation；query 收尾移至本轮 V1/V2 下发后。
- [x] CPU 在 DU 归并中生成 miss plan；v3 三元组回包；CopySFA 直接 MTE 加载路由，删除 Match。
- [ ] 服务器 CANN/CCE 编译、编译器资源报告与设备功能验证。
- [ ] 延迟 completion 时的真实流水/尾部 drain 验证。
- [ ] BS32、union miss=400 的单算子性能准入。

开发机没有 CANN/NPU，CPU 回归只证明源码约束、脚本与解析，不等于硬件验证。

数学骨架复用仓内 `sparse_tail_attention_mtp_c8`（原 vendor 清单见 README）。
source-aware gather 借鉴内部 `nano-vllm-ascend-DeepseekV32` 的
`origin/ops_a5@31667d8fe551d79fd58351d6d39e9069c56368dd` 中 BF16 MTE CopySFA：
`MapVirtualToken`、`ProcessMtePrefetch`、`CopyMissRowsToHbm`。不复制旧的 BF16 布局、
单 query 假设或 400 miss 上限，也不增加旧 futureWorkspace 的 GM 中转。

## 2. 接口和地址归属

```python
torch.ops.nanovllm_dsa.copy_sfa_mtp_c8_out(
    query, packed_kv, prepared_slots, block_table,
    actual_q, req_pool_entries, generation, ordering_ticket,
    mirror, scale, attention_out, softmax_max, softmax_sum, status,
)  # -> ()
```

| 参数 | 形状、类型 | 读写语义 |
| --- | --- | --- |
| query | BF16 `[4B,32,576]` | 读，MTP3 的四路 query |
| packed_kv | FP8 E4M3FN `[P,128,1,656]` | 读写；656B 是混合存储，不是656个 FP8数学量 |
| prepared_slots | INT32 `[4B,1,2308]` | 只读前2048；正数/0为hit slot，负数为 `-(token+1)` |
| block_table | INT32 `[B,HBM pages]` | 逻辑 slot/page → 物理 HBM page |
| actual_q | INT32 `[B]` | 累积 `[4,8,...,4B]`，值不在 Host tiling 读取 |
| req_pool_entries | INT32 `[B]` | request row，与 batch 下标可以不同 |
| generation | INT64 `[ceil(B/16)]` | 执行时读取；沿用连接的全局 layer/group 编码 |
| ordering_ticket | INT64 `[ceil(B/16),2]` | mutable，保留 LISSend 的 generation/error并转发 |
| mirror | INT32 `[R,C]` | 对应层的普通 Tensor view，仅请求 owner 更新 |
| scale | float | attention scale，测试为 `576**-0.5` |
| attention_out | BF16 `[4B,32,512]` | caller-owned 输出 |
| softmax_max/sum | FP32 `[1]` 各一份 | 与原 SFA 一样为不返回 LSE 的占位输出，不读取其值 |
| status | INT64 `[B,4]` | generation、error、union miss 数、layer |

尤其注意：`prepared=-1` 是 miss token0，不是 padding。新算子不读取旧 tail/padding，
也不回写完整 resolved slots。后续 SFA 计算使用 V0 本地路由，不逐 miss 查 GM mirror。

reply、completion、SQ/CQ 等仍由连接持有，不进入 Torch schema/FX。ACLNN
属性仅传已绑定的 runtime 地址与可选 profile 地址。`packed_kv`、mirror、ticket 则仍是
普通图内读写 Tensor，ACLNN 同时声明输入与输出，不能把副作用隐藏成只读参数。

可选 profile 为 fixture 独立分配的 `[layers,B,4,2,32] uint64`。

## 3. 分核、Tiling 与 UB

保留每 `(request,query)` 的计算任务：一个 AIC＋两个 AIV 计算全部32 heads。
不是把整请求交给一个 AIV；只有 mirror 维护固定给 query0/subblock0。

保留 S2=128、V0 每次最多16行、三个 KV L1 buffer、原 QK/softmax/PV/V2 累积。
固定 H32 时，Fixpipe dual-dst 每 AIV 16行，因此只在新算子编译分支收紧容量：

| UB 部分 | 原容量 | 新容量 |
| --- | ---: | ---: |
| BMM1双缓冲＋BMM2结果 | 96KiB | 48KiB |
| V2 输出暂存 | 64KiB | 32KiB |
| 原始 C8 双缓冲 | 21KiB | 不变 |
| 解量化、V1、softmax等 | 不变 | 不变 |
| 路由 / records / 控制 scratch | 无 | 32 / 2 / 2 KiB |
| 稀疏 mirror 流水 | 无 | 5KiB（64条三元组、排序与4行双缓冲） |

上述静态容量估算约198.75KiB/AIV；最终以 CCE 资源报告为准，不能仅凭源码容量认定无溢出。
没有把所有 `s1BaseSize=64` 改成32；VF 的33行 stride 保持不变，实际执行行数仍由
`halfMRealSize=16` 决定。Cube 初始化 UB 时尚未读到 sharedParams，使用固定 H32 容量。

Host tiling 只读取 shape/dtype/scale和隐藏地址。每 query 的 miss 数、records、generation
均在 kernel 中处理。AIC/AIV 使用相同的虚拟长度 `2048+257+q`，尾 tile 不读取 padding。
新路由只影响 V0；旧 RunInfo 中的 query/长度继续供在途 V1/V2 使用。

## 4. V0 融合流程

1. MTE 读取本 query 的2048个 prepared值，用 VF Compare/Squeeze 稳定压紧 hit与miss。
   AR 分别返回实际计数，`hit_count[q]=2048-m[q]`，不能用四路 union miss 数替代。
2. 虚拟序列为 `[hit slots][257+q 个本地 tail][miss tokens]`。
3. hit/tail 阶段不阻塞等 completion；索引写入者每 tile 在 V1/V2 下发后探测一次。
   每 AIV 按 command slot 缓存已确认的 generation，
   切换 query/request 仅重新定位回包范围，不重新等待同组 completion；G0/G1 独立。
4. 首次真正访问 miss 的 V0 chunk 才等待 completion（未确认的零 miss 路径在收尾等待）。
   成功后不再对该 generation 读取 completion 或 DCCI；超时也缓存，避免逐 query 重等5秒。
   检查 v3 header 和本 query 路由长度，以 MTE 将有效路由（最多8KiB）读入已有 ordinals UB。
5. 不再做 token/record 匹配，也不重读更早 query 的 TopK。CPU 给路由附加最早 query 安装位；
   ordinal 为请求内编号，加 request offset 定位 records/payload。两个 AIV 按原虚拟行区间
   各自安装，不重复写同一656B记录；安装 record 分128条读入 UB。没有新增公开 query mask。
6. miss 从 staging 读到 raw UB，同一份数据解量化→原 L1，并经 MTE3写目标 HBM。
7. query0/subblock0 消费12B三元组，Vector生成旧token清除、新token写入patch并排序。
   每64条record按目标64B行归组；每波最多4行，MTE2读入、Vector修改、MTE3写回。
   不搬owners，不扫描整个mirror，也不让AIC承担索引工作。
   本轮计算不读更新中的mirror；仅completion轮询保留DCCI，reply在确认后才首次读取。
8. 小批索引 Compute/Queue/Write 分别放在KV等待前、KV已就绪后、L1提交后。
   同批两份patch bank允许前瞻，跨批写回完成后再读下一批，避免同一行丢更新。
   未完成索引在Q0尾部drain，raw安装仍按原物理buffer保护并在kernel末尾汇总。
   检查安装总数等于union miss数。外部仍须等算子整体完成后才能APPLIED。

第一版的等待位置仍有局限：软件循环先执行 V0(n)，再推进 V1(n−1)/V2(n−2)。
首个miss chunk阻塞时，前面的本地计算可能尚未全部排空。没有同时重写Cube/Vector调度，
也没有声称整个hit/tail窗口都可用于掩盖。

raw UB 行 stride为672B，安装只写656B。复用同一物理raw buffer前同时满足：原队列的
V→MTE2、新增MTE3→MTE2；MTE2→MTE3保证安装源就绪。纯hit chunk不新增安装Event，
但若它复用上一轮有安装的buffer，仍须等待。事件由TPipe分配，不占用原V1/V2的持久信号。

### 4.1 流水顺序优化与边界

纯 hit chunk 使用独立 `LoadHits` 热循环：只在入口判断一次区域和错误状态，不逐行
判断 hit/tail/miss、不清空 `installDst`、不检查首次加载计时；profile 开启时在入口
记录首次本地加载下发位置。KV 使用已有 `GlobalTensor` 的偏移寻址，请求 block table
基址和固定 copy/padding 描述符移到循环外。相邻行配对失败时保留已查出的下一行
offset，避免再次读取同一个 slot 和 block table。每行仍有一次 slot→page 查表；
这不是消除了全部 Scalar，也没有把 Scalar 查表替换成 Vector gather。

hit 快路径只接受完整的纯 hit chunk；不用于 tail、混合边界、miss 或错误补零。
双行合并仍采用原来的贪心顺序，逆序/重复/大 gap 不重排行，实际 DMA 描述符序列和
字节量不变。raw Event、安装归属、completion 与 Cube/V1/V2 均不改，便于单独观察
Scalar 下发路径的影响。无安装时不读取旧 `installDst`，下一次通用 Load 会重新初始化。
本机临时地址检查覆盖1–16行、随机/连续 slots、随机 page、逆序/重复和大跨度，共
30,000组；未新增 mock 测试文件。此检查不代表 CANN 编译或设备性能已经通过。
先以 `--misses 0` 比较 MarkStamp16→17 的 Scalar 下发窗口、query 周期和无打点总时延，
再检查 `--misses 100/400`（分别运行）的数值与安装结果。

纯 miss chunk 另走 `LoadMisses`：先沿用 `LoadPlan` 确认 completion、加载本 query
路由，再在入口检查一次区域。每行 route 只读一次，两行共用请求 payload 基址；
源地址直接用 request-local ordinal×656 定位。Load 不读取 records/目的页表，
原 `installDst` Scalar 数组暂存带安装位的 route，非安装者存哨兵；未新增 UB。
hasInstall 在纯 miss chunk 结束时写一次，首次 miss 计时判断移出热循环。

两行 ordinal 递增时用一条 blockCount=2 的 MTE2：srcStride=(ordinal1-ordinal0-1)×656，
只读取两行有效数据、不读取 gap；UB 每行仍为672B。合法递增16行 chunk 从16条提交
降为8条，重复/逆序和奇数尾行退回单行，安装位不同也不会改变 raw 行与目的的对应。
协议 miss 上限由 Wait 校验，编译期检查它产生的最大跨度不超过 srcStride 范围。
非法 ordinal 保留错误码；失败 pair 不下发，剩余行走原错误补零并完成核间握手。

安装目的准备后移到 `Install()`：调用方先提交解量化和 UB→L1，然后
`PrepareInstall` 将暂存 route 经 records.slot/物理页表转换成64位目的地址，再安装。
纯 miss 与混合 tail/miss 都不再让源 MTE2 等待这段查址；非安装者不做查址。
非法 record 此时仅报错并跳过本 chunk 的安装，不覆盖已经加载/供 Cube 使用的 raw；
调用方仍释放队列，完整数学流水与最终错误 status 继续完成，不发布成功 APPLIED。
MTE2→MTE3 源就绪、每份 raw 的 MTE3→MTE2 复用依赖、L1 优先和最终 drain 保持不变。
没有新增下一 chunk 的预取，也没有向量化目的查址；Record 缓存未命中仍有 MTE2→S
等待，只是等待发生在当前 chunk 的计算供数指令下发之后，收益必须用设备时间线确认。
`install_submit_us` 现在包含 PrepareInstall 的查址/记录等待；不能将其增加直接解释为
MTE3 变慢。first_miss_tick 仍在源加载入口，v0_window 包含后移的准备，完整 kernel
时延口径不变。无新增 completion 探测、query 重排或协议字段。只需重编 C8 OPP，先运行已有
真实单算子 `--perf --misses 0/100/400/500`（分别运行），再做真实 Pool 链路比较。
本机临时地址/归属/错误检查不入库，不代表 CANN 编译、DMA 事件或设备数值已验证。

raw A/B 各自记录安装完成事件。`Install(A)` 之后只 Set，不立即在 MTE2 上 Wait；
`AcquireRaw(A)` 才消费这个事件，因此 Load(B) 不再无条件等待 Install(A)。根据实际
`GetPhyAddr()` 区分两份缓冲，不假定队列严格按调用序号交替；pending 状态不随 query 重置。
`FreeTensor` 不等于安装完成，仍由原队列约束 Vector 读取结束，新增事件约束 MTE3读取结束。

无安装 chunk 恢复原生 raw 释放位置：`Load` 完成地址解析后保存 `NeedsInstall()`，
纯 hit/tail、无需本 query 安装的共享 miss，以及已报错而不再安装的 chunk，均在
`DequantKv` 后立即 `FreeTensor(raw)`，再处理独立的解量化输出队列和 UB→L1。
含有任一实际安装行的 chunk 仍在 `L1Copy → Install` 后释放，每条路径只释放一次。
无安装 chunk 不再调用空的 `Install`；下一次 Load 前的 `AcquireRaw` 始终保留，
因此上一次 miss 遗留的 MTE3 pending 不会被提前释放绕过。没有新增 Event/Barrier、
缓冲区、tiling 或 Torch 参数，原生 SFA 不变。

这是流水优化候选，不预先承诺收益。重编 C8 OPP 后先测 BS32/miss=0，再测400验证
安装和跨query复用；观察相邻query启动周期及 Cube 同类计算间距，而不是将单个 chunk
的差值直接乘次数。开启 MarkStamp 时，纯 hit 的 phase22（Scalar）现在在 L1下发前，
phase21不再出现；phase22 是队列释放下发位置，不表示 Vector 已实际读完 raw。

固定容量下，每 AIV 的满 tile 通常是四个16行chunk。新 MTE3 下发次序为：

```text
L1Copy0 → Install0 → L1Copy1 → Install1 → L1Copy2 → Install2
        → L1Copy3 → L1_READY → Install3
```

空的尾 subblock 也发布一次 ready；不能因为没有行就跳过原核间握手。
这不是硬件优先级设置，也不是全量安装脱离关键路径：前面chunk安装仍在ready前，
只有末chunk安装排在ready后。不增加raw缓冲或GM future workspace，也没有提前预取miss KV。

`FinishQuery` 不再挡住最后一个L1-ready或本轮V1/V2下发，但保留索引收尾、MTE3→S和
128B功能记录，仍可能延迟下一轮Scalar下发。首个miss仍可能阻塞尚未排空的本地流水。
这些保守收尾仍存在；路由匹配则已由 CPU miss plan 替代。不得据源码顺序宣称其成本已完全掩盖。

本次优化仅在 `COPY_SFA_MTP_C8` 分支生效；原生SFA、LISSend、Pool及图接口不变。
CPU回归抽取真实 `AcquireRaw/Install/DrainRaw/Wait/LoadPlan` 方法，覆盖事件配对、非交替
分配、跨query复用、同组不同request offsets、generation更换和超时。它不模拟设备执行。

设union miss数为U，四路引用总数为R，KV逻辑流量从
`U×656 staging读 + U×656安装写 + R×656 SFA读` 变为
`R×656 staging读 + U×656安装写`。只省U×656，URMA流量不变。
BS32/miss400为8,396,800B；不能把完整slots表大小当成全部净收益。

## 5. 构建与最小单测

### 5.1 PipeTimeline 的 MarkStamp 诊断

当服务器工具不支持 `InstrTimeline` 时，使用已支持的 `PipeTimeline` 加设备侧
`AscendC::MarkStamp`。原生 `A5SparseTailAttentionMtpC8` 和 `A5CopySfaMtpC8` 共用
计算阶段标记，CopySFA 额外标记路由、completion 等待、安装与收尾。

默认关闭；只重编 C8 OPP，无需重编 extension、hcomm 或 Pool：

```bash
SFA_MARKSTAMP=1 BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh
```

默认 `SFA_MARKSTAMP_AIV=-1`，在各 AIV 上标记前32个请求的四路 query，以免固定核未被
profiler 采到。若需要缩小范围，构建时加 `SFA_MARKSTAMP_AIV=0`，只保留
`AscendC::GetBlockIdx()==0` 的 AIV；这是 kernel 编号，不是 Insight 物理核编号。
诊断后用 `SFA_MARKSTAMP=0` 重建恢复基线。配置只写入生成工程，不修改源文件中的默认值，
`build_and_install.sh` 同样继承上述环境变量。无需给 Python 增加开关。

采第一对 warmup 中的目标算子，不启用额外手工 profile：

```bash
msprof op --replay-mode=application --warm-up=0 \
  --kernel-name='A5CopySfaMtpC8*|A5SparseTailAttentionMtpC8*' --launch-count=2 \
  --aic-metrics=Default,PipeTimeline --output=./opprof_sfa_marks_m0 \
  python3 test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 0 \
    --layers 1 --execution eager --perf --warmup 1 --iterations 1
```

另跑 `--misses 400`，输出改为 `./opprof_sfa_marks_m400`。导入生成的
`visualize_data.bin`，在时间线搜索 `MarkStamp`。首次调用用于定位流水，不作为稳态性能。
当前只有源码/本地回归检查，MarkStamp 的 CANN 编译与实机显示仍需服务器确认。

标记 ID：`request * 128 + query * 32 + phase`。反解为
`request=id//128`、`query=(id%128)//32`、`phase=id%32`；AIV/subblock 从轨道区分。
例如 request0/query1 的 QueryBegin=32，request0/query1 的 Output=36。
4092/4093/4094 为全核收尾专用 ID，不解释为 request31/query3 的任务。

| phase | 标记 | 流水与含义 |
| --- | --- | --- |
| 0 / 1 | QueryBegin / L1Available | Scalar：第一个 V0 的 L1 buffer 等待前/后 |
| 2 | RouteReady | Scalar：CopySFA prepared slots 加载与压紧完成 |
| 3 | V0End | MTE3：最后一个 V0 返回处；包含该 tile 安装，不等同于首次 L1-ready |
| 4 | Output | MTE3：对应 query 最后一个 V2 的 attention 输出后 |
| 5 / 6 | WaitBegin / WaitEnd | Scalar：仅实际进入 completion polling 时出现；退出也可能是超时，需看 status |
| 7 | PlanReady | Scalar：header 检查及本 query 的 miss plan 装载完成 |
| 8 | FirstMiss | Scalar：首个包含 miss 的 raw chunk，位于 LoadPlan/等待之前 |
| 9 / 10 / 11 | EpilogBegin / IndexDone / EpilogEnd | Scalar：FinishQuery 入口、剩余索引更新结束、状态写出与原有 drain 结束 |
| 12 / 13 | FirstInstallBegin / FirstInstallIssued | Scalar / MTE3：该 query 首次实际安装 chunk 的等待前/安装后 |
| 14 | TailBegin | Scalar：首个包含 tail 的 raw chunk，尚未加载该 chunk |
| 16 / 17 | GatherBegin / GatherIssued | Scalar / MTE2：raw 分配与复用等待前、该 chunk 搬运指令后 |
| 18 / 19 | DequantBegin / DequantEnd | Vector：raw 解量化前后 |
| 20 / 21 | L1Issued / InstallIssued | MTE3：解量化结果写 L1 后、CopySFA 实际安装调用后；无安装 chunk 不再出现21 |
| 22 | RawReleased | Scalar：raw FreeTensor 返回，不表示额外的 DMA 等待完成 |
| 23 / 24 | V1Begin / V1End | Scalar / Vector：BMM1 等待前、softmax 阶段末尾 |
| 25 / 26 | V2Begin / V2End | Scalar / Vector：BMM2 等待前、输出累积阶段末尾 |
| ID 4092 / 4093 / 4094 | FinalDrainBegin / AllSynced / FinalDone | Scalar：CopySFA 最终 raw drain 前、原有 SyncAll 后、最终 status/ticket 写出后 |

16–22 只在 S2 tile=1（从0起）的首个 raw chunk 出现；23–26 只标该 tile 的 V1/V2。
正常 miss=0/400 输入下，这是用于 native/copy 对照的纯 hit 样本，不是每次搬运的计数。
12/13 则专门观察后面的首次实际 miss 安装。一个 query 的 EpilogEnd 可能早于最后 V2，
不能将 FinishQuery 当成整个 query 计算完成；用 phase4 找对应输出，最终状态看4094。

标记不新增 Event、Barrier、GM 记录或 Host 同步。非 Scalar 标记在时间线上可能同时
出现“Scalar 下发点”和“目标 pipe 执行点”；后者只能说明该 pipe 前序工作推进到这里，
不是全核完成。打点有指令开销，密集时也可能丢失；不拿打点版做最终性能准入。
参见 [MarkStamp API](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/ascendcopapi/atlasascendc_api_07_00264.html)
和 [msOpProf PipeTimeline](https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md#pipe流水图)。

### 5.2 原有功能与性能测试

```bash
BUILD_JOBS=32 SOC_VERSION=ascend950 ENABLE_C8_MTP_OPS=1 bash build_and_install.sh

# 不需要启动 Pool；先验证预置 ready 回包
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 1 --misses 100

# 先覆盖纯 hit 和尾 subblock，再测试400 miss；多轮包含 generation/slot复用
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 0 --layers 4 --iterations 3

# 共享 miss、token0、随机 HBM page、每 query 因果 tail、安装与索引状态
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --layers 4 --iterations 3

# 延迟完成，只测 eager；发布用另一 SDMA 流，不依赖空闲 AIV 核
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --delay-us 200 --profile

# GraphEx mock：运行同一个生产 CopySFA，预置 ready；打印并检查 FX
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --layers 4 --iterations 3 --execution graphex

# 错误仍须完成核间 drain，不能卡住 Cube
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --pool-error 2 --iterations 1
```

本次须重编 Pool、Torch extension、普通及 C8 OPP，并重新建链/编图；无需重编 hcomm 库。
mock持有相同布局但未注册网络的HBM，因此它不能证明URMA可见性/GVA正确；真实链路仍需单独验证。
普通功能模式第一轮400 miss，后续静态TopK变为0 miss；性能模式会恢复初始状态，不能混用。
默认超时5秒；错误路径写零KV给在途计算以完成握手，status失败，结果不得继续使用。

## 6. BS32 / miss400 性能穿刺

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_ready
```

每轮恢复初始HBM、mirror、CPU oracle和400条union miss/请求。恢复/H2D、CPU fixture、校验
位于图外；测量只读msprof中的CopySFA和随后同布局原生SFA的设备时长，不插入计时Event。
原生SFA使用已安装的相同KV、相同query及resolved slots。每轮数值与全部KV仍须通过校验。
排除warmup和额外capture调用；按每个原生SFA之前最近一次CopySFA配对。

输出 `COPY_SFA_PERF_JSON`、红/绿 `COPY_SFA_GATE`、目录下一张 `summary.csv`，CSV不含命令。
准入为 `copy_p50 <= native_sfa_p50 × 1.01`；同时报告配对差值和p90，避免只看中位数。
流水改版建议另用 `--profile-dir copy_sfa_pipeline`，避免覆盖旧结果；再用
`--misses 0 --profile-dir copy_sfa_pipeline_hit` 检查纯hit路径是否回退。与历史CopySFA
比较时，必须保持输入、负载和采样口径一致。
这是**单算子融合净开销**准入，不含LI、Pool或mla_proj，不是端到端零开销结论。
原生SFA固定在CopySFA之后，缓存状态可能不同；首版把它作为快速穿刺，不代替完整公平A/B。

需要观察有限等待能否被掩盖时，另跑：

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --perf --warmup 5 --iterations 10 --delay-us 200 --with-msprof --profile-dir copy_sfa_delayed
```

这里的200μs是Host发起延迟，**不是精确设备定时器，也不是Pool延迟模型**；Host调度与
SDMA入队间隙都会影响实际发布时刻。准入读取实际完整CopySFA时长，不能用命令行200μs
直接推导隐藏比例。性能运行关闭细粒度采样；`--profile`另跑诊断，不能混入准入数据。
不使用延迟AIV publisher，避免CopySFA占满计算核后publisher无法调度造成等待环。

单测加 `--profile` 会在运行末尾自动打印阶段 p50/p90、实际 miss 范围和长尾定位，默认
不打印原始 JSON；需要完整记录再加 `--profile-raw`。v3 单测日志可直接在服务器运行
`python test/copy_sfa_profile.py run.log --warmup 5`。表格是核内诊断，不是完整算子时延。

## 2026-10-22：Scatter 双行 MTE3（历史实验，2026-10-26已回退）

以下记录保留实验设计；当前生产编译不再包含此优化，当前实现以上面的回退说明为准。

基线标签`remote-offload-first-benefit-20261022`指向算子/Pool`ebb4b6f0b`，配套框架为
`cac7e2c4e`；不包含工作区未提交的同NUMA跨端口Gather等修改。

安装按raw行序贪心配对两个唯一安装者。目的地址递增、区间不重叠且gap小于INT32_MAX时，
一条`blockCount=2`的MTE3写两条656B；夹在中间的非安装raw行不会被写出。
UB侧步长为`(next_row-row-1)*672/32`个32B块，GM侧步长为两目的656B之间的字节gap。
非对齐搬运自动跳过每行的16B padding；不能把672B写进紧凑656B目标。
逆序、过大gap及单行尾部保持单行写入，安装计数仍按token累计，不按DMA指令计数。

没有新增UB、Event、协议或参数；末chunk先发布L1-ready、每物理raw buffer的安装完成
复用事件以及最终drain保持不变。前几个chunk安装仍可能排在后续L1供数之前，本项不是
全tile安装延后，也不能预先承诺带宽或完整kernel收益。

只重编安装C8 OPP并重启/重捕获；不需重编Pool、extension或框架。使用已有真实算子测试：

```bash
COPY_SFA_MIRROR_SIMD=1 SFA_MARKSTAMP=0 BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh

# 跨slot步长、稀疏安装位、奇数miss、随机物理页；校验完整KV字节和attention。
python test/test_copy_sfa_mtp_c8.py --bs 7 --heads 64 --misses 401 \
  --index-slots strided --install-owner striped --no-update-mirror --layers 2 --iterations 3
python test/test_copy_sfa_mtp_c8.py --bs 16 --misses 2048 --index-slots random \
  --record-order interleaved --install-owner striped --no-update-mirror --iterations 3

# 同样输入分别在基线与新OPP上采集；不要同时打开细粒度profile或MarkStamp。
python test/test_copy_sfa_mtp_c8.py --bs 16 --misses 400 --no-update-mirror \
  --perf --warmup 5 --iterations 100 --with-msprof --profile-dir copy_sfa_scatter_pair
```

`--install-owner first`默认沿用Pool首引用者；`striped`仅在测试fixture中将唯一安装位分给
不同合法引用query，用于覆盖raw中夹杂非安装行，不修改生产Pool的归属策略。
设备矩阵另覆盖miss=0/100/400/2048、BS1/7/16/32、H32/H64、PAD及连续复用。
本机临时描述符/地址检查不是CCE编译、设备同步或性能验收；实际p50/p95/p99以完整
CopySFA设备时长为准，不能只凭install_submit减少判断收益。

## 2026-10-22：安装records双缓冲与前瞻（历史实验，2026-10-26已回退）

以下记录保留实验设计；当前生产编译不再包含此优化，当前实现以上面的回退说明为准。

在双行MTE3提交之后，进一步将安装records从单份2KiB缓存改为两份2KiB bank；每份容纳
最多128条12B三元组，额外UB为2KiB/AIV，增加两个独立MTE2→S事件。窗口按请求起点
对齐，不按全组ordinal直接对齐，尾窗口只读取本请求有效records。

当前16行raw装载及队列ready发布后才调用`PrefetchInstall`。先保护并预取本chunk使用的
最多两个records窗口；有空闲bank时，再预取同一S2 tile内下一chunk首个安装者的窗口。
提交后不立即等待新输入。真正解析安装目的时才等待相应bank；超过两窗口、逆序和重复
ordinal仍按需加载，不要求fixture或未来输入一定单调。不会跨query猜测路由，也不提前
轮询或读取未完成的reply。

```text
raw MTE2 → raw队列ready / 安装源ready
                    ↓
           records MTE2预取（独立bank）
                    ↕
           当前raw解量化 → L1供数/末chunk ready
                    ↓
     等所需records → 解析本chunk目的地址 → 双行/单行安装
```

安装MTE2→MTE3事件保留，但Set移动到records预取之前，Wait仍在安装处：它只描述当前
raw源已经就绪，不能把未来records或mirror预取也纳入安装依赖。每次Set均有正常/错误
路径的Wait；raw A/B原MTE3→MTE2复用保护不变。records bank的复用先消费本bank pending，
再以S→MTE2保护先前Scalar读取；query结束及最终退出都排空未使用的预取。

本轮保留至多16行的Scalar目的寻址和原block table，不增加SIMD地址VF。Scatter不再读
三元组中无关的victim值，但AoS步长仍为3个INT32；mirror自己的输入与算法完全不变。
completion、协议、generation/ticket、唯一安装归属、S2/16行数学tile及公开接口均不改。
未新增GM workspace或KV中转拷贝，miss=0/非安装者不提交新增records DMA。

计时仍使用profile v4：`install_submit_us`累计预取下发、目的准备/records等待和安装下发，
`drain_us`还可能包含未消费预取的排空；这些不是纯MTE3时间，也不能与V0窗口相加。
最早冷窗口、跨窗口fallback及新增Scalar调度仍可能暴露，不能保证收益。

部署仍只重编C8 OPP并使用新进程/图；上述双行测试同时覆盖新缓存。另重点运行：

```bash
python test/test_copy_sfa_mtp_c8.py --bs 7 --heads 64 --misses 129 --index-slots random \
  --record-order interleaved --install-owner striped --no-update-mirror --layers 2 --iterations 3
python test/test_copy_sfa_mtp_c8.py --bs 32 --misses 400 --no-update-mirror \
  --active-batches 32,17,3,0,7 --execution graphex --iterations 5
python test/test_copy_sfa_mtp_c8.py --bs 7 --misses 400 --no-update-mirror \
  --delay-us 1000 --iterations 3
python test/test_copy_sfa_mtp_c8.py --bs 7 --misses 400 --no-update-mirror \
  --pool-error 7 --iterations 3
```

cache边界另覆盖miss=0/1/127/128/129/400/2048和奇数尾行。可在双行提交与本提交之间
使用同样输入比较无打点p50/p95/p99，区分合并与预取收益。本地只有临时生产方法抽取的
ASan/UBSan地址/延迟完成模型及既有profile解析回归；没有CANN/NPU，不能宣称CCE编译、
真实Event资源、FX/VA-GVA或完整设备性能已通过。

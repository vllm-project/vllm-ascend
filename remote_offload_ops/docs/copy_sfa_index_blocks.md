# CopySFA 块级 Vector 索引更新实验

> 历史实验，已退出生产编译。对应代码与开关保存在标签 `wzh/dev-with-owner`；当前使用 [v3 单AIV稀疏 mirror 更新](copy_sfa_mirror_patch.md)。不要按下文开关配置当前版本。

## 范围与状态

目标是验证：以较多的连续 MTE 搬运和 Vector 工作，换掉分散 miss 的逐记录 Scalar
寻址、比较和小包描述符。它不是已经证明更快的默认实现。

- [x] 编译期模式2，256B/512B固定块；现有模式1仍为默认。
- [x] Vector 在 UB 修改 owners、判断旧 mirror 是否有效、安装新 mirror。
- [x] 只在当前 KV 解量化/供数/安装提交之后推进索引；每次阶段数可选1/2/4/5/6/8，默认4。
- [x] 模式2默认两个AIV按对齐块分工；`COPY_SFA_INDEX_AIVS=1`恢复单AIV作对照。
- [x] mirror 双缓冲前瞻：下一块加载先于当前块 VF 下发；两份加载事件独立。
- [x] 模式2的AIV直接输入改为两阶段：提前整批owners、completion后整批records，消费时一次VF应用全部记录。
- [x] 可选[AIC索引输入穿刺](copy_sfa_aic_input.md)：只迁移owners/records，默认关闭。
- [x] 复用真实算子测试，增加分散 token、128K mirror 和512/513条容量边界。
- [x] 本机临时 host 模型：直接包含生产头文件，ASan/UBSan、延迟 MTE3 源复用检查。
- [ ] CCE 编译、UB/Event 资源、真实设备正确性与性能。

不改 Pool DU、wire、Torch Schema、LISSend、KV安装归属或 SFA数学计算。当前H=32路径
由每请求Q0的两个subblock更新各自索引区间，各自在Q0结束前drain；不是跨四路query
的两阶段SFA。模式0/1仍为原单AIV实现，模式2超限回退也仅由subblock0执行。

## 算法和流水

块级路径支持 `cache_slots <= 8192`、`union_misses <= 512`。超过任一条件时该请求
自动使用旧稀疏路径，不截断数据。两套 UB 均在初始化时分配。
以下为 `COPY_SFA_INDEX_AIC_INPUT=0` 的路径；可选AIC中转使用[两次固定交接](copy_sfa_aic_input.md)，
owners提前、records固定在首miss tile，不再逐tile握手。

```text
Q0路由压紧完成 → 每个AIV一次MTE2预取本请求全部owners到私有UB，不在此等待
  → 正常hit/tail供数和计算；completion ready后一次MTE2提交本请求records
  → 后续KV提交后的推进点：消费两份输入事件，一次VF应用全部records到UB owners
  → 对本AIV负责的 mirror 块：
       MTE2 读取旧 mirror
       Vector：final_owners[mirror[token]] != token 则清除
               将落在本块的新 token → slot 写入
       MTE3 写回整个块
  → 分块写回本AIV负责的最终 owners
  → drain → 原 status / kernel 完成 → 外部 APPLIED
```

前提是旧 mirror/owners 一致，本轮 union token/destination 均唯一；这些是现有 DU
契约。最终 owners 在 UB 先更新，因此不需要逐 miss 读取 GM old token 再发4B清除。
Reg Gather/Scatter 的 index 使用**元素单位**，不是字节单位。

### 输入预取与消费拆开

owners属于本地上一轮已完成状态，不依赖本轮远端回复。Q0在prepared路由压紧之后
提交它，避免把32KiB读取插入压紧所需的MTE2→V等待之前。records只能在确认completion
并解析请求offsets后提交；提交处不等待、不运行更新VF，后续KV提交后的推进点才消费。
两个输入各持有一个MTE2→V事件，应用前全部消费，然后复用于原mirror双缓冲。
没有新增UB、Event、AIC服务或跨核握手；`COPY_SFA_INDEX_AIC_INPUT=0`时原AIC实验
的逐tile空描述及ACK全部被编译排除。

8192 slots/400 miss时每AIV输入为32768B owners＋3200B records，两笔DMA，替代
原64＋7笔512B DMA。应用400条记录改为一次VF调用，在VF内部按64 lane循环；
mirror扫描/回写仍按STEP=4分块，不把整张mirror集中处理。现有mirror前瞻、KV安装、
数学流水和Q0 drain边界保持不变。

提前预取时还不知道union miss数：零miss也读owners，但不加载records、不执行索引VF、
不回写mirror/owners。超限records回退也可能多读一份未使用的owners。零miss、回包
错误、未Bind和fallback退出必须消费输入事件，再经V→S确认UB写入完成后才能复用。
这不是免费预取；整笔MTE2会排队并可能延后后续KV，需要单独比较miss=0总时延。
不预取header/records，不把本地owners的稳定性推广到远端reply。

### 双AIV归属与独立推进

`COPY_SFA_INDEX_AIVS=2`将mirror、owners各自按DMA块数分成连续前后两段：subblock0
负责前半，subblock1负责后半。两边不写同一块，块内读改写不会覆盖对方结果。各自
仍读取全部records/owners、在私有UB应用全部本轮更新，因为自己的mirror区间可能引用
任意slot；不按records对半切分。两个AIV使用同样的STEPS上限，无新增跨核Event。

快核可能在慢核读完owners之前回写。这里不依赖两份快照同时取到旧状态：本轮变化
的destination随后都由完整records无条件覆盖成最终token，未变化slot值不变，因此
旧/新混合快照也得到同一最终表。这依赖union destination唯一、写者仅为本次两核、
全部records在查mirror前已应用；若未来只读一半records或允许外部同时改表，则不成立。
mirror按块互斥更新，最终仍通过原全核收尾、status和APPLIED才对外可见。

MarkStamp15/27/31在两个AIV上使用相同逻辑ID，必须按物理核/子核轨道区分，不相加。
profile的G/Q/V表原本就分列两核；mirror长尾摘要也覆盖Q0的两核，union miss仍每请求只计一次。

每个 KV chunk 的后置推进点最多执行 `COPY_SFA_INDEX_STEPS` 个阶段（默认4）：
输入整批提交不占这些推进次数；消费阶段执行一次完整owners VF，随后每阶段预取一块mirror、
计算一块mirror或提交一块写回。可连续跨阶段，完成后立即停止；
不是“每次处理几条 miss”，也不是“每个 Cube tile 的预算”。模式1和模式2的超限回退
不受此参数影响；Q0末尾仍完整 drain，不受次数上限限制。
块内 Token/slot 判定由 Vector 完成，Scalar 不逐条读 records/owners，也不构造
逐记录 DMA；最终仅固定读回64个 lane 的错误标志。镜像块内新记录匹配仍扫描最多
512条 records，但在 Vector/UB 内执行，成本不会消失。

### mirror 前瞻下发

旧双缓冲按 `Load(n) → Compute(n) → Write(n) → Load(n+1)` 下发，只保护复用。
现在改为：

```text
启动：Load(0,A)
稳态：Load(n+1,另一bank) → Compute(n,当前bank) → Write(n,当前bank)
末块：Compute(last) → Write(last) → owners写回
```

每次加载先等该bank上一次MTE3读取结束，然后发布自己的MTE2→V信号。当前块计算
只消费当前bank的信号，不依赖下一块加载完成。相比旧实现增加一个MTE2→V Event，
不增加UB，不改变总读写字节数；N个mirror块仍是3N次推进，首次写回多等一次前瞻下发。
不是增加每次插空工作量，也不是把索引加载移到KV之前。STEP=4跨调用继续推进，
不能保证每次调用恰好含一整组加载/计算/写回。

错误收尾同时消费两份在途加载事件；两份写回源复用与最终owners drain保持原约束。
前瞻只创造重叠机会，MTE3排队、V1/V2的PIPE_V等待及KV争用仍可能限制实测收益。
MarkStamp27在VF之后、31在MTE3写回处；31→27不再应解释成串行加载一块的耗时。

本轮对比基线是用户实测双AIV、STEP=4约439µs；STEP=6约434µs但推进更激进。
后续固定STEP=4比较前瞻下发，不把不同步数或打点配置的结果混在一起。新版本设备
性能待测；模式选择仍默认1，必须显式设置`COPY_SFA_INDEX_PIPELINE=2`进入本实验。

## 同步边界：仍有必要等待

- records/owners 全部输入后用 MTE2→V，随后才能计算最终 owners。
- mirror 块读取后 MTE2→V；修改后 V→MTE3；写回源为该块 UB。
- mirror A/B 复用时保留 MTE3→MTE2：这里下一写入者确实是 MTE2，不是原模式1中
  仅由 Vector 改写的 patch。等待仍会影响共享流水，双缓冲不等于完全异步。
- 最后 owners 写回及错误退出均回收 pending，避免下请求覆盖仍被 DMA 读取的 UB。
- 最终 status 前保留调用方 MTE3→S，APPLIED边界不变。

没有采用未经确认的非阻塞 Event 查询。所谓“插空”只是提交位置和工作量受限，
不是硬件保证恰好塞进300ns空隙；必须通过设备时间线判断是否反而延后下一段KV加载。

## 成本与明确局限

设mirror容量C、slot数S、union miss数U、索引AIV数A，非零miss的索引逻辑流量为：

`8C + 4(A+1)S + 8AU` 字节/请求。双AIV增加一份owners/records读取，但总表写回不重复。

| C / S / U | 单AIV每请求 | 双AIV每请求 | 双AIV的BS32总量 |
| --- | ---: | ---: | ---: |
| 16384 / 8192 / 400 | 199,808B | 235,776B | 约7.20MiB |
| 131072 / 8192 / 400 | 1,117,312B | 1,153,280B | 约35.20MiB |

这是**全 mirror 扫描写回**，并未生成只包含脏块的计划；也重新引入32KiB owners
快照，新AIV路径按整表连续传输。不能把此前稀疏路径“不读整表”的结论套用到模式2。
上述公式适用于非零、未fallback请求；零miss的新预取额外读取`4AS`字节，无索引写回。
512B模式在128K mirror上共有1024块；双AIV每核512块、1536次mirror推进，另加输入
和owners更新。新AIV路径每核共1569步，STEPS=4需约393个插入点，Q0窗口不够。
默认16K mirror则每核225步（原分块输入为302步），STEPS=4需约57个插入点；只说明数量上可能放得下，
不是能完全掩盖的保证，completion晚到或新增Event等待仍可能扩大Cube间距。
此实验用于确认 Scalar/Vector 的取舍，不是可完全掩盖的承诺；若全扫失败，应评估
块计划或不同状态布局，而不是继续缩小传输粒度。

额外 UB：owners32KiB、records4KiB、双镜像块1KiB、错误标志0.25KiB（512B模式）。
加上保留的默认稀疏 scratch7KiB和当前基础约192.75KiB，显式总量约237KiB/AIV；
256B模式约236.5KiB。最终以 CCE 资源报告为准，Event余量也需服务器确认。

## 服务器验证

只需重建/部署 C8 OPP 并启动新进程，不需重编 Pool/hcomm。扩展接口未改变。

```bash
COPY_SFA_INDEX_PIPELINE=2 COPY_SFA_INDEX_BLOCK_BYTES=512 \
  COPY_SFA_INDEX_AIC_INPUT=0 COPY_SFA_INDEX_AIVS=2 COPY_SFA_INDEX_STEPS=4 \
  BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh

# 功能：随机目标、分散 token、跨轮 miss→hit；保留全部数值与 mirror/owners 断言。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --index-slots random --miss-pattern random --layers 2 --iterations 3

# 容量回退和空 slot；再分别测 misses=0/1/63/64/65/100/500/512。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --misses 513 \
  --index-slots free --miss-pattern random --iterations 3

# 无细粒度打点的性能；另用默认16384容量区分整表扫描成本。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --source-capacity 131072 --index-slots random --miss-pattern random \
  --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_blocks512
```

改 `COPY_SFA_INDEX_BLOCK_BYTES=256` 重编作粒度对比；改 `COPY_SFA_INDEX_PIPELINE=1`
重编恢复原路径。所有对比必须用同一组输入参数和新输出目录。
先固定512B，分别用 `COPY_SFA_INDEX_AIVS=1/2`、`COPY_SFA_INDEX_STEPS=4/5/6` 重编对比，
只改一个变量；构建日志打印实际值。完整支持的STEPS为1/2/4/5/6/8，默认改为4。
`build_and_install.sh` 同样继承环境变量。新AIV两阶段输入在绑定reply后，首次索引写回
需5次阶段推进（Apply、Load、Prefetch、Compute、Write），对应STEPS=4的第2个
可用KV插入点；原分块输入需要约82次。输入等待/VF工作仍存在，不是时延预测。
增大步数不减少总扫描量；跨阶段时会执行原有Event等待，可能延迟下一段KV供数。
重点观察27/31是否提前到9之前、9→10是否缩短，以及Cube间隔与无打点kernel总时延。
细粒度分析另跑 `--profile`；MarkStamp仍用现有 IndexRecords/IndexOwners/IndexCompute/
IndexWrite 标记，不把不同流水和不同核的阶段耗时直接相加。

本机检查不模拟真实指令调度、cache、UB对齐或 CCE intrinsic 重载，不能代替设备测试。
临时模型留在 `/tmp`，不作为独立伪算子测试加入仓库。

# Remote DU 共享协议

当前为 **v3 victim 三元组＋CPU miss plan**：回包携带每 query 紧凑路由和 victim token；Pool、Torch extension、普通及 C8 OPP
须同时更新并重新建链。`Response.duNs/gatherNs` 保留但填 0，含义是未采集。
路由算法见 [CPU miss plan](cpu_miss_plan.md)，当前索引算法、验证与部署见 [稀疏 mirror 更新](copy_sfa_mirror_patch.md)。

本文记录历史传输约定。[Pool 侧说明](remote_du_pool.md)介绍执行流程。
源码依据：[业务结构](../aiv_urma/remote_du_protocol.h)、
[公共控制面与命令环](../hcomm_kernel/raw_ub_hybrid_protocol.h)。

整网 selection v5/v6 新增 [Full 触发整组 Gather](full_triggered_group_gather.md)：
capability=128、Init.reserved 位4，原 POD/8槽布局不变。新整网不发送逐层 GATHER_ONLY；
独立 v3 fixture 和显式旧连接不变。各层 reply generation 与组 ticket generation 分离，
组末 APPLIED 一次校验所有层 status；不能把本页 v3 的逐层模型直接套用于 selection 组。

## 1. 范围与记号

当前业务 capability 位值为 2、命令 mode=4、业务 version=3；不要与公共控制面的
version 混淆。

| 记号 | 含义 |
| --- | --- |
| L / R / S / C | 层数 / 会话请求数 / 每请求历史 HBM slot 数 / 历史 token 容量 |
| B / G | 固定执行 batch / 当前命令请求数，`1≤G≤16` |
| M | 当前命令所有请求的 unique miss 总数，不跨请求去重 |
| K / Q | 每路 2048 个 TopK / MTP3 四路 query |

所有偏移与字节数以下表为准；结构体直接传输，未定义跨异构 ABI 的独立序列化格式。
固定参数：128 token/page、656B/token、8 个命令槽、单 jetty。
新增 index sharing、delta TopK、动态 Put 等想法不属于当前已实现 ABI。

## 2. 图外初始化与资源交换

普通 Host TCP 交换双方 Jetty/segment 描述，NPU 通过 HCCP 导入，Pool 通过 URMA 导入。
连接 runtime 保存注册地址和 SQ/CQ；这些资源不进入图内 Torch schema。
公共资源结构的字段以公共协议头为准，关键路由为：

| 资源信息 | 提供者 → 使用者 | 用途 |
| --- | --- | --- |
| Pool command GVA、槽数/stride | Pool → NPU runtime | AIV WRITE 请求 body 与 commit |
| NPU stagingGva/stagingBytes | NPU runtime → Pool | 每个命令槽的回复区 |
| NPU deviceControlGva/deviceControlBytes | NPU runtime → Pool | completion 写入基址 |
| 双方 Jetty、导出 segment/token 描述 | 双方图外 runtime | 导入远端访问资源，不是 token 级地址表 |

业务 Init 和 owners 只在初始化时上传。Init 为 64B，偏移相对结构起点；写入方为
NPU Host runtime，读取方为 Pool Session：

| 字段 | 偏移 | 类型/字节 | 含义 |
| --- | ---: | --- | --- |
| version | 0 | u32 / 4 | 业务版本 3 |
| requests | 4 | u32 / 4 | R |
| layers | 8 | u32 / 4 | L，1～128 |
| sourceCapacity | 12 | u32 / 4 | C，8192～262144，128 的倍数 |
| slots | 16 | u32 / 4 | S，2048～C，128 的倍数 |
| tailTokens | 20 | u32 / 4 | 当前固定 256 |
| batch | 24 | u32 / 4 | B，`1≤B≤R≤32` |
| reserved | 28 | u32 / 4 | 保留，无业务语义 |
| seed | 32 | u64 / 8 | Pool C8 fixture 数据种子 |
| reserved64 | 40 | u64[3] / 24 | 保留，无业务语义 |

Init 后上传 `owners: INT32[L,R,S]`，共 `4LRS` 字节，内容为 token ID，空 slot 为 -1。
Pool 据此建立 confirmed residency；owners 只保留在 CPU，NPU 不再分配 HBM owners。当前历史 KV 由 fixture 生成，不通过 Init 上传。
未实现任意 request handle 注册、PD manifest、真实 page 数据上传或动态版本发布。

## 3. 请求与 TopK

请求 body 的写入者是 LISSend AIV，读取者是 Pool；TopK 保持逻辑 token ID，
不传本地 hit slot/负数 miss 编码。Consume 改用 LISSend 另写的普通图内 attention_slots。
命令槽 stride=`0x82000`，commit 在槽内 `0x81ff8`，单独 WRITE 8B generation。

### Request：64B，位于槽内 offset=0

| 字段 | 偏移 | 类型/字节 | 含义 |
| --- | ---: | --- | --- |
| generation | 0 | u64 / 8 | 本轮标识，0 保留，与 commit/completion 对应 |
| payloadBytes | 8 | u32 / 4 | 仅 TopK 字节数：`32768G`，不含头和描述符 |
| mode | 12 | u32 / 4 | 4，Remote DU |
| version | 16 | u32 / 4 | 3，业务版本 |
| layer | 20 | u32 / 4 | Session 内层号，由 generation 的执行序号推导 |
| batch | 24 | u32 / 4 | 本命令 G，不是整批 B |
| group | 28 | u32 / 4 | 当前 batch 的通信分组号 |
| reserved | 32 | u64[4] / 32 | 当前清零，不赋予业务语义 |

### Descriptor：每项 64B，数组位于槽内 offset=64

固定预留 16 项，实际有效 G 项。下表偏移相对单项起点。

| 字段 | 偏移 | 类型/字节 | LISSend 来源与 Pool 语义 |
| --- | ---: | --- | --- |
| requestHandle | 0 | u64 / 8 | 请求池 row+1；定位该 request/layer，不是命令内下标 |
| appliedGeneration | 8 | u64 / 8 | 本地上轮安装且 SFA 消费完成的确认；首轮 0 |
| kvVersion | 16 | u64 / 8 | 当前固定 1，不代表已有动态 page 发布 |
| committedTokens | 24 | u32 / 4 | fixture 为 `C+256` |
| tailBegin | 28 | u32 / 4 | fixture 为 C |
| queryLengths | 32 | u32[4] / 16 | 第 q 路为 `committedTokens+q+1` |
| validTopk | 48 | u32[4] / 16 | 当前每路固定 2048 |

这些长度规则只适用于当前 fixture，不是对真实 Decode accepted 长度的推导方式。
四路 TopK 是请求内逻辑 token ID，各路严格升序，历史范围 `[0,C)`，允许不同 query 重合。
Pool 默认 `pairwise_unchecked` 信任此输入契约，不在每轮热路径重新检查逐 token 的顺序/
范围；不允许重复、负数或 INT32_MAX padding。生产不保留算法选择开关；输入校验放在
链外单测或离线重放，不能把历史 A/B 参数传给当前生产 Pool。

TopK 位于槽内 offset=`64+16×64=1088`，类型 INT32 `[G,4,2048]`。
一次 body WRITE 为 `1088+32768G` 字节，随后 commit WRITE 为 8B。
不传每个 token 的 GVA、整张 DRAM 表或 ordering ticket；也不传 score。

## 4. 回复与传输量

回复写入者是 Pool，读取者是 NPU Consume 或 CopySFA。NPU 第 s 个回复槽的基址为
`stagingGva+s*kReplyStride`，以下偏移相对该槽起点。

### Response：64B，offset=0

| 字段 | 偏移 | 类型/字节 | 含义 |
| --- | ---: | --- | --- |
| generation | 0 | u64 / 8 | 对应请求 generation |
| status | 8 | u32 / 4 | 0 OK、1 BAD_REQUEST、2 BAD_STATE、3 NO_VICTIM、4 BAD_PAGE |
| missCount | 12 | u32 / 4 | M |
| duNs | 16 | u64 / 8 | 保留，当前填 0 |
| gatherNs | 24 | u64 / 8 | 保留，当前填 0 |
| version | 32 | u32 / 4 | 3，拒绝旧布局 |
| routeCount | 36 | u32 / 4 | 当前命令四路 miss 引用总数 N，不是 unique miss 数 M |
| routesOffset | 40 | u32 / 4 | `Align64(512+12M)` |
| metadataBytes | 44 | u32 / 4 | `Align64(routesOffset+4N)`，实际发送长度 |
| reserved | 48 | u64[2] / 16 | 保留 |

状态枚举不意味着每种错误都有独立恢复机制。duNs/gatherNs 不包含后续网络回传。

| 数据 | 槽内偏移 | 类型/shape | 语义 |
| --- | ---: | --- | --- |
| miss_offsets | 64 | u32 `[G+1]` | 第 i 个请求占 `[offsets[i],offsets[i+1])`；首项 0，末项 M |
| query_offsets | 192 | u32 `[16,5]` | 有效前 G 行，各 query 在路由数组的全组元素区间 |
| install_records | 512 | INT32 `[M,3]` | 每项 `{token,slot,victim_token}`，每请求内按 token 升序 |
| routes | routesOffset | u32 `[N]` | bit31 为安装归属，低31位为请求内 union miss ordinal |
| payload | 2097664 | UINT8 `[M,656]` | 第 j 条 payload 对应第 j 条 install record |

victim_token 在 Pool Commit 前从旧 owners 读取，空 slot 为 -1。成功请求保证本轮 victim 与新 token 集合不相交，且 victim 不属于本轮 hit；目的 slot 和新 token 各自唯一。
这些不变量由 CPU 回归检查，不在生产热路径追加集合扫描。

records 前预留 64B 头、128B request offsets、320B query offsets。
`Mmax=Nmax=16×4×2048=131072`；payload 起点为 `Align64(512+12Mmax+4Nmax)`。
`kReplyStride=2097664+656Mmax=88080896` 字节，容量与实际发送量不同。
每请求 `query_offsets[i,0:5]` 是全组 routes 数组的元素偏移；零 miss 时五项相等。
低31位 ordinal 必须加 `miss_offsets[i]` 才能访问全组 records/payload。
bit31 只属于最早引用该 miss 的 query；同 query 的两个 AIV 再按各自虚拟行区间安装。

成功时发送：

```text
metadata：Align64(Align64(512 + 12M) + 4N) 字节
payload ：656M 字节；M=0 时省略这次 WRITE
completion：8B generation
```

不发送有效 metadata 与固定 payload 起点之间的预留空洞；NPU 错误处理先检查 header。
completion 地址为
`deviceControlGva+0x82000+s*64`，每槽独立 cache line，仅首 8B 写 generation。

例如 BS32、两个 G16、每请求 400 个 unique miss、四路合计 1000 次 miss 引用：
请求含 commit 共 1,050,768B，payload 共 8,396,800B；metadata 每组 141,312B，
两组 metadata 与 completion 共 282,640B。N 取决于四路重合，不能仅由 M 推断。
这些是应用层传输字节，不含链路协议头；时间预算见 [README](../README.md)。

## 5. 发布、确认与复用

当前发布顺序如下；本地 CQE 与远端安装完成不是同一个事件。

```text
NPU：body WRITE → commit WRITE（strong placement + completion ordering，整链异步提交）
Pool：观察 commit → 检查上轮确认 → PrepareUpdate → gather
      → payload WRITE → metadata WRITE → completion WRITE → 末条 CQE
      → CommitIndexUpdate（CPU 本地，为下一轮提前更新索引）
NPU：completion 匹配 → Consume 安装/更新 mirror → SFA → 本地 APPLIED
下次同 request/layer 请求：Descriptor.appliedGeneration → 与 CPU committed generation 一致性检查
```

Pool 同一 ordered chain 仅末条 completion 带 SIGNALED；本地 CQE 前不得复用源缓冲。
没有独立 META_READY 提前发布，也没有新增发送/确认轮次。
APPLIED 不是当前单独发送的网络命令，而是本地写入、下轮描述符捎带的确认。
同一 request/layer 的下一轮 TopK 必须在上一轮 SFA 完成后发送。
Pool 回包后允许提前更新供下一轮使用的预期 residency，但不代表当前 HBM 已安装；
不能因此提前复用 staging/slot。APPLIED 字段不再触发重的 CPU 索引提交。

| 区域 | 写入者 → 读取者 | 复用/所有权约束 |
| --- | --- | --- |
| command body / TopK | LIS AIV → URMA、Pool / 链外校验 | 保留原命令槽生命周期；不会提前复用在途 reply/completion |
| commit | LISSend URMA → Pool poller | 独立发布行，Pool 不清零旧 commit，按 generation 判新命令 |
| reply / completion | Pool URMA → Consume AIV | completion 精确匹配本轮；消费完成后复用对应槽 |
| NPU owner / mirror | 对应 request 的 Consume AIV → 后续 LISSend / Consume | 同 request/layer 安装按序，旧 owner 与新 mirror 一起更新 |
| attention_slots（非注册区） | LISSend MTE → Consume MTE/Scalar → SFA | 每 query 独占 2308 项；前 2048 项先写 hit slot/负数 miss，消费后才是合法 SFA slots |
| APPLIED | APPLIED AIV → 下轮 LISSend AIV | 每 request/layer 独立 64B 行，依赖 SFA 完成而非仅 Scatter |
| status / count | Consume MTE → APPLIED / SFA | 独立字节范围写出，避免不同核回写同一共享 cache line |

不能仅凭环下标相同复用仍在使用的区域。

错误响应或超时不发布 APPLIED，应结束会话重新建链。关闭前同步全部设备工作；最终
未确认的乐观索引及尚未回包的 pending journal 随会话丢弃，不导出为可迁移 confirmed 状态。
跨连接保留、显式最终 drain、PD 交接与 Put ABI 均为后续工作。

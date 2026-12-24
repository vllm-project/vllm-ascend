# Remote DU 内存池实现

当前部署以 [无打点生产基线](remote_du_clean_baseline.md) 为准：固定 pairwise_unchecked、
无预取、无 pipeline、无 Pool 阶段计时；下文涉及历史 A/B、capture 或可选路径的说明
仅适用于清理前 tag，不能继续使用这些参数启动新 Pool。

本文说明 Pool 的数据与执行模型。交互字段类型、偏移和完成契约见[共享协议](remote_du_protocol.md)。

## 1. 范围与代码入口

当前是单连接、单 jetty、656B KV 的功能原型。历史 KV 在初始化时生成，尚不是具有
动态分配、PD manifest、Put 和跨连接共享能力的存储服务。新设备链路验证进度见
[README](../README.md)；CPU 单测通过不代表 NPU/URMA 端到端已通过。

| 模块 | 职责 |
| --- | --- |
| [sorted_du.h](../host_offload/sorted_du.h) | 独立有序 DU；PrepareUpdate/CommitIndexUpdate，无 Torch/URMA/polling 依赖 |
| [remote_du_session.h](../host_offload/remote_du_session.h) | 初始化、请求状态、持久化 worker、页表与 gather |
| [urma_mock_pool.cpp](../test/urma_mock_pool/urma_mock_pool.cpp) | TCP 资源交换、反向导入、命令轮询、URMA WRITE/CQE |

## 2. 静态存储与请求路由

Pool 一次分配 CPU 字节数组 `backing_`，逻辑布局为：

```text
[Layer, Request, Page, TokenInPage, TokenBytes]
[L,     R,       C/128, 128,         656]
```

它不是 Torch Tensor。另有 CPU VA 页表 `pageBases_[L,R,C/128]`，初始化时各项指向
连续 backing 中的对应 page；每层每页有效数据为 `128×656=83968B`。
这不是旧 benchmark 的分离 CKV/KPE block 布局。

当前请求 handle 为 Session 内的 `row+1`，命令内的 batch 下标不是请求身份。
对于命令第 i 个请求：

```cpp
row = descriptors[i].requestHandle - 1;
state = states[layer * R + row];
page = token / 128;
offset = (token % 128) * 656;
source = pageBases[(layer * R + row) * (C / 128) + page] + offset;
```

`source` 是 CPU gather 使用的本地 VA，不是 URMA GVA。DU 选择的 HBM destination slot
与 DRAM source page 是两套映射。不同请求中相同 token ID 通过各自的 row 分开定位。
当前未实现逻辑 page 到共享物理 block 的 manifest 解析，也没有 Put 完成后的增量发布。

## 3. Pool 消费和产生哪些字段

下表仅说明处理动作；字段与 shape 的唯一详细定义见 [共享协议](remote_du_protocol.md)。

| 输入 | Pool 的处理 |
| --- | --- |
| Init、owners | 建立 `[L,R,S]` 独立 residency，分配静态 KV 和页表，启动 worker |
| commit、Request.generation | 轮询命令槽，确认本轮命令并防止重复处理 |
| mode/version/layer/batch/payloadBytes | 选择 handler，确定层与本组数据范围 |
| Descriptor.requestHandle | 定位该请求的 DU 状态和 DRAM 页表 |
| Descriptor.appliedGeneration | 检查上一轮 NPU 已消费；不再在请求入口执行索引提交 |
| 其余 Descriptor 字段 | 校验当前固定 fixture 的版本、长度与四路 TopK 契约 |
| TopK `[G,4,2048]` | 四路有序归并、分类 hit/miss、选择安装 slot |

| 输出 | 内容及消费方 |
| --- | --- |
| Response | generation、状态、总 unique miss 数、DU/gather 纳秒计时；由 NPU/诊断读取 |
| miss_offsets | 本组各请求的 miss 前缀和；NPU 据此划分 records/payload |
| Install records | 每个 unique miss 的 `{token,slot}`；NPU 更新 mirror 并安装 KV |
| payload | 与 records 一一对应的紧凑 656B KV；由 AIV 消费 |
| completion | 本轮 generation；通知 NPU 回复已发布 |

Pool 不接收整张 NPU Indexer block table，不接收 ordering ticket，也不回传完整的
attention_slots、UnionOrdinal 或 sourceRefs。

## 4. DU 与 gather 执行顺序

每组：PrepareUpdate → gather chunk(s)/WRITE → metadata WRITE → completion WRITE →
CommitIndexUpdate。由一个网络线程非阻塞推进；每次 WRITE 保留 SIGNALED/CQE。
默认一个命令在途，`--du-concurrency 2` 启用两个独立上下文与 reply 区间；
`--du-workers 32` 允许两个 G16 的请求同时计算。持久 worker 使用 acquire/release
接收任务，忙等待，无 notify_all 或每次新建线程。

PrepareUpdate 包含四路归并、resident 顺序扫描、保护 hit 和分配 free/victim slot；
只生成 pending 更新。CommitIndexUpdate 更新 CPU token→slot 与 owners，不再重建完整 sorted residents，不代表
NPU 已安装/消费。按真实 request/layer 做在途独占检查，不能只按 group 判断数据依赖。
上一轮 CPU Commit 未完成时，新命令留在接收槽，不覆盖旧状态。

绑核复用 gather CPU 配置；新会话不启动旧 gather 线程池。`--du-workers` 明确决定 DU
线程数；实际 CPU mask 启动时读回。状态 NUMA first-touch 与线程 affinity 分开测试。
实验选项、真实数据采集和详细计时见 [性能指南](remote_du_performance.md)。

### 当前线上算法

新 LISSend Remote DU 默认选择 `pairwise_unchecked + none`：先归并 Q0/Q1、Q2/Q3，再
归并并匹配 residency；不生成 query mask，不启用软件预取或哨兵，Commit 保持逐项版本。
输入遵守 [TopK 契约](remote_du_protocol.md#3-请求与-topk)，Pool 不重复扫描全部 TopK
做逐 token 校验；描述符形状、generation/APPLIED、pending、NoVictim 等控制检查仍保留。

`--du-classify-algorithm pairwise` 可恢复同算法的逐 token 校验；`baseline` 恢复旧四路
算法。`--du-optimized` 仍是旧 baseline 的 NEON head/Commit 实验，单独指定时选择 baseline，
与显式非 baseline classifier 同用时报错，防止无意混入旧 Commit 优化。
配置阶段使用 `ConfigurePoolClassifier`，线上和 CPU 通路回归共用；独立 State/replay 的
baseline 默认值不变，旧本机 CPU DU 扩展不变。

只需重编并重启 Pool，原客户端、图、建链协议、注册区和部署二进制不变；详细日志与
运行清单见 [生产接入](remote_du_performance.md#511-接入线上-lissend-pool-du)。

## 5. 聚合与流水的边界

| 能力 | 新 Remote DU | 旧 Pool benchmark |
| --- | --- | --- |
| token 聚合 | unique miss 的紧凑 656B KV | 多种 token/chunk 模式 |
| 分块 | `--pipeline-mib 0` 整组；0.5/整数按完整 token 分块 | 双半区聚合 scratch |
| gather/WRITE | 完整 reply 内不重叠区间，上一块发送与下一块 gather 重叠 | 两半 scratch 交替使用 |
| 命令间并行 | `--du-concurrency 1|2`，不同上下文/回复区 | 不能直接沿用到 DU |
| CQE | 每个 payload chunk、metadata、completion 分别回收，单 owner | 原普通数据链尾策略 |

新 Remote DU 始终 jetty=1，不启用 capped aggregation 或 fixed WQE。
`--pipeline-mib 0.5` 不改变 token 数量或返回字节；1600×656B 分成 799+799+2 token。
它是传输分块，不是盘 IO 聚合率限制。

本轮统一为 payload-first，之后 metadata、completion；profile_version=3。
两个命令的服务区间可以重叠，不可累加得到 step 时延；DU/gather/Commit 均保留单独
统计，copy-topk 的成本计入 Prepare。诊断运行的文件 IO、逐命令 printf 可能影响另一个
在途组，性能口径和运行清单详见 [性能指南](remote_du_performance.md)。

后续尚未实现：压缩 CQE、提前 META_READY 配合 CopySFA、去除逐命令日志和零 miss
索引重建。服务器性能与 GraphEx 回放仍待验证。

## 6. 生命周期与 Decode Put

整网最新 `hbm_full_remote_shared` 调度见 [Full 触发整组 Gather](full_triggered_group_gather.md)：
一次 DU 自动回全部 shared 层，不等 GATHER_ONLY 或逐层消费确认。仍需每层最终 CQE 和
组末 APPLIED；本节其余旧逐层/Put 规划保留为历史说明，不覆盖最新直通 PUT 与整组调度。

同一 request/layer 的下一轮 LISSend 必须依赖上一轮 Consume/SFA 完成。
Pool 可以在回包后提前提交预期 residency，但只在收到满足该串行契约的下一轮 TopK 后使用。
NPU APPLIED 节点和 wire 字段暂时保留，下一轮仅检查它与 CPU committed generation 一致，
不等待信号也不重新执行重的索引更新。回包失败不提交；NPU 失败则结束并重建会话，
不将乐观提交的索引导出为已确认驻留状态。不能把这套规则用于同 request/layer 多轮在途。
具体 buffer 所有权与错误边界见 [共享协议](remote_du_protocol.md#5-发布确认与复用)。

未来 Decode Put 的顺序为：

```text
已接受且封闭的 page 描述
  → Pool 分配 DRAM page → URMA READ 拉取 HBM
  → 数据完成 → 发布 page table/版本 → PUT_DONE
```

Put ABI 尚未冻结，handler 尚未加入。满块已备份不等于 HBM 可以淘汰：dense tail=256
内或仍被 SFA 使用的页必须保留；MTP draft 不提前发布。跨层 HBM allocation 释放须等
相关层的备份与消费都完成。方向上采用 Get 优先、窗口内平滑 Put；非关键路径操作仍占链路带宽。

## 7. 验证与部署

- [x] 已有 CPU DU 连续轮次、32 worker 独立状态、Pool 请求重排/多层/多步 payload 测试。
- [ ] NPU/URMA 端到端、连续 replay、slot 环绕和重连验证，进度以 README 为准。
- [ ] 真实 Put、PD attach、跨连接 confirmed 状态迁移及最终 drain。

运行入口和完整命令集中在 [README](../README.md)。本次流程/计时更新只需重编 Pool：
`bash test/urma_mock_pool/build.sh`。不修改 Torch schema、NPU 算子、wire 布局或 CQE 顺序。

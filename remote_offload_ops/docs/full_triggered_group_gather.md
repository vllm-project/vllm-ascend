# Full 一次触发整组 Gather

> 本文保留历史设计和实验记录。当前分支的构建与运行方式见[Host SDMA 接入](../README.md)。

本节是 `hbm_full_remote_shared` 当前调度；不修改原生、本地卸载或尚未接通的
`local_full_remote_shared`。整网固定使用新模式，不提供 JSON 回退选项；能力不足直接报错。

本次提交不包含另一路尚未提交的跨端口共享 worker 扩展，也不依赖它；已有按端口 worker
和固定 MiB 流水即可执行整组 Gather。保留该扩展的工作区也已做过兼容性回归。

## 1. 调度与保留的完成边界

以 `full → shared1 → shared2 → shared3` 为例：

```text
Full LISSend：只发送 DU_AND_GATHER(shared1) 和四路 TopK
    Pool：一次 DU → 冻结 records/routes → 自动推进三层 Gather/URMA 回包
    Full：继续原生 SFA/MoE
shared1：CopySFA（自己的 reply/ready，不更新 mirror）
shared2：CopySFA（自己的 reply/ready，不更新 mirror）
shared3：CopySFA（自己的 reply/ready，更新 mirror）→ 唯一 APPLIED
```

后两层由 Pool 自动触发，无需等待前层消费确认。`AUTO_GATHER` 只是
静态计划和 CPU 内部工作的名称，不是新 Torch 算子，也不是新增线协议请求。
旧逐层协议仅保留给显式旧连接和历史回归，不是新整网路径的自动 fallback。

“整组触发”不等于把三层拼成一个 payload，也不承诺所有层同时执行 Gather：

- 每层仍从自己的 Store 页取数，使用自己的 reply generation/completion。
- 固定 Host context/reply 继续在前一传输最终 CQE 与 POST_REPLY 完成后复用。
  concurrency=1 自动连续推进；concurrency=2 仍按 G0/G1 分属两个 context。
  poll 优先接受新的 Full/G1，然后推进后继；不新增线程、jetty 或 Host RPC。
- 沿用当前 Gather worker／跨端口共享 Gather 和 `--du-pipeline-mib`；每层内部继续分段发送。
  frozen metadata 在所有后继完成前固定，不重新 union、分配 slot 或提交索引。
- 组末 APPLIED 才确认整组安装和消费；所有 payload Gather、最终 CQE、POST_REPLY 和
  APPLIED 完成后才能回收计划/源。不能把“无需逐层 ACK”扩展成“不需要 DMA 完成”。

CPU 内部串行服务或负载不均仍可能使后层等待；此次消除的是 NPU 逐层发命令的门禁，
不预先承诺最后一层一定零 polling。没有独立 META_READY，发布顺序仍为 payload→metadata→completion。

## 2. 代次、ticket、status 与缓冲区

握手仍用 selection v5/v6，新增 capability `128` 和 `Init.reserved` 位 `4`。
`Init/Request/Response` 的大小和 8 槽布局均不变。
框架在建链/RESERVE 显式传 `group_gather=True`；旧 Pool 缺少能力时拒绝建链。

设固定连接网络组数 `G=ceil(connection_batch/16)`，首 shared 的 generation 为 `p`：

```text
第 j 个 shared（j 从 0 起）：reply_generation = p + j*G
整组 ordering_ticket[network_group] = {p, error}
```

各 CopySFA 以自己的 generation 寻址/等待 reply，但检查同一个 Full 发送 ticket `p`；
不需要额外的 ticket 更新节点。该检查同时适配默认 SIMD mirror 和可选 AIC Scalar mirror，
不改变数学 tiling、KV 安装或 raw 双 buffer 的 MTE 依赖。

框架图外预分配 `status: INT64[shared_layers * B_capacity,4]`，每层写自己的连续
`[B_capacity,4]` view；组末 APPLIED 一次检查所有层的 generation/error，只读取真实请求。
没有图内 `cat/copy` 或逐层状态 D2H。前层错误会阻止组确认，不能仅凭末层成功释放计划。
APPLIED 的 Torch schema 不变，普通 OPP tiling 新增 `statusLayers`，从 shape 得到，
不会在 Host tiling 读设备 Tensor。默认验收关闭时也保留这项设备检查。

提前回包必须满足 `shared_layers * G <= 8`，否则同组未消费 reply 会绕环覆盖。
建链先校验，不静默降级；GLM 的三个 shared、连接 BS32 占 6 槽。
不同组的槽复用依赖模型同流数据链：下一 Full 不得先于前组完整 SFA/APPLIED 执行。
外部跨流或跨 step 重排不在本次支持范围。PUT 下一步激活仍依赖整组 APPLIED，未改变。

减少的只是发送/确认工作：三个 shared、BS32 时，每组少两个发送算子调用、
8 条 NPU WRITE WQE、`2×2×(1088+8)=4384B` 控制流量；各层 KV、records/routes 和 ready
字节量不变。status 仅把原独立存储改为连续分区，总字节数仍为 `shared_layers×B×4×8`。

## 3. 部署与验证

Pool 机器：

```bash
bash test/urma_mock_pool/build.sh
```

NPU 机器（运行框架所用 Python/CANN 环境）：

```bash
ENABLE_AICPU_KERNEL=0 ENABLE_LOCAL_AIV=1 ENABLE_C8_MTP_OPS=1 \
  SOC_VERSION=ascend950 BUILD_JOBS=32 bash build_and_install.sh
```

需要更新框架 Python 源码，重启 Pool/NPU worker 并重新捕获图；只重编 extension 或只重编
C8 均不够。此次不改 Hcomm、LISSend 的设备发送实现或 PUT 设备实现，不需要重编 Hcomm。
独立 AICPU mirror 不是本次整网入口。

原 `remote-shared.json` 与 `tools/profile_pool_inference.py` 命令可继续使用，无新增配置。
先用 TP1/DP1、eager、一个完整 full/shared 组，确认：

- Pool 的 `REMOTE_DU_SOURCE` 包含 `group_gather=1`。
- Pool overlap CSV 仍有每层各自 generation/reply。后继 `first_seen` 继承 Full 命令的
  到达时刻，`queue_us` 包含 Pool 内部后继排队；不能再把它解释为 NPU 晚发请求。
- eager debug 标记后继为 `AUTO_GATHER`，从原 Full 命令取 row/handle/版本，
  从本层 reply 取 records/payload；原 KV 对拍脚本继续可用。
- 之后覆盖 BS16/17/32、动态缩批、多个 step/组、退出 DRAIN，再测 graph。
  检查 FX 不出现注册 command/reply/completion/context，且普通 status 分区仍共享原地址，
  ticket/mirror mutation 和流依赖没有被消除；实际 VA/GVA、PAD 和槽绕环需实机确认。

已有正式 CPU 回归新增生产 Session/Pump 自动推进、每层字节对拍、零 miss、两组调度、
延迟 CQE、组末确认及 8 槽超限拒绝；本次提交的真实 Store 回归覆盖普通 Gather 和直通 PUT 激活。
共享 worker 扩展的兼容性验证属于未提交工作区，不是本次提交的构建依赖。
Host 回包用 callback，不是 URMA DMA。ASAN/UBSAN 和 Host 语法通过也不能代替 CANN 编译、
真实设备可见性、FX 图或性能验收；本机无 CANN/NPU，设备项待服务器执行。

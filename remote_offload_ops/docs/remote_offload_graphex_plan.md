# Remote Offload Graph 等价 eager/GraphEx 原型集成计划

## 目标

在现有 `li_cpu_du_implicit_dba` 路径上集成 GraphEx 双流原型。工作负载固定为
BS=32、MTP3、每请求四个 query、TopK=2048、dense tail=256、656B IO、lane/jetty=1。
candidate 的 LIS 手工拆成两个 BS16/T=64，SFA 仍使用一次完整 BS32 调用；
no-offload 准入基线保持一次完整 BS32 LI 和一次原生 BS32 SFA。

GraphEx 使用：

```python
torch.compile(module, backend="npugraph_ex", fullgraph=True)
```

第一版只覆盖固定 shape 成功路径，不支持变长 query、动态 batch、SFA microbatch 或
CopySFA 融合。

同一工作负载提供 `--execution eager` 对照。它复用 GraphEx 的双 BS16 LI、CPU DU
graph-runtime、四组外部 buffer、versioned generation、双流依赖和完整 SFA/MoE，
只把 capture/replay 替换为普通逐算子提交。旧的整批 BS32 CPU DU eager 路径不再使用。

## 执行流水

每层按以下顺序执行：

```text
Compute stream                 IO stream
--------------                 -----------------------------
清空当前 parity TopK
异步更新 generation
LIS0: request 0:16
切换 GraphEx IO scope   --->   AICPU IO0 等待 ready generation
CPU DU request 0:16
发布 ready generation 0
LIS1: request 16:32     <-->   IO0
CPU DU request 16:32
发布 ready generation 1
切换 GraphEx IO scope   --->   AICPU IO1 等待 ready generation
等待 IO0 record         <---   IO0 写入 staging0
Scatter0                <-->   IO1 写入 staging1
等待 IO1 record         <---   completion1
Scatter1
完整 BS32 SFA
全 AIV MoE 延迟算子
```

两个 LI 的局部 `actual_seq_lengths_query` 均为 `[4,8,...,64]`。LI0 使用 packed
query `[0:64]` 和 batch metadata `[0:16]`；LI1 使用 `[64:128]` 和
`[16:32]`。key 与 key scale 保持共享。SFA 使用全局 `[4,8,...,128]`。

## 算子接口

GraphEx 链路采用 caller-owned 输出：普通算子输出由调用方预分配并作为 mutable Tensor
参数传入，schema 返回 `()`，不返回输入 alias。外部设备直接访问的 staging/completion
是例外：它们由 raw-pool connection 持有，不能成为 FX placeholder。

- candidate：`quant_lightning_indexer_sorted_out(..., Tensor(a!) topk_out) -> ()`
- no-offload baseline：`quant_lightning_indexer_c8_out(..., Tensor(a!) topk_out) -> ()`
- `npu_scatter_io_from_staging_c8(Tensor(a!) packed_kv, ...) -> ()`
- GraphEx Hcomm、Scatter 和 SFA out 算子均返回 `()`
- GraphEx Hcomm/Scatter 只接收静态 `staging_region`、`completion_slot`、
  `staging_tokens`，wrapper 从 pool context 解析相同的 staging/completion view
- ordering ticket 只表达编译器可见的副作用顺序，不承载 generation、ready 或 completion
  语义

GraphEx 编译态通过原生 `torch.npu.Stream/torch.npu.stream()` 标注 IO stream；Hcomm
launcher 使用 IO capture stream，Scatter launcher 使用计算 stream。每个 BS16 LI 在
对应 IO scope 前出现，匹配 LI-ready producer 与 AICPU polling consumer 的顺序。Hcomm
与 Scatter 共享 mutable ordering ticket，由 GraphEx 根据跨流数据依赖生成内部同步；
当前 wheel 不显式调用存在 int/str lowering 问题的原生 Event。每个 parity 的两个 group
使用独立 staging 区域，因此 IO1 可与 Scatter0 并发；两个连续异步提交的 parity 也使用
不同 staging region 和 completion slot。Scatter 随后 poll pool-owned completion，它
返回后同流节点才能继续。完整的外部通信内存组图约束见
[`../experience/graphex.md`](../experience/graphex.md)。

generation 与 ready generation 使用固定地址的 int64 Tensor。每个图节点绑定固定
command/completion slot；跨 replay 只更新 generation，不引入
`AdvanceGraphGeneration`：

```text
completion_slot = parity * 2 + group
generation = aligned_base
           + (step * layers + layer) * command_slots
           + completion_slot + 1
```

物理 slot 只需四个，同 parity/group 在 layer 间用独立 ticket 串行复用；
group0/group1 的 ticket 不共享，以保留 Hcomm1 与 Scatter0 的并行。

## CPU DU

继续使用现有 `SwappedCpuDuImplicitDbaRuntime`，每个 request 一个常驻忙等待线程。热路径
保持 `WaitGeneration -> WaitTopk -> ProcessCritical -> PublishReady -> CommitState`。
关键路径只包含分类、victim/slot 选择和 IO/SFA metadata；CPU-local
`token_to_slot` commit 放在 publish 后，与后续 NPU 计算重叠。

可选 mstx 打点由第一个 IO group 的全部 worker 0～15 执行。每个 range 名包含
request/step/layer/generation，外层
`li_ready_to_done` 覆盖 TopK ready 到 publish、state commit 全部完成；内层分别标记
`critical`、`ready_publish` 和 `state_commit`。它们用于在 msprof Host Timeline 中
直接定位 group 0 的最慢 request；group 1 仍由 Host profile 聚合观测。默认
`after_publish` 下，ready 会先于 state commit 发布；判断 Hcomm 是否被 CPU DU 阻塞时，
还需对照 AICPU `ready_wait` 和两个 16-request group 的 ready 尾延迟。

热路径不动态分配，不增加 timeout、fallback 或逐轮大数组清零。必要的输入检查只在
初始化和 `RegisterPipeline()` 执行一次。

## 验证和准入

- 验证普通 caller-owned 算子返回 `None` 且正确写入调用方 buffer。
- 验证 FX 参数中没有 staging/completion/command/control，且 Hcomm 与 Scatter 解析出的
  地址等于 raw pool 注册 GVA。
- 验证两个 BS16 LI 与完整 BS32 LI 的逐 request 结果一致。
- 验证 IO 分组路由、generation 回绕、completion 和最终 SFA 输出。
- 每个 parity 一个完整 GraphEx 图，要求零 graph break 和两条 stream。
- 性能只使用 msprof task-time，排除 compile、capture 和 warmup。
- baseline 使用普通 HBM output、一次完整 BS32 LI 和普通 HBM attention metadata；
  candidate 为了让前 16 个请求尽早可见而使用 swapped output 与两个 BS16 LI。二者
  使用相同的完整 BS32 SFA、层数和 MoE。
- BS32 完整 step p50 回退不超过 1% 为绿色 PASS；超过时输出红色 FAIL，但功能正确不
  返回非零。p90 只报告。

## 当前实现状态

- caller-owned LI、SFA、Hcomm、Scatter、fork/join 和 AIV delay schema 已实现，均
  返回 `()`；Hcomm/Scatter 的外部 staging/completion 已改为由 pool context 解析；
- CPU DU runtime 已支持两个 parity、多 layer、int64 generation/ready 和 publish 后
  CPU-local state commit；测试 workload 为保持各轮 miss 数一致，对每个 step/layer
  使用独立初始 state 快照；
- `remote_offload_656_perf.py --execution graphex` 已实现 candidate 固定双 BS16 LI、
  baseline 固定单 BS32 LI、双 stream、完整 BS32 SFA 和默认 800 μs 全 AIV MoE
  窗口；
- `--execution eager` 已替换为同一流水的逐算子版本，并显式用 NPU Event 维护
  Hcomm→Scatter 及 Scatter→同区域下一次 Hcomm 的依赖；
- matrix 的 msprof 解析以完整 step 为单位聚合每层两个 LI、两个 Hcomm、两个 scatter、
  一个 SFA 和一个 MoE，不使用 Event 数据；同时检查 MoE 实测时间、
  LI1/Scatter0 顺序、双流和两组 overlap；
- 两个 parity 使用不同 query 样例、远端 block-table 偏移、HBM 物理区、
  staging 和 completion，跨 step 只在同 parity 上复用；
- 本地环境没有 Ascend 950/CANN/torch_npu，零 graph break、双 stream capture、AICPU
  ABI 和 1% 准入需在目标服务器完成最终验证。

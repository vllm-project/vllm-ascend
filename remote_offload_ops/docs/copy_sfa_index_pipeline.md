# CopySFA 稀疏索引插空流水

> 历史实验，已退出生产编译。对应代码与开关保存在标签 `wzh/dev-with-owner`；当前使用 [v3 单AIV稀疏 mirror 更新](copy_sfa_mirror_patch.md)。不要按下文开关配置当前版本。

本文对应默认模式1。新增的模式2是独立[块级 Vector 实验](copy_sfa_index_blocks.md)，
使用全 mirror 扫描，不继承本文的稀疏流量结论。

## 新测量口径与回退

`ff23093cb` 的 owners 整表快照方案已经回退。新的依据是：每个 AIV 的四个 KV
chunk 总共读取 `4×16×656=41,984B`，时间约5–6μs，对应区间有效带宽约7.0–8.4GB/s。
约444ns的 MTE2 间隔只按300ns尝试利用；Vector 间隔约400–800ns。这不是整卡 HBM
带宽或单条 DMA 延迟，不承诺能用新增搬运无损填满所有间隔。

上一版出现 `no matching function for call to vci`；本版不用新增的 uint32 Arange，
改用仓内已有的 `RegTensor<int32_t>`＋`Arange(..., int32_t(0))`，再重解释为索引位。
缺少完整 CCE 报错行，本机也无 CANN，不能声称已确认原错误根因或已通过设备编译。

- [x] 删除32KiB owners 快照和8192-slot快路径限制。
- [x] records 预取批次与每次 VF 更新粒度解耦。
- [x] 只加载本批需要的 owners，等差递增地址合并 MTE2；Vector 生成 MTE3 写入计划。
- [x] patch双缓冲，仅在同一patch复用时等待MTE3→V；解除索引MTE3→MTE2依赖。
- [x] 真实算子单测保留数值、KV、全部 mirror/owners 校验，增加随机目的/空 slot。
- [ ] 服务器 CCE 编译、Event/UB 资源与真实数值验证。
- [ ] 无打点 kernel 时延、KV供数与索引流水重叠验证。
- [ ] 跨 query 持续推进/四路 hit-tail 优先：本版仍在 Q0 结束前补完剩余更新。

## 数据与执行顺序

代码：[copy_sfa_index_pipeline.h](../csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_index_pipeline.h)。
不改变 Pool/ClassifyUnion、wire、Schema、KV安装归属或 SFA 数学过程。

```text
KV MTE2 提交
  → Compute：消费上一批 owners-ready，下发索引 VF
  → KV EnQue：发布本 chunk 的 KV-ready
  → Queue：预取 records，或从已缓存 records 下发稀疏 owners MTE2
  → KV DeQue：等待 KV-ready
  → 解量化、送 L1、释放解量化输出、原 KV 安装
  → Write：等待索引 VF，MTE3 清旧 mirror、写新 mirror/owners
```

首次 Queue 只提交 records，不立即等待；下一次 Queue 才消费 records-ready，读取
UB 中 token/slot 并下发 owners MTE2；之后的 chunk 才做 VF。records 在多个小批次
间复用；patch A/B交替写回，仅再次覆盖同一patch时等待MTE3→V。缓存命中时通常两个 KV chunk
完成一批索引更新，records 重装会增加一次准备阶段。

索引输入 owners/records 不与 patch 共用 UB，Queue不再等待上一批MTE3。原有V→S
确保上一VF已读完输入后才重装；Pool的AllocateMissSlots通过marks保护本轮已分配的
slot，后批owners不依赖前批写入。若将来允许同一请求内重复destination，则需重新审计。
解量化输出的FreeTensor移到最后一次L1/GM读取及tile-ready提交之后、KV安装与索引
写回之前。原raw buffer的安装复用依赖不变，不能与解量化输出混为一谈。

MTE2→V 索引事件在上一批 owners 后发布；索引 VF 放在本次 KV 等待之前。额外索引
MTE2 放在 KV-ready 发布之后，不应扩大本次 KV 就绪依赖，但仍可能推迟下一次 KV
加载。服务器须核对 EnQue/DeQue 编译出的事件位置，不能只用 C++ 顺序证明重叠。

每 tile 在 V1/V2 下发后，Q0/subblock0 最多非阻塞探测一次 completion；未就绪即返回，
不读取 reply。绑定记录范围后停止探测；原首个 miss 的阻塞等待仍作兜底。只在观察
正确 generation 后读取/预取回包，不改变同一 reply slot 的复用约束。

## 搬运量与 UB

默认 `COPY_SFA_INDEX_PREFETCH=128`、`COPY_SFA_INDEX_CHUNK=16`：

| 区域 | UB大小 | 操作 |
| --- | ---: | --- |
| records | 1KiB | 一次最多128条，多个 VF 批次复用 |
| owners 输入 | 1KiB | 最多32条，每条占32B，只读4B有效值 |
| patch A/B | 5KiB | 每份2.5KiB；old token、32B步长的新 token/slot、清除常量 |
| 合计 | 7KiB/AIV | 原约192.75KiB＋7KiB＝199.75KiB，仍须查 CCE 报告 |

只读实际 miss 对应的 owners，不读整表、不读整张 mirror。对400个 miss，逻辑输入
为 records 3,200B＋owners 1,600B＝4,800B。该数字不包含底层 cache line/事务放大，
不能当实际 HBM 总线流量。预取256条时 UB 为8KiB，64条时为6.5KiB。

owners 的等差递增 slot 用一条 strided MTE2：每段4B、UB步长32B；逆序/不规则地址
退回较短分段，不通过读取中间空洞补成大包。随机目的仍可能有较多 Scalar 描述符
下发，300ns是实验预算而不是已测性能。token/slot 在 Scalar 读 UB 后检查，防止
MTE2访问非法 GM；VF 只做局部 Gather、旧 token 检查及写入计划生成。

Vector 不直接写 HBM。旧 mirror 清除仍逐条4B MTE3，新 mirror/owners 的连续目的
可合并为 strided MTE3。源 UB 每值32B、GM只写4B，不能把 padding 写回相邻索引。
Scalar 的 GM 读写已替换，但 UB 读值、地址分段和 DMA 下发仍有开销。

## 同步与错误收尾

新增 TPipe Event：records 的 MTE2→S、owners 的 MTE2→V、patch 的 V→S/V→MTE3，
以及两份patch复用的 MTE3→V。索引路径不再使用MTE3→MTE2。输入、patch 与安装 Record 缓存互不复用。任何阶段失败也
消费已发布事件；保留最终错误 status，不破坏 Cube 握手，不提前成功 APPLIED。

patch复用时仍可能暂停Vector；双缓冲不是独立硬件流水，也不保证全部等待消失。
MTE3仍与L1供数共用，逐4B清除及连续段写回算法本次不变。只有索引写回本身不再
作为输入MTE2和解量化输出复用的前置条件；更复杂的写回打散/合并留作下一步。
最后两份patch的pending事件在Finish中回收，调用方仍用原MTE3→S确认状态发布边界。

只有 Q0/subblock0 修改请求的 mirror/owners，同一执行路径不混用 Scalar GM 写和
MTE3 写。本轮 SFA 读 prepared/plan，而不是更新中的表；下轮 LISSend 仍依赖完整
CopySFA/APPLIED。不新增镜像 DCCI、图 placeholder 或外部注册区域。

## 构建和验证

`6858753ce` 存在索引 VF 的 Scatter 单位错误，不能作为性能基线：Reg Scatter 按元素
索引，int32 的32B步长必须传 `i*8`，不是 `i*32`。修复只复用 owners Gather 已有的
`i*8`索引，不改变上述流水/Event、UB分配或跨算子依赖。先通过 mirror/owners 完整
校验，再比较时延；失败版本可能已经越界覆盖 UB，其性能没有可比性。

只重编 C8 OPP，不重编 Pool/hcomm/extension；每次切换二进制后用新进程运行。

```bash
# 新版默认；只改 CHUNK 不会同时缩小 records 预取。
COPY_SFA_INDEX_PIPELINE=1 COPY_SFA_INDEX_PREFETCH=128 COPY_SFA_INDEX_CHUNK=16 \
  SFA_MARKSTAMP=0 BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh
# 对照：保留旧 Scalar 更新，取消新增 UB/Event。
COPY_SFA_INDEX_PIPELINE=0 SFA_MARKSTAMP=0 \
  BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh
```

CHUNK支持8/16/32，PREFETCH支持64/128/256；先固定预取128，只比较更新8/16。
编译后分别执行同样的真实算子测试，输出目录不要复用：

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_sparse_index
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --index-slots random --layers 4 --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --misses 500 \
  --index-slots free --layers 2 --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --misses 400 \
  --delay-us 200 --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --execution graphex --layers 4 --iterations 3
```

覆盖 miss=0/100/500。性能测试恢复固定 miss，普通多轮验证 miss 变成 hit。

MarkStamp=1：owner的phase28=records预取、15=owners加载、27=索引VF、31=索引写回；
编码为batch×128+query×32+phase，只有Q0索引owner使用这些点。全局4092的
FinalDrainBegin属于batch31/query3，不与Q0的phase28冲突。MarkStamp不是DMA独占时间。

优先观察 VF 是否填入400–800ns窗口、索引 MTE2是否挤占下一次 KV加载，以及 Cube
供数和完整 kernel 是否改善；不能只看9→10变短。mirror_update累计探测、提交/等待，
不是VF独占时间；异步工作仍可能进入drain。正式性能比较关闭profile/MarkStamp。

本机临时模型只验证地址/状态机/事件配对，不入库，不代替CANN编译、实际VF语义、
设备缓存、FX地址核验或真实性能结果。
双缓冲检查还延迟执行MTE3、在真正读取时核对源patch未被覆盖，覆盖9组chunk/prefetch、
随机/顺序/逆序slot及错误收尾。真实设备仍需运行上述完整mirror/owners校验。

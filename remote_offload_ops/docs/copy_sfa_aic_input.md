# CopySFA：AIC两阶段索引输入

> 历史实验，已退出生产编译。对应代码与开关保存在标签 `wzh/dev-with-owner`；当前使用 [v3 单AIV稀疏 mirror 更新](copy_sfa_mirror_patch.md)。不要按下文开关配置当前版本。

## 范围与状态

- [x] 模式2可选`COPY_SFA_INDEX_AIC_INPUT=1`，只迁移owners/records输入。
- [x] Q0开始搬owners，首个miss tile前搬records；每请求只有两次交接，不再逐tile握手。
- [x] AIC按2KiB从HBM搬入L1，再发往两个AIV各自的原UB；L1双缓冲占4KiB。
- [x] 保留mirror前瞻、Vector索引更新、KV gather/安装、SFA数学计算和Q0末尾drain。
- [x] 无新Torch参数、wire字段、HBM workspace或外部注册区。
- [x] 本机回归及临时状态机模型；模型不入库，不代表CCE或设备验证。
- [ ] CANN编译、SSBuffer/跨核Event、真实设备正确性和性能验证。

默认关闭，需模式2；双AIV、STEP=4保持本轮对比基准。此穿刺不迁移mirror输入，
也不迁移miss payload或安装写回。不是跨query两段SFA，Q0末尾仍需drain全部索引。

用户测得旧`e9319ea83`逐tile握手版本约473µs（此前约439µs），原因尚未定位。
`ec25ae224`的`COPY_SFA_INDEX_AIC_INPUT=0`为[AIV两阶段整批输入](copy_sfa_index_blocks.md#输入预取与消费拆开)，
本次保留其编排。新的`=1`使用下面的固定两次交接，性能待服务器验证。

## 数据与资源

```text
AIC：HBM owners/records → MTE2 → L1 A/B → MTE1 → AIV0 UB / AIV1 UB
AIV：原UB → ApplyOwner → mirror前瞻/Vector更新 → MTE3写回
```

使用官方[GM→L1非对齐搬运](https://asc.gitcode.com/api/SIMD-API/basic_api/basic_api_list.html)
的DataCopyPad，以及[L1→UB](https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/asc_copy_l12ub.html)
的`asc_copy_l12ub`；后者是PIPE_MTE1。按原始字节搬运，不做ND/NZ转换。
GM只读实际字节，L1末块补齐32B再送UB；padding不参与ApplyOwner。原owners/records
UB上限不变，仍是8192 slots、512 union misses；超过时回退原模式1。

两个AIV在同一固定交接点申请相同源、count/slots时，每段HBM只读一次；到各UB分别搬运一次。
这里会等待两边提交一次描述；不是无同步，也不是等每个tile的空描述。
以8192 slots、400 miss为例：共享时读HBM35,968B，而非两份71,936B；L1→UB总量仍
为两份71,936B。mirror流量与Vector工作量不变。

L1来自当前512KiB arena：432KiB KV三缓冲＋72KiB Q＋4KiB新中转＝508KiB。
不扩大tiling中的UB容量。每个L1 bank独立持有MTE2→MTE1与MTE1→MTE2事件；
两个目的UB都读完该L1 bank后，才允许下一次GM加载覆盖它。

## 两次交接与调度

SSBuffer在`align32(sizeof(CVSharedParams))`之后保留128B，每阶段、每AIV独占32B：

```text
records_gm:uint64, owners_gm:uint64,
records_ub:uint32, owners_ub:uint32, count:uint32, slots:uint32
```

前64B是owners阶段，后64B是records阶段。owners阶段只使用owners地址、UB地址和
slots，count字段携带records交接tile；records阶段只使用records地址、UB地址和count。
两个UB物理地址由各AIV发布，不假定两核分配结果相同。各描述仅写一次，直到Q0结束
都不覆写，因此没有ACK。零miss、超限回退、禁用的索引AIV或错误也配对两次交接，
但不读取无效records；owners可能已经提前搬入。禁用核或slot超限不搬其owners。
两阶段ready都必须消费，不能残留到下一请求。

```text
records_tile = (hit_count[query0] + 257) / 128
```

q0有miss时，这是首个包含miss的tile；q0无miss时为最后的tail tile（18），仍需
读取四路union records，因为其它query可能有miss。此位置由AIV现有压紧结果计算，
通过owners描述交给AIC；不是Host读取Tensor值，也不把generation固化在tiling中。

Q0的编排：

```text
Q0开始： AIV压紧prepared → 一次owners描述 → 正常V0
         AIC等描述 → owners HBM→L1→UB → owners-ready → 正常QK/PV
其它hit/tail tile：没有额外request、ACK、Service
首miss tile之前：
         AIV确认completion、加载原miss plan → 一次records描述 → V0
         AIC在当前QK/L1等待前收描述 → records HBM→L1→UB → records-ready
首次索引消费：AIV等两份input-ready → 一次VF应用全部records → 分块mirror/owners写回
Q0末尾：剩余索引及输入drain → 原status/APPLIED边界
```

records请求必须在当前V0之前发布；否则AIC等请求、AIV等输入或L1循环复用，可能形成环路。
AIC搬运必须排在当前QK/L1等待之前，不能让输入ready排在依赖本次V0的计算之后。
owners/records输入ready在MTE1之后发布，AIV只在首次使用或错误/零miss收尾时消费。
保留L1每bank的最后读者约束、UB的V→S退出确认，不把删除ACK理解成删除数据依赖。

模式4逻辑事件：10=owners-request、11=records-request、12=owners-ready、13=records-ready；
AIC侧区分AIV1时加16。当前SFA使用0..8和15，不借用其信号。核间等待的流水类型参考
[CrossCoreWaitFlag](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreWaitFlag_ISASI.html)，
SSBuffer仍按[32B对齐通信约束](https://asc.gitcode.com/guide/cross_gen_migration_guide/instructions_for_new_features/3510_new_features.html)
访问，不引入未经验证的非阻塞事件查询或并发SSBuffer轮询。

## 明确的性能边界

- owners可以提前，但records固定在首miss tile交接。即使completion早已到达，也不在
  更早的hit tile立即发起records搬运。这是本版安全调度的限制，不是完整异步抢先预取。
- 这会缩短索引可掩盖窗口；测试中q0引用200个miss时，交接位于tile16，Q0只剩3个tile。
  如果性能回退，需区分固定交接的晚启动和搬运本身，不能将全部差值归因于MTE带宽。
- owners读取在Q0开始处与原Q加载/数学MTE1竞争；即使没有miss也会预取owners。
- AIC两阶段各自仍按2KiB提交，records/owners逻辑总量不减少，只减少重复读取和控制交接。
- STEP=4继续限制每个KV chunk后的更新推进；全部records用一次VF应用，但mirror仍全扫。

## 验证与性能口径

只重编/部署C8 OPP并起新进程；Pool/hcomm/extension不变：

```bash
COPY_SFA_INDEX_PIPELINE=2 COPY_SFA_INDEX_AIC_INPUT=1 \
COPY_SFA_INDEX_AIVS=2 COPY_SFA_INDEX_STEPS=4 COPY_SFA_INDEX_BLOCK_BYTES=512 \
BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh

python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --index-slots random --miss-pattern random --layers 2 --iterations 3

python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --misses 400 \
  --delay-us 1000 --execution eager --iterations 3

python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_aic_input
```

再覆盖miss=0/1/63/64/65/100/500/512/513、BS1/4/16/32、GraphEx多轮；不能只验证预置ready。
改`COPY_SFA_INDEX_AIC_INPUT=0`重编对照，其余参数（包括source capacity）完全相同。
先不带profile/MarkStamp比较完整kernel时延，再用PipeTimeline核对AIC的MTE2/MTE1
输入及Cube间隔；原AIV上的IndexRecords/IndexOwners标记不再代表迁移后的输入。

当前细粒度mirror计时不包含全部AIC搬运及两次描述交接，不能把该字段变小直接当成优化收益。
GraphEx仍需检查外部reply/completion/owners未新增为FX placeholder，VA/GVA、流和
CopySFA→APPLIED依赖未变。设备侧核验不可由主机状态机模型替代。

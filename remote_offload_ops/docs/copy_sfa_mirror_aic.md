# CopySFA：AIC Scalar 三元组更新 mirror

当前作为 `COPY_SFA_MIRROR_SIMD=0` 编译期回退保留；默认新增的 SIMD/MTE 后端见
[SIMD mirror](copy_sfa_mirror_simd.md)，尚待服务器验收。下文描述 AIC 后端，不代表 SIMD 的所有权/计时。

## 当前状态

- [x] 删除 AIV 索引排序、64B 行读改写、索引 MTE2/MTE3 及其 bank 状态机。
- [x] Q0 对应 AIC 是本请求唯一 mirror 写者，直接消费 Pool v3 三元组。
- [x] 按本owner后续query的剩余 S2 tile 均摊；独立记录 AIC 更新、尾部和 AIV 等待。
- [x] 保留 KV gather、解量化、L1、656B 安装及 raw 双缓冲生命周期。
- [ ] 服务器 CCE 编译、数值、跨请求/跨轮复用、GraphEx 验证。
- [ ] BS32/miss400 无细粒度打点的 msprof 性能比较。

前版单 AIV 稀疏行 RMW 用户实测508µs，原生348µs，未达准入。
纯AIC/Q0限制版本 `91ab624de` 用户反馈约407µs vs 原生348µs；
SIMT实验 `ff6399873` 已由 `3b45b8e15` 撤销，未验证的SIMT诊断改动保存在本地stash。
本次只在回退后的纯AIC基础上放宽窗口；**该新窗口版本尚无设备性能结果**。
保留[前版审计](copy_sfa_mirror_patch.md)。

## 推进与所有权

```text
Q0 首个 tile：绑定请求、generation、mirror 行和 reply 地址
每个 S2 tile：下发当前 QK/PV → AIC Advance（剩余记录按剩余tile均摊）
  completion 未就绪：只探测一次后返回
  确认 generation：首次读取 header/offsets/records
  每条：清 mirror[victim]（非空时），写 mirror[token]=slot
Q0结束：若本AIC还拥有同请求的后续query，不收尾、不等待done
继续Q1/Q2/Q3中本AIC实际拥有的query：维持同一个record cursor
owner最后一个query的最后tile：完成余量 → SSBuffer 发布 error/profile + done
两 AIV：本轮 V1/V2 下发后读取结果 → 各自 ACK
下一请求/退出：AIC 收齐两个 ACK 后复用 SSBuffer
整个 CopySFA 完成 → 后续 LISSend/APPLIED
```

当前数学分核按连续query任务切分，不能保证每个请求的四query都在同一个AIC上。
仍仅允许负责Q0的AIC更新mirror；更新窗口是该AIC在当前请求内拥有的query范围。
例如它拥有Q0–Q2，更新只能利用这三路，不能延伸到另一AIC的Q3；只拥有Q0时退回单query窗口。
本次不改数学tiling、不把不同请求的窗口混用、不引入跨核索引接力。

推进预算为 `ceil(remaining_records / remaining_tiles)`，其中
`remaining_tiles = 当前query剩余tiles + 后续本地queries × 19`，包含当前tile；
每条最多两次 INT32 mirror 写入。不是逐条扫描全量 records，也不扫描整张 mirror。
不恢复 HBM owners，不在 AIC 上搬运旧 AIV 排序/RMW 状态机。
正常推进位于数学下发之后；未 ready 时不阻塞。固定MTP4、S2=128时，每query都是19个tile：
若四query都归同一AIC，400条分摊到76次推进，约每次5–6条；
若只有两query则是38次，约10–11条；单query仍约21–22条。
若只剩10次推进才ready，每次约40条。
最后一次常规推进的remaining_tiles=1，处理全部余量，不人为留给epilog。
若最后一次常规推进仍未ready，在本owner最后query尾部等待completion并完成更新。
这替代了最初拟定的固定8条限制，优先让常规推进处理完，但不保证每次Scalar都完全被掩盖。

Pool 保证本轮 victim 与新 token 不相交、destination 唯一、本轮 hit 不被淘汰。
所以可逐条清旧/写新，不需要全请求“先清完再写新”屏障。
同请求仅一个 AIC 写 mirror；不同请求使用独立 row。本轮 AIV 不访问 mirror，
KV 安装仍由 route 的 install bit 唯一指定；raw UB 的 Vector/MTE3 复用等待不能删除。

完成协议：SSBuffer 的64B结果区位于对齐后的 `CVSharedParams` 后，静态检查不超3072B。
done=12、ACK=13；AIC 显式覆盖两 AIV（第二路 ID +16），零 miss/错误也必须配对。
这里没有逐 chunk 的核间握手，也不在 V0 供数前等 AIC 结果。
done/ACK 只保护结果区复用，不等于 mirror 的 GM cache flush；
下一轮依赖独立 CopySFA kernel 完成。若未来改为 SuperKernel 内直接消费，需重新核对可见性。
仅 completion 保留必要 DCCI；确认后才首次读取 reply，不加 mirror/records 逐项 DCCI。

## Profiling v4

wire 仍为 v3，profile shape 仍为 `[layers,B,4,2,32] uint64`；Python 解释版本改为4。
旧 v3 JSON 不得用新解析器解释。profile 关闭时不采样这些新增阶段计时和计数。

| 字段 | 意义 |
| --- | --- |
| `aic_mirror_poll_us` | 非阻塞 completion 探测及首次 header/offset 解析累计 |
| `aic_mirror_update_us` | 处理 record、检查及 mirror 写入累计 |
| `aic_mirror_tail_us` | owner最后query的最后一次常规推进后，额外收尾窗口 |
| `aic_mirror_active_us` | Advance 累计，包含 poll/update；不含数学阶段 |
| `aic_mirror_chunks/records/stores` | 实际非空小批、记录数及写入数 |
| `aiv_index_result_wait_us` | owner最后query的两 AIV 各自等待 done 的时间 |

AIC 结果只借 owner最后query/subblock0 的 profile 记录一次；原 `mirror_update_us` 列表示整个窗口的 AIC active，
不是 AIV 执行时间。active 与 tail 有重叠，不相加；AIV wait 也不能再加到 kernel 时延。
raw words16–19是四个时间，20–22是三个计数，23是 AIV wait；word24在两结果AIV中记录
`最后query+1`，其它query为0，25–31保留。旧纯AIC v4日志的word24全0时仍按Q0解析。
解析器按这个marker选取owner，而不是固定统计Q0；末尾额外打印实际query窗口的min/p50/max。
单测开启profile时检查每请求只有一组结果，AIC总扫描record数等于本请求union miss数。
不要把累计AIC active解释成收尾query单独的工作量，或把它与该query V0 window相减。
MarkStamp27/31标记 AIC 小批更新起止，28标记接收metadata；ID包含当前query，
应在同一AIC的对应query区间查看。

## 编译与验证

若已部署前版 wire v3，仅重编安装 C8 OPP，并更新 Python 测试/解析器即可：

```bash
BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh
```

使用配套的 Torch 扩展和 C8 OPP，在新进程中重建图。单测无需 Pool。

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --miss-pattern boundary --index-slots boundary --record-order interleaved --layers 4 --iterations 3 --check-index-reuse
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --misses 9 --index-slots free --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 0 --layers 4 --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_aic_perf
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --perf --warmup 1 --iterations 3 --profile
```

再覆盖不同miss数量、随机/空 slot、`--execution graphex`，以及 eager `--delay-us 200`。
BS1/4/16/32均需覆盖：实际query窗口随可用AIC数量变化，不能仅凭BS假定四query同核。
零miss、错误回包、多层重复请求都必须在正确的最后query配对done/ACK，防止旧SSBuffer被覆写。
FX 参数静态约束未变：不得出现 reply/completion/context 普通 placeholder。
服务器仍须核对导出 FX、实际 VA/GVA、流归属、ticket 依赖与跨8槽复用；本机没有 NPU，
CPU 测试及临时生产头文件模型不能验证 CCE、缓存可见性、核间事件或性能。

# CopySFA：AIC Scalar 与双 AIV 分担索引更新

> 历史实验，已退出生产编译。对应代码与开关保存在标签 `wzh/dev-with-owner`；当前使用 [v3 单AIV稀疏 mirror 更新](copy_sfa_mirror_patch.md)。不要按下文开关配置当前版本。

## 范围与状态

- [x] 编译期模式 `COPY_SFA_INDEX_PIPELINE=4`，复用模式3的 Scalar 和模式2的块级 Vector 流水。
- [x] mirror、owners 各自按64B对齐地址区间分工；AIC默认负责前25%，其余由双AIV平分。
- [x] AIC每S2 tile按16条阶段操作推进，AIV沿用原STEP控制；保留纯AIC/AIV对照。
- [x] 真实算子单测增加 `boundary` 输入，覆盖分工边界和token0。
- [ ] 服务器CCE编译、独立kernel缓存发布、连续多轮正确性及性能验收。

本地临时模型验证了随机地址、分工比例、双AIV、异步交错、超限与错误收尾；
模型不能验证真实缓存、CCE intrinsic或设备事件实现，不作为NPU性能结论。
不改Torch Schema、Pool协议、LISSend、SFA数学切分或KV安装；仅部署C8 OPP。

## 写入分工

对每请求的每张int32表，设长度为N，AIC覆盖前
`floor(floor(N/16) × AIC_PERCENT / 100) × 16` 个元素，其余连续区间由AIV平分，
中间边界同样向下对齐16个元素。不是按record编号分工，也不是交替分配每一行。
当前buffer基址和请求stride须64B对齐；正式单测的8192 slots、16384/131072容量满足此约束。

例如owners长8192、mirror长131072、AIC_PERCENT=25：

| 写者 | owners区间 | mirror区间 |
| --- | --- | --- |
| AIC | [0,2048) | [0,32768) |
| AIV0 | [2048,5120) | [32768,81920) |
| AIV1 | [5120,8192) | [81920,131072) |

AIC直接按record稀疏更新自己区间的旧/新mirror和owners；AIV仍使用完整records及
UB最终owners计算，只扫描、写回自己区间。两类写者不会覆盖同一64B行。
比例表示地址覆盖率，**不是miss数或执行时间比例**：AIC仍扫描全部records，清旧阶段
仍读取全部对应旧owners；AIV仍构建完整UB owners。因此不能由25%直接推断75%的加速。

## 流水和旧owners依赖

仅隔离写入行还不够：AIC必须读到旧owners，才能清掉自己区间内的旧mirror。
如果AIV提前写回owners，AIC会丢失旧token。实现保留一次每请求的清旧完成通知：

```text
AIC：QK/PV下发 → Advance(16条) → … → 旧owners读取/清旧完成
                                             ↓ clear-read
     → 自己区间写新 → Q0尾部收尾 → done

AIV：owners/records → UB最终owners → mirror分块VF/MTE3插空
     → Q0尾部（V1/V2已下发）等待clear-read → 写回自己的owners
     → 等done并ACK → 完整CopySFA结束
```

mirror的VF/MTE3不等待clear-read，只有owners写回留在Q0 epilog。
不能在KV chunk中阻塞等待AIC：AIC可能还需要后续Cube tile才能完成清旧，形成循环依赖。
这不是逐条/逐tile握手，但owners尾部仍有可能暴露，必须测量。

AIV看到AIC已写入部分新owners也可以处理：完整records会在UB覆盖所有本轮改动slot，
未改动slot不受影响。本轮SFA仍从prepared slots/plan定位，不读取更新中的mirror。
不新增mirror/owners DCCI；跨核完成信号不等于缓存发布，外部仍以独立kernel退出为边界。

事件采用CrossCore模式4：clear-read=10/26，done=12/28，ACK=13/29。
两个数学AIV都参与收尾，即便INDEX_AIVS=1；零miss/错误也配对，ACK前不得复用SSBuffer。
它与 `COPY_SFA_INDEX_AIC_INPUT=1` 互斥。slots>8192或union miss>512时，整个请求
退回全AIC；AIV不调用会越过分工边界的旧fallback，只排空已发输入及收尾事件。

## 预算与测量

先用 `CHUNK=16`，由此前64条约20µs估算目标4–5µs，但不是设备保证。
CHUNK是每S2 tile的阶段操作数，400 miss仍需扫描约800条阶段操作；
预算缩小可能增加Q0尾部残留。AIV的STEPS是每KV chunk的状态推进数，与CHUNK单位不同。
两者同时测：AIC批次是否缩短、尾部是否变长，以及完整CopySFA相对原生SFA的差值。

`--profile` 模式4仍使用AIV阶段计时，mirror字段包含自己的推进与最后等待；
不把AIC重叠时间再次加进去。MarkStamp的AIC轨道27→31表示一次Advance，
Q0末尾可能连续出现多次。最终以无内部打点的msprof整链时延验收，不承诺零开销。

## 服务器命令

```bash
COPY_SFA_INDEX_PIPELINE=4 COPY_SFA_INDEX_CHUNK=16 \
COPY_SFA_INDEX_AIC_PERCENT=25 COPY_SFA_INDEX_AIVS=2 \
COPY_SFA_INDEX_STEPS=2 COPY_SFA_INDEX_AIC_INPUT=0 \
BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh

# 真实算子：分工边界、数值、KV安装、全mirror/owners校验。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --source-capacity 131072 --miss-pattern boundary --index-slots boundary \
  --layers 4 --iterations 3 --check-index-reuse

# 性能：不打开内部profile，以相同输入比较原生SFA。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --source-capacity 131072 --miss-pattern random --index-slots random \
  --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_hybrid_msprof
```

第二组只把构建时STEPS改为4；之后可固定STEPS再比较AIC_PERCENT，避免混改变量。
GraphEx的隐藏地址、FX参数和注册GVA契约不变，服务器仍需核验实际编译图。

# CopySFA：AIC Scalar 稀疏索引更新穿刺

> 历史实验，已退出生产编译。对应代码与开关保存在标签 `wzh/dev-with-owner`；当前使用 [v3 单AIV稀疏 mirror 更新](copy_sfa_mirror_patch.md)。不要按下文开关配置当前版本。

本文记录纯AIC模式3；AIC小批推进、其余交给双AIV的版本见[混合模式4](copy_sfa_index_hybrid.md)。

## 范围和状态

- [x] `COPY_SFA_INDEX_PIPELINE=3`：每请求只由处理 Q0 的一个 AIC 更新 owners/mirror。
- [x] AIV 不分配索引专用 UB/Event，不执行索引 MTE2、VF 或 MTE3；旧模式0/1/2保留。
- [x] 每个 S2 tile 的 QK/PV 下发后推进有界工作，Q0末尾收尾；错误回到原 status。
- [x] 沿用真实 `test_copy_sfa_mtp_c8.py`；增加同流连续调用的幂等验证选项。
- [ ] 服务器 CCE 编译、核间事件、缓存发布、真实数值及性能验证。

这里只迁移索引更新。KV gather、miss plan加载、payload安装、raw双缓冲、解量化、
UB→L1、QK/softmax/PV不变。因此不能要求时间线上所有AIV MTE2/MTE3都消失。
模式3与 `COPY_SFA_INDEX_AIC_INPUT=1` 互斥，不复用它的owners/records搬运握手。
不改Pool、wire、Torch/ACLNN接口或外部HBM分配，只重编部署C8 OPP。

## 算法与插入点

AIC Scalar直接读写GM，通过自身DataCache访问，不经过L1，不使用矩阵乘做索引。
当前契约要求旧mirror/owners一致、每请求目的slot唯一、不覆盖本轮hit。

```text
Q0入口：定位本请求/层的owners、mirror、reply、completion，不读reply
每个S2 tile：
    原QK下发 → 原上一tile PV下发
    → AIC Advance：
        completion未就绪：刷新并探测一次，直接返回
        completion已就绪：首次解析header/offsets
        清旧阶段：old=owners[slot]; mirror[old]=-1（非空owner）
        所有旧值清完后，写新阶段：owners[slot]=token; mirror[token]=slot
        每次最多CHUNK条阶段操作；不扫描完整mirror
Q0末尾：处理剩余工作 → SSBuffer发布错误/工作计时 → 两AIV读取并ACK
完整CopySFA退出 → 原APPLIED/下一轮LISSend
```

先清完旧值再写新值，避免清旧覆盖刚发布的新映射。两个阶段合计约 `2×union_misses`
条操作，每条阶段操作最多访问一条record。400 miss需要800条；逻辑访问量最多约
12.5KiB/请求，但随机Scalar访问会有cache-line放大，不能按HBM峰值带宽推断耗时。

`COPY_SFA_INDEX_CHUNK=8/16/32/64/128` 是每S2 tile的操作预算，不是每KV chunk，
也不是原模式2的STEPS。Q0有19个S2 tile，若很早ready，CHUNK32最多推进608条，
仍有约192条留在末尾；CHUNK64理论上13次推进可完成400 miss。实际ready较晚时，
两者都可能有明显末尾残留。大批次还可能延迟下一次矩阵指令下发，必须实测权衡。
不做微秒计时抢占、不保证工作恰好填满硬件空泡。STEPS/AIVS/PREFETCH/BLOCK_BYTES
在模式3中不生效；不把两个AIV原来的并行度等同于AIC Scalar并行度。

## 同步与缓存边界

- AIC独立观察completion，只对该行DCCI；成功前不读/预取header或records。
  AIV仍按原路径观察completion并消费miss。这是两个核各自的缓存视角，不是同核重复读。
- 中途探测不阻塞；Q0尾部未ready才等待，保持现有5秒诊断超时，错误也交回两AIV。
- SSBuffer使用原CVSharedParams之后一个32B对齐区，AIC写一次、两AIV读。
  模式4逻辑事件12发布done，13回ACK；AIC侧第二个AIV的事件加16。
  ACK在下一次Q0 Begin或最终退出时消费，避免覆盖旧结果；没有逐tile握手。
- AIV在当前V1/V2下发后才等待结果。AIC不等AIV当前KV提交来启动索引更新，
  收尾结果不能放在需要下一tile V0/V1才能推进的位置。
- mirror/owners每请求改为单AIC写者，AIV不读写这两个表；当前hit由prepared slots定位，
  miss由reply plan定位。索引更新不代表payload安装已完成，外部边界仍是整个kernel退出。
- 不逐项DCCI mirror/owners，沿用独立kernel退出的缓存发布机制；SSBuffer done只表示
  Scalar工作完成，不能当作HBM已对其他核可见。不得套用于没有相同退出处理的SuperKernel。
- 不新增FX参数、注册区或GVA。真实GraphEx仍检查原隐藏reply/completion/owners、
  实际设备地址及LISSend→CopySFA→APPLIED顺序；本机不能代做设备核验。

## 构建与验证命令

先用CHUNK64试400 miss；对照32只改该值。默认流水模式仍为1，不自动切换。

```bash
COPY_SFA_INDEX_PIPELINE=3 COPY_SFA_INDEX_CHUNK=64 \
COPY_SFA_INDEX_AIC_INPUT=0 BUILD_JOBS=32 SOC_VERSION=ascend950 \
bash csrc/build_c8_ops.sh

# 不建内存池：数值、完整KV、mirror和owners；随后可换misses=0/100/500/513。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --source-capacity 131072 --miss-pattern random --index-slots random \
  --layers 4 --iterations 3

# 同流无Host同步地重复调用，检查幂等/回写；不参与性能统计。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --miss-pattern random --index-slots random --check-index-reuse --execution graphex

# 异步completion/空slot/错误收尾分开验证。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --misses 400 \
  --index-slots free --delay-us 200
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --pool-error 13398

# 无内部打点的完整性能，用msprof与同负载原生SFA比较。
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --source-capacity 131072 --miss-pattern random --index-slots random \
  --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_aic_scalar_msprof
```

## Profiling解释

`--profile` 时，原 `mirror_us` 字段在模式3中改为AIC各次Advance的时间总和，
只放在Q0/V0记录，Q0/V1为0；包含探测和header解析，不包含两次Advance之间的数学计算。
它不再是AIV流水耗时，也不包含kernel退出的缓存处理；不要与旧模式的同名字段直接作
相同口径比较。完整时延仍以关闭内部profile的msprof为准。

`SFA_MARKSTAMP=1` 时，AIC轨道使用 `batch*128+28` 标记首次解析完成，27→31标记
一批Scalar更新。与AIV同ID但轨道不同；AIV核筛选不限制AIC标记。Q0尾部重复27→31
表示剩余更新集中排空，不是已被掩盖。该标记不引入额外Event。

本机临时模型只验证生产类的寻址、两阶段更新、CHUNK预算、错误和SSBuffer交接，
不模拟DataCache、CCE或实际QK/PV时序；不入库为正式设备测试。

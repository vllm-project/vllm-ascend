# CopySFA：SIMD mirror 窗口更新

## 范围与状态

- [x] 新增 SIMD/MTE 后端，默认启用，纯 AIC Scalar 后端保留为编译期回退。
- [x] 四 query × 双 AIV 分担窗口；不恢复 HBM owners，不需要 AIC 索引 done/ACK。
- [x] 扩展已有真实算子单测及 CPU profile 解析回归，不新增 mock/stub 入库测试。
- [ ] 服务器 CCE 编译与 UB 资源报告、设备正确性、图重放及性能验收。

只更换索引更新实现。不改框架调度、Pool、wire、Torch schema、tiling ABI、注册地址、
KV gather/install 和 SFA 数学流水。组末仍通过 `update_mirror=True` 更新，前两个
shared 层的 `False` 不更新、不分配新增索引 UB，也不等待索引握手。跨端口 Gather 留待下一步。
实现不预先承诺比 AIC 快；连续窗口是用额外带宽换掉逐 token Scalar 和稀疏小 DMA。

## 数据与所有权

沿用 Pool v3 的 `Install {int32_t token, slot, victim_token;}` 三元组。记录及 payload
在相应 generation 的 completion 确认前不读取、不预取。只在 completion 上保留 DCCI，
不新增 mirror/records DCCI。后台推进未 ready 时每S2 tile最多探测一次；真正消费 miss/结束 query 时
仍走原等待和超时。没有 metadata-ready 或提前读取未发布 header 的新约定。

mirror 为已有普通 HBM Tensor，完整行步长来自现有 tiling；不改注册方式。

```text
lane = query * 2 + subblock                  # 0..7，仅 headTile=0
window_id = lane, lane+8, lane+16, ...
window = mirror[stable_row][window_id*1024 : min(C,(window_id+1)*1024)]
```

每窗口 1024 个 INT32，即 4KiB；末窗口按有效字节传输，不能覆盖行尾 metadata/padding。
同一窗口只有一个 AIV 写者，四 query 即使分到不同 AIC 也不冲突。其它 head tile 不维护索引。
Pool 保证本轮 new tokens 唯一、victims 唯一且二者不相交；本轮 hit 受保护。否则此后端
不能自行决定重复 Scatter 的优先级。不同窗口可以交错清旧/写新，无需全核两阶段屏障。

## 每次推进做什么

```text
BeginQuery：设置独占窗口游标；不扫描 mirror
首次看到 completion：解析原 offsets → 异步读 records cache、首窗口
每个 KVGather chunk：
    提交 raw KV MTE2 → 先发布 raw queue ready
    → 有界 ProgressMirror
        等当前 records/window 的自身输入事件
        Vector Gather 拆三元组、批量校验（仅新 cache）
        Vector 筛选属于窗口的 victim/token，UB Scatter 清旧/写新
        窗口扫描完全部 records：V→MTE3 写回 → 预读另一 bank 的窗口
    → 原 raw DeQue / 解量化 / UB→L1 / 唯一 install-bit 写 KV
query 正常 V1/V2 下发后：完成未推进窗口 → drain 本 lane 写回 → 读一次错误标志
全部参与 AIV：原 SyncAll/status 汇总 → kernel 完成 → 原 APPLIED / 下一轮 LISSend
```

每次最多应用 `COPY_SFA_MIRROR_RECORDS_PER_STEP` 条，默认 256，支持 64..1024 的64倍数。
Scalar 仍推进游标、发 DMA/事件和读最终错误，但**不逐条读取 GM records、算 mirror 地址或写表**。
完成后的lane不再推进；提前探测不按每个raw chunk反复DCCI，已确认generation复用原缓存。
真实 Vector/MTE 指令共享原资源，并非独立并行引擎；有界推进不等于保证完全掩盖。

使用独立 1024-record cache（12KiB）、两个 4KiB 窗口、256B 诊断区，共20.25KiB。
H32/H64 沿用现有32-head tile，显式 UB 合计约214KiB/AIV，最终以 CCE 报告为准。
这不是 SIMT，不需要额外 SIMT stack/cache 配额。

`M<=1024` 时每 lane 读一次 records，跨窗口复用。`M>1024` 时每窗口分批扫描所有 records，
复用 cache 前仅做必要 V→MTE2 保护；没有400/1024条功能上限。大量 union miss 时的重复
扫描和 query epilog 可能成为瓶颈，需要单独测，不能沿用小 miss 的掩盖结论。

两个窗口各有 MTE2→V、V→MTE3、MTE3→MTE2 事件；只在对应 bank 复用时等待写回。
不增加每窗口 PIPE_ALL、AIC/AIV 索引握手。raw KV 双缓冲仍由原 Vector/安装 MTE3 依赖保护，
不能因去掉 AIC 索引握手而删除。先发布 raw ready，再追加索引 MTE2，避免 raw 事件被拓宽。
错误仍完成数学握手/所有已提交 DMA 后由 status 报告，不在部分核上提前退出。

## 流量与诊断

M=0 不搬 mirror/records、不运行索引 VF；正常 SFA/completion/status 不跳过。
M>0 时当前原型扫描所有 mirror 窗口，**不是稀疏字节量**：

| 项目 | 每请求逻辑字节量 |
| --- | --- |
| mirror 输入＋输出 | `2*C*sizeof(int32_t)`；C=128K 时1MiB，BS32时32MiB |
| records，M<=1024 | `8*M*sizeof(Install)`；400时38,400B |
| records，M>1024 | `ceil(C/1024)*M*sizeof(Install)` |

SIMD 工作量还包括每窗口筛选 records，约 `ceil(C/1024)*M`，不能只按 HBM 带宽估计时间。
目前不在热路径排序/按行分组，也不逐 patch 下发64B DMA；若该放大不可接受，再评估
Pool 预生成窗口目录或其它稀疏计划，不在此提交引入协议变更。

profile shape/版本保持 v4 `[layers,B,4,2,32]`。AIC 的16–24字段在SIMD模式全零；
25为 `0x53494d44`，26–30分别为窗口数、record cache加载次数、mirror读字节、mirror写字节、
records读字节；31是query尾部补齐/drain耗时。6是推进调用累计的提交/依赖等待时间，
**不是纯 Vector 执行时间**，31与之可能重叠，不相加。解析器兼容旧 AIC v4日志，
按所有八个 lane 汇总每请求字节量，禁止把 AIC/未启用写者的零值混入 SIMD 样本。
`SFA_MARKSTAMP=1` 时，27/31在Vector上框定正常有界推进，28在MTE2上标记首次输入下发；
query尾部余量看9→10，具体管线重叠仍需设备时间线，不由Host计时推断。

## 编译与验证

只重编安装 C8 OPP，然后用新进程重新捕获；Pool/hcomm/extension/框架不用重编。

```bash
COPY_SFA_MIRROR_SIMD=1 COPY_SFA_MIRROR_RECORDS_PER_STEP=256 \
  BUILD_JOBS=32 SOC_VERSION=ascend950 bash csrc/build_c8_ops.sh
# 回退：同命令改为 COPY_SFA_MIRROR_SIMD=0
```

无需内存池的真实算子单测（仍校验原生SFA数值、656B安装和完整mirror）：

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --misses 400 --source-capacity 131072 --miss-pattern boundary --index-slots boundary --record-order interleaved --padded-mirror --check-index-reuse
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 4 --heads 64 --misses 2049 --source-capacity 16512 --miss-pattern random --index-slots free --record-order interleaved --profile
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --misses 400 --no-update-mirror --profile
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --active-batches 32,17,3,0,7 --misses 400 --padded-mirror --execution graphex --iterations 5
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 4 --misses 400 --delay-us 100 --profile
```

零miss/4096 miss、pool-error及跨轮新状态也需覆盖。`--check-index-reuse`只验证同一输入的
连续kernel幂等，不能替代不同generation/记录的多轮测试。`--delay-us`不是URMA可见性证明。
GraphEx单测应检查 FX 参数、原注册VA/GVA、流归属及跨流依赖；没有实际NPU时不能声称已通过。

性能先不加细粒度profile/MarkStamp：

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --misses 400 --source-capacity 131072 --perf --warmup 3 --iterations 10 --with-msprof --profile-dir tmp/simd-mirror-perf
```

另跑 `--perf --profile` 看字节/epilog，不与无打点 kernel 时延混用。最终还需整网按同组
三个 shared 对比，确认组末收益、前两层无回归；此处没有更改它们等待 completion 的时机。

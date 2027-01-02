# CPU miss plan：用紧凑路由替代 CopySFA Match

> 本页记录 v2 引入路由的历史设计；路由语义继续保留。当前 wire 已升级 v3（12B三元组），profile 为 `[L,B,4,2,32]`；当前偏移、构建和解析命令以 [共享协议](remote_du_protocol.md) 和 [稀疏 mirror 更新](copy_sfa_mirror_patch.md) 为准。旧 v2 日志请使用基线标签的解析器。

## 1. 范围与进度

- [x] 在生产 DU 的两次 MergePair 与最终 Classify 中生成路由。
- [x] 回包 v2：每 query offset、有效 routes、固定容量 payload 地址。
- [x] CopySFA 删除 token/record 匹配及更早 query 扫描，直接 MTE 加载路由。
- [x] mock、CPU 多层多 worker 校验、实际 LoadPlan 方法穿刺及新版 profile 字段。
- [x] 开发机47项 CopySFA/LISSend、21项 Pool/重放回归通过；不等同于 NPU 验证。
- [ ] 服务器编译、BS32/miss400 单算子数值和 msprof 性能验证。
- [ ] 真实 URMA eager / GraphEx、多层多步及完整 chain 验证。

不改 LISSend、原 SFA 数学、slot 分配、mirror/owners 更新、APPLIED、mla_proj 或 Torch schema。
不新增运行时算法选择，也不保留旧 Match 回退。当前链路固定 CopySFA，同 session 对照为 LI＋原生 SFA。
它收到同一 v2 回包但不消费 routes，因而也需要更新普通 OPP。

## 2. CPU：只在已有遍历上附加工作

```text
主 worker：Merge(q0,q1) → token + 2-bit 来源
helper：   Merge(q2,q3) → token + 2-bit 来源
                     ↓ helper release / 主 acquire
主 worker：最终 merge → tokenSlots[token] → hit / miss
           miss：向引用该 token 的各 query 追加 local ordinal
                 仅最早 query 的 route 设置 bit31
           → 原 AllocateMissSlots
gather：   将四路有效 routes 连续 memcpy 到 reply，同时生成 records / payload
reply：    payload → metadata（包括 routes）→ completion，末条 CQE 后原 Commit
```

内部来源 tag 不是公开 query-mask 接口；不传给 NPU，也不存入每层索引。
每个 Job 预分配 `8192B origins + 4×2048×4B routes + 16B counts`，约40KiB。
主辅写独立4096B origins 半区；只清四个 counts，不全量清 routes，不在热路径分配。
最终分类仍只查一次 flat 索引，不重新扫 TopK 或整张 slot 表。
序列切换、slot 选择与 Commit 使用原实现，不把当前路由保存成下一轮索引。

## 3. 传输与 NPU 消费

精确字节布局以 [共享协议](remote_du_protocol.md#4-回复与传输量) 为准。
每个 request 的四路 routes 分别保持该 query 的 miss token 升序；每项 uint32：

```text
route & 0x7fffffff = request-local union miss ordinal
route & 0x80000000 = 本 query 负责安装
group ordinal = miss_offsets[request] + local ordinal
```

低31位不是全组编号。query offsets 则是全组 routes 的元素偏移，两者不要混淆。
metadata 使用实际长度，固定容量区的空洞不发；零 miss 跳过 gather/payload，仍发布
合法 header、零长度 query offsets 和 completion。不增加 ACK 或网络往返。

CopySFA 保持原 prepared VF 压紧。首次 miss 等 completion 后检查 v2 header、query
路由长度及地址范围，一次 MTE 读取最多8KiB到现有 ordinals UB，再用 MTE2→S 交接。
不再逐 token Match，也不读取早先 query 的2048项；零 miss 在 query 收尾验证回包。
安装者从已有 record 取 destination，非安装者直接从 staging gather。
原 raw 双缓冲生命周期、唯一安装计数、错误 drain 和请求 owner 索引更新不变。

安装位只分配到 query，不把整个请求交给一个 AIV；该 query 内仍按虚拟行归属分给两个 AIV。
completion 缓存仍是每 AIV、每次 kernel 的 generation 缓存，不是跨 replay 的全局标记。

## 4. 预算与统计口径

记每请求 union miss 为 U，四路 miss 引用合计为 R。额外路由为 `4R` 字节，query
offsets 固定每请求20B；对齐以实际 metadataBytes 为准。
单测400miss fixture 的 R=1000（200/400/200/200），G16 约新增64.3KB；两组约128.6KB，
相比8.397MB有效 KV payload约1.53%。只按10/20/40GB/s计算的单组额外传输为
6.43/3.22/1.61μs；这不包含组包、CPU执行及链路固定开销，不是测量值。

Pool 原 `--du-classify-timing` 的两次时钟现在自然包含来源 tag 和 plan 生成。
路由 packing 位于原 gather 阶段，没有逐 token 打点或新的 worker 调度。
建议先控制新增 Pool service 在10–20μs量级作为实验预算，但不承诺该增量。
历史 NPU `metadata_match` 数百μs与 CPU 增量不能直接相减推算完整 kernel 收益。

新 CopySFA JSON 带 `profile_version=2`；第3个 uint64 槽（零基 slot3）改为
`miss_plan_load_us`，原 slot3 为 `metadata_match_us`。版本1/无版本历史日志不得按新版解读。
其它字段、形状 `[L,B,4,2,16]` 不变。细粒度诊断和无打点 msprof 必须分两次跑；
不能把不同核的最大值相加，最终比较完整 CopySFA 和 LISSend→APPLIED chain。

单测 `--profile` 默认在末尾打印 `COPY_SFA_PROFILE_SUMMARY`，不再刷逐调用 JSON。
表格按 G/query/subblock 展示各阶段与 V0 window 的 p50/p90（us），跨请求/层/有效 step
汇总并排除 warmup；另列实际 miss 范围及 plan/mirror/wait/install 的最大值和所在位置。
mirror 的 owner 与其它核分开统计，避免大量零值掩盖耗时。该表不提供伪造的阶段总和，
V0 window 不含完整 epilog，不能代替 msprof kernel 时长。

需要保存原始记录时追加 `--profile-raw`（隐含 `--profile`）；已有 v2 日志无需传回：

```bash
python test/copy_sfa_profile.py run.log --warmup 5
# 也支持单个 COPY_SFA_PROFILE_JSON 的 JSON 对象文件
python test/copy_sfa_profile.py sfa_profile.json
```

旧 v2 日志没有显式 generations 时按每组首条记录校验组内一致性；无版本或 v1 日志会
明确拒绝，不把旧 metadata_match 冒充 miss_plan_load。不同运行不要拼接到同一个输入文件。

## 5. 编译和执行

NPU 端重编 Torch extension、普通及 C8 OPP；Pool 端重编并重启内存池。
此改动无需重编 hcomm 库。旧进程、连接、GraphEx 编译对象必须销毁，重新分配/注册
reply arena；不能只替换一个 so 后继续 replay 旧图。

```bash
# NPU 端，仓库根目录
BUILD_JOBS=32 SOC_VERSION=ascend950 ENABLE_C8_MTP_OPS=1 bash build_and_install.sh

# Pool 端，仓库根目录；需要 perf 符号时前缀 PROFILE=1
bash test/urma_mock_pool/build.sh

# 无 Pool 的数据路径和跨 generation 回归
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 1 --misses 100
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --layers 4 --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 0 --layers 4 --iterations 3

# 固定400miss，不让 warmup 把 miss 变成 hit；内部计时单独跑
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --perf --warmup 5 --iterations 10 --profile

# msprof 性能穿刺，不开 --profile
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 \
  --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_plan
```

Pool 保持 `--pipeline-mib 0 --du-concurrency 2 --du-workers 32` 及原来的 poll/gather/sibling
绑核；部署方法见 [生产 Pool](remote_du_merge_sibling.md#4-编译与绑核)。不新增 plan 开关。
新启动日志带 `miss_plan=cpu protocol=2`。出现协议不匹配应重编两端，不绕过校验。

CPU 回归命令（不需要 CANN/URMA）：

```bash
PYTHONPATH=test python3 -m unittest test.test_copy_sfa_contract test.test_copy_sfa_pipeline
PYTHONPATH=test python3 -m unittest test.test_remote_du_replay
```

覆盖独立 oracle、token0、全共享/全不共享、每 query 最多2048 miss、1/16/32 worker、
G0/G1、1/4层、零 miss、跨轮淘汰、实际 metadata 传输与末条 CQE 前源区不复用。
离线 reference 兼容旧 v1 capture 的相同 Init/Request/Response 大小，只重放旧算法；
它不生成 v2 plan，不可用来代替生产 plan 性能。生产建链只接受 v2。

单算子内还有 mirror 更新和原流水的首 miss 停顿；此次只针对路由匹配。
是否达到 `copy_p50 <= native_p50 × 1.01`，必须由服务器结果决定。

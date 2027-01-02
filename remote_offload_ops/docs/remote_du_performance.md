# Pool DU 性能对照与双组并行

当前生产已切换到 [无打点基线](remote_du_clean_baseline.md)。本文的 profile、capture、
算法选项和重放结果是清理前版本的实验记录，不适用于新 Pool 启动参数。
旧重放使用 `test/remote_du_reference/`，不再编译当前生产 Session。

本文是本轮实验与运行入口。协议见 [remote_du_protocol.md](remote_du_protocol.md)，
存储和状态语义见 [remote_du_pool.md](remote_du_pool.md)。不修改 LISSend、Consume、SFA、
Torch schema、NPU 注册区或最大聚合率；单 jetty 保持不变。

**当前线上默认为 `pairwise_unchecked + none`，见 5.11。** 第 5 节之前各轮的“未切换线上”
表示当时实验状态，保留历史结果与对照命令；不能据此推断当前 Pool 仍默认 baseline。

## 1. 进度和边界

- [x] Pool 与独立 benchmark 共用 `sorted_du.h` 和 `remote_du_session.h`。
- [x] 启动时 affinity 设置、读回及物理核冲突检查；显式绑定失败终止新会话。
- [x] 实际初始 owners、每命令 TopK/描述符、实际 miss records 的二进制采集。
- [x] 真实序列连续重放：单/四层、1/16/32 worker，CSV 与末尾合并性能输出。
- [x] 保留基线；可选 NEON head 寄存器维护及 Commit 连续区间复制。
- [x] 两个独立命令上下文，单 SQ/CQ owner 非阻塞推进；worker 常驻忙等待。
- [x] `--pipeline-mib 0.5`：组内 gather/WRITE 分块重叠，无 token padding。
- [x] 本地 CPU 仿真验证多轮 payload、完成乱序、状态独占和 DMA 源区生命周期。
- [x] 将 `pairwise_unchecked + none` 接到线上 LISSend Pool 默认配置，保留 checked/旧 baseline 回退。
- [ ] 服务器编译 Pool、验证 Linux affinity、真实 fixture 和 1/16/32 worker 性能。
- [ ] 服务器 eager/GraphEx 多轮、环绕、重连与 msprof 准入。

本地非服务器 CPU 的性能不是准入结果。thread CPU time 暂不采集，按 wall time 观察；
本轮首先解释 classify/commit 的算法和内存差异，不用并行吞吐掩盖单请求回退。

## 2. 构建与绑核

只需重编 Pool 和 CPU benchmark，不需重编 NPU OPP、Torch extension 或 hcomm：

```bash
PROFILE=1 bash test/urma_mock_pool/build.sh
bash test/build_remote_du_replay.sh
./test/test_remote_du_parallel
```

检查服务器拓扑：

```bash
lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE
```

下文 `DU_CPUS16`、`DU_CPUS32` 为实际拓扑中不同物理核的逗号列表；`POLL_CPU` 为另一个
物理核。必须由服务器拓扑选择，不假定 CPU 编号间隔 2 就能排除 SMT。

Pool 复用 `--gather-cpus` 配置 DU affinity；该列表长度仍需与 `--gather-threads` 一致。
`--du-workers` 决定实际 DU worker 数；未设置时为 `min(B,16) × concurrency`。
不指定 CPU 列表则继承进程允许掩码，**不是已完成绑核**。

启动打印每个 worker 的 TID、requested CPU、读回 effective mask、实际 CPU、NUMA、
package/core、SMT siblings 与 LLC CPU 列表。重复 CPU、SMT 同胞及显式配置的 poll/worker
共核均被拒绝。没有显式指定 poll CPU 时只能报告，不能保证它不会与 worker 共核。

默认状态在初始化线程分配；`--du-worker-first-touch` 在绑定后的 worker 上构造私有
索引，按 `(layer*requests+row) % workers` 分配初始化责任。常规 BS32、G16 分组与该映射
一致；任意请求重排后不保证状态与执行 worker 的 NUMA 归属仍一致。这个选项不迁移 KV
大 arena、URMA 接收区，不等价于绑定所有内存。

## 3. 先采集实际输入（只测功能）

在原来能建链的 Pool 命令上增加以下参数，其他设备/EID/网卡参数保持不变：

```bash
./test/urma_mock_pool/urma_mock_pool \
  --device "$URMA_DEVICE" --eid-index 0 --jetty-count 1 --control-port 19090 \
  --hold-seconds 600 --poll-threads 1 --poll-cpus "$POLL_CPU" \
  --gather-threads 16 --gather-cpus "$DU_CPUS16" \
  --du-concurrency 1 --du-workers 16 --pipeline-mib 0 --du-capture du_real.bin
```

`du_real.bin` 包含初始 `[L,R,S]` owners、完整连续命令、真实 TopK 和 Pool 安装记录。
采集在命令消费时拷贝 TopK，回包后落盘；**整个采集运行都不能作为性能数据**。
采集文件已存在时拒绝覆盖；重连采集应使用新文件名。等待客户端成功结束后再重放。
四层 BS32 每 step 的 TopK 约 4MiB，初始 owners 约 4MiB。

## 4. 离线矩阵：不需要 NPU/URMA

```bash
python3 test/run_remote_du_replay.py --capture du_real.bin \
  --cpus "$DU_CPUS32" --main-cpu "$POLL_CPU" \
  --warmup-steps 1 --trials 3 --output du_results
```

| case | 请求/层/worker/在途组 | 对照目的 |
| --- | --- | --- |
| a_hot | 1 / 1 / 1 / 1 | 单请求单层下界 |
| b_layers | 1 / 4 / 1 / 1 | 仅增加层轮换 |
| c_serial | 32 / 4 / 1 / 1 | 完整数据集串行 |
| d_g16 | 32 / 4 / 16 / 1 | 当前两组顺序处理 |
| d_copy | 同 d_g16，加 copy-topk | 私有 TopK 副本，copy 成本单列 |
| d_first_touch | 同 d_g16，加 worker-first-touch | 索引 first-touch 对照 |
| d_optimized | 同 d_g16，加 optimized | 算法实现对照 |
| d_commit_detail | 同 d_g16，加 commit-detail | 诊断运行，不与无打点直接比较 |
| e_g32 | 32 / 4 / 32 / 2 | 双组并行基线 |
| e_optimized | 同 e_g32，加 optimized | 优化后并行竞争 |

单独运行一个配置：

```bash
./test/remote_du_replay --capture du_real.bin --requests 32 --layers 4 \
  --workers 16 --concurrency 1 --cpus "$DU_CPUS16" --main-cpu "$POLL_CPU" \
  --warmup-steps 1 --trials 3 --commit-detail --csv du_detail.csv
```

每次执行前打印可复现命令；CSV 无命令列。矩阵输出目录只有一层，包含各 case CSV/log
及 `summary.csv`；终端末尾重复汇总性能。逐请求 CSV 保留实际记录，summary p50/p95/max
是过滤 warmup 后所有 trial/step/request 的分位数，不是组最大值的分位数。

重放先用原算法校验采集的全部安装记录；每个 trial 恢复一次初始 owners，连续执行
warmup 和测量 step，不在两层或两步之间重置索引。最后校验全部 owners。
不生成/拷贝 KV payload，不分配几十 GiB KV arena；离线不能模拟 URMA DMA 对接收区
cache/NUMA 的影响，`copy-topk` 在 Pool 原位也必须做一次 A/B。

`group_wall` 包含 Prepare、生成 records、Commit 和控制线程轮询；`step_wall` 还包含
全部层/组的调度及少量预分配结果快照，不等价于纯算法或端到端 IO。详细校验、CSV
格式化/写盘放在 trial 之后；算法字段只测 worker 中对应函数。不要累加不同请求的
最大值，也不要把 step wall 除以请求数当作单请求延迟。

## 5. 算法和内存 A/B

- 默认保持原 `sorted_du::State` 逐项算法，无 hash，无热路径分配。
- `--du-optimized` / benchmark `--optimized`：NEON head 保存在寄存器中，以常量 lane
  更新；Commit 将连续存活段批量复制。输入范围/单调性检查、hit 保护、victim 顺序和
  提交 generation 语义保持不变。不承诺在所有 CPU/分布下更快，先对照真实数据。
- `--du-copy-topk`：每请求 32KiB 拷到 worker job 私有区；`topk_copy_max_us` 单列，
  `prepare_update_max_us` 和 `du_us` 都包含该成本，不能只看 classify 降低。
- `--du-commit-detail`：在三个大段边界打点，输出 `compact_merge_max_us`、
  `owners_update_max_us`、`finalize_max_us`。它们可能属于不同请求，不可相加。

### 5.1 W1 classify 专项：四路展开、两两归并、软件预取

先只部署 CPU 重放工具，不改变在线 Pool 默认算法，不改 Commit、victim、NPU 算子、
wire 协议、注册地址、FX 参数或跨流依赖。使用既有 capture，不需要重新采集或上传二进制。
W1 指一个 worker 依次处理完整 BS32/四层输入，**不是把输入改成一个请求**。

```bash
bash test/build_remote_du_replay.sh
python3 test/run_remote_du_classify_ab.py \
  --capture du_real.bin --worker-cpu 4 --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --prefetch-distance 32 --output classify_ab_w1
```

CPU 2/4 仅沿用当前服务器示例，须为不同物理核且在允许的 affinity 掩码内。
指定 `--main-cpu` 时必须显式指定 worker CPU；重放程序拒绝只绑主线程而让 worker
继承主线程单核掩码的配置。非 Linux 本地功能测试可省略两个绑核参数，不能据此做服务器准入。

共 9 组交叉对照，末尾额外重跑原始基线，检查测试顺序造成的漂移：

| 归并算法 | 无预取 | residency 读预取 | marks 写预取 |
| --- | --- | --- | --- |
| `baseline`：原四路最小值和 mask 推进 | 是 | 是 | 是 |
| `unrolled`：四路固定展开 | 是 | 是 | 是 |
| `pairwise`：Q0/Q1、Q2/Q3 两两去重，再合并并扫描 residency | 是 | 是 | 是 |

三者仍校验 token 范围及每路严格升序，并生成一致的 miss token、slot。
当前版本不再输出 query mask（见 5.8）；`pairwise` 只在初始化分配 32KiB token 临时区，
不生成最终完整 union 数组，热路径无动态分配。此前有 mask 的历史性能数据仍保留，
不能与去掉 mask 后的数值混为同一版本。临时读写全部计入 classify。

预取距离单位为 resident **条目**，Entry 为 8B；32 条即地址上提前 256B。
`residency` 在扫描位置为 8 的倍数时发读预取；`marks` 每次检查 resident 时，提前读取
未来条目的 slot 并对 `marks[slot]` 发写预取。未来条目不一定命中，因此该实验也包含无效
预取及间接读取的成本。两者都检查未来位置不越界；不组合两种预取，不引入 cache lock。
`none` 使用编译期分支消除预取代码。只有 32 条出现收益后再分别试 16/64，避免先扩大矩阵。

为了隔离变量，脚本不传 `--optimized`、`--copy-topk` 或 `--commit-detail`；显式混用
新 classify 候选/预取与旧 `--optimized` 时会报错。所有 trial 从初始 owners 开始，trial 内
warmup 与测量步连续更新状态；每轮安装记录和最终 owners 都与原始算法校验一致。

输出位于单层目录：

- 每组 `.csv`：逐请求性能及算法/预取参数，无命令字段。
- 每组 `.log`：复现命令、实际 affinity、成功/失败及性能摘要。
- `summary.csv`：classify/Prepare/Commit 的 p50/p95/max，与起始基线逐请求配对的差值
  和 speedup。差值负数表示更快，speedup 大于 1 表示更快；分位数采用排序后向下取整。
- 终端先输出命令和性能，末尾重复打印所有性能摘要，不重复命令。

只需要上传 `summary.csv` 及需要分析的逐请求 CSV；原始 capture 留在服务器。
`baseline_repeat` 若发生明显漂移，应复测，不能把顺序运行的差异全部归因于算法。
优先看 classify 与完整 Prepare，不能把 W1 的 group/step 时间当成单请求延迟。

单独复测一个候选：

```bash
./test/remote_du_replay --capture du_real.bin --requests 32 --layers 4 \
  --workers 1 --concurrency 1 --cpus 4 --main-cpu 2 \
  --warmup-steps 1 --trials 3 --classify-algorithm unrolled \
  --classify-prefetch residency --prefetch-distance 32 --csv unrolled_residency.csv
```

功能回归：`python3 -m unittest discover -s test -p 'test_remote_du_replay.py'`。
覆盖九组多轮随机输入、miss mask/slot/owners 一致性、全 hit、全 miss、空 residency、
无 victim、重复/倒序/越界 token、generation，以及超过 residency 长度的预取距离。

本地初测（2026-09-07）：Apple M4、Clang `-O3`、未绑核，使用
`test_remote_du_parallel local_fixture.bin` 生成的合成 BS32/四层 fixture；warmup 1、
trials 3，每组 1152 条测量记录。以下为 classify p50，单位 μs：

| 算法 | 无预取 | residency | marks |
| --- | ---: | ---: | ---: |
| baseline | 7.917 | 10.125 | 9.708 |
| unrolled | 8.958 | 11.791 | 11.250 |
| pairwise | 12.750 | 14.750 | 14.250 |

末尾 baseline 复测为 7.875μs。此合成数据使用 16K source、连续初始 owners，
**不是服务器真实 capture，也不能替代服务器的约 80μs 基线**。本地暂未看到候选收益，
因此不切换生产默认值；服务器复测后再决定保留哪条优化。

### 5.2 C2/W32：复测 W1 胜出候选

服务器 W1 的实际 capture 汇总（`host_profile`，提交 `8c556ab19`）：baseline、unrolled、
pairwise、pairwise+marks 的 classify p50 分别为 79.77、74.20、70.18、68.91μs。
末尾 baseline 为 79.94μs，漂移约 0.21%；主要收益来自两两归并，marks 增益较小。
用户继续调整预取距离未观察到帮助，因此本轮不再扩展距离矩阵。

只测试 baseline、pairwise、pairwise+marks，末尾重跑 baseline。保持当前最快的双组
并行和 32 workers，不改 capture、Commit 或状态生命周期：

```bash
python3 test/run_remote_du_classify_ab.py \
  --capture du_real.bin --workers 32 --concurrency 2 --suite finalists \
  --cpus "$(seq -s, 4 2 66)" --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --prefetch-distance 32 --output classify_ab_c2_w32
```

本次只扩展 Python 测试编排和汇总；已有 W1 版本的 `remote_du_replay` 不需重编。
尚未构建时先运行 `bash test/build_remote_du_replay.sh`。`--cpus` 必须提供恰好 32 个 CPU；
这里只沿用已验证的绑核列表，不反转 CPU 顺序。W1 命令及默认 full 矩阵继续兼容。

除原有逐请求指标，`summary.csv` 增加：

- `group_classify_max_p50_us/p95_us`：先取每个 trial/step/layer/group 中最慢请求，
  再跨组统计分位数；不是把不同请求的阶段最大值相加。
- `group_prepare_max_p50_us/p95_us`：同样统计完整 Prepare 的组内最慢请求。
- `g0_classify_max_*`、`g1_classify_max_*`：分开观察两组长尾。
- `paired_group_classify_max_delta_*`：候选与起始 baseline 的同轮同层同组最大值之差；
  每组最慢请求可以不同，因此它与逐请求配对差值不是同一口径。
- `group_wall_*`、`step_wall_*`：按组/step 去重后统计，包含 CPU 重放流程的调度与 Commit，
  不含真实网络及 NPU；不得当作线上 Consume wait 或端到端延迟。

准入先看 group classify/Prepare 长尾是否下降，再看 step 时间和末尾 baseline 漂移。
两两归并额外临时区为 40KiB/state，W1 的收益不能直接保证多 worker 下也成立。
只需上传 `classify_ab_c2_w32/summary.csv`；若需逐请求分析，再提供四组 CSV 和绑核日志。
本轮仍不修改线上 Pool 的默认 classifier。

### 5.3 C2/W32 实测结论与 Commit 后续排查

服务器实际 capture 汇总见 `host_profile`，提交 `48c47c355`。单位 μs：

| 指标 | baseline | pairwise | pairwise+marks | 末尾 baseline |
| --- | ---: | ---: | ---: | ---: |
| 请求 classify p50 | 81.17 | 71.79 | 70.36 | 80.94 |
| 整组最慢 classify p50 | 84.01 | 74.53 | 72.53 | 83.95 |
| 整组最慢 classify p95 | 91.35 | 84.08 | 84.13 | 91.26 |
| 整组最慢 Prepare p50 | 85.59 | 76.17 | 74.10 | 85.50 |
| 请求 Commit p50 | 23.19 | 23.08 | 23.11 | 23.13 |
| CPU 四层重放 step p50 | 496.78 | 459.22 | 449.19 | 488.18 |

结论：pairwise+marks 相对起始 baseline，整组 classify p50 下降约 13.7%，Prepare
下降约 13.4%，step 下降约 9.6%（相对末尾 baseline 约 8.0%）。主要收益来自归并结构；
marks 相对 pairwise 再减少约 2μs 的整组 classify 中位数，但 p95 基本相同。
首尾整组 classify 中位数稳定，Commit 未明显变化。保留两个候选，下一步在真实 Pool
验证，不将 CPU 重放收益直接外推为 Consume wait 的同比下降。

此外，本轮未优化 baseline 的整组 classify 已从此前 W32 的约 127μs 降至约 84μs，
原因尚未确定；这部分不能计入算法收益。原始二进制未上传，本地仅分析汇总。

线上另外报告 `reply_us≈267.7μs`、index update 约 80μs，目前缺少该条完整
`REMOTE_DU_PROFILE`，先核对口径再决定改法。以当前 `profile_version=3` 实现为准：

```text
Start → Prepare → gather → payload/metadata/completion 的 WRITE 与 CQE
                                                           ↓ reply_us 截止
                                                      StartCommit
                                                           ↓
                                                      PollCommit
                                                           ↓ pool_service_us 截止
                                                      report / Finish
```

`reply_us` 不包含本轮 Commit。如果 80μs 指 `index_update_us`，它在 reply 截止后发生，
不能从 267.7μs 中减掉；service 约为 reply 加该提交阶段及少量控制开销。Commit 期间上下文
仍占用，因此可能推迟下一层同组命令的启动；该启动前等待又不在新命令的 reply 计时内。
另一组无显式全局 Commit 屏障，但不能据此排除共享资源干扰。

目前 Commit 包含三个阶段，已有 `--du-commit-detail` 可直接观察，无需新增 kernel 打点：

| 字段 | 含义 |
| --- | --- |
| `index_update_us` | 控制线程派发 Commit 至观察全部 worker 完成 |
| `index_update_max_us/mean_us` | 每请求 Commit 函数内部 wall time 的组内最大值/均值 |
| `compact_merge_max_us` | 过滤 victim、与 misses 归并、写入新有序 residency 的组内最大值 |
| `owners_update_max_us` | 写入 miss 对应 owners 条目的组内最大值 |
| `finalize_max_us` | 交换 residency buffer、推进 CPU 内部状态的组内最大值 |

各子阶段最大值可能来自不同请求，不可相加；`index_update_us - index_update_max_us`
仅是派发/观察差异的量级线索，不是精确的调度耗时分解。

按 8192 slots 估算，旧 residency 和新 residency 各约 64KiB，当前即使只有约 100 个
miss 也扫描/重建完整有序表；owners 更新才是 O(miss)。`vector::swap` 不复制整张表。
CPU 重放没有真实 KV gather、URMA 回写，不能直接解释线上约 80μs 的增量来自何处。

后续顺序（尚未实现）：先取得同一条 profile 的全部 Commit 字段；若 compact/merge
占主导，单独对照连续存活区间复制，不与旧 `--du-optimized` 的 classify 修改捆绑。
调度上可另测最后一次 gather 完成后启动 CPU Commit，与回写重叠；前提是 records/payload
已固定，Commit 不修改 DMA 源区，且回写和 Commit 均完成前不释放上下文，下一轮仍须
检查 APPLIED。CPU 索引提交不能冒充 NPU 安装/消费完成。这一调度候选应与算法候选分开 A/B。

### 5.4 直接使用 perf 定位 classify 热点

先不加阶段打点，使用 `test/profile_remote_du_perf.sh`。默认 capture 是仓库内的
`test/urma_mock_pool/du_real.bin`，从任意工作目录调用均按脚本位置解析输入和二进制。
输出默认写入当前目录的 `classify_perf/`，不嵌套多级目录。

```bash
# 已有最新测试二进制时可跳过构建；缺少二进制时采样脚本也会自动调用构建。
bash test/build_remote_du_replay.sh
bash test/profile_remote_du_perf.sh
```

默认 W1/C1，worker CPU 4、主线程 CPU 2，BS32/四层、warmup 1、trials 200，
`pairwise + marks`、预取距离 32，采样事件 `cycles:u`、频率 999Hz、FP 调用栈。
保持真实多轮状态；扩大 trials 为了积累样本，采样运行的延迟不作为性能准入。
构建保留 `-O3 -g -fno-omit-frame-pointer`，没有为了 profiling 禁用优化或内联。

脚本依次运行 record、按函数 report、按源码行 report、annotate；每次运行前打印包含
重定向/日志保存方式的可复现命令。所有分析只选择 CPU 4 的样本，排除绑定 CPU 2 的
主线程参考算法、初始化和 CSV 输出，但仍包含 worker polling、Prepare 和 Commit。
不使用旧 Torch 的 `ProcessRequest` 或 `cpu_du_XX` 线程名过滤器。

默认 annotate 当前 `remote_du_replay` DSO 中的采样函数；函数可能被内联到
`Prepare<...>` 或 `Worker`，不能预设一定出现独立 `ClassifyPairwise` 符号。生成文件：

- `record.log`：复现参数、实际 affinity、重放校验、perf 运行日志。
- `perf.data`：采样原始数据，留在服务器即可。
- `timings.csv`：采样期间重放计时，仅供诊断。
- `report.txt`、`source_report.txt`、`annotate.txt`：可直接上传的文本报告。

若只需 annotate 一个热点函数，复制 `report.txt` 中的完整符号，不重新采样：

```bash
CLASSIFY_PERF_SYMBOL='这里替换成 report.txt 中的完整热点符号' \
  bash test/profile_remote_du_perf.sh --report-only
```

更换输入、CPU 或保存目录时可覆盖环境变量，例如：

```bash
CLASSIFY_CAPTURE=test/urma_mock_pool/du_real.bin \
CLASSIFY_WORKER_CPU=4 CLASSIFY_MAIN_CPU=2 CLASSIFY_PERF_DIR=classify_perf_baseline \
CLASSIFY_ALGORITHM=baseline CLASSIFY_PREFETCH=none \
  bash test/profile_remote_du_perf.sh
```

还支持 `CLASSIFY_PERF_TRIALS`、`CLASSIFY_PERF_FREQ`、`CLASSIFY_PERF_EVENT`；只有确认
硬件支持后才替换采样事件。`--report-only` 必须使用与采样相同的 worker CPU 和输出目录。
采样后至分析完成前不要重编/替换对应二进制或源码。脚本不修改 perf 权限、系统配置，
采样/分析失败时返回非零，不把空报告当成成功。

先看有效样本数量和函数内热点；cycles 样本落在 load/store 附近不能单独证明 cache miss，
也不能把过滤后的百分比当作整个进程的 wall time 占比。相对占比及源码反汇编选项参见
[perf report](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-report.txt)
和 [perf annotate](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-annotate.txt)。
本地通过 mock perf 验证路径转义、命令参数、仅报告模式和失败传播；真实 PMU 采样需在 Linux 服务器执行。

### 5.5 perf 后的明确优化：局部状态与 head 保留

针对 annotate 中最终归并的 head 读取、计数器/地址访问热点，增加两个可独立对照的候选：

| classifier | 相对当前 pairwise 的变化 |
| --- | --- |
| `pairwise_local` | 最终归并使用局部 hit/miss 计数、裸指针、resident 长度与预取距离；循环结束一次写回计数 |
| `pairwise_heads` | 在 local 基础上保留两路 head，只在对应一路被消费后重新加载 |

此轮不改前两次 `MergePair`、输入范围/严格升序检查、mask 输出、marks 预取频率与位置、
victim 或 Commit；不引入 `restrict`、额外内存分配和新的通信参数。使用现有 40KiB 临时区。
局部变量是否最终留在寄存器由编译器决定，应结合新的 annotate 和无采样性能确认，
不能把源码中的局部变量等同于必然消除全部 load/store。线上默认 classifier 仍不切换。

先重编 CPU 测试工具，使用原 capture 运行 W1：

```bash
bash test/build_remote_du_replay.sh
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite registers \
  --workers 1 --concurrency 1 --worker-cpu 4 --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_registers_w1
```

该 suite 固定 marks 预取、距离 32，依次执行 `pairwise_marks`、`pairwise_local_marks`、
`pairwise_heads_marks`、`pairwise_repeat`。所有配对差值以首轮 **pairwise+marks** 为准，
`reference_case` 字段明确记录参考组，不再把相对原始 baseline 的上一轮收益重复计入。
旧 full/finalists suite 保持原来的案例和参考组。

C2/W32 使用同一个 suite：

```bash
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite registers \
  --workers 32 --concurrency 2 --cpus "$(seq -s, 4 2 66)" --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_registers_c2_w32
```

若有收益，再单独采样候选；不要在读取旧 `perf.data` 前覆盖它对应的旧二进制：

```bash
CLASSIFY_ALGORITHM=pairwise_heads CLASSIFY_PERF_DIR=classify_perf_heads \
  bash test/profile_remote_du_perf.sh
```

回归覆盖五种 classifier × 三种预取的多轮随机状态、miss token/slot/owners 一致性，
以及 W1/C2W32 的 registers suite；新增候选也包含全 hit、全 miss、空表、无 victim、
非法输入与 generation 检查。该测试不替代服务器 PMU 和真实性能验证。

本地 Apple M4、未绑核、合成 BS32/四层 capture 的 W1 初测：pairwise+marks、local+marks、
heads+marks 的请求 classify p50 分别为 14.417、13.292、12.458μs，末尾对照为 14.125μs。
中位数有改善，但组级 p95 仍有波动；不将该结果外推为服务器或 C2/W32 收益。

服务器 `cpu-proff.txt`（`90a085a96`）的 W1 结果没有复现本地收益：pairwise+marks、
local+marks、heads+marks 的 classify p50 为 70.36、70.03、74.11μs，末尾基线 70.39μs。
因此继续以 pairwise+marks 为 A/B 参考；local 基本持平，heads 回退，不提升为默认方案。

### 5.6 resident 排名标记与 SoA 布局 A/B

本轮只调整 CPU 私有索引结构，不改变 LI/SFA、网络协议、共享缓冲区、worker 调度和 Pool
线上默认算法。新增候选在同一份 `sorted_du::State` 中实现，通过离线 replay 选择：

| 候选 | Classify 的 hit 标记 | resident 存储 | Commit 新增工作 |
| --- | --- | --- | --- |
| `pairwise` | `marks[residents[r].slot]` | AoS：`{token,slot}` | 无 |
| `pairwise_rank` | `marks[r]` | 保持 AoS | 重建 `bySlot[slot]=r` |
| `pairwise_soa` | `marks[r]` | 独立 token/slot 数组，Classify 只读 token | 重建相同逆向表 |

两次 MergePair、TopK 校验、miss token、free list 和按 slot 轮转的 victimHand 保持原语义。
rank/SoA 在选择 victim 时才读 `marks[bySlot[hand]]`，Commit 过滤改成直接读 `marks[old]`。
这把大量 hit 的间接访问转移到少量 victim 选择和 Commit 的逆向表写入，不代表完全消除了
间接访问。若 victim 扫描跳过很多受保护 slot，Allocate 也可能回退，必须一并检查。

`bySlot` 覆盖全部 slot：resident 排名占前半部分，剩余 free slot 占 marks 尾部的独立位置。
这样同一轮使用 free slot 后再耗尽 free list，不会把已预留位置再次当作 victim。
Commit 结束时重建 resident/free 两部分排名；只有完成重建才结束 pending 状态。
SoA 不维护重复的 AoS 副本。所有数组只在初始化分配，Prepare/Commit 无动态分配。
额外逆向表占 `4 × slot_count` 字节；例如 8192 slot 为 32KiB。SoA 将 classify 扫描的
token 数据从 64KiB Entry 压到 32KiB，但 slot/下一轮缓冲区仍然存在，不是总内存减半。

先在服务器重编 CPU 工具，再用真实 capture 跑 W1：

```bash
bash test/build_remote_du_replay.sh
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite layout \
  --workers 1 --concurrency 1 --worker-cpu 4 --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_layout_w1
```

共七项：pairwise+marks、pairwise+none、rank+none、rank+marks、SoA+none、SoA+marks、
末尾重复 pairwise+marks。相同预取配置下比较布局，none 对照用于区分布局收益与预取变化。
rank/SoA 的 marks 预取直接指向未来 resident 排名，不再读取未来 slot；次数和距离策略保持不变。
每次命令先打印可复现形式，结果写入同一层目录，末尾重新打印全部性能；CSV 不写命令。

重点查看 `summary.csv`：

- `classify_p50_us`、`allocate_p50_us`、`prepare_p50_us`：Prepare 已包含前两项，不要相加。
- `commit_p50_us` 与 `group_commit_max_p95_us`：观察转移成本以及最慢请求的尾延迟。
- `group_prepare_max_p50_us/p95_us`：C2/W32 的算法关键路径参考；不包含派发/完成观察差值。
- W1 的整组时间是 16 请求顺序执行，不等于 `group_prepare_max`；group/step wall 仍包含 Commit。

需要细看 Commit 时，在上述命令加 `--commit-detail`，并换一个输出目录。该开关对所有
case 同时开启；summary 额外输出 `compact_merge_*`、`owners_update_*`、`finalize_*`。
其中 rank/SoA 的 `finalize_us` 包含逆向表重建，所有分段都计入 `commit_us`，没有移出统计。
分段时钟读取本身有开销，先用默认关闭的结果比较总时延，再用开启的结果解释分布。
不要把不同请求/阶段的 p50、p95 或 max 直接相加。

W1 有收益后扩展到 C2/W32：

```bash
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite layout \
  --workers 32 --concurrency 2 --cpus "$(seq -s, 4 2 66)" --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_layout_c2_w32
```

当前推理可用的 MoE 掩盖窗口约 800μs，但此 replay 没有模拟 MoE，也不证明 Commit 已隐藏。
上线准入仍需确认：本轮数据消费不等 Commit、同 request/layer 下一轮前索引已就绪，以及
Commit 没有阻塞共享 worker/context 上其它关键路径 Prepare。不能仅凭单请求 Commit <800μs
判定成功。本轮不修改调度来隐藏 Commit，也不更改线上默认算法。

回归包含七种 classifier × 三种预取、随机 slot owners 下 40 轮一致性、空表/半空表逐轮
填满与反复淘汰、全 hit/全 miss/无 victim/非法输入、W1 与 C2/W32 replay；逐项核对
miss token、destination slot 和最终 owners，而不只检查 miss 数量。历史 mask 对照在 5.8 移除。

本地验证：31 项 Python 驱动测试及 ASan/UBSan 通过。Apple M4、未绑核、合成 BS32/四层
capture、W1、三次 trial、关闭 Commit 细分计时的结果如下（μs）：

| 方案 | Classify p50 | Allocate p50 | Prepare p50 | Commit p50 |
| --- | ---: | ---: | ---: | ---: |
| pairwise+marks | 14.291 | 0.292 | 14.625 | 13.167 |
| pairwise+none | 12.625 | 0.292 | 12.958 | 12.875 |
| rank+none | 12.583 | 0.292 | 12.917 | 11.042 |
| rank+marks | 13.750 | 0.292 | 14.083 | 11.083 |
| SoA+none | 12.625 | 0.292 | 12.958 | 14.667 |
| SoA+marks | 13.917 | 0.292 | 14.291 | 14.708 |
| 末尾 pairwise+marks | 14.209 | 0.292 | 14.542 | 12.875 |

相同 none 配置下本机 Classify 基本持平；rank 的 Commit 更低、SoA 的 Commit 更高。
不能把关闭预取的收益全部归因于布局，也不将本机合成输入结果外推为服务器真实 capture 收益。

服务器 `host_profile`（`f2392a2ae`）的 W1 结果：pairwise+none、rank+none、SoA+none 的
Classify p50 分别为 69.57、70.82、77.85μs，Prepare p50 为 70.92、72.38、79.39μs；
相同 none 配置下没有关键路径收益。rank/SoA 的 Commit p50 为 26.37/32.33μs，高于
pairwise 的 23.11μs。本轮 marks 基线首尾 Classify 为 71.78/71.77μs，整体漂移很小。
因此不提升 rank/SoA 为默认，也不能把关闭预取的收益归给新布局。

### 5.7 Classify 阶段拆分

通过 `--classify-detail` 在 CPU replay/A/B 中开启，默认关闭；不改变线上 Pool 参数、
算法或协议。不在 token 循环内读时钟，不增加热路径内存分配。四个连续阶段使用同一组
单调时钟边界，结束点与原 `classify_us` 相同：

| CSV 字段 | 计时范围 |
| --- | --- |
| `marks_clear_us` | 原 Classify 起点 → marks 清零、hit/miss 计数重置完成 |
| `merge01_us` | 上一边界 → Q0/Q1 的 MergePair 完成，含输入校验及中间 token 写入（旧版本也写 mask） |
| `merge23_us` | 上一边界 → Q2/Q3 的 MergePair 完成 |
| `resident_match_us` | 上一边界 → 最终归并、resident 匹配、hit 标记/miss 输出及返回检查完成 |
| `merge_pairs_us` | 同一请求的 merge01 + merge23，仅为派生汇总，不是额外阶段 |
| `classify_parts_us` | 同一请求四个阶段的总和 |
| `classify_residual_us` | 同一请求 classify - parts，启用后应为 0 |

阶段覆盖调用边界和打点本身的开销，不是只计算循环中的指令。pairwise 启用时新增三次时钟读取；
关闭时没有额外阶段时钟读取。Prepare 仍包含 Classify/Allocate，总时间没有扣除打点成本。
baseline/unrolled 没有两个 MergePair，两个 merge 字段为 0，清零后的完整算法计入 match。
只有 `classify_detail=1` 的记录才能解释阶段数值；关闭时新增字段均为 0，不能当作零成本。

先做不带额外打点的对照，再开启细分，保持真实 capture、形状、绑核和 trial 相同：

```bash
bash test/build_remote_du_replay.sh
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite finalists \
  --workers 1 --concurrency 1 --worker-cpu 4 --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_phases_off
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite finalists --classify-detail \
  --workers 1 --concurrency 1 --worker-cpu 4 --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_phases_on
```

`summary.csv` 与末尾终端汇总包含四阶段及派生字段的 p50/p95/max。另有
`marks_clear_share_pct`、`merge_pairs_share_pct`、`resident_match_share_pct`，按同一批测量
样本的阶段时间总和 / Classify 时间总和计算，三者合计约 100%；不是拿各阶段 p50 相除。
先检查原始请求的 residual，再看耗时占比。不要把 merge_pairs 与 merge01/merge23 重复相加，
也不要把来自不同请求的分段 p95/max 相加。warmup 仍在原有位置过滤，连续状态不因打点重置。

上述 finalists 保留 baseline+none、pairwise+none、pairwise+marks 和重复 baseline。
若要比较全部布局，把两条命令的 suite 都换成 layout；`--classify-detail` 也支持 registers。
需要 Commit 拆分时可同时加 `--commit-detail`，但建议先单独分析 Classify，减少观测扰动。
这仍是 CPU 重放，不包含 URMA 数据传输、NPU 等待或 MoE 掩盖，不会据此宣称满足 800μs 窗口。

本地回归：32 项测试与 ASan/UBSan 通过。核心测试在七种算法、三种预取的 40 轮随机状态
之间交替开启/关闭打点，验证输出不变；W1/C2W32 CSV 验证逐请求分段总和严格对应总时间。
clock 分辨率可能使极短阶段为 0，不以“每一段必须大于 0”作为正确性条件。

本地 Apple M4、合成 BS32/四层、W1、三次 trial：pairwise+none 关闭/开启细分的
Classify p50 均为 12.667μs；开启后的 merge_pairs 时间占比为 46.710%，match 为 52.158%。
pairwise+marks 关闭/开启为 14.083/14.167μs。该结果只说明本机本轮观测扰动较小，不能代替
服务器上的开关对照，也不能据此推断服务器 70μs 的阶段分布。

### 5.8 移除未消费的 query mask

当前 Pool 的 gather/回包只消费 `missCount()`、`misses()[i].token/slot`；此前面向未来 SFA
预留的 query mask 不在该链路消费。按当前接口约定，直接删除 `sorted_du::State::missMasks()`、
32KiB 的 miss mask 数组，以及 pairwise 8KiB 的中间 query mask 数组与生成/合并操作。
七种 classifier 都使用精简后的接口，不增加一个维持旧 mask 输出的模式。

必须区分：

- query mask 表示 token 属于哪路 query，本轮删除。
- `marks_` 表示 slot/resident 的 hit 保护及 victim 预留，仍参与正确分配，保留。
- baseline 的局部 `advanceMask` 只决定推进哪几个 head，不保存、不对外输出，保留。

因此每个 State 减少 32KiB 数组容量，pairwise 家族共减少 40KiB；这不是每轮等量的实际
写流量。TopK、网络包、miss token/slot、owners 与 Commit 语义不变；旧本机 CPU DU 扩展和
SFA 算子本轮不改。对应回归删除 mask 断言，仍逐轮比较 miss token/slot 和最终 owners。

本轮只去掉 mask，`Advance` 的顺序/范围检查和归并边界不变。使用 5.7 的相同命令及新的
输出目录，比较去掉 mask 前后的 `merge_pairs_us`、`resident_match_us` 和总 Prepare。
比对时记录提交版本；不把后续取消校验的收益混进本轮。

32 项回归、独立 `test_sorted_du.cpp` 功能测试和 ASan/UBSan 通过。使用删 mask 前产生的
合成 capture 再重放，验证 install records 与最终 owners 一致。本地 M4、W1、三次 trial、
pairwise+none、开启 classify-detail：旧二进制/新二进制/重复旧二进制的 Classify p50 为
12.625/13.042/12.542μs。本轮本地未显示时延收益，删除理由首先是移除不需要的接口和
数据维护；服务器收益仍需真实 capture 验证，不能从数组容量下降推导性能提高。

服务器后续上传的 W1、detail-on 数据：pairwise none 的 MergePair p50 从 27.19 降至
26.48μs，Classify 从 71.66 降至 70.60μs；marks 对应 27.29→26.24、72.57→71.15μs。
中位数改善约 1.5–2%，阶段占比仍约 merge 38%、match 62%。本次 baseline/Commit 的
p95 也普遍变大，不能将跨运行的尾延迟变化单独归因于删除 mask。

### 5.9 可信输入校验开关 A/B（仅离线重放）

新增 `--suite validation`，按顺序运行：

| case | 每 token 顺序/范围检查 | 预取 |
| --- | --- | --- |
| pairwise_none | 保留 | none |
| pairwise_unchecked_none | 编译期移除 | none |
| pairwise_marks | 保留 | marks |
| pairwise_unchecked_marks | 编译期移除 | marks |
| pairwise_repeat | 保留，重复首项 | none |

`pairwise_unchecked` 与 `pairwise` 共用归并循环，只通过模板参数关闭首元素范围检查和
`Advance` 中的严格递增/范围检查。数组结束边界、generation/pending、slot 分配、
residency 匹配、Commit、计时边界均不变；不引入 SoA、head 缓存、批量尾拷贝或新预取。
线上 Pool 默认算法及命令行不变，不将 unchecked 接到实时请求入口。

前提是每路固定 2048、严格递增、token 在合法区间（不接受 padding），TopK 完整发布且
读取期间不复用。replay 在启动被测 Session 前使用带检查的基线验证完整 capture；
包括未选中的请求。所有测量 trial 复用只读 TopK，仍核对 miss token/slot 与最终 owners。
因此测量的是可信输入条件下的热路径差异，不是免除输入校验的端到端收益。

先跑 W1，不需要编译 hcomm、Torch 扩展或 NPU 算子：

```bash
bash test/build_remote_du_replay.sh
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite validation --classify-detail \
  --workers 1 --concurrency 1 --worker-cpu 4 --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_validation_w1
```

优先比较同预取下的 `merge_pairs_p50/p95_us`、`classify_p50/p95_us`、`prepare_p50_us`，
再检查 `pairwise_repeat` 和 group/step 的尾延迟。summary 的 `paired_*` 统一相对第一项
`pairwise_none`；marks 的校验开关收益须比较 marks 两行，不要混入预取差异。
结果写入 `classify_validation_w1/summary.csv`，终端先打印命令和结果，最后汇总性能。
去掉 `--classify-detail` 并更换输出目录可复核计时扰动；C2/W32 沿用原来的
`--workers 32 --concurrency 2 --cpus ...`，不要同时保留 `--worker-cpu`。

需要采样 unchecked 时，原 perf 脚本可直接复用：

```bash
CLASSIFY_ALGORITHM=pairwise_unchecked CLASSIFY_PREFETCH=none \
CLASSIFY_PERF_DIR=classify_perf_unchecked bash test/profile_remote_du_perf.sh
```

反汇编按 `ClassifyPairwise` 的模板参数定位；前三个布尔值表示 Rank、SoA、Checked，
5.10 又追加 MergeSentinel、ResidentSentinel。普通 checked 为
`<None,false,false,true,false,false>`，unchecked 为 `<None,false,false,false,false,false>`。
不要用 Rank/SoA 为 true 的片段代替普通 pairwise。

本地验证：14 项 replay 回归（含 W1/C1、W32/C2 新矩阵及非法 capture 拒绝）、3 项 perf
脚本回归、独立 sorted DU 测试和并发测试 ASan/UBSan 均通过。合成输入覆盖多轮随机
TopK、全 hit、全 miss、空 owners、free 耗尽与 NoVictim，逐轮核对 miss 路由及 owners。
本地测试不作为服务器性能结论。后续服务器真实 capture 结果如下（单位 μs）：

| 配置 | MergePair p50：checked→unchecked | Classify p50：checked→unchecked | match p50：checked→unchecked |
| --- | --- | --- | --- |
| W1/C1 none | 25.94→20.54 | 69.17→65.31 | 42.65→44.30 |
| W1/C1 marks | 25.87→20.72 | 70.54→65.83 | 44.03→44.64 |
| W32/C2 none | 27.31→22.18 | 70.06→67.28 | 42.51→44.84 |
| W32/C2 marks | 27.21→21.52 | 71.38→66.49 | 43.86→44.69 |

W32/C2 none 重复基线 Classify 70.16μs、step 446.72μs，与首项 70.06/446.77 接近。
unchecked none/marks 的 step p50 为 438.83/429.58μs，同预取下分别改善约 1.8%/4.7%。
这些是 CPU 离线整步重放，不是 NPU 端到端收益。marks 的 classify max 仍有 107.58μs
离群值，不能声称所有尾延迟改善。匹配阶段源码未改但略变慢，编译布局/寄存器分配等
影响尚未证实；不能用 MergePair 的 p50 差值直接推算 Classify 总收益。

### 5.10 最终归并与 residency 边界哨兵 A/B

这里去掉的是**逐元素结束边界判断**，不是取消 hit/miss 语义。有效 token 的比较、
hit 相等判断、slot 保护、NoVictim、generation/pending 和完整 capture 校验均保留。
线上 Pool 默认及 LI/SFA 不改。`--suite sentinel` 对 none、marks 分别运行：

| algorithm | 最终两路归并 | residency 扫描/命中判断 |
| --- | --- | --- |
| pairwise_unchecked | 原有 i/na、j/nb 边界 | 原有 residentCount 边界 |
| pairwise_merge_sentinel | 两条临时结果尾部各加 INT32_MAX | 不变 |
| pairwise_sentinel | 同上 | residents 尾部加 INT32_MAX |

末尾重复 `pairwise_unchecked_none`，case 名为 `pairwise_unchecked_repeat`。先比较第一、
二项定位最终归并收益，再比较第二、三项观察 residency 边界变化；不要混用 none/marks。
summary 中 `paired_*` 仍统一相对第一项 `pairwise_unchecked_none`。

两次 MergePair 保持上一版 unchecked 循环。两个新候选只在自己的 CPU scratch 为每对
4096 个元素增加一个真实分配的哨兵位置（合计多 8B），不会写原始 TopK。最终归并直接读
`a[i]`、`b[j]`，取最小值；遇到 INT32_MAX 则退出，不再每轮比较 i/na、j/nb。哨兵不会
被送入 hit/miss 判定或写入 miss 输出。两次哨兵写入计入 `resident_match_us`，没有藏到
计时之外；它们也可能影响 scratch 对齐，性能需由 A/B 判定。

完整哨兵候选的 `residents`、`next` 各多一个 Entry（合计多 16B），构造时初始化；每次
Commit 交换后，在新的 `residentCount` 处重写 `{INT32_MAX,-1}`，计入 finalize/总 Commit。
逻辑 slot 数、owners 长度和 free/victim 范围不变。这样空表、满表、最后一个 resident
命中后以及扫描到表尾都可合法读取哨兵，不必再检查 `resident < residentCount`。
预取地址的范围保护仍保留，不能把 `residents[r+distance].slot` 读到分配范围以外。
有效输入必须满足 5.9 契约且 token < INT32_MAX。

```bash
bash test/build_remote_du_replay.sh
python3 test/run_remote_du_classify_ab.py \
  --capture test/urma_mock_pool/du_real.bin --suite sentinel --classify-detail \
  --workers 1 --concurrency 1 --worker-cpu 4 --main-cpu 2 \
  --requests 32 --layers 4 --warmup-steps 1 --trials 3 \
  --output classify_sentinel_w1
```

结果为 `classify_sentinel_w1/summary.csv`。重点看 `resident_match_p50/p95_us`、
`classify_p50/p95_us`、`prepare_p50_us` 和 `commit_p50/p95_us`；需要拆解哨兵维护开销可
给整套矩阵统一加 `--commit-detail`。C2/W32 用相同 capture、原绑核列表，把并行参数改为
`--workers 32 --concurrency 2 --cpus ...`，移除 `--worker-cpu` 并更换输出目录。
命令先打印、末尾汇总性能的格式不变。采样使用
`CLASSIFY_ALGORITHM=pairwise_sentinel CLASSIFY_PREFETCH=none` 调用原 perf 脚本。

反汇编模板末尾三个布尔值 `Checked,MergeSentinel,ResidentSentinel` 分别为：
unchecked `false,false,false`，merge_sentinel `false,true,false`，sentinel `false,true,true`。
此组只用于对比，不根据“分支更少”推断服务器一定更快。

本地验证通过：15 项 replay 回归、3 项 perf 脚本回归、独立 sorted DU 测试及并发测试
ASan/UBSan。新候选覆盖 W1/C1、W32/C2 连续状态重放，并逐轮核对 miss 路由和最终 owners；
额外覆盖空/满 residency、最大 4096+4096 归并、任一路先耗尽、INT32_MAX-1、跨轮结果
长度收缩和 Commit 交换后的哨兵维护。损坏 capture 在所有可信输入候选进入测量前拒绝。
服务器真实时延待新一轮采集。

服务器 `4a47b527e` 的 sentinel 同轮结果（Classify p50，μs）：

| 算法/预取 | W1/C1 | W32/C2 |
| --- | --- | --- |
| unchecked/none | 65.25 | 66.38 |
| merge_sentinel/none | 66.83 | 68.76 |
| sentinel/none | 65.97 | 68.02 |
| unchecked/marks | 65.64 | 67.19 |
| merge_sentinel/marks | 68.64 | 70.15 |
| sentinel/marks | 64.97 | 66.99 |
| unchecked/none 重复 | 65.32 | 66.43 |

重复基线稳定；仅归并哨兵回退，完整哨兵没有明确整体收益。完整哨兵 none 的 match
变快，但第一对 MergePair 在 W1/W32 都变慢，编译布局/寄存器等影响尚未确定，不能归因
为 Commit（其 p50 仍约 23μs）。线上采用旧 unchecked/none，不引入这两个哨兵候选。

### 5.11 接入线上 LISSend Pool DU

范围只含 `urma_mock_pool` 中新 LISSend Remote DU handler。其配置在 `ParseOptions`
结束时调用 `ConfigurePoolClassifier`，随后原 Session/worker/Prepare/Commit 通路使用
同一份 `sorted_du::State`；不是复制一份离线算法。旧本机 CPU DU 扩展、AICPU benchmark、
TopK echo、LI/LISSend、Consume/SFA、URMA 包与地址/完成语义均不改。

| Pool 启动方式 | 实际 classifier | 逐 token 校验 | Commit |
| --- | --- | --- | --- |
| 不加算法开关 | pairwise_unchecked / none | 信任 LIS 契约 | 原逐项版本 |
| `--du-classify-algorithm pairwise_unchecked` | 同默认 | 同上 | 同上 |
| `--du-classify-algorithm pairwise` | pairwise / none | 开启 | 同上 |
| `--du-classify-algorithm baseline` | 原四路 baseline / none | 开启 | 同上 |
| 单独 `--du-optimized` | baseline / none | 开启 | 旧 optimized 实验 |

`--du-optimized` 与显式非 baseline 算法互斥，解析参数时直接报错；不受参数先后顺序影响。
新默认无 sentinel/rank/SoA/软件预取。预取 none 固定，不顺带修改线程数、绑核或 pipeline。
每个 request/layer 在初始化时分配 32KiB pair scratch（BS32、4 层合计 4MiB），热路径
无动态分配；不增加网络流量，新增工作集对更多层的影响仍需线上测量。
独立 replay 仍默认 baseline，其 `--classify-algorithm` 显式选择行为不变。

实时输入不再像离线 capture 那样事先全量校验；而是信任现有 LIS 输出协议：每路固定
2048、严格递增、`0<=token<C`，无负数、重复或 INT32_MAX padding。LIS 先完成 TopK 写出，
再按原 body→commit 发布；Pool 在观察到本轮 generation 后读取，命令槽到完成消费才复用。
描述符长度、版本、请求身份、APPLIED/generation、pending 和 slot 资源检查不删，也不新增
隐藏的逐 token 校验遍历。初始 owners 仍按原逻辑校验并建立有序 residency。
未知/修改过的 TopK 生产者先用 checked 路径验证；unchecked 不承诺安全拒绝任意损坏输入。
`--no-topk-validate` 是旧 echo 内容验证开关，不控制 Remote DU 的检查策略。

部署只需服务器重编 Pool（本地开发机没有 UMDK/NPU，不能验证真实传输）：

```bash
PROFILE=1 bash test/urma_mock_pool/build.sh
```

先结束客户端、drain 并退出旧 Pool，再用原启动命令重启。不新增必选参数，继续使用
当前 `--du-concurrency 2 --du-workers 32`、原绑核列表和 `--pipeline-mib 0`；若原命令带
`--du-optimized`，需要去掉才能使用新默认。启动建链后确认：

```text
REMOTE_DU_CONFIG ... optimized=0 ... classify_algorithm=pairwise_unchecked classify_prefetch=none topk_validation=trusted_lis
```

对照时只向原命令追加 `--du-classify-algorithm pairwise` 或 `baseline`，重启 Pool 后保持
客户端 workload、warmup/iterations、绑核与 concurrency 不变。先跑原来的多层、多步正确性
测试，再用 msprof 比较 Consume wait、整链延迟，以及 Pool 的 classify/prepare/reply/service。
`--du-commit-detail` 仍可用，但对比双方应一致。此合入只表示默认配置已接入，不能把
CPU capture 测得的收益当作线上 URMA/GraphEx 准入已通过。

本轮不增加 FX 参数或传递新地址：TopK 仍由 NPU AIV/URMA 写入原命令槽，Pool worker 只读；
CPU scratch/residency 为 worker 私有，reply/completion 的写入、CQE 和复用周期保持不变。
因此不需重编 OPP、Torch extension 或 hcomm；服务器仍沿用原来的 FX/地址日志及多轮
正确性检查，确认连接、slot 与流依赖没有被部署混装改变。

本地验证：15 项 replay 回归、3 项 perf 脚本回归、独立 sorted DU 测试、并发测试
ASan/UBSan。配置测试覆盖新默认、显式 checked/baseline、旧 optimized 默认及冲突拒绝。
Session/Pump 仿真使用与线上相同的配置入口，在 1/16/32 worker、0/0.5MiB 分块、多层
多轮和乱序完成场景下，对照带检查的 reference State 核对 miss token/slot、KV payload
以及最终 owners。真实 Pool 二进制构建与 NPU/URMA 性能验证需在服务器完成。

## 6. Pool 双组与 0.5MiB 流水

去掉 capture，保持相同输入，依次测试：

| 对照 | 参数 |
| --- | --- |
| 串行 | `--du-concurrency 1 --du-workers 16 --pipeline-mib 0` |
| 双组 | `--du-concurrency 2 --du-workers 32 --pipeline-mib 0` |
| 双组与分块 | `--du-concurrency 2 --du-workers 32 --pipeline-mib 0.5` |

双组模式对应 `--gather-threads 32 --gather-cpus "$DU_CPUS32"`，poll 始终一个独立核。
先 eager 验证，再 GraphEx、多步环绕和重连；关闭链内 `--check-lis-slots` 后用 msprof
比较 LISSend、Consume、SFA 和整条链。Pool 日志仍逐命令输出，服务时间不包含其自身
printf/落盘；日志可能干扰另一在途组，极限性能测试需要同时观察这种影响。

两组 reply 各占一个独立预注册完整区间。每组在完整 reply 中依次写不重叠的 chunk：
URMA 读取上一块时，worker gather 下一块；这里不是旧 benchmark 的两半循环 scratch，
不需要在同一命令内复用源区。每 token 保持 656B；0.5MiB=524288B，每块最多 799 token，
1600 miss 实际为 799+799+2，统计 `payload_chunks=3`，不增加 payload 字节。

当前统一发送顺序为 payload chunk(s)/CQE → metadata/CQE → completion/CQE。
每次 WRITE 都保留 SIGNALED，但不阻塞另一个命令和正在进行的 gather；本轮不同时压缩
CQE 策略。只有本组所有数据完成才能发 completion；其后 CPU 索引提交不阻塞另一组。
`--pipeline-mib 0` 使用一个完整 payload chunk，与旧 handler 的 metadata-first 顺序
不同，因此与旧版本比较时应标注 `profile_version=3`；客户端只在 completion 后读取。

同 request/layer 同时最多一个在途上下文，按真实 request_handle 判定，不按 group
推断独占。新命令若先于 CPU Commit 完成到达会留在接收槽等待；APPLIED 校验依旧有效。
本机 CPU acquire/release 只负责 job 发布；不新增对 NPU 地址的 CPU 写入。

停止/重连时先停止新提交并 drain 已下发的 WRITE，再释放 Host 注册源区。如果 5 秒内
无法确认在途 DMA 结束，Pool 终止进程，不继续重连复用可能仍被设备读取的地址。

`reply_us` 从命令启动到 completion CQE，`pool_service_us` 再包含 CPU Commit；两个
命令区间可以重叠，不能相加估计 step 延迟。现有字段不含发现命令之前的排队时间。

#  性能测试方法

本文只规定压测参数、调节顺序、验收口径和 case，不依赖任何启动脚本。更换启动脚本后仍可直接复用本文，实际启动参数单独记录。

稳态 case 的正式请求数设置为 `N=10*C`。短测 case 的正式请求数设置为 `N=4*C`。每个 case 先预热，再开始正式窗口。

文本性能测试时，两台 D 节点均添加 `--language-model-only`，并将 `finegrained_tp_config` 中的 `lmhead_tensor_parallel_size` 和 `embedding_tensor_parallel_size` 均设为 4。

## 一、完整 PD 正式验收

P、D 服务全部在线。PD 端到端 case 由 Coordinator Motor 统一接入，正式请求发到 Motor 的 19080 端口，经真实 P→KV 传输→D 链路完成。不能直接向 P 或 D 发 PD 端到端请求，不能在 D 本地预热，不能用 virtual prefill 替代真实 KV 传输。

### 1. 纯 P

本轮只向 P 发压，D 保持在线。

1. C 从 16 开始，RR 从 0 开始。
2. 并发按 16、32、48、64、80、96 递增，直到显存报错或输入 TPS 连续两档增幅低于约 5%。
3. 记录最后有效档的 `C_sat` 和实际 `RR_actual`。
4. 固定 `C=C_sat`，以 `RR_actual` 为起点递减 RR。
5. 使用二分法调整 RR。验收上限为该 case 的 TTFT 目标加 100ms，例如目标 1000ms 时允许到 1100ms。
6. 取不超过该上限、无失败且 TPS 稳定的最高 RR，记为 `RR_P_final`。

P case：

| Case | 输入 | 前缀 | 输出 | TTFT目标 |
|---|---:|---|---:|---:|
| P-4K | 4096 | 冷 | 1 | ≤1000 ms |
| P-16K | 16384 | 冷 | 1 | ≤4000 ms |
| P-64K | 65536 | 冷 | 1 | ≤10000 ms |
| P-128K | 131072 | 冷 | 1 | ≤20000 ms |
| P-64K-warm90 | 65536 | 90% 共享前缀 | 1 | ≤6000 ms |
| P-128K-warm90 | 131072 | 90% 共享前缀 | 1 | ≤10000 ms |

warm90 使用相同的共享前缀和相同的 `cache_salt`。cold 使用新的 salt。`cache_salt` 只用于前缀缓存命名空间，不是输入 token。

### 2. 纯 D

纯 D 也保持完整 P、D 和 Motor 在线。正式请求仍经 Motor 由 P 提供 KV，D 不使用本地前缀缓存。纯 D 性能测量在 D 的 `--speculative-config` 中设置 `rejection_sample_method="synthetic"` 和 `synthetic_acceptance_length=4.67`，固定 7 个草稿和合成采信长度 `4.67`。业务验证、PD 端到端和 Profiling 保持默认标准拒绝采样。

D 的并发必须先按实际 KV 容量计算，不能从 16 并发盲扫。

```text
blocks_per_request = ceil((input_tokens + output_tokens) / block_size)
C_i = floor(rank_i_available_blocks / blocks_per_request)
C_kv_bound = sum(C_i)
C_start = min(C_kv_bound, scheduler_bound)
```

其中：

- `rank_i_available_blocks` 从本轮每个 D rank 的运行时指标读取。
- `block_size` 使用服务实际值。
- `scheduler_bound` 使用服务实际调度上限。
- `C_start` 不能超过 `C_kv_bound`。

测试步骤：

1. C 设置为 `C_start`，RR 固定为 0。
2. 请求均匀分到 8 个 D rank，不能让单个 rank 超过自己的 `C_i`。
3. 使用稳定窗口取 TPOT、ITL、输出 TPS、实际并发、失败和抢占。
4. 没有 OOM、失败和抢占并且容量打满时，直接记录结果。
5. 如果 `C_start` 下的 TPOT 不超过目标加 1ms，直接验收，不再降低并发。
6. 如果 TPOT 超过目标加 1ms，用二分法降低 C。每次重新执行稳态 `10*C` 或短测 `4*C` 条请求，并保持 8 个 rank 的分配不超过各自的 `C_i`。
7. 任何情况下都不能超过 `C_kv_bound`。

D case：

| Case | 输入 | 输出 | TPOT 目标 |
|---|---:|---:|---:|
| D-4K-20 | 4096 | 2048 | 20 ms |
| D-4K-50 | 4096 | 2048 | 50 ms |
| D-16K-20 | 16384 | 1024 | 20 ms |
| D-16K-50 | 16384 | 1024 | 50 ms |
| D-64K-20 | 65536 | 1024 | 20 ms |
| D-64K-50 | 65536 | 1024 | 50 ms |
| D-128K-30 | 131072 | 1024 | 30 ms |
| D-128K-50 | 131072 | 1024 | 50 ms |

### 3. PD 端到端

| Case | 输入 | 输出 | TTFT 目标 | TPOT 目标 |
|---|---:|---:|---:|---:|
| PD-16K | 16384 冷输入 | 1024 | ≤4 s | ≤20 ms |
| PD-128K | 131072，90% 共享前缀 | 1024 | ≤10 s | ≤20 ms |

PD-128K 按输入 token 数设置 90% 共享前缀。每个请求的前 `floor(131072 × 0.9) = 117964` 个 token 完全相同，后 13108 个 token 随请求变化。预热和正式请求都经 Motor 发送，使用同一前缀和同一 `cache_salt`，由 P 端复用前缀缓存。90% 指输入构造比例，实际缓存命中率单独记录。PD-16K 保持冷输入。

测试步骤：

1. PD-128K 使用 P-128K-warm90 的 `RR_P_final` 和 `C_P_sat`，PD-16K 使用 P-16K 的对应值。
2. C 使用 `min(C_P_sat, C_D_start)`，不能超过 `C_kv_bound`。
3. 稳态 N 设置为 `10*C`，短测 N 设置为 `4*C`。
4. 固定 RR，逐步降低 C，直到 TTFT 和 TPOT 同时满足。

逐 rank 核对 P 请求数、P 命中、D 本地命中为 0、D 外部 KV、失败、抢占和输出。

## 二、不启动完整 PD 的隔离诊断

该方法只用于单侧启动、算子、显存和图捕获检查，不能作为端到端、KV 传输或性能达标结论。禁止用隔离诊断替代正式纯 P、纯 D 或 PD 测试。

### 非完整纯 P

可只启动 P 检查服务和算子路径。不得把该结果记为正式纯 P 验收结果。

### 非完整纯 D

只允许检查 D 的启动、算子和图捕获状态，不发送正式压测请求，不在 D 本地预热，不使用 virtual prefill 建立性能结论。纯 D 性能必须回到完整 P、D、Motor 和真实 P→KV→D 链路。

## 三、结果记录

每个 case 保存：

- 输入长度、输出长度
- C、`C_kv_bound`、RR、实际 RR、N
- 成功数、失败数、抢占数
- TTFT、TPOT、ITL
- 输入 TPS、输出 TPS、单卡 TPS
- P 命中、D 外部 KV、D 本地命中
- 是否完整 PD

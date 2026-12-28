# Qwen4 GDN replay for standard decode

## Description

**Replay is experimental and disabled by default.** Greedy decoding with replay
can produce different tokens from native decoding on Qwen4 with TP=4.

- **Function** — [`replay_decode`](../gdn/replay.py) processes one token per live Gated DeltaNet (GDN) slot in [Qwen4 attention](../../../attention/gdn.py).
- **Formula** — For each value head, let `S` be the logical state before the step. Compute `D = exp(g) * S`, `r = beta * (v - D @ k)`, `S_new = D + outer(r, k)` and `out = (S_new @ q) / sqrt(128)`.
- **Algorithm flow** — Triton projects the checkpoint onto K and Q in 32-row tiles and adds recorded updates weighted by subsequent decays. It stores the residual between writebacks and writes the full state every `L` steps. After all tiles finish, a second launch advances the cursor and records K and the log decay on steps without a writeback.
- **Supported modes** — Standard decode in eager mode or with NPU graph replay. Ascend 310P is unsupported. Ascend C is unavailable on Ascend 950. Validate accuracy and performance on each target device.

### Enable and disable

For BF16 Qwen4 with tensor parallelism, merge `"gdn_replay_length": 16` into
`--additional-config` and use `--no-enable-prefix-caching`. To restore native
decoding, remove all three replay options or set `gdn_replay_length` to `0`
and `gdn_replay_compact_k` to `false`. Supported positive lengths are 4, 8, 16 and 32.
Select Ascend C (default) or Triton with `gdn_replay_backend` set to `ascendc` or `triton`.
Use a local cache and set PP, PCP and DCP to 1. Leave speculative decoding,
`--use-replayssm`, stochastic rounding and KV transfer disabled.

## Parameters

For `replay_decode`, `T` counts token rows, `P` counts pages, `HK` and `HV` count
local key and value heads, and `L` is the writeback interval.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k` | Input | Normalized queries and keys, or raw BF16 inputs | BF16 or FP32 | `[T, HK, 128]` |
| `v` | Input | Values | BF16 | `[T, HV, 128]` |
| `state` | Input/Output | Value-major checkpoint updated in place on writeback | BF16 or FP32 | `[P, HV, 128, 128]` |
| `g` | Input | Natural log of decay (FP32) or raw gate (BF16) | FP32 or BF16 | `[T, HV]` |
| `beta` | Input | Sigmoid rate in `[0, 1]` or raw gate (BF16) | BF16 or FP32 | `[T, HV]` |
| `ssm_state_indices` | Input | One page ID per token | INT32 or INT64 | `[T]` |
| `history` | Input/Output | Cursor, log decays and records updated in place | FP32 | `[P, HV, 40 + 256 * L]` |
| `use_gate_in_kernel` | Attribute | Set to true for raw Q/K and gates. Defaults to false | bool | Scalar |
| `A_log`, `dt_bias` | Input | Required for raw gates | FP32 | Contiguous `[HV]` |
| Return value | Output | Scaled projection, zero for padding | BF16 | Contiguous `[T, HV, 128]` |

## Constraints

TP must divide the total key head count, and `HK` must divide `HV`. Each group
of `HV / HK` value heads shares one key head. Keep all tensors on the same NPU.
State and history pages may have padded page strides with contiguous contents.
Each live page ID must be unique and in `[1, P - 1]`. Non-positive IDs are padding.
Decode and prefill must own disjoint live pages. Native prefill replaces the
checkpoint and `reset_replay(history, indices)` clears the selected cursors,
including on recomputation. Prefix reuse and transfer of partially replayed
state are unsupported.

For raw inputs, keep heads contiguous within each Q/K row and use unit inner
stride for gates. Triton preparation uses power-of-two `HK` and `HV` ranges
and computes normalized Q/K, log decay and sigmoid rates in FP32. Head counts,
grouping, strides, tile size and `L` specialize the Triton kernels. Warm up
the intended layouts before graph capture.

For eight local value heads, the Ascend C path accepts packed BF16 Q/K/V
and BF16 gate rows with unit inner stride and contiguous FP32 A_log and dt_bias.
It fuses FP32 Q/K normalization, softplus decay and sigmoid into the replay kernel.
Other supported raw layouts use the separate Triton preparation step.

The extra FP32 page stores a 40-float header and L records of 256 floats per value head.
At L=16 and eight local value heads this adds 132352 bytes per layer per page
before alignment. With eight local value heads, Ascend C supports experimental
`gdn_replay_compact_k=true` at L=4 or 16. It stores raw BF16 keys, FP32 inverse
norms and FP32 residuals. At L=16 this uses 99584 bytes per layer per page.
Check KV capacity before increasing the length.

## Origin and Differences

- **Origin** — The reference is the native `fla_npu.ops.ascendc.recurrent_gated_delta_rule` used by GDN attention.
- **Differences** — Replay defers checkpoint writes and changes floating-point evaluation order. Operator tolerances alone cannot establish greedy token equality.

In mixed batches Ascend C assigns prefill cursor resets to the last vector
cores first. On full waves with eight value heads and a multiple of 16
vector cores, alternate waves
swap adjacent requests to distribute periodic writebacks. Neither the flush
interval nor the arithmetic order within a head changes.

## Test Cases

The [single-card tests](../../../../tests/e2e/pull_request/one_card/test_gdn_replay.py)
compare successive steps with a PyTorch FP32 recurrence and packed raw inputs
with the native operator (`HK=4`, `HV=8`). The recurrence test uses
`atol=2e-4, rtol=5e-3` for outputs and `atol=2e-5, rtol=1e-4` for flushed
checkpoints. It requires exact zeros for padding. Separate tests cover NPU
graph replay and slot reuse. Run from the repository root on a compatible NPU.

```bash
python -m pytest -sv tests/e2e/pull_request/one_card/test_gdn_replay.py
```

## Example

Set `MODEL` to the Qwen4 model path to evaluate Triton with TP=4.

```bash
vllm serve "$MODEL" --tensor-parallel-size 4 --dtype bfloat16 --no-enable-prefix-caching \
    --additional-config '{"gdn_replay_length": 16, "gdn_replay_backend": "triton"}'
```

Compare greedy tokens against native decode before interpreting throughput.

## 中文使用说明

**Replay 为实验功能，默认关闭。Qwen4 TP4 下，Replay 的贪心解码可能产生与原生解码不同的 token。**

Qwen4 标准解码使用 BF16 激活，支持 TP。将 `"gdn_replay_length": 16` 合入
`--additional-config`，并指定 `--no-enable-prefix-caching`。移除三个 Replay 配置项，
或设为 `gdn_replay_length=0` 且 `gdn_replay_compact_k=false`，即可恢复原生递归。
可选长度为 4、8、16、32。保持投机解码（含 MTP）、`--use-replayssm`、
随机舍入、流水线并行、上下文并行和 KV 传输关闭。K 和 V 的每头维度均须为 128。

默认使用 Ascend C，设置 `"gdn_replay_backend": "triton"` 可切换对照实现。
原生 Prefill 写入检查点并重置对应槽位。Decode 按槽位记录 K、残差和对数衰减值，
每满 L 步写回完整状态。每页每层额外占用 `4 × 本地 V 头数 × (40 + 256 × L)`
字节，未计对齐。Ascend C 在本地 8 个 V 头、L=4 或 16 时可试用
`gdn_replay_compact_k=true`，保存原始 BF16 K、FP32 逆范数和 FP32 残差。
L=16 时每页每层占 99584 字节。需实测缓存容量、长序列精度和混部性能。

本地 V 头数为 8、Q/K/V 及门控输入为 BF16、门控行内连续且 A_log 和 dt_bias
为连续 FP32 时，Ascend C 在同一内核内完成 Q/K 归一化、衰减和 sigmoid。
支持打包 QKV 及带行跨度的门控。其他受支持的原始输入沿用 Triton 预处理。

混合批中 Ascend C 合并执行预填充页的游标清零。解码和预填充必须使用不同的有效页。
当本地 V 头数为 8 且向量核数是 16 的倍数时，在交替的完整轮次交换相邻请求的核分配，
分散周期写回负载。写回间隔和头内计算顺序保持不变。

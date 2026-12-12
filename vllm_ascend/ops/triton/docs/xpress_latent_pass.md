# xpress_latent_pass

## Description

- **Function**. One Jacobi iteration writes a latent vector for each draft slot. The production caller is the upstream Qwen3 XPress `XPressRefinerHead.jacobi_refine_greedy`, on both its top-C and full-vocabulary paths.
- **Formula**. Let `B = steps + 1` and `prev = cat(tok_am1[:, None], blk[:, :-1])`. Compute `x = xh + w1_weight[prev] @ wlat_t`. For each channel `c`, mix the active positions with `z[:, :, c] = x[:, :, c] @ mix_kjc[1:B, :B, c].T`. With `q` denoting conversion to the weight dtype, the output is `q(z + q(silu(q(z) @ wg_t) * (q(z) @ wu_t)) @ wd_t)`.
- **Algorithm**. Project and mix using all active inputs, including the anchor. Store the draft rows as an FP32 residual, compute SwiGLU, then apply the down projection and add the residual.
- **Validated modes**. Qwen3-8B-XPress-b16, BF16, eager and ACL graph replay on Atlas A3 (910_9382) and A5 (950PR_958b).

## Parameters

| Parameter | Direction | Meaning | Dtype | Layout |
| --- | --- | --- | --- | --- |
| `blk`, `tok_am1` | Input | Active token IDs [N,B] and predecessor of the anchor [N] | int64 | Contiguous |
| `xh` | Input | Cached hidden projection [N,B,R] | BF16 | Contiguous |
| `lat_out` | Output | Caller-provided draft latents [N,B-1,R] | BF16 | Contiguous |
| `w1_weight`, `wlat_t` | Input | Embedding [V,R] and transposed latent projection [R,R] | BF16 | Contiguous |
| `mix_kjc` | Input | Causal mixer with identity folded in [capacity,capacity,R] | BF16 | Contiguous checkpoint layout |
| `wg_t`, `wu_t`, `wd_t` | Input | Gate and up [R,H], down [H,R] | BF16 | Contiguous |
| `wgu_t` | Optional input | Upstream packed gate/up [R,2H], if supplied. Ascend reads the separate weights | BF16 or None | N/A |
| `do_mlp`, `kc`, `rc`, `ht`, `num_stages` | Optional attributes | Upstream execution and tuning arguments accepted for call compatibility. Ascend uses fixed tiles and always computes the MLP | bool or None for `do_mlp`, integers or upstream defaults for the others | N/A |

## Constraints

All tensors reside on the same NPU. For the validated checkpoint, V=151936, R=256, H=512 and capacity=16. Token IDs are in [0,V). The active width must satisfy 2 <= B <= capacity. Short blocks use the checkpoint's physical mixer row stride without repacking. The wrapper returns `None` and overwrites `lat_out`. N=0 returns without launching kernels.

## Origin and Differences

Adapted from upstream vLLM's `vllm.v1.worker.gpu.spec_decode.xpress.kernels.xpress_latent_pass`. The three launches bound on-chip storage on A3. Using the physical stride also handles short blocks on A5. Both devices use the same implementation. The active block width, mixer stride, rank, hidden width and tile dimensions are compile-time parameters. The request count changes the grid and the runtime integer `rows = N * (B - 1)` in both MLP kernels. Both MLP kernels mark `rows` as non-specializing so a single row or a batch divisible by 16 reuses the same compiled variant for a given kernel configuration. There is no operator-specific warmup registration.

## Tile sizes for Qwen3-8B-XPress-b16

The projection and mixer use 16 position lanes, a reduction tile of 256 and 32 output channels per program. The 256-element reduction spans the checkpoint's full latent rank. Limiting the output width to 32 bounds the on-chip storage for the mixer coefficients across pairs of positions. The wrapper rounds the active width up to a power of two with a minimum of 16 lanes. Widths of 4, 8 and 16 (3, 7 and 15 draft steps) therefore share one position tile, masking inactive lanes.

The SwiGLU and down projections share a tile of 64 draft rows, 128 reduction elements and 64 output channels. The mixer packs the draft rows contiguously, so these dense projections can use wider output tiles. SwiGLU traverses the 256 latent channels in two reduction tiles. The down projection traverses the 512 intermediate channels in four. At seven draft steps, batches of 4 and 32 requests supply 28 and 224 rows, respectively. These settings were validated on Ascend with this checkpoint.

## Performance and compilation

Qwen3-8B-XPress-b16 weights, BF16, latent rank 256 and MLP width 512. Latency is in microseconds per call. On each device, the Triton and NPU PyTorch implementations ran on the same inputs. After warmup, NPU events timed eight calls per graph replay. The table reports per-call medians from interleaved replay measurements.

| Requests | Draft steps | A3 Triton | A3 PyTorch | A5 Triton | A5 PyTorch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 31.30 | 160.59 | 14.96 | 42.72 |
| 2 | 7 | 29.20 | 169.87 | 14.64 | 46.05 |
| 2 | 15 | 30.53 | 187.64 | 17.72 | 55.40 |
| 8 | 3 | 39.58 | 184.13 | 20.14 | 54.15 |
| 8 | 7 | 36.27 | 203.09 | 20.75 | 63.67 |
| 8 | 15 | 42.22 | 252.32 | 27.09 | 73.76 |
| 32 | 3 | 65.08 | 250.59 | 47.44 | 75.15 |
| 32 | 7 | 73.00 | 295.94 | 50.30 | 89.53 |
| 32 | 15 | 84.42 | 292.13 | 69.03 | 113.64 |

Across these shapes, the three-kernel implementation reduced latency by 71.1-83.7% on A3 and 36.9-68.2% on A5 relative to the PyTorch sequence of embedding lookup, projections, position mixing and residual MLP.

The following synchronized wall-clock times use Qwen3-8B-XPress-b16 weights, BF16, seven draft steps and `topc=512` on one Atlas A3 (910_9382). Each cell is the median of three process medians, with 51 timed calls per process after warmup. Each graph sample replays one captured invocation.

| Requests | Latent eager (us) | Latent ACL graph (us) | Jacobi pass eager (us) | Jacobi pass ACL graph (us) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 261 | 95 | 355 | 116 |
| 32 | 262 | 152 | 364 | 228 |

Latent eager includes the three kernel launches and allocation of `mixed` and `product`. Graph replay uses the captured buffers. The Jacobi pass also includes candidate readout and the vocabulary ID update. Candidate selection and hidden projection are prepared once per head call and were outside the pass timer.

In a separate cold-cache A3 serving run at 15 steps and `topc=512`, the projection/mixer, SwiGLU and down/residual kernels each compiled once before service readiness. Compiler events and cache snapshots showed no additional variants of these kernels during two rounds of 4- and 32-request probes or a 512-prompt GSM8K run at concurrency 32. Serving replayed graphs with 1, 2, 4, 8, 16 and 32 request slots.

A cold-cache A3 eager serving run at one draft step exercised the single-row boundary. The three kernels each compiled once before readiness. Across 69 requests submitted in waves of 1, 3, 16, 32, 1 and 16, the refiner processed batches including 1, 3, 16 and 32 rows. The compiler listener recorded no further invocations for these kernels.

## Test Cases

The PyTorch reference explicitly evaluates the projection, per-channel mixer and residual SwiGLU in FP32 with the BF16 conversion points shown above. At least 99% of BF16 elements must satisfy `abs(error) <= 2^-6 * (1 + abs(reference))` and the maximum absolute error must be <= 1. Tests use real checkpoint dimensions, cover minimum, intermediate and full block widths, and change the input before graph replay.

From the repository root, on a single Ascend NPU:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_xpress_latent_pass.py
```

The upstream head also has a one-pass Top-C integration test. It checks candidate logits and the winning vocabulary IDs against an independent CPU PyTorch reference:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_xpress_topc.py
```

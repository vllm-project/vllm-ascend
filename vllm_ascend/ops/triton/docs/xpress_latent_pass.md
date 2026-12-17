# xpress_latent_pass

## Description

- **Function**. One Jacobi iteration writes a latent vector for each draft slot. The production caller is the upstream Qwen3 XPress `XPressRefinerHead.jacobi_refine_greedy`, on both its top-C and full-vocabulary paths.
- **Formula**. Let `B = steps + 1` and `prev = cat(tok_am1[:, None], blk[:, :-1])`. Compute `x = xh + w1_weight[prev] @ wlat_t`. For each channel `c`, mix the active positions with `z[:, :, c] = x[:, :, c] @ mix_kjc[1:B, :B, c].T`. With `q` denoting conversion to the weight dtype, the output is `q(z + q(silu(q(z) @ wg_t) * (q(z) @ wu_t)) @ wd_t)`.
- **Algorithm**. Project and mix using all active inputs, including the anchor. Store the draft rows as an FP32 residual, compute SwiGLU, then apply the down projection and add the residual.

## Parameters

| Parameter | Direction | Meaning | Dtype | Layout |
| --- | --- | --- | --- | --- |
| `blk` | Input | Active token IDs [N,B] | int64 | Contiguous |
| `tok_am1` | Input | Predecessor IDs [N], supplied by the speculator using the anchor IDs | int32 | Contiguous |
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

Adapted from upstream vLLM's `vllm.v1.worker.gpu.spec_decode.xpress.kernels.xpress_latent_pass`. The three launches bound on-chip storage on A3. The physical mixer stride preserves the checkpoint layout for short blocks. The active block width, mixer stride, rank, hidden width and tile dimensions are compile-time parameters. The request count changes the grid and the runtime integer `rows = N * (B - 1)` in both MLP kernels. Both MLP kernels mark `rows` as non-specializing so a single row or a batch divisible by 16 reuses the same compiled variant for a given kernel configuration. There is no operator-specific warmup registration.

## Tile sizes for Qwen3-8B-XPress-b16

The projection and mixer use 16 position lanes, a reduction tile of 256 and 32 output channels per program. The 256-element reduction spans the checkpoint's full latent rank. Limiting the output width to 32 bounds the on-chip storage for the mixer coefficients across pairs of positions. The wrapper rounds the active width up to a power of two with a minimum of 16 lanes. Widths of 4, 8 and 16 (3, 7 and 15 draft steps) therefore share one position tile, masking inactive lanes.

The SwiGLU and down projections share a tile of 64 draft rows, 128 reduction elements and 64 output channels. The mixer packs the draft rows contiguously, so these dense projections can use wider output tiles. SwiGLU traverses the 256 latent channels in two reduction tiles. The down projection traverses the 512 intermediate channels in four. At seven draft steps, batches of 4 and 32 requests supply 28 and 224 rows, respectively. These settings were validated on Ascend with this checkpoint.

## A3 measurements

- Hardware and models — Atlas A3 (Ascend910_9382), Qwen3-8B and Qwen3-8B-XPress-b16. All timings use BF16.
- Serving — FA3 (`flash_attention_v3.py`) for both the target and draft models. Isolated operator tests do not execute attention.
- Software — vLLM `ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71`, torch-npu 2.13.0.post1 and triton-ascend 3.6.0.post2.

### Accuracy

The synthetic tests use an NPU PyTorch reference that computes in FP32 with BF16 rounding at the points shown in the formula. A run passes if at least 99% of elements satisfy `abs(error) <= (1 + abs(reference)) / 64` and the maximum absolute error is at most 1. The percentages below count elements within tolerance.

The following synthetic cases use int64 block IDs and int32 predecessor IDs. We changed the input before each graph replay.

| Requests | Steps | Rows | Elements per run | Eager pass | Replay pass | Eager max abs. error | Replay max abs. error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 3 | 768 | 100% | 100% | 0 | 0 |
| 3 | 5 | 15 | 3,840 | 100% | 100% | 9.54e-7 | 7.45e-8 |
| 8 | 15 | 120 | 30,720 | 100% | 100% | 1.22e-4 | 1.22e-4 |

The 120-row case covers the second MLP tile, including its 56 valid rows and eight masked lanes. All six runs passed both accuracy thresholds.

With checkpoint weights and synthetic inputs, all nine shapes in the latency table also matched the CPU PyTorch reference within tolerance in eager mode and on changed-input replay. All elements met the tolerance across these 18 checks. The largest absolute error was 0.015625.

A separate one-pass integration test with two candidates per slot matched the CPU reference exactly for candidate logits and winning vocabulary IDs.

### Isolated operator latency

Each per-call latency is the median of 31 NPU event measurements after warmup, with eight calls per ACL graph replay and randomized implementation order. Both implementations received the same inputs on the same device. Latency change is `(Triton / PyTorch - 1) × 100%`. Negative values indicate faster Triton execution.

The reference uses NPU PyTorch embedding lookup, FP32 projections, per-channel mixing and residual SwiGLU with BF16 rounding. The mixer retains the checkpoint width of 16 in the Triton implementation.

| Requests | Steps | Triton (µs) | NPU PyTorch (µs) | Latency change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 30.80 | 158.90 | -80.6% |
| 2 | 7 | 32.02 | 170.87 | -81.3% |
| 2 | 15 | 32.34 | 183.62 | -82.4% |
| 8 | 3 | 39.78 | 177.54 | -77.6% |
| 8 | 7 | 35.93 | 201.15 | -82.1% |
| 8 | 15 | 40.89 | 251.34 | -83.7% |
| 32 | 3 | 67.89 | 253.39 | -73.2% |
| 32 | 7 | 76.45 | 283.75 | -73.1% |
| 32 | 15 | 85.01 | 276.63 | -69.3% |

Across these nine shapes, Triton latency was 69.3% to 83.7% lower than the PyTorch sequence.

### Top-C refinement latency

This benchmark times one Jacobi pass at seven steps and `topc=512`. It includes the latent computation, candidate scoring and token ID update. The hidden projection, candidate selection and candidate weight lookup are prepared in advance.

The table reports synchronized wall-clock time per call, including host overhead. Each graph replay executes one call. Each entry is the median of three process medians, with 51 measurements per process after ten warmups.

| Requests | Latent eager (µs) | Latent graph (µs) | Jacobi eager (µs) | Jacobi graph (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 195.76 | 103.57 | 299.12 | 127.68 |
| 32 | 228.56 | 169.87 | 330.81 | 213.69 |

### Cold-start compilation and graph replay

Separate cold-cache A3 servers ran 15 steps with `topc=0` and `topc=512`. The projection/mixer, SwiGLU and down/residual kernels each compiled once per server during profiling before graph capture. The compiler listener observed zero new variants during capture and serving. Each server replayed graphs with 1, 2, 4, 8, 16 and 32 request slots during two rounds of concurrency 1/4/8/16/32 and 512 GSM8K requests at concurrency 32. The [full-vocabulary reduction](fused_add_argmax_to_blk.md) was measured separately from the candidate-only path.

A separate one-step eager run with `topc=512` submitted 69 requests in waves of 1, 3, 16, 32, 1 and 16. Latent batches included 1, 3, 16 and 32 rows. Each of the three kernels compiled once before readiness with no additional compilations during requests.

## Test Cases

The nightly latent test checks eager execution for all three synthetic cases and changed-input replay for five steps. The measurements above extend replay to one and 15 steps.

From the repository root, on a single Ascend NPU:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_xpress_latent_pass.py
```

The upstream head also has a one-pass Top-C integration test. It checks candidate logits and the winning vocabulary IDs against an independent CPU PyTorch reference:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_xpress_topc.py
```

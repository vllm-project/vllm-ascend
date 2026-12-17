# fused_add_argmax_to_blk

## Description

- **Function**. The upstream Qwen3 XPress draft head calls this operator from `XPressRefinerHead.jacobi_refine_greedy` for full-vocabulary refinement (`topc=0`).
- **Formula**. For each row, compute `scores = (base + bias).to(base.dtype)`. Write the first index returned by `scores.argmax(-1)` into the corresponding draft slot. A NaN takes priority over any numeric score, including positive infinity.
- **Algorithm**. Each tile writes its winning score and absolute token ID into scratch. A second reduction selects a tile and writes the token to its request's block. Column zero retains the anchor.

## Parameters

| Parameter | Direction | Meaning | Dtype | Layout |
| --- | --- | --- | --- | --- |
| `base`, `bias` | Input | Base logits and corrections [rows,V] | Matching BF16, FP16 or FP32 | Contiguous vocabulary axis |
| `out_val` | Scratch output | Winning rounded score [rows,chunks] | FP32 | Contiguous tile axis |
| `out_idx` | Scratch output | Absolute vocabulary index for that score [rows,chunks] | int64 | Contiguous tile axis |
| `blk` | In/out | Token IDs [N,B]. Only columns 1 through B-1 are overwritten | int64 | Contiguous |
| `block_v` | Optional attribute | Vocabulary tile width, default 4096 | int | N/A |

## Constraints

All tensors reside on the same NPU. B includes the anchor, `rows = N*(B-1)`, V > 0, and `chunks = ceil(V/block_v)`. The caller supplies both scratch buffers. The tile width is a positive power of two. Production uses V=151936 and 38 tiles. Only valid vocabulary lanes participate in a tail tile. Zero rows return without launching kernels. The wrapper returns `None`.

## Origin and Differences

Adapted from upstream vLLM's `vllm.v1.worker.gpu.spec_decode.xpress.kernels.fused_add_argmax_to_blk`. Both stages use the same first-index reduction. FP32 addition followed by explicit rounding to the logit dtype preserves BF16 ties. Each tile finds its numeric maximum, then assigns priorities: NaN lanes get their lane index, numeric winners get the tile width plus their lane index, and other lanes get twice the tile width. The minimum priority gives the first NaN or first numeric winner. A gather writes the selected lane's rounded score to scratch, including the sign of zero. Padding is a trailing run of negative infinities and loses ties to a valid lane. The full-vocabulary sum is never materialized. Logit dtype, vocabulary tile width and the power-of-two reduction tile specialize the kernels. There is no operator-specific warmup registration.

## A3 measurements

- Hardware and models — Atlas A3 (Ascend910_9382), Qwen3-8B and Qwen3-8B-XPress-b16. All timings use BF16.
- Serving — FA3 (`flash_attention_v3.py`) for both the target and draft models. Isolated operator tests do not execute attention.
- Software — vLLM `ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71`, torch-npu 2.13.0.post1 and triton-ascend 3.6.0.post2.

### Accuracy

| Vocabulary | Dtype | Requests × steps | Final IDs per run | Scratch pairs per run | Eager | Changed-input replay |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 151936 | BF16 | 2 × 7 | 14 | 532 | Exact | Exact |
| 262161 | BF16 | 2 × 7 | 14 | 910 | Exact | Exact |
| 151936 | FP16 | 2 × 7 | 14 | 532 | Exact | Exact |
| 151936 | FP32 | 2 × 7 | 14 | 532 | Exact | Exact |
| 65 | BF16, strided | 1 × 4 | 4 | 12 | Exact | Not run |

In these tests, all draft IDs, absolute scratch indices and FP32 scratch values matched the CPU reference with zero tolerance and equal NaNs. All anchors were preserved. The strided test also checked guard columns and the sign of the winning zero.

For the nine BF16 shapes in the latency table, all 2,100 draft IDs across eager execution and changed-input replay matched CPU PyTorch. All anchors were preserved. These checks cover the final output. The cases above also validate the intermediate scratch tensors.

With the Qwen3-8B-XPress-b16 head weights and fixed synthetic inputs, we compared this reduction against NPU PyTorch inside the upstream greedy loop at 7 and 15 steps with 8 and 32 requests. All four cases matched exactly on the block IDs after each of six passes, final draft IDs and last-pass logits.

### Isolated operator latency

Each per-call latency is the median of 31 NPU event measurements after warmup, with eight calls per ACL graph replay and randomized implementation order. Both implementations received the same inputs on the same device. Latency change is `(Triton / PyTorch - 1) × 100%`. Negative values indicate faster Triton execution.

The PyTorch reference adds the two BF16 tensors, takes the row-wise argmax and writes the IDs to the draft slots. It does not produce per-tile scratch outputs. Both paths use 151,936 vocabulary entries.

| Requests | Steps | Triton (µs) | NPU PyTorch (µs) | Latency change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 17.82 | 34.47 | -48.3% |
| 2 | 7 | 31.52 | 38.71 | -18.6% |
| 2 | 15 | 51.00 | 44.92 | +13.5% |
| 8 | 3 | 40.65 | 39.71 | +2.4% |
| 8 | 7 | 81.79 | 66.90 | +22.3% |
| 8 | 15 | 156.02 | 100.54 | +55.2% |
| 32 | 3 | 128.45 | 81.20 | +58.2% |
| 32 | 7 | 280.71 | 187.82 | +49.5% |
| 32 | 15 | 662.37 | 585.97 | +13.0% |

Triton was slower in seven of nine shapes. At 32 requests and 15 steps, separate timings measured 647.87 µs for the vocabulary scan and 11.90 µs for the final reduction. The scan rounds scores, handles ties and NaNs, and writes both scratch tensors. The two stages were timed independently of the complete operator.

### Full-vocabulary serving performance

Each single-device FA3 server used `xpress_topc=0`, greedy drafts, six Jacobi passes, full decode graphs, temperature and seed zero, thinking off, EOS enabled and up to 2,048 output tokens. The baseline replaced only the two-stage reduction with NPU PyTorch add, argmax and ID writeback. The serving loop consumes only the IDs. Timing runs used no compiler probes.

All 12,288 measured requests completed. Each entry is the median of three 512-prompt GSM8K runs after a separate warmup. Throughput includes the full run. ITL is the mean interval between successive token-bearing streaming events, which can contain multiple tokens. TPOT averages each request's time from the first to last token-bearing event divided by its output count minus one. Mean acceptance length is one plus the number of accepted tokens divided by the number of drafts. Each pair is PyTorch / Triton. Positive throughput changes favor Triton.

| Steps | Concurrency | Output tokens/s | Throughput change | ITL (ms) | TPOT (ms) | Mean acceptance length |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 1775.38 / 1781.83 | +0.36% | 27.50 / 27.40 | 4.17 / 4.16 | 6.55 / 6.55 |
| 7 | 32 | 4028.80 / 4047.79 | +0.47% | 46.07 / 46.11 | 7.01 / 6.99 | 6.55 / 6.57 |
| 15 | 8 | 2232.41 / 2227.61 | -0.21% | 32.14 / 32.24 | 3.19 / 3.20 | 9.93 / 9.93 |
| 15 | 32 | 3973.55 / 4080.49 | +2.69% | 67.84 / 67.85 | 6.75 / 6.72 | 9.97 / 10.03 |

Across these four configurations, median throughput changed by -0.21% to +2.69%. The three paired changes at 15 steps and concurrency 32 were -0.91%, +0.91% and +2.75%. These results do not establish a consistent speedup. The default `topc=512` path uses the upstream candidate-set reduction and bypasses this operator.

### Cold-start compilation and graph replay

An isolated cold-cache A3 run used 15 draft steps, `xpress_topc=0` and full decode graphs. The Triton compilation listener recorded the following cache-miss counts and metadata hashes. Each stage compiled during the initial profile, before graph capture. The service replayed graphs with 1, 2, 4, 8, 16 and 32 request slots during two rounds of concurrency 1/4/8/16/32 and a 512-prompt GSM8K run at concurrency 32.

| Kernel | Profile | New at capture | New after readiness | Specialization key (metadata hash) |
| --- | ---: | ---: | ---: | --- |
| `_argmax_partial_kernel` | 1 | 0 | 0 | `06a358f8084440eddc585a65727cd9dc86ad2a21b7fc0a5cac7eb253bef118f9` |
| `_argmax_to_block_kernel` | 1 | 0 | 0 | `7cbdb2b42bce9e89444523d5bdb0a8c645d103b02ef9f36b0bc5c56fdafccc57` |

For N = 1, 2, 4, 8, 16 and 32 requests, the observed row counts R were 15, 30, 60, 120, 240 and 480. The first stage used compile-time `BLOCK_V=4096`, the second `TILE=64`. Vocabulary size, chunk count, step count and leading strides were runtime int32 arguments. No extra specialization attributes were recorded.

| Inputs or outputs | Shape | Dtype | Strides (elements) |
| --- | --- | --- | --- |
| base, bias | [R, 151936] | BF16 | (151936, 1) |
| out_val | [R, 38] | FP32 | (38, 1) |
| out_idx | [R, 38] | int64 | (38, 1) |
| blk | [N, 16] | int64 | (16, 1) |

## Test Cases

CPU PyTorch computes the input-dtype sum, per-tile winners and final token IDs. Require exact IDs, unchanged anchors and exact FP32 scratch values with equal NaNs. Tests cover the checkpoint vocabulary at seven draft steps with BF16, FP16 and FP32, rounding across tiles, NaNs, infinities, ties, a partial last tile, a 65-tile reduction and changed inputs on graph replay. A custom 32-token tile case checks independent row strides, guard columns, a one-lane tail and ties between signed zeros.

From the repository root, on a single Ascend NPU:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_add_argmax_to_blk.py
```

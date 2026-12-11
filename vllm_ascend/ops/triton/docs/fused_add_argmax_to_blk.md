# fused_add_argmax_to_blk

## Description

- **Function**. The upstream Qwen3 XPress draft head calls this operator from `XPressRefinerHead.jacobi_refine_greedy` for full-vocabulary refinement (`topc=0`).
- **Formula**. For each row, compute `scores = (base + bias).to(base.dtype)`. Write the first index returned by `scores.argmax(-1)` into the corresponding draft slot. A NaN takes priority over any numeric score, including positive infinity.
- **Algorithm**. Each tile writes its winning score and absolute token ID into scratch. A second reduction selects a tile and writes the token to its request's block. Column zero retains the anchor.
- **Validated modes**. The optimized reduction passed eager and changed-input ACL graph replay tests on Atlas A3 and A5 (950PR_958b). Model-shaped benchmarks use BF16 and the Qwen3-8B-XPress-b16 vocabulary.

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

## A3 and A5 measurements

BF16 logits, vocabulary size 151936 and tile width 4096. Latency is in microseconds per call. The PyTorch baseline computes `(base + bias).argmax(-1)` on the NPU and copies the IDs into the draft slots. Both implementations used the same inputs on each device. After warmup, NPU events timed eight calls per graph replay. The table reports per-call medians from interleaved replay measurements.

| Requests | Draft steps | A3 Triton | A3 PyTorch | A5 Triton | A5 PyTorch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 18.45 | 34.66 | 13.82 | 13.87 |
| 2 | 7 | 28.70 | 36.93 | 18.91 | 14.25 |
| 2 | 15 | 48.43 | 43.24 | 29.39 | 17.97 |
| 8 | 3 | 41.27 | 41.27 | 24.17 | 16.42 |
| 8 | 7 | 78.97 | 65.68 | 48.03 | 29.92 |
| 8 | 15 | 152.92 | 98.74 | 99.80 | 59.59 |
| 32 | 3 | 125.43 | 78.10 | 78.84 | 49.31 |
| 32 | 7 | 273.92 | 187.14 | 209.62 | 213.87 |
| 32 | 15 | 646.96 | 591.02 | 447.06 | 472.78 |

Relative to PyTorch, Triton latency ranged from 46.8% lower to 60.6% higher on A3 and from 5.4% lower to 67.5% higher on A5. Triton avoids materializing the full logit sum. To produce the upstream scratch outputs it also rounds every score, reduces each of the 38 tiles per row, selects the first NaN or first maximum, and writes the winning score and absolute index. A second kernel reads those partial results. PyTorch only needs the final ID. These extra reductions and writes help explain why avoiding the full sum does not always reduce latency.

On A3 at 32 requests and 15 steps, separate graph timings measured 633.46 us for the vocabulary scan and 12.95 us for the final reduction. The vocabulary scan dominated Triton execution in this case. The separate timings measure its two stages, without isolating the cost of each operation within the scan. On A5 the largest measured slowdown was at 8 requests and 15 steps (99.80 vs. 59.59 us). At 32 requests and 15 steps Triton was 5.4% faster. These measurements apply to full-vocabulary refinement (`topc=0`). The default `topc=512` uses the upstream candidate-set operator.

## Test Cases

CPU PyTorch computes the input-dtype sum, per-tile winners and final token IDs. Require exact IDs, unchanged anchors and exact FP32 scratch values with equal NaNs. Tests cover the checkpoint vocabulary and BF16 step counts 3/7/15, rounding across tiles, NaNs, infinities, ties, a partial last tile, a 65-tile reduction and changed inputs on graph replay. A custom 32-token tile case checks independent row strides, guard columns, a one-lane tail and ties between signed zeros.

From the repository root, on a single Ascend NPU:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_add_argmax_to_blk.py
```

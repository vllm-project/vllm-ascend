# fused_add_argmax_to_blk

## Description

The Qwen3 XPress draft head calls this operator in `XPressRefinerHead.jacobi_refine_greedy` when `xpress_topc=0`. For each row it computes the first argmax of the input-dtype sum of base logits and corrections. It writes the winning token ID to `blk[:, 1:]` in request order and leaves the anchor column unchanged. The default Top-C path bypasses this operator.

## Parameters

| Parameter | Direction | Meaning | Dtype | Layout |
| --- | --- | --- | --- | --- |
| `base`, `bias` | Input | Scores and corrections [R, V] | Matching BF16, FP16 or FP32 | Contiguous vocabulary axis |
| `out_val` | Workspace | Rounded group maxima [R, C] | FP32 | Contiguous last axis |
| `out_idx` | Workspace | Absolute winning token IDs [R, C] | int64 | Contiguous last axis |
| `blk` | In/out | Anchor and draft IDs [N, B] | int64 | Contiguous |
| `block_v` | Optional attribute | Upstream workspace tile width, default 4096 | int | N/A |

## Constraints

All tensors reside on one NPU. B includes the anchor, R = N × (B − 1), V > 0 and `block_v` is a positive power of two. The caller still supplies capacity for C = ceil(V / block_v) entries per row. Independent row strides are supported for scores and workspace. Only the active group prefix is written for split rows. A single group bypasses workspace entirely. Callers consume only `blk`. The wrapper returns `None` and launches nothing for zero rows.

## Origin and Differences

Adapted from upstream vLLM's XPress full-vocabulary kernel using [drslark's deferred index reduction](https://github.com/vllm-project/vllm-ascend/pull/22520#discussion_r4963069616).

1. Add in FP32 and explicitly round to the input dtype before comparing. Otherwise BF16 sums that should tie can select different tokens on Ascend.
2. Scan tiles in increasing vocabulary order. Reduce only the maximum value per tile and keep its starting offset. The first NaN wins, even over positive infinity. Equal maxima retain the earlier tile.
3. Reload only the winning tile in each group for a leftmost indexed maximum. Compare signed zeros as equal and gather the original score for workspace so its sign is preserved. Trailing lanes are padded with negative infinity and lose ties to valid lanes.
4. Write the ID directly for a single group. Otherwise reduce group winners in order using first-NaN and first-index priorities and write the selected absolute ID.

The scan width is twice `block_v`, capped at 8192 for BF16 and 4096 for FP16/FP32. The larger BF16 tile reduces loop iterations for the checkpoint vocabulary. Narrower tiles bound temporary storage for the other dtypes. On a 48-vector-core A3 with V = 151936 and BF16, 19 tiles cover a row. A single group rereads at most 8192 extra elements per input (5.39% of a row) and performs indexed reduction on only that tile. This avoids computing an index for every losing tile.

| Rows on this A3 | Groups per row | Tiles per group (last may be shorter) | Merge width |
| ---: | ---: | ---: | ---: |
| 1–9 | 5 | 4 | 8 |
| 10–24 | 2 | 10 | 2 |
| 25 or more | 1 | 19 | Direct write |

The wrapper targets five groups if 5R fits the device vector-core count, two if 2R fits, otherwise one. It caps the target by workspace capacity and rounds group spans up to whole scan tiles. Small batches trade extra reads for parallelism. Scan width and the next power of two of the active group count specialize the respective kernels. Changing the row count can change the merge variant. There is no dedicated warmup registration.

## A3 measurements

Ascend910_9382, vLLM `c5e0ae883657bf60ef160c7bbd2f49a244a0fb51`, torch-npu 2.13.0.post1, triton-ascend 3.6.0.post2. Latencies use BF16 and V = 151936.

### Accuracy

Across three seeds and eight corrections per shape, all 25,200 eager IDs matched CPU PyTorch. Separate changed-input graph replays checked another 8,400 IDs. Anchors were unchanged. Boundary tests checked NaNs, infinities, rounding, ties, tail masking, nonuniform row strides and signed zeros. Only active workspace entries are compared with group references. Guard entries must be unchanged.

### Isolated operator latency

Both paths include ID writeback. NPU PyTorch uses add followed by argmax. Each entry is the median of three per-seed medians of 31 randomized NPU event timings, after five warmup replays. Each ACL graph contains eight calls. Fixed inputs and eight rotating correction tensors were measured separately. Times are µs per call. Change = (Triton / PyTorch − 1) × 100%.

| Requests | Steps | PyTorch | Triton | Change | PyTorch rotating | Triton rotating | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 35.25 | 13.72 | -61.07% | 34.4 | 13.77 | -59.97% |
| 2 | 7 | 38.59 | 20.49 | -46.92% | 37.65 | 20.53 | -45.48% |
| 2 | 15 | 44.64 | 28.34 | -36.51% | 44.31 | 28.41 | -35.89% |
| 8 | 3 | 42.8 | 23.61 | -44.83% | 41.91 | 23.65 | -43.58% |
| 8 | 7 | 67.57 | 52.63 | -22.11% | 70.63 | 54.67 | -22.6% |
| 8 | 15 | 106.09 | 77.99 | -26.49% | 128.61 | 90.34 | -29.76% |
| 32 | 3 | 82.91 | 54.39 | -34.4% | 99.04 | 62.53 | -36.86% |
| 32 | 7 | 221.2 | 126.34 | -42.88% | 240.19 | 146.34 | -39.07% |
| 32 | 15 | 630.92 | 289.06 | -54.18% | 629.83 | 293.6 | -53.38% |

### Full-vocabulary serving performance

Qwen3-8B and Qwen3-8B-XPress-b16 used FA3, full decode graphs, greedy drafts, six Jacobi passes and `xpress_topc=0`. Only the full-vocabulary reduction changed. Both paths used the Ascend Triton latent pass. Sampling used temperature and seed zero, thinking off, EOS enabled and up to 2048 output tokens.

Each cell lists PyTorch / Triton medians over three 512-prompt GSM8K runs after a separate 32-prompt warmup per server. All 12,288 formal requests succeeded. AISBench `--summarizer stable_stage` selects requests for output throughput and mean TPOT. Acceptance length is 1 + accepted tokens / drafts over the entire run. Each configuration ran on a separate card on the same host.

| Steps | Concurrency | Stable output tokens/s | Throughput change | TPOT (ms) | Mean acceptance length |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 1736.69 / 1746.89 | +0.59% | 4.30 / 4.30 | 6.56 / 6.56 |
| 7 | 32 | 4080.69 / 4120.32 | +0.97% | 7.30 / 7.20 | 6.55 / 6.55 |
| 15 | 8 | 2261.32 / 2282.23 | +0.92% | 3.20 / 3.10 | 9.92 / 9.95 |
| 15 | 32 | 4261.12 / 4390.59 | +3.04% | 6.70 / 6.50 | 9.94 / 9.95 |

Isolated savings apply only to the full-vocabulary reduction. Attention, projection, verification and sampling still contribute to service time. Changes in accepted length and request mix also affect throughput.

### Compilation and replay

With cold per-server caches and decode graph sizes 1, 2, 4, 8, 16 and 32, the 7-step service produced one scan and two merge variants. The 15-step service produced one scan and one merge variant because its smallest graph already has 15 rows. All observed argmax cache entries predated engine initialization completion. No new argmax entries appeared during the measured requests. Both services logged active ACL graph replay.

## Test Cases

From the repository root, run the wrapper tests and single-card NPU tests. The latter check BF16, FP16 and FP32 scores against CPU PyTorch, changed-input graph replay, direct and split writes, and a strided tail with one valid lane.

```bash
pytest -q tests/ut/ops/test_xpress_wrappers.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_add_argmax_to_blk.py
```

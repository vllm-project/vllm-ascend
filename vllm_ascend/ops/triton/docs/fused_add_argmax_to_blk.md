# fused_add_argmax_to_blk

## Description

The Qwen3 XPress draft head calls this operator in `XPressRefinerHead.jacobi_refine_greedy` when `xpress_topc=0`. For each row it computes the first argmax of the input-dtype sum of base logits and corrections, treating NaNs as negative infinity. It writes the winning token ID to `blk[:, 1:]` in request order and leaves the anchor column unchanged. The default Top-C path bypasses this operator.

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
2. Scan tiles in increasing vocabulary order. Reduce only the maximum value per tile and keep its starting offset. If the maximum is NaN, replace NaNs in that tile with negative infinity and repeat the reduction. This matches the full-vocabulary policy proposed in [vLLM #73469](https://github.com/vllm-project/vllm/pull/73469) without masking every element on the finite scan path. Equal maxima retain the earlier tile.
3. Reload only the winning tile in each group and mask NaNs before finding the leftmost maximum. Compare signed zeros as equal and gather the original score for workspace so its sign is preserved. Trailing lanes are padded with negative infinity and lose ties to valid lanes.
4. Write the ID directly for a single group. Otherwise mask NaNs in the group maxima, take the first maximum and guard the index load against padded lanes. A row containing only NaNs and negative infinity selects token 0.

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

Across three seeds and eight corrections per shape, all 25,200 eager IDs matched CPU PyTorch. Fixed and rotating graph replays checked 6,300 final output IDs. Separate special-value tests covered 7,632 rows across eager execution and changed-input graph replay. Anchors were unchanged. Boundary tests checked NaNs, infinities, rounding, ties, tail masking, nonuniform row strides and signed zeros. Only active workspace entries are compared with group references. Guard entries must be unchanged.

### Isolated operator latency

Both paths include ID writeback. NPU PyTorch uses add followed by argmax. Each entry is the median of three per-seed medians of 31 randomized NPU event timings, after five warmup replays. Each ACL graph contains eight calls. Fixed inputs and eight rotating correction tensors were measured separately. Times are µs per call. Change = (Triton / PyTorch − 1) × 100%.

| Requests | Steps | PyTorch | Triton | Change | PyTorch rotating | Triton rotating | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 33.29 | 14.29 | -57.08% | 32.93 | 14.36 | -56.40% |
| 2 | 7 | 35.68 | 21.11 | -40.85% | 35.62 | 21.11 | -40.74% |
| 2 | 15 | 42.07 | 28.81 | -31.52% | 41.84 | 28.84 | -31.08% |
| 8 | 3 | 41.05 | 23.86 | -41.89% | 39.51 | 23.77 | -39.82% |
| 8 | 7 | 66.37 | 53.09 | -20.01% | 67.59 | 54.07 | -20.00% |
| 8 | 15 | 104.10 | 78.93 | -24.18% | 125.49 | 90.93 | -27.54% |
| 32 | 3 | 82.06 | 55.14 | -32.81% | 97.83 | 63.64 | -34.95% |
| 32 | 7 | 193.19 | 127.73 | -33.88% | 232.80 | 148.56 | -36.19% |
| 32 | 15 | 629.03 | 295.28 | -53.06% | 627.79 | 295.61 | -52.91% |

### A5 validation

On A5 (r296) with the same torch-npu and triton-ascend versions as A3, accuracy checks passed, including special values, workspace and graph replay. Across the nine shapes, mean operator throughput improved by **23.57%** with fixed inputs and **26.56%** with rotating corrections over NPU PyTorch (arithmetic mean of PyTorch latency / Triton latency - 1). Gains were more pronounced at larger request counts.

### A3 full-vocabulary serving performance (before the NaN masking change)

Qwen3-8B and Qwen3-8B-XPress-b16 used FA3, full decode graphs, greedy drafts, six Jacobi passes and `xpress_topc=0`. Only the full-vocabulary reduction changed. Both paths used the Ascend Triton latent pass. Sampling used temperature and seed zero, thinking off, EOS enabled and up to 2048 output tokens.

Each cell lists PyTorch / Triton medians over three 512-prompt GSM8K runs after a separate 32-prompt warmup per server. All 12,288 formal requests succeeded. AISBench `--summarizer stable_stage` selects requests for output throughput and mean TPOT. Acceptance length is 1 + accepted tokens / drafts over the entire run. Each configuration ran on a separate card on the same host.

| Steps | Concurrency | Stable output tokens/s | Throughput change | TPOT (ms) | Mean acceptance length |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 1736.69 / 1746.89 | +0.59% | 4.30 / 4.30 | 6.56 / 6.56 |
| 7 | 32 | 4080.69 / 4120.32 | +0.97% | 7.30 / 7.20 | 6.55 / 6.55 |
| 15 | 8 | 2261.32 / 2282.23 | +0.92% | 3.20 / 3.10 | 9.92 / 9.95 |
| 15 | 32 | 4261.12 / 4390.59 | +3.04% | 6.70 / 6.50 | 9.94 / 9.95 |

Isolated savings apply only to the full-vocabulary reduction. Attention, projection, verification and sampling still contribute to service time. Changes in accepted length and request mix also affect throughput.

### A3 compilation and replay (same serving runs)

With cold per-server caches and decode graph sizes 1, 2, 4, 8, 16 and 32, the 7-step service produced one scan and two merge variants. The 15-step service produced one scan and one merge variant because its smallest graph already has 15 rows. All observed argmax cache entries predated engine initialization completion. No new argmax entries appeared during the measured requests. Both services logged active ACL graph replay.

## Test Cases

From the repository root, run the wrapper tests and single-card NPU tests. The latter check BF16, FP16 and FP32 scores against CPU PyTorch, changed-input graph replay, direct and split writes, and a strided tail with one valid lane.

```bash
pytest -q tests/ut/ops/test_xpress_wrappers.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_add_argmax_to_blk.py
```

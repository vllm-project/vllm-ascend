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

## Implementation

The kernel scans each row in vocabulary order. It adds scores in FP32, rounds to the input dtype and tracks the tile with the highest score in each group. If a tile maximum is NaN, it repeats that reduction with NaNs masked to negative infinity.

Only the winning tile in each group is reloaded to find the token ID. Ties select the lowest ID, including ties between signed zeros. A row of only NaNs and negative infinities selects ID 0. A single group writes directly to `blk`. When multiple groups scan a row in parallel, a second kernel selects the winner from their scores and IDs in the workspace.

## JIT warmup

For `xpress_topc=0`, model initialization registers the scan and all reachable merge variants. With JIT warmup enabled, the worker compiles any variants missed by memory profiling before graph capture. On a 48-vector-core A3 with seven draft steps, profiling at 32 requests skipped the merge. Registry warmup compiled both `TILE=2` and `TILE=8`. Top-C skips this operator.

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

On A5 with the same torch-npu and triton-ascend versions as A3, accuracy checks passed, including special values, workspace and graph replay. Across the nine shapes, Triton reduced latency relative to NPU PyTorch by **14.23%** on average with fixed inputs and **16.83%** with rotating corrections. Each shape contributes equally to the average. Larger request counts showed greater savings.

### A3 full-vocabulary serving performance

Qwen3-8B and Qwen3-8B-XPress-b16 used FA3, full decode graphs, greedy drafts, six Jacobi passes and `xpress_topc=0`. Only the full-vocabulary reduction changed. The NPU PyTorch baseline adds the corrections, runs argmax and writes back the IDs. Both paths used the Ascend Triton latent pass. Sampling used temperature and seed zero, thinking off, EOS enabled and up to 2048 output tokens.

Each cell lists PyTorch / Triton medians over three 512-prompt GSM8K runs after a separate 32-prompt warmup per server. All 12,288 formal requests succeeded. AISBench `--summarizer stable_stage` selects requests for output throughput and mean TPOT. Acceptance length is 1 + accepted tokens / drafts over the entire run. Each configuration ran on a separate card on the same host.

| Steps | Concurrency | Stable output tokens/s | Throughput change | TPOT (ms) | Mean acceptance length |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 1743.76 / 1755.19 | +0.66% | 4.30 / 4.30 | 6.55 / 6.55 |
| 7 | 32 | 4116.10 / 4143.11 | +0.66% | 7.30 / 7.20 | 6.55 / 6.57 |
| 15 | 8 | 2187.12 / 2171.81 | -0.70% | 3.30 / 3.30 | 9.93 / 9.93 |
| 15 | 32 | 4084.22 / 4147.05 | +1.54% | 7.00 / 6.90 | 9.96 / 9.94 |

At 15 steps and concurrency 8, Triton throughput was 0.70% lower and TPOT was unchanged at the reported precision. The implementations ran on separate cards without a crossover. Card variation and other serving costs limit attribution of small throughput differences to the reduction kernel.

### A3 compilation and replay (same serving runs)

With cold caches and decode graph sizes of 1, 2, 4, 8, 16 and 32 requests, the 7-step Triton service produced one scan and two merge variants. The 15-step service produced one scan and one merge variant. All argmax binaries were cached before the client warmup. No new argmax binaries appeared during the measured requests. All four servers logged ACL graph replay.

## MiniMax M3.1 Flash DSpark

The DSpark adapter shares the score addition, first-index tile reduction and group merge with XPress. It automatically selects this path on A5 with TP1 and full decode graphs for a seven-step greedy draft with a confidence head and an identity-mapped vocabulary.

DSpark consumes one step at a time. Each of the 25 programs per row reduces one tile of up to 8192 BF16 logits and corrections from the 200064-token vocabulary. The merge writes both an int64 output column and contiguous int64 IDs for the next embedding. There is no anchor column in the draft output. Each model reuses its FP32 maxima and int32 index buffers across ordered steps. The XPress measurements above apply only to XPress.

## Test Cases

From the repository root, run the wrapper tests and single-card NPU tests. The latter check BF16, FP16 and FP32 scores against CPU PyTorch, changed-input graph replay, direct and split writes, and a strided tail with one valid lane.

```bash
pytest -q tests/ut/ops/test_xpress_wrappers.py
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_fused_add_argmax_to_blk.py
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_dspark_fusions.py -k "greedy or chain"
```

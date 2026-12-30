# MoE gating and EPLB mapping on A3

The existing `torch.ops._C_ascend.moe_gating_top_k_hash` operator can return
physical expert IDs when called with `expert_replica_routing_table`.
`AscendFusedTopKRouter` already uses this entry point. The optimization is
automatic on A3 (`Ascend910_93`).

## Dispatch

The input logits have shape `[rows, experts]`. The optional bias has shape
`[experts]` and the same dtype as the logits. The binding requires a contiguous
int32 table of shape `[period, experts]` on the logits device. The fast
paths take positive row counts and periods that fit in int32. ACLNN
handles strided logits. The device code operates on dense ND storage
and uses 64-bit element offsets.

| Logits | Experts | Top-k | Groups kept / total | Bias | Tiling keys |
|---|---|---|---|---|---|
| FP32 | 32, 64, 128, 256 | 8 | 1 / 1 | absent | 7–10 |
| FP32 | 512 | 10 | 1 / 1 | absent | 11 |
| BF16 | 256 | 8 | 4 / 8 | required, group metric is the top-two sum | 12 |

These paths require softmax or sigmoid, L1 renormalization, a scale of
1, epsilon of 1e-20 and `out_flag=False`. Other supported inputs and
devices use the existing paths. The original validation rules still apply
to unsupported combinations such as hash or vision inputs with this map.

Scores are activated in FP32 before ranking. Ties follow logical expert
order. Grouped routing ranks with the bias and returns weights from the
unbiased scores. Each output row contains the normalized weights in the
input dtype and physical IDs in int32, both shaped `[rows, top_k]`. For
logical expert `j` at row `i` the ID is `table[i % period, j]`. The third
output is still allocated as FP32 with shape `[rows, experts]`. As before,
its contents are unspecified with `out_flag=False`. Inputs are read-only.

The operator writes only its outputs. The table and bias are read again
on each launch, so an in-place update is visible to an existing graph.
Rows, period, activation and tile height are runtime descriptor fields.
The kernels are built with the operator package. Changing these fields
does not compile a kernel or allocate a persistent routing buffer.

## Implementation

The host checks the existing attributes and input descriptors before
selecting a tiling key. The key fixes the dtype, expert count, group
layout and top-k. A core processes one, four or eight rows at a time.
Short requests limit the number of active vector cores. A long request
uses up to the available vector core count. Each core advances through
the rows by the grid size times the tile height.

The table read wraps at the end of each period. A core can reuse a
previous read within a launch when its stride is a multiple of the
period. Inactive rows of a partial tile are padded locally. Only the
valid rows are read from the logits and written to the outputs.

The FP32 sort carries the physical ID as a 32-bit payload throughout.
After sorting runs of 32, the last merge needs only a block-aligned
prefix of each input run. Any excluded pair already has at least top-k
predecessors in its own run. The grouped BF16 path first sorts within
each group, ranks the groups by their top-two sums and restores logical
group order before merging the four winning prefixes. It gathers the
original scores and physical IDs using tile-relative byte offsets.

The existing PyTorch schema, Meta implementation, output allocation
and workspace request are unchanged. The new kernels keep all
intermediate tensors in the 192 KiB unified buffer of each vector core.

## Check accuracy and performance

Use an idle NPU with the extension and custom operator package from the
same build. Run the existing single-card test and the benchmark from the
repository root.

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_moe_gating_top_k_hash.py
TASK_QUEUE_ENABLE=0 python benchmarks/benchmark_moe_gating_top_k_hash.py --output routing.csv
```

The test compares IDs exactly against
`torch_npu.npu_moe_gating_top_k` followed by independent table indexing.
The activation-boundary checks use `rtol=1e-6` and `atol=1e-7` for FP32
weights and exact equality for BF16 weights. They cover ties, saturation,
partial tiles, period wraparound, input immutability and updates during graph replay.
Additional cases check invalid tables and the fallback for non-default
normalization attributes and group selection by maximum.

Run the same benchmark script in separate processes with the baseline and
candidate installations, using the same NPU. Compare matching CSV rows.
The default sweep covers 84 points with 1 to 8192 rows and period 1024.
Use `--extended` for 420 points or `--rows 1 128 8192` for a quick check.
Times are per call in microseconds. Cold evicts 256 MiB before a single
graph replay. Warm primes the graph first. Graph25 measures blocks of
25 consecutive single-call replays. B2B divides the duration of a
32-call graph by 32. Graph capture, allocation and reference checking
are outside the event intervals.

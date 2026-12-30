# BF16 indexed Prefill dispatch

Opt in with `enable_indexed_prefill_dispatch: true` in additional config.
Default behavior is unchanged. This path currently requires A3, TP=EP=4,
DP=PCP=DCP=PP=1, sequence parallel BF16 activations, no quantization, LoRA,
EPLB or speculation, and authoritative pure-Prefill metadata with exact SP
coverage. Decode, mixed/padded/unknown batches and capture retain the original
AllToAllV dispatcher. The topology restriction is intentional, not a claimed
proof that other topologies are unsupported by the algorithm.

Start metadata preparation and pinned split copies before an asynchronous
hidden-state AllGather. Route aligned FP32 row IDs through native token
permutation and AllToAllV while that gather runs. Wait before indexing the
hidden activations. Preserve original route probabilities, expert counts,
reverse maps, and the native token_combine implementation. Global IDs must
fit in the exact FP32 integer range. Intermediate IDs and gathered activations
add transient storage. Index routing increases the traffic/work tradeoff and
is not automatically beneficial for larger EP groups.

The flag and rank-invariant model/topology configuration must be identical on
all ranks. Exact global rows come from the common scheduler metadata; no
activation or expert-count value determines which collective branch executes.
DP or context-parallel groups with independently scheduled rows are excluded.
Failures drain outstanding gather work and propagate rather than silently
switching collectives after an exchange begins.

Historical project evidence: with an already enabled GDN communication/GEMM
fusion, a 20-request fixed-15K, 500-output single-concurrency screen changed
TTFT mean from 488.728 to 476.790 ms. This is combination-stage evidence, not
an independent current-main benchmark. Python compilation, CPU metadata guard
and mocked communication-order/cleanup tests are local validation only.
Before ready-for-review, run four-rank eager numerical/route-map checks,
empty-expert/skewed-route tests, quantized/mixed/Decode fallback checks, actual
communication traces, full-100 TTFT/TPOT and model accuracy on current main.

# Shared expert gate and add

Computes `sigmoid(gate) * shared + routed` in one kernel. The sigmoid and
product are rounded to their original tensor dtype before the next operation,
preserving the eager intermediate rounding. FP contraction is disabled.

Inputs are same-device, same-dtype FP16/BF16/FP32 tensors. Shared and routed
have shape `[tokens, hidden]` with contiguous features; their token strides
may differ. Gate has shape `[tokens, 1]`, including strided views. Output is
a newly allocated contiguous tensor. Inputs are not mutated.

The intended caller is Qwen shared-expert finalization after all required
reductions and output transforms. Gate application must not move across a
reduction unless the token ownership and reduction semantics permit it.
The MoE runner integrates this path for sequence-parallel tokens with
replicated shared-expert weights, unit routed scaling, no routed output
transform or hidden padding, and no superkernel. The shared stream waits for
the routed tensor before reading it. Other layouts retain their existing
gate, communication and addition order. Model validation and NPU performance
validation are pending.

Both public interfaces use one vector-valued two-dimensional Triton kernel.
Ordinary token-local inputs are the offset-zero case; token shards provide the
routed row offset and live row count. The launcher uses a 2-row/at-most-2048-feature tile for up to 512 rows and an
8-row/at-most-512-feature tile for larger batches. Feature tiles are capped at
the next power of two of the width. Masks handle feature tails and padding;
there is no separate scalar fallback. Both geometries keep gates vector-valued.
A3 graph timing motivated the two geometries; other-device performance remains
subject to the validation results reported for the PR.
Width, strides, dtype and tile geometry specialize; token counts and routed row
offsets do not. No warmup registration is added yet.

Correctness reference and test:
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_shared_expert_gate_add.py`.

Run on NPU with `pytest -q` and the test path above. No performance result
is claimed until matched single-operator and model profiling is collected.

## Replicated shared-expert token shards

`shared_expert_gate_add_shard(shared, gate, routed, routed_row_offset)` accepts
complete shared-expert values for a contiguous token shard and the complete,
already-reduced routed tensor. The output shard is gathered with the existing
TP all-gather; padding rows are trimmed by the original finalizer. Routed loads
past the live row count are masked. This interface never accepts TP-partial
shared weights or unreduced routed outputs.

The runner enables this path only for `SHARED_EXPERT_DATA_PARALLEL_ONLY`.
MC2, ALLTOALL and FUSED_MC2 already reduce routed output. ALLGATHER without SP
moves the original routed TP reduction inside the opaque forward entry, before
joining token shards. The outer graph skips a second reduction. Fusion policy
is static across communication modes, avoiding a graph specialization that
could accidentally omit shared output when a later step changes mode. Routed transforms, scaling and hidden
padding retain the existing fusion guards. Existing SP+SEDP and TP1 paths are
unchanged. Stream readiness is joined only after gate projection, before the
first routed tensor read.

`routed_rows` and `routed_row_offset` are runtime scalar arguments marked
`do_not_specialize`; they do not introduce a new Triton variant per batch or TP
rank. The same matrix kernel serves ordinary and sharded inputs on all supported
devices. Width, strides, dtype and tile geometry may still produce variants.
Row offsets are widened before stride multiplication to avoid int32 overflow.
Crossing the 512-row tiling boundary can compile one additional geometry variant;
changing row counts inside either regime reuses its compiled kernel.

Tests: `test_shared_expert_gate_add_shard_before_gather` covers TP2/TP4 token
partitioning, odd row counts, masked final shards, independent row strides,
BF16/FP32 and 128/2560/10240 features. CPU runner tests cover every communication
mode, reduction guard and rejected weight-sharded layouts. Operator timing and
end-to-end profiling evidence are recorded separately in the experiment report.

### Model rollout boundary

Only A5 enables the replicated-token-shard runner policy. A2/A3 retain their
existing runner decisions; this refactor does not broaden model dispatch or
move communication. The two public operator schemas are retained for existing
callers, but both use the same backend validation and Triton implementation.
A5 local/SP/TP1 calls remain the offset-zero case of the shard interface.
Operator and model validation for the unified implementation is recorded in
the PR evidence; earlier results apply only to their stated commit.

### Small-row intermediate-rounding regression

On the tested A5 Triton/CANN combination, scalar-gate arithmetic did not preserve
BF16 intermediate rounding despite explicit dtype casts and disabled FP contraction.
For `shared=0.5546875`, `gate=1`, `routed=-0.234375`, the scalar kernel returned
`0.171875` instead of the materialized eager result `0.169921875`. The vector-valued
matrix path matches this reference. The model selects it for A5 token shards and
local/SP outputs; A2/A3 dispatch is unchanged.

Regression tests require exact BF16 results at short-row boundaries and graph
replay, and compare all 65280 finite BF16 sigmoid inputs with the native operation.
The direct model-caller tests cover both local/SP and TP1 layouts. These targeted
tests complement the full model GPQA comparison; they do not replace it.

### Runtime reduction after opaque fusion

The shard fusion reduces an unreduced routed tensor inside `_forward_impl` and
returns an already-combined complete output. This status is distinct from the
communication backend's routed-only reduction status. The outer runtime reduction
op must query `_shared_gate_add_returns_reduced_output` before reducing again.
A tracing-time boolean passed to the outer hook is insufficient: the hook's
runtime op deliberately re-evaluates the active communication mode.

Keep the routed-only predicate unchanged for the inner reduction. The new
complete-output predicate is used only by the outer runtime op after fusion.
Regression coverage exercises the inner forward and outer hook together, plus FX
capture/replay across ALLGATHER and MC2 with fused and unfused controls.

Token counts and shard offsets are runtime values excluded from JIT
specialization. Width, strides, dtype and tile geometry remain specialized.
Changing only the token count with the same layout reuses its compiled
variant. There is no shape-based switch between separate kernel implementations.

Prepared shared-expert activation packets are sent to the quantization method
without upstream Tensor-only flattening. Ordinary Tensor inputs and custom
communication operators keep their forward path. The adapter preserves TP
gather/reduce and bias semantics; row-parallel packets must already be sharded.

The public shard wrapper dispatches through
`torch.ops.vllm.ascend_shared_expert_gate_add_shard`. Its FakeTensor implementation
returns a fresh contiguous tensor with the shared input shape, dtype and device.
The registered backend calls the private implementation, avoiding recursion.
This boundary keeps Triton launch details out of the captured model graph;
CPU FakeTensor/fullgraph tests cover tracing and NPU tests cover numerical execution.

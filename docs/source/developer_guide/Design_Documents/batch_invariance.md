# Register batch-invariant implementations

A batch-invariant (BI) implementation keeps the output for one request stable
when other requests change its batch or schedule. Start with the smallest
interface that owns the difference. Two models calling the same operator can
share one provider.

## Bind once during registration

Use the existing `VLLM_BATCH_INVARIANT` setting before model imports. A worker
that supplies RL configuration must apply it before registering operators.
Change modes in a fresh worker. The upstream operator registry and imported
model bindings are process-wide.

1. Find where the consumer obtains a function, factory or layer class.
2. Add a provider beside the corresponding BI operators or attention backends.
   Keep imports free of global replacement side effects.
3. Pass the native objects to `bind_batch_invariant` at the registration
   boundary. Save the returned callables before constructing layers or
   capturing graphs. Leave native implementations and forward methods intact.

The provider below implements a small Python operator with an existing
`reduce_rows(rows, *, out)` contract. Logical indices are unique within a row.
The scalar loop illustrates the reduction order. Use a device kernel for
production tensor reductions.

```python
# example_provider.py
def register(use_batch_invariant_impl):
    @use_batch_invariant_impl("reduce")
    def reduce_rows(rows, *, out):
        for i, row in enumerate(rows):
            total = 0.0
            for _, value in sorted(row, key=lambda item: item[0]):
                total += value
            out[i] = total
        return out
```

The integration point supplies the original callable. A second consumer can
pass the same result to another constructor.

```python
from vllm_ascend.batch_invariant import bind_batch_invariant

bindings = bind_batch_invariant("example_provider", reduce=native_reduce_rows)
attention = Attention(reduce_op=bindings["reduce"])
decoder = DecoderBlock(kernels={"pool": bindings["reduce"]})
```

When BI is off, the resolver returns the original objects without importing
the provider. When BI is on, each provider receives a local decorator.
Use `use_batch_invariant_impl("key")(existing_function)` to bind a function
that already exists. Missing, unexpected and duplicate keys fail before the
caller receives the read-only mapping. Layer replacements must subclass
the original layer. Functions must preserve names, parameter kinds, order
and defaults. Optional keyword-only tuning arguments are allowed.

The resolver checks Python signatures at registration. Tests must still
verify tensor shapes, layout, dtype, output aliasing, mutation and cache
ownership. A decorator alone cannot redirect an already captured reference.
Use a shared factory or an existing vLLM out-of-tree registration point if
the consumer has no injectable dependency.

## Choose the binding boundary

- **Operator group.** `vllm_ascend/ops/batch_invariant/qsa.py` registers
  the Lightning Indexer and generic block sparse attention (GBSA) together.
  The indexer isolates live prefill requests. GBSA then packs their selected
  logical blocks and checks each CANN schedule before changing it. Replacing
  just GBSA cannot repair an earlier difference in index selection.
- **An existing operator.** At a standalone HyperConnection boundary,
  `ops/batch_invariant/hc.py` registers the existing FP32 reference
  combine. It accepts the same strided injection logits and returns a
  rounded residual before PLE. No copy of the operator is needed.
- **Attention backend.** `vllm_ascend/attention/batch_invariant/qsa.py`
  binds the attention backend and stages both cache owners before cache
  planning. Keep the native page-size negotiation. Propagate graph and
  indexer options from the current metadata scope. Multi-request prefill
  requires live CPU boundaries, so graph replay is limited to single-token
  decode.
- **Layer contract.** `vllm_ascend/attention/batch_invariant/gdn.py` binds
  recurrent prefill, cache backend and chunk alignment together. vLLM
  resolves pluggable layers by concrete class name. Register both the
  generic Gated Delta Network layer and its concrete consumer when needed.
  Check hardware capabilities before loading the provider. Preserve the
  concrete constructor and forward method.
- **Fused calls inside a layer.** The per-layer embedding (PLE) gate is
  called directly inside the upstream forward method. The BI factory
  constructs a subclass that runs the row-local gate with explicit BF16
  rounding and last-axis reductions. It retains the embedding, projection,
  sequence-parallel collectives and short-convolution state owner. This
  avoids replacing a global operator used by other layers.
- **Shared policies.** Keep expert communication in the shared policy.
  The selected collective must work across all ranks, token counts,
  profiling and graph capture. A local operator decorator cannot coordinate
  a collective across workers.

## Verify a new provider

Run the native and enabled paths in separate workers. Test disabled object
identity, invalid groups, unsupported profiles and failed construction.
For a stateful backend, compare one request alone and in mixed batches,
change page assignments and prefill boundaries, and verify cache hits and
actual preemptions. Check token IDs and the FP32 bits of selected log
probabilities. Verify graph replay and expert parallelism on the workers
when claiming those modes. Measure latency, throughput and temporary memory
under the same workload.

See [batch invariance](../../user_guide/feature_guide/batch_invariance.md)
for supported configurations and end-to-end commands.

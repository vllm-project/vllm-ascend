# Bind batch-invariant implementations during worker startup

Batch invariance (BI) means a request produces the same sampled tokens and
log probabilities when the other requests or the scheduling boundaries change.
Set `VLLM_BATCH_INVARIANT=1` before startup. The existing Ascend reinforcement
learning configuration can also set it when `rl_config.enabled` and
`rl_config.enable_batch_invariant` are both true.

## Worker lifecycle

The Ascend worker runs `init_batch_invariance` before creating distributed
groups. With BI off, it installs no bindings. With BI on, it registers the
common operators. A standalone call without an active worker configuration
stops there. In workers, `install_worker_bindings` selects interfaces without
consulting architecture names, model types, weight paths or layer counts.

The change applies across models sharing those interfaces. An enabled flag
alone cannot make an unsupported backend deterministic. Use separate worker
processes for different modes. Clearing an environment variable does not
restore previously installed references.

## Adding a replacement

Place a declaration on the new implementation. The decorator records a
target, attribute and binding mode. It returns the same object, so importing
an implementation does not invoke it or modify a consumer.

```python
# Direct binding. Keep the native method signature.
@use_batch_invariant_impl("gdn", "get_prefill_chunk_alignment")
def prefill_chunk_alignment(self) -> int:
    return 1


# A factory captures the old callable before the worker publishes its result.
@use_batch_invariant_impl("moe", "select_moe_comm_method", factory=True)
def make_moe_selector(original):
    def select_moe_comm_method(
        num_tokens, vllm_config, is_draft_model=False,
        draft_moe_quant_type=context.QuantType.NONE, cudagraph_runtime_mode=None,
    ):
        route = original(num_tokens, vllm_config, is_draft_model, draft_moe_quant_type, cudagraph_runtime_mode)
        # Apply the ordinary-collective policy in ops/batch_invariant/moe.py.
        return route

    return select_moe_comm_method
```

Declare the expected original and provide the owner to `group.collect`.
A tuple of aliases shares one factory result. Use `group.bind` for existing
functions or classes that must keep their original metadata. Validate the
whole group before `group.install()` writes any attributes. A failed write
restores the entries already published by that group. Other groups, import
side effects and common operator registrations are outside this rollback.

## Shared interfaces

- Gated DeltaNet (GDN) uses the concrete interface carrying the Ascend
  worker's core and backend methods. Bind those methods in place, preserving
  constructors, existing class aliases, forward and the custom-op registry.
  Only bind the alignment method when the upstream scheduler exposes it.
  Recurrent prefill saves state at each token boundary. Decode-only calls
  use the original Ascend core. Mixed steps update disjoint rows.
- Mixture-of-experts (MoE) communication starts from the native selector's
  result. Preserve dense, draft, speculative, quantized, LoRA, DeepGEMM,
  fused and unknown paths. For ordinary collectives, use AllGather without
  effective expert parallelism, with a gather-only policy or with full graphs.
  Otherwise use AllToAll independent of token count. Already loaded Ascend
  aliases pointing to the same selector share one replacement. The worker
  looks them up once. Process groups are accessed only during selection.

## Optional interfaces

The recurrent and packed attention paths target Ascend 950 with Triton.
They require unquantized BF16 weights and compatible state layouts. Context
parallelism and speculative decoding are unsupported for these paths.
GDN requires its fused backend and disabled internal prefill checkpoints.

The Qwen4 export package loads its decoder lazily. Bind its sparse attention,
position learning enhancement and residual interfaces when the native adapter is ready.
Already loaded exports are handled at worker startup. The shared MoE and GDN
bindings do not depend on loading this decoder. Directly importing a private
decoder submodule after worker initialization bypasses the public lazy export.

- Sparse attention needs dense BF16 cache pages without HiSparse, BF16
  indexer keys and the CANN generic block sparse attention v8 metadata
  layout. Isolate multi-request prefill, preserve cache ownership and skip
  native schedule preparation only for packed layers. See the
  [packing contract](../../../../vllm_ascend/ops/triton/docs/gbsa_packing.md).
- Hyper-Connection pairs the upstream logit producer with the existing FP32
  standalone combine. TextGR final weights must never be passed as logits.
  Position Learning Enhancement (PLE) retains its short-convolution state owner.

Remove a binding when the native interface guarantees the same behavior.
See the [integration request](https://github.com/vllm-project/vllm-ascend/pull/26956).

Extra launches and packing can increase latency and temporary memory use.
Validate performance on the intended workload before enabling BI in production.

## Validation

Run the targeted unit tests from the repository root.

```bash
pytest -q tests/ut/core/test_use_batch_invariant_impl.py tests/ut/ops/batch_invariant
pytest -q tests/ut/models/qwen4_exp/test_{batch_invariant_ops,bi_indexer,bi_worker,gbsa_batch_invariant}.py
```

The following manual Ascend 950 tests exercise one-card GBSA and four-card
model scheduling, one-token GDN tails and graph replay with expert parallelism.

```bash
pytest -q tests/e2e/batch_invariant/test_qwen4_gbsa_batch_invariant.py
VLLM_BATCH_INVARIANT=1 pytest -q tests/e2e/batch_invariant/test_qwen4.py
VLLM_BATCH_INVARIANT=1 pytest -q tests/e2e/batch_invariant/test_qwen4_ep_eager.py
```

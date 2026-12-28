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

Declare the module or class that **consumes** the interface, followed by
the attribute to replace. A module path may end in `:ClassName` to select
a class. The decorator returns the original function or class and records
its declaration. Importing a provider never installs its replacements.

```python
@use_batch_invariant_impl(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn:QwenGatedDeltaNetAttention",
    "get_prefill_chunk_alignment",
    optional=True,
)
def prefill_chunk_alignment(self) -> int:
    return 1


@use_batch_invariant_impl(
    "vllm_ascend.ascend_forward_context",
    "select_moe_comm_method",
    factory=True,
    aliases=True,
)
def make_moe_selector(original):
    # Capture the original once. See ops/batch_invariant/moe.py for the policy.
    ...
```

Use `expected` to require a particular native implementation, for example
`vllm_ascend.models.qwen4_exp.gbsa:qsa_gbsa_attention`. A missing required
attribute, conflicting alias or incompatible signature fails installation.
Use `optional=True` only for a version-dependent method that may be absent.
Use `aliases=True` when already loaded Ascend modules hold references to
the same function under the same name. These consumers share one factory
result. For existing functions or classes, declare a `BatchInvariantReplacement`
as in `ops/batch_invariant/hc.py` to preserve the original object's metadata.

`worker_providers()` lists modules by when their consumers are ready. Add a
new module there if needed. Additional declarations in an existing provider
need no central target map. The worker collects module-local declarations,
resolves paths and validates the group before publishing it. A failed write
restores changes made by that group. Other groups, import side effects and
common operator registrations are outside this rollback.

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

The public Qwen4 package resolves exports through `__getattr__`. The worker
wraps this resolver and calls the native implementation first. Once it
publishes the decoder aliases, the worker installs Qwen Sparse Attention
(QSA), Position Learning Enhancement (PLE) and Hyper-Connection (HC) as one
group before returning the class. An already loaded decoder is handled at
worker startup. The shared MoE and GDN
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

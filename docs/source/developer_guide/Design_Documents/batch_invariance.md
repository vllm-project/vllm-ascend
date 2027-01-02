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
stops there. In workers, `install_batch_invariant_bindings` selects interfaces without
consulting architecture names, model types, weight paths or layer counts.

All models using the same compatible interface share its BI implementation.
A model can use the shared expert policy without loading a particular
decoder or opting into recurrent attention. Each attention implementation
checks its own backend and layout requirements. Use separate worker
processes for different modes. Clearing an environment variable does not
restore previously installed references.

```text
init_batch_invariance()
  BI disabled or no available backend -> no new bindings
  BI enabled -> configure common operators
    no active configuration -> stop after common operators
    active configuration -> install_batch_invariant_bindings()
      recheck published bindings and discover newly available interfaces
      shared interfaces and preloaded decoders -> install as one group
      lazy decoders -> install once their native exports are ready
```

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
    "_MOE_COMM_SELECTORS",
    factory=True,
)
def make_moe_selector(original):
    # The worker calls this factory once per native hardware policy.
    ...
```

Use `expected` to require a particular native implementation, for example
`vllm_ascend.models.qwen4_exp.gbsa:qsa_gbsa_attention`. A missing required
attribute, conflicting alias or incompatible signature fails installation.
Use `optional=True` only for a version-dependent method that may be absent.
For a function, `factory=True` passes the original function to the factory.
For a dispatch dictionary, the worker wraps each callable, checks each
signature and publishes a new dictionary with the same keys. The original
dictionary stays intact. For existing functions or classes, declare a `BatchInvariantReplacement`
as in `ops/batch_invariant/hc.py` to preserve the original object's metadata.

`worker_providers()` lists modules by when their consumers are ready. Add a
new module there if needed. Additional declarations in an existing provider
need no central target map. The worker collects module-local declarations,
checks all target identities before running factories and validates the
resulting signatures before publication. Repeated startup checks the
installed objects and dispatch table entries without wrapping them again.
One registry lives for the lifetime of the worker process. Worker startup
and lazy model imports must run serially before serving requests. Only
successful installations are remembered. A failed write
restores changes made by that group. Other groups, import side effects and
common operator registrations are outside this rollback.

## Shared interfaces

- Gated DeltaNet (GDN) uses the concrete interface carrying the Ascend
  worker's core and backend methods. Bind those methods in place, preserving
  constructors, existing class aliases, forward and the custom-op registry.
  Only bind the alignment method when the upstream scheduler exposes it.
  Recurrent prefill saves state at each token boundary. Decode-only calls
  use the original Ascend core. Mixed steps update disjoint rows.

### Mixture-of-experts communication

Keep `select_moe_comm_method` and its call signature unchanged. Every call
looks up the hardware policy in the defining module, so even a caller that
imported the function under a different name before worker startup sees the
installed policy. This avoids scanning loaded modules and querying expert
parallel (EP) groups a second time. The worker can install the policy before
the groups exist.

```text
select_moe_comm_method(...)                    native entry point
  dense model                                 no expert communication
  EP disabled, one rank or gather-only         native AllGather
  specialized outer route                     native decision
  _MOE_COMM_SELECTORS[policy](...)            BI wrapper
    run the original hardware selector once
    draft, speculative, quantized, DeepGEMM,
    fused or unknown route                    keep the native result
    ordinary route with full graphs           AllGather
    other ordinary route                      AllToAll
```

The native entry point still owns low-rank adaptation (LoRA) and any
layer-specific routing requirements. Only ordinary MC2, AllGather and
AllToAll results from the policy table are eligible. For those results
the configured graph mode fixes the collective across profiling, prefill
and decode, even when the token count crosses the native MC2 capacity.
This policy does not guarantee invariance for specialized routes.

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
  layout. Short multi-request prefill isolates requests. When the maximum
  sequence length exceeds the token selection limit, each query can see
  only its causal prefix, even for a single request. The indexer expands
  at most 64 page-table rows per launch. Packed layers skip native schedule
  preparation and retain cache ownership. See the
  [packing contract](https://github.com/vllm-project/vllm-ascend/blob/57f7a5a29895a51afe9b7cc170a3743ce5eec26d/vllm_ascend/ops/triton/docs/gbsa_packing.md).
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

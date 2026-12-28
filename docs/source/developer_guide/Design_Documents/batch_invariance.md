# Bind batch-invariant implementations during worker startup

Batch invariance (BI) means a request produces the same sampled tokens and
log probabilities when the other requests or the scheduling boundaries change.
Set `VLLM_BATCH_INVARIANT=1` before startup. The existing Ascend reinforcement
learning configuration can also set it when `rl_config.enabled` and
`rl_config.enable_batch_invariant` are both true.

## Worker lifecycle

`WorkerWrapperBase.init_device` enters the current vLLM configuration context.
The Ascend worker calls `init_batch_invariance` before it initializes the
distributed groups. It retains the existing operator setup. With BI disabled,
it skips model binding entirely. With BI enabled, independent callers without
a current configuration and unrelated architectures keep the common setup.

The Qwen4 adapter validates the target configuration, loads the native model
aliases, and collects replacements before layer construction. The bindings
belong to the worker process. Use separate workers when changing modes or
running incompatible configurations. Do not change the environment between
requests. The adapter does not re-register any custom operators.

## Add an implementation

Place a declaration on the new function or class. The decorator attaches
metadata and returns the object unchanged. It does not import the consumer,
call the implementation or install a replacement at import time.

```python
from vllm_ascend.batch_invariant import use_batch_invariant_impl


@use_batch_invariant_impl("decoder", "QwenGatedDeltaNetAttention")
class BatchInvariantQwenGDN(QwenGatedDeltaNetAttention):
    _forward_core = prefill_core


@use_batch_invariant_impl("moe", "select_moe_comm_method", factory=True)
def make_moe_selector(original):
    def select_moe_comm_method(
        num_tokens, vllm_config, is_draft_model=False,
        draft_moe_quant_type=context.QuantType.NONE, cudagraph_runtime_mode=None,
    ):
        # The full eligibility check and routing policy live in ops/batch_invariant/moe.py.
        if eligible(vllm_config, is_draft_model):
            return fixed_route(vllm_config)
        return original(num_tokens, vllm_config, is_draft_model, draft_moe_quant_type, cudagraph_runtime_mode)

    return select_moe_comm_method
```

The worker resolves logical names after the native model publishes its
aliases. Collect the declared implementations explicitly. No global registry
or package scan is required. A tuple of consumers must share one original
callable. A factory runs once and its result is shared by every consumer.
Use `group.bind` for existing functions and classes that cannot be decorated.

```python
# Excerpt from the worker adapter. Declare every expected member before install.
group.collect(
    {"decoder": decoder, "moe": tuple(consumers)},
    BatchInvariantQwenGDN,
    make_moe_selector,
)
group.bind(hc, "hc_combine", _fallback_hc_combine)
group.install()
```

Capture the original callable when building a fallback. Looking it up
through a replaced consumer would recurse. For ordinary instance
methods, preserve `self`. A module function has no receiver. An implementation
may add optional keyword-only parameters. Register every member before
installing the group. Validation rejects unexpected names, duplicate bindings,
changed references, missing entries, and incompatible signatures. A failed
assignment restores the entries already published by this group. Import
side effects and common device registrations are outside this rollback.

## Qwen4 integration

This experimental path requires unquantized BF16 weights and cache pages,
Ascend 950, Triton, and the CANN GBSA v8 metadata layout. Context parallelism,
speculative decoding and HiSparse are unsupported. The Gated DeltaNet (GDN)
layer needs the fused backend with internal prefill checkpoints disabled.

- The decoder constructs a dedicated Qwen GDN subclass. The inherited
  constructor and forward are unchanged. Recurrent prefill saves state at
  every token boundary and reports alignment 1. Decode-only steps call the
  original Ascend core. Mixed steps update separate decode and prefill rows.
- Mixture-of-experts (MoE) routing resolves the expert group at execution.
  Without effective expert parallelism, or with full graphs or a gather-only
  policy, use AllGather. Otherwise use AllToAll across token counts. Draft
  calls, unrelated models, quantized weights and DeepGEMM layouts delegate
  to the original selector. The V2 runner and sentinel may hold early aliases.
- The sparse attention backend isolates multi-request prefill selection,
  preserves cache ownership and skips unused native GBSA schedules only for
  packed layers. See the [packing contract](../../../../vllm_ascend/ops/triton/docs/gbsa_packing.md).
- Hyper-Connection uses the upstream logit producer with the existing FP32
  standalone combine. TextGR final weights must never be passed as logits.
  Per-layer embedding keeps the short-convolution state owner.

## Lifecycle of the worker bindings

The upstream decoder resolves its layer constructors and residual functions
through module globals. The adapter replaces these consumer references only
during worker setup. The original Ascend class bodies and unrelated custom
operator registry entries stay intact. Remove each binding when the upstream
decoder accepts an explicit factory or the corresponding native operator
guarantees the same batch-invariant behavior. See [the integration request](https://github.com/vllm-project/vllm-ascend/pull/26956).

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

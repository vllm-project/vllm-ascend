# Model Execution Domain Checklist

Rules for PRs touching the inheritance surfaces where vllm-ascend extends
upstream vLLM: `vllm_ascend/worker/` (NPUWorker(GPUWorker) in `worker.py`,
NPUModelRunner(GPUModelRunner) in `worker/v2/model_runner.py`), the
self-contained 310P stack in `vllm_ascend/_310p/` (NPUWorker310(NPUWorker),
NPUModelRunner310V2(NPUModelRunner) in `_310p/worker/v2/`),
`vllm_ascend/attention/` and `vllm_ascend/compilation/`. These classes
override upstream base classes (GPUWorker, GPUModelRunner,
AttentionBackend, AttentionImpl, ...); the overrides track upstream
signatures closely, so signature drift breaks the plugin even when the
plugin's own code is self-consistent.

- `L2-exec#override-contract` [Default: MUST-FIX]: When a PR changes the signature, return
  type or call order of a method that any Ascend override implements
  (init_device,_make_model_runner, load_model, determine_available_memory,
  execute_model, sample_tokens,_prepare_inputs,_build_attention_metadata,
  _dummy_run, _allocate_kv_cache_tensors, capture_model, ...), ALL Ascend
  overrides must be updated together: `worker/worker.py`,
  `worker/v2/model_runner.py`, `_310p/worker_310p.py` and
  `_310p/worker/v2/model_runner.py`. One missed override is a MUST-FIX.
- `L2-exec#attention-positional` [Default: MUST-FIX]: The attention stack (AttentionBackend,
  AttentionMetadataBuilder, AttentionImpl, MLA/SFA/DSA/FA backends)
  relies on positional `__init__` and `forward` contracts. Adding or
  reordering parameters without updating every Ascend backend
  (attention_v1, mla_v1, sfa_v1, dsa_v1, dsa_v41, fa_v1, fa3_v1, flashmla)
  breaks all kernels — MUST-FIX unless every implementation is updated.
- `L2-exec#310p-parity` [Default: SHOULD-FIX]: A behavioral change to the main stack
  (`worker/v2/model_runner.py`, `attention/`) should be checked against the
  self-contained 310P stack (`_310p/`) — it deliberately duplicates parts of
  the implementation (NPUModelRunner310V2 inherits NPUModelRunner but
  `_310p/` also carries its own attention, fused_moe, ops and quantization).
  Silent divergence between the two is a SHOULD-FIX.
- `L2-exec#hardware-profile` [Default: SHOULD-FIX]: Hardware-specific branches (A2/A3/A5/310P)
  belong in `device/hardware_profile.py` (HardwareProfile/HardwareCapability),
  not as scattered chip checks at call sites. A new inline chip branch is a
  SHOULD-FIX.
- `L2-exec#310p-containment` [Default: SHOULD-FIX]: 310P-specific logic lives in the
  self-contained `vllm_ascend/_310p/` implementation. New 310P branches
  outside that directory need justification in the PR.
- `L2-exec#liskov-subclass-contract` [Default: SHOULD-FIX]: Subclass a concrete
  Ascend backend, runner or worker class only when the subclass honors the
  parent's behavioral, layout, contiguity and page-shape contracts (or
  explicitly overrides every affected contract hook). Flag concrete
  subclassing introduced solely to reuse helper methods when it breaks parent
  contracts or forces the base class or callers to add `cls is Base` /
  `type(x) is Base` guards to block unintended inheritance; inherit from the
  shared abstract base class (`AttentionBackend`, etc.) and reuse logic via
  composition or helpers instead.
- `L2-exec#upstream-declarative-hooks` [Default: MUST-FIX]: Before overriding
  an upstream declarative capability hook whose default (`None`) means "accept
  all / do not vote" (such as `AttentionBackend.supported_kv_cache_layouts()`),
  trace every consumer branch in pinned `head/vllm/` (for example, connector
  preference filtering and DCP block-outermost narrowing), every subclass in
  the inheritance tree, and cross-backend intersections in hybrid or
  speculative deployments. Flag overrides that narrow the global resolver
  prematurely or break sibling or legacy backends sharing the hierarchy.
- `L2-exec#config-clone-lifecycle` [Default: MUST-FIX]: When an attention
  backend, metadata builder, worker or speculative loader reads a
  delayed-resolution config field (such as `cache_config.kv_cache_layout`,
  populated by post-init RPCs like `set_kv_cache_layout`), search for
  `replace(` / `copy` sites that clone that config (e.g., draft or speculative
  loaders cloning `CacheConfig`) and cross-check sibling backends (such as
  `flash_attention_v3.py`). Flag code that reads a stale cloned config instead
  of the worker's live instance.
- `L2-exec#no-defensive-getattr` [Default: SHOULD-FIX]: Reserve
  `getattr(..., None)` and `callable(...)` chains strictly for genuine
  cross-version compatibility, optional extension fields or weak-typed
  boundaries. Flag defensive `getattr` probes on attributes guaranteed by
  `__init__` or defined on pinned upstream config classes in `head/vllm/`,
  where they silently mask typos, contract drift or initialization-order bugs.
- `L2-exec#sync-interface-cleanup` [Default: SHOULD-FIX]: When a PR changes an
  internal worker, attention or compilation interface — removing or tightening
  parameters, return values or pre-computed inputs — update all callers and
  callees in the same change. Flag dead optional parameters (`| None = None`),
  redundant pass-through arguments or `if x is None:` fallback branches whose
  production callers no longer pass that argument; cite the verified callers in
  source.

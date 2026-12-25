# ACL Graph

ACL Graph is the Ascend realization of vLLM static graph execution. This document introduces the platform integration points, the extra constraints introduced by ACL graph capture, and the attention parameter update mechanisms used during replay, and is intended for developers who need to understand or extend graph mode support in vllm-ascend.

## Overview

ACL Graph is the Ascend realization of vLLM static graph execution. Upstream vLLM and PyTorch documents already describe the generic graph model, including `CUDAGraphMode`, runtime dispatch, batch descriptors, bucketing and padding, and the definitions of full graph and piecewise graph. This document focuses on what is specific to Ascend in `vllm-ascend`: the platform integration points, the extra constraints introduced by ACL graph capture, and the mechanisms used to keep attention parameters correct during replay.

On Ascend, the design goal is the same as upstream static graph execution: reduce host launch overhead for small and medium runtime shapes. The implementation boundary is different. vLLM provides the generic dispatch path, while `vllm-ascend` supplies the platform wrapper, capture-size pruning, and attention-specific update logic needed by ACL graph replay.

## Prerequisites and References

- Upstream vLLM design doc for generic graph concepts: [CUDA Graphs](https://docs.vllm.ai/en/latest/design/cuda_graphs/).
- PyTorch graph documentation for generic capture and replay semantics: [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).
- Ascend user guide for operational enablement: [Graph Mode Guide](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html).
- Existing repo design note: [ACL Graph](https://docs.vllm.ai/projects/ascend/zh-cn/latest/developer_guide/Design_Documents/ACL_Graph.html).

This document intentionally does not re-explain upstream topics such as graph mode selection, dispatcher behavior, batch descriptor construction, capture bucketing, padding policy, or the generic meaning of full versus piecewise execution.

## How ACL Graph Fits into vLLM

vLLM owns the generic static graph flow. On Ascend, `NPUPlatform.get_static_graph_wrapper_cls()` returns `vllm_ascend.compilation.acl_graph.ACLGraphWrapper`, which is the platform-specific wrapper used when vLLM enables static graph mode.

`ACLGraphWrapper` is responsible for:

- reading the runtime mode and `batch_descriptor` from the forward context,
- deciding whether to run eagerly, capture a new ACL graph, or replay a cached ACL graph,
- caching graph entries per batch descriptor,
- preserving the graph pool and replay bookkeeping needed by the Ascend backend.

The wrapper does not define the upstream dispatch policy. It assumes the runtime mode and batch descriptor have already been chosen correctly by vLLM, then applies Ascend capture or replay to that concrete runtime shape.

## Capture Sizes and Bucketing

vLLM graph replay requires stable runtime shapes, so vLLM does not try to capture every possible batch shape. Instead, it prepares a finite set of capture sizes and dispatches a runtime batch to the nearest supported size. If the runtime batch is larger than the largest configured capture size, graph mode is skipped and execution falls back to eager mode.

For further information, see the upstream [CUDA Graphs](https://docs.vllm.ai/en/latest/design/cuda_graphs/) design document.

On Ascend, this generic upstream bucketing strategy is still the starting point, but the final capture sizes may be reduced further by platform-specific constraints:

- sequence-parallel filtering may remove unsupported sizes,
- runtime resource limits may still prevent some configured sizes from being captured,
- some runtime modes may be normalized before capture begins.

## Ascend-Specific Design Constraints

### Capture breadth is still constrained by runtime resources

ACL graph capture can fail when the selected graph sizes consume more runtime resources than the current backend can supply. Piecewise mode is the most sensitive case because it captures many subgraphs and the total capture cost scales with model depth and configured size coverage.

The current implementation can prune the capture-size set for hardware profiles with reduced graph capacity. It also intercepts the confirmed capture-time stream-resource signature in `vllm_ascend/compilation/acl_graph.py` and re-raises it with clearer mitigation guidance.

In practice, this means users should treat `cudagraph_capture_sizes` and `max_cudagraph_capture_size` as the primary tuning levers when capture fails. Newer HDK/CANN combinations can materially improve ACL graph capacity, while communication-heavy configurations may still require a smaller configured size set.

### Platform mode normalization is stricter than generic upstream behavior

Ascend currently narrows some generic upstream modes in `vllm_ascend.platform.NPUPlatform.check_and_update_config()`.

- Encoder-decoder models requesting a full graph mode fall back to `PIECEWISE` when vLLM compilation is enabled, or `NONE` otherwise.
- `use_inductor` is disabled for ACL graph paths.
- Xlite graph mode can disable ACL graph full mode or fall back to `FULL_DECODE_ONLY`, depending on configuration.

These checks document the subset of upstream graph behavior that the current Ascend backend can execute safely.

## Key Ascend-Specific Mechanisms

### Host-side attention parameter update for full graph replay

Full graph replay on Ascend has an extra problem that upstream generic documentation does not cover in detail: some attention operators need runtime metadata updates even when the overall graph is static. The Ascend implementation handles this by separating graph capture from host-side task parameter updates.

The flow is:

1. During capture, attention backends record per-graph task handles, events, workspaces, and weak references to the tensors or metadata that must be refreshed.
2. Before replay, `update_full_graph_params()` calls the backend specific `update_graph_params()` implementation.
3. That backend runs parameter refresh on an update stream with `torch.npu.graph_task_update_begin(...)` and `torch.npu.graph_task_update_end(...)` around the underlying attention operator launch.
4. `torch.npu.ExternalEvent` objects are used to enforce ordering between the host-side update stream and the replay stream.

This mechanism is implemented in attention backends such as:

- `vllm_ascend/attention/attention_v1.py`
- `vllm_ascend/attention/mla_v1.py`
- `vllm_ascend/attention/context_parallel/mla_cp.py`

The important design point is that Ascend full graph support depends on backend-provided `update_graph_params()` hooks. Without that hook, capture alone is not enough to replay the correct attention state.

### Replay ordering and synchronization

`ACLGraphWrapper` synchronizes the current stream before replay in the common path to ensure that host-side parameter updates stay aligned with the graph execution that will consume them. This is especially relevant in asynchronous scheduling or multi-threaded execution.

If ordering is not preserved, the parameter update for iteration *i* can be observed by the replay of iteration *i-1*, or the replay of iteration *i* can start before its own parameter update has completed. In practice, this means the attention operator may run with mismatched runtime metadata, which can cause incorrect results, precision issues, or even hangs. The code keeps a narrower path for the main full-graph eagle case, but the general design assumption is the same: replay must not overtake pending parameter update work.

### Execution identity for fixed-address banks

`ACLGraphWrapper` keys captured graphs by `BatchDescriptor` (token geometry) by default. When several independent fixed-address banks share the same token geometry (for example separate staging/KV/output banks), the geometry alone does not describe ownership of the mutable parameter resources.

Pass `execution_identity_fn` to derive a stable execution identity from the forward context:

```python
wrapper = ACLGraphWrapper(
    runnable=model,
    vllm_config=vllm_config,
    runtime_mode=CUDAGraphMode.FULL,
    execution_identity_fn=lambda ctx: ctx.bank_id,
)
```

The cache key becomes `(batch_descriptor, execution_identity_fn(forward_context))`, so each bank owns a separate `ACLGraphEntry` together with its graph events, workspaces, task handles and attention parameters. Address checks and update/replay ordering stay unchanged. When `execution_identity_fn` is omitted, the batch descriptor remains the only key and single-bank behavior is unchanged.

## Full vs Piecewise on Ascend

Upstream docs already define full graph and piecewise graph semantically. On Ascend, the practical difference is driven by backend support and resource cost.

### Piecewise mode

Piecewise mode is the conservative path. It relies on the generic vLLM split execution strategy, then applies ACL graph capture to the non-attention segments selected by the compilation path. On Ascend, this mode is currently the more widely supported option, but it is also the most sensitive to stream pressure because the number of captured graphs scales with model depth.

### Full graph mode

Full graph mode is the more performance-oriented path when the attention backend can support runtime parameter patching through `update_graph_params()`. On Ascend, full graph support is tied to those attention-specific update hooks, workspace caching, and replay ordering guarantees.

## Diagnostics and Operational Notes

- The simplest way to confirm that graph mode is active is to enable cudagraph metrics and keep log stats enabled. In CLI usage, use `--cudagraph-metrics` and do not pass `--disable-log-stats`. In Python usage, set `cudagraph_metrics=True` and `disable_log_stats=False`. Then inspect the emitted metrics and logs.
- Profiling can also confirm whether replay is happening, and developers can add temporary prints before replay when debugging locally, but those are secondary methods and are not expanded here.
- Capture-size selection follows upstream configuration with platform filtering and hardware-specific pruning. `ACLGraphWrapper` adds guidance for recognized old-HDK and stream-resource capture errors.
- In debug mode, `ACLGraphWrapper` asserts that replay uses the same tensor addresses recorded during capture.
- For debugging inside graph execution, the repo also provides graph-aware print helpers in `vllm_ascend.utils`, but those are developer diagnostics rather than part of the execution design.

## Related Files

- `vllm_ascend/platform.py`, mode normalization, platform hooks, and static graph wrapper selection.
- `vllm_ascend/compilation/acl_graph.py`, ACL graph wrapper, capture and replay cache, graph parameter containers, full graph update dispatch, and capture-failure guidance.
- `vllm_ascend/attention/attention_v1.py`, full graph attention parameter capture and update logic.
- `vllm_ascend/attention/mla_v1.py`, MLA (Multi-Head Latent Attention) specific full graph parameter capture and update logic.
- `vllm_ascend/attention/context_parallel/mla_cp.py`, context parallel MLA update path.

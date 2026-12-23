# Unified Memory Pool Validation

This page records the A2 validation of the unified memory pool implementation on
the `feature/unified-memory-pool` branch. The implementation combines the vLLM
UMBP lifecycle with the vLLM-Ascend PD shared pool and the Ascend HiSparse
worker.

## Validation scope

The validation covers two retrieval granularities and their lifecycle behavior.

| Capability | Evidence | Result |
| --- | --- | --- |
| Block retrieval and full-block load/store | Qwen3-4B producer and consumer run with Ascend UMBP and `host_tcp` MemCache | Passed |
| Cross-request and cross-batch prefix reuse | The second request reused three 128-token blocks in the same consumer batch | Passed |
| Stable unified block IDs | Unit tests and the A2 shared lifecycle probe use stable IDs in the `0..num_blocks-1` range | Passed |
| Tensor-row retrieval | `UnifiedMemoryPool.lookup_tensor_rows` returns the address and byte length for selected rows | Passed |
| HiSparse row H2D | The returned row addresses were passed to `AscendHiSparseBackend.swap_blocks_batch` and compared element by element | Passed |
| Shared KV cache across HiSparse workers | Two processes on A2 NPU 1 and NPU 2 mapped the same host KV region and accessed one shared block | Passed |
| Block recall and invalidation | The probe invalidated an old prefix mapping, recalled the block, and activated a new mapping | Passed |
| Sparse model execution | DeepSeek-V3.2 sparse MLA used `ASCEND_HISPARSE_INDEXER` and `ASCEND_SFA` | Passed with a random-weight model |

The implementation is based on these branch revisions.

- vLLM `review/hisparse-dp-host-pool` at `23a2535f9a`
- vLLM-Ascend `feature/unified-memory-pool`, with the current commit recorded in the handoff document

The final integration keeps the generic vLLM UMBP files at their baseline
contents. The Ascend connector, runtime adapter, tuple-cache worker, and
unified pool index are registered from `vllm_ascend.hisparse`. This keeps the
experimental pool behavior within the HiSparse integration boundary.

## Evidence from A2

### Block retrieval and prefix reuse

The Qwen3-4B experiment used one A2 NPU, `VLLM_KV_CACHE_LAYOUT=LBNHC`, and a
local `host_tcp` MemCache. The producer wrote three complete blocks from a
421-token prompt. The consumer log contained the following records.

```text
UMBP lookup result ... keys=[three same keys] group_hits={0: [True, True, True]} load_tokens=384
Ascend UMBP load start plans=3 objects=3
Ascend UMBP load complete plans=3 objects=3
E2E_kv_consumer_RESULT [{"prompt_tokens": 421, "text": " shared prefix"}, {"prompt_tokens": 424, "text": " second request"}]
E2E_kv_consumer_EXIT 0
```

`load_tokens=384` represents three 128-token blocks. The second request reused
the same complete prefix blocks in the same batch. The initial design stores
and restores complete blocks, with a partial tail discarded according to
`discard_partial_chunks`.

The local reproduction script is
`/data/disk1/machangwei/pd_pool_a2/umbp_e2e.py`.

### Unit and HiSparse operator tests

The unified memory pool unit test completed with the following result after the
review fixes.

```text
4 passed, 3 warnings in 6.33s
```

The A2 HiSparse operator and resolver tests completed with the following
results.

```text
tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse.py
tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_resolve_residency.py
28 passed, 51 skipped, 3 warnings in 45.82s

tests/e2e/pull_request/one_card/test_hisparse_int8.py
5 passed, 3 warnings in 34.86s

tests/e2e/pull_request/one_card/test_hisparse_int8_prolog.py
6 passed
```

These tests cover the Ascend resolver, resident and hot row handling, Host DMA
gather, INT8 indexer writes, top-k selection, refill, graph mode, invalidation,
and sparse attention integration.

### Shared KV cache, row H2D, and lifecycle

The probe at
`/data/disk1/machangwei/pd_pool_a2/umbp_hisparse_shared_lifecycle.py` starts two
processes on A2 NPU 1 and NPU 2. Each process creates its own
`UnifiedMemoryPool`, while both processes map the same shared host KV region.

The writer allocates block 1, writes known BF16 data, and publishes the
`shared-prefix` key. The reader obtains rows 0, 3, and 15 through
`lookup_tensor_rows`, passes their addresses to
`AscendHiSparseBackend.swap_blocks_batch`, and compares the copied NPU values
with the original data. The reader then requests recall. Both processes remove
the old prefix mapping, the old row lookup becomes invalid, and the reader
reacquires block 1 after the writer publishes the new contents.

The probe completed with this result.

```text
UMBPHISPARSE_SHARED_LIFECYCLE_RESULT PASS
```

This result covers shared host KV access, row-level H2D, block recall, stale
mapping invalidation, and block reuse across two HiSparse worker processes.

After moving the implementation into `vllm_ascend.hisparse`, the same probe was
rerun with the new import path and completed with the same result. The registry
loader also resolved the configured connector to
`vllm_ascend.hisparse.umbp_connector.HiSparseUnifiedMemoryPoolConnector`, and
the unified memory pool unit test completed with `4 passed, 3 warnings`.

### Long-duration DeepSeek sparse-attention soak

The repository now contains `tools/deepseek_hisparse_unified_pool_soak.py`. It
uses a two-layer random `DeepseekV32Config` model with
`DeepseekV32ForCausalLM`, sparse MLA, `HiSparseConnector`, prefix caching, and
the Ascend HiSparse indexer and SFA backends. Each iteration submits two
requests with the same 256-token prefix. Eight repeatable prefix patterns are
cycled across 1000 iterations.

The final A2 run completed 2000 DeepSeek sparse-attention requests.

```text
DEEPSEEK_HISPARSE_SOAK_PROGRESS iteration=1000 requests=2000 elapsed=72.72s
DEEPSEEK_HISPARSE_SOAK_RESULT PASS iterations=1000 requests=2000 prompt_tokens=[257] first_batch_latency=3.24s last_batch_latency=0.07s elapsed=72.72s
```

The model uses random weights and validates the sparse model execution path,
cross-request prefix reuse, and repeated HiSparse Host pool lifecycle.

After the PASS marker, the log recorded that the 0.1 GiB HiSparse Host pool
was unpinned. The process manager then emitted a force-kill warning for one
remaining EngineCore, while the main script exited with code 0. Graceful worker
shutdown remains a follow-up item.

### Long-duration shared lifecycle soak

The repository now contains `tools/hisparse_unified_pool_soak.py`. It runs two
workers on A2 NPU 1 and NPU 2 against one shared host KV mmap. The owner
alternates every iteration, so each cycle covers stable block ID reuse, prefix
binding, tensor-row H2D, recall, invalidation, and reacquisition.

The final A2 run completed 1000 iterations and 1000 row H2D operations.

```text
HISPARSE_UMBP_SOAK_WORKER role=writer iterations=1000 row_h2d=500 elapsed=34.05s
HISPARSE_UMBP_SOAK_WORKER role=reader iterations=1000 row_h2d=500 elapsed=33.48s
HISPARSE_UMBP_SOAK_RESULT PASS iterations=1000 row_h2d=1000
```

The full Qwen3-4B producer and consumer run was not repeated to completion
after the relocation. One A2 container lacked the driver version mount needed
by MemCache, and the second container failed in the Ascend Triton `get_arch`
runtime check before model startup. The earlier Qwen3-4B run remains evidence
for the original block transfer path. The post-relocation evidence covers
connector registration, unit behavior, and the shared HiSparse lifecycle probe.

### DeepSeek-V3.2 sparse attention

The DeepSeek experiment uses a two-layer random `DeepseekV32Config` model. It
retains `DeepseekV32ForCausalLM`, sparse MLA, the DeepSeek indexer, and the
Ascend sparse attention backends. The engine was configured with
`HiSparseConnector`, eager Host mirroring, a 0.1 GiB Host pool, and 128-token
blocks.

The startup log selected these backends.

```text
ASCEND_HISPARSE_INDEXER
ASCEND_SFA
```

The model generated two requests with 256 shared prefix tokens. The observed
markers were as follows.

```text
DSV32_HISPARSE_FIRST_TOKENS 258
DSV32_HISPARSE_FIRST_RESULT  t902 t902
DSV32_HISPARSE_SECOND_TOKENS 258
DSV32_HISPARSE_SECOND_RESULT  t904 t904
```

The first request took about 70.75 seconds. The second request completed in
about 0.06 seconds after reusing the shared prefix. The local scripts are
`/data/disk1/machangwei/pd_pool_a2/build_deepseek_v32_random.py` and
`/data/disk1/machangwei/pd_pool_a2/deepseek_v32_hisparse_prefix.py`.

Ascend SFA requires `index_topk` to be divisible by 128. An initial
`index_topk=32` configuration failed during startup. The final configuration
uses `index_topk=128` and completed the sparse model run.

## Implementation basis

The main implementation points are listed below.

- `vllm_ascend/hisparse/unified_memory_pool.py` provides stable block registration, block lookup, tensor-row lookup, invalidation, and reactivation.
- `vllm_ascend/hisparse/umbp_runtime.py` adapts the vLLM UMBP runtime to the Ascend PD shared pool.
- `vllm_ascend/hisparse/umbp_connector.py` keeps the Ascend UMBP connector inside the HiSparse integration boundary while reusing the upstream scheduler lifecycle.
- `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_layout.py` maps the supported compact layouts, including the token-major `LBNHC` and `BLNHC` views used by the A2 experiments.
- `vllm_ascend/hisparse/worker.py` registers HiSparse tensor layouts and resolves selected rows through the unified memory pool.
- The vLLM UMBP worker keeps decode D2H at complete-block granularity for the initial implementation.

## Current limits

The following items remain outside this validation result.

- Decode D2H at tensor-row granularity has not been implemented.
- The production HiSparse top-k gather kernel has not yet consumed addresses returned by the unified pool directly in the full model path.
- The DeepSeek model run uses random weights and validates execution paths, prefix reuse, and memory lifecycle behavior. Official DeepSeek-V3.2 weights, accuracy, and full-scale performance remain to be tested.
- Full multi-DP model serving, cross-node `device_rdma`, eviction pressure, and cross-node object access remain to be tested.
- The CPU foundation test suite had one failure caused by the selected vLLM baseline's older `get_hisparse_kv_cache_config` signature. The failure is an interface mismatch between the baseline and the current vLLM-Ascend test call.

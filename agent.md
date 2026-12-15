# Agent Handoff: Kimi K3.1 PD Layerwise HiSparse Feature Stack

> **Note for reviewers**: This file records the development configuration, resolved Ascend A5 findings, and completed verification evidence so follow-up agents or contributors can reproduce or extend this work seamlessly. Remove this file before final merge if maintainers prefer not to keep handoff notes in the repository root.

## 1. Objective & Target Feature Matrix

Adapt **Kimi K3.1** (hybrid DSA + KDA, Model Runner V2, building on `#23038`) on `vllm-ascend` `main` (`436408e`) for full feature stacking:

| Side | Features | Parallelism | Connectors |
| --- | --- | --- | --- |
| **Prefill (P)** | Layerwise KV pooling + native CPU KV offload + PD Layerwise Push | `PP + DCP + PCP` | `MultiConnector([MooncakeConnectorV2(use_layerwise=True, transfer_backend="memfabric"), AscendStoreConnector(use_layerwise=True, backend="memcache"), OffloadingConnector])` |
| **Decode (D)** | HiSparse (`HybridSFAHiSparseLayout`) + PD Layerwise Push consumer | `DP + TP` | `MultiConnector([HiSparseConnector, MooncakeConnectorV2(use_layerwise=True, transfer_backend="memfabric")])` |

### 8-Card Ascend A5 Verification Split

Because a single A5 server has 8 NPUs, E2E verification is split into complementary topologies covering every target feature and parallelism axis:

- **Phase 1 (4 cards, D standalone)**: `D(DP=2, TP=2, HiSparse)` on NPUs `4,5,6,7`.
- **Phase 2A (4P + 4D, PD Layerwise Push)**: `P(PP=2, TP=2, DCP=2)` + `D(DP=2, TP=2, HiSparse)`.
- **Phase 2B (4P + 4D, PD Layerwise Push)**: `P(PP=2, TP=1, PCP=2)` + `D(DP=2, TP=2, HiSparse)`.
- **Phase 3A / 3B (4P + 4D, full 3-connector stack)**: Phase 2A / 2B plus P-side `AscendStoreConnector(use_layerwise=True, backend="memcache")` + `OffloadingConnector` (including a `4,562`-token long-sequence run exceeding both the `2,944` HMA logical block size and the `2,048` HiSparse device buffer size).
- **Phase 4 (8 cards, P standalone full 4D parallelism)**: `P(PP=2, PCP=2, TP=2, DCP=2)` + `AscendStoreConnector(use_layerwise=True, backend="memcache")` + `OffloadingConnector` (including `4,942`-token full-block store, `/reset_prefix_cache`, and reload).

## 2. Completed Code Changes

Branch: `feat/kimi-k31-pd-hisparse-stack` (base `436408e`).

| File | Summary of Change |
| --- | --- |
| `vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py` | Allow 0+ device-resident `MambaSpec` / `LegacyMambaSpec` groups in `validate_hisparse_pd_config`; unpack HiSparse raw `[B, 1, 1, C]` KDA page tensors into per-state views in `_HiSparseDestinationCaches._prepare_destination_caches`; allow `self.dcp_size > 1` (covers both P-DCP and P-PCP since `get_dcp_group().world_size == pcp_size * dcp_size`) in `_MemFabricPushWorker._get_remote_metadata` with `_check_p_dcp_d_hisparse_push_constraint`; use `owned_block_indices` in `_push_pages` and `_append_page_writes` so interleaved DCP/PCP blocks clip only true global head/tail partial pages. |
| `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py` | Add optional `owned_block_indices: np.ndarray | None = None` to `LayerTransferRequest` and helper `_map_push_blocks_with_indices` while preserving the existing `map_push_blocks` contract. |
| `vllm_ascend/models/kimi_k3/cache_reuse.py` | Define `KIMI_K31_CACHE_REUSE_POLICY` covering `AscendMLAAttentionSpec`, `MLAAttentionSpec`, `AscendSFAIndexerCacheSpec`, and `MambaSpec` for `("memcache", "mooncake")`. |
| `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/cache_planner.py` | Register `"kimi_k31"` in `CACHE_REUSE_POLICIES` and fall back from `hf_text_config.model_type` to `hf_config.model_type` in `get_cache_reuse_policy`. |
| `vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/offloading_connector.py` | Add `_try_coalesce_adjacent_parts` to merge adjacent same-storage component views (e.g., DCP-replicated packed C8 `(k, scale)` indexer caches with `factor > 1`) into one contiguous block view; accept both `list` and `tuple` for `MambaSpec` caches; override `set_xfer_handshake_metadata_pp_aware` as a no-op (matching `AscendStoreConnector`) so worker-local CPU offloading composes with PP-disaggregated PD connectors inside `MultiConnector`. |
| `vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py` | Explicitly reject combining rotating `layerwise_num_shared_buffers` with step-level `OffloadingConnector` while allowing non-rotating `use_layerwise=True` + `OffloadingConnector` + PD Push to compose cleanly. |
| `vllm_ascend/worker/v2/utils.py` | Slice `kv_cache[::hisparse_block_stride]` in `AscendV2KVBlockZeroer.__init__` when `hisparse_block_stride > 1`, fixing an A5 startup crash (`AssertionError: 967573 kernel blocks is not a multiple of 8960 logical blocks`) and avoiding out-of-stride zeroing of shared HiSparse slabs. |
| `vllm_ascend/patch/worker/patch_hisparse_runtime.py` & `vllm_ascend/patch/worker/__init__.py` | Patch `update_hisparse_residency` to stage `(2 + num_groups, N)` instead of `(N, 2 + num_groups)` so `values[0]`, `values[1]`, and `values[2:]` are contiguous on Ascend NPU, fixing a concurrent multi-request (`N >= 2`) `aclnnIndexPutImpl` SIGSEGV on HiSparse decode workers. |
| `tests/ut/distributed/kv_transfer/kv_p2p/test_hisparse_pd.py` | Added 4 unit tests (hybrid Mamba validation, TP0/TP1 raw strided KDA unpacking, P-DCP metadata/constraint checks, byte-level DCP interleaved partial-page push for packed and split KV). |
| `tests/ut/distributed/kv_transfer/test_kimi_k31_feature_stack.py` | Added 6 unit tests (Kimi K3.1 reuse policy + planner, adjacent packed DCP C8 indexer coalescing, MultiConnector rotating-buffer rejection, `AscendV2KVBlockZeroer` HiSparse stride slicing, contiguous HiSparse residency update patch, `AscendOffloadingConnector` PP handshake no-op). |

## 3. Runtime Environment & Configuration

> Host addresses and login credentials are intentionally excluded from git and must be provided externally.

### Container & Editable Setup

- **Image**: `swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261212-r295`
- **Dev container name**: `kimi-k31-feat-a5`
- **Key package versions**: Python `3.12.13`, `vllm 0.34.0` (editable at `/vllm-workspace/vllm`, commit `62d4bc3`), `memcache_hybrid 1.5.0`, `memfabric_hybrid 1.5.0`, `mooncake-transfer-engine-npu 0.3.14.post1`.
- **Editable repo path in container**: `/home/kimi_k31_dev/vllm-ascend`
- **Custom ops note**: Prebuilt `.so` files and the entire `_cann_ops_custom/` directory (including `.json` and `.o` metadata) were copied from `/vllm-workspace/vllm-ascend/vllm_ascend/` into `/home/kimi_k31_dev/vllm-ascend/vllm_ascend/` and installed via `COMPILE_CUSTOM_KERNELS=0 pip install --no-build-isolation --no-deps -e .`.
- **Persistent compilation caches**:
    - `TRITON_CACHE_DIR=/home/kimi_k31_dev/triton_cache`
    - `TORCH_EXTENSIONS_DIR=/home/kimi_k31_dev/torch_ext` (`indexer_quant_cache.so` compiled and cached).

### Pruned 8-Layer Dummy Model Config

Full Kimi K3.1 weights are ~1.4 TB (> 768 GB total 8-card A5 HBM). Functional verification uses `/home/kimi_k31_dev/kimi_k31_pruned8` with `--load-format dummy --dtype bfloat16`:

- Hybrid layer layout preserved: `num_hidden_layers=8`, `dsa_layers=[4, 8]`, `kda_layers=[1, 2, 3, 5, 6, 7]`, `attn_res_block_size=4`, `num_experts=32`, `num_experts_per_token=8`, `vt_num_hidden_layers=2`.
- Quantization index files (`quant_model_description.json`, `quant_model_weights.safetensors.index.json`) omitted for `--load-format dummy`.

### Verified Ascend A5 Launch Requirements

1. **FP8 C8 Indexer required on both P and D**:
    - P side: `--attention-config '{"indexer_kv_dtype": "fp8"}'`
    - D side: `--attention-config '{"indexer_kv_dtype": "fp8", "hisparse_config": {"device_buffer_size": 2048}}'`
    - Reason: Kimi K3.1 sharded DCP requires the native C8 QLI path (`indexer.py`), and A5 C8 V2 indexer kernels require FP8 E4M3 (`device_op.py`).
2. **Omit `--cp-kv-cache-interleave-size`**:
    - Kimi K3.1 hybrid KDA/DSA HMA upgrades the logical block size from `128` to `2944`. Omitting the flag lets `vllm_ascend` auto-resolve interleave size to `2944`.
3. **D-side `MultiConnector` ordering**:
    - `HiSparseConnector` **must** precede `MooncakeConnectorV2` (`validate_hisparse_pd_order`).
4. **Do not force `VLLM_KV_CACHE_LAYOUT=HND` on D**:
    - HiSparse hybrid mixed page sizes require block-outermost `BLHNC` (selected automatically when `VLLM_KV_CACHE_LAYOUT` is unset).
5. **Single-node A5 HCCL & MemFabric settings**:
    - Set `HCCL_OP_EXPANSION_MODE=AIV` and `HCCL_USE_NET_LAYER=0` (disables broken single-node `Proto=4` UB fallback on large `HcclAllGather`, passing `4 MiB+` collectives cleanly).
    - Set `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False` with `"memfabric_transfer_protocol": "sdma"` for single-node A5 MemFabric push (avoids VMM `ExportVmmShareName` `ret=8` and single-node `device_urma` link degradation).
    - Set `"ock.mmc.local_service.protocol": "device_sdma"` for single-node `SingleNodeMemcacheManager`.
6. **Environment hygiene**:
    - Source CANN, ATB, and `_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash`.
    - Set `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`, `ASCEND_BUFFER_POOL=0:0`, `HCCL_BUFFSIZE=1024`, and disjoint `HCCL_NPU_SOCKET_PORT_RANGE` / `HCCL_IF_BASE_PORT` between P and D.

## 4. Verification Results (All Passed)

| Check / Phase | Status | Evidence / Notes |
| --- | --- | --- |
| CPU Unit Tests (`test_hisparse_pd.py`, `test_kimi_k31_feature_stack.py`, `test_ascend_multi_connector.py`, `kv_offload/native/`, `mooncake/`, `tests/ut/worker/v2/`) | **PASS** | `2,413 passed, 6 skipped, 0 failed` in `34.52s` inside `kimi-k31-feat-a5`. |
| Repo Lint Hooks (`check_logger`, `check_forbidden_imports`, `check_boolean_context_manager`, `check_python_src_init`, `check_long_functions`, 120-char limit) | **PASS** | All passed cleanly (`0` lines > 120 chars). |
| **Phase 1**: D standalone (`DP=1, TP=2 + HiSparse` & `DP=2, TP=2 + HiSparse`) | **PASS** | Booted in `72s` (`TP=2`) and `92s` (`DP=2, TP=2`); 4/4 completions succeeded. Confirmed `AscendV2KVBlockZeroer` fix on A5. |
| **Phase 2A**: `4P(PP=2,TP=2,DCP=2) + 4D(DP=2,TP=2,HiSparse)` PD Layerwise Push | **PASS** | 4/4 requests (warmup + 3 concurrent) succeeded in `2m01s`. Uncovered and verified `patch_hisparse_runtime.py` fix for concurrent multi-request `aclnnIndexPutImpl` SIGSEGV. |
| **Phase 2B**: `4P(PP=2,TP=1,PCP=2) + 4D(DP=2,TP=2,HiSparse)` PD Layerwise Push | **PASS** | 4/4 requests (warmup + 3 concurrent) succeeded in `2m07s`. |
| **Phase 3A**: `4P(PP=2,TP=2,DCP=2)` + 3-connector stack (PD + MemCache Layerwise + Offload) + `4D(DP=2,TP=2,HiSparse)` | **PASS** | Short suite: 4/4 requests succeeded in `2m07s` (D external prefix cache hit `98.0%–98.9%`). Long-sequence (`4,562` tokens > `2,944` HMA block and > `2,048` HiSparse device buffer): 2/2 requests succeeded across `/reset_prefix_cache` in `2m33s` (`39.1 MB` / 12 transfers stored in `AscendOffloadingConnector`, D `100.0%` external prefix cache hit, `0.5%` HiSparse host KV cache usage). Uncovered and verified `AscendOffloadingConnector.set_xfer_handshake_metadata_pp_aware`. |
| **Phase 3B**: `4P(PP=2,TP=1,PCP=2)` + 3-connector stack + `4D(DP=2,TP=2,HiSparse)` | **PASS** | 4/4 requests (warmup + 3 concurrent) succeeded in `2m13s`. |
| **Phase 4**: `8P(PP=2,PCP=2,TP=2,DCP=2)` + MemCache Layerwise Pool + CPU Offload | **PASS** | Prefill suite (`121` and `4,942` tokens + `/reset_prefix_cache` + reload) succeeded in `1m49s` (`93.9 MB` / 56 transfers stored in `AscendOffloadingConnector` in `3.4 ms`, MemCache DRAM blobs allocated). |

## 5. Remaining Pre-Merge Items

1. Multi-node 16-card E2E (`8P(PP+PCP+TP+DCP)` + `8D(DP+TP+HiSparse)` simultaneously) once a 2-node interconnected A5 environment is available.
2. Confirm CI checks (`ruff`, `mypy`, and A3/A5 pipelines) on PR `#26281` and remove `agent.md` before merge if requested by maintainers.

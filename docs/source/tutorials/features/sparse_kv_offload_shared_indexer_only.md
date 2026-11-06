# Sparse KV Offload: offload_shared_indexer_only (layered-indexer models such as GLM-5.2)

## Background and motivation

Sparse KV offload places the main MLA KV cache in a host DRAM pool. During
decode, the fused `npu_fused_sparse_attention_overlap` operator attends the
top-k selection while onboarding missed rows from the host pool **inside the
attention kernel** (host reads in the critical path). This enlarges the
schedulable KV capacity, but the miss-row onboarding degrades TPOT.

For **full/shared layered-indexer** models such as GLM-5.2 (the
`indexer_types` field marks *full* layers that compute the top-k and *shared*
layers that directly reuse the top-k of the full layer in their group), this
optimization introduces `sparse_kv_offload_config.offload_shared_indexer_only`
(it requires the `use_fused_overlap` path - on this branch the fused overlap
operator is the only fused decode pipeline):

- **Full (indexer-owner) layers are not offloaded**: their KV stays resident
  in the NPU paged caches, and their decode write and attention paths are
  identical to the non-offload flow (no miss onboarding, no D2H). Owners with
  shared members still drive their group's external LRU plan so the group
  reuses the selection; singleton owners fall back to the standard
  lightning-indexer flow unchanged.
- **Shared layers stay offloaded** (miss handling follows `miss_onboard_mode`):
    - `miss_onboard_mode=side_stream`: right after the group owner's attention
      forward, the whole group's miss onboarding is issued on a **side
      stream**, hidden behind the owner's attention + MoE compute. The owner
      first runs the plan-owner member's external LRU plan early on
      `fused_plan_stream` (the same planner the fused path already uses
      asynchronously), mirrors the miss plan to NPU and broadcasts it across
      TP; then one `npu_lim_copy_descriptors` (`aclnnLimCopyDescriptors`)
      launch per member pre-copies all misses from the shared host pool into
      that member's selection buffer entirely in-kernel. Each member waits
      only on its own completion event, so the fused overlap operator finds
      every top-k row already resident - the host-pool reads leave the
      attention critical path. When the operator is not registered in the
      installed `vllm_ascend_C` build, the path automatically falls back to
      `inline` behavior.
    - `miss_onboard_mode=inline` (default): the fused overlap operator reads
      the host pool directly inside the kernel according to the external
      plan - no pre-copy needed.

Compared with offloading every layer, the offloaded amount drops from 78 to
57 layers (GLM-5.2: 21 full + 57 shared). The DRAM pool and the selection
buffers shrink accordingly, while the NPU side gains 21 layers of paged
caches (their `store_on_host=False` specs count against the standard NPU
budget automatically).

## Configuration

```json
{
  "sparse_kv_offload_config": {
    "enabled": true,
    "use_fused_overlap": true,
    "offload_shared_indexer_only": true,
    "miss_onboard_mode": "side_stream",
    "topk_buffer_size": 4096,
    "dram_size_per_dp_GB": 256
  }
}
```

- `offload_shared_indexer_only` selects which layers are offloaded (all
  layers vs. shared layers only); it requires `use_fused_overlap=true`.
- `miss_onboard_mode` selects how miss KV rows are copied:
    - `inline` (default): handled inside the fused overlap operator; no side
      stream.
    - `side_stream`: side-stream group pre-copy via `npu_lim_copy_descriptors`;
      requires `offload_shared_indexer_only=true` and a `vllm_ascend_C` build
      that registers the operator (Atlas A3 / ascend910_93).

No additional environment variables are introduced.

## Implementation notes

Only the V1 model runner supports sparse KV offload on this branch, so the
wiring is v1-only. The fused overlap operator remains the decode attention
path whenever the offload is enabled with `use_fused_overlap=true`.

- `vllm_ascend/ascend_config.py`: adds `offload_shared_indexer_only` /
  `miss_onboard_mode` and their validation (shared-only requires
  `use_fused_overlap`; `side_stream` requires shared-only).
- `vllm_ascend/worker/model_runner_v1.py`:
    - `_bind_sparse_offload_layer_groups` (after model load): binds attention
      layer names from the forward context (no in-tree model passes
      `layer_name` into the attention impl), classifies MTP layers, builds
      the shared-indexer groups from the shared `topk_indices_buffer`
      identity and registers `_lim_share_members`.
    - Full layers get `store_on_host=False` in the MLA attention spec (their
      paged caches count against the NPU budget; allocation and reshaping
      take the standard branches).
    - Passes the full-resident layer list to the manager and configures the
      group topology for side-stream onboarding.
- `vllm_ascend/attention/sfa_kv_offload.py`:
    - Full layers run `exec_kv` / attention through the standard base-class
      path (with SP-padding of dummy top-k rows for sequence-parallel MoE).
    - Owners with shared members launch the group's side-stream pre-copy at
      their attention forward, right after the indexer filled the shared
      top-k buffer.
    - Shared-layer attention waits on the member's group event before
      injecting the current token. The decode D2H of new KV follows the
      standard per-layer `offload_new_kv` commit.
- `vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py`:
    - Registers only the offloaded layers (shared + MTP) and publishes the
      full layers' HBM paged-cache base addresses for direct PD pull writes.
    - `configure_fs_groups`: side stream + events + the deployment-constant
      `params` tensor (`block_size`, capacity, miss stride, `kv_lora_rank`,
      `qk_rope_head_dim`, row capacity), all created before graph capture.
      The model's head dims are validated against the kernel's UB staging
      capacity so an unsupported MLA layout fails at startup instead of
      copying the wrong byte ranges.
    - `launch_fs_group_onboard`: runs the plan-owner member's external LRU
      plan early on `fused_plan_stream`, mirrors the miss plan and the
      logical->physical row map to NPU (broadcast from TP0), folds the row
      map into linear destination slots, rewrites the per-step
      `active_geometry` tensor (`[active_rows, block_table_width]`) and
      launches one `npu_lim_copy_descriptors` per member.
      `active_rows` bounds the kernel's row loop to the current batch, so
      stale miss counts left beyond the live rows by an earlier, larger step
      are never read (no explicit zeroing is needed), and
      `block_table_width` is the live block-table row stride, so it stays
      correct even when the engine reserves encoder tokens.
- `csrc/attention/lim_copy_descriptors/`: the AscendC pre-copy kernel
  (grid-stride over the flattened (row, miss-slot) space, double-sided
  bounds checks for graph-replay safety, depth-2 UB staging overlap).
  Registered in `csrc/torch_binding*.cpp` and `csrc/build_aclnn.sh`
  (ascend910_93).
- `vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/`: the PD pull
  targets full layers at their rank-local HBM paged caches (every rank pulls
  the full contributor block list, no D-TP split), while shared layers keep
  pulling into the TP-shared host pool with the existing D-TP split.

## Status and verification

The Python framework (layer split, group runtime, runner wiring, PD pull)
and the operator sources are complete. The following require NPU access and
are pending hardware verification:

- compiling `vllm_ascend_C` with the new `lim_copy_descriptors` op;
- functional correctness of the pre-copy kernel addressing (the kernel is
  ported from the newer branch and adapted to the selection-buffer layout);
- whether the fused overlap kernel skips its inline host-pool reads when the
  plan marks every selected token resident (correctness is guaranteed either
  way - an inline re-copy of the same rows is idempotent - but the TPOT win
  depends on it);
- end-to-end TPOT/throughput/memory benchmarks on the fused_overlap base.

## Known limitations

- Requires the fused overlap path (`use_fused_overlap=true`); model runner
  V2 is not supported by sparse KV offload on this branch.
- `miss_onboard_mode=side_stream` requires `offload_shared_indexer_only=true`
  and a rebuilt `vllm_ascend_C` (falls back to `inline` otherwise).
- Keeping full layers resident raises the NPU memory cost per KV block, so
  the schedulable block count drops for the same device memory; trade
  batch/context capacity against TPOT as needed.

## PD transfer backends

- `SfaRemoteD2HConnector` (memfabric pull): supported since the first port;
  full-resident layers pull into rank-local HBM paged caches
  (`per_rank_dest` routing, no D-TP split).
- `MooncakeConnectorV1` (transfer_backend=memfabric): supported as of the
  share_only adaptation. On the decode consumer, shared layers keep their
  Host-pool GVA READ destinations while full-resident layers fall through to
  the normal per-rank NPU paged-cache registration — for MLA
  (`num_kv_heads == 1`) every D-TP rank already performs a full replicated
  pull, which is exactly the per-rank semantics share_only needs. The only
  deployment delta is adding `"offload_shared_indexer_only": true` to the
  decode side's `sparse_kv_offload_config`; the prefill side (no sparse
  offload) is unchanged.

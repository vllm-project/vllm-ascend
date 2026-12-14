# Triton operators

## Published references

The suffix speculator uses four overrides in `spec_decode/`. Each link below
describes one launch interface. Internal lookup and marker clearing stay
with the operation that invokes them.

| Callable | Responsibility |
| --- | --- |
| [`launch_suffix_finalize`](launch_suffix_finalize.md) | Choose a continuation and fill the draft token slots. |
| [`launch_suffix_ingest`](launch_suffix_ingest.md) | Index completed responses in the suffix corpus. |
| [`launch_suffix_local_scan`](launch_suffix_local_scan.md) | Find matching suffixes in request history. |
| [`launch_suffix_observe`](launch_suffix_observe.md) | Update acceptance statistics for suffix drafts. |

## Classification by function

This inventory covers the callables reviewed for migration. A classification
does not imply a published page. Follow a name to its implementation and the
adjacent link to a production consumer or binding. Paths start at
`vllm_ascend/`. **Review** flags a wrapper outside `ops/triton/`. Check whether
it owns a launch or delegates to an existing wrapper before moving code.

Use the [organization guide](../../contribution/triton_organization.md)
to classify another operation. The [package inventory](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/README.md)
also lists modules, utilities and descriptions awaiting migration.

### Activation and quantization

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`swiglu_quant`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/activation/swiglu_quant.py) | `ops/triton/activation/swiglu_quant.py` | [`quantization/methods/w8a8/w8a8_dynamic.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py) |
| [`swiglustep_forward_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/activation/swiglustep.py) | `ops/triton/activation/swiglustep.py` | [`ops/activation.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/activation.py) |
| [`turboquant_finalize`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/turboquant_finalize.py) | `ops/triton/turboquant_finalize.py` | [`quantization/methods/kv_cache/turboquant/latent.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/quantization/methods/kv_cache/turboquant/latent.py) |

### Context parallelism

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`copy_pcp_kv_cache`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/pcp_kv_cache.py) | `ops/triton/pcp_kv_cache.py` | [`attention/sfa_v1.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/sfa_v1.py) |
| [`dcp_a2a_fused`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/dcp/dcp_a2a.py) | `ops/triton/dcp/dcp_a2a.py` | [`attention/context_parallel/common_cp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/context_parallel/common_cp.py) |
| [`fused_dcp_lse_combine`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/dcp/dcp_a2a.py) | `ops/triton/dcp/dcp_a2a.py` | [`attention/context_parallel/mla_cp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/context_parallel/mla_cp.py) |
| [`pack_dcp_output_lse`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/dcp/dcp_a2a.py) | `ops/triton/dcp/dcp_a2a.py` | [`ops/triton/dcp/dcp_a2a.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/dcp/dcp_a2a.py) |
| [`sfa_dcp_merge.fused_merge`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/dcp/sfa_dcp_merge.py) | `ops/triton/dcp/sfa_dcp_merge.py` | [`ops/triton/dcp/sfa_dcp_exchange.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/dcp/sfa_dcp_exchange.py) |

### Embedding and convolution

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`lookup`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/ple_lookup.py) | `ops/triton/qwen4_exp/ple_lookup.py` | [`models/qwen4_exp/ple_embedding.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ple_embedding.py) |
| [`lookup_quantized`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/ple_lookup_quantized.py) | `ops/triton/qwen4_exp/ple_lookup_quantized.py` | [`models/qwen4_exp/ple_embedding.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ple_embedding.py) |
| [`ple_conv_decode`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton_ple.py) | **Review** `ops/triton_ple.py` | [`models/qwen4_exp/ple.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ple.py) |
| [`ple_conv_prefill`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton_ple.py) | **Review** `ops/triton_ple.py` | [`models/qwen4_exp/ple.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ple.py) |
| [`ple_conv_spec`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton_ple.py) | **Review** `ops/triton_ple.py` | [`models/qwen4_exp/ple.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ple.py) |

### Expert routing

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`route_experts`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/deepseek_expert_pool.py) | `ops/triton/deepseek_expert_pool.py` | [`distributed/expert_transfer/dspark_expert_pool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/expert_transfer/dspark_expert_pool.py) |

### KV addressing and cache writes

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`AscendBlockTables.compute_slot_mappings`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/block_table.py) | **Review** `worker/v2/block_table.py` | [`patch/worker/patch_block_table.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/patch/worker/patch_block_table.py) |
| [`remap_index_slots`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/msa/remap_index_slots.py) | `ops/triton/msa/remap_index_slots.py` | [`models/minimax_m3/msa_m3.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/minimax_m3/msa_m3.py) |
| [`scatter_k_scales`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mxfp_k_scale.py) | `ops/triton/mxfp_k_scale.py` | [`attention/attention_c8_mxfp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_c8_mxfp.py) |
| [`scatter_kv_payload`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qfa_kv_scatter.py) | `ops/triton/qfa_kv_scatter.py` | [`attention/attention_int8_gqa.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/attention_int8_gqa.py) |
| [`scatter_mxfp4_cache`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/msa/msa_m3_mxfp4_cache.py) | `ops/triton/msa/msa_m3_mxfp4_cache.py` | [`models/minimax_m3/ops/msa_m3_mxfp4.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/minimax_m3/ops/msa_m3_mxfp4.py) |
| [`store_indexer_key_scale`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/sfa_indexer_store.py) | `ops/triton/sfa_indexer_store.py` | [`attention/indexer.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/indexer.py) |
| [`try_qsa_compress_groups_norm_rope_store`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/qsa_compressed_cache.py) | `ops/triton/qwen4_exp/qsa_compressed_cache.py` | [`models/qwen4_exp/qsa.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/qsa.py) |

### Key pooling

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`build_keypool_metadata`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/glm5_next_cann_keypool.py) | `ops/triton/glm5_next_cann_keypool.py` | [`attention/indexer_kpool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/indexer_kpool.py) |
| [`build_tail_inputs`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/glm5_next_cann_keypool.py) | `ops/triton/glm5_next_cann_keypool.py` | [`attention/indexer_kpool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/indexer_kpool.py) |
| [`glm5_next_kpool_tail_compress_and_write_cache_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/glm5_next_kpool_tail_compress.py) | `ops/triton/glm5_next_kpool_tail_compress.py` | [`models/glm5next/sparse_attn_indexer_kpool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5next/sparse_attn_indexer_kpool.py) |
| [`pack_keypool_indices`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/glm5_next_cann_keypool.py) | `ops/triton/glm5_next_cann_keypool.py` | [`attention/indexer_kpool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/indexer_kpool.py) |
| [`prepare_nonempty_keypool_inputs`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/prepare_nonempty_keypool_inputs.py) | `ops/triton/prepare_nonempty_keypool_inputs.py` | [`ops/cann_keypool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/cann_keypool.py) |
| [`write_keypool_caches`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/glm5_next_cann_keypool.py) | `ops/triton/glm5_next_cann_keypool.py` | [`attention/indexer_kpool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/indexer_kpool.py) |

### Linear algebra and reductions

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`linear_persistent`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/matmul.py) | `ops/triton/batch_invariant/matmul.py` | [`ops/triton/batch_invariant/matmul.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/matmul.py) |
| [`lora_linear`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/lora/lora_ops.py) | **Review** `lora/lora_ops.py` | [`lora/punica_npu.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/lora/punica_npu.py) |
| [`matmul_persistent`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/matmul.py) | `ops/triton/batch_invariant/matmul.py` | [`ops/triton/batch_invariant/matmul.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/matmul.py) |
| [`mean_dim`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/mean.py) | `ops/triton/batch_invariant/mean.py` | [`ops/triton/batch_invariant/mean.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/mean.py) |

### Logit diagnostics

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`get_num_nans`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/metrics/num_nans.py) | `ops/triton/metrics/num_nans.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |

### Normalization and rotary encoding

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`fused_add_rms_norm_cast`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/fused_add_rms_norm.py) | `ops/triton/step5/fused_add_rms_norm.py` | [`models/step5/model.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/model.py) |
| [`fused_eh_norm`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/linearnorm/fused_eh_norm.py) | `ops/triton/linearnorm/fused_eh_norm.py` | [`models/glm5next/mtp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5next/mtp.py) |
| [`fused_indexer_qkz_norm_rope`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py) | `ops/triton/step5/indexer_qkz_norm_rope.py` | [`models/step5/model.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/model.py) |
| [`fused_qknorm_rope`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/fused_qknorm_rope.py) | `ops/triton/step5/fused_qknorm_rope.py` | [`models/step5/model.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/model.py) |
| [`kimi_pixel_norm_lut`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/kimi_pixel_norm.py) | `ops/triton/kimi_pixel_norm.py` | [`ops/kimi_pixel_norm.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/kimi_pixel_norm.py) |
| [`l2norm_fwd`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/fla/l2norm.py) | `ops/triton/fla/l2norm.py` | [`ops/triton/fla/chunk.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/fla/chunk.py) |
| [`minimax_qknorm_rope_cache`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/msa/minimax_qknorm_rope_cache.py) | `ops/triton/msa/minimax_qknorm_rope_cache.py` | [`models/minimax_m3/minimax_m3.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/minimax_m3/minimax_m3.py) |
| [`rms_norm`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/rmsnorm.py) | `ops/triton/batch_invariant/rmsnorm.py` | [`ops/triton/batch_invariant/rmsnorm.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/batch_invariant/rmsnorm.py) |
| [`rope_forward_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/rope.py) | `ops/triton/rope.py` | [`models/qwen4_exp/input_adapter.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/input_adapter.py) |
| [`rope_forward_triton_siso`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/rope.py) | `ops/triton/rope.py` | [`attention/indexer.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/indexer.py) |
| [`split_qkv_rmsnorm_rope_vnorm_impl`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope_vnorm.py) | `ops/triton/linearnorm/split_qkv_rmsnorm_rope_vnorm.py` | [`ops/triton/linearnorm/split_qkv_rmsnorm_rope_vnorm.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope_vnorm.py) |
| [`triton_q_rms`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/rms_norm.py) | `ops/triton/rms_norm.py` | [`device/device_op.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/device/device_op.py) |
| [`triton_qsa_rmsnorm_mrope`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/linearnorm/qsa_rmsnorm_mrope.py) | `ops/triton/linearnorm/qsa_rmsnorm_mrope.py` | [`ops/triton/linearnorm/qsa_rmsnorm_mrope.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/linearnorm/qsa_rmsnorm_mrope.py) |
| [`triton_split_qkv_rmsnorm_mrope`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py) | `ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py` | [`ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py) |

### Recurrent state and linear attention

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`compact_conv_state`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/compact_conv_state.py) | `ops/triton/mamba/compact_conv_state.py` | [`attention/recoverssm_gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/recoverssm_gdn.py) |
| [`compute_aligned_state_indices`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/aligned_indices.py) | `ops/triton/mamba/aligned_indices.py` | [`patch/worker/patch_mamba_utils.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/patch/worker/patch_mamba_utils.py) |
| [`copy_conv_state`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/kda/conv_state.py) | `ops/triton/kda/conv_state.py` | [`models/glm5next/ops/causal_conv1d.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5next/ops/causal_conv1d.py) |
| [`fused_gdn_gating_patch`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/fused_gdn_gating.py) | `ops/triton/fused_gdn_gating.py` | [`device/device_op.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/device/device_op.py) |
| [`fused_gdn_prepare`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/fla/fused_gdn_prepare.py) | `ops/triton/fla/fused_gdn_prepare.py` | [`attention/gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/gdn.py) |
| [`fused_qkvzba_split_reshape_cat`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/fla/fused_qkvzba_split_reshape.py) | `ops/triton/fla/fused_qkvzba_split_reshape.py` | [`attention/gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/gdn.py) |
| [`gather_initial_states`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/state_ops.py) | `ops/triton/mamba/state_ops.py` | [`models/glm5next/ops/kda.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5next/ops/kda.py) |
| [`gather_ssm_states`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/state_index.py) | `ops/triton/mamba/state_index.py` | [`attention/gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/gdn.py) |
| [`gdn_recoverssm_commit`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/gdn/gdn_recoverssm_commit.py) | `ops/triton/gdn/gdn_recoverssm_commit.py` | [`attention/recoverssm_gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/recoverssm_gdn.py) |
| [`gdn_recoverssm_verify`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py) | `ops/triton/gdn/gdn_recoverssm_verify.py` | [`attention/gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/gdn.py) |
| [`GDNGraphStateUpdater.apply`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/graph_state.py) | `ops/triton/mamba/graph_state.py` | [`worker/v2/model_states/mamba_hybrid.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/model_states/mamba_hybrid.py) |
| [`kda_recoverssm_verify`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/kda/recoverssm.py) | `ops/triton/kda/recoverssm.py` | [`models/glm5next/kda.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5next/kda.py) |
| [`KDARecoverSSMCommitContext.commit`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/kda/recoverssm.py) | `ops/triton/kda/recoverssm.py` | [`models/kimi_k3/recoverssm_metadata.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/kimi_k3/recoverssm_metadata.py) |
| [`lightning_attention_npu`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/lightning_attn.py) | `ops/triton/mamba/lightning_attn.py` | [`ops/triton/mamba/lightning_attn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/lightning_attn.py) |
| [`materialize_cached_gdn_decode`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/cached_decode.py) | `ops/triton/mamba/cached_decode.py` | [`attention/gdn_attn_builder.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/gdn_attn_builder.py) |
| [`prepare_commit_plan`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/prepare_commit_plan.py) | `ops/triton/mamba/prepare_commit_plan.py` | [`attention/recoverssm_gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/recoverssm_gdn.py) |
| [`prepare_gdn`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/gdn_prepare.py) | `ops/triton/mamba/gdn_prepare.py` | [`attention/gdn_attn_builder.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/gdn_attn_builder.py) |
| [`scatter_ssm_states_`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/state_index.py) | `ops/triton/mamba/state_index.py` | [`attention/gdn.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/gdn.py) |
| [`torch.ops.vllm.kda_state_gather`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/kda_state_copy_plan.py) | **Review** `ops/kda_state_copy_plan.py` | [`ops/kda_state_copy_plan.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/kda_state_copy_plan.py) |
| [`torch.ops.vllm.kda_state_scatter`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/kda_state_copy_plan.py) | **Review** `ops/kda_state_copy_plan.py` | [`ops/kda_state_copy_plan.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/kda_state_copy_plan.py) |
| [`write_recurrent_output`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/kda/output_writeback.py) | `ops/triton/kda/output_writeback.py` | [`models/glm5next/ops/kda.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5next/ops/kda.py) |

### Residual mixing and layout

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`hc_combine`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/hc.py) | `ops/triton/qwen4_exp/hc.py` | [`models/qwen4_exp/ops.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ops.py) |
| [`hc_combine_norm`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/hc.py) | `ops/triton/qwen4_exp/hc.py` | [`models/qwen4_exp/ops.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ops.py) |
| [`hc_gate_mix`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/hc.py) | `ops/triton/qwen4_exp/hc.py` | [`models/qwen4_exp/ops.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/ops.py) |
| [`pad_rows`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/pad_rows.py) | `ops/triton/pad_rows.py` | [`models/kimi_k3/kimi_k3.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/kimi_k3/kimi_k3.py) |

### Sampling and scores

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`apply_min_p`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/sample/min_p.py) | **Review** `worker/v2/sample/min_p.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`bincount`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/sample/penalties.py) | **Review** `worker/v2/sample/penalties.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`categorical_sample`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/sample/categorical_sample.py) | `ops/triton/sample/categorical_sample.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`compute_token_logprobs`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/sample/logprob.py) | **Review** `worker/v2/sample/logprob.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`compute_topk_scores`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/sample/logprob.py) | **Review** `worker/v2/sample/logprob.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`sampling_mask_from_logits_npu`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/sample/sampling_mask.py) | `ops/triton/sample/sampling_mask.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |

### Sparse attention and indexing

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`append_current_region`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/summary_update.py) | `ops/triton/step5/summary_update.py` | [`models/step5/ops/generic_block_sparse_attention.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/ops/generic_block_sparse_attention.py) |
| [`build_dspark_swa_slot_indices_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/dspark_swa_indices.py) | `ops/triton/dspark_swa_indices.py` | [`attention/dsa_v1.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/dsa_v1.py) |
| [`build_mqa_rows`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/paged_mqa_rows.py) | `ops/triton/paged_mqa_rows.py` | [`models/deepseek_v41/indexer.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v41/indexer.py) |
| [`build_prefill_groups`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/summary_update.py) | `ops/triton/step5/summary_update.py` | [`models/step5/sparse_attention.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/sparse_attention.py) |
| [`build_window_indices_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/build_window_indices.py) | `ops/triton/build_window_indices.py` | [`models/deepseek_v41/mixed_quant_attention.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py) |
| [`gated_scale`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/gated_scale.py) | `ops/triton/step5/gated_scale.py` | [`models/step5/model.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/model.py) |
| [`glm5_next_lightning_indexer_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/glm5_next_lightning_indexer.py) | `ops/triton/glm5_next_lightning_indexer.py` | [`models/glm5next/sparse_attn_indexer_kpool.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5next/sparse_attn_indexer_kpool.py) |
| [`index_decode_topk_fused`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/msa/msa_m3_index_postprocess.py) | `ops/triton/msa/msa_m3_index_postprocess.py` | [`models/minimax_m3/ops/msa_m3_npu.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/minimax_m3/ops/msa_m3_npu.py) |
| [`minimax_m3_index_decode`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/msa/msa_m3_index_topk.py) | `ops/triton/msa/msa_m3_index_topk.py` | [`models/minimax_m3/msa_m3.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/minimax_m3/msa_m3.py) |
| [`pack_qsa_group_indices_npu`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/qsa.py) | `ops/triton/qwen4_exp/qsa.py` | [`models/qwen4_exp/lightning_indexer.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/lightning_indexer.py) |
| [`prep_query_head_major`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/query_gather_prep.py) | `ops/triton/query_gather_prep.py` | [`attention/context_parallel/sfa_cp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/context_parallel/sfa_cp.py) |
| [`prepare_qsa_gbsa_inputs`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/gbsa_input_preparation.py) | `ops/triton/qwen4_exp/gbsa_input_preparation.py` | [`models/qwen4_exp/gbsa.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/gbsa.py) |
| [`prepare_qsa_lightning_v2_inputs`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/lightning_v2_prepare.py) | `ops/triton/qwen4_exp/lightning_v2_prepare.py` | [`models/qwen4_exp/lightning_indexer.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/lightning_indexer.py) |
| [`qsa_compress_groups_with_ratio`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/qsa.py) | `ops/triton/qwen4_exp/qsa.py` | [`models/qwen4_exp/qsa.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/qsa.py) |
| [`qsa_sigmoid_mul_`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/gate.py) | `ops/triton/qwen4_exp/gate.py` | [`models/qwen4_exp/qsa.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/qsa.py) |
| [`remap_sparse_indices_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/sparse_index_remap.py) | `ops/triton/sparse_index_remap.py` | [`attention/context_parallel/sfa_cp.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/context_parallel/sfa_cp.py) |
| [`update_decode`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/summary_update.py) | `ops/triton/step5/summary_update.py` | [`models/step5/sparse_attention.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/sparse_attention.py) |
| [`update_prefill`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/summary_update.py) | `ops/triton/step5/summary_update.py` | [`models/step5/sparse_attention.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/sparse_attention.py) |
| [`update_verify`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/step5/summary_update.py) | `ops/triton/step5/summary_update.py` | [`models/step5/sparse_attention.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/sparse_attention.py) |

### Speculative decoding

| Callable | Implementation | Consumer or binding |
| --- | --- | --- |
| [`launch_suffix_finalize`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/spec_decode/suffix_finalize.py) | `ops/triton/spec_decode/suffix_finalize.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`launch_suffix_ingest`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/spec_decode/suffix_corpus.py) | `ops/triton/spec_decode/suffix_corpus.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`launch_suffix_local_scan`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/spec_decode/suffix_local_scan.py) | `ops/triton/spec_decode/suffix_local_scan.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`launch_suffix_observe`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/spec_decode/suffix_observe.py) | `ops/triton/spec_decode/suffix_observe.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`prepare_dflash_inputs_triton`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/spec_decode/prepare_dflash_inputs.py) | `ops/triton/spec_decode/prepare_dflash_inputs.py` | [`worker/v2/spec_decode/dflash/speculator.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/spec_decode/dflash/speculator.py) |
| [`rejection_sample`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py) | **Review** `worker/v2/spec_decode/rejection_sampler_utils.py` | [`triton_kernel_overrides.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py) |
| [`resample`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/spec_decode/resample.py) | `ops/triton/spec_decode/resample.py` | [`worker/v2/spec_decode/rejection_sampler_utils.py`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py) |

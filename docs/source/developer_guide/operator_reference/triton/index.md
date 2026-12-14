# Triton operators

Look up a callable by name below, or browse by function in the navigation.
Each page links to the implementation and a caller or override registration.
A page covers the kernels and modes behind one entry point.

For operations awaiting migration, see the
[package inventory](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/README.md).
To add a page, follow the [contribution guide](../../contribution/triton_operators.md).

| Callable | Function | Purpose |
| --- | --- | --- |
| [`append_current_region`](append_current_region.md) | Attention and cache | Append the current region to the Step5 indexer output. |
| [`apply_min_p`](apply_min_p.md) | Sampling and scores | Filter logits in place using a per-request minimum probability. |
| [`AscendBlockTables.compute_slot_mappings`](ascendblocktables.compute_slot_mappings.md) | Attention and cache | Translate scheduled token positions into paged KV slots. |
| [`bincount`](bincount.md) | Linear algebra and reductions | Count prompt and output tokens for sampler penalties. |
| [`build_dspark_swa_slot_indices_triton`](build_dspark_swa_slot_indices_triton.md) | Attention and cache | Build non-causal sliding-window slots for parallel drafting. |
| [`build_keypool_metadata`](build_keypool_metadata.md) | Key pooling | Build metadata for the GLM pooled key indexer. |
| [`build_mqa_rows`](build_mqa_rows.md) | Attention and cache | Build row metadata for paged multi-query attention. |
| [`build_prefill_groups`](build_prefill_groups.md) | Attention and cache | Build region grouping metadata for Step5 prefill. |
| [`build_tail_inputs`](build_tail_inputs.md) | Key pooling | Prepare GLM KeyPool tail inputs. |
| [`build_window_indices_triton`](build_window_indices_triton.md) | Attention and cache | Build causal sliding-window KV positions and valid lengths. |
| [`categorical_sample`](categorical_sample.md) | Sampling and scores | Sample one token per row, with greedy selection at zero temperature. |
| [`compact_conv_state`](compact_conv_state.md) | Recurrent state | Copy accepted convolution history into checkpoint pages. |
| [`compute_aligned_state_indices`](compute_aligned_state_indices.md) | Recurrent state | Gather physical Mamba state indices for all cache groups. |
| [`compute_token_logprobs`](compute_token_logprobs.md) | Sampling and scores | Compute log probabilities for selected token IDs. |
| [`compute_topk_scores`](compute_topk_scores.md) | Sampling and scores | Gather top and sampled token scores and compute the sampled token rank. |
| [`copy_conv_state`](copy_conv_state.md) | Recurrent state | Stage convolution state in contiguous storage or write it back. |
| [`copy_pcp_kv_cache`](copy_pcp_kv_cache.md) | Parallel attention | Gather selected paged KV cache rows into contiguous storage. |
| [`dcp_a2a_fused`](dcp_a2a_fused.md) | Parallel attention | Exchange partial attention results across context-parallel ranks. |
| [`fused_add_rms_norm_cast`](fused_add_rms_norm_cast.md) | Normalization and position encoding | Fuse optional FP32 residual addition, RMS normalization and BF16 output conversion. |
| [`fused_dcp_lse_combine`](fused_dcp_lse_combine.md) | Parallel attention | Merge rank-local attention outputs using packed log-sum-exp values. |
| [`fused_eh_norm`](fused_eh_norm.md) | Normalization and position encoding | Mask embeddings and normalize two GLM MTP projection inputs. |
| [`fused_gdn_gating_patch`](fused_gdn_gating_patch.md) | Recurrent state | Compute the two gates used in Gated DeltaNet attention. |
| [`fused_gdn_prepare`](fused_gdn_prepare.md) | Recurrent state | Prepare projected inputs for gated delta attention. |
| [`fused_indexer_qkz_norm_rope`](fused_indexer_qkz_norm_rope.md) | Attention and cache | Normalize and rotate Step5 indexer projections. |
| [`fused_qknorm_rope`](fused_qknorm_rope.md) | Normalization and position encoding | Split Step5 QKV projections, normalize Q/K and rotate them. |
| [`fused_qkvzba_split_reshape_cat`](fused_qkvzba_split_reshape_cat.md) | Recurrent state | Unpack fused GDN projections into type-contiguous layouts. |
| [`gated_scale`](gated_scale.md) | Attention and cache | Scale each Step5 attention head by its sigmoid gate. |
| [`gather_initial_states`](gather_initial_states.md) | Recurrent state | Gather recurrent state and zero rows for fresh sequences. |
| [`gather_ssm_states`](gather_ssm_states.md) | Recurrent state | Gather selected physical SSM cache rows. |
| [`gdn_recoverssm_commit`](gdn_recoverssm_commit.md) | Recurrent state | Replay accepted updates into recurrent checkpoints. |
| [`gdn_recoverssm_verify`](gdn_recoverssm_verify.md) | Recurrent state | Verify a speculative window and emit replay records. |
| [`GDNGraphStateUpdater.apply`](gdngraphstateupdater.apply.md) | Recurrent state | Copy and pad grouped inputs for graph replay. |
| [`get_num_nans`](get_num_nans.md) | Sampling and scores | Count NaN logits per request. |
| [`glm5_next_kpool_tail_compress_and_write_cache_triton`](glm5_next_kpool_tail_compress_and_write_cache_triton.md) | Key pooling | Compress completed KeyPools and update the request-owned tail. |
| [`glm5_next_lightning_indexer_triton`](glm5_next_lightning_indexer_triton.md) | Key pooling | Select KeyPools and expand them into causal token indices. |
| [`hc_combine`](hc_combine.md) | Residuals and tensor layout | Add a pending block output to the HC residual streams. |
| [`hc_combine_norm`](hc_combine_norm.md) | Residuals and tensor layout | Combine residual streams and normalize the result. |
| [`hc_gate_mix`](hc_gate_mix.md) | Residuals and tensor layout | Compute HC gates and mix residual streams. |
| [`index_decode_topk_fused`](index_decode_topk_fused.md) | Attention and cache | Select sparse logical blocks from MiniMax index scores. |
| [`kda_recoverssm_verify`](kda_recoverssm_verify.md) | Recurrent state | Verify speculative KDA tokens against a paged checkpoint. |
| [`KDARecoverSSMCommitContext.commit`](kda_recoverssm_commit.md) | Recurrent state | Reconstruct and commit accepted KDA state. |
| [`kimi_pixel_norm_lut`](kimi_pixel_norm_lut.md) | Normalization and position encoding | Normalize uint8 Kimi image patches for vision projection. |
| [`l2norm_fwd`](l2norm_fwd.md) | Normalization and position encoding | Normalize FLA tensor rows along the last dimension. |
| [`launch_suffix_finalize`](launch_suffix_finalize.md) | Speculative decoding | Choose a continuation and fill the draft token slots. |
| [`launch_suffix_ingest`](launch_suffix_ingest.md) | Speculative decoding | Index completed responses in the suffix corpus. |
| [`launch_suffix_local_scan`](launch_suffix_local_scan.md) | Speculative decoding | Find matching suffixes in request history. |
| [`launch_suffix_observe`](launch_suffix_observe.md) | Speculative decoding | Update acceptance statistics for suffix drafts. |
| [`lightning_attention_npu`](lightning_attention_npu.md) | Attention and cache | Run the diagonal and off-diagonal lightning attention pipeline. |
| [`linear_persistent`](linear_persistent.md) | Linear algebra and reductions | Multiply activations by transposed linear weights with batch-invariant tiling. |
| [`lookup`](lookup.md) | Routing and embeddings | Gather BF16 embedding rows from registered host memory. |
| [`lookup_quantized`](lookup_quantized.md) | Routing and embeddings | Dequantize selected host embedding rows into a device output. |
| [`lora_linear`](lora_linear.md) | Linear algebra and reductions | Accumulate a dense single-adapter LoRA update into the output. |
| [`materialize_cached_gdn_decode`](materialize_cached_gdn_decode.md) | Recurrent state | Refresh cached GDN decode metadata in place. |
| [`matmul_persistent`](matmul_persistent.md) | Linear algebra and reductions | Perform batch-invariant matrix multiplication with optional bias. |
| [`mean_dim`](mean_dim.md) | Linear algebra and reductions | Compute a batch-invariant mean over a single dimension. |
| [`minimax_m3_index_decode`](minimax_m3_index_decode.md) | Attention and cache | Order sparse attention candidates for MiniMax decode. |
| [`minimax_qknorm_rope_cache`](minimax_qknorm_rope_cache.md) | Normalization and position encoding | Normalize attention heads, apply rotary embeddings and populate KV cache. |
| [`pack_dcp_output_lse`](pack_dcp_output_lse.md) | Parallel attention | Pack partial output and log-sum-exp into an exchange payload. |
| [`pack_keypool_indices`](pack_keypool_indices.md) | Key pooling | Pack selected GLM KeyPool token indices. |
| [`pack_qsa_group_indices_npu`](pack_qsa_group_indices_npu.md) | Attention and cache | Pack selected groups and visible residual tokens for QSA. |
| [`pad_rows`](pad_rows.md) | Residuals and tensor layout | Copy retained rows and zero-fill appended rows. |
| [`ple_conv_decode`](ple_conv_decode.md) | Routing and embeddings | Advance PLE convolution state for a decode token. |
| [`ple_conv_prefill`](ple_conv_prefill.md) | Routing and embeddings | Apply the PLE prefill convolution and update request state. |
| [`ple_conv_spec`](ple_conv_spec.md) | Routing and embeddings | Apply speculative PLE convolution from the accepted state. |
| [`prep_query_head_major`](prep_query_head_major.md) | Parallel attention | Assemble DCP query fragments in head-major order. |
| [`prepare_commit_plan`](prepare_commit_plan.md) | Recurrent state | Plan the final and boundary state writes after verification. |
| [`prepare_dflash_inputs_triton`](prepare_dflash_inputs_triton.md) | Speculative decoding | Prepare DFlash query and context buffers for speculative decoding. |
| [`prepare_gdn`](prepare_gdn.md) | Recurrent state | Prepare aligned-cache GDN metadata and clear the convolution output. |
| [`prepare_nonempty_keypool_inputs`](prepare_nonempty_keypool_inputs.md) | Key pooling | Build nonempty inputs for the pooled key indexer. |
| [`prepare_qsa_gbsa_inputs`](prepare_qsa_gbsa_inputs.md) | Attention and cache | Prepare sparse attention indices and per-query block tables for GBSA. |
| [`prepare_qsa_lightning_v2_inputs`](prepare_qsa_lightning_v2_inputs.md) | Attention and cache | Prepare native LightningIndexerV2 inputs for QSA. |
| [`qsa_compress_groups_with_ratio`](qsa_compress_groups_with_ratio.md) | Attention and cache | Compress completed groups of current and cached QSA keys. |
| [`qsa_sigmoid_mul_`](qsa_sigmoid_mul_.md) | Attention and cache | Apply an in-place QSA gate and clear padded rows. |
| [`rejection_sample`](rejection_sample.md) | Sampling and scores | Verify speculative tokens with optional entropy-adjusted acceptance. |
| [`remap_index_slots`](remap_index_slots.md) | Attention and cache | Translate global slots to shard-local Index K slots. |
| [`remap_sparse_indices_triton`](remap_sparse_indices_triton.md) | Attention and cache | Remap sparse attention indices into rank-local coordinates. |
| [`resample`](resample.md) | Sampling and scores | Resample the rejected or bonus token during speculative decoding. |
| [`rms_norm`](rms_norm.md) | Normalization and position encoding | Normalize batch-invariant activations by their root mean square. |
| [`rope_forward_triton`](rope_forward_triton.md) | Normalization and position encoding | Apply rotary embeddings to query and key tensors in place. |
| [`rope_forward_triton_siso`](rope_forward_triton_siso.md) | Normalization and position encoding | Apply rotary embeddings in place to one tensor. |
| [`route_experts`](route_experts.md) | Routing and embeddings | Select expert IDs and weights from a shared candidate pool. |
| [`sampling_mask_from_logits_npu`](sampling_mask_from_logits_npu.md) | Sampling and scores | Pack finite-logit masks and count kept vocabulary entries. |
| [`scatter_k_scales`](scatter_k_scales.md) | Activation and quantization | Scatter quantization scales into the addressed KV cache rows. |
| [`scatter_kv_payload`](scatter_kv_payload.md) | Attention and cache | Write quantized K or V bytes into a paged cache. |
| [`scatter_mxfp4_cache`](scatter_mxfp4_cache.md) | Attention and cache | Insert packed index keys and scales into the MiniMax cache. |
| [`scatter_ssm_states_`](scatter_ssm_states_.md) | Recurrent state | Write updated SSM rows back into cache. |
| [`sfa_dcp_merge.fused_merge`](fused_merge.md) | Parallel attention | Merge SFA partial results locally using log-sum-exp weights. |
| [`split_qkv_rmsnorm_rope_vnorm_impl`](split_qkv_rmsnorm_rope_vnorm_impl.md) | Normalization and position encoding | Split projected QKV, normalize all three heads and rotate Q/K. |
| [`store_indexer_key_scale`](store_indexer_key_scale.md) | Attention and cache | Publish quantized indexer keys and their scales. |
| [`swiglu_quant`](swiglu_quant.md) | Activation and quantization | Apply SwiGLU with optional per-token INT8 quantization. |
| [`swiglustep_forward_triton`](swiglustep_forward_triton.md) | Activation and quantization | Apply the Step model's gated expert activation. |
| [`torch.ops.vllm.kda_state_gather`](kda_state_gather.md) | Recurrent state | Gather selected KDA cache pages into packed state. |
| [`torch.ops.vllm.kda_state_scatter`](kda_state_scatter.md) | Recurrent state | Write packed final KDA states back to selected cache pages. |
| [`triton_q_rms`](triton_q_rms.md) | Normalization and position encoding | Normalize query rows with runtime tile selection. |
| [`triton_qsa_rmsnorm_mrope`](triton_qsa_rmsnorm_mrope.md) | Normalization and position encoding | Apply QSA weighted RMS normalization and rotary encoding. |
| [`triton_split_qkv_rmsnorm_mrope`](triton_split_qkv_rmsnorm_mrope.md) | Normalization and position encoding | Split QKV and optional gate, normalize Q/K and apply rotary encoding. |
| [`try_qsa_compress_groups_norm_rope_store`](try_qsa_compress_groups_norm_rope_store.md) | Attention and cache | Pool, normalize and rotate QSA keys before writing compressed slots. |
| [`turboquant_finalize`](turboquant_finalize.md) | Activation and quantization | Correct TurboQuant scales and pack rows for cache storage. |
| [`update_decode`](update_decode.md) | Attention and cache | Update Step5 region summaries for a decode token. |
| [`update_prefill`](update_prefill.md) | Attention and cache | Update Step5 region summaries for a prefill chunk. |
| [`update_verify`](update_verify.md) | Attention and cache | Update Step5 state in token order during speculative verification. |
| [`write_keypool_caches`](write_keypool_caches.md) | Key pooling | Write GLM KeyPool cache entries. |
| [`write_recurrent_output`](write_recurrent_output.md) | Recurrent state | Write valid recurrent KDA rows and clear destination padding. |

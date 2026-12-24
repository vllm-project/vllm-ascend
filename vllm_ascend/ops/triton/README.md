# Triton operator layout

Runner operators live in the main package, with their documentation in `docs/`.
Model-layer kernels and general utilities keep their functional directories. A
model supported by a runner does not make all of its mathematical kernels runner
operators.

This inventory covers every non-`__init__.py` Python module under this package.
It includes launch wrappers and utilities as well as JIT definitions. Operators
defined under `worker/v2/`, `models/`, or other packages are outside this layout
change.

Warmup uses the shared upstream JIT registry. The generic
`ascend_jit_warmup.py` stays at the package root.

## Adding or moving an operator

Paths below are relative to `vllm_ascend/ops/triton/`.

| Operator ownership | Implementation | Operator document |
| --- | --- | --- |
| V2 runner operator | `<functional-dir>/<operator>.py` | `docs/<operator>.md` |
| Shared runner, model-layer, or utility operator | Existing functional directory | `docs/<operator>.md` |

The functional subdirectory is optional for operators placed directly at the
package root. New code and documents use the main package rather than a `v2/`
subdirectory. Choose ownership from the production callers.

Use the [operator documentation template](docs/triton_description_specification.md)
for the operator document. When adding or moving a module, update this inventory,
production imports, warmup registrations, tests and mock targets, and documentation
examples and links together.

## Runner operators

| Module | Runner ownership | Documentation |
| --- | --- | --- |
| [engram_lookback.py](engram_lookback.py) | `models/deepseek_v41/engram/model_state.py` | [engram.md](docs/engram.md) |
| [apply_grammar_bitmask.py](apply_grammar_bitmask.py) | `triton_kernel_overrides.py` | [apply_grammar_bitmask.md](docs/apply_grammar_bitmask.md) |
| [block_table/compute_slot_mappings.py](block_table/compute_slot_mappings.py) | `worker/v2/block_table.py` | [compute_slot_mappings.md](docs/compute_slot_mappings.md) |
| [mamba/precopy.py](mamba/precopy.py) | `triton_kernel_overrides.py` | [mamba_precopy.md](docs/mamba_precopy.md) |
| [mamba/postprocess.py](mamba/postprocess.py) | `patch/worker/patch_mamba_utils.py` | [mamba_postprocess.md](docs/mamba_postprocess.md) |
| [metrics/num_nans.py](metrics/num_nans.py) | `triton_kernel_overrides.py` | [num_nans.md](docs/num_nans.md) |
| [sample/categorical_sample.py](sample/categorical_sample.py) | `triton_kernel_overrides.py` | [categorical_sample.md](docs/categorical_sample.md) |
| [sample/fill_logprob_token_idx.py](sample/fill_logprob_token_idx.py) | `triton_kernel_overrides.py` | [fill_logprob_token_ids.md](docs/fill_logprob_token_ids.md) |
| [sample/sampling_mask.py](sample/sampling_mask.py) | `triton_kernel_overrides.py` | [sampling_mask.md](docs/sampling_mask.md) |
| [sample/thinking_budget.py](sample/thinking_budget.py) | `triton_kernel_overrides.py` | [thinking_budget.md](docs/thinking_budget.md) |
| [spec_decode/prepare_dflash_inputs.py](spec_decode/prepare_dflash_inputs.py) | `worker/v2/spec_decode/dflash/speculator.py` | [prepare_dflash_inputs.md](docs/prepare_dflash_inputs.md) |
| [spec_decode/resample.py](spec_decode/resample.py) | `worker/v2/spec_decode/rejection_sampler_utils.py` | [resample.md](docs/resample.md) |
| [spec_decode/suffix_local_scan.py](spec_decode/suffix_local_scan.py) | MRV2 Suffix launch interface | [suffix_local_scan.md](docs/suffix_local_scan.md) |
| [spec_decode/suffix_corpus.py](spec_decode/suffix_corpus.py) | MRV2 Suffix launch interface | [suffix_corpus.md](docs/suffix_corpus.md) |
| [spec_decode/suffix_observe.py](spec_decode/suffix_observe.py) | MRV2 Suffix launch interface | [suffix_observe.md](docs/suffix_observe.md) |
| [spec_decode/suffix_finalize.py](spec_decode/suffix_finalize.py) | MRV2 Suffix launch interface | [suffix_finalize.md](docs/suffix_finalize.md) |
| [spec_decode/xpress_latent_pass.py](spec_decode/xpress_latent_pass.py) | XPress draft head via `triton_kernel_overrides.py` | [xpress_latent_pass.md](docs/xpress_latent_pass.md) |
| [spec_decode/fused_add_argmax_to_blk.py](spec_decode/fused_add_argmax_to_blk.py) | XPress draft head via `triton_kernel_overrides.py` | [fused_add_argmax_to_blk.md](docs/fused_add_argmax_to_blk.md) |
| [mamba/gdn_prepare.py](mamba/gdn_prepare.py) | `attention/gdn_attn_builder.py` | [gdn_prepare.md](docs/gdn_prepare.md) |
| [mamba/aligned_indices.py](mamba/aligned_indices.py) | `worker/v2/model_states/mamba_hybrid.py` | [aligned_indices.md](docs/aligned_indices.md) |
| [mamba/cached_decode.py](mamba/cached_decode.py) | `attention/gdn_attn_builder.py` | [cached_decode.md](docs/cached_decode.md) |
| [mamba/graph_state.py](mamba/graph_state.py) | `attention/gdn_attn_builder.py` | [graph_state.md](docs/graph_state.md) |
| [spec_decode/entropy_verify.py](spec_decode/entropy_verify.py) | `worker/v2/spec_decode/rejection_sampler_utils.py` | [entropy_verify.md](docs/entropy_verify.md) |
| [spec_decode/tree/input_prep.py](spec_decode/tree/input_prep.py) | `worker/v2/tree_spec_manager.py`, `attention/tree_attention/fa3_tree.py` | [Decode inputs](docs/prepare_tree_decode_inputs.md), [Positions and lengths](docs/prepare_tree_spec_pos_seq_lens.md), [FA3 mask](docs/fill_tree_attention_mask_triton.md) |
| [spec_decode/tree/mega_tree.py](spec_decode/tree/mega_tree.py) | `worker/v2/spec_decode/tree/speculator.py` | [DFlash2 scoring](docs/build_dflash2_tree.md), [Best-first expansion](docs/build_tree_from_sorted_child_scores.md) |
| [spec_decode/tree/tree_commit.py](spec_decode/tree/tree_commit.py) | `worker/v2/tree_spec_manager.py`, `worker/v2/spec_decode/tree/rejection_sampler.py`, `worker/v2/model_states/tree_mamba_hybrid.py` | [Verification](docs/verify_tree_greedy.md), [Fused commit](docs/fused_tree_commit.md), [History update](docs/update_tree_acceptance_history.md) |

## Shared runner support

These kernels are used on runner-neutral paths and keep their current paths.

| Module | Shared use |
| --- | --- |
| [batch_memcpy.py](batch_memcpy.py) | Mamba copying and the KDA fallback copy plan installed by the model runner. |
| [decoder_replay.py](decoder_replay.py) | Replay gathering in the V2 model state. |
| [kda_state_copy_kernel.py](kda_state_copy_kernel.py) | KDA state-copy plans initialized by the model runner. |

## Runner-independent modules

These model, attention, quantization, distributed, and utility modules retain
their existing paths. Their use depends on model, hardware, and feature
configuration rather than the runner input or sampling interface.

MegaTree uses the [GDN tree recurrence](docs/npu_recurrent_gated_delta_rule_tree_triton.md)
in [gdn_tree_triton.py](../gdn_tree_triton.py) for direct and indexed verification.
The tree convolution and RecoverSSM operators are listed below.

HY4 DFly's C8 layout preparation and CANN dispatch live in
[`models/hy_v4_flash/dfly_attention.py`](../../models/hy_v4_flash/dfly_attention.py).
The HY4 subdirectory below contains only Triton implementations; the model
calls shared normalization, activation and attention-gate operators directly.

| Module | Functional area |
| --- | --- |
| [mistral/mla_q.py](mistral/mla_q.py) | Mistral MLA query preparation; [operator document](docs/mistral_mla_q.md) |
| [mistral/mla_k_rope.py](mistral/mla_k_rope.py) | Mistral MLA key RoPE; [operator document](docs/mistral_mla_k_rope.md) |
| [mistral/indexer_q.py](mistral/indexer_q.py) | Mistral Indexer query/weight preparation; [operator document](docs/mistral_indexer_q.md) |
| [hy_v4_flash/compact_draft_c8_rows.py](hy_v4_flash/compact_draft_c8_rows.py) | HY4 DFly; [operator contract](docs/hy4_compact_draft_c8_rows.md) |
| [hy_v4_flash/build_dfly_reuse_indices.py](hy_v4_flash/build_dfly_reuse_indices.py) | HY4 DFly; [operator contract](docs/hy4_build_dfly_reuse_indices.md) |
| [hy_v4_flash/gated_residual.py](hy_v4_flash/gated_residual.py) | HY4 DFly; [operator contract](docs/hy4_gated_residual.md) |
| [activation/swiglu_quant.py](activation/swiglu_quant.py) | Activation/quantization |
| [activation/swiglustep.py](activation/swiglustep.py) | Activation/quantization |
| [ascend_jit_warmup.py](ascend_jit_warmup.py) | Shared JIT warmup infrastructure |
| [dcp/dcp_jit.py](dcp/dcp_jit.py) | DCP compile-only JIT owners |
| [dcp/dcp_warmup.py](dcp/dcp_warmup.py) | SFA/MLA DCP owner registration and key coverage |
| [attention_update.py](attention_update.py) | Model/attention primitive or shared utility |
| [batch_invariant/matmul.py](batch_invariant/matmul.py) | Batch-invariant operations |
| [batch_invariant/mean.py](batch_invariant/mean.py) | Batch-invariant operations |
| [batch_invariant/rmsnorm.py](batch_invariant/rmsnorm.py) | Batch-invariant operations |
| [batch_invariant/softmax.py](batch_invariant/softmax.py) | Batch-invariant operations |
| [build_window_indices.py](build_window_indices.py) | Model/attention primitive or shared utility |
| [c2_ring_metadata.py](c2_ring_metadata.py) | Model/attention primitive or shared utility |
| [compressor/compressor_triton.py](compressor/compressor_triton.py) | Model compression |
| [compressor/dsv4_compressor.py](compressor/dsv4_compressor.py) | Adapter-aware DeepSeek V4 C4/C128 compression; [operator documentation](docs/dsv4_compressor.md) |
| [dcp/dcp_a2a.py](dcp/dcp_a2a.py) | Distributed attention and [packed DCP output combine](docs/fused_dcp_lse_combine.md#head-scatter-implementation) |
| [dcp/dcp_a2a_batched.py](dcp/dcp_a2a_batched.py) | Distributed attention |
| [deepseek_expert_pool.py](deepseek_expert_pool.py) | Offload routing; [operator document](docs/deepseek_expert_pool.md) |
| [dcp/dcp_a2a_rank_tiled.py](dcp/dcp_a2a_rank_tiled.py) | Distributed attention |
| [dcp/sfa_dcp_exchange.py](dcp/sfa_dcp_exchange.py) | Model/attention primitive or shared utility |
| [dcp/sfa_dcp_merge.py](dcp/sfa_dcp_merge.py) | Model/attention primitive or shared utility |
| [sharded_indexer.py](sharded_indexer.py) | DCP candidate transport and causal metadata |
| [dspark_swa_indices.py](dspark_swa_indices.py) | Model/attention primitive or shared utility |
| [dsv41_flashmla_prefill.py](dsv41_flashmla_prefill.py) | DeepSeek V4.1 [FlashMLA prefill page plans and index packing](docs/dsv41_flashmla_prefill.md) |
| [engram_gate.py](engram_gate.py) | Model/attention primitive or shared utility |
| [engram_hash.py](engram_hash.py) | Model/attention primitive or shared utility |
| [engram_lookup.py](engram_lookup.py) | Model/attention primitive or shared utility |
| [eplb.py](eplb.py) | Distributed [EPLB mapping and load recording](docs/eplb.md) |
| [fla/chunk.py](fla/chunk.py) | Linear attention |
| [fla/chunk_delta_h.py](fla/chunk_delta_h.py) | Linear attention |
| [fla/chunk_delta_hupdate.py](fla/chunk_delta_hupdate.py) | Linear attention |
| [fla/chunk_o.py](fla/chunk_o.py) | Linear attention |
| [fla/chunk_scaled_dot_kkt.py](fla/chunk_scaled_dot_kkt.py) | Linear attention |
| [fla/cumsum.py](fla/cumsum.py) | Linear attention |
| [fla/fused_qkvzba_split_reshape.py](fla/fused_qkvzba_split_reshape.py) | Linear attention |
| [fla/fused_gdn_prepare.py](fla/fused_gdn_prepare.py) | Packed GDN preparation; [operator documentation](docs/fused_gdn_prepare.md) |
| [fla/l2norm.py](fla/l2norm.py) | Linear attention |
| [fla/layernorm_guard.py](fla/layernorm_guard.py) | Linear attention |
| [fla/solve_tril.py](fla/solve_tril.py) | Linear attention |
| [fla/utils.py](fla/utils.py) | Linear attention |
| [fla/wy_fast.py](fla/wy_fast.py) | Linear attention |
| [fold_indexer_cache.py](fold_indexer_cache.py) | Model/attention primitive or shared utility |
| [fused_gdn_gating.py](fused_gdn_gating.py) | Model/attention primitive or shared utility |
| [gdn/gdn_recoverssm_commit.py](gdn/gdn_recoverssm_commit.py) | GDN RecoverSSM commit. [Operator documentation](docs/gdn_recoverssm_commit.md) |
| [gdn/gdn_recoverssm_verify.py](gdn/gdn_recoverssm_verify.py) | GDN RecoverSSM verify. [Operator documentation](docs/gdn_recoverssm_verify.md) |
| [glm5_next_cann_keypool.py](glm5_next_cann_keypool.py) | Model/attention primitive or shared utility |
| [pad_rows.py](pad_rows.py) | [Row padding and cropping](docs/pad_rows.md) |
| [kda/chunk_delta_h.py](kda/chunk_delta_h.py) | KDA computation |
| [kda/chunked_verify.py](kda/chunked_verify.py) | GLM KDA RecoverSSM chunked verification. [Operator documentation](docs/kda_chunked_verify.md) |
| [kda/conv_state.py](kda/conv_state.py) | KDA computation |
| [kda/cumsum.py](kda/cumsum.py) | KDA computation |
| [kda/fused_recurrent_kda.py](kda/fused_recurrent_kda.py) | KDA computation |
| [kda/gate.py](kda/gate.py) | KDA computation |
| [kda/kda.py](kda/kda.py) | KDA computation |
| [kda/l2norm.py](kda/l2norm.py) | KDA computation |
| [kda/output_writeback.py](kda/output_writeback.py) | KDA computation |
| [kimi_pixel_norm.py](kimi_pixel_norm.py) | Kimi image pixel lookup normalization; see [operator documentation](docs/kimi_pixel_norm.md). |
| [kda/recoverssm.py](kda/recoverssm.py) | KDA RecoverSSM operators and commit context; [operator documentation](docs/kda_recoverssm.md) |
| [kda/solve_tril.py](kda/solve_tril.py) | KDA computation |
| [kda/utils.py](kda/utils.py) | KDA computation |
| [hisparse.py](hisparse.py) | HiSparse mapped-Host refill, Resident gather, KV packing and invalidation; see [operator documentation](docs/hisparse.md). |
| [layernorm_gated.py](layernorm_gated.py) | Model/attention primitive or shared utility |
| [linearnorm/fused_eh_norm.py](linearnorm/fused_eh_norm.py) | Normalization/rotary fusion |
| [linearnorm/qsa_rmsnorm_mrope.py](linearnorm/qsa_rmsnorm_mrope.py) | Model/attention primitive or shared utility |
| [linearnorm/split_qkv_rmsnorm_mrope.py](linearnorm/split_qkv_rmsnorm_mrope.py) | Normalization/rotary fusion; [interface and modes](docs/split_qkv_rmsnorm_mrope.md) |
| [linearnorm/split_qkv_rmsnorm_rope.py](linearnorm/split_qkv_rmsnorm_rope.py) | Normalization/rotary fusion |
| [linearnorm/split_qkv_rmsnorm_rope_simt.py](linearnorm/split_qkv_rmsnorm_rope_simt.py) | Normalization/rotary fusion |
| [linearnorm/split_qkv_rmsnorm_rope_vnorm.py](linearnorm/split_qkv_rmsnorm_rope_vnorm.py) | Normalization/rotary fusion |
| [linearnorm/split_qkv_tp_rmsnorm_rope.py](linearnorm/split_qkv_tp_rmsnorm_rope.py) | Normalization/rotary fusion |
| [lora_expand.py](lora_expand.py) | [LoRA BGMV and SGMV Expand](docs/lora_expand.md) |
| [lora_shrink.py](lora_shrink.py) | [LoRA BGMV and SGMV Shrink](docs/lora_shrink.md) |
| [mamba/causal_conv1d.py](mamba/causal_conv1d.py) | Model state/attention |
| [mamba/compact_conv_state.py](mamba/compact_conv_state.py) | [RecoverSSM convolution compaction](docs/compact_conv_state.md) |
| [mamba/gdn_tree_qkv.py](mamba/gdn_tree_qkv.py) | [Tree QKV preparation](docs/prepare_tree_qkv.md) |
| [mamba/lightning_attn.py](mamba/lightning_attn.py) | Model state/attention |
| [mamba/prepare_commit_plan.py](mamba/prepare_commit_plan.py) | [RecoverSSM commit planning](docs/prepare_commit_plan.md) |
| [mamba/state_index.py](mamba/state_index.py) | Model state/attention |
| [mamba/state_ops.py](mamba/state_ops.py) | Model state/attention |
| [msa/minimax_fp8_wire.py](msa/minimax_fp8_wire.py) | MiniMax-M3 native FP8 prefill with bounded D80 transfer pages. [Contract](docs/minimax_fp8_wire.md) |
| [msa/msa_m3_compact_a8c4_cache.py](msa/msa_m3_compact_a8c4_cache.py) | Single-format FP4 main K/V pages; [contract](docs/msa_m3_compact_a8c4_cache.md) |
| [msa/minimax_qknorm_rope_cache.py](msa/minimax_qknorm_rope_cache.py) | Model sparse attention |
| [msa/msa_m3_mxfp4_cache.py](msa/msa_m3_mxfp4_cache.py) | MiniMax-M3 packed index-key and E8M0 cache insertion; [contract](docs/msa_m3_mxfp4_cache.md) |
| [msa/msa_m3_index_postprocess.py](msa/msa_m3_index_postprocess.py) | Model sparse attention |
| [msa/msa_m3_index_topk.py](msa/msa_m3_index_topk.py) | MiniMax-M3 A5 sparse-attention Triton fallback |
| [msa/remap_index_slots.py](msa/remap_index_slots.py) | [Owner-local Index K slots](docs/remap_index_slots.md) |
| [mul_add.py](mul_add.py) | Model/attention primitive or shared utility |
| [muls_add.py](muls_add.py) | Model/attention primitive or shared utility |
| [mxfp_k_scale.py](mxfp_k_scale.py) | Model/attention primitive or shared utility |
| [packed_cache_slot_mapping.py](packed_cache_slot_mapping.py) | Model/attention primitive or shared utility |
| [paged_mqa_rows.py](paged_mqa_rows.py) | DeepSeek V4.1 [paged MQA row preparation](docs/paged_mqa_rows.md) |
| [pcp_kv_cache.py](pcp_kv_cache.py) | Model/attention primitive or shared utility |
| [prepare_indexer_indices.py](prepare_indexer_indices.py) | Model/attention primitive or shared utility |
| [prepare_nonempty_keypool_inputs.py](prepare_nonempty_keypool_inputs.py) | Model/attention primitive or shared utility |
| [quantize_indexer_query.py](quantize_indexer_query.py) | Model/attention primitive or shared utility |
| [quantize_mxfp4_indexer.py](quantize_mxfp4_indexer.py) | DeepSeek V4.1 [MXFP4 index cache writer](docs/quantize_mxfp4_indexer.md) |
| [query_gather_prep.py](query_gather_prep.py) | Model/attention primitive or shared utility |
| [qwen4_exp/gate.py](qwen4_exp/gate.py) | Qwen4Exp QSA output gate; [operator contract](docs/qsa_sigmoid_mul.md) |
| [qwen4_exp/gbsa_input_preparation.py](qwen4_exp/gbsa_input_preparation.py) | [QSA group packing, visibility and GBSA inputs](docs/qwen4_exp_qsa_dispatch.md) for the [GBSA model wrapper](../../models/qwen4_exp/gbsa.py) |
| [qwen4_exp/hc.py](qwen4_exp/hc.py) | HyperConnection glue operators; row-block `gate_mix`, final-injection `combine_final`, and row-wise `combine_norm` are documented in [qwen4_exp_hc_gate_mix.md](docs/qwen4_exp_hc_gate_mix.md), [qwen4_exp_hc_combine_final.md](docs/qwen4_exp_hc_combine_final.md), and [qwen4_exp_hc_combine_norm.md](docs/qwen4_exp_hc_combine_norm.md). |
| [qwen4_exp/lightning_v2_prepare.py](qwen4_exp/lightning_v2_prepare.py) | Native QSA LightningIndexerV2 input preparation; [operator documentation](docs/prepare_qsa_lightning_v2_inputs.md) |
| [qwen4_exp/ple_lookup.py](qwen4_exp/ple_lookup.py) | BF16 PLE host lookup with shard-local and shared-table row addressing; see [operator documentation](docs/ple_lookup.md). |
| [qwen4_exp/prepare_qli_metadata_inputs.py](qwen4_exp/prepare_qli_metadata_inputs.py) | [A2/A3 INT8 QLI-v2 per-token TND metadata input preparation](docs/qwen4_exp_c8.md) |
| [qwen4_exp/prepare_qli_query.py](qwen4_exp/prepare_qli_query.py) | [A2/A3 INT8 QLI-v2 query quantization and head padding](docs/qwen4_exp_c8.md) |
| [qwen4_exp/qsa.py](qwen4_exp/qsa.py) | [Compressed-key preparation](docs/qsa_compress_groups_with_ratio.md) and [FP8 indexer and MXFP8 cache writes](docs/qsa.md) |
| [qwen4_exp/qsa_hisparse.py](qwen4_exp/qsa_hisparse.py) | [QSA HiSparse index expansion](docs/qsa_hisparse.md) |
| [qwen4_exp/quantize_qsa_query.py](qwen4_exp/quantize_qsa_query.py) | [A2/A3 INT8 GBSA query quantization](docs/qwen4_exp_c8.md) |
| [qwen4_exp/store_qsa_c8_kv_rows.py](qwen4_exp/store_qsa_c8_kv_rows.py) | [A2/A3 INT8 GBSA strided KV cache writes](docs/qwen4_exp_c8.md) |
| [qwen4_exp/store_qsa_c8_rows.py](qwen4_exp/store_qsa_c8_rows.py) | [A2/A3 INT8 QLI-v2 strided compressed-key cache writes](docs/qwen4_exp_c8.md) |
| [qwen4_exp/union_cache.py](qwen4_exp/union_cache.py) | [QSA Union page selection, restoration and current-token overlay](docs/union_cache.md) |
| [rms_norm.py](rms_norm.py) | Model/attention primitive or shared utility |
| [rope.py](rope.py) | Model/attention primitive or shared utility |
| [sfa_indexer_store.py](sfa_indexer_store.py) | Indexer cache publication; see [operator documentation](docs/sfa_indexer_store.md). |
| [sparse_index_remap.py](sparse_index_remap.py) | Model/attention primitive or shared utility |
| [spec_decode/dflash2_grouped_conv.py](spec_decode/dflash2_grouped_conv.py) | [Causal grouped convolution for Qwen DFlash2](docs/dflash2_grouped_conv.md) |
| [spec_decode/dspark_swa_indices.py](spec_decode/dspark_swa_indices.py) | Model attention indices |
| [spec_decode/tree/recover_ssm.py](spec_decode/tree/recover_ssm.py) | [Visit order](docs/build_tree_visit_order.md), [RecoverSSM verification](docs/tree_recoverssm_verify.md), [RecoverSSM commit](docs/tree_recoverssm_commit.md) |
| [spec_decode/tree/tree_conv.py](spec_decode/tree/tree_conv.py) | [State and convolution indices](docs/build_gdn_tree_state_and_conv_indices.md), [Page refresh](docs/refresh_gdn_tree_state_page_indices.md), [Tree convolution](docs/tree_causal_conv1d_triton.md) |
| [step5/fused_add_rms_norm.py](step5/fused_add_rms_norm.py) | Fused optional FP32 residual add, RMSNorm, and BF16 output cast. [Operator documentation](docs/fused_add_rms_norm_cast.md) |
| [step5/fused_qknorm_rope.py](step5/fused_qknorm_rope.py) | Step5 fused QK RMSNorm + NeoX RoPE with V passthrough. [Operator documentation](docs/step5_fused_qknorm_rope.md) |
| [step5/gated_scale.py](step5/gated_scale.py) | Step5 head-wise attention gate: sigmoid + broadcast multiply fused on the caller's offset-0 gate base. [Operator documentation](docs/step5_gated_scale.md) |
| [step5/indexer_qkz_norm_rope.py](step5/indexer_qkz_norm_rope.py) | Step5 sparse-indexer Q/K norm + NeoX RoPE with Z passthrough and e4m3-at-store quantization. [Operator documentation](docs/step5_indexer_qkz_norm_rope.md) |
| [step5/summary_update.py](step5/summary_update.py) | Step5 CSA region summaries: [decode](docs/step5_update_decode.md), [verify](docs/step5_update_verify.md), [prefill](docs/step5_update_prefill.md), [prefill grouping](docs/step5_build_prefill_groups.md), [GBSA id pack](docs/step5_append_current_region.md) |
| [triton_utils.py](triton_utils.py) | Model/attention primitive or shared utility |
| [turboquant_finalize.py](turboquant_finalize.py) | Model/attention primitive or shared utility |

HY4 paged cache and graph input contracts: [HY4 Flash cache](docs/hy4_flash_cache.md).

## HY4 Flash operators

Each numerical operation keeps its Triton kernels and public launch wrappers in
one module. Dtype/layout variants of the same operation share that module.
`attention_ops.py` composes attention and exposes the backend's existing operator
selection namespace. The geometry/layout modules contain shared constants and
formats; they do not introduce dispatch or numerical alternatives.

| Module | Functional area |
| --- | --- |
| [hy_v4_flash/attention_geometry.py](hy_v4_flash/attention_geometry.py) | Shared attention/IndexPool geometry and quantization constants; [operator contract](docs/hy4_flash_cache.md). |
| [hy_v4_flash/attention_ops.py](hy_v4_flash/attention_ops.py) | Attention composition, sink logits and expanded-window CANN path; [operator contract](docs/hy4_attention_ops.md). |
| [hy_v4_flash/build_indexpool_candidates.py](hy_v4_flash/build_indexpool_candidates.py) | HY4 build indexpool candidates; [operator contract](docs/hy4_build_indexpool_candidates.md). |
| [hy_v4_flash/c8_layout.py](hy_v4_flash/c8_layout.py) | HY4 c8 layout; [operator contract](docs/hy4_c8_layout.md). |
| [hy_v4_flash/c8_sparse_attention.py](hy_v4_flash/c8_sparse_attention.py) | Packed C8 attention: candidate preparation, paged/dequantizing reads, fused QK and CANN sparse attention; [operator contract](docs/hy4_c8_sparse_attention.md). |
| [hy_v4_flash/encode_indexpool_fp8.py](hy_v4_flash/encode_indexpool_fp8.py) | IndexPool Hadamard/E4M3 encoders, precise Prefill rounding and Decode query packing; [operator contract](docs/hy4_encode_indexpool_fp8.md). |
| [hy_v4_flash/engram_gate.py](hy_v4_flash/engram_gate.py) | HY4 Engram gate, residual and fused epilogues; [operator contract](docs/hy4_engram_gate.md). |
| [hy_v4_flash/engram_hash.py](hy_v4_flash/engram_hash.py) | Request-local hashes/positions and the common lookback adapter; [operator contract](docs/hy4_engram_hash.md). |
| [hy_v4_flash/engram_lookup.py](hy_v4_flash/engram_lookup.py) | Isolated mapped lookup and grouped-RMSNorm adapters; [operator contract](docs/hy4_engram_lookup.md). |
| [hy_v4_flash/gate_dynamic_mx_quant.py](hy_v4_flash/gate_dynamic_mx_quant.py) | HY4 gate dynamic mx quant; [operator contract](docs/hy4_gate_dynamic_mx_quant.md). |
| [hy_v4_flash/gather_paged_field.py](hy_v4_flash/gather_paged_field.py) | Paged byte/word fields, raw C8 rows and contiguous ranges through one copy kernel; [operator contract](docs/hy4_gather_paged_field.md). |
| [hy_v4_flash/ihc.py](hy_v4_flash/ihc.py) | HY4 iHC decode gates and channel reduction; [operator contract](docs/fused_ihc_pre_tail.md). |
| [hy_v4_flash/indexpool_cache.py](hy_v4_flash/indexpool_cache.py) | IndexPool shared addressing, history/group preparation, transferable keys and local scoring pages; [operator contract](docs/hy4_indexpool_cache.md). |
| [hy_v4_flash/indexpool_rope.py](hy_v4_flash/indexpool_rope.py) | IndexPool phase/rotation, native input packing and output copy/cast; [operator contract](docs/hy4_indexpool_rope.md). |
| [hy_v4_flash/indexpool_scores.py](hy_v4_flash/indexpool_scores.py) | HY4 indexpool scores; [operator contract](docs/hy4_indexpool_scores.md). |
| [hy_v4_flash/mrope_factors.py](hy_v4_flash/mrope_factors.py) | HY4 mrope factors; [operator contract](docs/hy4_mrope_factors.md). |
| [hy_v4_flash/pack_attention_projections.py](hy_v4_flash/pack_attention_projections.py) | Prefill full-field packing and the separate Decode rotary-only path; [operator contract](docs/hy4_pack_attention_projections.md). |
| [hy_v4_flash/pool_norm.py](hy_v4_flash/pool_norm.py) | Pooled keys and the existing FP32 pooling/statistics variants; [operator contract](docs/hy4_pool_norm.md). |
| [hy_v4_flash/select_indexpool.py](hy_v4_flash/select_indexpool.py) | HY4 select indexpool; [operator contract](docs/hy4_select_indexpool.md). |
| [hy_v4_flash/write_c8_rows.py](hy_v4_flash/write_c8_rows.py) | HY4 write c8 rows; [operator contract](docs/hy4_write_c8_rows.md). |
| [hy_v4_flash/mla_utils.py](hy_v4_flash/mla_utils.py) | Shared target/draft MLA addressing, C8 dequantization and CANN/BMM helpers; [operator contract](docs/hy4_mla_utils.md). |

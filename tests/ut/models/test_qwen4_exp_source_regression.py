# SPDX-License-Identifier: Apache-2.0
"""Source-level ownership and MRV2 integration guards for Qwen4Exp."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_qwen4_exp_reuses_upstream_vllm_model_ownership() -> None:
    model = _source("vllm_ascend/models/qwen4_exp/model.py")
    qsa = _source("vllm_ascend/models/qwen4_exp/qsa.py")
    mtp = _source("vllm_ascend/models/qwen4_exp/mtp.py")

    assert "vllm.models.qwen4_exp.amd" in model
    assert "vllm.models.qwen4_exp.amd" in qsa
    assert "vllm.models.qwen4_exp.amd" in mtp
    assert "vllm.model_executor.models.qwen4_exp" not in model + qsa + mtp

    model_root = ROOT / "vllm_ascend/models/qwen4_exp"
    for platform_neutral_dir in ("amd", "common", "config", "nvidia"):
        assert not (model_root / platform_neutral_dir).exists()


def test_qwen4_exp_ascend_wrapper_reuses_upstream_pp_sp_control_flow() -> None:
    model = _source("vllm_ascend/models/qwen4_exp/model.py")
    mtp = _source("vllm_ascend/models/qwen4_exp/mtp.py")
    model_state = _source("vllm_ascend/models/qwen4_exp/model_state.py")
    ple = _source("vllm_ascend/models/qwen4_exp/ple.py")
    assert "class AscendQwen4ExpDecoderLayer(PCPBlockLayoutMixin, upstream_model.Qwen4ExpDecoderLayer)" in model
    assert "configure_pcp_block_layout(model_layers)" in model
    assert model.count("def forward(") == 1
    assert "for layer_idx" not in model
    assert "output = super().forward(" in model
    assert 'sp_all_gather(output["hidden_states"])' in model
    assert '"hidden_states": sp_shard(hidden_states)' in model
    assert "intermediate_tensors.tensors" in model
    assert "output.tensors" in model
    assert "pp_intermediate_tensors_are_full_tokens = True" in model
    assert "upstream_model.sp_all_gather = sp_all_gather" in model
    assert "upstream_model.sp_reduce_scatter = _qwen4_exp_sp_reduce_scatter" in model
    assert "upstream_model.sp_shard = sp_shard" in model
    assert "upstream_ple.sp_all_gather = sp_all_gather" in model
    assert "upstream_ple.sp_reduce_scatter = sp_reduce_scatter" in model
    assert "upstream_ple.sp_shard = sp_shard" in model
    assert "upstream_model.Qwen4ExpQSAAttention = AscendQwen4ExpQSAAttention" in model
    assert "AscendQwen4ExpSparseMoeBlock" not in model
    assert "upstream_model.Qwen4ExpSparseMoeBlock" not in model
    assert "inputs_embeds: torch.Tensor | None = None" in model
    assert "inputs_embeds=inputs_embeds" in model
    assert "hidden_states.shape[0] == positions.shape[-1]" not in model + mtp
    assert "if self.use_hc_sequence_parallel:" in mtp
    assert "hidden_states = sp_shard(hidden_states)" in mtp
    assert "sequence_parallel_chunk" not in model + mtp
    assert "hidden_states = sp_all_gather(hidden_states)" not in mtp
    assert "torch.cat((multi_hidden, sample_hidden_states), dim=-1)" in mtp
    assert not (ROOT / "vllm_ascend/patch/platform/patch_qwen4_exp_pp.py").exists()
    assert "ple_layer_ids = []" not in model_state
    assert "if intermediate_tensors is None:" in mtp
    assert "get_npu_view_from_cpu_tensor" not in ple


def test_qwen4_exp_registry_uses_ascend_wrappers() -> None:
    registry = _source("vllm_ascend/models/__init__.py")
    for architecture, wrapper in (
        ("Qwen4ExpForCausalLM", "AscendQwen4ExpForCausalLM"),
        (
            "Qwen4ExpForConditionalGeneration",
            "AscendQwen4ExpForConditionalGeneration",
        ),
        ("Qwen4ExpMTP", "AscendQwen4ExpMTP"),
    ):
        assert f'"{architecture}"' in registry
        assert f"vllm_ascend.models.qwen4_exp:{wrapper}" in registry


def test_qwen4_exp_is_wired_only_through_mrv2() -> None:
    model = _source("vllm_ascend/models/qwen4_exp/model.py")
    model_state = _source("vllm_ascend/models/qwen4_exp/model_state.py")
    v2_attn = _source("vllm_ascend/worker/v2/attn_utils.py")
    v2_speculator = _source("vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py")

    assert "get_model_state_cls" in model
    assert "AscendQwen4ExpModelState" in model
    assert "Qwen4ExpModelState" in model_state
    assert "AscendMambaHybridModelState" in model_state
    assert "build_qwen4_kv_cache_layout" in v2_attn
    assert "QSAMetadataBuilder" in v2_attn
    assert "AscendQSABackend" in v2_speculator
    assert 'self.attn_architecture = "QSA"' in v2_speculator


def test_qsa_hot_paths_do_not_add_host_tensor_syncs() -> None:
    qsa_sources = "\n".join(
        _source(path)
        for path in (
            "vllm_ascend/models/qwen4_exp/qsa.py",
            "vllm_ascend/models/qwen4_exp/ops.py",
            "vllm_ascend/models/qwen4_exp/lightning_indexer.py",
            "vllm_ascend/ops/triton/qwen4_exp/qsa.py",
            "vllm_ascend/ops/triton/qwen4_exp/qsa_rmsnorm_mrope.py",
            "vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py",
        )
    )
    assert ".item(" not in qsa_sources
    assert "torch.equal(" not in qsa_sources
    # Position clamping may be fused into RoPE; its numerical boundary cases
    # are covered by the per-operator *_mrope.py NPU tests, not launch counts.


def test_qsa_metadata_ignores_full_graph_dummy_request_boundaries() -> None:
    attn_utils = _source("vllm_ascend/worker/v2/attn_utils.py")
    branch_start = attn_utils.index("isinstance(attn_metadata_builder, QSAMetadataBuilder)")
    branch_end = attn_utils.index("metadata_variants =", branch_start)
    branch = attn_utils[branch_start:branch_end]

    assert "num_reqs > num_actual_reqs" in branch
    assert "query_start_loc_cpu=layer_common.query_start_loc_cpu[" in branch
    assert ": num_actual_reqs + 1" in branch


def test_qsa_uses_fused_sparse_backends_and_qkv_projection() -> None:
    qsa = _source("vllm_ascend/models/qwen4_exp/qsa.py")
    lightning = _source("vllm_ascend/models/qwen4_exp/lightning_indexer.py")
    assert "return qsa_select_paged_tokens_lightning_v2(" in qsa
    assert "return dispatch_qsa_attention(" in qsa
    assert "torch.ops.vllm.triton_qsa_rmsnorm_mrope(" in qsa
    assert "torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(" in qsa
    assert "torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(" in qsa
    assert "qsa_store_key_position_rows_fused(" in qsa
    assert "def _project_qkv_gate(" in qsa
    assert "use_qsa_hotpath()" in qsa
    assert "gated = flat_output * torch.sigmoid" in qsa
    assert "return self.token_topk // self.compress_ratio + self.compress_ratio - 1" in qsa
    assert "return self.token_topk + self.compress_ratio - 1" in qsa
    assert "selected_indices[:, :packed_width]" in qsa
    assert "output_width = packed_width if hotpath else token_topk + compress_ratio - 1" in lightning
    assert "if not hotpath:" in lightning
    assert "out.fill_(-1)" in lightning
    for fallback in (
        "qsa_select_paged_tokens_reference",
        "qsa_select_paged_tokens_triton",
        "qsa_sparse_paged_attention_reference",
        "qsa_sparse_paged_attention(",
        "VLLM_ASCEND_FORCE_QSA_REFERENCE",
        "VLLM_ASCEND_ENABLE_QSA_LIGHTNING_INDEXER",
        "VLLM_ASCEND_ENABLE_QSA_INDEXER_FUSED_NORM_ROPE",
        "VLLM_ASCEND_ENABLE_QSA_MAIN_FUSED_NORM_ROPE",
    ):
        assert fallback not in qsa


def test_qsa_fuses_main_kv_store_only_for_supported_non_pcp_batches() -> None:
    qsa = _source("vllm_ascend/models/qwen4_exp/qsa.py")

    assert "if not use_qsa_hotpath() or pcp_context is not None or skip_topk:" in qsa
    assert "key.ndim != 3 or value.shape != key.shape or key.shape[1] != 1" in qsa
    assert "slot_mapping.numel()) < num_tokens" in qsa
    assert "key_cache.shape[2] != 1 or key_cache.shape[3] != key.shape[2]" in qsa
    assert "key.dtype == value.dtype == key_cache.dtype == value_cache.dtype" in qsa
    assert "key.device == value.device == key_cache.device == value_cache.device == slot_mapping.device" in qsa
    assert "main_key=key if can_fuse_main_store else None" in qsa
    assert "main_key_cache=fused_key_cache if can_fuse_main_store else None" in qsa
    assert "if not can_fuse_main_store:" in qsa

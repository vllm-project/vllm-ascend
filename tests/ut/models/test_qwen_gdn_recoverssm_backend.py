# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for A5 RecoverSSM contracts and backend binding."""

from functools import lru_cache, partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.qwen_gdn_recoverssm import supports_tilelang_gdn_recoverssm
from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter as provider


def _config(tp=8, *, dense=False):
    architecture = "Qwen3_5ForConditionalGeneration" if dense else "Qwen4ExpForConditionalGeneration"
    hf = NS(
        model_type="qwen3_5_text" if dense else "qwen4_exp_text",
        linear_num_key_heads=16,
        linear_num_value_heads=48 if dense else 64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    return NS(
        attention_config=NS(hisparse_config=None),
        model_config=NS(architecture=architecture, hf_text_config=hf, dtype=torch.bfloat16),
        cache_config=NS(
            use_replayssm=True,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="bfloat16",
            mamba_cache_mode="align",
            enable_prefix_caching=True,
        ),
        parallel_config=NS(tensor_parallel_size=tp),
        speculative_config=NS(num_speculative_tokens=3, method="mtp" if dense else None),
    )


def _init_gdn_layer(monkeypatch, cfg, **kwargs):
    """Exercise the shared Qwen GDN constructor without loading weights."""
    from vllm_ascend.patch.worker import patch_qwen3_5

    monkeypatch.setattr(patch_qwen3_5, "_GDN_ORIGINAL_INIT", lambda layer: None)
    monkeypatch.setattr(patch_qwen3_5, "initialize_packed_conv_weight", lambda layer: None)
    monkeypatch.setattr(patch_qwen3_5, "initialize_gdn_checkpoints", lambda layer: None)
    num_spec = cfg.speculative_config.num_speculative_tokens if cfg.speculative_config else 0
    layer = NS(vllm_config=cfg, num_spec=num_spec, **kwargs)
    patch_qwen3_5._gdn_init_with_packed_weight(layer)
    return layer


@pytest.mark.parametrize("dense,tp", [(False, 8), (True, 1), (True, 2)], ids=["qwen4", "27b-tp1", "27b-tp2"])
@pytest.mark.parametrize(
    "device_type,has_tilelang",
    [
        (AscendDeviceType.A5, True),
        (AscendDeviceType.A5, False),
        (AscendDeviceType.A3, True),
        (AscendDeviceType.A2, True),
    ],
)
def test_verify_and_commit_share_cache_backend(monkeypatch, device_type, has_tilelang, dense, tp):
    """Warmup must see the final cache views exactly once per group on both model-state paths."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    profile = Mock(return_value=get_hardware_profile(device_type))
    monkeypatch.setattr(provider, "get_current_hardware_profile", profile)
    monkeypatch.setattr(provider, "HAS_TILELANG", has_tilelang)
    cfg = _config(tp, dense=dense)
    hk, hv = 16 // tp, (48 if dense else 64) // tp
    conv = torch.empty(4, 6, (2 * hk + hv) * 128, dtype=torch.bfloat16)
    checkpoint = torch.empty(4, hv, 128, 128, dtype=torch.bfloat16)
    replay = torch.empty(4, hv, 4, 257)
    layer = _init_gdn_layer(
        monkeypatch,
        cfg,
        num_k_heads=16,
        tp_size=tp,
        kv_cache=(),
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv, dtype=torch.bfloat16),
    )
    expected_tilelang = device_type == AscendDeviceType.A5 and has_tilelang
    assert layer.use_tilelang_gdn_recoverssm is expected_tilelang
    assert profile.call_count == int(has_tilelang)
    profile.side_effect = AssertionError("Only layer initialization should query TileLang hardware support")
    cfg.compilation_config = NS(static_forward_context={"gdn": layer, "full_attn": NS()})
    cfg.scheduler_config = NS(max_num_seqs=16)
    tilelang, triton = Mock(), Mock()
    resolve = Mock(return_value=tilelang)
    monkeypatch.setattr(provider, "resolve_tilelang_ops", resolve)
    monkeypatch.setattr(provider, "_triton_verify", triton.verify)
    monkeypatch.setattr(provider, "_triton_commit", triton.commit)
    monkeypatch.setattr(provider, "prepare_commit_plan", triton.plan)
    monkeypatch.setattr(provider, "compact_conv_state", triton.compact)
    monkeypatch.setattr(provider, "_tilelang_ops", lru_cache(provider._tilelang_ops.__wrapped__))

    def bind_pages(self, kv_cache_config, block_tables):
        layer.kv_cache = (conv.transpose(1, 2) if is_conv_state_dim_first() else conv, checkpoint, replay)

    monkeypatch.setattr(MambaHybridModelState, "initialize_kv_cache", bind_pages)
    state = object.__new__(AscendMambaHybridModelState if dense else AscendQwen4ExpModelState)
    state.vllm_config = cfg
    state.recoverssm = Mock()
    # Main stores the block size on the group, vLLM 0.34 on its spec.
    for group in (NS(block_size=1024), NS(kv_cache_spec=NS(block_size=512))):
        group.layer_names = ["gdn", "full_attn"]
        state.initialize_kv_cache(NS(kv_cache_groups=[group], hisparse_host_num_blocks=None), Mock())

    packed = torch.empty(1, 4, 2 * hk + hv, 128, dtype=torch.bfloat16)
    q, k, v = packed.split((hk, hk, hv), dim=2)
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    gates = torch.empty(4, hv, dtype=torch.bfloat16)
    indices, offsets, accepted = (torch.tensor(values, dtype=torch.int32) for values in ([1], [0, 4], [2]))
    selected = tilelang if expected_tilelang else triton
    tilelang.can_use_chunked_verify.return_value = True
    tilelang.verify.return_value = triton.verify.return_value = out
    verify = partial(
        provider.gdn_recoverssm_verify,
        layer.A_log,
        gates,
        gates,
        layer.dt_bias,
        q,
        k,
        v,
        checkpoint_state=checkpoint,
        replay_cache=replay.view_as(replay),
        query_start_loc=offsets,
        state_indices=indices,
        spec_query_len=4,
        out=out,
    )
    assert verify(use_tilelang=layer.use_tilelang_gdn_recoverssm) is out
    assert selected.verify.call_args.args[4] is q
    assert selected.verify.call_args.kwargs["out"] is out
    context = GDNRecoverSSMCommitContext.create([layer], spec_query_len=4, max_num_reqs=16)
    mapping = torch.tensor([0], dtype=torch.int32)
    context.commit(accepted, indices, offsets, request_indices=mapping, commit_conv=False)
    if selected is tilelang:
        # With CPU tensors, leave both defaults to the operator contract.
        resolve.assert_called_once()
        options = resolve.call_args.args[0]
        assert (options["local_num_k_heads"], options["local_num_v_heads"]) == (hk, hv)
        assert options["state_dtype"] == "bfloat16"
        assert "max_cube_blocks" not in options and "max_vector_blocks" not in options
        calls = tilelang.register_warmup.call_args_list
        assert [call.kwargs["block_sizes"] for call in calls] == [(1024,), (512,)]
        assert all(call.kwargs["replay_stride"] == replay.stride() for call in calls)
        assert all(call.kwargs["conv_channels"] == conv.shape[-1] and call.kwargs["num_layers"] == 1 for call in calls)
        assert tilelang.commit.call_args.args[0] is tilelang.prepare_commit.return_value
        assert tilelang.commit.call_args.kwargs["mapping"] is mapping
        assert not tilelang.commit.call_args.kwargs["commit_conv"]
        assert not triton.mock_calls
        tilelang.can_use_chunked_verify.return_value = False
        assert verify(use_tilelang=True) is out
        triton.verify.assert_called_once()
        # A fresh operator cache must not leave the context calling stale kernels.
        provider._tilelang_ops.cache_clear()
        replacement = Mock()
        resolve.return_value = replacement
        context.commit(accepted, indices, offsets, commit_conv=False)
        assert replacement.commit.call_args.args[0] is tilelang.prepare_commit.return_value
        # One layer without a TileLang candidate keeps the entire Commit group on Triton.
        other = NS(kv_cache=layer.kv_cache, num_k_heads=16, tp_size=tp)
        mixed = GDNRecoverSSMCommitContext.create([layer, other], spec_query_len=4, max_num_reqs=16)
        assert mixed.commit_layout is None
    else:
        resolve.assert_not_called()
        assert triton.plan.call_args.kwargs["request_indices"] is mapping
        triton.commit.assert_called_once()
        triton.compact.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_config.architecture", "Qwen3_5MoeForConditionalGeneration"),
        ("model_config.hf_text_config.model_type", "qwen3_5_moe_text"),
        ("model_config.hf_text_config.linear_num_value_heads", 32),
        ("model_config.hf_text_config.linear_num_key_heads", 8),
        ("model_config.hf_text_config.linear_key_head_dim", 64),
        ("model_config.hf_text_config.linear_value_head_dim", 64),
        ("speculative_config.method", "dflash"),
    ],
)
def test_dense_mtp_target_requires_supported_gdn_layout(field, value):
    cfg = _config(1, dense=True)
    assert supports_tilelang_gdn_recoverssm(cfg)
    obj = cfg
    *path, name = field.split(".")
    for component in path:
        obj = getattr(obj, component)
    setattr(obj, name, value)
    assert not supports_tilelang_gdn_recoverssm(cfg)


def test_tilelang_candidate_requires_supported_model_and_recovery(monkeypatch):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    cfg = _config(dense=True)
    assert _init_gdn_layer(monkeypatch, cfg).use_tilelang_gdn_recoverssm
    cfg.model_config.hf_text_config.linear_num_value_heads = 32
    layer = _init_gdn_layer(monkeypatch, cfg)
    assert layer.use_gdn_recoverssm and not layer.use_tilelang_gdn_recoverssm
    cfg = _config(dense=True)
    cfg.cache_config.use_replayssm = False
    assert not _init_gdn_layer(monkeypatch, cfg).use_tilelang_gdn_recoverssm
    cfg.cache_config.use_replayssm = True
    cfg.speculative_config = None
    assert not _init_gdn_layer(monkeypatch, cfg).use_tilelang_gdn_recoverssm


@pytest.mark.parametrize("dense,hk,hv", [(False, 2, 8), (True, 16, 48)])
def test_short_windows_use_tilelang_for_bf16(monkeypatch, dense, hk, hv):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _config(16 // hk, dense=dense)
    state = torch.empty(1, hv, 128, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(provider, "_tilelang_ops", lambda *args: "selected")
    for drafts in (1, 2):
        config.speculative_config.num_speculative_tokens = drafts
        assert _init_gdn_layer(monkeypatch, config).use_tilelang_gdn_recoverssm
        assert provider._resolve_ops(state, hk, drafts + 1) == "selected"
        assert provider._resolve_ops(state.float(), hk, drafts + 1) is None
    config.speculative_config.num_speculative_tokens = 4
    assert not _init_gdn_layer(monkeypatch, config).use_tilelang_gdn_recoverssm
    config.speculative_config.num_speculative_tokens = 3
    assert provider._resolve_ops(state.float(), hk, 4) == "selected"
    if dense:
        config.speculative_config.method = "qwen3_5_mtp"
    assert _init_gdn_layer(monkeypatch, config).use_tilelang_gdn_recoverssm
    monkeypatch.setattr(provider, "HAS_TILELANG", False)
    for drafts in (1, 2):
        config.speculative_config.num_speculative_tokens = drafts
        assert not _init_gdn_layer(monkeypatch, config).use_tilelang_gdn_recoverssm
    config.speculative_config.draft_model_config = config.model_config
    assert not supports_tilelang_gdn_recoverssm(config)
    config.speculative_config.draft_model_config = None
    config.model_config.architecture = "Qwen3NextForCausalLM"
    config.model_config.hf_text_config.model_type = "qwen3_next"
    assert not supports_tilelang_gdn_recoverssm(config)


def test_checkpoint_contract_and_invalid_geometry(monkeypatch):
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    with pytest.raises(ValueError, match="TP must divide"):
        provider.register_gdn_warmup(_config(tp=3), 1024, [], (), 4, 3, None)
    with pytest.raises(ValueError, match="BF16 or FP32"):
        provider._resolve_ops(torch.empty(1, 8, 128, 128, dtype=torch.float16), 2, 4)

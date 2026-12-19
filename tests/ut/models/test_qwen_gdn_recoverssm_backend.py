# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for A3 and A5 RecoverSSM contracts and backend binding."""

from functools import lru_cache, partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import recoverssm_gdn as recovery
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext, prepare_gdn_recoverssm
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter as provider


def _config(tp=8):
    hf = NS(
        model_type="qwen4_exp_text",
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    return NS(
        model_config=NS(architecture="Qwen4ExpForConditionalGeneration", hf_text_config=hf, dtype=torch.bfloat16),
        cache_config=NS(
            use_replayssm=True,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="bfloat16",
            mamba_cache_mode="align",
            enable_prefix_caching=True,
        ),
        parallel_config=NS(tensor_parallel_size=tp),
        speculative_config=NS(num_speculative_tokens=3),
    )


@pytest.mark.parametrize(
    "device_type,has_tilelang",
    [(AscendDeviceType.A5, True), (AscendDeviceType.A5, False), (AscendDeviceType.A2, True)],
)
def test_verify_and_commit_share_cache_backend(monkeypatch, device_type, has_tilelang):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(recovery, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(provider, "HAS_TILELANG", has_tilelang)
    cfg = _config()
    conv = torch.empty(4, 6, 1536, dtype=torch.bfloat16)
    checkpoint = torch.empty(4, 8, 128, 128, dtype=torch.bfloat16)
    replay = torch.empty(4, 8, 4, 257)
    layer = NS(
        vllm_config=cfg,
        use_gdn_recoverssm=True,
        num_k_heads=16,
        tp_size=8,
        kv_cache=(conv.transpose(1, 2) if is_conv_state_dim_first() else conv, checkpoint, replay),
        A_log=torch.zeros(8),
        dt_bias=torch.zeros(8, dtype=torch.bfloat16),
    )
    cfg.compilation_config = NS(static_forward_context={"gdn": layer, "ple": NS()})
    cfg.scheduler_config = NS(max_num_seqs=16)
    tilelang, triton = Mock(), Mock()
    resolve = Mock(return_value=tilelang)
    monkeypatch.setattr(provider, "resolve_tilelang_ops", resolve)
    monkeypatch.setattr(provider, "_triton_verify", triton.verify)
    monkeypatch.setattr(recovery, "_triton_commit", triton.commit)
    monkeypatch.setattr(recovery, "prepare_commit_plan", triton.plan)
    monkeypatch.setattr(recovery, "compact_conv_state", triton.compact)
    monkeypatch.setattr(provider, "_tilelang_ops", lru_cache(provider._tilelang_ops.__wrapped__))
    # Main stores the block size on the group, vLLM 0.34 on its spec.
    for group in (NS(block_size=1024), NS(kv_cache_spec=NS(block_size=512))):
        group.layer_names = ["gdn", "ple"]
        prepare_gdn_recoverssm(cfg, NS(kv_cache_groups=[group]))

    packed = torch.empty(1, 4, 12, 128, dtype=torch.bfloat16)
    q, k, v = packed.split((2, 2, 8), dim=2)
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    gates = torch.empty(4, 8, dtype=torch.bfloat16)
    indices, offsets, accepted = (torch.tensor(values, dtype=torch.int32) for values in ([1], [0, 4], [2]))
    selected = tilelang if device_type == AscendDeviceType.A5 and has_tilelang else triton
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
    assert verify(use_tilelang=provider.uses_tilelang_gdn_recovery(cfg)) is out
    assert selected.verify.call_args.args[4] is q
    assert selected.verify.call_args.kwargs["out"] is out
    context = GDNRecoverSSMCommitContext.create([layer], spec_query_len=4, max_num_reqs=16)
    monkeypatch.setattr(provider, "get_current_hardware_profile", Mock(side_effect=AssertionError("late probe")))
    mapping = torch.tensor([0], dtype=torch.int32)
    context.commit(accepted, indices, offsets, request_indices=mapping, commit_conv=False)
    if selected is tilelang:
        # With CPU tensors, leave both defaults to the operator contract.
        resolve.assert_called_once()
        options = resolve.call_args.args[0]
        assert (options["local_num_k_heads"], options["local_num_v_heads"]) == (2, 8)
        assert options["state_dtype"] == "bfloat16"
        assert "max_cube_blocks" not in options and "max_vector_blocks" not in options
        calls = tilelang.register_warmup.call_args_list
        assert [call.kwargs["block_sizes"] for call in calls] == [(1024,), (512,)]
        assert all(call.kwargs["replay_stride"] == replay.stride() for call in calls)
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
    else:
        resolve.assert_not_called()
        assert triton.plan.call_args.kwargs["request_indices"] is mapping
        triton.commit.assert_called_once()
        triton.compact.assert_not_called()


def test_short_windows_use_tilelang_for_bf16(monkeypatch):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    config = _config()
    state = torch.empty(1, 8, 128, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(provider, "_tilelang_ops", lambda *args: "selected")
    for drafts in (1, 2):
        config.speculative_config.num_speculative_tokens = drafts
        assert provider.uses_tilelang_gdn_recovery(config)
        assert provider._resolve_ops(state, 2, drafts + 1) == "selected"
        assert provider._resolve_ops(state.float(), 2, drafts + 1) is None
    config.speculative_config.num_speculative_tokens = 4
    assert not provider.uses_tilelang_gdn_recovery(config)
    config.speculative_config.num_speculative_tokens = 3
    config.model_config.architecture = "Qwen3NextForCausalLM"
    config.model_config.hf_text_config.model_type = "qwen3_next"
    assert not provider.uses_tilelang_gdn_recovery(config)
    monkeypatch.setattr(provider, "HAS_TILELANG", False)
    for window in (2, 3):
        assert provider._resolve_ops(state, 2, window) is None


def test_checkpoint_contract_and_invalid_geometry(monkeypatch):
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    with pytest.raises(ValueError, match="TP must divide"):
        provider.register_gdn_warmup(_config(tp=3), 1024, [], (), 4, 3, None)
    with pytest.raises(ValueError, match="BF16 or FP32"):
        provider._resolve_ops(torch.empty(1, 8, 128, 128, dtype=torch.float16), 2, 4)


@pytest.mark.parametrize(
    "arch,mtype,global_hv",
    [
        ("Qwen4ExpForConditionalGeneration", "qwen4_exp_text", 48),
        ("Qwen4MoeForConditionalGeneration", "qwen4_moe_text", 32),
    ],
)
def test_a3_ascendc_verify_weight_reload_and_norm_fusion(monkeypatch, arch, mtype, global_hv):
    from vllm_ascend.attention import gdn as gdn_mod
    from vllm_ascend.ops import gdn_recoverssm_ascendc as kernels

    monkeypatch.setattr(recovery, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(torch.ops, "_C_ascend", Mock(), raising=False)
    monkeypatch.setattr(kernels, "prepare_verify_step_meta", Mock(return_value=torch.zeros(8, dtype=torch.int64)))

    tp, hv = 2, global_hv // 2
    cfg = _config(tp=tp)
    cfg.model_config.architecture, cfg.model_config.hf_text_config.model_type = arch, mtype
    cfg.model_config.hf_text_config.linear_num_value_heads = global_hv

    layer = torch.nn.Module()
    layer.vllm_config, layer.use_gdn_recoverssm, layer.prefix = cfg, True, "gdn.0"
    layer.num_k_heads, layer.num_v_heads, layer.tp_size = 16, global_hv, tp
    layer.head_k_dim, layer.head_v_dim, layer.num_spec = 128, 128, 3
    layer.get_state_dtype = lambda: (torch.bfloat16, torch.bfloat16, torch.float32)
    layer.A_log = torch.nn.Parameter(torch.linspace(-1.0, 0.5, hv))
    layer.dt_bias = torch.nn.Parameter(torch.zeros(hv, dtype=torch.bfloat16))
    layer.norm = Mock(side_effect=lambda x, z: x + z)
    layer.norm.weight = torch.ones(128, dtype=torch.bfloat16)
    layer.norm.eps, layer.norm.activation = 1e-6, "silu"
    layer.norm.norm_before_gate, layer.norm.group_size = True, 128

    gdn_mod._refresh_recurrent_gate_bias(layer)
    ptr = layer._recoverssm_exp_A_log_fp32.data_ptr()
    with torch.no_grad():
        layer.A_log.add_(0.25)
    gdn_mod._refresh_recurrent_gate_bias(layer)
    assert layer._recoverssm_exp_A_log_fp32.data_ptr() == ptr
    assert layer._recoverssm_fuse_norm

    state = torch.zeros(4, hv, 128, 128, dtype=torch.bfloat16)
    idx, loc = torch.tensor([1], dtype=torch.int32), torch.tensor([0, 4], dtype=torch.int32)
    assert recovery.is_ascendc_gdn_candidate(cfg)
    meta = NS()
    for _ in range(2):
        recovery._get_ascendc_step_meta(meta, kernels, loc, idx, pages=4, state_stride=state.stride(0), tokens=4)
    kernels.prepare_verify_step_meta.assert_called_once()
    monkeypatch.setattr(kernels, "has_ascendc_recoverssm_ops", lambda: False)
    assert recovery.ascendc_gdn_ops() is None


def test_a3_ascendc_commit_and_fallbacks(monkeypatch):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from vllm_ascend.ops import gdn_recoverssm_ascendc as kernels

    monkeypatch.setattr(recovery, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(kernels, "has_ascendc_recoverssm_ops", lambda: True)
    plan, compact_c, commit_c, compact_triton, commit_triton = Mock(), Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(recovery, "prepare_commit_plan", plan)
    monkeypatch.setattr(kernels, "gdn_recoverssm_compact", compact_c)
    monkeypatch.setattr(kernels, "gdn_recoverssm_commit_bf16", commit_c)
    monkeypatch.setattr(recovery, "compact_conv_state", compact_triton)
    monkeypatch.setattr(recovery, "_triton_commit", commit_triton)

    def _layer(dim_stride_one: bool):
        conv_dim_first = (
            torch.zeros(4, 6, 4096, dtype=torch.bfloat16).transpose(1, 2)
            if dim_stride_one
            else torch.zeros(4, 4096, 6, dtype=torch.bfloat16)
        )
        conv_view = conv_dim_first if is_conv_state_dim_first() else conv_dim_first.transpose(1, 2)
        return NS(
            vllm_config=_config(tp=2),
            num_k_heads=16,
            tp_size=2,
            kv_cache=(
                conv_view,
                torch.zeros(4, 16, 128, 128, dtype=torch.bfloat16),
                torch.zeros(4, 16, 4, 257, dtype=torch.float32),
            ),
        )

    ctx = GDNRecoverSSMCommitContext.create([_layer(True)], spec_query_len=4, max_num_reqs=256)
    assert ctx.ascendc_ops is kernels
    acc, idx, loc = (torch.tensor(v, dtype=torch.int32) for v in ([2], [1], [0, 4]))
    with monkeypatch.context() as bound:
        bound.setattr(recovery, "ascendc_gdn_ops", Mock(side_effect=AssertionError("late probe")))
        bound.setattr(kernels, "select_compact_tile", Mock(side_effect=AssertionError("late selection")))
        ctx.commit(acc, idx, loc, commit_conv=True)
    plan.assert_called_once()
    compact_c.assert_called_once()
    commit_c.assert_called_once()

    GDNRecoverSSMCommitContext.create([_layer(False)], spec_query_len=4, max_num_reqs=16).commit(
        acc, idx, loc, commit_conv=True
    )
    compact_triton.assert_called_once()
    assert commit_c.call_count == 2

    ctx = GDNRecoverSSMCommitContext.create([_layer(True)], spec_query_len=4, max_num_reqs=257)
    assert ctx.ascendc_ops is None
    ctx.commit(acc, idx, loc, commit_conv=False)
    many = torch.ones(257, dtype=torch.int32)
    ctx.commit(many, many, torch.arange(0, 258 * 4, 4, dtype=torch.int32), commit_conv=False)
    assert commit_triton.call_count == 2

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for A5 RecoverSSM contracts and backend binding."""

from functools import lru_cache, partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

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
    monkeypatch.setattr(provider, "_triton_commit", triton.commit)
    monkeypatch.setattr(provider, "prepare_commit_plan", triton.plan)
    monkeypatch.setattr(provider, "compact_conv_state", triton.compact)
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
    config.model_config.architecture = "Qwen3_5MoeForConditionalGeneration"
    config.model_config.hf_config = NS(architectures=[config.model_config.architecture])
    config.model_config.hf_text_config.model_type = "qwen3_5_moe_text"
    assert provider.uses_tilelang_gdn_recovery(config)
    config.speculative_config.draft_model_config = config.model_config
    assert not provider.uses_tilelang_gdn_recovery(config)
    config.speculative_config.draft_model_config = object()
    config.model_config.architecture = "Qwen3NextForCausalLM"
    config.model_config.hf_config.architectures = [config.model_config.architecture]
    config.model_config.hf_text_config.model_type = "qwen3_next"
    assert provider.uses_tilelang_gdn_recovery(config)
    config.model_config.hf_text_config.model_type = "unsupported_model"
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

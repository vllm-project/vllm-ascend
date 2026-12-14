# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for A5 RecoverSSM contracts and backend binding."""

from functools import lru_cache
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter as provider


def _config(tp=8):
    hf = NS(linear_num_key_heads=16, linear_num_value_heads=64, linear_key_head_dim=128, linear_value_head_dim=128)
    return NS(
        model_config=NS(hf_text_config=hf, dtype=torch.bfloat16),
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


@pytest.mark.parametrize("device_type", [AscendDeviceType.A5, AscendDeviceType.A2])
def test_verify_and_commit_share_cache_backend(monkeypatch, device_type):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    cfg = _config()
    conv = torch.empty(4, 6, 1536, dtype=torch.bfloat16)
    checkpoint = torch.empty(4, 8, 128, 128, dtype=torch.bfloat16)
    replay = torch.empty(4, 8, 4, 257)
    layer = NS(
        use_gdn_recoverssm=True,
        num_k_heads=16,
        tp_size=8,
        kv_cache=(conv.transpose(1, 2) if is_conv_state_dim_first() else conv, checkpoint, replay),
        A_log=torch.zeros(8),
        dt_bias=torch.zeros(8, dtype=torch.bfloat16),
    )
    cfg.compilation_config = NS(static_forward_context={"gdn": layer, "ple": NS()})
    cfg.scheduler_config = NS(max_num_seqs=16)
    groups = NS(kv_cache_groups=[NS(layer_names=["gdn", "ple"], kv_cache_spec=NS(block_size=1024))])
    tilelang, triton = Mock(), Mock()
    resolve = Mock(return_value=tilelang)
    monkeypatch.setattr(provider, "resolve_tilelang_ops", resolve)
    monkeypatch.setattr(provider, "_triton_verify", triton.verify)
    monkeypatch.setattr(provider, "_triton_commit", triton.commit)
    monkeypatch.setattr(provider, "prepare_commit_plan", triton.plan)
    monkeypatch.setattr(provider, "compact_conv_state", triton.compact)
    monkeypatch.setattr(provider, "_tilelang_ops", lru_cache(provider._tilelang_ops.__wrapped__))
    provider.prepare_gdn_recoverssm(cfg, groups)

    packed = torch.empty(1, 4, 12, 128, dtype=torch.bfloat16)
    q, k, v = packed.split((2, 2, 8), dim=2)
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    gates = torch.empty(4, 8, dtype=torch.bfloat16)
    indices, offsets, accepted = (torch.tensor(values, dtype=torch.int32) for values in ([1], [0, 4], [2]))
    selected = tilelang if device_type == AscendDeviceType.A5 else triton
    selected.verify.side_effect = lambda *args, **kw: kw["out"]
    result = provider.gdn_recoverssm_verify(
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
    assert result is out and selected.verify.call_args.args[4] is q
    context = GDNRecoverSSMCommitContext.create([layer], spec_query_len=4, max_num_reqs=16)
    mapping = torch.tensor([0], dtype=torch.int32)
    context.commit(accepted, indices, offsets, request_indices=mapping, commit_conv=False)
    if device_type == AscendDeviceType.A5:
        # With CPU tensors, leave both defaults to the operator contract.
        resolve.assert_called_once()
        options = resolve.call_args.args[0]
        assert (options["local_num_k_heads"], options["local_num_v_heads"]) == (2, 8)
        assert options["state_dtype"] == "bfloat16"
        assert "max_cube_blocks" not in options and "max_vector_blocks" not in options
        warmup = tilelang.register_warmup.call_args.kwargs
        assert warmup["replay_stride"] == replay.stride() and warmup["block_sizes"] == (1024,)
        assert tilelang.commit.call_args.args[0] is tilelang.prepare_commit.return_value
        assert tilelang.commit.call_args.kwargs["mapping"] is mapping
        assert not tilelang.commit.call_args.kwargs["commit_conv"]
        assert not triton.mock_calls
    else:
        resolve.assert_not_called()
        assert triton.plan.call_args.kwargs["request_indices"] is mapping
        triton.commit.assert_called_once()
        triton.compact.assert_not_called()


def test_recurrent_only_windows_keep_triton(monkeypatch):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    config = _config()
    state = torch.empty(1, 8, 128, 128, dtype=torch.bfloat16)
    for drafts in (1, 2, 4):
        config.speculative_config.num_speculative_tokens = drafts
        assert not provider.uses_tilelang_gdn_recovery(config)
        assert provider._resolve_ops(state, 2, drafts + 1) is None


def test_a5_missing_runtime_is_not_silently_ignored(monkeypatch):
    monkeypatch.setattr(provider, "HAS_TILELANG", False)
    with pytest.raises(ImportError, match="A5 RecoverSSM"):
        provider.resolve_tilelang_ops({})


def test_checkpoint_contract_and_invalid_geometry(monkeypatch):
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    with pytest.raises(ValueError, match="TP must divide"):
        provider.prepare_gdn_recoverssm(_config(tp=3), NS())
    with pytest.raises(ValueError, match="BF16 or FP32"):
        provider._resolve_ops(torch.empty(1, 8, 128, 128, dtype=torch.float16), 2, 4)

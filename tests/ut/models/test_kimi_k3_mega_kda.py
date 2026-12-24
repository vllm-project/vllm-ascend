# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

import vllm_ascend.ops.kimi_kda as kimi_kda
from vllm_ascend.device.hardware_profile import HardwareCapability


def _make_layer(*, local_num_heads: int = 12, tp_size: int = 8, mega_requested: bool = True):
    layer = kimi_kda.AscendKimiK3DeltaAttention.__new__(kimi_kda.AscendKimiK3DeltaAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "model.layers.0.self_attn"
    layer.hidden_size = 7168
    layer.head_dim = 128
    layer.conv_size = 4
    layer.local_num_heads = local_num_heads
    layer.local_projection_size = local_num_heads * 128
    layer.uses_mixed_projection = True
    layer.use_recoverssm = False
    layer.qkv_layout = None
    layer.pcp_size = 1
    layer.gate_lower_bound = -5.0
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)

    qkv_cols = 3 * layer.local_projection_size
    layer.in_proj_qkvgfab = SimpleNamespace(
        weight=torch.zeros((qkv_cols, 7168), dtype=torch.bfloat16),
        weight_scale=None,
        quant_method=SimpleNamespace(dynamic_mx_quant_scale_alg=0),
    )
    bfg_rows = local_num_heads + 2 * layer.local_projection_size
    layer.fused_bfg_proj = SimpleNamespace(
        weight=torch.zeros((bfg_rows, 7168), dtype=torch.bfloat16),
        f_a_weight=torch.zeros((128, 7168), dtype=torch.bfloat16),
        f_b_weight=torch.zeros((layer.local_projection_size, 128), dtype=torch.bfloat16),
    )
    layer.o_proj = SimpleNamespace(
        weight=torch.zeros((7168, layer.local_projection_size), dtype=torch.bfloat16),
        tp_size=tp_size,
        reduce_results=True,
    )
    layer.o_norm = SimpleNamespace(weight=torch.ones(128, dtype=torch.float32), eps=1e-6)
    layer.A_log = torch.zeros(local_num_heads, dtype=torch.float32)
    layer.dt_bias = torch.zeros(layer.local_projection_size, dtype=torch.float32)
    layer.ascend_conv1d_weight = torch.zeros((4, qkv_cols), dtype=torch.bfloat16)
    layer.kv_cache = (
        torch.zeros((8, 3, qkv_cols), dtype=torch.bfloat16),
        torch.zeros((8, local_num_heads, 128, 128), dtype=torch.float32),
    )

    layer._mega_kda_requested = mega_requested
    layer._mega_kda_ready = False
    layer._mega_kda_op = None
    layer._mega_replay_scratch = None
    layer._mega_accepted_ones = None
    layer._mega_padded_indices = None
    layer._mega_norm_weight = None
    layer._mega_a_log = None
    layer._mega_dt_bias = None
    return layer


def _make_decode_meta(
    *,
    num_decodes: int = 4,
    num_actual_tokens: int = 4,
    num_prefills: int = 0,
    spec_masks=None,
    query_start_loc: torch.Tensor | None = None,
):
    meta = GDNAttentionMetadata.__new__(GDNAttentionMetadata)
    meta.num_prefills = num_prefills
    meta.num_decodes = num_decodes
    meta.num_actual_tokens = num_actual_tokens
    meta.spec_sequence_masks = spec_masks
    meta.non_spec_state_indices_tensor = torch.arange(num_decodes, dtype=torch.int32)
    meta.non_spec_query_start_loc = (
        query_start_loc if query_start_loc is not None else torch.arange(num_decodes + 1, dtype=torch.int32)
    )
    return meta


def test_mega_kda_bsh_decode_routes_and_reuses_buffers(monkeypatch):
    profile = SimpleNamespace(supports=lambda cap: cap == HardwareCapability.FLA_MEGA_RECURRENT_KDA)
    mega_mock = Mock(
        side_effect=lambda **kw: (
            torch.ones_like(kw["hidden_states"]),
            kw["conv_state"],
            kw["replay_u"],
            kw["replay_k"],
            kw["replay_decay"],
        )
    )
    all_reduce_mock = Mock(side_effect=lambda x: x * 2)

    monkeypatch.setattr(kimi_kda, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(kimi_kda, "npu_mega_recurrent_kda", mega_mock)
    monkeypatch.setattr(kimi_kda, "tensor_model_parallel_all_reduce", all_reduce_mock)
    monkeypatch.setattr(kimi_kda, "wait_for_kv_layer_from_connector", lambda _p: None)
    monkeypatch.setattr(kimi_kda, "maybe_save_kv_layer_to_connector", lambda _p, _t: None)

    layer = _make_layer(local_num_heads=12, tp_size=8, mega_requested=True)
    layer._prepare_mega_kda_weights(torch.bfloat16)
    assert layer._mega_kda_ready is True
    # Accepted-ones is pre-allocated at load time (never allocated inside forward / graph capture).
    assert layer._mega_accepted_ones is not None
    assert layer._mega_accepted_ones.shape == (kimi_kda._MEGA_KDA_MAX_TOKENS,)
    # Zero-copy views of contiguous BFG weight rows.
    assert layer._mega_beta_weight.data_ptr() == layer.fused_bfg_proj.weight.data_ptr()

    meta = _make_decode_meta(num_decodes=4, num_actual_tokens=4)
    monkeypatch.setattr(
        kimi_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}),
    )

    hidden = torch.zeros((4, 7168), dtype=torch.bfloat16)
    out1 = layer._try_forward_mega_kda(hidden)
    out2 = layer._try_forward_mega_kda(hidden)

    assert out1 is not None and out1.shape == (4, 7168)
    assert out2 is not None and out2.shape == (4, 7168)
    assert mega_mock.call_count == 2
    assert all_reduce_mock.call_count == 2

    kw1 = mega_mock.call_args_list[0].kwargs
    kw2 = mega_mock.call_args_list[1].kwargs
    assert kw1["hidden_states"].shape == (4, 1, 7168)
    assert kw1["cu_seqlens"] is None
    # Static replay scratch and instance-level accepted-ones buffers are reused with 0 per-step allocations.
    assert kw1["replay_u"] is kw2["replay_u"]
    assert kw1["conv_num_accepted_tokens"].data_ptr() == kw2["conv_num_accepted_tokens"].data_ptr()

    # SP-padded BSH batch (e.g. B=4 -> padded_rows=8 on TP=8) passes -1 for inactive tail slots
    # so MegaRecurrentKda writes exact 0.0 tail rows directly and eliminates per-layer PadV3.
    padded_hidden = torch.zeros((8, 7168), dtype=torch.bfloat16)
    padded_out = layer._try_forward_mega_kda(padded_hidden)
    assert padded_out is not None and padded_out.shape == (8, 7168)
    kw_pad = mega_mock.call_args.kwargs
    assert kw_pad["hidden_states"].shape == (8, 1, 7168)
    assert kw_pad["state_indices"].tolist() == [0, 1, 2, 3, -1, -1, -1, -1]


def test_mega_kda_th_dcp_decode_passes_cu_seqlens(monkeypatch):
    profile = SimpleNamespace(supports=lambda cap: cap == HardwareCapability.FLA_MEGA_RECURRENT_KDA)
    mega_mock = Mock(
        side_effect=lambda **kw: (
            torch.ones_like(kw["hidden_states"]),
            kw["conv_state"],
            kw["replay_u"],
            kw["replay_k"],
            kw["replay_decay"],
        )
    )
    monkeypatch.setattr(kimi_kda, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(kimi_kda, "npu_mega_recurrent_kda", mega_mock)
    monkeypatch.setattr(kimi_kda, "wait_for_kv_layer_from_connector", lambda _p: None)
    monkeypatch.setattr(kimi_kda, "maybe_save_kv_layer_to_connector", lambda _p, _t: None)

    layer = _make_layer(local_num_heads=12, tp_size=1, mega_requested=True)
    layer._prepare_mega_kda_weights(torch.bfloat16)

    qsl = torch.tensor([0, 32, 96, 128], dtype=torch.int32)
    meta = _make_decode_meta(num_decodes=3, num_actual_tokens=128, query_start_loc=qsl)
    monkeypatch.setattr(
        kimi_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}),
    )

    hidden = torch.zeros((128, 7168), dtype=torch.bfloat16)
    out = layer._try_forward_mega_kda(hidden)

    assert out is not None and out.shape == (128, 7168)
    kw = mega_mock.call_args.kwargs
    assert kw["hidden_states"].shape == (128, 7168)
    assert torch.equal(kw["cu_seqlens"], qsl)


@pytest.mark.parametrize(
    ("local_heads", "num_prefills", "num_tokens", "a5_supported"),
    [
        (8, 0, 4, True),      # Unsupported head count (whitelist: {6, 12, 96})
        (12, 1, 4, True),     # Prefill batch must fall back to native
        (12, 0, 385, True),   # Exceeds T <= 384 whitelist
        (12, 0, 4, False),    # Non-A5 hardware must fall back to native
    ],
)
def test_mega_kda_falls_back_cleanly(monkeypatch, local_heads, num_prefills, num_tokens, a5_supported):
    profile = SimpleNamespace(supports=lambda cap: a5_supported and cap == HardwareCapability.FLA_MEGA_RECURRENT_KDA)
    mega_mock = Mock()
    monkeypatch.setattr(kimi_kda, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(kimi_kda, "npu_mega_recurrent_kda", mega_mock)

    layer = _make_layer(local_num_heads=local_heads, tp_size=1, mega_requested=True)
    layer._prepare_mega_kda_weights(torch.bfloat16)

    meta = _make_decode_meta(num_decodes=4, num_actual_tokens=num_tokens, num_prefills=num_prefills)
    monkeypatch.setattr(
        kimi_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: meta}),
    )

    hidden = torch.zeros((num_tokens, 7168), dtype=torch.bfloat16)
    assert layer._try_forward_mega_kda(hidden) is None
    mega_mock.assert_not_called()


def test_mega_kda_rejects_non_bf16_o_proj_and_handles_2d_single_col_indices(monkeypatch):
    profile = SimpleNamespace(supports=lambda cap: cap == HardwareCapability.FLA_MEGA_RECURRENT_KDA)
    mega_mock = Mock(
        side_effect=lambda **kw: (
            torch.ones_like(kw["hidden_states"]),
            kw["conv_state"],
            kw["replay_u"],
            kw["replay_k"],
            kw["replay_decay"],
        )
    )
    monkeypatch.setattr(kimi_kda, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(kimi_kda, "npu_mega_recurrent_kda", mega_mock)
    monkeypatch.setattr(kimi_kda, "wait_for_kv_layer_from_connector", lambda _p: None)
    monkeypatch.setattr(kimi_kda, "maybe_save_kv_layer_to_connector", lambda _p, _t: None)

    # Quantized / non-BF16 o_proj must cleanly disable Mega path instead of silently casting.
    bad_layer = _make_layer(local_num_heads=12, tp_size=1, mega_requested=True)
    bad_layer.o_proj.weight = torch.zeros((7168, 12 * 128), dtype=torch.int8)
    bad_layer._prepare_mega_kda_weights(torch.bfloat16)
    assert bad_layer._mega_kda_ready is False

    # 2D (B, 1) state_indices must reshape zero-copy without launching a Contiguous copy.
    good_layer = _make_layer(local_num_heads=12, tp_size=1, mega_requested=True)
    good_layer._prepare_mega_kda_weights(torch.bfloat16)
    idx_2d = torch.arange(4, dtype=torch.int32).unsqueeze(1)
    meta = _make_decode_meta(num_decodes=4, num_actual_tokens=4)
    meta.non_spec_state_indices_tensor = idx_2d
    monkeypatch.setattr(
        kimi_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={good_layer.prefix: meta}),
    )
    out = good_layer._try_forward_mega_kda(torch.zeros((4, 7168), dtype=torch.bfloat16))
    assert out is not None
    assert mega_mock.call_args.kwargs["state_indices"].data_ptr() == idx_2d.data_ptr()

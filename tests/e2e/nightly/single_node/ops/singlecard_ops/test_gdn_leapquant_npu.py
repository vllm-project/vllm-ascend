# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Validate TP2 physical pages, GQA, boundary folds and cold slot reuse on A5."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn
from vllm_ascend.attention import gdn_attn_builder as builder
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops import gdn_ascendc
from vllm_ascend.ops import gdn_leapquant as ops
from vllm_ascend.ops.gdn_leapquant_state import GDNPageLayout
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires A5 FLA")


@pytest.mark.parametrize(
    "lengths,hk,hv",
    [
        ((33,), 8, 24),
        ((1, 0, 32, 0, 65), 8, 24),
        ((8, 19, 380, 127), 8, 24),
        ((32,) * 16, 8, 24),
        ((0, 1, 31, 0, 32, 33, 64, 65, 0) * 3, 8, 24),
    ],
)
@torch.inference_mode()
def test_direct_fla_matches_native_state(lengths, hk, hv):
    gdn_ascendc.load_append()
    if not hasattr(torch.ops.vllm_ascend, "gdn_ascendc_prefill"):
        pytest.skip("Build with GDN_FLA_CHUNK32_DIR to test the fused epilogue")
    dev = torch.device("npu:0")
    torch.manual_seed(125)
    n, tokens = len(lengths), sum(lengths)
    layout = GDNPageLayout(hk, hv, 128, 128)
    init_device_properties_triton()
    basis = layout.basis(dev)
    offsets = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    meta = builder._build_non_spec_chunked_prefill_metadata(None, offsets, dev, build_device_metadata=False)
    q, k, v = [torch.randn(1, tokens, h, 128, device=dev, dtype=torch.bfloat16) for h in (hk, hk, hv)]
    g = -torch.rand(1, tokens, hv, device=dev)
    beta = torch.randn(1, tokens, hv, device=dev, dtype=torch.bfloat16)
    initial = torch.randn(n, hv, 128, 128, device=dev) * 0.03
    ids = torch.arange(n, 0, -1, device=dev, dtype=torch.int32)
    raw = torch.full((n + 2, layout.checkpoint_words + 8), -1, dtype=torch.int32, device=dev)
    ref = raw.clone()
    expected, state = gdn.DeviceOperator.fla_gdn_prefill(
        q, k, v, g, beta, initial, 128**-0.5, meta, gdn._get_fla_gdn_prefill_op()
    )
    actual = gdn_ascendc.direct_prefill(raw[:, :-8], ids, basis, meta, q, k, v, g, beta, initial)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    valid = torch.tensor(lengths, device=dev) > 0
    ring = torch.zeros(n, layout.ring_words, device=dev)
    slots = torch.arange(n, device=dev, dtype=torch.int32)
    restored = ops.prefill_state(layout, raw[:, :-8], ids, valid, ring=(ring, slots))
    target = state[valid] if state.size(0) == n else state
    error = (restored[valid] - target).norm() / target.norm()
    assert error < 0.025
    assert torch.equal(raw[:, -8:], ref[:, -8:])
    assert torch.equal(raw[ids[~valid].long()], ref[ids[~valid].long()])


@torch.inference_mode()
def test_packed_decode_applies_gate_before_return(monkeypatch):
    # Exercise the attention-core boundary with real packed append and a
    # non-contiguous gate. Isolate the convolution and normalization operators.
    dev = torch.device("npu:0")
    n = 2
    layout = GDNPageLayout(8, 24, 128, 128)
    ids = torch.arange(1, n + 1, dtype=torch.int32, device=dev)
    slots = ids - 1
    lengths = torch.ones_like(ids)
    pool = torch.zeros(n + 1, layout.checkpoint_words, dtype=torch.int32, device=dev)
    ring = torch.zeros(n, layout.ring_words, device=dev)
    basis = layout.basis(dev)
    x = torch.randn(n, 8192, dtype=torch.bfloat16, device=dev)
    qkv = x[:, :5120].contiguous()
    z = x[:, 5120:].view(n, 24, 128)
    a, b = torch.randn(2, n, 24, dtype=x.dtype, device=dev)
    log_a, bias = torch.randn(2, 24, device=dev)
    expected = torch.empty_like(z)
    ops.decode_packed(
        layout, basis, pool.clone(), ids, lengths, 384, qkv, a, b, expected, log_a, bias, (ring.clone(), slots)
    )
    assert expected.abs().max() > 0
    layer = NS(
        prefix="layer",
        kv_cache=(None, pool),
        dt_bias=bias,
        A_log=log_a,
        head_k_dim=128,
        head_v_dim=128,
        num_k_heads=8,
        num_v_heads=24,
        tp_size=1,
        activation=True,
        conv1d=NS(bias=None),
        cache_config=NS(mamba_block_size=384),
        leapquant_layout=layout,
        leapquant_ring=ring,
        leapquant_basis=basis,
        norm=NS(forward_oot=lambda data, gate, out: torch.mul(data, gate, out=out)),
    )
    meta = Mock(
        spec=gdn.GDNAttentionMetadata,
        num_spec_decodes=0,
        num_decodes=n,
        num_decode_tokens=n,
        num_actual_tokens=n,
        num_prefills=0,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=ids,
        gdn_seq_lens=lengths,
        checkpoint=None,
        non_spec_decode_metadata=NS(causal_conv1d=NS(cache_indices=ids, query_start_loc=None)),
    )
    monkeypatch.setattr(gdn, "get_forward_context", lambda: NS(attn_metadata={"layer": meta}))
    monkeypatch.setattr(gdn, "get_pcp_group", lambda: NS(world_size=1))
    monkeypatch.setattr(gdn, "_get_packed_conv_weights", lambda layer: None)
    monkeypatch.setattr(gdn, "causal_conv1d_update", lambda data, *args, **kwargs: data)
    monkeypatch.setattr(gdn, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(gdn, "maybe_save_kv_layer_to_connector", Mock())
    out = torch.zeros_like(expected)
    with ops.async_flush(torch.npu.Stream(), slots=slots):
        gdn.AscendGatedDeltaNetAttention._forward_core(layer, qkv, b, a, out, z=z)
    torch.testing.assert_close(out, expected * z, rtol=0, atol=0)

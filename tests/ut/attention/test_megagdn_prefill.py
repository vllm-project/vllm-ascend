# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest
import torch
import vllm.distributed as vllm_dist

from vllm_ascend.attention import megagdn_prefill as mg
from vllm_ascend.attention import utils as attn_utils


def _layer(h: int, k: int, v: int, tp: int, *, reduce: bool = True) -> NS:
    lk, lv = k // tp, v // tp
    c, z = (2 * lk + lv) * 128, lv * 128
    out_w = torch.zeros(h, z, dtype=torch.bfloat16)
    out_w[0, 1] = 3.0
    m = NS(prefix="layers.0.linear_attn", tp_size=tp, num_k_heads=k, num_v_heads=v, head_k_dim=128, head_v_dim=128)
    m.conv_kernel_size, m.gqa_interleaved_layout, m.beta_scale, m.layer_norm_epsilon = 4, False, 1, 1e-6
    m.norm = NS(activation="sigmoid", weight=torch.ones(128, dtype=torch.bfloat16))
    m.in_proj_qkvz = NS(weight=torch.zeros(h, c + z, dtype=torch.int8), weight_scale=torch.ones(c + z))
    m.in_proj_ba = NS(weight=torch.zeros(2 * lv, h, dtype=torch.bfloat16))
    m.out_proj = NS(weight=out_w, reduce_results=reduce)
    m.conv1d = NS(weight=torch.zeros(c, 1, 4, dtype=torch.bfloat16))
    m.A_log, m.dt_bias = torch.zeros(lv), torch.zeros(lv)
    m.kv_cache = (torch.zeros(4, 3, c, dtype=torch.bfloat16), torch.zeros(4, lv, 128, 128))
    return m


def test_geometries_and_unavailable_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [((2048, 16, 32), 1, (2048, 16, 32)), ((2048, 16, 32), 2, (2048, 8, 16)), ((2560, 16, 48), 4, None)]
    cases += [((2560, 16, 48), 1, (2560, 16, 48)), ((2560, 16, 48), 2, (2560, 8, 24))]
    monkeypatch.setattr(mg, "_MEGAGDN_AVAILABLE", None)
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    assert not mg.is_megagdn_available()
    for geom, tp, expected in cases:
        layer = _layer(*geom, tp)
        assert mg.geometry(layer, geom[0]) == expected
        x = torch.zeros(4, geom[0], dtype=torch.bfloat16)
        assert mg.prefill(layer, x, None, NS(num_prefill_tokens=4), NS(attn_metadata={})) is None


def test_short_seq_fallback_gate() -> None:
    cases = [(32, 64, 8192, True), (48, 64, 8192, True), (32, 32, 4096, False)]
    cases += [(32, 64, 16384, False), (16, 64, 8192, False), (24, 64, 8192, False)]
    for v, reqs, tokens, fallback in cases:
        assert mg.should_fallback_short_seq(v, reqs, tokens) is fallback


def test_hybrid_slice_routing_and_non_contiguous_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    qsl, off = torch.tensor([0, 2, 4, 7, 10], dtype=torch.int32), torch.tensor([0, 3, 6], dtype=torch.int32)
    base = dict(num_prefill_tokens=6, num_decodes=0, num_decode_tokens=0, num_spec_decodes=2, num_spec_decode_tokens=4)
    kw = dict(**base, num_actual_tokens=10, prefill_query_start_loc_cpu=off, query_start_loc_cpu=qsl)
    res = mg.resolve_contiguous_slice(**kw, spec_sequence_masks_cpu=torch.tensor([True, True, False, False]))
    assert res is not None and res[1:] == (4, 10, 0, 4, False, True)
    assert mg.resolve_contiguous_slice(**kw, spec_sequence_masks_cpu=torch.tensor([True, False, True, False])) is None
    layer = _layer(2048, 16, 32, tp=2)
    meta = mg.MegaGDNPrefillMeta(True, 2, 6, 4, 10, 0, 4, False, True, off, torch.arange(4), torch.empty(0).long())
    idx, warm = torch.tensor([0, 1], dtype=torch.int32), torch.tensor([False, True])
    m = NS(**base, num_actual_tokens=10, megagdn_meta=meta, prefill_state_indices=idx, prefill_has_initial_state=warm)
    ctx = NS(attn_metadata={layer.prefix: m})
    core_mock, dec_mock, save_mock = Mock(), Mock(side_effect=lambda xd, od, dm: od.fill_(1.0)), Mock()
    monkeypatch.setattr(mg, "_MEGAGDN_AVAILABLE", True)
    monkeypatch.setattr(mg, "_run_core", core_mock)
    monkeypatch.setattr(attn_utils, "maybe_save_kv_layer_to_connector", save_mock)
    out = mg.prefill(layer, torch.zeros(12, 2048, dtype=torch.bfloat16), None, m, ctx, run_native_decode_fn=dec_mock)
    assert out is not None and dec_mock.call_args.args[0].shape == (4, 2048)
    assert dec_mock.call_args.args[2]._megagdn_defer_connector_save and core_mock.call_args.args[1].shape == (6, 2048)
    assert ctx.attn_metadata[layer.prefix] is m and save_mock.call_count == 1 and (out[10:] == 0).all()


@pytest.mark.parametrize("reduce", [True, False])
def test_qwen4_tp2_square_out_proj_and_reduce_guard(monkeypatch: pytest.MonkeyPatch, reduce: bool) -> None:
    layer, x = _layer(2048, 16, 32, tp=2, reduce=reduce), torch.zeros(4, 2048, dtype=torch.bfloat16)
    prep = mg._prepare_layer_state(layer, x)
    assert prep is not None
    shape, c, cv, hs, weights = prep
    assert weights[8] is not None and weights[8].shape == (2048, 2048)
    assert float(weights[8][0, 1]) == 3.0 and float(weights[8][1, 0]) == 0.0
    ar = Mock(side_effect=lambda t: t + 1)
    monkeypatch.setattr(vllm_dist, "tensor_model_parallel_all_reduce", ar)
    monkeypatch.setattr(mg, "_fused_gather_conv_ssm_kernel", MagicMock())
    monkeypatch.setattr(mg, "_fused_scatter_conv_ssm_kernel", MagicMock())
    monkeypatch.setattr(mg, "_ensure_native_binding", Mock(return_value=(Mock(), 1)))
    out, slots = torch.zeros_like(x), torch.zeros(1, dtype=torch.int32)
    offs, warm = torch.tensor([0, 4], dtype=torch.int32), torch.zeros(1, dtype=torch.bool)
    mg._run_core(layer, x, out, cv, hs, slots, offs, warm, shape, c, 1, weights)
    assert ar.call_count == int(reduce) and float(out[0, 0]) == float(reduce)

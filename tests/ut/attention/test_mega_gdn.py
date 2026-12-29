# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import mega_gdn as mg
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops import mega_gdn_decode_aot as aot


def _layer(
    h: int = 2048,
    k: int = 16,
    v: int = 32,
    tp: int = 1,
    ssm_dt: torch.dtype = torch.bfloat16,
    ssm_cfg: str = "auto",
    act: str = "sigmoid",
    reduce: bool = True,
    strided: bool = False,
) -> NS:
    lk, lv = k // tp, v // tp
    c, z = (2 * lk + lv) * 128, lv * 128
    out_w = torch.zeros(h, z, dtype=torch.bfloat16)
    out_w[0, 1] = 3.0
    if strided:
        cv = torch.zeros(4, 6 * c + 32, dtype=torch.bfloat16)[:, : 6 * c].view(4, 6, c)
        cp = torch.zeros(4, lv * 128 * 128 + 32, dtype=ssm_dt)[:, : lv * 128 * 128].view(4, lv, 128, 128)
        rp = torch.zeros(4, lv * 4 * 257 + 32, dtype=torch.float32)[:, : lv * 4 * 257].view(4, lv, 4, 257)
    else:
        cv, cp = torch.zeros(4, 6, c, dtype=torch.bfloat16), torch.zeros(4, lv, 128, 128, dtype=ssm_dt)
        rp = torch.zeros(4, lv, 4, 257, dtype=torch.float32)
    cfg = NS(
        model_config=NS(dtype=torch.bfloat16),
        cache_config=NS(mamba_cache_dtype="auto", mamba_ssm_cache_dtype=ssm_cfg),
        parallel_config=NS(prefill_context_parallel_size=1),
        kv_transfer_config=None,
    )
    m = NS(prefix="layers.0.linear_attn", vllm_config=cfg, use_gdn_recoverssm=True, _use_mega_gdn=True)
    m.hidden_size, m.tp_size, m.num_k_heads, m.num_v_heads = h, tp, k, v
    m.head_k_dim, m.head_v_dim, m.conv_kernel_size, m.beta_scale, m.layer_norm_epsilon = 128, 128, 4, 1.0, 1e-6
    m.gqa_interleaved_layout, m.disable_tp_for_ba_proj = False, False
    m.norm = NS(activation=act, norm_before_gate=True, eps=1e-6, weight=torch.ones(128, dtype=torch.bfloat16))
    m.in_proj_qkvz = NS(weight=torch.zeros(h, c + z, dtype=torch.int8), weight_scale=torch.ones(c + z), bias=None)
    m.in_proj_ba = NS(weight=torch.zeros(2 * lv, h, dtype=torch.bfloat16), bias=None)
    m.out_proj = NS(weight=out_w, reduce_results=reduce, pcp_group=None, bias=None)
    m.conv1d = NS(weight=torch.zeros(c, 1, 4, dtype=torch.bfloat16), bias=None)
    m.A_log, m.dt_bias, m.kv_cache = torch.zeros(lv), torch.zeros(lv), (cv, cp, rp)
    return m


def _patch_dispatch(mp: pytest.MonkeyPatch, layer: NS, fake_op: object) -> None:
    loc, ids = torch.tensor([0, 4, 8], dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32)
    spec = NS(spec_causal_conv1d=NS(query_start_loc=loc, cache_indices=ids))
    meta = NS(num_spec_decodes=2, num_prefills=0, num_decodes=0, num_actual_tokens=8, spec_decode_metadata=spec)
    mp.setattr(mg, "get_forward_context", lambda: NS(attn_metadata={layer.prefix: meta}))
    mp.setattr(mg, "wait_for_kv_layer_from_connector", Mock())
    mp.setattr(mg, "maybe_save_kv_layer_to_connector", Mock())
    mp.setattr(aot, "get_mega_gdn_decode_op", lambda: fake_op)
    mp.setattr(aot, "supports_gate_activation", lambda _op=None: True)


def test_aot_discovery_signature_and_prefill_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good_dir, bad_dir = tmp_path / "good", tmp_path / "prefill"
    good_dir.mkdir()
    bad_dir.mkdir()
    (good_dir / "libcust_opapi.so").write_bytes(b"ok")
    good_pkg = good_dir / "op-package.json"
    good_rec = {"recipe_id": "mega_gdn_decode", "target_soc": "Ascend910C"}
    good_pkg.write_text(json.dumps({"api_library": "libcust_opapi.so", "recipe": good_rec}), encoding="utf-8")
    (bad_dir / "op-package.json").write_text(
        json.dumps({"recipe": {"recipe_id": "mega_gdn_prefill", "target_soc": "Ascend910C"}}), encoding="utf-8"
    )
    assert aot.find_mega_gdn_decode_aot_package([bad_dir, good_dir]) == good_pkg
    assert aot.find_mega_gdn_decode_aot_package([good_dir], target_soc="Ascend910B") is None
    assert aot.supports_gate_activation(lambda x, *, gate_activation="silu": x)
    assert not aot.supports_gate_activation(lambda x: x)
    monkeypatch.setattr(aot, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(aot, "_AOT_READY", True)
    roles = [
        (NS(kv_role="kv_producer", is_kv_producer=True, is_kv_consumer=False), False),
        (NS(kv_role="kv_consumer", is_kv_producer=False, is_kv_consumer=True), True),
        (NS(kv_role="kv_both", is_kv_producer=True, is_kv_consumer=True), True),
        (None, True),
    ]
    for transfer, expected in roles:
        assert aot.is_mega_gdn_decode_available(NS(kv_transfer_config=transfer)) is expected


def test_four_shape_admission_ssm_dtypes_and_sigmoid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aot, "is_mega_gdn_decode_available", lambda _cfg=None: True)
    monkeypatch.setattr(aot, "supports_gate_activation", lambda _op=None: True)
    cases = [
        ((2048, 16, 32, 1), torch.bfloat16, "bfloat16", "sigmoid", True),
        ((2048, 16, 32, 2), torch.float32, "float32", "sigmoid", True),
        ((2560, 16, 48, 1), torch.bfloat16, "auto", "silu", True),
        ((2560, 16, 48, 2), torch.float32, "float32", "sigmoid", True),
        ((2048, 16, 32, 4), torch.bfloat16, "bfloat16", "sigmoid", False),
        ((2048, 16, 32, 1), torch.float16, "bfloat16", "sigmoid", False),
    ]
    for (h, k, v, tp), ssm_dt, ssm_cfg, act, expected in cases:
        assert mg.supports_mega_gdn(_layer(h, k, v, tp, ssm_dt, ssm_cfg, act)) is expected
    monkeypatch.setattr(aot, "supports_gate_activation", lambda _op=None: False)
    assert not mg.supports_mega_gdn(_layer(2048, 16, 32, 1, act="sigmoid"))
    assert mg.supports_mega_gdn(_layer(2048, 16, 32, 1, act="silu"))


def test_pack_linear_square_pad_and_hot_reload() -> None:
    sq = torch.zeros(2048, 2048, dtype=torch.bfloat16)
    sq[0, 1] = 3.0
    packed_sq, scale_sq = mg._pack_linear(NS(weight=sq), 2048, 2048) or (None, None)
    assert (
        packed_sq is not None and scale_sq is None and float(packed_sq[0, 1]) == 3.0 and float(packed_sq[1, 0]) == 0.0
    )
    ba_w = torch.arange(2560 * 48, dtype=torch.int32).remainder(11).sub(5).to(torch.int8).reshape(2560, 48)
    ba_s = torch.linspace(0.5, 2.0, 48, dtype=torch.bfloat16)
    ba_mod = NS(weight=ba_w, weight_scale=ba_s)
    nz1, sc1 = mg._pack_linear(ba_mod, 2560, 48) or (None, None)
    assert nz1 is not None and sc1 is not None and nz1.shape == (2, 160, 16, 32) and sc1.shape == (48,)
    unpacked = nz1.permute(1, 2, 0, 3).reshape(2560, 64)
    assert torch.equal(unpacked[:, :48], ba_w) and int(unpacked[:, 48:].abs().sum()) == 0
    ptr_w, ptr_s = nz1.data_ptr(), sc1.data_ptr()
    ba_mod.weight, ba_mod.weight_scale = torch.full_like(ba_w, 2), torch.full_like(ba_s, 3.0)
    nz2, sc2 = mg._pack_linear(ba_mod, 2560, 48, prev=(nz1, sc1)) or (None, None)
    assert nz2 is nz1 and sc2 is sc1 and nz2.data_ptr() == ptr_w and sc2.data_ptr() == ptr_s
    assert int(nz2.permute(1, 2, 0, 3).reshape(2560, 64)[0, 0]) == 2 and float(sc2[0]) == 3.0


@pytest.mark.parametrize("reduce", [True, False])
def test_dispatch_preserves_strided_kv_and_tp_reduce(monkeypatch: pytest.MonkeyPatch, reduce: bool) -> None:
    layer = _layer(2048, 16, 32, tp=2, reduce=reduce, strided=True)
    assert all(not t.is_contiguous() for t in layer.kv_cache)
    caches: list[torch.Tensor] = []
    gates: list[str] = []

    def fake_op(x: torch.Tensor, *args: torch.Tensor, **kwargs: object) -> torch.Tensor:
        caches.extend(args[7:10])
        gates.append(str(kwargs.get("gate_activation")))
        return torch.ones_like(x)

    ar = Mock(side_effect=lambda t: t * 2)
    _patch_dispatch(monkeypatch, layer, fake_op)
    monkeypatch.setattr(mg, "tensor_model_parallel_all_reduce", ar)
    out = mg._dispatch_gdn_forward(layer, torch.zeros(8, 2048, dtype=torch.bfloat16))
    assert all(p is o and not p.is_contiguous() for p, o in zip(caches, layer.kv_cache))
    assert gates == ["sigmoid"] and ar.call_count == int(reduce) and float(out[0, 0]) == (2.0 if reduce else 1.0)


@pytest.mark.parametrize("with_output", [False, True])
def test_dispatch_piecewise_row_slicing_and_zero_tail(monkeypatch: pytest.MonkeyPatch, with_output: bool) -> None:
    layer, seen_rows = _layer(2048, 16, 32, tp=1), []

    def fake_op(x: torch.Tensor, *_args: object, **_kwargs: object) -> torch.Tensor:
        seen_rows.append(x.shape[0])
        return torch.full_like(x, 4.0)

    _patch_dispatch(monkeypatch, layer, fake_op)
    x = torch.zeros(16, 2048, dtype=torch.bfloat16)
    buf = torch.full((16, 2048), 9.0, dtype=torch.bfloat16) if with_output else None
    out = mg._dispatch_gdn_forward(layer, x, buf)
    assert seen_rows == [8] and out.shape == (16, 2048)
    assert bool((out[:8] == 4.0).all()) and bool((out[8:] == 0.0).all())

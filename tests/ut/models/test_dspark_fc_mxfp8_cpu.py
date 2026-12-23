# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for the dspark draft-fc MX FP8 conversion math and gating.

Run with --confcutdir=tests/ut/models to isolate the NPU-dependent conftest.
The module is imported by file path (its top level only needs torch); every
NPU/vLLM dependency is imported lazily inside functions and is stubbed here
via sys.modules. These tests check the scale math, the packed layout and the
gating decisions -- not CANN device math.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def _load_module():
    path = ROOT / "vllm_ascend" / "models" / "dspark_fc_mxfp8.py"
    spec = importlib.util.spec_from_file_location("dspark_fc_mxfp8_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mod():
    return _load_module()


@pytest.fixture
def stubs(monkeypatch):
    """Register lazy-import targets used by the module under test."""

    def add(name, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, leaf = name.rpartition(".")
        if parent:
            sys.modules[parent].__dict__.setdefault(leaf, module)
        return module

    add("vllm")
    add("vllm.logger", init_logger=lambda name: Mock())
    distributed = add(
        "vllm.distributed",
        get_tensor_model_parallel_world_size=lambda: 4,
        tensor_model_parallel_all_gather=Mock(
            side_effect=lambda t, dim: torch.cat([t] * 4, dim=dim)))
    add("vllm_ascend")
    add("vllm_ascend.envs", VLLM_ASCEND_DFLASH_FC_MXFP8=True)
    add("vllm_ascend.quantization")
    add("vllm_ascend.quantization.nz", mxfp8_nz=lambda: SimpleNamespace(cast_kwargs=lambda: {}))
    add("vllm_ascend.quantization.utils", get_dynamic_mx_quant_scale_alg=lambda cfg=None: 1)
    add("vllm_ascend.utils", maybe_trans_nz=lambda t, **kw: t.clone())
    return SimpleNamespace(all_gather=distributed.tensor_model_parallel_all_gather)


def make_fc(n=8, k=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    weight = torch.randn(n, k, generator=g, dtype=torch.float32).to(torch.bfloat16)
    return SimpleNamespace(weight=weight, output_size=n * 4, forward=lambda x: x)


class TestComputeMxFp8Quant:
    def test_exact_powers_of_two_roundtrip(self, mod):
        # amax=1024 -> scale=2^2=4; every value divided by its group scale
        # stays a power of two, which E4M3 represents exactly:
        # quantize-dequantize must be lossless.
        row = [1024.0, 512.0, -256.0, 0.0] * 8
        w = torch.tensor([row, [16.0 * 2.0 ** (i % 4) for i in range(32)]])
        w8, e = mod.compute_mxfp8_quant(w.to(torch.bfloat16))
        assert w8.dtype == torch.float8_e4m3fn
        assert w8.shape == w.shape and e.shape == (2, w.shape[1] // 32)
        wdq = w8.float().view(2, -1, 32) * torch.exp2(e).unsqueeze(-1)
        torch.testing.assert_close(wdq.view_as(w).float(), w.float(), rtol=0, atol=0)
        cos, rel = mod.roundtrip_metrics(w.to(torch.bfloat16), w8, e)
        # Values up to 1024 make the fp32 cosine accumulators round, hence
        # approx rather than exact equality.
        assert cos == pytest.approx(1.0, abs=1e-6) and rel == pytest.approx(0.0, abs=1e-6)

    def test_random_bf16_passes_roundtrip_gates(self, mod):
        w = make_fc(n=16, k=512, seed=1).weight
        w8, e = mod.compute_mxfp8_quant(w)
        cos, rel = mod.roundtrip_metrics(w, w8, e)
        assert cos >= mod._ROUNDTRIP_COS_GATE
        assert rel <= mod._ROUNDTRIP_REL_MAX

    def test_group_scales_are_unsaturated_powers_of_two(self, mod):
        w = make_fc(n=8, k=256, seed=2).weight
        w8, e = mod.compute_mxfp8_quant(w)
        scale = torch.exp2(e)
        assert torch.equal(scale, torch.exp2(e.round()))  # integral exponents
        amax = w.float().view(8, -1, 32).abs().amax(dim=-1)
        nonzero = amax > 0
        ratio = (amax[nonzero] / scale[nonzero])
        assert (ratio > 224).all() and (ratio <= 448).all()  # no E4M3 saturation
        qmax = w8.float().view(8, -1, 32).abs().amax(dim=-1)
        assert (qmax[nonzero] >= 224).all() and (qmax <= 448).all()

    def test_zero_groups_stay_finite(self, mod):
        w = torch.zeros(2, 64, dtype=torch.bfloat16)
        w8, e = mod.compute_mxfp8_quant(w)
        assert torch.isfinite(e).all() and (w8.float() == 0).all()

    def test_rejects_k_not_multiple_of_32(self, mod):
        with pytest.raises(ValueError, match="32"):
            mod.compute_mxfp8_quant(torch.zeros(4, 100))


class TestPackLayout:
    def test_weight_transposed_and_scales_blocked(self, mod, stubs):
        n, k = 8, 256
        fc = make_fc(n=n, k=k, seed=3)
        w8, e = mod.compute_mxfp8_quant(fc.weight)
        packed, cos, rel = mod._pack_fc_mxfp8(fc)
        assert packed is not None
        w_nz, sc = packed
        torch.testing.assert_close(w_nz.float(), w8.t().contiguous().float(), rtol=0, atol=0)
        assert sc.dtype == torch.uint8 and sc.shape == (k // 64, 8, 2)
        # sc[b, n, 0/1] must carry the E8M0 bytes of groups 2b / 2b+1 of row n.
        bytes_row = (e + 127).to(torch.uint8)  # [N, K//32]
        torch.testing.assert_close(sc[:, :, 0].t().int(), bytes_row[:, 0::2].int())
        torch.testing.assert_close(sc[:, :, 1].t().int(), bytes_row[:, 1::2].int())

    def test_failed_self_check_returns_none(self, mod, stubs, monkeypatch):
        fc = make_fc(seed=4)
        monkeypatch.setattr(mod, "_ROUNDTRIP_COS_GATE", 1.5)  # unreachable gate
        packed, cos, rel = mod._pack_fc_mxfp8(fc)
        assert packed is None and cos <= 1.0


class TestMaybeEnable:
    def test_disabled_by_env(self, mod, stubs, monkeypatch):
        monkeypatch.setattr(sys.modules["vllm_ascend.envs"], "VLLM_ASCEND_DFLASH_FC_MXFP8", False)
        fc = make_fc()
        before = fc.forward
        assert mod.maybe_enable_fc_mx_fp8(SimpleNamespace(model=SimpleNamespace(fc=fc)), None) is False
        assert fc.forward is before

    def test_enables_when_layers_quantized_but_fc_bare(self, mod, stubs):
        # The production case: the MiniMax dspark checkpoint quantizes every
        # layer projection (model-level quant_config is set) yet keeps fc
        # bare BF16. Eligibility must be decided by fc's own payload.
        fc = make_fc()
        draft = SimpleNamespace(fc=fc, quant_config=object())
        assert mod.maybe_enable_fc_mx_fp8(SimpleNamespace(model=draft), None) is True

    @pytest.mark.parametrize("case", ["packed_payload", "weight_scale"])
    def test_skips_when_fc_already_quantized(self, mod, stubs, case):
        fc = make_fc()
        if case == "packed_payload":
            fc.weight = torch.zeros(8, 256, dtype=torch.uint8)
        else:
            fc.weight_scale = torch.randint(0, 255, (8, 8), dtype=torch.uint8)
        before = fc.forward
        assert mod.maybe_enable_fc_mx_fp8(SimpleNamespace(model=SimpleNamespace(fc=fc)), None) is False
        assert fc.forward is before

    def test_idempotent(self, mod, stubs):
        fc = make_fc()
        model = SimpleNamespace(model=SimpleNamespace(fc=fc))
        assert mod.maybe_enable_fc_mx_fp8(model, None) is True
        packed = fc._mxfp8_w
        assert mod.maybe_enable_fc_mx_fp8(model, None) is True
        assert fc._mxfp8_w is packed

    def test_enables_and_sets_attributes(self, mod, stubs):
        fc = make_fc(n=8, k=256)
        model = SimpleNamespace(model=SimpleNamespace(fc=fc))
        assert mod.maybe_enable_fc_mx_fp8(model, "cfg") is True
        assert fc._mxfp8_w is not None and fc._mxfp8_s is not None
        assert fc._mxfp8_cfg == "cfg" and fc._mxfp8_out_width == 32
        import types as _types
        assert isinstance(fc.forward, _types.MethodType)
        assert fc.forward.__func__ is mod._quantized_fc_forward  # swapped

    def test_out_width_falls_back_to_tp_size(self, mod, stubs):
        fc = make_fc(n=8, k=256)
        del fc.output_size
        mod.maybe_enable_fc_mx_fp8(SimpleNamespace(model=SimpleNamespace(fc=fc)), None)
        assert fc._mxfp8_out_width == 8 * 4  # N_local * TP world size

    def test_pack_failure_keeps_bf16(self, mod, stubs, monkeypatch):
        def boom(fc):
            raise RuntimeError("no MX units")
        monkeypatch.setattr(mod, "_pack_fc_mxfp8", boom)
        fc = make_fc()
        before = fc.forward
        assert mod.maybe_enable_fc_mx_fp8(SimpleNamespace(model=SimpleNamespace(fc=fc)), None) is False
        assert fc.forward is before


class TestQuantizedForward:
    def test_matmul_and_tp_gather(self, mod, stubs, monkeypatch):
        torch_npu = types.ModuleType("torch_npu")
        torch_npu.float8_e8m0fnu = 293
        captured = {}

        def fake_dyn_quant(x, dst_type, scale_alg):
            captured["dyn_quant"] = (dst_type, scale_alg)
            return torch.zeros(x.shape[0], x.shape[1], dtype=dst_type), \
                torch.ones(x.shape[0], (x.shape[1] + 63) // 64, 2, dtype=torch.uint8)

        def fake_qmm(x_q, w, s, **kwargs):
            captured["qmm"] = (x_q.shape, w.shape, s.shape, kwargs)
            return torch.zeros(x_q.shape[0], w.shape[1], dtype=torch.bfloat16)

        torch_npu.npu_dynamic_mx_quant = Mock(side_effect=fake_dyn_quant)
        torch_npu.npu_quant_matmul = Mock(side_effect=fake_qmm)
        monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)

        fc = make_fc(n=8, k=256)
        mod.maybe_enable_fc_mx_fp8(SimpleNamespace(model=SimpleNamespace(fc=fc)), None)
        y = fc.forward(torch.zeros(4, 256, dtype=torch.bfloat16))
        assert y.shape == (4, 32)  # local [4, 8] gathered over TP4
        stubs.all_gather.assert_called_once()
        dst_type, _ = captured["dyn_quant"]
        assert dst_type == torch.float8_e4m3fn
        x_shape, w_shape, s_shape, kwargs = captured["qmm"]
        assert x_shape == (4, 256) and w_shape == (256, 8) and s_shape == (4, 8, 2)
        assert kwargs["group_sizes"] == [1, 1, 32]
        assert kwargs["output_dtype"] == torch.bfloat16

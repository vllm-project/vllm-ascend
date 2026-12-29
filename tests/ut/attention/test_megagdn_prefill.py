# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kInt8StaticTensorSym

from vllm_ascend.attention import megagdn_prefill as mg
from vllm_ascend.attention.gdn import _refresh_recurrent_gate_bias
from vllm_ascend.device.device_config import AscendDeviceType


def _layer(
    h: int,
    k: int,
    v: int,
    tp: int,
    *,
    reduce: bool = True,
    kv_len: int = 2,
    q_key: object = kInt8DynamicTokenSym,
    lora: object = None,
) -> NS:
    lk, lv = k // tp, v // tp
    c, z = (2 * lk + lv) * 128, lv * 128
    out_w = torch.zeros(h, z, dtype=torch.bfloat16)
    out_w[0, 1] = 3.0
    unquant = UnquantizedLinearMethod()
    dyn_qm = NS(quant_method=NS(input_quant_key=lambda: q_key))
    m = NS(prefix="layers.0.linear_attn", tp_size=tp, num_k_heads=k, num_v_heads=v, head_k_dim=128, head_v_dim=128)
    m.vllm_config = NS(lora_config=lora)
    m.conv_kernel_size, m.gqa_interleaved_layout, m.beta_scale, m.layer_norm_epsilon = 4, False, 1, 1e-6
    m.norm = NS(activation="sigmoid", weight=torch.ones(128, dtype=torch.bfloat16))
    m.in_proj_qkvz = NS(
        weight=torch.zeros(h, c + z, dtype=torch.int8), weight_scale=torch.ones(c + z), quant_method=dyn_qm
    )
    m.in_proj_ba = NS(weight=torch.zeros(2 * lv, h, dtype=torch.bfloat16), quant_method=unquant)
    m.out_proj = NS(weight=out_w, reduce_results=reduce, quant_method=unquant)
    packed_conv = torch.zeros(4, c, dtype=torch.bfloat16)
    m.conv1d = NS(get_parameter=lambda _name: packed_conv)
    m.A_log, m.dt_bias = torch.zeros(lv, dtype=torch.bfloat16), torch.zeros(lv, dtype=torch.bfloat16)
    kv = [torch.zeros(4, 3, c, dtype=torch.bfloat16), torch.zeros(4, lv, 128, 128)]
    m.kv_cache = tuple(kv + ([torch.zeros(4, lv, 4, 257)] if kv_len == 3 else []))
    return m


def _fake_prefill(*_a, qkvz_layout="flat_sigmoid", backend="ascendc", validate_request_metadata=False, **_kw):
    return None


class TestMegaGDNPrefill(unittest.TestCase):
    def tearDown(self) -> None:
        mg.is_megagdn_available.cache_clear()

    def test_availability_a3_and_readonly_op_package_scan(self) -> None:
        with patch.object(mg, "get_ascend_device_type", return_value=AscendDeviceType.A2):
            self.assertFalse(mg.is_megagdn_available())
        mg.is_megagdn_available.cache_clear()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg_a3"
            pkg.mkdir()
            kid = "ascendc/qwen/mega_gdn_prefill/catlass/op_package/Ascend910C"
            api_rel = "lib/libcust_opapi.so"
            (pkg / "op-package.json").write_text(
                json.dumps({"recipe": {"kernel_id": kid}, "api_library": api_rel}), encoding="utf-8"
            )
            load_guard = Mock(side_effect=AssertionError("load_op_packages must not be called"))
            mods = {
                "flashinfer": NS(__path__=[]),
                "flashinfer.qwen": NS(mega_gdn_prefill=_fake_prefill),
                "flashinfer.jit": NS(__path__=[]),
                "flashinfer.jit.discovery": NS(op_package_search_paths=lambda: (Path(tmp),)),
                "flashinfer.jit.op_package": NS(load_op_packages=load_guard),
            }
            p_a3 = patch.object(mg, "get_ascend_device_type", return_value=AscendDeviceType.A3)
            with p_a3, patch.dict(sys.modules, mods):
                self.assertFalse(mg.is_megagdn_available())
                mg.is_megagdn_available.cache_clear()
                (pkg / api_rel).parent.mkdir(parents=True)
                (pkg / api_rel).write_bytes(b"")
                self.assertTrue(mg.is_megagdn_available())
                load_guard.assert_not_called()

    def test_geometries_quant_lora_short_seq_and_hot_reload(self) -> None:
        geoms = [((2048, 16, 32), 1, (2048, 16, 32)), ((2048, 16, 32), 2, (2048, 8, 16)), ((2560, 16, 48), 4, None)]
        geoms += [((2560, 16, 48), 1, (2560, 16, 48)), ((2560, 16, 48), 2, (2560, 8, 24))]
        for geom, tp, expected in geoms:
            with self.subTest(geom=geom, tp=tp):
                self.assertEqual(mg.geometry(_layer(*geom, tp), geom[0]), expected)
        with self.subTest("reject_static_w8a8_and_lora"):
            self.assertIsNone(mg.geometry(_layer(2048, 16, 32, 2, q_key=kInt8StaticTensorSym), 2048))
            self.assertIsNone(mg.geometry(_layer(2048, 16, 32, 2, lora=NS()), 2048))
        gates = [(32, 64, 8192, True), (48, 64, 8192, True), (32, 32, 4096, False)]
        gates += [(32, 64, 16384, False), (16, 64, 8192, False), (24, 64, 8192, False)]
        for v, reqs, tokens, fallback in gates:
            with self.subTest(v=v, reqs=reqs, tokens=tokens):
                self.assertIs(mg.should_fallback_short_seq(v, reqs, tokens), fallback)
        with self.subTest("weight_hot_reload_preserves_data_ptr"):
            layer = _layer(2048, 16, 32, 2)
            self.assertIsNotNone(mg._prepare_layer_state(layer, torch.zeros(4, 2048, dtype=torch.bfloat16)))
            p4, p5 = layer._megagdn_flat_weights[4].data_ptr(), layer._megagdn_flat_weights[5].data_ptr()
            layer.A_log.fill_(-0.5)
            layer.dt_bias.fill_(2.0)
            _refresh_recurrent_gate_bias(layer)
            self.assertEqual(
                (layer._megagdn_flat_weights[4].data_ptr(), layer._megagdn_flat_weights[5].data_ptr()), (p4, p5)
            )
            self.assertTrue(
                torch.equal(layer._megagdn_flat_weights[4], torch.full_like(layer._megagdn_flat_weights[4], -0.5))
            )
            self.assertTrue(
                torch.equal(layer._megagdn_flat_weights[5], torch.full_like(layer._megagdn_flat_weights[5], 2.0))
            )

    def test_hybrid_slice_2d_slots_and_kvcache_len(self) -> None:
        qsl, off = torch.tensor([0, 2, 4, 7, 10], dtype=torch.int32), torch.tensor([0, 3, 6], dtype=torch.int32)
        m = NS(num_prefill_tokens=6, num_decodes=0, num_decode_tokens=0, num_spec_decodes=2, num_spec_decode_tokens=4)
        m.num_actual_tokens = 10
        good = mg.resolve_contiguous_slice(m, qsl, off, torch.tensor([True, True, False, False]))
        self.assertEqual(good[1:] if good else None, (4, 10, 0, 4, False, True))
        self.assertIsNone(mg.resolve_contiguous_slice(m, qsl, off, torch.tensor([True, False, True, False])))
        layer3, x = _layer(2048, 16, 32, tp=2, kv_len=3), torch.zeros(12, 2048, dtype=torch.bfloat16)
        self.assertIsNotNone(mg._prepare_layer_state(layer3, x, is_hybrid_spec=False))
        self.assertIsNone(mg._prepare_layer_state(layer3, x, is_hybrid_spec=True))
        meta = mg.MegaGDNPrefillMeta(2, 6, 4, 10, 0, 4, False, True, off)
        m.prefill_state_indices = torch.tensor([[1, 9], [2, 8]], dtype=torch.int32)
        m.prefill_has_initial_state = torch.tensor([False, True])
        resolved = mg._resolve_prefill_tensors(m, meta, torch.device("cpu"), NS())
        assert resolved is not None
        self.assertTrue(torch.equal(resolved[0], torch.tensor([1, 2], dtype=torch.int32)))
        with self.subTest("hybrid_decode_conv1d_fallback"), patch.object(mg, "is_megagdn_available", return_value=True):
            dec_meta = mg.MegaGDNPrefillMeta(1, 4, 1, 5, 0, 1, True, False, torch.tensor([0, 4], dtype=torch.int32))
            hm = NS(num_prefill_tokens=4, megagdn_meta=dec_meta, non_spec_decode_metadata=NS(causal_conv1d=NS()))
            dec_fn = Mock()
            self.assertIsNone(mg.prefill(layer3, x[:5], None, hm, NS(attn_metadata={}), dec_fn))
            dec_fn.assert_not_called()

    def test_qwen4_tp2_square_out_proj_reduce_and_binding_fallback(self) -> None:
        seen: list[tuple[float, float]] = []

        def _pub(*a, out, **kw):
            seen.append((float(a[11][0, 0, 0]), float(a[12][0, 0, 0, 0])))
            if len(seen) == 1:
                a[11].fill_(-1.0)
                a[12].fill_(-1.0)
            out.fill_(1.0)

        def _gather(_cv, _hs, c_ws, s_ws, _s, _w):
            c_ws.fill_(7.0)
            s_ws.fill_(7.0)

        for reduce in (True, False):
            with self.subTest(reduce=reduce):
                seen.clear()
                layer, x = _layer(2048, 16, 32, tp=2, reduce=reduce), torch.zeros(4, 2048, dtype=torch.bfloat16)
                prep = mg._prepare_layer_state(layer, x)
                assert prep is not None
                shape, cv, hs, fw = prep
                self.assertEqual((fw[7].shape, float(fw[7][0, 1]), float(fw[7][1, 0])), ((2048, 2048), 3.0, 0.0))
                pub, ar = Mock(side_effect=_pub), Mock(side_effect=lambda t: t + 1)
                owners = {1: "mega_gdn_prefill_a", 2: "mega_gdn_prefill_b"}
                native = NS(_owners=owners)
                aclnn, qwen = NS(__path__=[], _native=native), NS(mega_gdn_prefill=pub)
                mods = {
                    "flashinfer": NS(__path__=[], qwen=qwen, aclnn=aclnn),
                    "flashinfer.qwen": qwen,
                    "flashinfer.aclnn": aclnn,
                    "flashinfer.aclnn._native": native,
                }
                p_bind = patch.multiple(mg, _NATIVE_BIND_PROBED=False, _NATIVE_EXEC=None, _NATIVE_TOKEN=None)
                p_triton = patch.multiple(mg, fused_gather_conv_ssm=_gather, fused_scatter_conv_ssm_=Mock())
                p_ar = patch("vllm.distributed.tensor_model_parallel_all_reduce", ar)
                with patch.dict(sys.modules, mods), p_bind, p_triton, p_ar:
                    out, i32 = torch.zeros_like(x), torch.int32
                    t = (torch.ones(1, dtype=i32), torch.tensor([0, 4], dtype=i32), torch.ones(1, dtype=torch.bool))
                    mg._run_core(layer, x, out, cv, hs, t, shape, fw)
                    exp = (2, (7.0, 7.0), int(reduce), 2.0 if reduce else 1.0)
                    self.assertEqual((pub.call_count, seen[1], ar.call_count, float(out[0, 0])), exp)

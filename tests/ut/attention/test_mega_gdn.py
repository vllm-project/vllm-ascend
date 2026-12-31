# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
import inspect
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kInt8StaticTensorSym

from vllm_ascend.attention import mega_gdn as mg
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops import mega_gdn_decode_aot as aot


def _layer(h: int = 2048, k: int = 16, v: int = 32, tp: int = 1, **kw: object) -> NS:
    ssm_dt: torch.dtype = kw.get("ssm_dt", torch.bfloat16)  # type: ignore[assignment]
    rp_dt: torch.dtype = kw.get("rp_dt", torch.float32)  # type: ignore[assignment]
    lk, lv = k // tp, v // tp
    c, z, p = (2 * lk + lv) * 128, lv * 128, (32 if kw.get("strided") else 0)
    cv = torch.zeros(4, 6 * c + p, dtype=torch.bfloat16)[:, : 6 * c].view(4, 6, c)
    cp = torch.zeros(4, lv * 16384 + p, dtype=ssm_dt)[:, : lv * 16384].view(4, lv, 128, 128)
    rp = torch.zeros(4, lv * 1028 + p, dtype=rp_dt)[:, : lv * 1028].view(4, lv, 4, 257)
    mc, cc = NS(dtype=torch.bfloat16), NS(mamba_cache_dtype="auto", mamba_ssm_cache_dtype=kw.get("ssm_cfg", "auto"))
    cfg = NS(
        model_config=mc,
        cache_config=cc,
        parallel_config=NS(prefill_context_parallel_size=1),
        lora_config=kw.get("lora"),
    )
    unquant, q_key = UnquantizedLinearMethod(), kw.get("q_key", kInt8DynamicTokenSym)
    dyn_qm, conv_p = NS(quant_method=NS(input_quant_key=lambda: q_key)), torch.zeros(4, c, dtype=torch.bfloat16)
    m = NS(prefix="layers.0.linear_attn", vllm_config=cfg, use_gdn_recoverssm=True, _use_mega_gdn=True)
    m.hidden_size, m.tp_size, m.num_k_heads, m.num_v_heads = h, tp, k, v
    m.head_k_dim, m.head_v_dim, m.conv_kernel_size, m.beta_scale, m.layer_norm_epsilon = 128, 128, 4, 1.0, 1e-6
    m.gqa_interleaved_layout, m.disable_tp_for_ba_proj = False, False
    m.norm = NS(activation=kw.get("act", "sigmoid"), norm_before_gate=True, eps=1e-6, weight=torch.ones(128).bfloat16())
    m.in_proj_qkvz = NS(weight=torch.zeros(h, c + z, dtype=torch.int8), weight_scale=torch.ones(c + z))
    m.in_proj_qkvz.quant_method = dyn_qm
    m.in_proj_ba = NS(weight=torch.zeros(2 * lv, h, dtype=torch.bfloat16), quant_method=unquant)
    m.out_proj = NS(weight=torch.zeros(h, z, dtype=torch.bfloat16), reduce_results=kw.get("reduce", True))
    m.out_proj.pcp_group, m.out_proj.quant_method, m.out_proj.custom_op = None, unquant, kw.get("cop")
    m.conv1d = NS(weight=torch.zeros(c, 1, 4, dtype=torch.bfloat16), get_parameter=lambda _n: conv_p)
    m.A_log, m.dt_bias, m.kv_cache = torch.zeros(lv), torch.zeros(lv), kw.get("kv", (cv, cp, rp))
    return m


def _run_dispatch(layer: NS, x: torch.Tensor, op: object, **kw: object) -> torch.Tensor:
    loc, ids = torch.tensor([0, 4, 8], dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32)
    spec = NS(spec_causal_conv1d=NS(query_start_loc=loc, cache_indices=ids))
    meta = NS(num_spec_decodes=2, num_prefills=0, num_decodes=0, num_actual_tokens=8, spec_decode_metadata=spec)
    meta.checkpoint = kw.get("ckpt")
    ctx = NS(attn_metadata={layer.prefix: meta}, capturing=bool(kw.get("cap", False)))
    with ExitStack() as st:
        for obj, attr, val in (
            (mg, "get_forward_context", ctx),
            (aot, "get_mega_gdn_decode_op", op),
            (aot, "supports_gate_activation", True),
            (mg, "wait_for_kv_layer_from_connector", None),
            (mg, "maybe_save_kv_layer_to_connector", None),
        ):
            st.enter_context(patch.object(obj, attr, return_value=val))
        if (ar := kw.get("ar")) is not None:
            st.enter_context(patch.object(mg, "tensor_model_parallel_all_reduce", ar))
        if (fb := kw.get("fb")) is not None:
            st.enter_context(patch("vllm_ascend.attention.gdn.AscendGatedDeltaNetAttention.forward", fb))
        out: torch.Tensor | None = kw.get("out")  # type: ignore[assignment]
        return mg._dispatch_gdn_forward(layer, x, out)


class TestMegaGDNDecode(unittest.TestCase):
    def test_aot_discovery_signature_and_prefill_skip(self) -> None:
        rec = {"recipe_id": "mega_gdn_decode", "target_soc": "Ascend910C"}
        bad_rec = {"recipe_id": "mega_gdn_prefill", "target_soc": "Ascend910C"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = {"good": {"api_library": "lib.so", "recipe": rec}, "empty": {"api_library": " ", "recipe": rec}}
            docs["bad"] = {"api_library": "lib.so", "recipe": bad_rec}
            for name, doc in docs.items():
                (d := root / name).mkdir()
                (d / "op-package.json").write_text(json.dumps(doc), encoding="utf-8")
            (root / "good" / "lib.so").write_bytes(b"ok")
            bad, empty, good = root / "bad", root / "empty", root / "good"
            self.assertIsNone(aot.find_mega_gdn_decode_aot_package([bad, empty]))
            self.assertEqual(aot.find_mega_gdn_decode_aot_package([bad, empty, good]), good / "op-package.json")
            self.assertIsNone(aot.find_mega_gdn_decode_aot_package([good], target_soc="Ascend910B"))
            iso, hid = root / "iso", root / "hid"
            for sub in (iso / "nested" / "sha", hid / ".hidden"):
                sub.mkdir(parents=True)
                (sub / "lib.so").write_bytes(b"ok")
                (sub / "op-package.json").write_text(
                    json.dumps({"api_library": "lib.so", "recipe": rec}), encoding="utf-8"
                )
            self.assertIsNone(aot.find_mega_gdn_decode_aot_package([iso]))
            self.assertIsNone(aot.find_mega_gdn_decode_aot_package([hid]))
            self.assertEqual(
                aot.find_mega_gdn_decode_aot_package([iso / "nested"]),
                iso / "nested" / "sha" / "op-package.json",
            )
        self.assertTrue(aot.supports_gate_activation(lambda x, *, gate_activation="silu": x))
        self.assertFalse(aot.supports_gate_activation(lambda x: x))
        roles = [
            ("p_only", NS(kv_role="kv_producer", is_kv_producer=True, is_kv_consumer=False), False),
            ("d_only", NS(kv_role="kv_consumer", is_kv_producer=False, is_kv_consumer=True), True),
            ("pd_mix", NS(kv_role="kv_both", is_kv_producer=True, is_kv_consumer=True), True),
            ("standalone", None, True),
        ]
        a3 = get_hardware_profile(AscendDeviceType.A3)
        with (
            patch.object(aot, "get_current_hardware_profile", return_value=a3),
            patch.object(aot, "_aot_ready", return_value=True),
        ):
            for tag, transfer, exp in roles:
                with self.subTest(role=tag):
                    self.assertIs(aot.is_mega_gdn_decode_available(NS(kv_transfer_config=transfer)), exp)

    def test_admission_geometries_dtypes_quant_and_lora(self) -> None:
        cases = [
            ("qwen4_tp1", (2048, 16, 32, 1), {"ssm_dt": torch.bfloat16, "ssm_cfg": "bfloat16"}, True),
            ("qwen4_tp2", (2048, 16, 32, 2), {"ssm_dt": torch.float32, "ssm_cfg": "float32"}, True),
            ("qwen38_tp1", (2560, 16, 48, 1), {"act": "silu"}, True),
            ("qwen38_tp2", (2560, 16, 48, 2), {"ssm_dt": torch.float32, "ssm_cfg": "float32"}, True),
            ("bad_tp4", (2048, 16, 32, 4), {}, False),
            ("bad_fp16", (2048, 16, 32, 1), {"ssm_dt": torch.float16}, False),
            ("static_w8a8", (2048, 16, 32, 1), {"q_key": kInt8StaticTensorSym}, False),
            ("lora", (2048, 16, 32, 1), {"lora": NS()}, False),
            ("custom_op", (2048, 16, 32, 1), {"cop": object()}, False),
            ("unbound_kv", (2048, 16, 32, 1), {"kv": ()}, True),
            ("bad_rp_bf16", (2048, 16, 32, 1), {"rp_dt": torch.bfloat16}, False),
        ]
        with patch.object(aot, "is_mega_gdn_decode_available", return_value=True):
            with patch.object(aot, "supports_gate_activation", return_value=True):
                for name, geom, kw, exp in cases:
                    with self.subTest(case=name):
                        self.assertIs(mg.supports_mega_gdn(_layer(*geom, **kw)), exp)
            with patch.object(aot, "supports_gate_activation", return_value=False):
                self.assertFalse(mg.supports_mega_gdn(_layer(act="sigmoid")))
                self.assertTrue(mg.supports_mega_gdn(_layer(act="silu")))

    def test_pack_linear_square_pad_and_hot_reload(self) -> None:
        sq = torch.zeros(2048, 2048, dtype=torch.bfloat16)
        sq[0, 1] = 3.0
        packed_sq, scale_sq = mg._pack_linear(NS(weight=sq), 2048, 2048) or (None, None)
        assert packed_sq is not None
        self.assertTrue(scale_sq is None and (float(packed_sq[0, 1]), float(packed_sq[1, 0])) == (3.0, 0.0))
        ba_w = torch.arange(2560 * 48, dtype=torch.int32).remainder(11).sub(5).to(torch.int8).reshape(2560, 48)
        ba_s = torch.linspace(0.5, 2.0, 48, dtype=torch.bfloat16)
        ba_mod = NS(weight=ba_w, weight_scale=ba_s)
        nz1, sc1 = mg._pack_linear(ba_mod, 2560, 48) or (None, None)
        assert nz1 is not None and sc1 is not None
        self.assertEqual((tuple(nz1.shape), tuple(sc1.shape)), ((2, 160, 16, 32), (48,)))
        unpacked = nz1.permute(1, 2, 0, 3).reshape(2560, 64)
        self.assertTrue(torch.equal(unpacked[:, :48], ba_w) and int(unpacked[:, 48:].abs().sum()) == 0)
        ptr_w, ptr_s = nz1.data_ptr(), sc1.data_ptr()
        ba_mod.weight, ba_mod.weight_scale = torch.full_like(ba_w, 2), torch.full_like(ba_s, 3.0)
        nz2, sc2 = mg._pack_linear(ba_mod, 2560, 48, prev=(nz1, sc1)) or (None, None)
        assert nz2 is not None and sc2 is not None
        self.assertTrue(nz2 is nz1 and sc2 is sc1 and (nz2.data_ptr(), sc2.data_ptr()) == (ptr_w, ptr_s))
        self.assertEqual((int(nz2.permute(1, 2, 0, 3).reshape(2560, 64)[0, 0]), float(sc2[0])), (2, 3.0))

    def test_dispatch_strided_kv_tp_reduce_and_capture_guards(self) -> None:
        for reduce in (True, False):
            with self.subTest(reduce=reduce):
                layer = _layer(2048, 16, 32, tp=2, reduce=reduce, strided=True)
                self.assertTrue(all(not t.is_contiguous() for t in layer.kv_cache))
                op = Mock(side_effect=lambda x, *_a, **_kw: torch.ones_like(x))
                ar = Mock(side_effect=lambda t: t * 2)
                out = _run_dispatch(layer, torch.zeros(8, 2048, dtype=torch.bfloat16), op, ar=ar)
                caches = op.call_args.args[8:11]
                self.assertTrue(all(p is o and not p.is_contiguous() for p, o in zip(caches, layer.kv_cache)))
                self.assertEqual((ar.call_count, float(out[0, 0])), (int(reduce), 2.0 if reduce else 1.0))
        guards = (
            ("capture_padded", _layer(), True, None),
            ("checkpoint_active", _layer(), False, NS()),
            ("unbound_kv", _layer(kv=()), False, None),
            ("bad_rp_bf16", _layer(rp_dt=torch.bfloat16), False, None),
        )
        for tag, layer, cap, ckpt in guards:
            with self.subTest(guard=tag):
                fb = Mock(return_value=torch.full((16, 2048), 7.0, dtype=torch.bfloat16))
                bad_op = Mock(side_effect=AssertionError("must fallback"))
                out = _run_dispatch(
                    layer, torch.zeros(16, 2048, dtype=torch.bfloat16), bad_op, cap=cap, ckpt=ckpt, fb=fb
                )
                self.assertEqual((fb.call_count, float(out[0, 0])), (1, 7.0))

    def test_piecewise_slicing_zero_tail_and_dual_op_routing(self) -> None:
        sigs = [list(inspect.signature(f).parameters) for f in (mg._out, mg._fake_out)]
        self.assertEqual(sigs, [["x", "output", "name"]] * 2)
        for with_out in (False, True):
            with self.subTest(with_output=with_out):
                op = Mock(side_effect=lambda x, *_a, **_kw: torch.full_like(x, 4.0))
                buf = torch.full((16, 2048), 9.0, dtype=torch.bfloat16) if with_out else None
                out = _run_dispatch(_layer(), torch.zeros(16, 2048, dtype=torch.bfloat16), op, out=buf)
                self.assertEqual((op.call_args.args[0].shape[0], tuple(out.shape)), (8, (16, 2048)))
                self.assertTrue(bool((out[:8] == 4.0).all()) and bool((out[8:] == 0.0).all()))
        for pw, with_out, exp in ((False, False, (1, 0)), (True, False, (0, 1)), (False, True, (0, 1))):
            with self.subTest(piecewise=pw, with_output=with_out):
                layer, x = _layer(), torch.zeros(4, 2048, dtype=torch.bfloat16)
                mode = NS(requires_piecewise_compilation=Mock(return_value=pw))
                layer.vllm_config.compilation_config = NS(cudagraph_mode=mode)
                dec_mock, out_mock = Mock(return_value=x), Mock()
                ops = NS(mega_gdn_decode=dec_mock, mega_gdn_decode_with_output=out_mock)
                with patch.object(torch.ops, "vllm", ops):
                    mg.mega_gdn_forward(layer, x, torch.zeros_like(x) if with_out else None)
                self.assertEqual((dec_mock.call_count, out_mock.call_count), exp)

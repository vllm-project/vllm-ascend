# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ModelSlim W2A8 MoE quantization, loading, and packing."""

import struct
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
import torch.nn as nn
from vllm.model_executor.layers.linear import LinearBase

from tests.ut.base import TestBase
from vllm_ascend.quantization.configs import modelslim_config
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.w2a8.w2a8 import (
    AscendW2A8FusedMoEMethod,
    W2A8ProjectionSpec,
    build_w2a8_layer_spec,
    convert_expert_tensor,
)
from vllm_ascend.quantization.methods.w2a8.w2a8_layout import (
    build_full_ffn_bank,
    interleave_gate_up_blocks,
    pack_mxfp4_zn,
    swiglu_variant_for_limit,
)
from vllm_ascend.quantization.utils import is_w2a8_quant


def _make_w2a8_description(num_experts: int = 2, expert_modes: dict[int, tuple[str, str]] | None = None) -> dict:
    """Build a minimal ModelSlim W2A8 quant_model_description dict."""
    modes = expert_modes or {0: ("W2A8", "W2A8"), 1: ("W2A8", "W4A8_MXFP")}
    desc: dict = {
        "model_quant_type": "W2A8",
        "group_size": 128,
        "version": "1.0.0",
        "hc_head_fn": "FLOAT",
        "layers.0.attn.wq_a.weight": "W8A8_FP8",
        "layers.0.attn.wq_a.scale": "W8A8_FP8",
        "layers.0.ffn.shared_experts.w1.weight": "W8A8_FP8",
        "layers.0.ffn.shared_experts.w1.scale": "W8A8_FP8",
        "mtp.0.ffn.experts.0.w1.weight": "FLOAT",
    }
    for eid in range(num_experts):
        gate_mode, down_mode = modes[eid]
        for proj, mode in (("w1", gate_mode), ("w3", gate_mode), ("w2", down_mode)):
            prefix = f"layers.0.ffn.experts.{eid}.{proj}."
            if mode == "W2A8":
                for field in ("packed_indices", "codebooks", "out_dim_scale"):
                    desc[prefix + field] = "W2A8"
            else:
                for field in ("weight", "scale"):
                    desc[prefix + field] = "W4A8_MXFP"
    return desc


def _u64_fp32_scale(value: float, length: int) -> torch.Tensor:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return torch.full((length,), bits, dtype=torch.uint64)


class TestW2A8Quantization(TestBase):
    def test_is_w2a8_quant(self):
        cases = [
            (NS(quant_description={"model_quant_type": "W2A8"}), True),
            (NS(quant_description={"model_quant_type": "W4A8_MXFP"}), False),
            (NS(quant_description=None), False),
            (None, False),
        ]
        for cfg, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(is_w2a8_quant(cfg), expected)

    def test_modelslim_adaptations_and_mapper_preserve_w2a8_experts(self):
        desc = _make_w2a8_description()
        cfg = AscendModelSlimConfig.__new__(AscendModelSlimConfig)
        cfg.quant_description = dict(desc)
        cfg._mapper_applied = False
        cfg._add_kvcache_quant_metadata = Mock()
        cfg._apply_extra_quant_adaptations()

        # Non-routed weights receive runtime aliases; routed experts keep raw keys.
        self.assertEqual(cfg.quant_description["model.layers.0.self_attn.wq_a.weight"], "W8A8_FP8")
        self.assertEqual(cfg.quant_description["model.layers.0.mlp.shared_experts.gate_proj.weight"], "W8A8_FP8")
        self.assertNotIn("model.layers.0.mlp.experts.0.gate_proj.packed_indices", cfg.quant_description)
        self.assertEqual(cfg.quant_description["layers.0.ffn.experts.0.w1.packed_indices"], "W2A8")

        mapper = NS(apply_dict=lambda data: {f"mapped.{k}": v for k, v in data.items()})
        cfg.apply_vllm_mapper(mapper)
        self.assertEqual(cfg.quant_description["model_quant_type"], "W2A8")
        self.assertEqual(cfg.quant_description["group_size"], 128)
        self.assertEqual(cfg.quant_description["layers.0.ffn.experts.0.w1.packed_indices"], "W2A8")
        self.assertNotIn("mapped.model_quant_type", cfg.quant_description)

    def test_modelslim_resolves_mixed_expert_and_fp8_linear_adapters(self):
        hf = NS(
            model_type="deepseek_v4", n_routed_experts=2, num_hidden_layers=1, hidden_size=128, moe_intermediate_size=64
        )
        config = NS(model_config=NS(hf_config=hf))
        quant = AscendModelSlimConfig(_make_w2a8_description())
        experts = NS(expert_map_manager=NS(expert_map=None), moe_config=object())
        with (
            patch.object(modelslim_config, "get_current_vllm_config", return_value=config),
            patch.object(modelslim_config, "is_fused_moe_layer", side_effect=lambda layer: layer is experts),
            patch.object(modelslim_config, "w2a8_runtime_options", return_value={"graph_enabled": False}),
            patch.object(modelslim_config, "get_scheme_class") as get_scheme,
            patch("vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod") as moe_adapter,
            patch("vllm_ascend.quantization.method_adapters.AscendLinearMethod") as linear_adapter,
        ):
            scheme = get_scheme.return_value
            result = quant.get_quant_method(experts, "model.layers.0.mlp.experts")
            get_scheme.assert_called_with("W2A8", "moe")
            moe_adapter.assert_called_once_with(scheme.return_value, experts.moe_config)
            self.assertIs(result, moe_adapter.return_value)

            result = quant.get_quant_method(Mock(spec=LinearBase), "model.layers.0.self_attn.wq_a")
            get_scheme.assert_called_with(modelslim_config.FP8_METHOD, "ds_linear")
            scheme.assert_called_with([128, 128])
            linear_adapter.assert_called_once_with(scheme.return_value)
            self.assertIs(result, linear_adapter.return_value)

    def test_build_w2a8_layer_spec_valid_and_invalid(self):
        hf = NS(n_routed_experts=2, num_hidden_layers=1, hidden_size=128, moe_intermediate_size=64)
        spec = build_w2a8_layer_spec(_make_w2a8_description(), 0, hf)
        self.assertEqual(spec.expert_ids, (0, 1))
        self.assertEqual(spec.quant_types["gate_up"], {0: "w2", 1: "w2"})
        self.assertEqual(spec.quant_types["down"], {0: "w2", 1: "mxfp4"})

        # Invalid cases: mismatched w1/w3, perm field, missing field.
        bad_mismatch = _make_w2a8_description()
        for f in ("packed_indices", "codebooks", "out_dim_scale"):
            bad_mismatch.pop(f"layers.0.ffn.experts.0.w3.{f}")
        bad_mismatch["layers.0.ffn.experts.0.w3.weight"] = "W4A8_MXFP"
        bad_mismatch["layers.0.ffn.experts.0.w3.scale"] = "W4A8_MXFP"

        bad_perm = _make_w2a8_description()
        bad_perm["layers.0.ffn.experts.0.w1.perm"] = "W2A8"

        bad_missing = _make_w2a8_description()
        bad_missing.pop("layers.0.ffn.experts.1.w2.scale")

        for label, bad_desc in (("mismatch", bad_mismatch), ("perm", bad_perm), ("missing", bad_missing)):
            with self.subTest(case=label), self.assertRaises(ValueError):
                build_w2a8_layer_spec(bad_desc, 0, hf)

    def test_convert_expert_tensor_validates_bit_patterns(self):
        spec = W2A8ProjectionSpec(rows=64, columns=128)
        valid_scale = _u64_fp32_scale(1.0, 64)
        self.assertEqual(convert_expert_tensor("out_dim_scale", valid_scale, spec, "w2").dtype, torch.int64)

        # Low 13 bits non-zero must be rejected.
        bad_low13 = valid_scale.clone()
        bad_low13[0] = int(bad_low13[0].item()) | 1
        with self.assertRaises(ValueError):
            convert_expert_tensor("out_dim_scale", bad_low13, spec, "w2")

        # High 32 bits non-zero must be rejected.
        bad_high32 = valid_scale.clone()
        bad_high32[0] = int(bad_high32[0].item()) | (1 << 32)
        with self.assertRaises(ValueError):
            convert_expert_tensor("out_dim_scale", bad_high32, spec, "w2")

        # FP8 E4M3 NaN in codebooks must be rejected.
        nan_cb = torch.full((2, 4, 16, 2), 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn)
        with self.assertRaises(ValueError):
            convert_expert_tensor("codebooks", nan_cb, spec, "w2")

        # FP8 E8M0 NaN (0xFF) in MXFP4 scale must be rejected.
        nan_mxfp = torch.full((64, 4), 0xFF, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        with self.assertRaises(ValueError):
            convert_expert_tensor("weight_scale", nan_mxfp, spec, "mxfp4")

    def test_weight_loader_split_w1_w3_and_pack_full_ffn_bank(self):
        hf = NS(n_routed_experts=2, num_hidden_layers=1, hidden_size=128, moe_intermediate_size=64)
        layer_spec = build_w2a8_layer_spec(_make_w2a8_description(), 0, hf)
        moe_config = NS(num_logical_experts=2, num_experts=2, ep_size=1)
        scheme = AscendW2A8FusedMoEMethod(layer_spec, moe_config=moe_config)

        weight_dict = scheme.get_weight(2, 64, 128, torch.bfloat16)
        layer = nn.Module()
        layer.swiglu_limit = 10.0
        for name, tensor in weight_dict.items():
            param = nn.Parameter(tensor, requires_grad=False)
            param.w2a8_parameter_name = name
            layer.register_parameter(name, param)

        # Load w1 and w3 separately into w13_* for experts 0 and 1 (both w2).
        for eid in (0, 1):
            for shard_id in ("w1", "w3"):
                idx_val = torch.full((2, 8, 16, 8), eid + (1 if shard_id == "w1" else 2), dtype=torch.uint8)
                cb_val = torch.zeros((2, 4, 16, 2), dtype=torch.uint8).view(torch.float8_e4m3fn)
                sc_val = _u64_fp32_scale(1.0, 64)
                self.assertTrue(
                    scheme.weight_loader(
                        layer.w13_packed_indices, idx_val, shard_id=shard_id, expert_id=eid, return_success=True
                    )
                )
                self.assertTrue(
                    scheme.weight_loader(
                        layer.w13_codebooks, cb_val, shard_id=shard_id, expert_id=eid, return_success=True
                    )
                )
                self.assertTrue(
                    scheme.weight_loader(
                        layer.w13_out_dim_scale, sc_val, shard_id=shard_id, expert_id=eid, return_success=True
                    )
                )

        # Incomplete before w2 is loaded.
        with self.assertRaises(ValueError):
            scheme.validate_loaded()

        # Duplicate w1 load must raise.
        with self.assertRaises(ValueError):
            scheme.weight_loader(
                layer.w13_packed_indices,
                torch.zeros((2, 8, 16, 8), dtype=torch.uint8),
                shard_id="w1",
                expert_id=0,
                return_success=True,
            )

        # Load w2 for expert 0 (w2) and expert 1 (mxfp4).
        scheme.weight_loader(
            layer.w2_packed_indices, torch.zeros((4, 4, 16, 8), dtype=torch.uint8), shard_id="w2", expert_id=0
        )
        scheme.weight_loader(
            layer.w2_codebooks,
            torch.zeros((4, 2, 16, 2), dtype=torch.uint8).view(torch.float8_e4m3fn),
            shard_id="w2",
            expert_id=0,
        )
        scheme.weight_loader(layer.w2_out_dim_scale, _u64_fp32_scale(1.0, 128), shard_id="w2", expert_id=0)
        scheme.weight_loader(layer.w2_weight, torch.zeros((128, 32), dtype=torch.uint8), shard_id="w2", expert_id=1)
        scheme.weight_loader(
            layer.w2_weight_scale,
            torch.full((128, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            shard_id="w2",
            expert_id=1,
        )

        scheme.validate_loaded()
        layer.register_buffer("w2a8_anchor", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        bank = build_full_ffn_bank(layer, layer_spec, swiglu_limit=10.0)
        self.assertEqual(bank["activation_type"], "swiglu_clamped")
        self.assertEqual(int(bank["gate_w4"][0].item()), 0b00)
        self.assertEqual(int(bank["down_w4"][0].item()), 0b10)

    def test_layout_helpers(self):
        self.assertEqual(swiglu_variant_for_limit(0.0), 0)
        self.assertEqual(swiglu_variant_for_limit(10.0), 1)
        with self.assertRaises(ValueError):
            swiglu_variant_for_limit(5.0)

        blocks = torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2)
        interleaved = interleave_gate_up_blocks(blocks)
        self.assertTrue(torch.equal(interleaved[:, 0], torch.tensor([0, 4, 2, 6], dtype=torch.uint8)))

        packed = pack_mxfp4_zn(torch.zeros((32, 16), dtype=torch.uint8))
        self.assertEqual(tuple(packed.shape), (1, 2, 16, 16))
        self.assertEqual(packed.dtype, torch.uint8)

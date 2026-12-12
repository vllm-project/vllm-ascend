# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.models.hy_v4_flash import native_model as model


@pytest.fixture
def runtime(monkeypatch):
    text = SimpleNamespace(
        validate_flash_config=lambda: None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        engram_layer_ids=[],
        enable_ihc=True,
        learnable_sink=True,
        gated_mla=True,
        gating_type="elementwise",
        swa_qk_rope_head_dim=64,
        num_attention_heads=32,
        swa_num_attention_heads=64,
    )
    monkeypatch.setattr(model, "is_950", lambda: True)
    monkeypatch.setattr(model, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16, quantization="ascend"),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            enable_dbo=False,
            tensor_parallel_size=1,
        ),
        use_v2_model_runner=True,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        quant_config=SimpleNamespace(quant_description={"model_quant_type": "W4A8_MXFP", "group_size": 32}),
    )


def test_modelslim_mxfp4_weights_with_fp8_kv(runtime):
    model.validate_runtime(runtime)


def _mooncake_transfer(role):
    return SimpleNamespace(
        kv_role=role,
        kv_connector="MooncakeConnectorV2",
        get_from_extra_config=lambda key, default: default,
    )


@pytest.mark.parametrize("tp", [1, 4])
def test_modelslim_w4a4_supports_dedicated_prefill(runtime, tp):
    runtime.kv_transfer_config = _mooncake_transfer("kv_producer")
    runtime.parallel_config.tensor_parallel_size = tp
    runtime.quant_config.quant_description["model_quant_type"] = "W4A4_MXFP4"
    model.validate_runtime(runtime)


@pytest.mark.parametrize("role", [None, "kv_consumer", "kv_both"])
def test_modelslim_w4a4_rejects_non_prefill_roles(runtime, role):
    runtime.kv_transfer_config = _mooncake_transfer(role) if role else None
    runtime.quant_config.quant_description["model_quant_type"] = "W4A4_MXFP4"
    with pytest.raises(ValueError, match="Dedicated prefill"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize("is_950,group_size", [(False, 32), (True, 64)])
def test_modelslim_w4a4_requires_950_and_group_size_32(runtime, monkeypatch, is_950, group_size):
    monkeypatch.setattr(model, "is_950", lambda: is_950)
    runtime.kv_transfer_config = _mooncake_transfer("kv_producer")
    runtime.quant_config.quant_description = {"model_quant_type": "W4A4_MXFP4", "group_size": group_size}
    with pytest.raises(ValueError, match="group size 32 on Ascend 950"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize("recipe,group_size", [("W4A8_DYNAMIC", 32), ("W4A8_MXFP", 64)])
def test_modelslim_rejects_other_weight_encodings(runtime, recipe, group_size):
    runtime.quant_config.quant_description = {"model_quant_type": recipe, "group_size": group_size}
    with pytest.raises(ValueError, match="W4A8_MXFP with group size 32"):
        model.validate_runtime(runtime)


def test_modelslim_requires_mxfp_hardware(runtime, monkeypatch):
    monkeypatch.setattr(model, "is_950", lambda: False)
    with pytest.raises(ValueError, match="Ascend 950"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize("block", [(128, 128), (64, 128)])
def test_native_fp8_retains_its_block_scale_contract(runtime, block):
    runtime.model_config.quantization = "fp8"
    runtime.quant_config = SimpleNamespace(weight_block_size=block)
    if block == (128, 128):
        model.validate_runtime(runtime)
    else:
        with pytest.raises(ValueError, match="128x128 block scales"):
            model.validate_runtime(runtime)


def test_prepared_mxfp_linear_input_preserves_scale_pair():
    from vllm.model_executor.layers.linear import apply_flattened

    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    for shape in ((4, 32), (2, 2, 32)):
        packed = PreparedLinearInput(torch.zeros(shape, dtype=torch.uint8), torch.ones(shape[:-1]), torch.bfloat16)
        assert apply_flattened(lambda values: values, packed) is packed


class TestModelOwnedQuantization(TestCase):
    def test_fusion_roles_and_public_schemes(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        from vllm_ascend.models.hy_v4_flash import config, moe
        from vllm_ascend.quantization.methods.w4a4 import w4a4_mxfp4 as w4a4
        from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4 as w4a8

        for role in ("kv_producer", "kv_consumer", None):
            for group in (32, 64):
                for hardware in (False, True):
                    current = SimpleNamespace(
                        quant_config=SimpleNamespace(quant_description={"group_size": group}),
                        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="hy_v4_flash")),
                        parallel_config=SimpleNamespace(enable_eplb=False),
                        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
                    )
                    with self.subTest(role=role, group=group, hardware=hardware), ExitStack() as stack:
                        for module in (moe, w4a4, w4a8):
                            stack.enter_context(patch.object(module, "get_current_vllm_config", return_value=current))
                        for module in (w4a4, w4a8):
                            stack.enter_context(patch.object(module, "require_mx_weight_format"))
                        stack.enter_context(patch.object(config, "is_950", return_value=hardware))
                        for cls in (moe._ClampedW4A4MoE, moe._ClampedW4A8MoE):
                            base = (
                                w4a4.AscendW4A4MXFP4DynamicFusedMoEMethod
                                if cls is moe._ClampedW4A4MoE
                                else w4a8.AscendW4A8MXFPDynamicFusedMoEMethod
                            )
                            routed = SimpleNamespace(quant_method=SimpleNamespace(quant_method=base()))
                            moe._use_clamped_experts(routed)
                            method = routed.quant_method.quant_method
                            self.assertIsInstance(method, cls)
                            expected = group == 32 and (
                                role == "kv_producer" or (cls is moe._ClampedW4A8MoE and hardware)
                            )
                            self.assertEqual(method.supports_fused_activation(MoEActivation.SILU), expected)
                        # HY4 role policy no longer leaks into the registered public schemes.
                        for cls in (
                            w4a4.AscendW4A4MXFP4DynamicFusedMoEMethod,
                            w4a8.AscendW4A8MXFPDynamicFusedMoEMethod,
                        ):
                            method = cls()
                            self.assertTrue(method.supports_fused_activation(MoEActivation.SILU))
                            self.assertFalse(hasattr(method, "fused_clamped_silu"))

    def test_mxfp4_fusion_and_group_limit_preserve_clipping(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        from vllm_ascend.models.hy_v4_flash import moe

        hidden = torch.tensor([[20.0, -20.0, 2.0, -20.0, 20.0, 3.0]])
        gate, up = hidden.chunk(2, -1)
        expected = torch.nn.functional.silu(gate.clamp(max=7)) * up.clamp(-7, 7)
        for cls in (moe._ClampedW4A4MoE, moe._ClampedW4A8MoE):
            for group_type, groups in ((0, 3), (1, 256), (1, 257), (2, 3)):
                with self.subTest(cls=cls.__name__, group_type=group_type, groups=groups):
                    method = object.__new__(cls)
                    inputs = SimpleNamespace(
                        activation=MoEActivation.SILU,
                        swiglu_limit=7.0,
                        group_list_type=group_type,
                        group_list=torch.zeros(groups, dtype=torch.int64),
                    )

                    def fused(x, **kwargs):
                        self.assertEqual(kwargs["swiglu_mode"], 2)
                        self.assertEqual((kwargs["glu_alpha"], kwargs["glu_bias"], kwargs["scale_alg"]), (1.0, 0.0, 0))
                        g, u = x.chunk(2, -1)
                        return torch.nn.functional.silu(g.clamp(max=kwargs["clamp_limit"])) * u.clamp(
                            -7, 7
                        ), torch.ones(1)

                    with (
                        patch.object(method, "apply_gmm1", return_value=hidden.clone()),
                        patch.object(method, "apply_act_quant", side_effect=lambda _, x: (x, torch.ones(1))) as quant,
                        patch.object(
                            moe.torch_npu,
                            "npu_swiglu",
                            side_effect=lambda x: torch.nn.functional.silu(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1],
                        ),
                        patch.object(moe.torch_npu, "npu_swiglu_mx_quant", side_effect=fused, create=True) as fusion,
                        patch.object(moe, "maybe_normalize_mxfp_scale_layout", side_effect=lambda x: x),
                    ):
                        actual, _ = method.apply_gmm1_act_quant(inputs)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    fallback = group_type == 2 or groups > 256
                    self.assertEqual(quant.call_count, int(fallback))
                    self.assertEqual(fusion.call_count, int(not fallback))

    def test_mxfp8_reuses_public_mode_two_without_repacking(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        from vllm_ascend.models.hy_v4_flash import moe
        from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

        method = object.__new__(moe._ClampedMXFP8MoE)
        inputs = MoEMlpComputeInput(
            torch.empty(2, 32), torch.tensor([2]), 1, None, None, None, None, True, swiglu_limit=7.0
        )
        result = (torch.ones(2, 16), torch.ones(2))
        with patch.object(
            moe.AscendW8A8MXFP8DynamicFusedMoEMethod, "apply_gmm1_act_quant", return_value=result
        ) as shared:
            self.assertIs(method.apply_gmm1_act_quant(inputs), result)
            forwarded = shared.call_args.args[0]
            self.assertEqual(forwarded.activation, MoEActivation.SWIGLUOAI_UNINTERLEAVE)
            self.assertEqual((forwarded.swiglu_alpha, forwarded.swiglu_beta), (1.0, 0.0))
            self.assertIs(forwarded.hidden_states, inputs.hidden_states)
            self.assertEqual(inputs.activation, MoEActivation.SILU)
            unclamped = replace(inputs, swiglu_limit=0.0)
            method.apply_gmm1_act_quant(unclamped)
            self.assertIs(shared.call_args.args[0], unclamped)

    def test_dense_query_retains_resolved_block_weights(self):
        from vllm_ascend.models.hy_v4_flash import native_attention as attention
        from vllm_ascend.quantization.methods.w8a8.fp8_block import resolve_block_scales

        method = object.__new__(attention._DenseQueryProjection)
        method.block_n = method.block_k = 128
        method.model_dtype = torch.bfloat16
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.ones(128, 128, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(torch.full((1, 1), 1.5), requires_grad=False)
        expected = resolve_block_scales(layer.weight, layer.weight_scale_inv, 128, 128, torch.bfloat16)
        with patch.object(attention, "maybe_trans_nz", side_effect=lambda x: x):
            method.process_weights_after_loading(layer)
        self.assertFalse(method.use_mxfp8)
        self.assertFalse(hasattr(layer, "weight_scale_inv"))
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)

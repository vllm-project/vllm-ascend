from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.model_executor.utils as vllm_model_executor_utils
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.parameter import BlockQuantScaleParameter

from tests.ut.base import TestBase
from vllm_ascend.quantization.method_adapters import (
    AscendFusedMoEMethod,
    AscendKVCacheMethod,
    AscendLinearMethod,
    _make_mx_scale_weight_loader,
)
from vllm_ascend.quantization.methods.base import AscendAttentionScheme, AscendLinearScheme, AscendMoEScheme

MODULE = "vllm_ascend.quantization.method_adapters"


def _make_layer(tp_rank=0, tp_size=1):
    """Bare layer stand-in that carries the TP fields the loaders read."""
    layer = torch.nn.Module()
    layer.tp_rank = tp_rank
    layer.tp_size = tp_size
    return layer


def test_mx_scale_weight_loader_preserves_group_phase():
    weight_loader = MagicMock()
    param = torch.nn.Parameter(torch.empty(2, 17), requires_grad=False)
    param.input_dim = 1
    loader = _make_mx_scale_weight_loader(
        weight_loader,
        tp_rank=3,
        input_size_per_partition=528,
        group_size=32,
    )
    loaded_weight = torch.arange(2 * 66, dtype=torch.float32).reshape(2, 66)

    loader(param, loaded_weight)

    weight_loader.assert_not_called()
    torch.testing.assert_close(param, loaded_weight[:, 49:66])


def test_mx_scale_weight_loader_accepts_pre_sharded_scale():
    weight_loader = MagicMock()
    param = torch.nn.Parameter(torch.empty(2, 17), requires_grad=False)
    param.input_dim = 1
    loader = _make_mx_scale_weight_loader(
        weight_loader,
        tp_rank=3,
        input_size_per_partition=528,
        group_size=32,
    )
    loaded_weight = torch.arange(2 * 17, dtype=torch.float32).reshape(2, 17)

    loader(param, loaded_weight)

    weight_loader.assert_not_called()
    torch.testing.assert_close(param, loaded_weight)


def _copy_weight_preserves_e8m0_bytes() -> bool:
    if not hasattr(torch, "float8_e8m0fnu"):
        return False
    dst = torch.zeros(1, dtype=torch.uint8)
    src = torch.tensor([128], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    try:
        vllm_model_executor_utils.copy_weight_(dst, src)
    except (RuntimeError, NotImplementedError):
        return False
    return int(dst.item()) == 128


def test_mx_scale_weight_loader_delegates_to_copy_weight():
    weight_loader = MagicMock()
    loader = _make_mx_scale_weight_loader(
        weight_loader,
        tp_rank=3,
        input_size_per_partition=528,
        group_size=32,
    )

    # Exact-shape / TP=1 / pre-sharded path.
    param_exact = torch.nn.Parameter(torch.empty(2, 17, dtype=torch.uint8), requires_grad=False)
    param_exact.input_dim = 1
    loaded_exact = torch.arange(2 * 17, dtype=torch.uint8).reshape(2, 17)
    with patch(f"{MODULE}.copy_weight_", wraps=vllm_model_executor_utils.copy_weight_) as mock_copy:
        loader(param_exact, loaded_exact)
    mock_copy.assert_called_once()
    assert mock_copy.call_args.args[0].data_ptr() == param_exact.data.data_ptr()
    assert torch.equal(param_exact, loaded_exact)

    # Unaligned TP boundary path.
    param_unaligned = torch.nn.Parameter(torch.empty(2, 17, dtype=torch.uint8), requires_grad=False)
    param_unaligned.input_dim = 1
    loaded_full = torch.arange(2 * 66, dtype=torch.uint8).reshape(2, 66)
    with patch(f"{MODULE}.copy_weight_", wraps=vllm_model_executor_utils.copy_weight_) as mock_copy:
        loader(param_unaligned, loaded_full)
    mock_copy.assert_called_once()
    assert mock_copy.call_args.args[0].data_ptr() == param_unaligned.data.data_ptr()
    assert torch.equal(param_unaligned, loaded_full[:, 49:66])
    weight_loader.assert_not_called()


def test_mx_scale_weight_loader_preserves_e8m0_bytes():
    if not _copy_weight_preserves_e8m0_bytes():
        pytest.skip("Requires vLLM copy_weight_ with byte-container support (vllm#65256)")

    weight_loader = MagicMock()
    loader = _make_mx_scale_weight_loader(
        weight_loader,
        tp_rank=3,
        input_size_per_partition=528,
        group_size=32,
    )

    # Exact-shape / TP=1 / pre-sharded path covering all 256 E8M0 encodings.
    raw_exact = torch.arange(256, dtype=torch.uint8).reshape(2, 128)
    param_exact = torch.nn.Parameter(torch.empty_like(raw_exact), requires_grad=False)
    param_exact.input_dim = 1
    loader(param_exact, raw_exact.view(torch.float8_e8m0fnu))
    assert torch.equal(param_exact, raw_exact)

    # Unaligned TP boundary path (non-contiguous narrow) covering all 256 encodings.
    raw_full = torch.arange(16 * 66, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(16, 66)
    param_unaligned = torch.nn.Parameter(torch.empty(16, 17, dtype=torch.uint8), requires_grad=False)
    param_unaligned.input_dim = 1
    loader(param_unaligned, raw_full.view(torch.float8_e8m0fnu))
    assert torch.equal(param_unaligned, raw_full[:, 49:66])
    weight_loader.assert_not_called()


class TestAscendLinearMethod(TestBase):
    def setUp(self):
        self.mock_scheme = MagicMock(spec=AscendLinearScheme)
        self.mock_scheme.get_weight.return_value = {
            "weight": torch.empty(128, 256, dtype=torch.int8),
            "_packed_dim": 0,
            "_packed_factor": 0.1,
        }
        self.mock_scheme.get_pertensor_param.return_value = {
            "weight_scale_pertensor": torch.empty(1, 1, dtype=torch.int8),
        }
        self.mock_scheme.get_perchannel_param.return_value = {
            "weight_scale_perchannel": torch.empty(128, 1, dtype=torch.int8),
        }
        self.mock_scheme.get_pergroup_param.return_value = {
            "weight_scale_second": torch.empty(128, 2, dtype=torch.int8),
            "weight_offset_second": torch.empty(128, 2, dtype=torch.int8),
            "weight_scale_pergroup": torch.empty(128, 2, dtype=torch.int8),
        }
        self.method = AscendLinearMethod(self.mock_scheme)

    @patch("vllm_ascend.quantization.method_adapters.PerTensorScaleParameter")
    def test_create_weights(self, mock_parameter):
        mock_parameter.return_value = torch.nn.Parameter(torch.empty(1, 1, dtype=torch.int8), requires_grad=False)
        layer = torch.nn.Module()
        weight_loader = MagicMock()
        self.method.create_weights(
            layer,
            input_size_per_partition=256,
            output_partition_sizes=[128],
            input_size=256,
            output_size=128,
            params_dtype=torch.bfloat16,
            weight_loader=weight_loader,
        )
        # Check get_weight method
        self.mock_scheme.get_weight.assert_called_once_with(256, 128, torch.bfloat16)
        self.assertIn("weight", dict(layer.named_parameters()))
        self.assertNotIn("_packed_dim", dict(layer.named_parameters()))
        self.assertNotIn("_packed_factor", dict(layer.named_parameters()))
        self.assertEqual(layer.weight.input_dim, 1)
        self.assertEqual(layer.weight.output_dim, 0)
        self.assertEqual(layer.weight.packed_dim, 0)
        self.assertEqual(layer.weight.packed_factor, 0.1)

        # Check per tensor param
        self.mock_scheme.get_pertensor_param.assert_called_once()
        self.assertTrue(layer.weight_scale_pertensor.ignore_warning)
        self.assertEqual(layer.weight_scale_pertensor.weight_loader, weight_loader)

        # Check per channel param
        self.mock_scheme.get_perchannel_param.assert_called_once_with(128, torch.bfloat16)
        self.assertEqual(layer.weight_scale_perchannel.output_dim, 0)
        self.assertEqual(layer.weight_scale_perchannel.weight_loader, weight_loader)

        # Check per group param
        self.mock_scheme.get_pergroup_param.assert_called_once()
        self.assertEqual(layer.weight_scale_pergroup.output_dim, 0)
        self.assertFalse(hasattr(layer.weight_scale_pergroup, "input_dim"))
        self.assertEqual(layer.weight_scale_second.input_dim, 1)
        self.assertEqual(layer.weight_offset_second.input_dim, 1)

    def test_block_quant_scale_uses_the_upstream_parameter_type(self):
        # vLLM's loaders round shard bounds up to whole blocks only for
        # BlockQuantScaleParameter, and they read the block size off the layer.
        # A plain parameter takes the bit-packing path instead, which truncates
        # and so drops the scale row covering a shard whose height is not a
        # whole number of blocks.
        self.mock_scheme.get_pergroup_param.return_value = {
            "weight_scale_inv": torch.empty(21, 48, dtype=torch.float32),
            "_block_quant_scale": (128, 128),
        }
        layer = _make_layer()
        weight_loader = MagicMock()

        # vLLM's typed parameters read the TP rank while constructing, which is
        # unavailable without a distributed group.
        with (
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
        ):
            self.method.create_weights(
                layer,
                input_size_per_partition=6144,
                output_partition_sizes=[2048, 576],
                input_size=6144,
                output_size=2624,
                params_dtype=torch.bfloat16,
                weight_loader=weight_loader,
            )

        self.assertIsInstance(layer.weight_scale_inv, BlockQuantScaleParameter)
        self.assertEqual(layer.weight_block_size, (128, 128))
        self.assertEqual(layer.weight_scale_inv.output_dim, 0)
        self.assertEqual(layer.weight_scale_inv.input_dim, 1)
        self.assertNotIn("_block_quant_scale", dict(layer.named_parameters()))

    def test_block_quant_scale_prefers_the_v2_weight_loader(self):
        # The plain loaders narrow a scale by the weight shard size and would
        # read past its end for a shard smaller than one tile; the v2 loaders
        # round the bound up to whole tiles.
        self.mock_scheme.get_pergroup_param.return_value = {
            "weight_scale_inv": torch.empty(1, 1, dtype=torch.float32),
            "_block_quant_scale": (128, 128),
        }
        layer = _make_layer()
        v2_loader = MagicMock()
        layer.weight_loader_v2 = v2_loader
        plain_loader = MagicMock()

        with (
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
        ):
            self.method.create_weights(
                layer,
                input_size_per_partition=64,
                output_partition_sizes=[64],
                input_size=512,
                output_size=512,
                params_dtype=torch.bfloat16,
                weight_loader=plain_loader,
            )

        self.assertEqual(layer.weight_scale_inv.weight_loader, v2_loader)
        self.assertEqual(layer.weight.weight_loader, plain_loader)

    def test_process_weights_after_loading_delegates(self):
        layer = torch.nn.Module()
        self.mock_scheme.process_weights_after_loading.return_value = None
        self.method.process_weights_after_loading(layer)
        self.mock_scheme.process_weights_after_loading.assert_called_once_with(layer)

    def test_create_weights_validates_before_allocating(self):
        self.mock_scheme.validate_weight_shapes.side_effect = ValueError("invalid shape")
        layer = torch.nn.Module()
        with self.assertRaisesRegex(ValueError, "invalid shape"):
            self.method.create_weights(layer, 256, [192], 256, 1536, torch.bfloat16)
        self.mock_scheme.validate_weight_shapes.assert_called_once_with(layer, 256, 1536, 256, [192])
        self.mock_scheme.get_weight.assert_not_called()

    def test_apply_delegates_to_scheme(self):
        layer = MagicMock(spec=ColumnParallelLinear)
        x = torch.randn(4, 256)
        self.mock_scheme.apply.return_value = torch.randn(4, 128)
        output = self.method.apply(layer, x)
        self.mock_scheme.apply.assert_called_once()
        self.assertEqual(output.shape, (4, 128))


class TestAscendKVCacheMethod(TestBase):
    def setUp(self):
        self.mock_scheme = MagicMock(spec=AscendAttentionScheme)
        self.mock_scheme.create_weights.return_value = None
        self.mock_scheme.process_weights_after_loading.return_value = None
        self.method = AscendKVCacheMethod(self.mock_scheme)

    def test_create_weights_delegates(self):
        layer = torch.nn.Module()
        self.method.create_weights(layer)
        self.mock_scheme.create_weights.assert_called_once_with(layer)

    def test_process_weights_after_loading_delegates(self):
        layer = torch.nn.Module()
        self.method.process_weights_after_loading(layer)
        self.mock_scheme.process_weights_after_loading.assert_called_once_with(layer)

    def test_apply_delegates(self):
        layer = torch.nn.Module()
        query = torch.randn(4, 8, 64)
        key = torch.randn(4, 8, 64)
        value = torch.randn(4, 8, 64)
        self.mock_scheme.apply.return_value = torch.randn(4, 8, 64)
        self.method.apply(
            layer,
            query,
            key,
            value,
            kv_cache=None,
            attn_metadata=None,
            attn_type=None,
            scale=1.0,
            output=None,
        )
        self.mock_scheme.apply.assert_called_once()


class TestAscendFusedMoEMethod(TestBase):
    def setUp(self):
        self.mock_scheme = MagicMock(spec=AscendMoEScheme)
        self.mock_scheme.group_size = 0
        self.mock_moe_config = MagicMock()
        self.method = AscendFusedMoEMethod(self.mock_scheme, self.mock_moe_config)

    def test_process_weights_after_loading_delegates(self):
        layer = torch.nn.Module()
        self.mock_scheme.process_weights_after_loading.return_value = None
        self.method.process_weights_after_loading(layer)
        self.mock_scheme.process_weights_after_loading.assert_called_once_with(layer)

    def test_create_weights_registers_parameters(self):
        self.mock_scheme.get_weight.return_value = {
            "w13_weight": torch.empty(8, 256, 128, dtype=torch.int8),
            "w2_weight": torch.empty(8, 128, 256, dtype=torch.int8),
        }
        self.mock_scheme.get_dynamic_quant_param.return_value = {
            "w13_weight_scale_second": torch.empty(8, 256, 1, dtype=torch.bfloat16),
            "w2_weight_offset_second": torch.empty(8, 128, 1, dtype=torch.bfloat16),
            "w2_scale_bias": torch.empty(8, 128, 1, dtype=torch.bfloat16),
            "w13_weight_scale": torch.empty(8, 256, 1, dtype=torch.bfloat16),
            "w2_weight_offset": torch.empty(8, 128, 1, dtype=torch.bfloat16),
        }
        # per channel quantization
        layer = self.create_moe_weights()
        self.assertIn("w13_weight", dict(layer.named_parameters()))
        self.assertIn("w2_weight", dict(layer.named_parameters()))

        self.assertEqual(layer.w13_weight_scale_second.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w2_weight_offset_second.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w2_scale_bias.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w13_weight_scale.quant_method, FusedMoeWeightScaleSupported.CHANNEL.value)
        self.assertEqual(layer.w2_weight_offset.quant_method, FusedMoeWeightScaleSupported.CHANNEL.value)

        # per group quantization
        self.mock_scheme.group_size = 128
        layer = self.create_moe_weights()
        self.assertEqual(layer.w13_weight_scale.quant_method, FusedMoeWeightScaleSupported.GROUP.value)
        self.assertEqual(layer.w2_weight_offset.quant_method, FusedMoeWeightScaleSupported.GROUP.value)

    def create_moe_weights(self, intermediate_size_per_partition=256):
        layer = torch.nn.Module()
        self.method.create_weights(
            layer,
            num_experts=8,
            hidden_size=128,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=torch.bfloat16,
        )
        return layer

    def test_create_weights_validates_before_allocating(self):
        self.mock_scheme.validate_weight_shapes.side_effect = ValueError("invalid shape")
        with self.assertRaisesRegex(ValueError, "invalid shape"):
            self.create_moe_weights(intermediate_size_per_partition=250)
        self.mock_scheme.get_weight.assert_not_called()

    def test_apply_method(self):
        layer = torch.nn.Module()
        x = torch.randn(8, 64)
        topk_weights = torch.randn(8, 3)
        topk_ids = torch.randint(0, 64, (8, 3), dtype=torch.int64)
        self.mock_scheme.apply.return_value = None
        self.method.apply(
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        self.mock_scheme.apply.assert_called_once()

    def test_get_eplb_weight_views_delegates_to_moe_scheme(self):
        layer = torch.nn.Module()
        weight_views = [torch.randn(8, 16)]
        self.mock_scheme.get_eplb_weight_views.return_value = weight_views

        result = self.method.get_eplb_weight_views(layer)

        self.assertIs(result, weight_views)
        self.mock_scheme.get_eplb_weight_views.assert_called_once_with(layer)

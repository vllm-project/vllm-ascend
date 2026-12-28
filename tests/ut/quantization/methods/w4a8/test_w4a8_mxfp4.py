from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
import torch.nn as nn
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.model_loader.reload.direct import (
    begin_direct_reload,
    finish_direct_reload,
    record_checkpoint_layout,
)
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.model_loader.reload.layerwise import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import (
    AscendW4A8MXFPDSDynamicFusedMoEMethod,
    AscendW4A8MXFPDynamicFusedMoEMethod,
    AscendW4A8MXFPDynamicLinearMethod,
)


class TestAscendW4A8MXFP4LinearMethod(TestBase):
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mx_profile = patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile")
        mx_profile.start().return_value.supports_weight_format.return_value = True
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW4A8MXFPDynamicLinearMethod()

    def test_get_weight_various_input_sizes(self):
        for input_size in [64, 128, 256, 512]:
            result = self.scheme.get_weight(input_size, 128, torch.bfloat16)
            self.assertEqual(result["weight"].shape, (128, input_size // 2))
            self.assertEqual(result["weight"].dtype, torch.uint8)

    def test_get_pergroup_param_based_on_group_size(self):
        group_sizes = [16, 32, 64]
        for gs in group_sizes:
            self.scheme.group_size = gs
            result = self.scheme.get_pergroup_param(256, 128, torch.bfloat16)
            self.assertEqual(result["weight_scale"].shape, (128, 256 // gs))
            self.assertEqual(result["weight_scale"].dtype, torch.uint8)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_weights_after_loading_transposes(self, mock_npu):
        # npu_format_cast returns the input tensor (mocked as identity)
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randint(0, 255, (128, 128), dtype=torch.uint8), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, (128, 128))
        self.assertEqual(layer.weight_scale.shape, (4, 128, 2))

    @staticmethod
    def _make_linear_layer():
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randint(0, 255, (128, 128), dtype=torch.uint8), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (128, 8), dtype=torch.uint8), requires_grad=False)
        return layer

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_records_original_shapes_and_marks_transformed(self, mock_npu):
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_linear_layer()
        self.scheme.process_weights_after_loading(layer)
        self.assertTrue(hasattr(layer, "_mxfp4_original_shapes"))
        self.assertEqual(layer._mxfp4_original_shapes["weight"], (128, 128))
        self.assertEqual(layer._mxfp4_original_shapes["weight_scale"], (128, 8))
        self.assertTrue(layer._mxfp4_transformed)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_is_idempotent(self, mock_npu):
        # The transform is not idempotent (a second transpose/reshape corrupts
        # it), so a repeated call must be a no-op. veRL calls process again
        # after load_weights(), which is exactly this path.
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_linear_layer()
        self.scheme.process_weights_after_loading(layer)
        weight_shape = layer.weight.shape
        scale_shape = layer.weight_scale.shape
        recorded = dict(layer._mxfp4_original_shapes)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, weight_shape)
        self.assertEqual(layer.weight_scale.shape, scale_shape)
        self.assertEqual(layer._mxfp4_original_shapes, recorded)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_restore_after_process_returns_original_shape(self, mock_npu):
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_linear_layer()
        original_weight_shape = layer.weight.shape
        original_scale_shape = layer.weight_scale.shape
        self.scheme.process_weights_after_loading(layer)
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertEqual(layer.weight.shape, original_weight_shape)
        self.assertEqual(layer.weight_scale.shape, original_scale_shape)
        self.assertEqual(layer.weight.dtype, torch.uint8)
        self.assertFalse(layer._mxfp4_transformed)

    def test_restore_without_process_is_noop(self):
        layer = self._make_linear_layer()
        original_weight_shape = layer.weight.shape
        original_scale_shape = layer.weight_scale.shape
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertEqual(layer.weight.shape, original_weight_shape)
        self.assertEqual(layer.weight_scale.shape, original_scale_shape)
        self.assertFalse(hasattr(layer, "_mxfp4_transformed"))

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_refit_cycle_restore_then_process_round_trips(self, mock_npu):
        # restore -> load_weights -> process must land back in the inference
        # layout, and the recorded shapes must survive the cycle.
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_linear_layer()
        self.scheme.process_weights_after_loading(layer)
        inference_weight_shape = layer.weight.shape
        inference_scale_shape = layer.weight_scale.shape
        self.scheme.restore_weights_for_rl_loading(layer)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, inference_weight_shape)
        self.assertEqual(layer.weight_scale.shape, inference_scale_shape)
        self.assertTrue(layer._mxfp4_transformed)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_apply_with_prequantized_input(self, mock_npu):
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128)
        layer = MagicMock()
        layer.weight = MagicMock(data=torch.randint(0, 255, (128, 128), dtype=torch.uint8))
        layer.weight_scale = MagicMock(data=torch.randint(0, 255, (4, 128, 2), dtype=torch.uint8))
        quantized_x = torch.randint(0, 255, (32, 128), dtype=torch.uint8)
        dynamic_scale = torch.randint(0, 255, (32, 4), dtype=torch.uint8)
        x = (quantized_x, dynamic_scale)
        with patch.object(self.scheme, "group_size", 32):
            output = self.scheme.apply(layer, x)
        self.assertEqual(output.shape[0], 32)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_apply_with_bf16_input(self, mock_npu):
        mock_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.randint(0, 255, (32, 4), dtype=torch.uint8),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 128)
        layer = MagicMock()
        layer.weight = MagicMock(data=torch.randint(0, 255, (128, 128), dtype=torch.uint8))
        layer.weight_scale = MagicMock(data=torch.randint(0, 255, (4, 128, 2), dtype=torch.uint8))
        x = torch.randn(32, 256, dtype=torch.bfloat16)
        with patch.object(self.scheme, "group_size", 32):
            output = self.scheme.apply(layer, x)
        self.assertEqual(output.shape[0], 32)


class TestAscendW4A8MXFP4MoEMethod(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 256

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mx_profile = patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile")
        mx_profile.start().return_value.supports_weight_format.return_value = True
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW4A8MXFPDynamicFusedMoEMethod()
        # The recipes read torch_npu's FP4 enum and perform the cast in their
        # own module, which environments without the NPU extension do not
        # provide, so that is also where the cast is observed.
        nz_npu_patcher = patch("vllm_ascend.quantization.nz.torch_npu")
        self.addCleanup(nz_npu_patcher.stop)
        self.mock_nz_npu = nz_npu_patcher.start()
        self.mock_nz_npu.float4_e2m1fn_x2 = 296
        self.mock_nz_npu.npu_format_cast.side_effect = lambda tensor, *args, **kwargs: tensor

    def test_validate_weight_shapes_for_routed_mxfp4(self):
        layer = nn.Module()
        self.scheme.group_size = 32

        for activation in (MoEActivation.SILU, MoEActivation.SITU):
            with self.subTest(activation=activation):
                layer.activation = activation
                with self.assertRaisesRegex(ValueError, r"divisible by 64.*got 288.*--enable-expert-parallel"):
                    self.scheme.validate_weight_shapes(layer, 288)
                self.scheme.validate_weight_shapes(layer, 320)
                self.scheme.validate_weight_shapes(layer, 2304)

    def test_v2_eplb_uses_expert_weight_list(self):
        vllm_config = create_mock_vllm_config()
        vllm_config.parallel_config.enable_eplb = True
        with (
            patch(
                "vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config",
                return_value=vllm_config,
            ),
            patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile") as mx_profile,
        ):
            mx_profile.return_value.supports_weight_format.return_value = True
            scheme = AscendW4A8MXFPDynamicFusedMoEMethod()

        self.assertTrue(scheme.supports_eplb)
        self.assertTrue(scheme.use_expert_weight_list)

    def test_get_weight_static_method(self):
        result = self.scheme.get_weight(self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16)
        self.assertEqual(result["w13_weight"].dtype, torch.uint8)
        self.assertEqual(result["w2_weight"].dtype, torch.uint8)
        self.assertEqual(
            result["w13_weight"].shape, (self.num_experts, 2 * self.intermediate_size, self.hidden_size // 2)
        )
        self.assertEqual(result["w2_weight"].shape, (self.num_experts, self.hidden_size, self.intermediate_size // 2))

    def test_get_dynamic_quant_param_based_on_group_size(self):
        group_sizes = [16, 32, 64]
        for gs in group_sizes:
            self.scheme.group_size = gs
            result = self.scheme.get_dynamic_quant_param(
                self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16
            )
            self.assertEqual(result["w13_weight_scale"].shape[2], self.hidden_size // gs)
            self.assertEqual(result["w13_weight_scale"].dtype, torch.uint8)
            self.assertEqual(result["w2_weight_scale"].dtype, torch.uint8)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_unfused_gmm1_uses_mxfp4_antiquant_scale(self, mock_npu):
        tokens = 4
        layer = self._make_moe_layer()
        inputs = SimpleNamespace(
            hidden_states=torch.empty(tokens, self.hidden_size, dtype=torch.float8_e4m3fn),
            dynamic_scale=torch.empty(tokens, 2, 2, dtype=torch.uint8),
            group_list=torch.tensor([tokens] + [0] * (self.num_experts - 1), dtype=torch.int32),
            group_list_type=1,
            layer=layer,
        )
        projected = torch.empty(tokens, layer.w13_weight.size(1), dtype=torch.bfloat16)
        mock_npu.npu_grouped_matmul.return_value = [projected]

        self.assertIs(self.scheme.apply_gmm1(inputs), projected)

        mock_npu.npu_grouped_matmul.assert_called_once()
        kwargs = mock_npu.npu_grouped_matmul.call_args.kwargs
        self.assertIsNone(kwargs["scale"])
        self.assertIsNone(kwargs["scale_dtype"])
        self.assertIs(kwargs["antiquant_scale"][0], layer.w13_weight_scale)
        self.assertIs(kwargs["per_token_scale"][0], inputs.dynamic_scale)
        self.assertEqual(kwargs["per_token_scale_dtype"], mock_npu.float8_e8m0fnu)
        self.assertEqual(kwargs["x_dtype"], torch.float8_e4m3fn)
        self.assertEqual(kwargs["weight_dtype"], mock_npu.float4_e2m1fn_x2)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", return_value=False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_weights_transposes_weights(self, mock_npu, mock_use_cann_megamoe, mock_vllm):
        # npu_format_cast returns the input tensor (mocked as identity)
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 256, 64), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 256, 4), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(torch.randint(0, 255, (8, 128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.shape, (8, 64, 256))
        self.assertEqual(layer.w2_weight.shape, (8, 128, 128))
        self.assertEqual(layer.w13_weight_scale.shape, (8, 2, 256, 2))
        self.assertEqual(layer.w2_weight_scale.shape, (8, 4, 128, 2))

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", return_value=False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_weights_pads_odd_tp_scale_groups(self, mock_npu, mock_use_cann_megamoe, mock_vllm):
        # A TP shard can leave intermediate_size_per_partition // group_size odd
        # (e.g. moe_intermediate_size=2304, group_size=32, tp_size=8 -> 9 groups).
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 256, 64), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 144), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 256, 4), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(torch.randint(1, 255, (8, 128, 9), dtype=torch.uint8), requires_grad=False)
        original_scale = layer.w2_weight_scale.data.clone()

        self.scheme.process_weights_after_loading(layer)

        # (g, n, k // 2, 2) after padding k=9 -> 10, then transposed to (g, k // 2, n, 2).
        self.assertEqual(layer.w2_weight_scale.shape, (8, 5, 128, 2))
        restored = layer.w2_weight_scale.data.transpose(-3, -2).reshape(8, 128, 10)
        torch.testing.assert_close(restored[..., :9], original_scale)
        torch.testing.assert_close(restored[..., 9], torch.zeros(8, 128, dtype=torch.uint8))

        # restore_weights_for_rl_loading must drop the padding, not crash trying to
        # reshape the padded (now even) tensor straight back to the odd original shape.
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertEqual(layer.w2_weight_scale.shape, (8, 128, 9))
        torch.testing.assert_close(layer.w2_weight_scale.data, original_scale)

    @staticmethod
    def _make_moe_layer():
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 256, 64), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 256, 4), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(torch.randint(0, 255, (8, 128, 8), dtype=torch.uint8), requires_grad=False)
        return layer

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch.npu.empty_cache")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_weights_creates_eplb_lists_and_gmm_views(self, mock_npu, mock_empty_cache):
        mock_npu.float4_e2m1fn_x2 = 296
        mock_npu.npu_format_cast.side_effect = lambda tensor, *args, **kwargs: tensor
        self.scheme.use_expert_weight_list = True
        layer = self._make_moe_layer()
        layer.activation = MoEActivation.SITU

        self.scheme.process_weights_after_loading(layer)

        weight_views = self.scheme.get_eplb_weight_views(layer)
        self.assertEqual([len(experts) for experts in weight_views], [self.num_experts] * 4)
        self.assertEqual(layer.w13_weight_list[0].shape, (256, 64))
        self.assertEqual(layer.w13_weight_list[0].dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(layer.w13_weight_scale_list[0].shape, (256, 2, 2))
        self.assertTrue(all(expert.storage_offset() == 0 for experts in weight_views for expert in experts))
        self.assertEqual(layer.w13_weight.numel(), 0)
        self.assertEqual(layer.w13_weight_scale.numel(), 0)
        self.assertEqual(self.mock_nz_npu.npu_format_cast.call_count, 2 * self.num_experts)
        self.assertTrue(
            all(
                call.kwargs["input_dtype"] == torch.float4_e2m1fn_x2
                for call in self.mock_nz_npu.npu_format_cast.call_args_list[: self.num_experts]
            )
        )
        mock_empty_cache.assert_called_once_with()

        w1, w1_scale, w2, w2_scale = self.scheme._get_mlp_weights(layer)
        self.assertEqual(w1[0].shape, (64, 256))
        self.assertEqual(w1_scale[0].shape, (2, 256, 2))
        self.assertEqual(w2_scale[0].shape, (4, 128, 2))
        self.assertEqual(w1[0].data_ptr(), layer.w13_weight_list[0].data_ptr())
        self.assertEqual(w2[0].data_ptr(), layer.w2_weight_list[0].data_ptr())

        with self.assertRaisesRegex(RuntimeError, "RL weight reload"):
            self.scheme.restore_weights_for_rl_loading(layer)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch.npu.empty_cache")
    def test_expert_list_reload_keeps_loaders_and_captured_slots(self, mock_empty_cache, use_mega, mock_vllm):
        def load(param, loaded_weight):
            self.assertEqual(param.dtype, loaded_weight.dtype)
            param.data.copy_(loaded_weight)

        def load_bytes(param, loaded_weight):
            # A transfer wrapper must still own both E8M0 scales at load time.
            load(param, loaded_weight.view(param.dtype))

        def fake_nz(tensor, *args, **kwargs):
            # Distinguish repacked weights from a direct copy of checkpoint bytes.
            return tensor.view(torch.uint8).bitwise_not().view(tensor.dtype)

        self.mock_nz_npu.npu_format_cast.side_effect = fake_nz
        config = SimpleNamespace(word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.bfloat16)
        mock_vllm.return_value = create_mock_vllm_config()
        for direct, mega in ((True, False), (False, False), (False, True)):
            with self.subTest(direct=direct, mega=mega):
                mock_vllm.return_value.parallel_config.enable_eplb = not mega
                use_mega.return_value = mega
                scheme = (
                    AscendW4A8MXFPDSDynamicFusedMoEMethod() if direct or mega else AscendW4A8MXFPDynamicFusedMoEMethod()
                )
                layer = nn.Module()
                layer.activation = MoEActivation.SITU if direct or mega else MoEActivation.SILU
                layer.quant_method = AscendFusedMoEMethod(scheme, MagicMock())
                layer.quant_method.create_weights(layer, 2, 128, 64, torch.bfloat16, weight_loader=load)
                params = dict(layer.named_parameters())
                for param in params.values():
                    param.data.view(torch.uint8).random_(0, 256)
                initial = {name: param.data.view(torch.uint8).clone() for name, param in params.items()}
                if direct:
                    record_checkpoint_layout(layer)
                else:
                    record_metadata_for_reloading(layer)
                scheme.process_weights_after_loading(layer)
                lists = {name: getattr(layer, f"{name}_list") for name in params}
                slots = {name: [(t, t.data_ptr()) for t in values] for name, values in lists.items()}
                with patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4._EXTRA_CTX") as context:
                    context.use_mega_moe = mega
                    views = scheme.get_fused_mc2_weights(layer)
                captured = dict(
                    w13_weight=views.w1,
                    w2_weight=views.w2,
                    w13_weight_scale=views.w1_scale,
                    w2_weight_scale=views.w2_scale,
                )

                for offset in (37, 0):
                    payload = {name: value + offset for name, value in initial.items()}
                    if direct:
                        begin_direct_reload(layer)
                        for param in params.values():
                            param.weight_loader = load_bytes
                    else:
                        initialize_layerwise_reload(layer)
                    for name, value in payload.items():
                        param = getattr(layer, name)
                        self.assertEqual(param.shape, value.shape)
                        param.weight_loader(param, value if direct else value.view(param.dtype))
                    if direct:
                        finish_direct_reload(layer, config, torch.device("cpu"))
                        for param in params.values():
                            self.assertIs(param.weight_loader, load_bytes)
                            param.weight_loader = load
                    else:
                        finalize_layerwise_reload(layer, config)

                    for name, param in params.items():
                        self.assertIs(getattr(layer, name), param)
                        self.assertIs(param.weight_loader, load)
                        self.assertEqual(param.numel(), 0)
                        self.assertEqual(param.untyped_storage().nbytes(), initial[name].nbytes if direct else 0)
                        self.assertIs(getattr(layer, f"{name}_list"), lists[name])
                        expected = payload[name].bitwise_not() if name.endswith("_weight") else payload[name]
                        for i, (slot, ptr) in enumerate(slots[name]):
                            self.assertIs(lists[name][i], slot)
                            self.assertEqual(slot.data_ptr(), ptr)
                            view = captured[name][i]
                            actual = view if mega else view.transpose(0, 1)
                            torch.testing.assert_close(actual.view(torch.uint8), expected[i].reshape(slot.shape))

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch.npu.empty_cache")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.envs_vllm.VLLM_RELOAD_MODE", "auto")
    def test_auto_expert_list_reload_preflight(self, mock_vllm, mock_empty_cache):
        config = mock_vllm.return_value = create_mock_vllm_config()
        config.parallel_config.enable_eplb = True
        config.weight_transfer_config = None
        scheme = AscendW4A8MXFPDynamicFusedMoEMethod()
        layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
        nn.Module.__init__(layer)
        layer.moe_config = SimpleNamespace(moe_parallel_config=SimpleNamespace(enable_eplb=True))
        layer.quant_method = AscendFusedMoEMethod(scheme, MagicMock())
        for name, param in self._make_moe_layer().named_parameters():
            layer.register_parameter(name, param)
        params = dict(layer.named_parameters())
        payload = {name: p.data.clone() for name, p in params.items()}
        record_checkpoint_layout(layer)
        scheme.process_weights_after_loading(layer)
        self.assertIsInstance(layer, WeightReloadValidator)
        self.assertTrue(all(p.untyped_storage().nbytes() == 0 for p in params.values()))

        # Simulate migration without changing any slot address or shape.
        before = {}
        for name in params:
            slots = getattr(layer, name + "_list")
            moved = slots[0].clone()
            slots[0].copy_(slots[1])
            slots[1].copy_(moved)
            before[name] = torch.stack(slots)
        model = nn.Sequential(layer)
        with self.assertRaisesRegex(RuntimeError, "fixed expert placement"):
            reload_weights(config, model, iter(()), None, True)

        from vllm_ascend.worker.worker import NPUWorker

        worker = MagicMock()
        worker.get_model.return_value = model
        with self.assertRaisesRegex(RuntimeError, "fixed expert placement"):
            NPUWorker._start_weight_update(worker)
        worker.weight_transfer_engine.start_weight_update.assert_not_called()
        for name, param in params.items():
            self.assertEqual(param.untyped_storage().nbytes(), 0)
            self.assertTrue(torch.equal(before[name], torch.stack(getattr(layer, name + "_list"))))

        # A static map or a non-EPLB expert list can be reloaded repeatedly.
        layer._static_logical_to_local_slot = {i: i for i in range(self.num_experts)}
        model_config = SimpleNamespace(
            word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.bfloat16
        )
        for offset in (37, 0):
            layer.validate_weight_reload()
            begin_direct_reload(layer)
            for name, param in params.items():
                self.assertIs(getattr(layer, name), param)
                param.data.copy_(payload[name] + offset)
            finish_direct_reload(layer, model_config, torch.device("cpu"))
            for name, param in params.items():
                self.assertEqual(param.untyped_storage().nbytes(), 0)
                actual = torch.stack(getattr(layer, name + "_list"))
                self.assertTrue(torch.equal(actual.reshape_as(payload[name]), payload[name] + offset))
            layer.moe_config.moe_parallel_config.enable_eplb = False
            layer._static_logical_to_local_slot = None

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch.npu.empty_cache")
    def test_expert_list_reload_rejects_changed_slots_before_copy(self, mock_empty_cache):
        self.scheme.use_expert_weight_list = True
        layer = self._make_moe_layer()
        record_checkpoint_layout(layer)
        self.scheme.process_weights_after_loading(layer)
        before = layer.w13_weight_list[0].clone()
        begin_direct_reload(layer)
        layer.w13_weight.data.bitwise_not_()
        del layer._already_called_process_weights_after_loading
        last = layer.w2_weight_scale_list.pop()
        with self.assertRaisesRegex(ValueError, "w2_weight_scale changed expert count"):
            self.scheme.process_weights_after_loading(layer)
        layer.w2_weight_scale_list.append(last[:1])
        with self.assertRaisesRegex(ValueError, "w2_weight_scale changed tensor schema"):
            self.scheme.process_weights_after_loading(layer)
        self.assertTrue(torch.equal(layer.w13_weight_list[0], before))

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch.npu.empty_cache")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_exported_eplb_views_carry_the_cast_they_were_built_with(self, mock_npu, mock_empty_cache):
        """EPLB rebuilds these weights, so the exported cast must be the one performed.

        A cast with these parameters lands on FRACTAL_NZ_C0_16 rather than
        FRACTAL_NZ, and copy_ refuses internal-format tensors whose storage
        descriptions disagree. The cast below and the exported view share one
        spec, and this pins that neither side restates the dtypes on its own.
        """
        self.scheme.use_expert_weight_list = True
        w13_specs = {}

        for activation in (MoEActivation.SITU, "silu"):
            with self.subTest(activation=activation):
                self.mock_nz_npu.npu_format_cast.reset_mock()
                layer = self._make_moe_layer()
                layer.activation = activation

                self.scheme.process_weights_after_loading(layer)
                views = self.scheme.get_eplb_weight_views(layer)

                calls = self.mock_nz_npu.npu_format_cast.call_args_list
                self.assertEqual(len(calls), 2 * self.num_experts)
                expected = [views[0]] * self.num_experts + [views[1]] * self.num_experts
                for call, view in zip(calls, expected):
                    self.assertEqual(call.kwargs, view.nz_cast_spec.cast_kwargs())
                # The scales stay ND and declare no cast.
                self.assertFalse([view for view in views[2:] if hasattr(view, "nz_cast_spec")])
                w13_specs[activation] = views[0].nz_cast_spec

        # SiTU reads the same bytes with the semantic dtype, so its w13 cast
        # differs; one spec for the whole method would be wrong.
        self.assertNotEqual(w13_specs[MoEActivation.SITU], w13_specs["silu"])

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", return_value=True)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch.npu.empty_cache")
    def test_megamoe_scales_preserve_e8m0_bytes(self, mock_empty_cache, mock_npu, mock_use_cann_megamoe, mock_vllm):
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        self.scheme.use_expert_weight_list = False
        layer = self._make_moe_layer()
        original_scales = {}
        for name in ("w13_weight_scale", "w2_weight_scale"):
            scale = getattr(layer, name).data
            # Cover every byte encoding to detect accidental numeric conversion.
            scale.copy_(torch.arange(scale.numel()).to(torch.uint8).reshape(scale.shape))
            original_scales[name] = scale.clone()

        self.scheme.process_weights_after_loading(layer)

        self.assertTrue(self.scheme.use_expert_weight_list)
        self.assertEqual(layer.w13_weight.numel(), 0)
        self.assertFalse(hasattr(layer, "cann_mega_moe_w13_weight_list"))
        with patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4._EXTRA_CTX") as context:
            context.use_mega_moe = True
            weights = self.scheme.get_fused_mc2_weights(layer)
        for actual, canonical in ((weights.w1, layer.w13_weight_list), (weights.w2, layer.w2_weight_list)):
            self.assertEqual(len(actual), len(canonical))
            self.assertTrue(all(a.data_ptr() == b.data_ptr() for a, b in zip(actual, canonical, strict=True)))
        self.assertEqual(self.mock_nz_npu.npu_format_cast.call_count, 2 * self.num_experts)
        for name, original in original_scales.items():
            scales = weights.w1_scale if name == "w13_weight_scale" else weights.w2_scale
            canonical_scales = getattr(layer, f"{name}_list")
            self.assertEqual(len(scales), original.shape[0])
            for expert, scale in enumerate(scales):
                with self.subTest(name=name, expert=expert):
                    self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                    self.assertEqual(scale.shape, (original.shape[1], original.shape[2] // 2, 2))
                    torch.testing.assert_close(scale.view(torch.uint8).flatten(), original[expert].flatten())
                    self.assertEqual(scale.data_ptr(), canonical_scales[expert].data_ptr())
                    # In-place EPLB updates must be visible through the MegaMoe view.
                    canonical_scales[expert].fill_(127)
                    self.assertTrue(torch.all(scale.view(torch.uint8) == 127))

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch.npu.empty_cache")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_megamoe_weights_preserve_packed_fp4_storage(self, mock_npu, mock_empty_cache):
        mock_npu.npu_format_cast.side_effect = lambda tensor, *args, **kwargs: tensor
        self.scheme.use_expert_weight_list = True
        for activation in (MoEActivation.SITU, "situ", "silu"):
            with self.subTest(activation=activation):
                layer = self._make_moe_layer()
                layer.activation = activation
                originals = {}
                for name in ("w13_weight", "w2_weight"):
                    weight = getattr(layer, name).data
                    # All byte encodings must preserve both packed FP4 values.
                    weight.copy_(torch.arange(weight.numel()).to(torch.uint8).reshape(weight.shape))
                    originals[name] = weight.clone()
                self.mock_nz_npu.npu_format_cast.reset_mock()
                self.scheme.process_weights_after_loading(layer)
                with patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4._EXTRA_CTX") as context:
                    context.use_mega_moe = True
                    weights = self.scheme.get_fused_mc2_weights(layer)
                self.assertIs(weights.w2, layer.w2_weight_list)
                eplb_views = self.scheme.get_eplb_weight_views(layer)
                w13_dtype = torch.uint8 if activation == "silu" else torch.float4_e2m1fn_x2
                self.assertEqual(layer.w13_weight_list[0].dtype, w13_dtype)
                for actual, canonical, original in (
                    (weights.w1, eplb_views[0], originals["w13_weight"]),
                    (weights.w2, eplb_views[1], originals["w2_weight"]),
                ):
                    self.assertEqual(len(actual), len(canonical))
                    for expert, (packed, source) in enumerate(zip(actual, canonical, strict=True)):
                        self.assertEqual(packed.dtype, torch.uint8)
                        self.assertEqual(packed.shape, source.shape)
                        self.assertEqual(packed.stride(), source.stride())
                        self.assertEqual(packed.storage_offset(), source.storage_offset())
                        self.assertEqual(packed.data_ptr(), source.data_ptr())
                        torch.testing.assert_close(packed, original[expert], rtol=0, atol=0)
                        # EPLB byte updates must remain visible to MegaMoe,
                        # and writing its view must update the canonical data.
                        source.view(torch.uint8).fill_(127)
                        self.assertTrue(torch.all(packed == 127))
                        packed.fill_(63)
                        self.assertTrue(torch.all(source.view(torch.uint8) == 63))
                self.assertEqual(weights.w1_scale[0].data_ptr(), eplb_views[2][0].data_ptr())
                self.assertEqual(weights.w2_scale[0].data_ptr(), eplb_views[3][0].data_ptr())
                with patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4._EXTRA_CTX") as context:
                    context.use_mega_moe = False
                    gmm_weights = self.scheme.get_fused_mc2_weights(layer)
                self.assertEqual(gmm_weights.w1[0].dtype, w13_dtype)
                self.assertEqual(gmm_weights.w1[0].data_ptr(), layer.w13_weight_list[0].data_ptr())
                self.scheme.process_weights_after_loading(layer)
                self.assertEqual(self.mock_nz_npu.npu_format_cast.call_count, 2 * self.num_experts)

    def test_mc2_getter_refreshes_each_expert_list_independently(self):
        self.scheme.use_expert_weight_list = True
        layer = torch.nn.Module()
        fields = {
            "w13_weight_list": "w1",
            "w13_weight_scale_list": "w1_scale",
            "w2_weight_scale_list": "w2_scale",
        }
        for field in (*fields, "w2_weight_list"):
            setattr(layer, field, [torch.zeros(8, dtype=torch.uint8)])
        with patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4._EXTRA_CTX") as context:
            context.use_mega_moe = True
            layer.w13_weight_list[0].data = torch.ones(8, dtype=torch.uint8)
            before = self.scheme.get_fused_mc2_weights(layer)
            self.assertEqual(before.w1[0].data_ptr(), layer.w13_weight_list[0].data_ptr())
            for field, name in fields.items():
                with self.subTest(field=field):
                    replacement = torch.full((8,), 7, dtype=torch.uint8)
                    setattr(layer, field, [replacement])
                    after = self.scheme.get_fused_mc2_weights(layer)
                    self.assertIs(after.w2, layer.w2_weight_list)
                    self.assertEqual(getattr(after, name)[0].data_ptr(), replacement.data_ptr())
                    for other in fields.values():
                        if other != name:
                            self.assertIs(getattr(after, other), getattr(before, other))
                    before = after

    def test_mc2_views_bypass_cache_during_compilation(self):
        layer = torch.nn.Module()
        layer.scales = [torch.zeros(8, dtype=torch.uint8)]

        def read():
            return self.scheme._megamoe_views(layer, "scales", torch.float8_e8m0fnu)

        cached = read()
        with patch("torch.compiler.is_compiling", return_value=True):
            compiled = read()
            self.assertIsNot(compiled, cached)
            self.assertIsNot(compiled[0], cached[0])
        self.assertIs(read(), cached)

    def test_mc2_views_follow_slot_replacement_and_inplace_updates(self):
        layer = torch.nn.Module()
        layer.scales = [torch.zeros(8, dtype=torch.uint8) for _ in range(2)]

        def read():
            return self.scheme._megamoe_views(layer, "scales", torch.float8_e8m0fnu)

        first = read()
        layer.scales[0].fill_(127)
        self.assertIs(first, read())
        self.assertTrue((first[0].view(torch.uint8) == 127).all())
        layer.scales[1] = torch.full_like(layer.scales[1], 9)
        second = read()
        self.assertIsNot(first, second)
        self.assertEqual(second[1].data_ptr(), layer.scales[1].data_ptr())
        layer.scales[0].data = torch.full_like(layer.scales[0], 3)
        self.assertEqual(read()[0].data_ptr(), layer.scales[0].data_ptr())

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", return_value=False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_records_original_shapes_and_marks_transformed(self, mock_npu, mock_use_cann_megamoe, mock_vllm):
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_moe_layer()
        self.scheme.process_weights_after_loading(layer)
        self.assertTrue(hasattr(layer, "_mxfp4_original_shapes"))
        self.assertEqual(layer._mxfp4_original_shapes["w13_weight"], (8, 256, 64))
        self.assertEqual(layer._mxfp4_original_shapes["w13_weight_scale"], (8, 256, 4))
        self.assertEqual(layer._mxfp4_original_shapes["w2_weight"], (8, 128, 128))
        self.assertEqual(layer._mxfp4_original_shapes["w2_weight_scale"], (8, 128, 8))
        self.assertTrue(layer._mxfp4_transformed)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", return_value=False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_process_is_idempotent(self, mock_npu, mock_use_cann_megamoe, mock_vllm):
        # The transform is not idempotent (a second transpose/reshape corrupts
        # it), so a repeated call must be a no-op. veRL calls process again
        # after load_weights(), which is exactly this path.
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_moe_layer()
        self.scheme.process_weights_after_loading(layer)
        shapes = {
            k: tuple(getattr(layer, k).shape)
            for k in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        }
        recorded = dict(layer._mxfp4_original_shapes)
        self.scheme.process_weights_after_loading(layer)
        for k, shape in shapes.items():
            self.assertEqual(tuple(getattr(layer, k).shape), shape)
        self.assertEqual(layer._mxfp4_original_shapes, recorded)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", return_value=False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_restore_after_process_returns_original_shape(self, mock_npu, mock_use_cann_megamoe, mock_vllm):
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_moe_layer()
        original_weight_shapes = tuple(layer.w13_weight.shape), tuple(layer.w2_weight.shape)
        original_scale_shapes = tuple(layer.w13_weight_scale.shape), tuple(layer.w2_weight_scale.shape)
        self.scheme.process_weights_after_loading(layer)
        # Sanity: process really did change the layout.
        self.assertNotEqual(tuple(layer.w13_weight.shape), original_weight_shapes[0])
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertEqual(tuple(layer.w13_weight.shape), original_weight_shapes[0])
        self.assertEqual(tuple(layer.w2_weight.shape), original_weight_shapes[1])
        self.assertEqual(tuple(layer.w13_weight_scale.shape), original_scale_shapes[0])
        self.assertEqual(tuple(layer.w2_weight_scale.shape), original_scale_shapes[1])
        self.assertEqual(layer.w13_weight.dtype, torch.uint8)
        self.assertFalse(layer._mxfp4_transformed)

    def test_restore_without_process_is_noop(self):
        layer = self._make_moe_layer()
        original_shape = tuple(layer.w13_weight.shape)
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertEqual(tuple(layer.w13_weight.shape), original_shape)
        self.assertFalse(hasattr(layer, "_mxfp4_transformed"))

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", return_value=False)
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    def test_refit_cycle_restore_then_process_round_trips(self, mock_npu, mock_use_cann_megamoe, mock_vllm):
        # restore -> load_weights -> process must land back in the inference
        # layout, and the recorded shapes must survive the cycle.
        mock_npu.npu_format_cast.side_effect = lambda x, *a, **kw: x
        layer = self._make_moe_layer()
        self.scheme.process_weights_after_loading(layer)
        inference_shapes = {
            k: tuple(getattr(layer, k).shape)
            for k in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        }
        self.scheme.restore_weights_for_rl_loading(layer)
        self.scheme.process_weights_after_loading(layer)
        for k, shape in inference_shapes.items():
            self.assertEqual(tuple(getattr(layer, k).shape), shape)
        self.assertTrue(layer._mxfp4_transformed)

    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.torch_npu")
    @patch("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4._EXTRA_CTX")
    def test_apply_full_params(self, mock_ctx, mock_npu):
        tokens = 4
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 64, 256), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 2, 256, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = nn.Parameter(
            torch.randint(0, 255, (8, 4, 128, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.swiglu_limit = 0.0
        layer.activation = "silu"
        layer.ascend_pertoken_scale = torch.randn(tokens)
        layer.apply_router_weight_on_input = True
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = None
        layer.swiglu_alpha = 1.0
        layer.swiglu_beta = 0.0
        x = torch.randn(tokens, self.hidden_size, dtype=torch.bfloat16)
        topk_weights = torch.randn(tokens, 2)
        topk_ids = torch.randint(0, self.num_experts, (tokens, 2))
        mock_comm = Mock()
        mock_comm.fused_experts.return_value = torch.randn(tokens, self.hidden_size)
        mock_ctx.moe_comm_method = mock_comm
        mock_ctx.moe_comm_type = Mock()
        self.scheme.apply(
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        mock_comm.fused_experts.assert_called_once()

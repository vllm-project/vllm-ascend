from unittest.mock import MagicMock, Mock, patch

import torch
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8StaticTensorSym

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import identity
from vllm_ascend.quantization.methods.w8a8.w8a8_static import AscendW8A8LinearMethod
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD


class TestAscendW8A8LinearMethod(TestBase):
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.get_current_vllm_config")
    def setUp(self, get_current_vllm_config):
        mock_vllm_config = Mock()
        mock_vllm_config.quant_config = Mock()
        mock_vllm_config.quant_config.get_name.return_value = ASCEND_QUANTIZATION_METHOD
        get_current_vllm_config.return_value = mock_vllm_config
        self.method = AscendW8A8LinearMethod()

    def test_get_weight(self):
        sizes = [(64, 128), (256, 512), (1024, 2048), (1, 1)]
        for input_size, output_size in sizes:
            weight = self.method.get_weight(input_size, output_size)
            self.assertEqual(weight["weight"].dtype, torch.int8)
            self.assertEqual(weight["weight"].shape, (output_size, input_size))
            self.assertEqual(len(weight), 1)

        weight = self.method.get_weight(256, 128, torch.float16)
        self.assertEqual(weight["weight"].dtype, torch.int8)

    def test_get_pertensor_param(self):
        dtypes = [torch.bfloat16, torch.float16, torch.float32]
        for dtype in dtypes:
            params = self.method.get_pertensor_param(dtype)
            self.assertEqual(params["input_scale"].dtype, dtype)
            self.assertEqual(params["input_offset"].dtype, torch.int8)
            self.assertEqual(params["input_scale"].shape, (1,))
            self.assertEqual(params["input_offset"].shape, (1,))

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.maybe_trans_nz", side_effect=identity)
    @patch("torch.ops.vllm.quantize")
    @patch("torch_npu.npu_quant_matmul")
    def test_symmetric_compressed_tensors_without_input_offset(self, mock_matmul, mock_quantize, _mock_trans_nz):
        self.method.quant_method = COMPRESSED_TENSORS_METHOD
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        was_fill_uninitialized = torch.utils.deterministic.fill_uninitialized_memory
        try:
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            for dtype in (torch.bfloat16, torch.float16):
                with self.subTest(dtype=dtype):
                    layer = torch.nn.Module()
                    params = {
                        **self.method.get_weight(128, 256, dtype),
                        **self.method.get_pertensor_param(dtype),
                        **self.method.get_perchannel_param(256, dtype),
                    }
                    for name, value in params.items():
                        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
                    # These are the only serialized quantization parameters
                    # for this symmetric static INT8 recipe.
                    layer.weight.data.fill_(1)
                    layer.weight_scale.data.fill_(0.125)
                    layer.input_scale.data.fill_(0.25)
                    layer.params_dtype = dtype
                    self.method.process_weights_after_loading(layer)

                    torch.testing.assert_close(layer.input_offset, torch.zeros(1, dtype=torch.int8))
                    torch.testing.assert_close(layer.aclnn_input_offset, torch.zeros(128, dtype=dtype))

                    mock_quantize.side_effect = lambda x, scale, reciprocal, offset: (
                        (x.float() * reciprocal.float() + offset.float()).round().clamp(-128, 127).to(torch.int8)
                    )
                    mock_matmul.side_effect = lambda x, weight, scale, *, bias, output_dtype: (
                        (x.float() @ weight.float()) * scale.float()
                    ).to(output_dtype)
                    x = torch.stack((torch.ones(128), torch.zeros(128))).to(dtype)
                    expected = torch.stack((torch.full((256,), 16.0), torch.zeros(256))).to(dtype)
                    torch.testing.assert_close(self.method.apply(layer, x), expected)
                    prepared = self.method.prepare_input_for_overlap(layer, x)
                    torch.testing.assert_close(self.method.apply(layer, prepared), expected)
                    self.assertIsNone(mock_matmul.call_args.kwargs["bias"])
        finally:
            torch.utils.deterministic.fill_uninitialized_memory = was_fill_uninitialized
            torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)

    def test_get_perchannel_param(self):
        for output_size, dtype in [(128, torch.bfloat16), (256, torch.float16)]:
            params = self.method.get_perchannel_param(output_size, dtype)
            self.assertEqual(params["quant_bias"].shape, (output_size,))
            self.assertEqual(params["quant_bias"].dtype, torch.int32)
            self.assertEqual(params["weight_scale"].shape, (output_size, 1))
            self.assertEqual(params["weight_scale"].dtype, dtype)
            self.assertEqual(params["weight_offset"].shape, (output_size, 1))
            self.assertEqual(params["weight_offset"].dtype, dtype)
            self.assertEqual(params["deq_scale"].shape, (output_size,))
            if dtype == torch.bfloat16:
                self.assertEqual(params["deq_scale"].dtype, torch.float32)
            elif dtype == torch.float16:
                self.assertEqual(params["deq_scale"].dtype, torch.int64)

    @patch("torch.ops.vllm.quantize")
    @patch("torch_npu.npu_quant_matmul")
    def test_apply_with_x_not_int8(self, mock_npu_quant_matmul, mock_quantize):
        layer = MagicMock()
        layer.aclnn_input_scale = 0.1
        layer.aclnn_input_offset = 0.2
        layer.weight = torch.randn(128, 256)
        layer.deq_scale = 0.3
        quant_bias = torch.zeros(256)
        layer.quant_bias = quant_bias

        x = torch.randn(32, 128)
        bias = torch.randn(256)
        mock_quantize.return_value = torch.randint(-128, 127, x.shape, dtype=torch.int8)

        expected_y_output = torch.randn(32, 256)
        mock_npu_quant_matmul.return_value = expected_y_output

        output = self.method.apply(layer, x, bias)

        self.assertTrue(torch.equal(output, expected_y_output))
        mock_quantize.assert_called_once()
        mock_npu_quant_matmul.assert_called_once()
        call_kwargs = mock_npu_quant_matmul.call_args.kwargs
        self.assertTrue(torch.equal(call_kwargs["bias"], quant_bias))

    @patch("torch.ops.vllm.quantize")
    @patch("torch_npu.npu_quant_matmul")
    def test_apply_with_x_is_int8(self, mock_npu_quant_matmul, mock_quantize):
        layer = MagicMock()
        layer.aclnn_input_scale = 0.1
        layer.aclnn_input_offset = 0.2
        layer.weight = torch.randn(128, 256)
        layer.deq_scale = 0.3

        x = torch.randint(-128, 127, (32, 128), dtype=torch.int8)
        bias = torch.randn(256)

        expected_y_output = torch.randn(32, 256)
        mock_npu_quant_matmul.return_value = expected_y_output

        self.method.quant_method = COMPRESSED_TENSORS_METHOD
        output = self.method.apply(layer, x, bias)
        self.assertTrue(torch.equal(output, expected_y_output))
        mock_quantize.assert_not_called()
        mock_npu_quant_matmul.assert_called_once()
        call_kwargs = mock_npu_quant_matmul.call_args.kwargs
        self.assertTrue(torch.equal(call_kwargs["bias"], bias))

    @patch("vllm_ascend.utils.get_ascend_config")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_nz1(self, mock_npu_format_cast, mock_get_config):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 1
        mock_get_config.return_value = mock_config
        layer = MagicMock()

        layer.weight.data = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
        layer.input_scale.data = torch.tensor([0.1])
        layer.input_offset.data = torch.tensor([0])
        layer.weight_scale.data = torch.randn(128, 1)
        layer.weight_offset.data = torch.randn(128, 1)
        layer.deq_scale.data = torch.full((128,), 0.025)

        mock_npu_format_cast.side_effect = identity
        self.method.process_weights_after_loading(layer)

        expected_offset = torch.tensor([0]).repeat(256).to(torch.int8)
        self.assertTrue(torch.equal(layer.aclnn_input_offset.data, expected_offset))
        self.assertFalse(layer.aclnn_input_offset.requires_grad)

        self.assertEqual(layer.weight.data.shape, (256, 128))
        self.assertEqual(layer.weight_scale.data.shape, (128,))
        torch.testing.assert_close(layer.weight_scale.data, torch.full((128,), 0.25))
        self.assertEqual(layer.weight_offset.data.shape, (128,))
        mock_npu_format_cast.assert_called_once()

    @patch("vllm_ascend.utils.get_ascend_config")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_nz2_and_compressed_tensors(self, mock_npu_format_cast, mock_get_config):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 2
        mock_get_config.return_value = mock_config
        layer = MagicMock()

        layer.weight.data = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
        layer.input_scale.data = torch.tensor([0.1])
        layer.input_offset.data = torch.tensor([0])
        layer.weight_scale.data = torch.randn(128, 1)
        layer.weight_offset.data = torch.randn(128, 1)

        mock_npu_format_cast.side_effect = identity
        self.method.quant_method = COMPRESSED_TENSORS_METHOD
        self.method.process_weights_after_loading(layer)

        expected_offset = torch.tensor([0]).repeat(256).to(torch.int8)
        self.assertTrue(torch.equal(layer.aclnn_input_offset.data, expected_offset))
        self.assertFalse(layer.aclnn_input_offset.requires_grad)

        self.assertEqual(layer.weight.data.shape, (256, 128))
        self.assertEqual(layer.weight_scale.data.shape, (128,))
        self.assertEqual(layer.weight_offset.data.shape, (128,))
        mock_npu_format_cast.assert_called_once()

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.maybe_trans_nz", side_effect=identity)
    def test_recover_modelslim_weight_scale_without_checkpoint_tensor(self, _mock_trans_nz):
        # Static ModelSlim checkpoints can omit weight_scale. MLAPO needs
        # the per-channel weight scale, not an uninitialized parameter.
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                layer = torch.nn.Module()
                layer.weight = torch.nn.Parameter(torch.ones(3, 4, dtype=torch.int8), requires_grad=False)
                layer.input_scale = torch.nn.Parameter(torch.tensor([0.125], dtype=dtype), requires_grad=False)
                layer.input_offset = torch.nn.Parameter(torch.tensor([7], dtype=torch.int8), requires_grad=False)
                expected = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
                deq_scale = expected * layer.input_scale.float()
                if dtype == torch.float16:
                    deq_scale = deq_scale.view(torch.int32).to(torch.int64)
                layer.deq_scale = torch.nn.Parameter(deq_scale, requires_grad=False)
                layer.weight_scale = torch.nn.Parameter(
                    torch.full((3, 1), float("nan"), dtype=dtype), requires_grad=False
                )
                layer.weight_offset = torch.nn.Parameter(torch.zeros(3, 1, dtype=dtype), requires_grad=False)
                original_deq_scale = layer.deq_scale.clone()

                self.method.process_weights_after_loading(layer)

                self.assertTrue(torch.isfinite(layer.weight_scale).all())
                torch.testing.assert_close(layer.weight_scale, expected)
                torch.testing.assert_close(layer.deq_scale, original_deq_scale)
                torch.testing.assert_close(layer.input_offset, torch.tensor([7], dtype=torch.int8))
                torch.testing.assert_close(layer.aclnn_input_offset, torch.full((4,), 7, dtype=dtype))
                self.assertEqual(layer.weight.shape, (4, 3))
                self.assertFalse(layer.weight_scale.requires_grad)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.maybe_trans_nz", side_effect=identity)
    def test_process_weights_preserves_deq_scale_and_derived_storage_on_reload(self, _mock_trans_nz):
        self.method.quant_method = COMPRESSED_TENSORS_METHOD
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.ones(3, 4, dtype=torch.int8), requires_grad=False)
        layer.input_scale = torch.nn.Parameter(torch.tensor([0.25], dtype=torch.float32), requires_grad=False)
        layer.input_offset = torch.nn.Parameter(torch.tensor([2], dtype=torch.int8), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(torch.full((3, 1), 2.0, dtype=torch.float32), requires_grad=False)
        layer.weight_offset = torch.nn.Parameter(torch.zeros(3, 1, dtype=torch.float32), requires_grad=False)
        layer.deq_scale = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32), requires_grad=False)

        loader = object()
        layer.deq_scale.weight_loader = loader
        orig_deq_scale = layer.deq_scale
        orig_deq_ptr = orig_deq_scale.data_ptr()

        self.method.process_weights_after_loading(layer)

        self.assertIs(layer.deq_scale, orig_deq_scale)
        self.assertIs(layer.deq_scale.weight_loader, loader)
        self.assertEqual(layer.deq_scale.data_ptr(), orig_deq_ptr)
        self.assertIsInstance(layer.aclnn_input_scale, torch.nn.Parameter)
        self.assertNotIsInstance(layer.aclnn_input_scale_reciprocal, torch.nn.Parameter)
        self.assertNotIsInstance(layer.aclnn_input_offset, torch.nn.Parameter)
        named_params = dict(layer.named_parameters())
        self.assertIn("aclnn_input_scale", named_params)
        self.assertNotIn("aclnn_input_scale_reciprocal", named_params)
        self.assertNotIn("aclnn_input_offset", named_params)

        orig_scale_param = layer.aclnn_input_scale
        orig_scale_ptr = orig_scale_param.data_ptr()
        orig_recip_ptr = layer.aclnn_input_scale_reciprocal.data_ptr()
        orig_offset_ptr = layer.aclnn_input_offset.data_ptr()

        layer.weight.data = torch.ones(3, 4, dtype=torch.int8)
        layer.input_scale.data.fill_(0.5)
        layer.input_offset.data.fill_(5)
        layer.weight_scale.data = torch.full((3, 1), 4.0, dtype=torch.float32)
        layer.weight_offset.data = torch.zeros(3, 1, dtype=torch.float32)
        self.method.process_weights_after_loading(layer)

        self.assertIs(layer.deq_scale, orig_deq_scale)
        self.assertEqual(layer.deq_scale.data_ptr(), orig_deq_ptr)
        torch.testing.assert_close(layer.deq_scale.data, torch.full((3,), 2.0, dtype=torch.float32))
        self.assertIs(layer.aclnn_input_scale, orig_scale_param)
        self.assertEqual(layer.aclnn_input_scale.data_ptr(), orig_scale_ptr)
        self.assertEqual(layer.aclnn_input_scale_reciprocal.data_ptr(), orig_recip_ptr)
        self.assertEqual(layer.aclnn_input_offset.data_ptr(), orig_offset_ptr)
        torch.testing.assert_close(layer.aclnn_input_scale.data, torch.full((4,), 0.5, dtype=torch.float32))
        torch.testing.assert_close(layer.aclnn_input_scale_reciprocal, torch.full((4,), 2.0, dtype=torch.float32))
        torch.testing.assert_close(layer.aclnn_input_offset, torch.full((4,), 5.0, dtype=torch.float32))

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.maybe_trans_nz", side_effect=identity)
    def test_static_key_implies_fused_scale_attrs(self, _mock_trans_nz):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.ones(3, 4, dtype=torch.int8), requires_grad=False)
        layer.input_scale = torch.nn.Parameter(torch.tensor([0.125]), requires_grad=False)
        layer.input_offset = torch.nn.Parameter(torch.tensor([7], dtype=torch.int8), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(torch.ones(3, 1), requires_grad=False)
        layer.weight_offset = torch.nn.Parameter(torch.ones(3, 1), requires_grad=False)
        layer.deq_scale = torch.nn.Parameter(torch.ones(3), requires_grad=False)

        self.method.process_weights_after_loading(layer)

        self.assertIs(self.method.input_quant_key(), kInt8StaticTensorSym)
        self.assertIsNotNone(getattr(layer, "aclnn_input_scale", None))
        self.assertIsNotNone(getattr(layer, "aclnn_input_offset", None))

from unittest.mock import MagicMock, Mock, call, patch

import torch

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

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.maybe_trans_nz", side_effect=identity)
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.get_ascend_config")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.HAS_TRITON", True)
    def test_projection_quantizer_selection_and_overlap(self, get_config, trans_nz):
        for prefix, o_proj, indexer, use_triton in (
            ("attn.o_proj", True, False, True),
            ("attn.indexer.wq_b", False, True, True),
            ("attn.o_proj", False, True, False),
            ("attn.indexer.wq_b", True, False, False),
            ("attn.q_proj", True, True, False),
        ):
            with self.subTest(prefix=prefix, o_proj=o_proj, indexer=indexer):
                get_config.return_value = Mock(enable_oproj_triton_quant=o_proj, enable_indexer_q_triton_quant=indexer)
                with patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.get_current_vllm_config"):
                    method = AscendW8A8LinearMethod()
                layer = torch.nn.Module()
                layer.prefix = prefix
                layer.weight = torch.nn.Parameter(torch.ones(4, 8, dtype=torch.int8), requires_grad=False)
                layer.input_scale = torch.ones(1)
                layer.input_offset = torch.zeros(1, dtype=torch.int8)
                layer.weight_scale = torch.ones(4, 1)
                layer.weight_offset = torch.zeros(4, 1)
                layer.deq_scale = torch.ones(4)
                layer.quant_bias = None
                layer.params_dtype = torch.float32
                with patch("vllm_ascend.ops.triton.static_quantize.register_static_quantize_warmup") as register_warmup:
                    method.process_weights_after_loading(layer)
                if use_triton:
                    register_warmup.assert_called_once_with(dtype=torch.float32, width=8)
                else:
                    register_warmup.assert_not_called()
                # Weight switching can replace these tensors after initialization.
                layer.aclnn_input_scale_reciprocal = torch.full((8,), 2.0)
                x = torch.ones(3, 8)
                quantized = torch.ones_like(x, dtype=torch.int8)
                with (
                    patch("torch.ops.vllm.quantize", return_value=quantized) as native,
                    patch("torch.ops.vllm.ascend_triton_projection_quantize", return_value=quantized) as triton_quant,
                    patch("torch_npu.npu_quant_matmul") as matmul,
                ):
                    method.apply(layer, x)
                    prepared = method.prepare_input_for_overlap(layer, x)
                    self.assertIs(prepared.quantized, quantized)
                    method.apply(layer, prepared)
                    method.apply(layer, quantized)
                    chosen, other = (triton_quant, native) if use_triton else (native, triton_quant)
                    self.assertEqual(chosen.call_count, 2)
                    self.assertIs(chosen.call_args.args[-2], layer.aclnn_input_scale_reciprocal)
                    other.assert_not_called()
                    self.assertEqual(matmul.call_count, 3)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.maybe_trans_nz", side_effect=identity)
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.get_ascend_config")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.HAS_TRITON", True)
    def test_pcp_weight_sharding_registers_local_and_full_warmup_widths(self, get_config, trans_nz):
        from vllm_ascend.weight_switch.linear import WeightLoadPartition, WeightSwitchConfig

        get_config.return_value = Mock(enable_oproj_triton_quant=True, enable_indexer_q_triton_quant=False)
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_static.get_current_vllm_config"):
            method = AscendW8A8LinearMethod()
        layer = torch.nn.Module()
        layer.prefix = "model.layers.0.self_attn.o_proj"
        layer.input_size_per_partition = 16
        weight = torch.nn.Parameter(torch.ones(4, 16, dtype=torch.int8), requires_grad=False)
        weight.input_dim = 1
        weight.weight_loader = Mock()
        layer.weight = weight
        layer.input_scale = torch.ones(1, dtype=torch.bfloat16)
        layer.input_offset = torch.zeros(1, dtype=torch.int8)
        layer.weight_scale = torch.ones(4, 1, dtype=torch.bfloat16)
        layer.weight_offset = torch.zeros(4, 1, dtype=torch.bfloat16)
        layer.deq_scale = torch.ones(4, dtype=torch.float32)
        layer.quant_bias = None
        layer.params_dtype = torch.bfloat16

        method.prepare_layer_for_parallel_weight_load(
            layer,
            WeightSwitchConfig(group=Mock(), world_size=2, rank=0, shard_axis="input"),
            WeightLoadPartition(world_size=2, rank=0),
        )
        with patch("vllm_ascend.ops.triton.static_quantize.register_static_quantize_warmup") as register_warmup:
            method.process_weights_after_loading(layer)
        self.assertEqual(
            register_warmup.call_args_list,
            [call(dtype=torch.bfloat16, width=8), call(dtype=torch.bfloat16, width=16)],
        )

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
        self.assertTrue(isinstance(layer.deq_scale, MagicMock))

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
        self.assertFalse(isinstance(layer.deq_scale, MagicMock))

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
                self.assertEqual(layer.weight.shape, (4, 3))
                self.assertFalse(layer.weight_scale.requires_grad)

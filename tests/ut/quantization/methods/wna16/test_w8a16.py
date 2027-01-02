from unittest.mock import MagicMock, patch

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import identity
from vllm_ascend.quantization.methods.wna16.w8a16 import (
    AscendW8A16LinearMethod,
    _packed_weight_shape_is_compatible,
)


class TestAscendW8A16LinearMethod(TestBase):
    def setUp(self):
        self.method = AscendW8A16LinearMethod()

    def test_get_weight(self):
        sizes = [(64, 128), (256, 512), (1024, 2048), (1, 1)]
        for input_size, output_size in sizes:
            weight = self.method.get_weight(input_size, output_size)
            self.assertEqual(weight["weight"].dtype, torch.int8)
            self.assertEqual(weight["weight"].shape, (output_size, input_size))
            self.assertEqual(len(weight), 1)

        weight = self.method.get_weight(256, 128, torch.float16)
        self.assertEqual(weight["weight"].dtype, torch.int8)

    def test_get_weight_packed(self):
        self.method.quant_format = "pack-quantized"

        weight = self.method.get_weight(256, 128)

        self.assertEqual(weight["weight_packed"].dtype, torch.int32)
        self.assertEqual(weight["weight_packed"].shape, (128, 64))
        self.assertEqual(weight["weight_shape"].dtype, torch.int64)
        self.assertEqual(weight["weight_shape"].shape, (2,))
        self.assertEqual(weight["_packed_dim"], 1)
        self.assertEqual(weight["_packed_factor"], 4)
        self.assertEqual(weight["_packed_param_names"], ("weight_packed",))
        self.assertEqual(weight["_parameter_attrs"], {"weight_shape": {}})

    def test_get_per_channel_param(self):
        for output_size, dtype in [(128, torch.bfloat16), (256, torch.float16)]:
            per_channel_params = self.method.get_perchannel_param(output_size, dtype)
            self.assertEqual(per_channel_params["weight_scale"].dtype, dtype)
            self.assertEqual(per_channel_params["weight_scale"].shape, (output_size, 1))
            self.assertEqual(per_channel_params["weight_offset"].dtype, dtype)
            self.assertEqual(per_channel_params["weight_offset"].shape, (output_size, 1))
            self.assertEqual(len(per_channel_params), 2)

    @patch("torch_npu.npu_weight_quant_batchmatmul")
    def test_apply_with_x_is_int8(self, mock_npu_weight_quant_batchmatmul):
        layer = MagicMock()
        layer.weight.data = torch.randn(128, 256)
        layer.weight_scale.data = torch.randn(128, 1)
        layer.weight_offset.data = torch.randn(128, 1)

        x = torch.randn(32, 128)
        bias = torch.randn(256)

        expected_y_output = torch.randn(32, 256)
        mock_npu_weight_quant_batchmatmul.return_value = expected_y_output

        output = self.method.apply(layer, x, bias)
        self.assertTrue(torch.equal(output, expected_y_output))
        mock_npu_weight_quant_batchmatmul.assert_called_once()

    @patch("vllm_ascend.utils.get_ascend_config")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_nz1(self, mock_npu_format_cast, mock_get_config):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 1
        mock_get_config.return_value = mock_config
        layer = MagicMock()

        layer.weight.data = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
        layer.weight_scale.data = torch.randn(128, 1)
        layer.weight_offset.data = torch.randn(128, 1)

        mock_npu_format_cast.side_effect = identity
        self.method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.data.shape, (256, 128))
        self.assertEqual(layer.weight_scale.data.shape, (128,))
        self.assertEqual(layer.weight_offset.data.shape, (128,))
        mock_npu_format_cast.assert_called_once()

    @patch("vllm_ascend.utils.get_ascend_config")
    @patch("torch_npu.npu_format_cast")
    def test_process_packed_weights_after_loading(self, mock_npu_format_cast, mock_get_config):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 1
        mock_get_config.return_value = mock_config
        mock_npu_format_cast.side_effect = identity

        unpacked_weight = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
        layer = torch.nn.Module()
        layer.weight_packed = torch.nn.Parameter(
            pack_to_int32(unpacked_weight, 8),
            requires_grad=False,
        )
        layer.weight_shape = torch.nn.Parameter(
            torch.tensor((unpacked_weight.shape[0], unpacked_weight.shape[1])),
            requires_grad=False,
        )
        layer.weight_scale = torch.nn.Parameter(torch.randn(128, 1), requires_grad=False)
        layer.weight_offset = torch.nn.Parameter(torch.zeros(128, 1), requires_grad=False)

        self.method.process_weights_after_loading(layer)

        self.assertTrue(torch.equal(layer.weight_packed.data, unpacked_weight.T))
        self.assertEqual(layer.weight_scale.data.shape, (128,))
        self.assertEqual(layer.weight_offset.data.shape, (128,))

    @patch("vllm_ascend.utils.get_ascend_config")
    @patch("torch_npu.npu_format_cast")
    def test_process_stacked_packed_weights_after_loading(self, mock_npu_format_cast, mock_get_config):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 1
        mock_get_config.return_value = mock_config
        mock_npu_format_cast.side_effect = identity

        # gate_proj and up_proj each report [128, 128]; the fused gate_up_proj
        # unpacks to [256, 128] while weight_shape keeps one source shape.
        unpacked_weight = torch.randint(-128, 127, (256, 128), dtype=torch.int8)
        layer = torch.nn.Module()
        layer.output_size_per_partition = 256
        layer.input_size_per_partition = 128
        layer.weight_packed = torch.nn.Parameter(
            pack_to_int32(unpacked_weight, 8),
            requires_grad=False,
        )
        layer.weight_shape = torch.nn.Parameter(torch.tensor((128, 128)), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(torch.randn(256, 1), requires_grad=False)
        layer.weight_offset = torch.nn.Parameter(torch.zeros(256, 1), requires_grad=False)

        self.method.process_weights_after_loading(layer)

        self.assertTrue(torch.equal(layer.weight_packed.data, unpacked_weight.T))
        self.assertEqual(layer.weight_scale.data.shape, (256,))
        self.assertEqual(layer.weight_offset.data.shape, (256,))

    @patch("vllm_ascend.utils.get_ascend_config")
    @patch("torch_npu.npu_format_cast")
    def test_process_packed_weights_rejects_mismatched_source_shape(self, mock_npu_format_cast, mock_get_config):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 1
        mock_get_config.return_value = mock_config
        mock_npu_format_cast.side_effect = identity

        unpacked_weight = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
        layer = torch.nn.Module()
        layer.output_size = 256
        layer.input_size = 256
        layer.output_size_per_partition = 128
        layer.input_size_per_partition = 256
        layer.output_partition_sizes = [128]
        layer.weight_packed = torch.nn.Parameter(
            pack_to_int32(unpacked_weight, 8),
            requires_grad=False,
        )
        layer.weight_shape = torch.nn.Parameter(torch.tensor((96, 256)), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(torch.randn(128, 1), requires_grad=False)
        layer.weight_offset = torch.nn.Parameter(torch.zeros(128, 1), requires_grad=False)

        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.method.process_weights_after_loading(layer)

    def test_packed_weight_shape_accepts_stacked_and_tensor_parallel_partitions(self):
        stacked_layer = torch.nn.Module()
        stacked_layer.output_size = 256
        stacked_layer.input_size = 128
        stacked_layer.output_size_per_partition = 256
        stacked_layer.input_size_per_partition = 128
        stacked_layer.output_partition_sizes = [128, 128]
        stacked_layer.output_sizes = [128, 128]
        stacked_layer.shard_ids = (0, 1)
        self.assertTrue(_packed_weight_shape_is_compatible(stacked_layer, (256, 128), (128, 128)))
        self.assertTrue(_packed_weight_shape_is_compatible(stacked_layer, (256, 128), (256, 128)))
        self.assertFalse(_packed_weight_shape_is_compatible(stacked_layer, (256, 128), (192, 128)))

        row_parallel_layer = torch.nn.Module()
        row_parallel_layer.output_size = 128
        row_parallel_layer.input_size = 128
        row_parallel_layer.output_size_per_partition = 128
        row_parallel_layer.input_size_per_partition = 64
        row_parallel_layer.output_partition_sizes = [128]
        self.assertTrue(_packed_weight_shape_is_compatible(row_parallel_layer, (128, 64), (128, 128)))
        self.assertFalse(_packed_weight_shape_is_compatible(row_parallel_layer, (128, 64), (128, 96)))

        column_parallel_layer = torch.nn.Module()
        column_parallel_layer.output_size = 128
        column_parallel_layer.input_size = 128
        column_parallel_layer.output_size_per_partition = 64
        column_parallel_layer.input_size_per_partition = 128
        column_parallel_layer.output_partition_sizes = [64]
        self.assertTrue(_packed_weight_shape_is_compatible(column_parallel_layer, (64, 128), (128, 128)))
        self.assertFalse(_packed_weight_shape_is_compatible(column_parallel_layer, (64, 128), (96, 128)))

    def test_packed_weight_shape_accepts_qkv_replicated_checkpoint_shards(self):
        layer = torch.nn.Module()
        layer.output_size = 5120
        layer.input_size = 4096
        layer.output_size_per_partition = 1280
        layer.input_size_per_partition = 4096
        layer.output_partition_sizes = [1024, 128, 128]
        layer.output_sizes = [4096, 512, 512]
        layer.shard_ids = ("q", "k", "v")
        layer.total_num_heads = 32
        layer.total_num_kv_heads = 2
        layer.head_size = 128
        layer.v_head_size = 128
        layer.num_kv_head_replicas = 2

        self.assertTrue(_packed_weight_shape_is_compatible(layer, (1280, 4096), (4096, 4096)))
        self.assertTrue(_packed_weight_shape_is_compatible(layer, (1280, 4096), (256, 4096)))
        self.assertTrue(_packed_weight_shape_is_compatible(layer, (1280, 4096), (4608, 4096)))
        self.assertFalse(_packed_weight_shape_is_compatible(layer, (1280, 4096), (512, 4096)))

    def test_packed_weight_shape_rejects_unrelated_partition(self):
        layer = torch.nn.Module()
        layer.output_size_per_partition = 128
        layer.input_size_per_partition = 128
        self.assertFalse(_packed_weight_shape_is_compatible(layer, (96, 128), (128, 128)))

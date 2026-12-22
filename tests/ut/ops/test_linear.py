import unittest
from contextlib import contextmanager
from itertools import product
from types import SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import MagicMock, patch

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.model_loader.utils import process_weights_after_loading

from tests.ut.base import TestBase
from vllm_ascend import ascend_config
from vllm_ascend.distributed import parallel_state
from vllm_ascend.ops import linear, linear_op
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
from vllm_ascend.ops.head_parallel import HeadParallelMergedColumnLinear
from vllm_ascend.ops.linear import (
    AscendDCPGroupColumnParallelLinear,
    AscendMergedColumnParallelLinear,
    AscendQKVParallelLinear,
    AscendReplicatedLinear,
    AscendRowParallelLinear,
    AscendUnquantizedLinearMethod,
)
from vllm_ascend.ops.linear_op import DCPGroupColumnParallelOp
from vllm_ascend.ops.o_proj_allreduce import OProjContext, W8A8OProjAllReduceOp, _o_proj_dispatch
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_static import AscendW8A8LinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


class BaseLinearTest(unittest.TestCase):
    def setUp(self):
        # Several tests in this file replace the process-global AscendConfig
        # with a MagicMock; snapshot it so tearDown restores the worker state
        # for later tests in the same xdist worker.
        self._previous_ascend_config = ascend_config._ASCEND_CONFIG
        self.mock_group = mock.MagicMock()
        self.mock_group.world_size = 2
        self.mock_group.rank_in_group = 0

        self.original_groups = (parallel_state._MLP_TP, parallel_state._OTP)
        parallel_state._MLP_TP = self.mock_group
        parallel_state._OTP = self.mock_group

        self.mock_ascend_config = MagicMock()
        self.mock_ascend_config.finegrained_tp_config.oproj_tensor_parallel_size = 2
        self.mock_ascend_config.finegrained_tp_config.mlp_tensor_parallel_size = 2
        self.mock_ascend_config.finegrained_tp_config.shared_expert_tensor_parallel_size = 1

        self.patches = [
            patch("vllm_ascend.ascend_config.get_ascend_config", return_value=self.mock_ascend_config),
            patch("vllm_ascend.distributed.parallel_state.get_otp_group", return_value=self.mock_group),
            patch("vllm_ascend.distributed.parallel_state.get_mlp_tp_group", return_value=self.mock_group),
            patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=self.mock_group),
            patch(
                "vllm.distributed.parallel_state.get_tp_group",
                return_value=self.mock_group,
            ),
            patch("vllm_ascend.utils.mlp_tp_enable", return_value=True),
            patch("vllm_ascend.utils.oproj_tp_enable", return_value=True),
        ]

        for p in self.patches:
            p.start()

    def tearDown(self):
        ascend_config._ASCEND_CONFIG = self._previous_ascend_config
        for p in self.patches:
            p.stop()
        parallel_state._MLP_TP, parallel_state._OTP = self.original_groups


class TestAscendUnquantizedLinearMethod(TestBase):
    def setUp(self):
        self.method = AscendUnquantizedLinearMethod()
        self.layer = mock.MagicMock()
        mock_dtype = mock.PropertyMock(return_value=torch.float16)
        type(self.layer.weight.data).dtype = mock_dtype
        mock_is_meta = mock.PropertyMock(return_value=False)
        type(self.layer.weight.data).is_meta = mock_is_meta

        # maybe_trans_nz reads ndim/shape to screen out k=1/n=1 weights, so the
        # mock must expose a realistic 2D (non-singleton) shape, not a MagicMock.
        type(self.layer.weight.data).ndim = mock.PropertyMock(return_value=2)
        type(self.layer.weight.data).shape = mock.PropertyMock(return_value=torch.Size([64, 32]))
        self.layer.precast_fp32_weight = False
        self.layer.skip_weight_nz_conversion = False

    @patch("vllm_ascend.utils.get_ascend_config")
    @mock.patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_nz_modes(self, mock_format_cast, mock_get_config):
        # Only weight_nz_mode 2 converts the weight; 0 and 1 leave it alone.
        for nz_mode, expect_cast in ((0, False), (1, False), (2, True)):
            with self.subTest(weight_nz_mode=nz_mode):
                mock_config = MagicMock()
                mock_config.weight_nz_mode = nz_mode
                mock_get_config.return_value = mock_config
                self.method.process_weights_after_loading(self.layer)
                if expect_cast:
                    mock_format_cast.assert_called_once()
                else:
                    mock_format_cast.assert_not_called()
                mock_format_cast.reset_mock()

    @patch("vllm_ascend.utils.get_ascend_config")
    @mock.patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_skips_nz_for_marked_layer(self, mock_format_cast, mock_get_config):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 2
        mock_get_config.return_value = mock_config
        self.layer.skip_weight_nz_conversion = True
        self.layer.precast_fp32_weight = True
        # Real tensor so precast can materialize weight_fp32 alongside the NZ skip.
        weight = torch.randn(8, 4, dtype=torch.float16)
        self.layer.weight.data = weight
        self.layer.prefix = "model.layers.0.mlp.gate"

        self.method.process_weights_after_loading(self.layer)

        mock_format_cast.assert_not_called()
        self.assertEqual(self.layer.weight_fp32.dtype, torch.float32)
        torch.testing.assert_close(self.layer.weight_fp32, weight.to(torch.float32))

    @patch("vllm_ascend.utils.get_ascend_config")
    @mock.patch("vllm_ascend.ops.linear.maybe_trans_nz", side_effect=lambda x: x)
    @mock.patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_precasts_fp32_weight(
        self, mock_format_cast, mock_maybe_trans_nz, mock_get_config
    ):
        mock_config = MagicMock()
        mock_config.weight_nz_mode = 0
        mock_get_config.return_value = mock_config

        weight = torch.randn(8, 4, dtype=torch.float16)
        layer = mock.MagicMock()
        layer.weight.data = weight
        layer.prefix = "model.layers.0.mlp.gate"
        layer.precast_fp32_weight = True
        layer.skip_weight_nz_conversion = True

        self.method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight_fp32.dtype, torch.float32)
        torch.testing.assert_close(layer.weight_fp32, weight.to(torch.float32))
        mock_format_cast.assert_not_called()


class TestShouldReshapeWoATo3d(unittest.TestCase):
    """Tests for _should_reshape_wo_a_to_3d — DSV4 wo_a 3D layout decision."""

    @staticmethod
    def _profile_supporting(mx_quant_fusion: bool):
        profile = MagicMock()
        profile.supports.return_value = mx_quant_fusion
        return profile

    def _reshape_decision(self, prefix, dtype, mx_quant_fusion):
        with patch(
            "vllm_ascend.ops.linear.get_current_hardware_profile",
            return_value=self._profile_supporting(mx_quant_fusion),
        ):
            from vllm_ascend.ops.linear import _should_reshape_wo_a_to_3d

            return _should_reshape_wo_a_to_3d(prefix, dtype)

    def test_bf16_wo_a_reshapes_on_a5(self):
        """Regression: ModelSlim keeps unquantized bf16 wo_a while the model
        carries a global quant config; it still needs the 3D reshape in
        weight_loader (previously gated on quant_config is None)."""
        self.assertTrue(self._reshape_decision("model.layers.0.self_attn.wo_a", torch.bfloat16, mx_quant_fusion=True))

    def test_bf16_wo_a_reshapes_without_mx_quant_fusion(self):
        self.assertTrue(self._reshape_decision("model.layers.0.self_attn.wo_a", torch.bfloat16, mx_quant_fusion=False))

    def test_quantized_wo_a_not_reshaped_by_weight_loader(self):
        """fp8 wo_a is left to the quantization path (process_weights_after_loading)."""
        self.assertFalse(
            self._reshape_decision("model.layers.0.self_attn.wo_a", torch.float8_e4m3fn, mx_quant_fusion=True)
        )

    def test_non_wo_a_layer_not_reshaped(self):
        self.assertFalse(
            self._reshape_decision("model.layers.0.self_attn.o_proj", torch.bfloat16, mx_quant_fusion=True)
        )

    def test_nz_conversion_receives_final_grouped_layout(self):
        """Both checkpoint and dummy weights reach NZ conversion after reshape."""
        from vllm_ascend.device.hardware_profile import WeightLayoutPolicy

        original = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64).to(torch.bfloat16)
        expected = original.view(2, 16, 64).transpose(2, 1).contiguous()
        profile = SimpleNamespace(
            supports=lambda capability: False, weight_layout_policy=WeightLayoutPolicy.CONFIGURABLE
        )
        for weight, mode in ((original, 2), (expected, 2), (original, 1)):
            with self.subTest(shape=tuple(weight.shape), mode=mode):
                layer = SimpleNamespace(
                    prefix="model.layers.0.self_attn.wo_a",
                    weight=torch.nn.Parameter(weight.clone(), requires_grad=False),
                    n_local_groups=2,
                    o_lora_rank=16,
                )

                checkpoint = layer.weight.detach()

                def convert(final_weight, fmt, checkpoint=checkpoint):
                    if checkpoint.ndim == 2:
                        # NZ packing uses the storage's base shape, not a 3D view of the checkpoint.
                        self.assertNotEqual(final_weight.data_ptr(), checkpoint.data_ptr())
                    self.assertEqual(tuple(final_weight.shape), (2, 64, 16))
                    self.assertTrue(final_weight.is_contiguous())
                    torch.testing.assert_close(final_weight, expected)
                    return final_weight.clone()

                with (
                    patch.object(linear, "get_current_hardware_profile", return_value=profile),
                    patch("vllm_ascend.utils.get_current_hardware_profile", return_value=profile),
                    patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=mode)),
                    patch("torch_npu.npu_format_cast", side_effect=convert) as cast,
                ):
                    AscendUnquantizedLinearMethod().process_weights_after_loading(layer)
                if mode == 2:
                    cast.assert_called_once()
                else:
                    cast.assert_not_called()
                    self.assertEqual(layer.weight.data_ptr(), checkpoint.data_ptr())
                torch.testing.assert_close(layer.weight, expected)


class TestAscendRowParallelLinear(BaseLinearTest):
    @torch.inference_mode()
    def test_try_forward_into(self):
        with patch("vllm_ascend.ops.linear.get_parallel_op", return_value=(None, 0, 1)):
            layer = AscendRowParallelLinear(input_size=4, output_size=8, bias=False, params_dtype=torch.bfloat16)

        device = SimpleNamespace(type="npu")
        x = MagicMock(spec=torch.Tensor, device=device, dtype=torch.bfloat16, ndim=2, shape=(2, 4))
        out = MagicMock(spec=torch.Tensor, device=device, dtype=torch.bfloat16, ndim=2, shape=(2, 8))
        weight = MagicMock(spec=torch.Tensor, device=device, dtype=torch.bfloat16, ndim=2, shape=(8, 4))
        for tensor in (x, out, weight):
            tensor.is_contiguous.return_value = True
        with (
            patch.object(layer, "_parameters", {"weight": weight, "bias": None}),
            patch.object(linear, "is_internal_npu_format", return_value=False),
            patch.object(torch, "is_autocast_enabled", return_value=False),
            patch.object(torch, "matmul") as matmul,
        ):
            self.assertTrue(layer.try_forward_into(x, out))
            matmul.assert_called_once_with(x, weight.t.return_value, out=out)
            matmul.reset_mock()

            with layer.register_forward_hook(MagicMock()):
                self.assertFalse(layer.try_forward_into(x, out))
            with patch.dict(layer._parameters, bias=torch.nn.Parameter(torch.zeros(8))):
                self.assertFalse(layer.try_forward_into(x, out))
            with patch.object(layer, "reduce_results", True), patch.object(layer, "tp_size", 2):
                self.assertFalse(layer.try_forward_into(x, out))
            out.shape = (2, 7)
            self.assertFalse(layer.try_forward_into(x, out))
            matmul.assert_not_called()

    @patch("vllm_ascend.ops.linear.get_current_vllm_config", return_value=MagicMock())
    @patch(
        "vllm_ascend.ops.linear.AscendUnquantizedLinearMethod.apply",
        new=lambda self, layer, x, bias=None: torch.nn.functional.linear(x, layer.weight, bias),
    )
    def test_prefix_routes_row_parallel_into_its_tp_group(self, mock_get_current_vllm_config):
        # down_proj and o_proj route into their dedicated comm groups when the
        # matching finegrained_tp_config tensor-parallel size is enabled.
        cases = [
            ("mlp_tensor_parallel_size", "down_proj", parallel_state._MLP_TP),
            ("oproj_tensor_parallel_size", "o_proj", parallel_state._OTP),
        ]
        for config_key, prefix, expected_group in cases:
            with self.subTest(prefix=prefix):
                ascend_config._ASCEND_CONFIG = MagicMock()
                ascend_config._ASCEND_CONFIG.scheduler_config.recompute_scheduler_enable = False
                setattr(ascend_config._ASCEND_CONFIG.finegrained_tp_config, config_key, 2)
                ascend_config._ASCEND_CONFIG.ascend_scheduler_config.enabled = False

                linear = AscendRowParallelLinear(
                    input_size=16,
                    output_size=8,
                    prefix=prefix,
                )
                self.assertEqual(linear.custom_op.comm_group, expected_group)

                if prefix == "o_proj":
                    with patch("vllm_ascend.ops.linear_op.dist.all_to_all_single") as all_to_all:
                        all_to_all.side_effect = lambda recv, send, *, group: recv.copy_(send)
                        linear(torch.randn(16, 16))

                    all_to_all.assert_called_once()
                    send_buf = all_to_all.call_args.args[1]
                    self.assertEqual(send_buf.numel(), 256)
                else:
                    linear(torch.randn(16, 8))


class TestAscendMergedColumnParallelLinear(BaseLinearTest):
    def test_shared_expert_weights_use_standard_tp_with_dense_mlp_tp_enabled(self):
        config = MagicMock()
        # DeepSeek V4.1 has no first_k_dense_replace. The draft prefix also has no layers.N.
        config.model_config.hf_text_config = SimpleNamespace(n_routed_experts=256)
        mlp_tp = SimpleNamespace(rank_in_group=0, world_size=8)
        gate_weight = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
        up_weight = gate_weight + gate_weight.numel()
        down_weight = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
        with (
            patch("vllm.config.get_current_vllm_config", return_value=config),
            patch("vllm_ascend.ops.linear_op.mlp_tp_enable", return_value=True),
            patch("vllm_ascend.ops.linear_op.shared_expert_tp_enable", return_value=False),
            patch("vllm_ascend.ops.linear_op.shared_expert_dp_enabled", return_value=False),
            patch("vllm_ascend.ops.linear_op.get_mlp_tp_group", return_value=mlp_tp),
        ):
            for rank, size in ((0, 1), (1, 2)):
                self.mock_group.rank_in_group = rank
                self.mock_group.world_size = size
                for prefix in ("model.layers.0.mlp.shared_experts", "mtp.0.mlp.shared_experts"):
                    with self.subTest(prefix=prefix, rank=rank, size=size):
                        gate_up = AscendMergedColumnParallelLinear(
                            input_size=16,
                            output_sizes=[8, 8],
                            params_dtype=torch.float32,
                            prefix=f"{prefix}.gate_up_proj",
                        )
                        down = AscendRowParallelLinear(
                            input_size=8,
                            output_size=16,
                            params_dtype=torch.float32,
                            prefix=f"{prefix}.down_proj",
                        )

                        for layer in (gate_up, down):
                            self.assertIsNone(layer.custom_op)
                            self.assertEqual((layer.tp_rank, layer.tp_size), (rank, size))
                        gate_up.weight.weight_loader(gate_up.weight, gate_weight, 0)
                        gate_up.weight.weight_loader(gate_up.weight, up_weight, 1)
                        down.weight.weight_loader(down.weight, down_weight)
                        expected_gate_up = torch.cat((gate_weight.chunk(size)[rank], up_weight.chunk(size)[rank]))
                        torch.testing.assert_close(gate_up.weight, expected_gate_up)
                        torch.testing.assert_close(down.weight, down_weight.chunk(size, dim=1)[rank])

    def test_shared_tp_loads_paired_gate_up_and_matching_down_shard(self):
        with (
            patch("vllm_ascend.ops.linear_op.shared_expert_tp_enable", return_value=True),
            patch("vllm_ascend.ops.linear_op.get_shared_expert_tp_group", return_value=self.mock_group),
        ):
            gate_up = AscendMergedColumnParallelLinear(
                input_size=4,
                output_sizes=[8, 8],
                bias=False,
                params_dtype=torch.float32,
                prefix="model.layers.4.mlp.shared_experts.gate_up_proj",
            )
            down = AscendRowParallelLinear(
                input_size=8,
                output_size=4,
                bias=False,
                params_dtype=torch.float32,
                input_is_parallel=True,
                reduce_results=False,
                prefix="model.layers.4.mlp.shared_experts.down_proj",
            )
        gate_weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        up_weight = gate_weight + 100
        down_weight = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        gate_up.weight.weight_loader(gate_up.weight, gate_weight, 0)
        gate_up.weight.weight_loader(gate_up.weight, up_weight, 1)
        down.weight.weight_loader(down.weight, down_weight)
        torch.testing.assert_close(gate_up.weight, torch.cat([gate_weight[:4], up_weight[:4]]))
        torch.testing.assert_close(down.weight, down_weight[:, :4])

    def test_merged_checkpoint_reload_keeps_output_padding_zero(self):
        for padding_size in (0, 3):
            kwargs: dict[str, Any] = dict(
                input_size=8, output_sizes=[4, 6], bias=True, disable_tp=True, padding_size=padding_size
            )
            layer = AscendMergedColumnParallelLinear(**kwargs)
            self.assertEqual(tuple(layer.weight.shape), (10 + padding_size, 8))
            for value in (1.0, 2.0):
                # Dirty the complete allocation to verify reload clears only
                # padding while loading every real checkpoint row and bias.
                layer.weight.data.fill_(-7)
                layer.bias.data.fill_(-7)
                for shard, size in enumerate((4, 6)):
                    layer.weight_loader(layer.weight, torch.full((size, 8), value), shard)
                    layer.weight_loader(layer.bias, torch.full((size,), value), shard)
                torch.testing.assert_close(layer.weight[:10], torch.full_like(layer.weight[:10], value))
                torch.testing.assert_close(layer.bias[:10], torch.full_like(layer.bias[:10], value))
                if padding_size:
                    torch.testing.assert_close(layer.weight[10:], torch.zeros_like(layer.weight[10:]))
                    torch.testing.assert_close(layer.bias[10:], torch.zeros_like(layer.bias[10:]))
                    self.assertEqual(layer.weight.weight_loader_numel, 80)
                    self.assertEqual(layer.bias.weight_loader_numel, 10)
                    self.assertEqual(layer._checkpoint_output_sizes, [4, 6])
                    self.assertEqual(layer.shard_ids, (0, 1))

    def test_custom_allocations_preserve_missing_shard_validation(self):
        layers: tuple[Any, ...] = (
            HeadParallelMergedColumnLinear(8, [4, 4], tp_group=SimpleNamespace(world_size=1, rank_in_group=0)),
            AscendMergedColumnParallelLinear(input_size=8, output_sizes=[4, 4], bias=False, disable_tp=True),
            AscendQKVParallelLinear(hidden_size=8, head_size=2, total_num_heads=2, bias=False, disable_tp=True),
        )
        for layer in layers:
            with self.subTest(layer=type(layer).__name__):
                shards = layer.shard_ids
                first = shards[0]
                size = layer._get_shard_size_mapping(first)
                layer.weight_loader(layer.weight, torch.ones(size, 8), first)
                self.assertEqual(layer.pop_missing_shards(), [f"weight.{shard}" for shard in shards[1:]])
                # A new complete load must start fresh and cover every shard.
                for shard in shards:
                    size = layer._get_shard_size_mapping(shard)
                    layer.weight_loader(layer.weight, torch.ones(size, 8), shard)
                self.assertEqual(layer.pop_missing_shards(), [])
                torch.testing.assert_close(layer.weight, torch.ones_like(layer.weight))
                with self.assertRaises(ValueError):
                    layer.validate_shard_id("invalid", layer.weight)

    def test_merged_mlp_tp_init(self):
        ascend_config._ASCEND_CONFIG = MagicMock()
        ascend_config._ASCEND_CONFIG.scheduler_config.recompute_scheduler_enable = False
        ascend_config._ASCEND_CONFIG.finegrained_tp_config.mlp_tensor_parallel_size = 2
        ascend_config._ASCEND_CONFIG.ascend_scheduler_config.enabled = False

        linear = AscendMergedColumnParallelLinear(
            input_size=16,
            output_sizes=[8, 8],
            prefix="gate_up_proj",
        )
        self.assertEqual(linear.custom_op.comm_group, parallel_state._MLP_TP)

    def test_merged_fp8_shape_allowance_is_set_before_weight_creation(self):
        quant_config = MagicMock(weight_block_size=[128, 128])
        quant_method = quant_config.get_quant_method.return_value

        def check_allowance(*, layer, output_partition_sizes, **kwargs):
            self.assertEqual(output_partition_sizes, [192, 64])
            self.assertTrue(layer.allow_fp8_block_shape_mismatch)

        quant_method.create_weights.side_effect = check_allowance
        AscendMergedColumnParallelLinear(
            input_size=256,
            output_sizes=[384, 128],
            bias=False,
            quant_config=quant_config,
        )
        quant_method.create_weights.assert_called_once()


class TestAscendReplicatedLinear(BaseLinearTest):
    def test_init(self):
        linear = AscendReplicatedLinear(
            input_size=16,
            output_size=8,
        )
        self.assertTrue(isinstance(linear.quant_method, AscendUnquantizedLinearMethod))


class TestColumnParallelOpDispatch(unittest.TestCase):
    """Tests for _get_column_parallel_op factory — share_expert, g_proj."""

    def setUp(self):
        self.mock_layer = MagicMock()
        self._patches = [
            patch("vllm_ascend.ops.linear_op.mlp_tp_enable", return_value=False),
            patch("vllm_ascend.ops.linear_op.oproj_tp_enable", return_value=False),
            patch("vllm_ascend.ops.linear_op.is_moe_layer", return_value=False),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()

    def _get_column_op(self, prefix: str):
        from vllm_ascend.ops.linear_op import _get_column_parallel_op

        return _get_column_parallel_op(prefix, self.mock_layer)

    def test_share_expert_column_op_is_none_when_mlp_tp_disabled(self):
        self.assertIsNone(self._get_column_op("model.layers.0.mlp.share_expert.gate_up_proj"))
        self.assertIsNone(self._get_column_op("model.layers.0.mlp.shared_expert.gate_up_proj"))

    def test_g_proj_does_not_use_removed_sp_column_path(self):
        """g_proj (Step3p5 attention gate) is included in SP column prefixes."""
        self.assertIsNone(self._get_column_op("model.layers.0.self_attn.g_proj"))

    def test_multimodal_encoder_prefix_skips_sp_column(self):
        """Multimodal encoder variants should not enter the SP column path."""
        self.assertIsNone(self._get_column_op("model.vision_model_proj.indexer_proj"))
        self.assertIsNone(self._get_column_op("model.vision_tower_encoder.qkv_proj"))


class TestRowParallelOpDispatch(unittest.TestCase):
    """Tests for _get_row_parallel_op — mtp_block, share_expert."""

    def setUp(self):
        self.mock_layer = MagicMock()
        self._patches = [
            patch("vllm_ascend.ops.linear_op.mlp_tp_enable", return_value=False),
            patch("vllm_ascend.ops.linear_op.oproj_tp_enable", return_value=False),
            patch("vllm_ascend.ops.linear_op.is_moe_layer", return_value=False),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()

    def _op(self, prefix: str):
        from vllm_ascend.ops.linear_op import _get_row_parallel_op

        return _get_row_parallel_op(prefix, self.mock_layer)

    def test_share_expert_row_op_is_none_when_mlp_tp_disabled(self):
        self.assertIsNone(self._op("model.layers.0.mlp.share_expert.down_proj"))
        self.assertIsNone(self._op("model.layers.0.mlp.shared_expert.down_proj"))

    def test_multimodal_encoder_prefix_skips_sp_row(self):
        """Multimodal encoder variants should not enter the SP row path."""
        self.assertIsNone(self._op("model.multi_modal_projector.down_proj"))
        self.assertIsNone(self._op("model.patch_merge_mlp.out_proj"))


class TestGetParallelOpShareExpert(unittest.TestCase):
    """Shared-expert TP and DP dispatch through the public selector."""

    def setUp(self):
        self.layer = SimpleNamespace(qrep_active=False)
        self.standard_tp = SimpleNamespace(rank_in_group=1, world_size=2)
        self._patches = [
            patch.object(linear_op, "shared_expert_tp_enable", return_value=False),
            patch.object(linear_op, "get_tp_group", return_value=self.standard_tp),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()

    def _call(self, prefix: str, direct: str, *, disable_tp: bool = False):
        return linear_op.get_parallel_op(disable_tp, prefix, self.layer, direct)

    def test_shared_expert_dp_replicates_weights(self):
        with patch.object(linear_op, "shared_expert_dp_enabled", return_value=True):
            for expert in ("share_expert", "shared_expert", "shared_experts"):
                for direct, proj in (("column", "gate_up_proj"), ("row", "down_proj")):
                    with self.subTest(expert=expert, direct=direct):
                        self.assertEqual(self._call(f"model.layers.0.mlp.{expert}.{proj}", direct), (None, 0, 1))

    def test_sequence_parallel_does_not_replicate_shared_expert_weights(self):
        with (
            patch.object(linear_op, "shared_expert_dp_enabled", return_value=False),
            patch.object(linear_op, "mlp_tp_enable", return_value=False),
        ):
            result = self._call("model.layers.0.mlp.shared_experts.gate_up_proj", "column", disable_tp=True)
        self.assertEqual(result, (None, 1, 2))

    def test_shared_expert_standard_tp_skips_generic_selectors(self):
        prefixes = ("model.layers.0.mlp.shared_experts", "mtp.0.mlp.shared_experts")
        with (
            patch.object(linear_op, "shared_expert_dp_enabled", return_value=False),
            # A factory returning None must still count as a dispatch failure.
            patch.object(linear_op, "_get_column_parallel_op", return_value=None) as column_selector,
            patch.object(linear_op, "_get_row_parallel_op", return_value=None) as row_selector,
        ):
            for prefix, disable_tp in product(prefixes, (False, True)):
                for direct, proj in (("column", "gate_up_proj"), ("row", "down_proj")):
                    with self.subTest(prefix=prefix, direct=direct, disable_tp=disable_tp):
                        column_selector.reset_mock()
                        row_selector.reset_mock()
                        result = self._call(f"{prefix}.{proj}", direct, disable_tp=disable_tp)
                        self.assertEqual(result, (None, 1, 2))
                        column_selector.assert_not_called()
                        row_selector.assert_not_called()

    def test_shared_expert_dp_replicates_weights_with_sequence_parallel(self):
        with patch.object(linear_op, "shared_expert_dp_enabled", return_value=True):
            result = self._call("model.layers.0.mlp.shared_experts.gate_up_proj", "column", disable_tp=True)
        self.assertEqual(result, (None, 0, 1))

    def test_dense_mlp_projections_still_use_finegrained_tp(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(n_routed_experts=256, first_k_dense_replace=1))
        )
        mlp_tp = SimpleNamespace(rank_in_group=3, world_size=8)
        with (
            patch("vllm.config.get_current_vllm_config", return_value=config),
            patch.object(linear_op, "mlp_tp_enable", return_value=True),
            patch.object(linear_op, "get_mlp_tp_group", return_value=mlp_tp),
        ):
            for direct, proj, op_type in (
                ("column", "gate_up_proj", linear_op.MLPColumnParallelOp),
                ("row", "down_proj", linear_op.MLPRowParallelOp),
            ):
                with self.subTest(direct=direct):
                    op, rank, size = self._call(f"model.layers.0.mlp.{proj}", direct)
                    self.assertIsInstance(op, op_type)
                    self.assertEqual((rank, size), (3, 8))


class TestAscendDCPGroupColumnParallelLinear(unittest.TestCase):
    @staticmethod
    @contextmanager
    def _parallel_context(rank=1, dcp=2):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=dcp, prefill_context_parallel_size=1, tensor_parallel_size=4
            ),
            model_config=SimpleNamespace(enforce_eager=True),
        )
        group = SimpleNamespace(world_size=4, rank_in_group=rank)
        with (
            patch.object(linear, "get_current_vllm_config", return_value=config),
            patch.object(linear, "get_tensor_model_parallel_rank", return_value=rank),
            patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
            patch("vllm.distributed.parallel_state.get_tp_group", return_value=group),
            patch.object(linear, "_should_reshape_wo_a_to_3d", return_value=False),
        ):
            yield

    @staticmethod
    @contextmanager
    def _unquantized_gemm():
        with (
            patch.object(linear.UnquantizedLinearMethod, "process_weights_after_loading"),
            patch.object(linear, "_should_keep_nd_for_compatibility_weight", return_value=True),
            patch("torch.ops.vllm.unquantized_gemm", side_effect=torch.nn.functional.linear, create=True) as gemm,
        ):
            yield gemm

    @staticmethod
    @contextmanager
    def _quantization():
        config = SimpleNamespace(
            get_quant_method=lambda *args, **kwargs: AscendLinearMethod(AscendW8A8DynamicLinearMethod())
        )
        with (
            patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda w: w),
            patch("torch_npu.npu_dynamic_quant", side_effect=lambda x, **kwargs: (x, torch.ones(x.shape[0]))),
            patch(
                "torch_npu.npu_quant_matmul", side_effect=lambda x, w, scale, **kwargs: (x @ w.float()) * scale
            ) as matmul,
        ):
            yield config, matmul

    def test_group_projection_loads_actual_shards_and_uses_ascend_gemm(self):
        rank, dcp = 3, 2
        with self._unquantized_gemm() as unquantized_gemm:
            full_weight = torch.arange(24 * 5, dtype=torch.float32).view(24, 5) / 100
            x = torch.arange(15, dtype=torch.float32).view(3, 5)
            with self._parallel_context(rank, dcp):
                layer = AscendDCPGroupColumnParallelLinear(5, 24, prefix="model.layers.0.self_attn.q_b_proj")
                self.assertIsInstance(layer.quant_method, AscendUnquantizedLinearMethod)
                self.assertIsInstance(layer.custom_op, DCPGroupColumnParallelOp)
                self.assertEqual((layer.tp_rank, layer.tp_size), (rank // dcp, 4 // dcp))
                self.assertEqual((layer.weight.tp_rank, layer.weight.tp_size), (rank // dcp, 4 // dcp))
                layer.weight.weight_loader(layer.weight, full_weight)
                start = (rank // dcp) * (6 * dcp)
                torch.testing.assert_close(layer.weight, full_weight[start : start + 6 * dcp])
                output = layer(x)[0].view(3, 2 * dcp, 3)
                expected = torch.nn.functional.linear(x, full_weight).view(3, 8, 3)
                torch.testing.assert_close(
                    output, expected[:, (rank // dcp) * (2 * dcp) : (rank // dcp + 1) * (2 * dcp)]
                )
                torch.testing.assert_close(layer._local_view(output), expected[:, rank * 2 : (rank + 1) * 2])
                unquantized_gemm.assert_called_once()

    def test_quantized_group_projection_is_processed_once_and_sliced_after_gemm(self):
        rank, dcp = 3, 2
        with self._quantization() as quantization:
            model_config = SimpleNamespace(
                word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.float32
            )
            quant, matmul = quantization
            full_weight = torch.arange(24 * 5, dtype=torch.int8).view(24, 5)
            scales = torch.arange(1, 25, dtype=torch.float32).view(24, 1)
            offsets = torch.zeros_like(scales)
            x = torch.arange(15, dtype=torch.float32).view(3, 5)
            processing_order = []
            original_process = AscendW8A8DynamicLinearMethod.process_weights_after_loading

            def record_process(method, layer):
                processing_order.append(layer)
                # The scheme sees only the raw group [output, input] weights.
                self.assertEqual(layer.weight.shape, (layer.output_size_per_partition, 5))
                original_process(method, layer)

            with (
                self._parallel_context(rank, dcp),
                patch.object(AscendW8A8DynamicLinearMethod, "process_weights_after_loading", record_process),
            ):
                layer = AscendDCPGroupColumnParallelLinear(
                    5, 24, quant_config=quant, prefix="model.layers.0.self_attn.q_proj"
                )
                self.assertFalse(any(layer.children()))
                for name, tensor in (
                    ("weight", full_weight),
                    ("weight_scale", scales),
                    ("weight_offset", offsets),
                ):
                    param = getattr(layer, name)
                    param.weight_loader(param, tensor)
                process_weights_after_loading(layer, model_config, torch.device("cpu"))
                self.assertEqual(processing_order, [layer])
                self.assertEqual(layer.weight.shape, (5, 6 * dcp))
                group_start = (rank // dcp) * (6 * dcp)
                group_slice = slice(group_start, group_start + 6 * dcp)
                group_result = layer(x)[0]
                expected_group = (
                    torch.nn.functional.linear(x, full_weight[group_slice].float()) * scales[group_slice].flatten()
                )
                torch.testing.assert_close(group_result, expected_group)
                self.assertEqual(matmul.call_args.args[1].shape, (5, 6 * dcp))
                local_result = layer._local_view(group_result.view(3, 2 * dcp, 3)).reshape(3, 6)
                local_slice = slice(rank * 6, (rank + 1) * 6)
                expected_local = torch.nn.functional.linear(x, full_weight[local_slice].float())
                expected_local *= scales[local_slice].flatten()
                torch.testing.assert_close(local_result, expected_local)
                matmul.assert_called_once()


class TestW8A8OProj(unittest.TestCase):
    @staticmethod
    def make_layer(dynamic=False, rank=0):
        layer = object.__new__(AscendRowParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.prefix = "model.layers.0.self_attn.o_proj"
        layer.custom_op = layer.bias = layer.out_dtype = None
        layer.input_is_parallel = layer.reduce_results = layer.return_bias = True
        layer.skip_bias_add = False
        layer.tp_rank, layer.tp_size = rank, 2
        layer.input_size_per_partition, layer.output_size = 64, 256
        layer.params_dtype = torch.bfloat16
        layer.weight = torch.zeros(64, 256, dtype=torch.int8)
        if dynamic:
            scheme = AscendW8A8DynamicLinearMethod()
            layer.weight_scale = torch.ones(256, dtype=torch.bfloat16)
        else:
            scheme = AscendW8A8LinearMethod.__new__(AscendW8A8LinearMethod)
            scheme.quant_method = "ascend"
            layer.aclnn_input_scale_reciprocal = torch.full((64,), 8.0)
            layer.aclnn_input_offset = torch.full((64,), -2.0)
            layer.deq_scale = torch.full((256,), 0.5)
            layer.quant_bias = torch.full((256,), 7, dtype=torch.int32)
        layer.quant_method = AscendLinearMethod(scheme)
        return layer

    @patch.object(linear_op.torch_npu, "get_npu_format", return_value=2, create=True)
    def test_mode_requires_actual_int8_scheme_and_tp_sum(self, _format):
        layer = self.make_layer(dynamic=True)
        classify = W8A8OProjAllReduceOp.mode_for
        self.assertEqual(classify(layer, 0, 2), "dynamic")
        for attr, value in (
            ("reduce_results", False),
            ("input_is_parallel", False),
            ("tp_size", 1),
            ("weight", layer.weight.float()),
            ("quant_method", object()),
        ):
            with self.subTest(attr=attr), patch.object(layer, attr, value):
                self.assertIsNone(classify(layer, 0, 2))
        layer.quant_method.quant_method.act_quant_type = torch.float8_e4m3fn
        self.assertIsNone(classify(layer, 0, 2))

    def test_repack_after_replacing_parameters(self):
        for mode, rank in (("static", 0), ("static", 1), ("symmetric", 0), ("dynamic", 1)):
            with self.subTest(mode=mode, rank=rank):
                layer = self.make_layer(mode == "dynamic", rank)
                op = W8A8OProjAllReduceOp(layer, mode, OProjContext(), layer.prefix)
                original = (op.weight, op.deq_scale, op.quant_bias, op.scale, op.offset)
                layer.weight = torch.zeros_like(layer.weight)
                layer.weight[35, 20] = 42
                if mode == "dynamic":
                    layer.weight_scale.fill_(0.25)
                else:
                    layer.deq_scale.fill_(0.25)
                    layer.quant_bias.fill_(11)
                    layer.aclnn_input_scale_reciprocal.fill_(16)
                    layer.aclnn_input_offset.fill_(-3)
                op.refresh()
                weight, deq, bias, scale, offset = original
                self.assertEqual(weight[256 * 32 + 20 * 32 + 3].item(), 42)
                self.assertTrue(torch.all(deq == 0.25))
                self.assertTrue(torch.all(bias == (11 if mode == "static" and rank == 0 else 0)))
                if mode != "dynamic":
                    self.assertEqual((scale.item(), offset.item()), (16, -3))

    def test_o_proj_rank_local_layout_preserves_fused_inputs(self):
        layer = self.make_layer(dynamic=True)
        op = W8A8OProjAllReduceOp(layer, "dynamic", OProjContext(), layer.prefix)
        x = torch.arange(193, dtype=torch.bfloat16)[1:].view(3, 64)
        aligned, _ = op._inputs(x)
        torch.testing.assert_close(aligned, x)
        self.assertEqual(aligned.data_ptr() % 32, 0)
        self.assertIs(op._inputs(aligned)[0], aligned)

        quantized = torch.arange(64, dtype=torch.int8).expand(3, 64)
        scale = torch.tensor([0.25]).expand(3)
        data, scales = op._inputs(PreparedLinearInput(quantized, scale, torch.bfloat16))
        torch.testing.assert_close(data, quantized)
        torch.testing.assert_close(scales, scale)
        self.assertTrue(data.is_contiguous() and scales.is_contiguous())

    def test_prepared_dynamic_uses_per_token_scales_and_falls_back_for_unsupported_inputs(self):
        layer = self.make_layer(dynamic=True)
        context = OProjContext()
        context.workspace = torch.empty(0)
        layer.custom_op = W8A8OProjAllReduceOp(layer, "dynamic", context, layer.prefix)

        def fused(x, weight, scale, offset, deq, bias, out, *args):
            out.copy_(scale[:, None])

        with (
            patch.object(context, "is_decode", return_value=True),
            patch.object(torch.ops._C_ascend, "o_proj_allreduce", side_effect=fused, create=True),
            patch.object(linear_op, "tensor_model_parallel_all_reduce", side_effect=lambda x: x * 2) as reduce,
        ):
            for m in (1, 3, 8):
                with self.subTest(m=m):
                    scale = torch.arange(1, m + 1, dtype=torch.float32) / 4
                    x = PreparedLinearInput(torch.ones(m, 64, dtype=torch.int8), scale, torch.bfloat16)
                    output, bias = layer(x)
                    torch.testing.assert_close(output, scale.bfloat16()[:, None].expand(m, 256))
                    self.assertIsNone(bias)
            reduce.assert_not_called()
            for m, scale in ((9, torch.ones(9)), (8, torch.ones(1)), (8, torch.ones(8, dtype=torch.float16))):
                with (
                    self.subTest(m=m, scale=scale),
                    patch.object(layer.quant_method, "apply", return_value=torch.ones(m, 256)),
                ):
                    x = PreparedLinearInput(torch.ones(m, 64, dtype=torch.int8), scale, torch.bfloat16)
                    output, _ = layer(x)
                    torch.testing.assert_close(output, torch.full((m, 256), 2.0))

    def test_compiled_o_proj_uses_current_binding_and_bf16_output(self):
        layer = self.make_layer(dynamic=True)
        context = OProjContext()
        context.workspace = torch.empty(0)
        layer.custom_op = W8A8OProjAllReduceOp(layer, "dynamic", context, layer.prefix)
        x = torch.ones(3, 64, dtype=torch.int8)
        scale = torch.tensor([1.0, 2.0, 3.0])
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            meta, bias = layer.custom_op.apply(PreparedLinearInput(x.to("meta"), scale.to("meta"), torch.bfloat16))
        self.assertEqual((meta.shape, meta.dtype, bias), ((3, 256), torch.bfloat16, None))

        ctx = ForwardContext({layer.prefix: layer}, {}, {}, cudagraph_runtime_mode=CUDAGraphMode.FULL)
        ctx.additional_kwargs.update(capturing=True, num_tokens=3)

        def fused(x, weight, scales, offset, deq, bias, out, *args):
            out.copy_(scales[:, None])

        with (
            override_forward_context(ctx),
            patch.object(torch.ops._C_ascend, "o_proj_allreduce", side_effect=fused, create=True),
            patch.object(layer.quant_method, "apply", return_value=torch.ones(3, 256, dtype=torch.bfloat16)),
            patch.object(linear_op, "tensor_model_parallel_all_reduce", side_effect=lambda x: x * 2),
        ):
            out = _o_proj_dispatch(x, scale, layer.prefix, 256)
            torch.testing.assert_close(out, scale.bfloat16()[:, None].expand(3, 256))
            layer.custom_op = None
            native = _o_proj_dispatch(x, scale, layer.prefix, 256)
            torch.testing.assert_close(native, torch.full_like(out, 2))


class TestPrequantizedInput(unittest.TestCase):
    def setUp(self):
        self.activation = (torch.ones(2, 4, dtype=torch.int8), torch.ones(2, 1))

    def test_unrelated_tuples_follow_upstream_dispatch(self):
        x, scale = self.activation
        for cls, activation in (
            (linear.AscendMergedColumnParallelLinear, (x,)),
            (linear.AscendColumnParallelLinear, (None, scale)),
            (linear.AscendRowParallelLinear, (x, None)),
        ):
            layer = cls.__new__(cls)
            torch.nn.Module.__init__(layer)
            layer.custom_op = None
            with self.subTest(layer=cls.__name__), patch.object(cls.__base__, "forward") as forward:
                self.assertIs(layer.forward(activation), forward.return_value)
                forward.assert_called_once_with(activation)

    def _check_forward(self, cls, activation, *, size=2, rank=0, communicate=True, skip=False, return_bias=True):
        layer = SimpleNamespace(
            custom_op=None,
            quant_method=mock.Mock(),
            bias=torch.ones(4),
            tp_size=size,
            skip_bias_add=skip,
            return_bias=return_bias,
        )
        if cls is linear.AscendRowParallelLinear:
            layer.tp_rank = rank
            layer.input_is_parallel = True
            layer.reduce_results = communicate
            collective = "tensor_model_parallel_all_reduce"
        else:
            layer.gather_output = communicate
            collective = "tensor_model_parallel_all_gather"
        with patch.object(linear_op, collective) as collect:
            result = cls.forward(layer, activation)
        layer.quant_method.apply.assert_called_once_with(layer, activation, bias=None if skip or rank else layer.bias)
        self.assertIs(layer.quant_method.apply.call_args.args[1], activation)
        output = layer.quant_method.apply.return_value
        if communicate and size > 1:
            collect.assert_called_once_with(output)
            output = collect.return_value
        else:
            collect.assert_not_called()
        if return_bias:
            result, bias = result
            self.assertIs(bias, layer.bias if skip else None)
        self.assertIs(result, output)

    def test_column_contract(self):
        merged = linear.AscendMergedColumnParallelLinear
        for shape in ((2, 4), (2, 3, 4)):
            with self.subTest(shape=shape):
                activation = (torch.ones(shape, dtype=torch.int8), torch.ones(shape[:-1]))
                self._check_forward(merged, activation, skip=True)
                self._check_forward(merged, linear.PreparedLinearInput(*activation, torch.bfloat16))
        self._check_forward(linear.AscendColumnParallelLinear, self.activation, size=1)
        self._check_forward(linear.AscendColumnParallelLinear, self.activation, communicate=False, return_bias=False)

    def test_row_contract(self):
        row = linear.AscendRowParallelLinear
        prepared = linear.PreparedLinearInput(*self.activation, torch.bfloat16)
        self._check_forward(row, self.activation)
        self._check_forward(row, prepared, rank=1, return_bias=False)
        self._check_forward(row, self.activation, communicate=False, skip=True)
        self._check_forward(row, prepared, size=1, return_bias=False)

    def test_reject_unsharded_scales(self):
        layer = SimpleNamespace(custom_op=None, input_is_parallel=False, tp_size=2)
        with self.assertRaisesRegex(ValueError, "sharded"):
            linear.AscendRowParallelLinear.forward(layer, self.activation)

    def test_shared_stages_use_registered_linear_forward(self):
        expert = AscendSharedExperts.__new__(AscendSharedExperts)
        gate_up = linear.AscendMergedColumnParallelLinear.__new__(linear.AscendMergedColumnParallelLinear)
        down = linear.AscendRowParallelLinear.__new__(linear.AscendRowParallelLinear)
        for layer in (gate_up, down):
            torch.nn.Module.__init__(layer)
            layer.custom_op = None
            layer.bias = None
            layer.skip_bias_add = False
            layer.return_bias = True
            layer.tp_size = 1
            layer.tp_rank = 0
            layer.quant_method = mock.Mock()
        gate_up.gather_output = False
        down.input_is_parallel = True
        down.reduce_results = False
        gate_up.quant_method.apply.return_value = torch.full((2, 4), 2.0)
        down.quant_method.apply.return_value = torch.full((2, 4), 3.0)
        expert.layer = SimpleNamespace(gate_up_proj=gate_up, down_proj=down)
        expert._apply_output_gate = lambda hidden, output: output
        for packet in (self.activation, linear.PreparedLinearInput(*self.activation, torch.bfloat16)):
            with self.subTest(packet=type(packet).__name__):
                torch.testing.assert_close(expert.part1(packet), torch.full((2, 4), 2.0))
                torch.testing.assert_close(expert.part2(torch.ones(2, 4), packet), torch.full((2, 4), 3.0))
                for layer in (gate_up, down):
                    self.assertIs(layer.quant_method.apply.call_args.args[1], packet)

    def test_tensor_uses_upstream_flatten(self):
        from vllm.model_executor.layers import linear as upstream_linear

        if not hasattr(upstream_linear, "apply_flattened"):
            self.skipTest("This vLLM version predates apply_flattened")
        layer = linear.AscendMergedColumnParallelLinear.__new__(linear.AscendMergedColumnParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.custom_op = None
        layer.bias = None
        layer.skip_bias_add = layer.return_bias = layer.gather_output = False
        layer.quant_method = mock.Mock()
        layer.quant_method.apply.side_effect = lambda _, x, bias: x
        x = torch.randn(2, 3, 4)
        torch.testing.assert_close(layer.forward(x), x)
        self.assertEqual(layer.quant_method.apply.call_args.args[1].shape, (6, 4))


if __name__ == "__main__":
    unittest.main()

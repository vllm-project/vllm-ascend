from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn as nn
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.model_loader.reload import layerwise
from vllm.model_executor.model_loader.reload.direct import begin_direct_reload, record_checkpoint_layout
from vllm.model_executor.model_loader.utils import device_loading_context
from vllm.model_executor.utils import get_live_param, kernel_parameters

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import (
    create_mock_vllm_config,
    create_mxfp_moe_layer,
)
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchOutput
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DSDynamicLinearMethod,
    AscendW8A8MXFP8DynamicFusedMoEMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
    _per_expert_nz_weights,
)
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, ASCEND_QUANTIZATION_METHOD
from vllm_ascend.weight_switch import ParallelOProjection, WeightSwitchConfig

# The MXFP schemes gate on the MX weight format at construction; tests build
# them on any machine by pinning a profile that reports MXFP8 support.
MX_PROFILE = "vllm_ascend.quantization.methods.base.get_current_hardware_profile"


def allow_mx_weight_format():
    """Return an unstarted patch swapping in a profile with MXFP8 support."""
    profile = Mock(supports_weight_format=Mock(return_value=True))
    return patch(MX_PROFILE, new=Mock(return_value=profile))


class TestAscendW8A8MXFP8LinearMethod(TestBase):
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mx_profile = allow_mx_weight_format()
        mx_profile.start()
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW8A8MXFP8DynamicLinearMethod()
        nz_config = patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=1))
        self.addCleanup(nz_config.stop)
        nz_config.start()
        format_cast = patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone())
        self.addCleanup(format_cast.stop)
        format_cast.start()

    def test_modelopt_config_defaults_group_size(self):
        vllm_config = create_mock_vllm_config()
        vllm_config.quant_config = SimpleNamespace()
        with (
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
                return_value=vllm_config,
            ),
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_dynamic_mx_quant_scale_alg",
                return_value=0,
            ),
            allow_mx_weight_format(),
        ):
            scheme = AscendW8A8MXFP8DynamicLinearMethod()

        self.assertEqual(scheme.group_size, 32)

    def test_get_weight_various_input_sizes(self):
        sizes = [(128, 64), (512, 256), (1024, 512)]
        for input_size, output_size in sizes:
            result = self.scheme.get_weight(input_size, output_size, torch.bfloat16)
            self.assertEqual(result["weight"].shape, (output_size, input_size))
            self.assertEqual(result["weight"].dtype, torch.float8_e4m3fn)

    def test_get_pergroup_param_group_size_variations(self):
        group_sizes = [16, 32, 64, 128]
        for gs in group_sizes:
            self.scheme.group_size = gs
            result = self.scheme.get_pergroup_param(256, 128, torch.bfloat16)
            self.assertEqual(result["weight_scale"].shape, (128, 256 // gs))
            self.assertEqual(result["weight_scale"].dtype, torch.uint8)

    def test_process_weights_stores_original_shapes(self):
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randn(128, 256).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.assertTrue(hasattr(layer, "_mxfp8_original_shapes"))
        self.assertEqual(layer._mxfp8_original_shapes["weight"], (128, 256))
        self.assertTrue(layer._already_called_process_weights_after_loading)
        self.assertEqual(layer.weight_scale.shape, (4, 128, 2))
        self.assertTrue(layer.weight.data.is_contiguous())
        self.assertTrue(layer.weight_scale.data.is_contiguous())

    def _prepare_pcp_o_proj(self, world_size, rank):
        layer = nn.Module()
        layer.input_size = layer.input_size_per_partition = 256
        layer.output_size = layer.output_size_per_partition = 64
        layer.quant_method = SimpleNamespace(quant_method=self.scheme)
        for name, shape, dtype in (
            ("weight", (64, 256), torch.float8_e4m3fn),
            ("weight_scale", (64, 8), torch.uint8),
        ):
            param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            param.input_dim = 1
            param.weight_loader = Mock(side_effect=AssertionError("expected direct checkpoint loading"))
            layer.register_parameter(name, param)
        group = SimpleNamespace(world_size=world_size, rank_in_group=rank)
        projection = ParallelOProjection(
            256,
            layer,
            config=WeightSwitchConfig.from_group(group, shard_axis="input"),
            tp_group=SimpleNamespace(world_size=1, rank_in_group=0),
            pool={},
            pool_key="test_nd_o_proj",
            project_full=Mock(),
            decode_sharded=False,
        )
        projection.prepare_weight_load(None)
        return layer, projection

    @patch("torch_npu.npu_format_cast")
    def test_pcp_o_proj_shares_nd_compute_and_gather_storage_across_reload(self, mock_cast):
        layers, projections = zip(*(self._prepare_pcp_o_proj(2, rank) for rank in range(2)))
        pointers = {}
        # Exercise first load and two checkpoint reloads with the same switch
        # state, as captured full/local pointers must remain valid.
        for iteration in range(3):
            checkpoint = {
                "weight": torch.randn(64, 256).to(torch.float8_e4m3fn),
                "weight_scale": torch.randint(120, 130, (64, 8), dtype=torch.uint8),
            }
            for rank, (layer, projection) in enumerate(zip(layers, projections)):
                if iteration:
                    self.scheme.restore_weights_for_rl_loading(layer)
                for name, values in checkpoint.items():
                    param = getattr(layer, name)
                    param.weight_loader(param, values)
                self.scheme.process_weights_after_loading(layer)
                projection.enable()
                projection.set_mode(use_full_weight=True, exchange_tokens=False)
                state = projection._weight_switch_states[0][2]
                for name, part in state.gather_parts.items():
                    self.assertIs(part.gather_input, part.local_tensor)
                    self.assertEqual(part.gather_input.data_ptr(), getattr(layer, name).data_ptr())
                    self.assertTrue(part.gather_input.is_contiguous())
                    key = (rank, name)
                    if not iteration:
                        pointers[key] = (part.local_tensor.data_ptr(), part.full_tensor.data_ptr())
                    self.assertEqual((part.local_tensor.data_ptr(), part.full_tensor.data_ptr()), pointers[key])
                expected = checkpoint["weight"].chunk(2, dim=1)[rank].T
                torch.testing.assert_close(layer.weight.float(), expected.float(), rtol=0, atol=0)

            states = [projection._weight_switch_states[0][2] for projection in projections]
            expected_full = {
                "weight": checkpoint["weight"].T,
                "weight_scale": checkpoint["weight_scale"].reshape(64, 4, 2).transpose(0, 1),
            }
            for rank, (layer, projection) in enumerate(zip(layers, projections)):
                state = states[rank]

                def gather(gather_input, group, *, output, async_op, state=state, states=states):
                    name = next(k for k, part in state.gather_parts.items() if part.gather_input is gather_input)
                    output.copy_(torch.cat([s.gather_parts[name].gather_input for s in states]))
                    return output, Mock()

                with patch("vllm_ascend.distributed.utils.all_gather_async", side_effect=gather):
                    projection.all_gather_weights()
                with projection.use_full_weights():
                    for name, expected in expected_full.items():
                        torch.testing.assert_close(getattr(layer, name).float(), expected.float(), rtol=0, atol=0)
                for name in expected_full:
                    self.assertEqual(getattr(layer, name).data_ptr(), pointers[(rank, name)][0])
        mock_cast.assert_not_called()

    @patch("vllm_ascend.utils._should_trans_nz", return_value=True)
    @patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone())
    def test_single_rank_weight_load_keeps_existing_nz_policy(self, mock_cast, mock_should_trans_nz):
        layer, _ = self._prepare_pcp_o_proj(1, 0)
        self.scheme.process_weights_after_loading(layer)
        self.assertFalse(getattr(layer, "skip_weight_nz_conversion", False))
        mock_cast.assert_called_once()
        self.assertEqual(mock_cast.call_args.args[1], 29)

    @patch("torch_npu.npu_format_cast")
    def test_nd_weight_policy_does_not_add_single_group_nz_dimension(self, mock_cast):
        layer, _ = self._prepare_pcp_o_proj(2, 0)
        layer._single_group_gmm_nz = True
        self.scheme.process_weights_after_loading(layer)
        self.assertFalse(layer._mxfp8_gmm_nz_layout)
        self.assertEqual(layer.weight.shape, (128, 64))
        self.assertEqual(layer.weight_scale.shape, (2, 64, 2))
        mock_cast.assert_not_called()

    @patch("vllm_ascend.utils._should_trans_nz", return_value=True)
    @patch("torch_npu.npu_format_cast")
    def test_agmm_v3_keeps_nd_views_after_nz_conversion(self, cast, _):
        layer = nn.Module()
        weight = torch.randn(128, 256).to(torch.float8_e4m3fn)
        scales = torch.arange(128 * 8).reshape(128, 8).to(torch.uint8)
        layer.weight = nn.Parameter(weight, requires_grad=False)
        layer.weight_scale = nn.Parameter(scales, requires_grad=False)
        layer.register_buffer("agmm_v3_weight", None, persistent=False)
        layer.register_buffer("agmm_v3_scale", None, persistent=False)
        cast.return_value = weight.t().contiguous()

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.agmm_v3_weight.stride(), (1, 256))
        self.assertEqual(layer.agmm_v3_weight.data_ptr(), weight.data_ptr())
        self.assertEqual(layer.agmm_v3_scale.data_ptr(), scales.data_ptr())
        torch.testing.assert_close(layer.agmm_v3_weight.float(), weight.t().float())
        expected = scales.reshape(128, 4, 2)
        torch.testing.assert_close(layer.agmm_v3_scale, expected)
        self.assertEqual(layer.weight.data_ptr(), cast.return_value.data_ptr())
        self.assertTrue(cast.call_args.args[0].is_contiguous())
        torch.testing.assert_close(cast.call_args.args[0].float(), weight.t().float())
        self.assertNotEqual(layer.weight_scale.data_ptr(), scales.data_ptr())
        self.assertTrue(layer.weight_scale.is_contiguous())
        torch.testing.assert_close(layer.weight_scale, expected.transpose(0, 1))

        qmm_weight_ptr = layer.weight.data_ptr()
        qmm_scale_ptr = layer.weight_scale.data_ptr()
        v3_weight = layer.agmm_v3_weight
        v3_scale = layer.agmm_v3_scale
        for restore in ("direct", "direct", "manual"):
            new_weight = torch.randn(weight.shape).to(weight.dtype)
            new_scales = torch.randint(0, 255, scales.shape, dtype=scales.dtype)
            if restore == "manual":
                # Manual restore exposes a transposed view with different strides.
                self.scheme.restore_weights_for_rl_loading(layer)
            else:
                # Direct reload uses checkpoint views over the existing QMM storage.
                layer.weight.data = layer.weight.data.view_as(new_weight)
                layer.weight_scale.data = layer.weight_scale.data.view_as(new_scales)
                del layer._already_called_process_weights_after_loading
            layer.weight.data.copy_(new_weight)
            layer.weight_scale.data.copy_(new_scales)
            self.scheme.process_weights_after_loading(layer)

            self.assertIs(layer.agmm_v3_weight, v3_weight)
            self.assertIs(layer.agmm_v3_scale, v3_scale)
            self.assertEqual(layer.agmm_v3_weight.data_ptr(), weight.data_ptr())
            self.assertEqual(layer.agmm_v3_scale.data_ptr(), scales.data_ptr())
            self.assertEqual(layer.weight.data_ptr(), qmm_weight_ptr)
            self.assertEqual(layer.weight_scale.data_ptr(), qmm_scale_ptr)
            expected_scale = new_scales.reshape(128, 4, 2)
            torch.testing.assert_close(layer.agmm_v3_weight.float(), new_weight.t().float(), rtol=0, atol=0)
            torch.testing.assert_close(layer.agmm_v3_scale, expected_scale)
            torch.testing.assert_close(layer.weight.float(), new_weight.t().float(), rtol=0, atol=0)
            torch.testing.assert_close(layer.weight_scale, expected_scale.transpose(0, 1))

    def test_agmm_v3_refreshes_nd_views_on_layerwise_reload(self):
        layer = nn.Module()
        layer.quant_method = AscendLinearMethod(self.scheme)
        layer.weight = nn.Parameter(torch.zeros(32, 128, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.zeros(32, 4, dtype=torch.uint8), requires_grad=False)
        layer.register_buffer("agmm_v3_weight", None, persistent=False)
        layer.register_buffer("agmm_v3_scale", None, persistent=False)
        layerwise.record_metadata_for_reloading(layer)
        self.scheme.process_weights_after_loading(layer)
        v3_weight = layer.agmm_v3_weight
        v3_scale = layer.agmm_v3_scale

        for _ in range(2):
            weight = torch.randn(32, 128).to(torch.float8_e4m3fn)
            scale = torch.randint(0, 255, (32, 4), dtype=torch.uint8)
            layerwise.initialize_layerwise_reload(layer)
            layer.weight.weight_loader(layer.weight, weight)
            layer.weight_scale.weight_loader(layer.weight_scale, scale)
            layerwise.finalize_layerwise_reload(layer, create_mock_vllm_config().model_config)

            self.assertIs(layer.agmm_v3_weight, v3_weight)
            self.assertIs(layer.agmm_v3_scale, v3_scale)
            torch.testing.assert_close(v3_weight.float(), weight.t().float(), rtol=0, atol=0)
            torch.testing.assert_close(v3_scale, scale.reshape(32, 2, 2))

    def test_restore_after_process_returns_original_shape(self):
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randn(128, 256).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (128, 8), dtype=torch.uint8), requires_grad=False)
        original_weight_shape = layer.weight.shape
        original_scale_shape = layer.weight_scale.shape
        self.scheme.process_weights_after_loading(layer)
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertEqual(layer.weight.shape, original_weight_shape)
        self.assertEqual(layer.weight_scale.shape, original_scale_shape)
        self.assertFalse(layer._already_called_process_weights_after_loading)

    @patch("vllm_ascend.utils._should_trans_nz", return_value=True)
    @patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone())
    def test_transform_buffer_data_ptr_stable_across_reloads(self, mock_cast, mock_should_trans_nz):
        # The transformed buffer is what the ACL graph captures and replays.
        # It must keep a stable data_ptr across RL weight reloads so graph
        # replay never reads stale/freed memory and produces garbled output.
        # The transformed weight/scale must also stay contiguous, since ACL
        # graph capture expects contiguous weight/scale tensors.
        layer = nn.Module()
        layer.weight = nn.Parameter(
            torch.randint(0, 255, (128, 256), dtype=torch.uint8).to(torch.float8_e4m3fn), requires_grad=False
        )
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (128, 8), dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        transform_weight_ptr = layer._mxfp8_weight_buf.data_ptr()
        transform_scale_ptr = layer._mxfp8_scale_buf.data_ptr()
        # Buffers and the weight/scale views over them must be contiguous.
        self.assertTrue(layer._mxfp8_weight_buf.is_contiguous())
        self.assertTrue(layer._mxfp8_scale_buf.is_contiguous())
        self.assertTrue(layer.weight.data.is_contiguous())
        self.assertTrue(layer.weight_scale.data.is_contiguous())
        for _ in range(3):
            self.scheme.restore_weights_for_rl_loading(layer)
            # Simulate model.load_weights() writing new data via copy_.
            new_w = torch.randint(0, 255, layer.weight.shape, dtype=torch.uint8).to(torch.float8_e4m3fn)
            new_s = torch.randint(0, 255, layer.weight_scale.shape, dtype=torch.uint8)
            layer.weight.data.copy_(new_w)
            layer.weight_scale.data.copy_(new_s)
            self.scheme.process_weights_after_loading(layer)
            self.assertEqual(layer._mxfp8_weight_buf.data_ptr(), transform_weight_ptr)
            self.assertEqual(layer._mxfp8_scale_buf.data_ptr(), transform_scale_ptr)
            self.assertEqual(layer.weight.data.data_ptr(), transform_weight_ptr)
            self.assertEqual(layer.weight_scale.data.data_ptr(), transform_scale_ptr)
            # Contiguity must be preserved across reloads.
            self.assertTrue(layer._mxfp8_weight_buf.is_contiguous())
            self.assertTrue(layer._mxfp8_scale_buf.is_contiguous())
            self.assertTrue(layer.weight.data.is_contiguous())
            self.assertTrue(layer.weight_scale.data.is_contiguous())
            torch.testing.assert_close(layer.weight.float(), new_w.T.float(), rtol=0, atol=0)
            torch.testing.assert_close(layer.weight_scale, new_s.reshape(128, 4, 2).transpose(0, 1))
        mock_cast.assert_called_once()
        self.assertEqual(mock_cast.call_args.kwargs["customize_dtype"], torch.float8_e4m3fn)

    def test_reload_matches_cached_nz_format_before_copy(self):
        # Model the A5 copy restriction on CPU, including an NZ variant returned by the initial cast.
        nz_format = 50  # FRACTAL_NZ_C0_16

        class NZWeight(torch.Tensor):
            @property
            def device(self):
                return SimpleNamespace(type="npu")

            def copy_(self, src, non_blocking=False):
                if not isinstance(src, NZWeight):
                    raise AssertionError("Cannot copy an ND weight into the cached NZ buffer")
                return super().copy_(src, non_blocking=non_blocking)

        def get_format(weight):
            return nz_format if isinstance(weight, NZWeight) else ACL_FORMAT_FRACTAL_ND

        def cast(weight, fmt, **kwargs):
            return weight.clone().as_subclass(NZWeight)

        for single_group in (False, True):
            with (
                self.subTest(single_group=single_group),
                patch("torch_npu.get_npu_format", side_effect=get_format),
                patch("torch_npu.npu_format_cast", side_effect=cast) as mock_cast,
            ):
                weight = torch.randn(16, 128).to(torch.float8_e4m3fn)
                scale = torch.randint(0, 255, (16, 4), dtype=torch.uint8)
                layer = SimpleNamespace(
                    weight=SimpleNamespace(data=torch.zeros_like(weight)),
                    weight_scale=SimpleNamespace(data=torch.zeros_like(scale)),
                    _single_group_gmm_nz=single_group,
                )
                self.scheme.process_weights_after_loading(layer)
                weight_ptr = layer.weight.data.data_ptr()
                scale_ptr = layer.weight_scale.data.data_ptr()

                # vLLM restores checkpoint parameters and clears the guard before post-processing.
                layer.weight.data = weight
                layer.weight_scale.data = scale
                del layer._already_called_process_weights_after_loading
                self.scheme.process_weights_after_loading(layer)
                self.assertEqual(layer.weight.data.data_ptr(), weight_ptr)
                self.assertEqual(layer.weight_scale.data.data_ptr(), scale_ptr)
                self.assertEqual(layer._mxfp8_gmm_nz_layout, single_group)

                expected_weight = weight.T
                expected_scale = scale.reshape(16, 2, 2).transpose(0, 1)
                if single_group:
                    expected_weight = expected_weight.unsqueeze(0)
                    expected_scale = expected_scale.unsqueeze(0)
                actual_weight = layer.weight.data.as_subclass(torch.Tensor)
                torch.testing.assert_close(actual_weight.float(), expected_weight.float(), rtol=0, atol=0)
                torch.testing.assert_close(layer.weight_scale.data, expected_scale)
                self.assertEqual(
                    [call.args[1] for call in mock_cast.call_args_list], [ACL_FORMAT_FRACTAL_NZ, nz_format]
                )

    @patch("torch_npu.npu_format_cast")
    def test_fused_preprocess_owns_nz_conversion(self, mock_cast):
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randn(128, 256).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.ones(128, 8, dtype=torch.uint8), requires_grad=False)
        layer._fused_preprocess_managed = True
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, (256, 128))
        self.assertEqual(layer.weight_scale.shape, (4, 128, 2))
        mock_cast.assert_not_called()

    @patch("vllm_ascend.utils._should_trans_nz", return_value=True)
    @patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone())
    def test_process_weights_preserves_unaligned_tp_group_phase(self, mock_cast, mock_should_trans_nz):
        layer = RowParallelLinear.__new__(RowParallelLinear)
        nn.Module.__init__(layer)
        original_weight = torch.randn(2, 528).to(torch.float8_e4m3fn)
        layer.weight = nn.Parameter(original_weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (2, 17), dtype=torch.uint8), requires_grad=False)
        layer.tp_rank = 3
        layer.input_size_per_partition = 528

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.mxfp8_tp_padding, (16, 0))
        self.assertEqual(layer.weight.shape, (544, 2))
        torch.testing.assert_close(layer.weight[:16], torch.zeros(16, 2, dtype=torch.float8_e4m3fn))
        torch.testing.assert_close(layer.weight[16:], original_weight.transpose(0, 1))
        mock_cast.assert_called_once()
        self.assertEqual(mock_cast.call_args.args[0].shape, (544, 2))
        self.assertTrue(mock_cast.call_args.args[0].is_contiguous())

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu")
    def test_apply(self, mock_torch_npu):
        dynamic_scale = torch.randint(0, 255, (32, 8), dtype=torch.uint8)
        mock_torch_npu.npu_dynamic_mx_quant.return_value = (
            torch.randint(0, 255, (32, 256), dtype=torch.uint8),
            dynamic_scale,
        )
        mock_torch_npu.npu_quant_matmul.return_value = torch.randn(32, 128, dtype=torch.float16)
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randn(256, 128).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.randint(0, 255, (4, 128, 2), dtype=torch.uint8), requires_grad=False)
        x = torch.randn(32, 1, 256, dtype=torch.float16)
        bias = torch.randn(128, dtype=torch.float16)
        output = self.scheme.apply(layer, x, bias)
        self.assertEqual(output.shape, (32, 1, 128))
        dynamic_quant_kwargs = mock_torch_npu.npu_dynamic_mx_quant.call_args.kwargs
        self.assertEqual(dynamic_quant_kwargs["scale_alg"], self.scheme.dynamic_mx_quant_scale_alg)
        call_kwargs = mock_torch_npu.npu_quant_matmul.call_args.kwargs
        self.assertEqual(call_kwargs["bias"].dtype, torch.float32)
        self.assertEqual(call_kwargs["group_sizes"], [1, 1, self.scheme.group_size])
        self.assertEqual(call_kwargs["output_dtype"], torch.float16)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu")
    def test_apply_pads_activation_with_weight_group_phase(self, mock_torch_npu):
        mock_torch_npu.npu_dynamic_mx_quant.return_value = (
            torch.empty(2, 544, dtype=torch.float8_e4m3fn),
            torch.empty(2, 17),
        )
        mock_torch_npu.npu_quant_matmul.return_value = torch.empty(2, 4)
        layer = nn.Module()
        layer.mxfp8_tp_padding = (16, 0)
        layer.weight = nn.Parameter(torch.empty(544, 4, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.empty(9, 4, 2, dtype=torch.uint8), requires_grad=False)
        x = torch.randn(2, 528)

        self.scheme.apply(layer, x)

        padded_x = mock_torch_npu.npu_dynamic_mx_quant.call_args.args[0]
        self.assertEqual(padded_x.shape, (2, 544))
        torch.testing.assert_close(padded_x[:, :16], torch.zeros(2, 16))
        torch.testing.assert_close(padded_x[:, 16:], x)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8._should_trans_nz", return_value=True)
    @patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone())
    def test_single_group_nz_layout_round_trip(self, mock_cast, mock_should_trans_nz):
        layer = nn.Module()
        original_weight = torch.randn(128, 256).to(torch.float8_e4m3fn)
        original_scale = torch.randint(0, 255, (128, 8), dtype=torch.uint8)
        layer.weight = nn.Parameter(original_weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(original_scale.clone(), requires_grad=False)
        layer._single_group_gmm_nz = True

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.shape, (1, 256, 128))
        self.assertEqual(layer.weight_scale.shape, (1, 4, 128, 2))
        self.assertTrue(layer._mxfp8_gmm_nz_layout)
        self.assertEqual(mock_should_trans_nz.call_args.args[0].shape, (256, 128))
        mock_cast.assert_called_once()
        self.assertEqual(mock_cast.call_args.args[0].shape, (1, 256, 128))
        self.assertEqual(mock_cast.call_args.args[1], 29)
        self.assertEqual(mock_cast.call_args.kwargs["customize_dtype"], torch.float8_e4m3fn)
        weight_ptr = layer.weight.data_ptr()
        scale_ptr = layer.weight_scale.data_ptr()

        for _ in range(2):
            self.scheme.restore_weights_for_rl_loading(layer)
            torch.testing.assert_close(layer.weight.float(), original_weight.float(), rtol=0, atol=0)
            torch.testing.assert_close(layer.weight_scale, original_scale)
            self.assertFalse(layer._mxfp8_gmm_nz_layout)
            self.assertEqual(layer._mxfp8_weight_buf.data_ptr(), weight_ptr)
            self.assertEqual(layer._mxfp8_scale_buf.data_ptr(), scale_ptr)

            original_weight = torch.randn(128, 256).to(torch.float8_e4m3fn)
            original_scale = torch.randint(0, 255, (128, 8), dtype=torch.uint8)
            layer.weight.data.copy_(original_weight)
            layer.weight_scale.data.copy_(original_scale)
            self.scheme.process_weights_after_loading(layer)
            self.assertEqual(layer.weight.data_ptr(), weight_ptr)
            self.assertEqual(layer.weight_scale.data_ptr(), scale_ptr)
            torch.testing.assert_close(layer.weight.squeeze(0).float(), original_weight.T.float(), rtol=0, atol=0)
            torch.testing.assert_close(layer.weight_scale.squeeze(0), original_scale.reshape(128, 4, 2).transpose(0, 1))
        # Reload converts the checkpoint view to ND, then casts the new source
        # back to NZ before copying into the persistent buffer.
        self.assertEqual([call.args[1] for call in mock_cast.call_args_list], [29, 2, 29, 2, 29])

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu")
    def test_single_group_gmm_quantizes_routed_input_on_device(self, mock_torch_npu):
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        quantized = torch.empty(4, 128, dtype=torch.float8_e4m3fn)
        pertoken_scale = torch.empty(4, 2, 2, dtype=torch.uint8)
        mock_torch_npu.npu_dynamic_mx_quant.return_value = (quantized, pertoken_scale)
        output = torch.empty(4, 192, dtype=torch.bfloat16)
        mock_torch_npu.npu_grouped_matmul.return_value = [output]
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.empty(128, 192, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.empty(2, 192, 2, dtype=torch.uint8), requires_grad=False)

        actual = self.scheme.apply_single_group_gmm(layer, x)

        self.assertIs(actual, output)
        mock_torch_npu.npu_dynamic_mx_quant.assert_called_once_with(
            x, dst_type=torch.float8_e4m3fn, scale_alg=self.scheme.dynamic_mx_quant_scale_alg
        )
        kwargs = mock_torch_npu.npu_grouped_matmul.call_args.kwargs
        self.assertIs(kwargs["x"][0], quantized)
        self.assertEqual(kwargs["weight"][0].shape, (1, 128, 192))
        self.assertEqual(kwargs["scale"][0].shape, (1, 2, 192, 2))
        self.assertIs(kwargs["per_token_scale"][0], pertoken_scale)
        self.assertEqual(kwargs["group_list"].tolist(), [4])
        self.assertEqual(kwargs["group_list"].device, quantized.device)
        self.assertEqual(kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(kwargs["split_item"], 2)
        self.assertEqual(kwargs["group_type"], 0)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu")
    def test_single_group_gmm_accepts_prequantized_qkv(self, mock_torch_npu):
        quantized = torch.empty(4, 128, dtype=torch.float8_e4m3fn)
        pertoken_scale = torch.empty(4, 2, 2, dtype=torch.uint8)
        output = torch.empty(4, 192, dtype=torch.bfloat16)
        mock_torch_npu.npu_grouped_matmul.return_value = [output]
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.empty(128, 192, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.empty(2, 192, 2, dtype=torch.uint8), requires_grad=False)

        actual = self.scheme.apply_single_group_gmm(layer, (quantized, pertoken_scale))

        self.assertIs(actual, output)
        mock_torch_npu.npu_dynamic_mx_quant.assert_not_called()
        self.assertEqual(mock_torch_npu.npu_grouped_matmul.call_args.kwargs["output_dtype"], torch.bfloat16)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu")
    def test_single_group_gmm_accepts_prepared_input(self, mock_torch_npu):
        quantized = torch.empty(4, 128, dtype=torch.float8_e4m3fn)
        pertoken_scale = torch.empty(4, 2, 2, dtype=torch.uint8)
        output = torch.empty(4, 192, dtype=torch.float16)
        mock_torch_npu.npu_grouped_matmul.return_value = [output]
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.empty(128, 192, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.empty(2, 192, 2, dtype=torch.uint8), requires_grad=False)

        prepared = PreparedLinearInput(quantized, pertoken_scale, torch.float16)
        actual = self.scheme.apply_single_group_gmm(layer, prepared)

        self.assertIs(actual, output)
        mock_torch_npu.npu_dynamic_mx_quant.assert_not_called()
        self.assertEqual(mock_torch_npu.npu_grouped_matmul.call_args.kwargs["output_dtype"], torch.float16)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu")
    def test_single_group_gmm_accepts_nz_qkv(self, mock_torch_npu):
        quantized = torch.empty(4, 128, dtype=torch.float8_e4m3fn)
        pertoken_scale = torch.empty(4, 2, 2, dtype=torch.uint8)
        output = torch.empty(4, 192, dtype=torch.bfloat16)
        mock_torch_npu.npu_grouped_matmul.return_value = [output]
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.empty(1, 128, 192, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.empty(1, 2, 192, 2, dtype=torch.uint8), requires_grad=False)
        layer._mxfp8_gmm_nz_layout = True

        actual = self.scheme.apply_single_group_gmm(layer, (quantized, pertoken_scale))

        self.assertIs(actual, output)
        mock_torch_npu.npu_dynamic_mx_quant.assert_not_called()
        self.assertEqual(mock_torch_npu.npu_grouped_matmul.call_args.kwargs["output_dtype"], torch.bfloat16)
        kwargs = mock_torch_npu.npu_grouped_matmul.call_args.kwargs
        self.assertIs(kwargs["weight"][0], layer.weight)
        self.assertIs(kwargs["scale"][0], layer.weight_scale)


class TestAscendW8A8MXFP8DSLinearMethod(TestBase):
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mock_vllm.return_value.quant_config.get_name.return_value = ASCEND_QUANTIZATION_METHOD
        mx_profile = allow_mx_weight_format()
        mx_profile.start()
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW8A8MXFP8DSDynamicLinearMethod()

    def test_dsa_wo_a_3d_layout(self):
        group_size = 32
        for n_local_groups, o_lora_rank, hidden in [(1, 4, 64), (1, 128, 1024), (2, 4, 64), (4, 4, 64)]:
            with self.subTest(n_local_groups=n_local_groups, o_lora_rank=o_lora_rank, hidden=hidden):
                self._check_dsa_wo_a_3d_layout(n_local_groups, o_lora_rank, hidden, group_size)

    def _check_dsa_wo_a_3d_layout(self, n_local_groups, o_lora_rank, hidden, group_size):
        output_size = n_local_groups * o_lora_rank
        scale_k_dim = hidden // group_size
        weight = (torch.arange(output_size * hidden) % 256).to(torch.uint8).reshape(output_size, hidden)
        weight = weight.to(torch.float8_e4m3fn)
        scale = (torch.arange(output_size * scale_k_dim) % 256).to(torch.uint8).reshape(output_size, scale_k_dim)
        expected_weight = weight.reshape(n_local_groups, o_lora_rank, hidden).transpose(1, 2).contiguous()
        expected_scale = scale.reshape(n_local_groups, o_lora_rank, scale_k_dim // 2, 2).transpose(1, 2).contiguous()

        layer = nn.Module()
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(scale.clone(), requires_grad=False)
        layer.prefix = "model.layers.0.attn.wo_a"

        self.scheme.o_lora_rank = o_lora_rank
        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.shape, (n_local_groups, hidden, o_lora_rank))
        self.assertEqual(layer.weight_scale.shape, (n_local_groups, scale_k_dim // 2, o_lora_rank, 2))
        self.assertTrue(layer.weight.data.is_contiguous())
        self.assertTrue(layer.weight_scale.data.is_contiguous())
        torch.testing.assert_close(layer.weight.float(), expected_weight.float(), rtol=0, atol=0)
        torch.testing.assert_close(layer.weight_scale, expected_scale)

    def test_wo_cold_load_does_not_write_back_to_checkpoint_storage(self):
        self.scheme.o_lora_rank = 4
        for name in ("wo_a", "wo_b"):
            with self.subTest(name=name):
                layer = nn.Module()
                layer.prefix = f"model.layers.0.self_attn.{name}"
                weight = torch.arange(8 * 128).reshape(8, 128).remainder(32).to(torch.float8_e4m3fn)
                scale = torch.arange(32, dtype=torch.uint8).reshape(8, 4)
                layer.weight = nn.Parameter(weight, requires_grad=False)
                layer.weight_scale = nn.Parameter(scale, requires_grad=False)

                self.scheme.process_weights_after_loading(layer)

                # Both transposes require contiguous copies for these shapes.
                self.assertNotEqual(layer.weight.data_ptr(), weight.data_ptr())
                self.assertNotEqual(layer.weight_scale.data_ptr(), scale.data_ptr())

    def test_wq_a_keeps_transposed_checkpoint_views(self):
        layer = nn.Module()
        layer.prefix = "model.layers.0.self_attn.wq_a"
        weight = torch.zeros(8, 128, dtype=torch.float8_e4m3fn)
        scale = torch.arange(32, dtype=torch.uint8).reshape(8, 4)
        layer.weight = nn.Parameter(weight, requires_grad=False)
        layer.weight_scale = nn.Parameter(scale, requires_grad=False)

        self.scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.data_ptr(), weight.data_ptr())
        self.assertEqual(layer.weight_scale.data_ptr(), scale.data_ptr())
        torch.testing.assert_close(layer.weight.float(), weight.T.float())
        torch.testing.assert_close(layer.weight_scale, scale.reshape(8, 2, 2).transpose(0, 1))

    @patch.dict("os.environ", {"VLLM_RELOAD_MODE": "direct"})
    def test_wo_a_direct_reload_reuses_captured_storage(self):
        for hidden in (64, 96, 128):
            with self.subTest(hidden=hidden):
                layer = nn.Module()
                layer.prefix = "model.layers.0.self_attn.wo_a"
                self.scheme.o_lora_rank = 4
                weight = torch.arange(8 * hidden).reshape(8, hidden).remainder(32).to(torch.float8_e4m3fn)
                scale = torch.arange(8 * (hidden // 32), dtype=torch.uint8).reshape(8, -1)
                layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
                layer.weight_scale = nn.Parameter(scale.clone(), requires_grad=False)
                record_checkpoint_layout(layer)
                self.scheme.process_weights_after_loading(layer)
                pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())

                # Direct reload writes checkpoint-layout bytes into the inference storage.
                new_weight = (-weight.float()).to(weight.dtype)
                new_scale = scale + 1
                begin_direct_reload(layer)
                layer.weight.data.copy_(new_weight)
                layer.weight_scale.data.copy_(new_scale)
                del layer._already_called_process_weights_after_loading
                self.scheme.process_weights_after_loading(layer)
                self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)
                expected_weight = new_weight.reshape(2, 4, hidden).transpose(1, 2)
                padded = torch.nn.functional.pad(new_scale, (0, new_scale.shape[1] % 2))
                expected_scale = padded.reshape(2, 4, -1, 2).transpose(1, 2)
                torch.testing.assert_close(layer.weight.float(), expected_weight.float())
                torch.testing.assert_close(layer.weight_scale, expected_scale)

    @patch.dict("os.environ", {"VLLM_RELOAD_MODE": "direct"})
    def test_wo_b_direct_reload_reuses_captured_storage(self):
        for groups in (2, 3):
            with self.subTest(groups=groups):
                self._check_wo_b_direct_reload(groups)

    def _check_wo_b_direct_reload(self, groups):
        layer = nn.Module()
        layer.prefix = "model.layers.0.self_attn.wo_b"
        output_size, hidden = 8, groups * self.scheme.group_size
        weight = torch.arange(output_size * hidden).reshape(output_size, hidden).remainder(32).to(torch.float8_e4m3fn)
        scale = torch.arange(output_size * groups, dtype=torch.uint8).reshape(output_size, groups)
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(scale.clone(), requires_grad=False)
        record_checkpoint_layout(layer)
        self.scheme.process_weights_after_loading(layer)
        pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())

        new_weight = (-weight.float()).to(weight.dtype)
        new_scale = scale + 1
        begin_direct_reload(layer)
        layer.weight.data.copy_(new_weight)
        layer.weight_scale.data.copy_(new_scale)
        # finish_direct_reload clears this guard before rerunning post-load processing.
        del layer._already_called_process_weights_after_loading
        self.scheme.process_weights_after_loading(layer)

        self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)
        self.assertTrue(layer.weight.is_contiguous())
        self.assertTrue(layer.weight_scale.is_contiguous())
        torch.testing.assert_close(layer.weight.float(), new_weight.T.float())
        padded = torch.nn.functional.pad(new_scale, (0, groups % 2))
        torch.testing.assert_close(layer.weight_scale, padded.reshape(output_size, -1, 2).transpose(0, 1))

    def test_wo_b_prefetch_offload_releases_cold_start_storage(self):
        layer = nn.Module()
        layer.prefix = "model.layers.0.self_attn.wo_b"
        layer.weight = nn.Parameter(torch.ones(8, 64).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.zeros(8, 2, dtype=torch.uint8), requires_grad=False)

        # Only wo_b.weight is selected for prefetch offload. Emulate its device
        # transfer with a CPU clone and let the real loading context copy it back.
        with (
            patch.object(layer, "named_parameters", return_value=[("weight", layer.weight)]),
            patch.object(torch.Tensor, "to", lambda tensor, device: tensor.clone()),
            patch("vllm.model_executor.model_loader.utils.is_pin_memory_available", return_value=False),
            device_loading_context(layer, torch.device("cuda")),
        ):
            self.scheme.process_weights_after_loading(layer)
            temporary_storage = StorageWeakRef(layer.weight.untyped_storage())
        self.assertTrue(temporary_storage.expired())

    def test_wo_a_manual_reload_round_trip(self):
        self.scheme.o_lora_rank = 4
        for groups in (2, 3):
            with self.subTest(groups=groups):
                hidden = groups * self.scheme.group_size
                weight = torch.arange(8 * hidden).reshape(8, hidden).remainder(32).to(torch.float8_e4m3fn)
                scale = torch.arange(8 * groups, dtype=torch.uint8).reshape(8, groups)
                layer = nn.Module()
                layer.prefix = "model.layers.0.self_attn.wo_a"
                layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
                layer.weight_scale = nn.Parameter(scale.clone(), requires_grad=False)
                self.scheme.process_weights_after_loading(layer)
                pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())

                self.assertFalse(hasattr(layer, "_mxfp8_restore_buffers"))
                self.scheme.restore_weights_for_rl_loading(layer)
                self.assertFalse(layer._already_called_process_weights_after_loading)
                torch.testing.assert_close(layer.weight.float(), weight.float())
                torch.testing.assert_close(layer.weight_scale, scale)

                new_weight = (-weight.float()).to(weight.dtype)
                new_scale = scale + 1
                layer.weight.data.copy_(new_weight)
                layer.weight_scale.data.copy_(new_scale)
                self.scheme.process_weights_after_loading(layer)
                self.scheme.process_weights_after_loading(layer)
                padded_scale = torch.nn.functional.pad(new_scale, (0, groups % 2))
                self.assertFalse(hasattr(layer, "_mxfp8_restore_buffers"))
                expected_weight = new_weight.float().reshape(2, 4, hidden).transpose(1, 2)
                torch.testing.assert_close(layer.weight.float(), expected_weight)
                torch.testing.assert_close(layer.weight_scale, padded_scale.reshape(2, 4, -1, 2).transpose(1, 2))
                self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)

    def test_wo_b_manual_reload_round_trip(self):
        for groups in (3, 4):
            with self.subTest(groups=groups):
                self._check_wo_b_manual_reload(groups)

    def _check_wo_b_manual_reload(self, groups):
        layer = nn.Module()
        layer.prefix = "model.layers.0.self_attn.wo_b"
        hidden = groups * self.scheme.group_size
        weight = torch.arange(8 * hidden).reshape(8, hidden).remainder(31).to(torch.float8_e4m3fn)
        scale = torch.arange(8 * groups, dtype=torch.uint8).reshape(8, groups)
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(scale.clone(), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())

        self.scheme.restore_weights_for_rl_loading(layer)
        self.scheme.restore_weights_for_rl_loading(layer)
        torch.testing.assert_close(layer.weight.float(), weight.float())
        torch.testing.assert_close(layer.weight_scale, scale)
        self.assertFalse(layer._already_called_process_weights_after_loading)

        new_weight = (-weight.float()).to(weight.dtype)
        new_scale = scale + 1
        layer.weight.data.copy_(new_weight)
        layer.weight_scale.data.copy_(new_scale)
        self.scheme.process_weights_after_loading(layer)
        self.scheme.process_weights_after_loading(layer)
        self.assertTrue(layer._already_called_process_weights_after_loading)
        self.assertFalse(hasattr(layer, "_mxfp8_restore_buffers"))
        self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)
        self.assertTrue(layer.weight.is_contiguous())
        self.assertTrue(layer.weight_scale.is_contiguous())
        torch.testing.assert_close(layer.weight.float(), new_weight.T.float())
        padded = torch.nn.functional.pad(new_scale, (0, groups % 2))
        torch.testing.assert_close(layer.weight_scale, padded.reshape(8, -1, 2).transpose(0, 1))

    def test_wo_a_reload_rejects_changed_scale_groups(self):
        self.scheme.o_lora_rank = 4
        layer = nn.Module()
        layer.prefix = "model.layers.0.self_attn.wo_a"
        layer.weight = nn.Parameter(torch.zeros(8, 96).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.zeros(8, 3, dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        self.scheme.restore_weights_for_rl_loading(layer)

        # Three and four raw scale groups both pack into two pairs.
        layer.weight_scale.data = torch.zeros(8, 4, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "checkpoint shapes changed"):
            self.scheme.process_weights_after_loading(layer)
        self.assertEqual(tuple(layer.weight_scale.shape), (8, 4))

    def test_wo_a_manual_restore_rejects_missing_checkpoint_shapes(self):
        self.scheme.o_lora_rank = 4
        layer = nn.Module()
        layer.prefix = "model.layers.0.self_attn.wo_a"
        layer.weight = nn.Parameter(torch.zeros(8, 96).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.zeros(8, 3, dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        del layer._mxfp8_original_shapes

        with self.assertRaisesRegex(RuntimeError, "missing original checkpoint shapes"):
            self.scheme.restore_weights_for_rl_loading(layer)

    def test_wo_b_reload_rejects_cross_device_scale_before_copy(self):
        layer = nn.Module()
        layer.prefix = "model.layers.0.self_attn.wo_b"
        weight = torch.arange(8 * 64).reshape(8, 64).remainder(32).to(torch.float8_e4m3fn)
        layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.zeros(8, 2, dtype=torch.uint8), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        captured_weight = layer.weight.detach()

        # Reject the mismatched scale before touching the original weight storage.
        self.scheme.restore_weights_for_rl_loading(layer)
        layer.weight.data.zero_()
        layer.weight_scale = nn.Parameter(torch.empty(8, 2, dtype=torch.uint8, device="meta"), requires_grad=False)
        original_shape = layer.weight.shape
        with self.assertRaisesRegex(RuntimeError, "must be on the same device"):
            self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.shape, original_shape)
        torch.testing.assert_close(captured_weight.float(), weight.T.float(), rtol=0, atol=0)

    def test_output_sharded_full_weight_prefill_gather(self):
        # Two PCP ranks. 3D wo_a groups live on dim 0 after post-processing, so
        # a dim-1 gather would expand K ([1, 64, 4] -> [1, 128, 4]) instead of
        # reconstructing groups ([2, 64, 4]).
        hidden = 64
        local_output = 4
        layers = [self._processed_output_sharded_layer(hidden, local_output, rank) for rank in range(2)]
        gather_specs, _, shard_axis = self.scheme._get_weight_switch_specs(
            layers[0],
            WeightSwitchConfig(group=object(), world_size=2, rank=0),
        )
        self.assertEqual(shard_axis, "output")
        self.assertEqual([spec.gather_dim for spec in gather_specs], [0, 0])

        local_weights = [layer.weight.detach().clone() for layer in layers]
        local_scales = [layer.weight_scale.detach().clone() for layer in layers]
        self._gather_two_rank_full_weights(layers)

        self.assertEqual(tuple(layers[0].weight.shape), (2, hidden, local_output))
        self.assertEqual(tuple(layers[0].weight_scale.shape), (2, 1, local_output, 2))
        torch.testing.assert_close(
            layers[0].weight.float(),
            torch.cat(local_weights, dim=0).float(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(layers[0].weight_scale, torch.cat(local_scales, dim=0))

    def _processed_output_sharded_layer(self, hidden, local_output, rank):
        weight = (torch.arange(local_output * hidden) + rank * 17) % 256
        weight = weight.to(torch.uint8).reshape(local_output, hidden).to(torch.float8_e4m3fn)
        scale_k = hidden // self.scheme.group_size
        scale = (torch.arange(local_output * scale_k) + rank * 17) % 256
        scale = scale.to(torch.uint8).reshape(local_output, scale_k)
        layer = nn.Module()
        layer.weight = nn.Parameter(weight, requires_grad=False)
        layer.weight_scale = nn.Parameter(scale, requires_grad=False)
        layer.input_size = hidden
        layer.input_size_per_partition = hidden
        layer.output_size = local_output * 2
        layer.output_size_per_partition = local_output
        layer.prefix = "model.layers.0.attn.wo_a"
        self.scheme.o_lora_rank = local_output
        self.scheme.process_weights_after_loading(layer)
        return layer

    def _gather_two_rank_full_weights(self, layers):
        config = WeightSwitchConfig(group=object(), world_size=len(layers), rank=0)
        states = [self.scheme.enable_weight_switch(layer, config) for layer in layers]
        for name in ("weight", "weight_scale"):
            gathered = torch.cat([state.gather_parts[name].gather_input for state in states], dim=0)
            states[0].gather_parts[name].gather_output.copy_(gathered)
        self.scheme.switch_weight(layers[0], states[0], use_full_weight=True)

    def test_process_weights_uses_checkpoint_block_size(self):
        for block_size, output_size, input_size in ((32, 64, 64), (128, 256, 256)):
            scheme = object.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
            scheme.quant_method = None
            scheme.block_size = block_size
            scheme.group_size = 32
            layer = nn.Module()
            layer.weight = nn.Parameter(
                torch.zeros(output_size, input_size, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            layer.weight_scale = nn.Parameter(
                torch.ones(
                    output_size // block_size,
                    input_size // block_size,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            layer.prefix = "model.layers.0.mlp.shared_experts.gate_up_proj"

            scheme.process_weights_after_loading(layer)

            self.assertEqual(layer.weight.shape, (input_size, output_size))
            self.assertEqual(
                layer.weight_scale.shape,
                (input_size // scheme.group_size // 2, output_size, 2),
            )


class TestAscendW8A8MXFP8MoEMethod(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 256

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def setUp(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        mx_profile = allow_mx_weight_format()
        mx_profile.start()
        self.addCleanup(mx_profile.stop)
        self.scheme = AscendW8A8MXFP8DynamicFusedMoEMethod()
        self.scheme.use_expert_weight_list = True
        nz_config = patch("vllm_ascend.utils.get_ascend_config", return_value=SimpleNamespace(weight_nz_mode=1))
        self.addCleanup(nz_config.stop)
        nz_config.start()
        format_cast = patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone())
        self.addCleanup(format_cast.stop)
        format_cast.start()
        mega_moe = patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.use_cann_megamoe", return_value=False)
        self.addCleanup(mega_moe.stop)
        mega_moe.start()

    def test_expert_lists_follow_upstream_eplb_configuration(self):
        for enable_eplb in (False, True):
            expected = enable_eplb
            with self.subTest(enable_eplb=enable_eplb):
                config = create_mock_vllm_config()
                config.parallel_config.enable_eplb = enable_eplb
                with (
                    patch(
                        "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
                        return_value=config,
                    ),
                    allow_mx_weight_format(),
                ):
                    scheme = AscendW8A8MXFP8DynamicFusedMoEMethod()
                self.assertEqual(scheme.use_expert_weight_list, expected)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_non_eplb_keeps_batched_weights_and_stable_reload_buffers(self, mock_vllm):
        self.scheme.use_expert_weight_list = False
        names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        for nz_enabled in (False, True):
            with (
                self.subTest(nz_enabled=nz_enabled),
                patch("vllm_ascend.utils._should_trans_nz", return_value=nz_enabled),
            ):
                layer = create_mxfp_moe_layer(
                    num_experts=self.num_experts,
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size,
                )
                loaded = {name: getattr(layer, name).detach().clone() for name in names}
                self.scheme.process_weights_after_loading(layer)
                captured = {name: getattr(layer, name).data for name in names}
                pointers = {name: tensor.data_ptr() for name, tensor in captured.items()}
                for name in names:
                    self.assertFalse(hasattr(layer, f"{name}_list"))
                    weights = self.scheme._get_weights(layer, name)
                    self.assertEqual(len(weights), 1)
                    self.assertIs(weights[0], getattr(layer, name))
                fused = self.scheme.get_fused_mc2_weights(layer)
                self.assertIs(fused.w1, layer.w13_weight)
                self.assertIs(fused.w2_scale, layer.w2_weight_scale)
                for _ in range(3):
                    self.scheme.restore_weights_for_rl_loading(layer)
                    for name in names:
                        parameter = getattr(layer, name)
                        torch.testing.assert_close(parameter.float(), loaded[name].float(), rtol=0, atol=0)
                        loaded[name] = torch.randint(0, 16, parameter.shape, dtype=torch.uint8).to(parameter.dtype)
                        parameter.data.copy_(loaded[name])
                    self.scheme.process_weights_after_loading(layer)
                    for name in names:
                        actual = getattr(layer, name)
                        self.assertEqual(actual.data_ptr(), pointers[name])
                        expected = loaded[name]
                        if name.endswith("scale"):
                            groups, channels, scale_size = expected.shape
                            expected = expected.reshape(groups, channels, scale_size // 2, 2)
                        expected = expected.transpose(1, 2)
                        torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)
                        torch.testing.assert_close(captured[name].float(), expected.float(), rtol=0, atol=0)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_non_eplb_batched_weights_allow_more_than_128_experts(self, mock_vllm):
        self.scheme.use_expert_weight_list = False
        layer = create_mxfp_moe_layer(num_experts=129, hidden_size=64, intermediate_size=64)
        self.scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.shape[0], 129)
        self.assertFalse(hasattr(layer, "w13_weight_list"))

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_non_eplb_preserves_mega_moe_expert_lists(self, mock_vllm):
        self.scheme.use_expert_weight_list = False
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
        )
        original = layer.w13_weight.detach().clone()
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.use_cann_megamoe", return_value=True):
            self.scheme.process_weights_after_loading(layer)
        self.assertFalse(hasattr(layer, "w13_weight_list"))
        weights = self.scheme.get_fused_mc2_weights(layer)
        self.assertIs(weights.w1, layer.cann_mega_moe_w13_weight_list)
        self.assertEqual(weights.w1[0].shape, original.shape[1:])
        for actual, expected in zip(weights.w1, original):
            torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)
        self.scheme.restore_weights_for_rl_loading(layer)
        torch.testing.assert_close(layer.w13_weight.float(), original.float(), rtol=0, atol=0)

    def test_modelopt_config_defaults_group_size(self):
        vllm_config = create_mock_vllm_config()
        vllm_config.quant_config = SimpleNamespace()
        with (
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
                return_value=vllm_config,
            ),
            allow_mx_weight_format(),
        ):
            scheme = AscendW8A8MXFP8DynamicFusedMoEMethod()

        self.assertEqual(scheme.group_size, 32)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_mega_moe_uses_non_transposed_per_expert_payload(self, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
        )
        names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        loader = object()
        orig_params = {name: getattr(layer, name) for name in names}
        for param in orig_params.values():
            param.weight_loader = loader
        originals = [getattr(layer, name).detach().clone() for name in names]
        with (
            patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.use_cann_megamoe", return_value=True),
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8._per_expert_nz_weights",
                wraps=_per_expert_nz_weights,
            ) as nz_weights,
            patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8._EXTRA_CTX") as context,
        ):
            self.scheme.process_weights_after_loading(layer)
            context.use_mega_moe = True
            weights = self.scheme.get_fused_mc2_weights(layer)
            weight_views = self.scheme.get_eplb_weight_views(layer)
        self.assertFalse(hasattr(layer, "_mxfp8_moe_parameters"))
        self.assertEqual(kernel_parameters(layer), {})
        for name, original, experts in zip(
            names, originals, (weights.w1, weights.w2, weights.w1_scale, weights.w2_scale)
        ):
            with self.subTest(name=name):
                kept = getattr(layer, name)
                self.assertIs(kept, orig_params[name])
                self.assertIs(kept.weight_loader, loader)
                self.assertEqual(kept.numel(), 0)
                self.assertEqual(kept.untyped_storage().nbytes(), 0)
                self.assertIsNone(get_live_param(layer, name))
                self.assertEqual(len(experts), self.num_experts)
                if name.endswith("scale"):
                    groups, channels, scale_size = original.shape
                    expected_tensor = original.reshape(groups, channels, scale_size // 2, 2)
                else:
                    expected_tensor = original
                for expert, expected in zip(experts, expected_tensor.unbind(0)):
                    if name.endswith("scale"):
                        expected = expected.reshape(expected.shape[0], -1, 2).view(torch.float8_e8m0fnu)
                        self.assertEqual(expert.shape[-1], 2)
                    self.assertEqual(expert.dtype, expected.dtype)
                    self.assertTrue(expert.is_contiguous())
                    if name.endswith("scale"):
                        torch.testing.assert_close(expert.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
                    else:
                        torch.testing.assert_close(expert.float(), expected.float(), rtol=0, atol=0)
        self.scheme.process_weights_after_loading(layer)
        # The MegaMoe branch must hand the shared NZ helper the non-transposed
        # (E, N, K) checkpoint payloads, in w13/w2 order.
        self.assertEqual(nz_weights.call_count, 2)
        for call, original in zip(nz_weights.call_args_list, originals[:2]):
            torch.testing.assert_close(call.args[0].float(), original.float(), rtol=0, atol=0)
        self.assertIs(layer.cann_mega_moe_w13_weight_list, weights.w1)
        self._check_eplb_weight_views(weight_views, weights)

    def _check_eplb_weight_views(self, views, weights):
        for view, experts in zip(views[:2], (weights.w1, weights.w2), strict=True):
            for tensor, expert in zip(view, experts, strict=True):
                self.assertIs(tensor, expert)
            # Gloo allocates receive buffers from the registered byte views.
            buffer = torch.empty_like(view.view(torch.uint8))
            self.assertEqual(buffer.nz_cast_spec.cast_kwargs(), {"customize_dtype": torch.float8_e4m3fn})
        self.assertIs(views[2], weights.w1_scale)
        self.assertIs(views[3], weights.w2_scale)

    def test_per_expert_nz_weights_casts_each_npu_expert(self):
        npu_clone = Mock()
        npu_clone.device.type = "npu"
        npu_expert = Mock()
        npu_expert.device.type = "npu"
        npu_expert.clone.return_value = npu_clone
        cpu_expert = torch.zeros(4, 8, dtype=torch.float8_e4m3fn)
        batched = Mock()
        batched.unbind.return_value = [npu_expert, cpu_expert]
        cast_spec = Mock()
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.mxfp8_nz", return_value=cast_spec):
            weight_list = _per_expert_nz_weights(batched)
        batched.unbind.assert_called_once_with(dim=0)
        # The in-place NZ cast must run on a clone, never on the storage view
        # returned by unbind(): npu_format_cast cannot resize a non-zero
        # storage_offset view and fails with setStorage "out of bounds".
        cast_spec.cast_.assert_called_once_with(npu_clone)
        self.assertIs(weight_list[0], npu_clone)
        self.assertIsNot(weight_list[0], npu_expert)
        self.assertIsNot(weight_list[1], cpu_expert)
        torch.testing.assert_close(weight_list[1], cpu_expert)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.use_cann_megamoe", return_value=True)
    def test_megamoe_eplb_updates_compute_weights_in_place(self, _mock_use_megamoe, mock_vllm):
        mock_vllm.return_value = create_mock_vllm_config()
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
        )
        self.scheme.process_weights_after_loading(layer)
        layer.quant_method = self.scheme
        layer.local_num_experts = self.num_experts
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8._EXTRA_CTX") as context:
            context.use_mega_moe = True
            weights = self.scheme.get_fused_mc2_weights(layer)
        registered = [
            weight.view(torch.uint8) if weight.element_size() == 1 else weight
            for weight in AscendRoutedExperts.get_expert_weights(layer)
        ]
        self.assertEqual(len(registered), 4)
        for eplb_weights, compute_weights in zip(
            registered, (weights.w1, weights.w2, weights.w1_scale, weights.w2_scale)
        ):
            self.assertEqual(len(eplb_weights), self.num_experts)
            captured_weights = list(compute_weights)
            expected_bytes = [weight.view(torch.uint8).clone() for weight in reversed(compute_weights)]
            for destination, source in zip(eplb_weights, expected_bytes):
                destination.copy_(source)
            for actual, captured, expected in zip(compute_weights, captured_weights, expected_bytes):
                self.assertIs(actual, captured)
                torch.testing.assert_close(actual.view(torch.uint8), expected, rtol=0, atol=0)

    def test_get_weight_various_expert_counts(self):
        for num_experts in [4, 8, 16]:
            result = self.scheme.get_weight(num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16)
            self.assertEqual(result["w13_weight"].shape[0], num_experts)
            self.assertEqual(result["w2_weight"].dtype, torch.float8_e4m3fn)

    def test_get_dynamic_quant_param_dtype_uint8(self):
        result = self.scheme.get_dynamic_quant_param(
            self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16
        )
        self.assertEqual(result["w13_weight_scale"].shape, (8, 512, 4))
        self.assertEqual(result["w2_weight_scale"].dtype, torch.uint8)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_process_weights_stores_original_shapes(self, mock_vllm):
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        orig_w13 = layer.w13_weight
        original_shape = orig_w13.shape
        self.scheme.process_weights_after_loading(layer)
        self.assertTrue(hasattr(layer, "_mxfp8_original_shapes"))
        self.assertIn("w13_weight", layer._mxfp8_original_shapes)
        self.assertIs(layer.w13_weight, orig_w13)
        self.assertEqual(layer.w13_weight.numel(), 0)
        self.assertIsNone(get_live_param(layer, "w13_weight"))
        self.assertEqual(len(layer.w13_weight_list), self.num_experts)
        self.assertEqual(layer.w13_weight_list[0].shape, (original_shape[2], original_shape[1]))
        self.assertTrue(all(weight.is_contiguous() for weight in layer.w13_weight_list))
        self.assertTrue(all(weight.is_contiguous() for weight in layer.w2_weight_list))
        self.assertTrue(all(scale.is_contiguous() for scale in layer.w13_weight_scale_list))
        self.assertTrue(all(scale.is_contiguous() for scale in layer.w2_weight_scale_list))

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_weight_accessors_use_unified_expert_lists(self, mock_vllm):
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        self.scheme.process_weights_after_loading(layer)
        weight_views = self.scheme.get_eplb_weight_views(layer)
        fused_weights = self.scheme.get_fused_mc2_weights(layer)
        self.assertTrue(self.scheme.supports_eplb)
        self._check_eplb_weight_views(weight_views, fused_weights)
        self.assertIs(fused_weights.w1, layer.w13_weight_list)
        self.assertIs(fused_weights.w2, layer.w2_weight_list)
        self.assertIs(fused_weights.w1_scale, layer.w13_weight_scale_list)
        self.assertIs(fused_weights.w2_scale, layer.w2_weight_scale_list)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_moe_buffer_data_ptr_stable_across_reloads(self, mock_vllm):
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        loaded = {name: getattr(layer, name).data.clone() for name in names}
        self.scheme.process_weights_after_loading(layer)
        captured = {name: list(getattr(layer, f"{name}_list")) for name in names}
        pointers = {name: [tensor.data_ptr() for tensor in tensors] for name, tensors in captured.items()}
        for _ in range(3):
            self.scheme.restore_weights_for_rl_loading(layer)
            for name in names:
                torch.testing.assert_close(getattr(layer, name).float(), loaded[name].float(), rtol=0, atol=0)
            loaded = {}
            for name in names:
                parameter = getattr(layer, name)
                loaded[name] = torch.randint(0, 16, parameter.shape, dtype=torch.uint8).to(parameter.dtype)
                parameter.data.copy_(loaded[name])
            self.scheme.process_weights_after_loading(layer)
            for name in names:
                tensors = getattr(layer, f"{name}_list")
                self.assertEqual([tensor.data_ptr() for tensor in tensors], pointers[name])
                expected = loaded[name]
                if name.endswith("_scale"):
                    groups, channels, scale_size = expected.shape
                    expected = expected.reshape(groups, channels, scale_size // 2, 2)
                expected = expected.transpose(1, 2)
                for tensor, expected_expert, captured_tensor in zip(tensors, expected, captured[name]):
                    if name.endswith("_scale"):
                        torch.testing.assert_close(
                            tensor.view(torch.uint8), expected_expert.view(torch.uint8), rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            captured_tensor.view(torch.uint8), expected_expert.view(torch.uint8), rtol=0, atol=0
                        )
                    else:
                        torch.testing.assert_close(tensor.float(), expected_expert.float(), rtol=0, atol=0)
                        torch.testing.assert_close(captured_tensor.float(), expected_expert.float(), rtol=0, atol=0)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    def test_restore_weights_for_rl_loading(self, mock_vllm):
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        orig_w13 = layer.w13_weight
        loader = object()
        orig_w13.weight_loader = loader
        original_w13_shape = orig_w13.shape
        self.scheme.process_weights_after_loading(layer)
        self.assertIs(layer.w13_weight, orig_w13)
        self.assertEqual(layer.w13_weight.numel(), 0)
        self.assertIsNone(get_live_param(layer, "w13_weight"))
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertIs(layer.w13_weight, orig_w13)
        self.assertIs(layer.w13_weight.weight_loader, loader)
        self.assertEqual(layer.w13_weight.shape, original_w13_shape)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8._EXTRA_CTX")
    def test_apply_full_params(self, mock_ctx, mock_vllm):
        tokens = 4
        layer = create_mxfp_moe_layer(
            num_experts=self.num_experts, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )
        self.scheme.process_weights_after_loading(layer)
        layer.swiglu_limit = 1000000
        x = torch.randn(tokens, self.hidden_size, dtype=torch.bfloat16)
        topk_weights = torch.randn(tokens, 2)
        topk_ids = torch.randint(0, self.num_experts, (tokens, 2))
        layer.activation = "silu"
        layer.ascend_pertoken_scale = torch.randn(tokens)
        layer.apply_router_weight_on_input = True
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.ascend_mc2_mask = None
        layer.swiglu_alpha = 1.0
        layer.swiglu_beta = 0.0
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
        fused_input = mock_comm.fused_experts.call_args.kwargs["fused_experts_input"]
        expanded_x = x.repeat_interleave(topk_ids.shape[1], dim=0)
        mlp_input = build_mlp_compute_input(
            fused_experts_input=fused_input,
            token_dispatch_output=MoETokenDispatchOutput(
                hidden_states=expanded_x,
                group_list=torch.ones(self.num_experts, dtype=torch.int64),
                group_list_type=1,
                dynamic_scale=None,
                topk_scales=None,
                combine_metadata=SimpleNamespace(),
            ),
            use_fusion_ops=False,
        )
        output = torch.randn(expanded_x.shape[0], 2 * self.intermediate_size, dtype=torch.bfloat16)
        with (
            patch.object(
                self.scheme, "_quant_hidden_states", return_value=(expanded_x, torch.ones(expanded_x.shape[0]))
            ),
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu.npu_grouped_matmul",
                return_value=[output],
                create=True,
            ) as grouped_matmul,
        ):
            result = self.scheme.apply_gmm1(mlp_input)

        self.assertIs(result, output)
        self.assertIs(grouped_matmul.call_args.kwargs["weight"], layer.w13_weight_list)
        self.assertIs(grouped_matmul.call_args.kwargs["scale"], layer.w13_weight_scale_list)

    def _make_swiglu_oai_compute_input(
        self,
        num_tokens: int,
        num_experts: int = 2,
        *,
        layer: nn.Module | None = None,
        swiglu_limit: float = 7.0,
    ):
        if layer is None:
            layer = nn.Module()
            layer.w13_weight = nn.Parameter(
                torch.empty((num_experts, 128, 128), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            layer.w13_weight_scale = nn.Parameter(
                torch.empty((num_experts, 2, 128, 2), dtype=torch.uint8), requires_grad=False
            )
        return SimpleNamespace(
            hidden_states=torch.empty((num_tokens, 128), dtype=torch.bfloat16),
            dynamic_scale=None,
            layer=layer,
            activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            group_list=torch.tensor([num_tokens // num_experts] * num_experts, dtype=torch.int64),
            group_list_type=1,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
        )

    def test_swiglu_oai_fusion_prepares_ready_flag_and_routes_above_threshold(self):
        for eplb in (False, True):
            with self.subTest(eplb=eplb):
                self._check_swiglu_oai_fusion(eplb)

    def _check_swiglu_oai_fusion(self, eplb):
        self.scheme.use_expert_weight_list = eplb
        self.scheme._dynamic_mx_quant_scale_alg = DynamicMXQuantScaleAlg.CEIL
        config = create_mock_vllm_config()
        config.parallel_config.enable_eplb = eplb
        config.lora_config = None
        layer = create_mxfp_moe_layer(num_experts=2, hidden_size=128, intermediate_size=64)
        with (
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
                return_value=config,
            ),
            patch("vllm_ascend.utils._should_trans_nz", return_value=True),
            patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.is_internal_npu_format", return_value=True),
            patch(
                "vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg",
                return_value=DynamicMXQuantScaleAlg.CEIL,
            ),
            patch("vllm_ascend.quantization.utils.enable_custom_op", return_value=True),
        ):
            self.scheme.process_weights_after_loading(layer)

        self.assertTrue(self.scheme._swiglu_oai_weight_ready)

        mlp_compute_input = self._make_swiglu_oai_compute_input(num_tokens=2 * 513, num_experts=2, layer=layer)
        quant_hidden = torch.empty((2 * 513, 128), dtype=torch.float8_e4m3fn)
        pertoken_scale = torch.empty((2 * 513, 2, 2), dtype=torch.uint8)
        expected_out = torch.empty((2 * 513, 64), dtype=torch.float8_e4m3fn)
        expected_scale = torch.empty((2 * 513, 1, 2), dtype=torch.uint8)
        fused_op = Mock(return_value=(expected_out, expected_scale))
        with (
            patch.object(self.scheme, "_quant_hidden_states", return_value=(quant_hidden, pertoken_scale)),
            patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.dispose_tensor") as mock_dispose,
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.maybe_normalize_mxfp_scale_layout",
                side_effect=lambda scale: scale,
            ),
            patch.object(torch.ops._C_ascend, "gmm_swiglu_oai_mx_quant", create=True, new=fused_op),
        ):
            out, out_scale = self.scheme.apply_gmm1_act_quant(mlp_compute_input)

        self.assertIs(out, expected_out)
        self.assertIs(out_scale, expected_scale)
        fused_op.assert_called_once_with(
            quant_hidden,
            layer.w13_weight_list if eplb else [layer.w13_weight],
            layer.w13_weight_scale_list if eplb else [layer.w13_weight_scale],
            pertoken_scale,
            mlp_compute_input.group_list,
            1,
            7.0,
            1.702,
            1.0,
        )
        mock_dispose.assert_called_once_with(mlp_compute_input.hidden_states)

        # RL restore must clear the cached ready flag before converting weights back to ND,
        # and re-running process_weights_after_loading must recompute it.
        self.scheme.restore_weights_for_rl_loading(layer)
        self.assertFalse(self.scheme._swiglu_oai_weight_ready)
        with (
            patch(
                "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
                return_value=config,
            ),
            patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.is_internal_npu_format", return_value=True),
            patch(
                "vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg",
                return_value=DynamicMXQuantScaleAlg.CEIL,
            ),
            patch("vllm_ascend.quantization.utils.enable_custom_op", return_value=True),
        ):
            self.scheme.process_weights_after_loading(layer)
        self.assertTrue(self.scheme._swiglu_oai_weight_ready)

    def test_swiglu_oai_fusion_falls_back_when_unready_invalid_attrs_or_below_threshold(self):
        self.scheme._dynamic_mx_quant_scale_alg = DynamicMXQuantScaleAlg.CEIL
        fallback_cases = (
            ("lora", False, DynamicMXQuantScaleAlg.CEIL, True),
            ("eplb_nd_weight", True, DynamicMXQuantScaleAlg.CEIL, False),
            ("non_ceil", False, DynamicMXQuantScaleAlg.MAX_EXPONENT, True),
            ("nd_weight", False, DynamicMXQuantScaleAlg.CEIL, False),
        )
        for name, enable_eplb, scale_alg, internal_fmt in fallback_cases:
            with self.subTest(case=name):
                config = create_mock_vllm_config()
                config.parallel_config.enable_eplb = enable_eplb
                self.scheme.use_expert_weight_list = enable_eplb
                config.lora_config = Mock() if name == "lora" else None
                layer = create_mxfp_moe_layer(num_experts=2, hidden_size=128, intermediate_size=128)
                with (
                    patch(
                        "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
                        return_value=config,
                    ),
                    patch("vllm_ascend.utils._should_trans_nz", return_value=internal_fmt),
                    patch(
                        "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.is_internal_npu_format",
                        return_value=internal_fmt,
                    ),
                    patch(
                        "vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg",
                        return_value=scale_alg,
                    ),
                    patch("vllm_ascend.quantization.utils.enable_custom_op", return_value=True),
                ):
                    self.scheme.process_weights_after_loading(layer)

                self.assertFalse(self.scheme._swiglu_oai_weight_ready)

        cases = (
            ("unprepared_layer", False, 2 * 513, 7.0),
            ("below_threshold", True, 2 * 513 - 1, 7.0),
            ("eplb_below_threshold", True, 2 * 513 - 1, 7.0),
            ("zero_limit", True, 2 * 513, 0.0),
        )
        for name, ready, num_tokens, swiglu_limit in cases:
            with self.subTest(case=name):
                mlp_compute_input = self._make_swiglu_oai_compute_input(
                    num_tokens=num_tokens,
                    num_experts=2,
                    swiglu_limit=swiglu_limit,
                )
                self.scheme.use_expert_weight_list = name == "eplb_below_threshold"
                if self.scheme.use_expert_weight_list:
                    # EPLB releases the batch. The group list still describes both local experts.
                    mlp_compute_input.layer.w13_weight = nn.Parameter(torch.empty(0), requires_grad=False)
                self.scheme._swiglu_oai_weight_ready = ready
                gmm1_out = torch.empty((num_tokens, 128), dtype=torch.bfloat16)
                fallback_out = torch.empty((num_tokens, 64), dtype=torch.float8_e4m3fn)
                fallback_scale = torch.empty((num_tokens, 1, 2), dtype=torch.uint8)
                fused_op = Mock()
                with (
                    patch.object(torch.ops._C_ascend, "gmm_swiglu_oai_mx_quant", create=True, new=fused_op),
                    patch.object(self.scheme, "apply_gmm1", return_value=gmm1_out) as mock_gmm1,
                    patch(
                        "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu.npu_swiglu_mx_quant",
                        return_value=(fallback_out, fallback_scale),
                        create=True,
                    ) as mock_swiglu,
                    patch(
                        "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.maybe_normalize_mxfp_scale_layout",
                        side_effect=lambda scale: scale,
                    ),
                ):
                    out, out_scale = self.scheme.apply_gmm1_act_quant(mlp_compute_input)

                fused_op.assert_not_called()
                mock_gmm1.assert_called_once_with(mlp_compute_input)
                mock_swiglu.assert_called_once()
                self.assertIs(out, fallback_out)
                self.assertIs(out_scale, fallback_scale)


class TestDSMXFP8OProjLayout(TestBase):
    def test_wo_a_layout_uses_loaded_shard(self):
        for local_groups in (1, 2, 8):
            scheme = AscendW8A8MXFP8DSDynamicLinearMethod.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
            scheme.quant_method = None
            scheme.block_size = 128
            scheme.group_size = 32
            scheme.n_local_groups = 8  # Ordinary TP differs from OTP.
            scheme.o_lora_rank = 128
            layer = nn.Module()
            layer.prefix = "model.layers.0.attn.wo_a"
            weight = torch.arange(local_groups * 128 * 256, dtype=torch.float32).reshape(-1, 256)
            layer.weight = nn.Parameter(weight, requires_grad=False)
            layer.weight_scale = nn.Parameter(torch.ones(local_groups, 2), requires_grad=False)
            scheme.process_weights_after_loading(layer)
            self.assertEqual(layer.weight.shape, (local_groups, 256, 128))
            self.assertEqual(layer.weight_scale.shape, (local_groups, 4, 128, 2))
            torch.testing.assert_close(layer.weight, weight.reshape(local_groups, 128, 256).transpose(1, 2))

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.fused_moe import FusedMoEConfig

from tests.ut.base import TestBase
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEFusedExpertsInput, MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.prepare_finalize import MoEPrepareOutput
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEAllGatherCombineMetadata,
    MoETokenDispatchOutput,
    build_token_dispatch_input,
)
from vllm_ascend.ops.fused_moe.moe_comm_method import (
    AllGatherCommImpl,
    AlltoAllCommImpl,
    FusedMC2CommImpl,
    MC2CommImpl,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithMC2
from vllm_ascend.quantization.methods.base import QuantType


class TestMoECommMethod(TestBase):
    def setUp(self):
        self.mock_ascend_config = MagicMock()
        self.mock_ascend_config.ascend_fusion_config.fusion_ops_gmmswigluquant = False
        self.mock_ascend_config.enable_fused_mc2 = False
        self.mock_ascend_config.mega_moe_max_tokens = 65536
        self.mock_ascend_config.scheduler_config.recompute_scheduler_enable = False
        self._patch_get_ascend_config = patch(
            "vllm_ascend.ops.fused_moe.moe_comm_method.get_ascend_config",
            return_value=self.mock_ascend_config,
        )
        self._patch_get_ascend_config_module = patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=self.mock_ascend_config,
        )
        self._patch_get_ascend_config_forward_context = patch(
            "vllm_ascend.ascend_forward_context.get_ascend_config",
            return_value=self.mock_ascend_config,
        )
        self._patch_get_ascend_config.start()
        self._patch_get_ascend_config_module.start()
        self._patch_get_ascend_config_forward_context.start()
        # Mock FusedMoEConfig
        self.moe_config = MagicMock(spec=FusedMoEConfig)
        self.moe_config.num_experts = 8
        self.moe_config.num_local_experts = 2
        self.moe_config.experts_per_token = 2
        self.moe_config.tp_group = MagicMock()
        self.moe_config.tp_group.device_group = MagicMock()
        self.moe_config.dp_size = 1
        self.moe_config.tp_size = 1
        self.moe_config.pcp_size = 1
        self.moe_config.ep_size = 1
        self.moe_config.dp_group = MagicMock()
        self.moe_config.global_redundant_expert_num = 0

    def _make_fused_mc2_comm_for_buffer_init(self):
        comm_impl = object.__new__(FusedMC2CommImpl)
        comm_impl.moe_config = self.moe_config
        comm_impl.moe_config.hidden_dim = 16
        comm_impl.moe_config.intermediate_size_per_partition = 32
        comm_impl.token_dispatcher = object.__new__(TokenDispatcherWithMC2)
        comm_impl.token_dispatcher.global_bs = 0
        comm_impl.token_dispatcher.max_num_tokens_per_rank = 128
        comm_impl.token_dispatcher.ep_world_size = 8
        comm_impl.token_dispatcher.ep_rank_id = 0
        comm_impl.token_dispatcher.fault_tolerance_enabled = False
        comm_impl.get_symm_buffer_for_mega_moe = MagicMock(return_value="symm_buffer")
        comm_impl.mega_moe_symm_buffer = None
        return comm_impl

    def tearDown(self):
        self._patch_get_ascend_config.stop()
        self._patch_get_ascend_config_module.stop()
        self._patch_get_ascend_config_forward_context.stop()

    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.get_mc2_group")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.logger.warning_once")
    def test_mega_moe_symm_buffer_uses_mega_moe_max_tokens(self, mock_warning_once, mock_get_mc2_group):
        self.mock_ascend_config.mega_moe_max_tokens = 512
        mock_mc2_group = MagicMock()
        mock_mc2_group.device_group = "mc2_group"
        mock_get_mc2_group.return_value = mock_mc2_group
        comm_impl = self._make_fused_mc2_comm_for_buffer_init()

        comm_impl._init_mega_moe_symm_buffer(is_decode_only_node=False)

        comm_impl.get_symm_buffer_for_mega_moe.assert_called_once()
        call_args = comm_impl.get_symm_buffer_for_mega_moe.call_args
        self.assertEqual(call_args.args[:4], ("mc2_group", 8, 128, 2))
        self.assertEqual(call_args.kwargs["max_recv_token_num"], 512)
        mock_warning_once.assert_called_once()
        self.assertIn("mega_moe_max_tokens", mock_warning_once.call_args.args[0])

    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.logger.warning_once")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.get_mc2_group")
    def test_mega_moe_symm_buffer_clamps_to_safe_capacity_on_every_node(self, mock_get_mc2_group, mock_warning_once):
        # Node roles no longer gate the capacity: a configured mega_moe_max_tokens
        # (32768) exceeds the absolute safe upper bound (1024), so the buffer is
        # clamped to that bound on every node, decode-only included, with a
        # warning explaining the clamp.
        for is_decode_only_node in (False, True):
            with self.subTest(is_decode_only_node=is_decode_only_node):
                self.mock_ascend_config.mega_moe_max_tokens = 32768
                mock_mc2_group = MagicMock()
                mock_mc2_group.device_group = "mc2_group"
                mock_get_mc2_group.return_value = mock_mc2_group
                comm_impl = self._make_fused_mc2_comm_for_buffer_init()

                comm_impl._init_mega_moe_symm_buffer(is_decode_only_node=is_decode_only_node)

                comm_impl.get_symm_buffer_for_mega_moe.assert_called_once()
                call_args = comm_impl.get_symm_buffer_for_mega_moe.call_args
                self.assertEqual(call_args.kwargs["max_recv_token_num"], 1024)
                mock_warning_once.assert_called_once()
                self.assertIn("mega_moe_max_tokens", mock_warning_once.call_args.args[0])
                mock_warning_once.reset_mock()
                comm_impl.get_symm_buffer_for_mega_moe.reset_mock()

    def test_apply_cann_mega_moe_passes_oai_kwargs_when_supported(self):
        captured = {}

        def mega_moe(*args, glu_alpha=1.0, glu_bias=0.0, activation_clamp=None, x_active_mask=None, **kwargs):
            captured["glu_alpha"] = glu_alpha
            captured["glu_bias"] = glu_bias
            captured["activation_clamp"] = activation_clamp
            captured["x_active_mask"] = x_active_mask
            return torch.zeros(2, 8), torch.zeros(2)

        comm_impl = object.__new__(FusedMC2CommImpl)
        comm_impl.swiglu_limit = 7.0
        comm_impl.swiglu_alpha = 1.702
        comm_impl.swiglu_beta = 1.0
        comm_impl.mega_moe = mega_moe
        comm_impl.mega_moe_activation_kwargs = {"glu_alpha": 1.702, "glu_bias": 1.0, "activation_clamp": 7.0}
        comm_impl.mega_moe_symm_buffer = MagicMock()
        comm_impl.token_dispatcher = object.__new__(TokenDispatcherWithMC2)
        comm_impl.token_dispatcher.max_num_tokens_per_rank = 128
        comm_impl.token_dispatcher.global_bs = 0

        fused_input = MagicMock()
        fused_input.hidden_states = torch.zeros(2, 8)
        fused_input.topk_ids = torch.zeros(2, 2, dtype=torch.int32)
        fused_input.topk_weights = torch.ones(2, 2)
        fused_input.quant.quant_type = QuantType.NONE
        fused_input.routing.mc2_mask = torch.ones(2, dtype=torch.bool)
        fused_input.activation = "swigluoai_uninterleave"
        # A routed layer can have no activation kwargs when the shared
        # communicator is initialized before its MegaMoE activation metadata.
        # Fall back to the communicator's resolved kwargs in that case.
        fused_input.layer.mega_moe_activation_kwargs = None
        weights = MoEWeights(w1=[torch.zeros(8, 16)], w2=[torch.zeros(16, 8)])

        for device_type in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
            with (
                self.subTest(device_type=device_type),
                patch(
                    "vllm_ascend.ops.fused_moe.moe_comm_method.moe_utils._get_cann_mega_moe_quant_settings",
                    return_value=(0, None, None),
                ),
                patch(
                    "vllm_ascend.ops.fused_moe.moe_comm_method.get_current_hardware_profile",
                    return_value=get_hardware_profile(device_type),
                ),
            ):
                comm_impl._apply_cann_mega_moe(fused_input, weights, is_decode_only_node=True)

            self.assertEqual(captured["glu_alpha"], 1.702)
            self.assertEqual(captured["glu_bias"], 1.0)
            self.assertEqual(captured["activation_clamp"], 7.0)
            if device_type == AscendDeviceType.A5:
                self.assertIsNone(captured["x_active_mask"])
            else:
                torch.testing.assert_close(captured["x_active_mask"], torch.ones(2, dtype=torch.int8))

        # An explicit empty mapping belongs to the routed layer and must not
        # inherit the communicator's activation kwargs.
        fused_input.layer.mega_moe_activation_kwargs = {}
        with (
            patch(
                "vllm_ascend.ops.fused_moe.moe_comm_method.moe_utils._get_cann_mega_moe_quant_settings",
                return_value=(0, None, None),
            ),
            patch(
                "vllm_ascend.ops.fused_moe.moe_comm_method.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A5),
            ),
        ):
            comm_impl._apply_cann_mega_moe(fused_input, weights, is_decode_only_node=True)

        self.assertEqual(captured["glu_alpha"], 1.0)
        self.assertEqual(captured["glu_bias"], 0.0)
        self.assertIsNone(captured["activation_clamp"])

    def _apply_mega_moe_for_padding_test(self, device_type, topo_type, mc2_mask, *, with_shared=False):
        captured = {}
        num_tokens = 4

        def mega_moe(*args, **kwargs):
            captured["topk_ids"] = args[1]
            captured["topk_weights"] = args[2]
            captured["x_active_mask"] = kwargs.get("x_active_mask")
            return torch.zeros(num_tokens, 8), torch.zeros(num_tokens, dtype=torch.int32)

        comm_impl = object.__new__(FusedMC2CommImpl)
        comm_impl.mega_moe = mega_moe
        comm_impl.mega_moe_activation_kwargs = {}
        comm_impl.mega_moe_symm_buffer = SimpleNamespace(
            topo_type=topo_type,
            dispatch_quant_mode=None,
            dispatch_quant_out_dtype=None,
        )
        comm_impl.token_dispatcher = object.__new__(TokenDispatcherWithMC2)
        comm_impl.token_dispatcher.max_num_tokens_per_rank = 128
        comm_impl.token_dispatcher.global_bs = 0
        comm_impl._mega_moe_supported_kwargs = frozenset(
            {
                "shared_l1_weights",
                "shared_l2_weights",
                "shared_l1_weights_sf",
                "shared_l2_weights_sf",
                "shared_expert_quant_out_dtype",
                "shared_weight1_type",
                "shared_weight2_type",
            }
        )

        fused_input = MagicMock()
        fused_input.hidden_states = torch.zeros(num_tokens, 8)
        fused_input.topk_ids = torch.arange(num_tokens * 2, dtype=torch.int32).reshape(num_tokens, 2)
        fused_input.topk_weights = torch.full((num_tokens, 2), 1.5)
        fused_input.quant.quant_type = QuantType.NONE
        fused_input.routing.mc2_mask = mc2_mask
        fused_input.layer.mega_moe_activation_kwargs = None
        if with_shared:
            fused_input.layer.ascend_megamoe_shared_fusion = SimpleNamespace(quant_out_dtype=None, weight_type=None)
            fused_input.layer.ascend_megamoe_fold_scale = 2.0
            weights = MoEWeights(
                w1=[torch.zeros(8, 16)],
                w2=[torch.zeros(16, 8)],
                shared_w1=[torch.zeros(8, 16)],
                shared_w2=[torch.zeros(16, 8)],
                shared_w1_scale=[torch.zeros(8, 1)],
                shared_w2_scale=[torch.zeros(16, 1)],
            )
        else:
            weights = MoEWeights(w1=[torch.zeros(8, 16)], w2=[torch.zeros(16, 8)])

        with (
            patch(
                "vllm_ascend.ops.fused_moe.moe_comm_method.moe_utils._get_cann_mega_moe_quant_settings",
                return_value=(0, None, None),
            ),
            patch(
                "vllm_ascend.ops.fused_moe.moe_comm_method.get_current_hardware_profile",
                return_value=get_hardware_profile(device_type),
            ),
        ):
            comm_impl._apply_cann_mega_moe(fused_input, weights, is_decode_only_node=True)
        return fused_input, captured

    def test_apply_cann_mega_moe_skips_padding_tokens_on_a5_mte(self):
        mask = torch.tensor([True, False, True, False])
        fused_input, captured = self._apply_mega_moe_for_padding_test(AscendDeviceType.A5, 0, mask)
        expected_ids = torch.tensor([[0, 1], [-1, -1], [4, 5], [-1, -1]], dtype=torch.int32)
        expected_weights = torch.tensor([[1.5, 1.5], [0.0, 0.0], [1.5, 1.5], [0.0, 0.0]])
        self.assertTrue(torch.equal(captured["topk_ids"], expected_ids))
        self.assertTrue(torch.equal(captured["topk_weights"], expected_weights))
        self.assertEqual(captured["topk_ids"].dtype, torch.int32)
        self.assertEqual(captured["topk_weights"].dtype, torch.float32)
        self.assertIsNone(captured["x_active_mask"])
        # Caller-owned tensors must stay untouched (out-of-place where only).
        self.assertEqual(fused_input.topk_ids.tolist(), [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(fused_input.topk_weights.tolist(), [[1.5, 1.5]] * 4)

    def test_apply_cann_mega_moe_padding_injection_is_gated(self):
        mask = torch.tensor([True, False, True, False])
        expected_ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
        expected_weights = torch.full((4, 2), 1.5)
        # Layered/untyped MegaMoe topology does not support topk_ids=-1.
        for topo_type in (1, 2, 3, None):
            with self.subTest(case=f"a5_topo_{topo_type}"):
                _, captured = self._apply_mega_moe_for_padding_test(AscendDeviceType.A5, topo_type, mask)
                self.assertTrue(torch.equal(captured["topk_ids"], expected_ids))
                self.assertTrue(torch.equal(captured["topk_weights"], expected_weights))
                self.assertIsNone(captured["x_active_mask"])
        # A2/A3 keep using the int8 x_active_mask and never inject -1 ids.
        for device_type in (AscendDeviceType.A2, AscendDeviceType.A3):
            with self.subTest(case=f"{device_type}_topo_0"):
                _, captured = self._apply_mega_moe_for_padding_test(device_type, 0, mask)
                self.assertTrue(torch.equal(captured["topk_ids"], expected_ids))
                self.assertTrue(torch.equal(captured["topk_weights"], expected_weights))
                self.assertTrue(torch.equal(captured["x_active_mask"], mask.to(torch.int8)))
        # Missing or mismatched mask falls back to the original ids/weights.
        for name, bad_mask in (
            ("none", None),
            ("wrong_rows", torch.tensor([True, False])),
            ("wrong_ndim", mask.unsqueeze(1)),
        ):
            with self.subTest(case=f"a5_bad_mask_{name}"):
                _, captured = self._apply_mega_moe_for_padding_test(AscendDeviceType.A5, 0, bad_mask)
                self.assertTrue(torch.equal(captured["topk_ids"], expected_ids))
                self.assertTrue(torch.equal(captured["topk_weights"], expected_weights))
                self.assertIsNone(captured["x_active_mask"])

    def test_apply_cann_mega_moe_skips_padding_tokens_after_shared_scale(self):
        mask = torch.tensor([True, False, True, False])
        _, captured = self._apply_mega_moe_for_padding_test(AscendDeviceType.A5, 0, mask, with_shared=True)
        expected_weights = torch.tensor([[3.0, 3.0], [0.0, 0.0], [3.0, 3.0], [0.0, 0.0]])
        self.assertTrue(torch.equal(captured["topk_weights"], expected_weights))
        self.assertEqual(captured["topk_ids"].tolist(), [[0, 1], [-1, -1], [4, 5], [-1, -1]])

    def test_situ_activation_is_bound_at_initialization(self):
        self.mock_ascend_config.enable_fused_mc2 = 1
        self.moe_config.activation = "situ"
        self.moe_config.activation_situ_beta = 4.0
        self.moe_config.activation_situ_linear_beta = 25.0
        self.moe_config.swiglu_limit = None
        self.moe_config.swiglu_alpha = None
        self.moe_config.swiglu_beta = None
        calls = []

        def op(*args, activation="swiglu", activation_params=None, **kwargs):
            calls.append((activation, activation_params, kwargs))
            return torch.empty(2, 8), torch.empty(2)

        with (
            patch.object(FusedMC2CommImpl, "_get_token_dispatcher"),
            patch.object(FusedMC2CommImpl, "_get_prepare_finalize"),
            patch("vllm_ascend.ops.fused_moe.moe_comm_method.is_mega_moe_supported", return_value=True),
            patch("vllm_ascend.ops.fused_moe.moe_utils.load_cann_mega_moe_ops", return_value=(MagicMock(), op)),
            patch("vllm_ascend.ops.fused_moe.moe_comm_method.torch.zeros"),
        ):
            comm = FusedMC2CommImpl(self.moe_config)

        comm.mega_moe_symm_buffer = MagicMock()
        comm.token_dispatcher = object.__new__(TokenDispatcherWithMC2)
        comm.token_dispatcher.max_num_tokens_per_rank = 128
        inp = MagicMock()
        inp.hidden_states = torch.zeros(2, 8)
        inp.topk_ids = torch.zeros(2, 2, dtype=torch.int32)
        inp.topk_weights = torch.ones(2, 2)
        inp.quant.quant_type = QuantType.W4A8MXFP
        inp.layer.mega_moe_activation_kwargs = comm.mega_moe_activation_kwargs
        weights = MoEWeights(w1=[torch.empty(8, 8)], w2=[torch.empty(8, 8)])
        with (
            patch(
                "vllm_ascend.ops.fused_moe.moe_utils.inspect.signature",
                side_effect=AssertionError("hot-path inspection"),
            ),
            patch(
                "vllm_ascend.ops.fused_moe.moe_comm_method.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A5),
            ),
        ):
            comm._apply_cann_mega_moe(inp, weights, is_decode_only_node=False)
            # A shared communicator must use the current layer's bound params.
            inp.layer.mega_moe_activation_kwargs = {
                "activation": "situglu",
                "activation_params": {"beta": 2.0, "linear_beta": 17.0},
            }
            comm._apply_cann_mega_moe(inp, weights, is_decode_only_node=False)
        self.assertEqual(len(calls), 2)
        for (activation, params, kwargs), expected in zip(
            calls, ({"beta": 4.0, "linear_beta": 25.0}, {"beta": 2.0, "linear_beta": 17.0})
        ):
            self.assertEqual(activation, "situglu")
            self.assertEqual(params, expected)
            self.assertNotIn("activation_clamp", kwargs)
            self.assertIsNone(kwargs["x_active_mask"])
            self.assertEqual(kwargs["weight1_type"], 296)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.PrepareAndFinalizeWithAllGather")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.TokenDispatcherWithAllGather")
    def test_all_gather_comm_impl(self, mock_token_dispatcher, mock_prepare_finalize, mock_get_forward_context):
        # Mock forward context
        mock_context = MagicMock()
        mock_context.moe_comm_method = "all_gather"
        mock_get_forward_context.return_value = mock_context

        # Mock prepare finalize
        mock_pf_instance = MagicMock()
        mock_pf_instance.prepare.return_value = MoEPrepareOutput(
            hidden_states=torch.randn(4, 8),
            router_logits=torch.randn(4, 2),
            mc2_mask=None,
            padded_hidden_states_shape=None,
        )
        mock_pf_instance.finalize.return_value = torch.randn(4, 8)
        mock_prepare_finalize.return_value = mock_pf_instance

        # Mock token dispatcher
        mock_td_instance = MagicMock()
        mock_token_dispatcher.return_value = mock_td_instance

        # Create instance
        comm_impl = AllGatherCommImpl(self.moe_config)

        # Test prepare method
        hidden_states = torch.randn(3, 8)
        router_logits = torch.randn(3, 2)
        prepare_output = comm_impl.prepare(hidden_states, router_logits)
        h_out = prepare_output.hidden_states
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape

        # Verify prepare was called with correct arguments
        mock_pf_instance.prepare.assert_called_once_with(
            hidden_states=hidden_states,
            router_logits=router_logits,
            replace_allreduce=False,
            quant_type=QuantType.NONE,
        )

        # Test finalize method
        comm_impl.finalize(h_out, reduce_results=True, padded_hidden_states_shape=padded_hidden_states_shape)
        mock_pf_instance.finalize.assert_called_once_with(h_out, True, None)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.PrepareAndFinalizeWithMC2")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.TokenDispatcherWithMC2")
    def test_mc2_comm_impl(self, mock_token_dispatcher, mock_prepare_finalize, mock_get_forward_context):
        # Mock forward context
        mock_context = MagicMock()
        mock_context.moe_comm_method = "mc2"
        mock_get_forward_context.return_value = mock_context

        # Mock prepare finalize
        mock_pf_instance = MagicMock()
        mock_pf_instance.prepare.return_value = MoEPrepareOutput(
            hidden_states=torch.randn(4, 8),
            router_logits=torch.randn(4, 2),
            mc2_mask=torch.tensor([1, 0, 1, 0]),
            padded_hidden_states_shape=None,
        )
        mock_pf_instance.finalize.return_value = torch.randn(4, 8)
        mock_prepare_finalize.return_value = mock_pf_instance

        # Mock token dispatcher
        mock_td_instance = MagicMock()
        mock_token_dispatcher.return_value = mock_td_instance

        # Create instance
        comm_impl = MC2CommImpl(self.moe_config)

        # Test prepare method
        hidden_states = torch.randn(3, 8)
        router_logits = torch.randn(3, 2)
        prepare_output = comm_impl.prepare(hidden_states, router_logits)
        h_out = prepare_output.hidden_states
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape

        # Verify prepare was called with correct arguments
        mock_pf_instance.prepare.assert_called_once_with(
            hidden_states=hidden_states,
            router_logits=router_logits,
            replace_allreduce=False,
            quant_type=QuantType.NONE,
        )

        # Test finalize method
        comm_impl.finalize(h_out, reduce_results=True, padded_hidden_states_shape=padded_hidden_states_shape)
        mock_pf_instance.finalize.assert_called_once_with(h_out, True, None)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.PrepareAndFinalizeWithAll2All")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.TokenDispatcherWithAll2AllV")
    def test_alltoall_comm_impl(self, mock_token_dispatcher, mock_prepare_finalize, mock_get_forward_context):
        # Mock forward context
        mock_context = MagicMock()
        mock_context.moe_comm_method = "alltoall"
        mock_get_forward_context.return_value = mock_context

        # Mock prepare finalize
        mock_pf_instance = MagicMock()
        mock_pf_instance.prepare.return_value = MoEPrepareOutput(
            hidden_states=torch.randn(4, 8),
            router_logits=torch.randn(4, 2),
            mc2_mask=None,
            padded_hidden_states_shape=None,
        )
        mock_pf_instance.finalize.return_value = torch.randn(4, 8)
        mock_prepare_finalize.return_value = mock_pf_instance

        # Mock token dispatcher
        mock_td_instance = MagicMock()
        mock_token_dispatcher.return_value = mock_td_instance

        # Create instance
        comm_impl = AlltoAllCommImpl(self.moe_config)

        # Test prepare method
        hidden_states = torch.randn(3, 8)
        router_logits = torch.randn(3, 2)
        _ = comm_impl.prepare(hidden_states, router_logits)

        # Verify prepare was called with correct arguments
        mock_pf_instance.prepare.assert_called_once_with(
            hidden_states=hidden_states,
            router_logits=router_logits,
            replace_allreduce=False,
            quant_type=QuantType.NONE,
        )

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.PrepareAndFinalizeWithAllGather")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.TokenDispatcherWithAllGather")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.apply_moe_mlp")
    @patch("vllm_ascend.ops.fused_moe.moe_comm_method.torch.npu.current_stream", MagicMock())
    def test_fused_experts_method(
        self, mock_apply_mlp, mock_token_dispatcher, mock_prepare_finalize, mock_get_forward_context
    ):
        # Mock forward context
        mock_context = MagicMock()
        mock_context.moe_comm_method = "all_gather"
        mock_get_forward_context.return_value = mock_context

        # Mock prepare finalize
        mock_pf_instance = MagicMock()
        mock_pf_instance.prepare.return_value = MoEPrepareOutput(
            hidden_states=torch.randn(4, 8),
            router_logits=torch.randn(4, 2),
            mc2_mask=None,
            padded_hidden_states_shape=None,
        )
        mock_pf_instance.finalize.return_value = torch.randn(4, 8)
        mock_prepare_finalize.return_value = mock_pf_instance

        # Mock token dispatcher
        mock_td_instance = MagicMock()
        dispatch_topk_weights = torch.tensor([[0.5, 0.5], [0.3, 0.7], [0.8, 0.2], [0.6, 0.4]])
        mock_td_instance.token_dispatch.return_value = MoETokenDispatchOutput(
            hidden_states=torch.randn(6, 8),
            group_list=torch.tensor([2, 2, 2]),
            group_list_type=1,
            combine_metadata=MoEAllGatherCombineMetadata(
                topk_weights=dispatch_topk_weights,
                expanded_row_idx=torch.arange(8, dtype=torch.int32),
                restore_shape=torch.Size([4, 8]),
            ),
        )
        mock_td_instance.token_combine.return_value = torch.randn(4, 8)
        mock_token_dispatcher.return_value = mock_td_instance

        # Mock the unified MoE MLP orchestration returning (tensor, event).
        mock_apply_mlp.return_value = (torch.randn(6, 8), MagicMock())
        quant_method = MagicMock()

        # Create instance
        comm_impl = AllGatherCommImpl(self.moe_config)

        # Test fused_experts method
        hidden_states = torch.randn(4, 8).contiguous()
        w1 = torch.randn(16, 8).contiguous()
        w2 = torch.randn(16, 8).contiguous()
        topk_weights = dispatch_topk_weights
        topk_ids = torch.tensor([[0, 1], [1, 2], [2, 0], [1, 1]])

        # Make sure tensors are contiguous and have correct strides
        hidden_states = hidden_states.contiguous()
        w1 = w1.contiguous()
        w2 = w2.contiguous()

        result = comm_impl.fused_experts(
            fused_experts_input=MoEFusedExpertsInput(
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                weights=MoEWeights(
                    w1=[w1],
                    w2=[w2],
                ),
                routing=MoeRouterInput(
                    expert_map=None,
                    global_redundant_expert_num=0,
                    mc2_mask=None,
                    apply_router_weight_on_input=False,
                ),
                activation="silu",
                need_trans=False,
                quant=MoEQuantParams(),
            ),
            quant_method=quant_method,
        )

        # Verify result shape
        self.assertEqual(result.routed_out.shape, (4, 8))

        # Verify token_dispatch was called
        mock_td_instance.token_dispatch.assert_called_once()

        # Verify the unified MoE MLP orchestration was called
        mock_apply_mlp.assert_called_once()
        mlp_compute_input = mock_apply_mlp.call_args.args[0]
        self.assertFalse(mlp_compute_input.fusion)
        self.assertFalse(mlp_compute_input.quant.is_mxfp)
        self.assertIs(mock_apply_mlp.call_args.args[1], quant_method)

        # Verify token_combine was called
        mock_td_instance.token_combine.assert_called_once_with(
            hidden_states=mock_apply_mlp.return_value[0],
            combine_metadata=mock_td_instance.token_dispatch.return_value.combine_metadata,
        )


def test_allgather_post_expert_finalize():
    upstream_moe = pytest.importorskip("vllm.models.ergo.nvidia.moe")
    from vllm_ascend.models.ergo import AscendErgoMoE
    from vllm_ascend.ops.fused_moe import token_dispatcher
    from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod

    dispatcher = token_dispatcher.TokenDispatcherWithAllGather(top_k=2, num_experts=3, num_local_experts=2)
    routed = torch.randn(4, 8, dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    expert_map = torch.tensor([0, 1, -1], dtype=torch.int32)
    expanded_row_idx = torch.tensor([0, 3, 2, 1], dtype=torch.int32)
    layer = torch.nn.Module()
    layer.expert_output_norm_scale = torch.ones(2, 8)
    layer.expert_map = expert_map
    layer.quant_method = MagicMock(spec=AscendFusedMoEMethod)
    layer.quant_method.quant_method = MagicMock(spec=AscendW8A8MXFP8DynamicFusedMoEMethod)
    moe = object.__new__(AscendErgoMoE)
    torch.nn.Module.__init__(moe)
    moe.experts = torch.nn.Module()
    moe.experts.routed_experts = layer
    moe.eps = 1e-6
    moe.tp_experts = False
    moe.process_weights_after_loading()
    inputs = MoEFusedExpertsInput(
        hidden_states=torch.randn(1, 2, 8, dtype=torch.bfloat16),
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        weights=MoEWeights(w1=routed, w2=routed),
        routing=MoeRouterInput(
            expert_map=expert_map,
            global_redundant_expert_num=0,
            mc2_mask=None,
            apply_router_weight_on_input=False,
        ),
        quant=MoEQuantParams(),
        layer=layer,
    )
    with (
        patch.object(token_dispatcher, "get_ep_group") as ep_group,
        patch.object(
            token_dispatcher.DeviceOperator,
            "npu_moe_init_routing",
            return_value=(routed, expanded_row_idx, torch.tensor([2, 1]), None),
        ),
        patch.object(token_dispatcher.DeviceOperator, "npu_moe_token_unpermute") as unpermute,
        patch.object(upstream_moe, "fused_post_expert_finalize") as finalize,
    ):
        ep_group.return_value.rank_in_group = 0
        dispatched = dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=inputs))
        output = dispatcher.token_combine(routed, dispatched.combine_metadata)

    finalize.assert_called_once()
    args, kwargs = finalize.call_args
    assert args[0] is routed
    assert args[1] is layer.expert_output_norm_scale
    assert args[2] is topk_weights
    assert args[3:6] == (moe.eps, 0.0, False)
    assert args[6].data_ptr() == output.data_ptr()
    assert kwargs["topk_ids"] is topk_ids
    assert kwargs["expert_map"] is expert_map
    assert kwargs["round_routes"] is True
    torch.testing.assert_close(kwargs["permuted_idx"], expanded_row_idx.view_as(topk_ids))
    assert output.shape == inputs.hidden_states.shape
    assert output.dtype == routed.dtype
    unpermute.assert_not_called()

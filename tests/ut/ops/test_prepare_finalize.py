import unittest
from contextlib import AbstractContextManager
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.models.utils import sequence_parallel_chunk_impl

from vllm_ascend.ops.fused_moe.prepare_finalize import (
    _MC2_RUNNER_PADDING_MASK_KEY,
    PrepareAndFinalizeWithAll2All,
    PrepareAndFinalizeWithAllGather,
    PrepareAndFinalizeWithMC2,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


class TestPrepareAndFinalize(unittest.TestCase):
    def setUp(self):
        # Mock FusedMoEConfig
        mock_ascend_config = MagicMock()
        mock_ascend_config.enable_context_parallel = False
        self.mock_get_config_utils = patch("vllm_ascend.utils.get_ascend_config")
        mock_config_utils = self.mock_get_config_utils.start()
        mock_config_utils.return_value = mock_ascend_config
        self.addCleanup(self.mock_get_config_utils.stop)
        self.moe_config = MagicMock(spec=FusedMoEConfig)
        self.moe_config.tp_group = MagicMock()
        self.moe_config.tp_group.device_group = MagicMock()
        self.moe_config.dp_size = 1
        self.moe_config.tp_size = 1
        self.moe_config.pcp_size = 1
        self.moe_config.ep_size = 1
        self.moe_config.dp_group = MagicMock()
        self.moe_config.original_num_experts = 8
        # Provide a current vllm config so the MoE pad helper takes its
        # zero-block cat path (tp_size=1 covers every pad in these tests)
        # instead of falling back to F.pad outside a worker context.
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.tensor_parallel_size = 1
        config_context = set_current_vllm_config(mock_vllm_config)
        config_context.__enter__()
        self.addCleanup(config_context.__exit__, None, None, None)

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=1)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank", return_value=0)
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_mc2_prepare_finalize(self, mock_get_forward_context, mock_tp_rank, mock_tp_size):
        mock_context = MagicMock()
        mock_context.additional_kwargs = {
            "mc2_mask": torch.tensor([1, 0, 1]),
            "padded_num_tokens": 4,
        }
        mock_get_forward_context.return_value = mock_context

        layer = PrepareAndFinalizeWithMC2(self.moe_config)

        hidden_states = torch.randn(3, 8)
        router_logits = torch.randn(3, 2)

        prepare_output = layer.prepare(hidden_states, router_logits)
        h_out = prepare_output.hidden_states
        r_out = prepare_output.router_logits
        mask = prepare_output.mc2_mask
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape

        # Check padding and split
        self.assertEqual(h_out.shape[0], 4)
        self.assertEqual(r_out.shape[0], 4)
        self.assertEqual(mask.tolist(), [1, 0, 1])
        self.assertEqual(padded_hidden_states_shape, torch.Size([4, 8]))

        # Finalize
        result = layer.finalize(h_out, reduce_results=False, padded_hidden_states_shape=padded_hidden_states_shape)
        self.assertEqual(result.shape[0], 3)

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=4)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_mc2_sp_preserves_local_mask_and_unpads(self, mock_context, mock_tp_rank, mock_tp_size):
        # DP peers can have different local SP lengths. Valid bits follow the
        # local TP shard, not the larger DP-wide communication stride.
        for num_tokens, padded_num_tokens in ((3, 8), (7, 8), (8, 8), (9, 16)):
            shard_size = (num_tokens + 3) // 4
            hidden = torch.arange(shard_size * 4 * 8, dtype=torch.float32).reshape(-1, 8)
            context = MagicMock()
            context.additional_kwargs = {
                "mc2_mask": torch.arange(padded_num_tokens) < num_tokens,
                "padded_num_tokens": padded_num_tokens,
            }
            mock_context.return_value = context
            for rank in range(4):
                with self.subTest(num_tokens=num_tokens, rank=rank):
                    mock_tp_rank.return_value = rank
                    layer = PrepareAndFinalizeWithMC2(self.moe_config)
                    local = hidden[rank * shard_size : (rank + 1) * shard_size]
                    logits = local[:, :2].clone()
                    prepared = layer.prepare(local, logits, replace_allreduce=True)
                    expected_mask = torch.zeros(padded_num_tokens // 4, dtype=torch.bool)
                    expected_mask[:shard_size] = torch.arange(rank * shard_size, (rank + 1) * shard_size) < num_tokens
                    torch.testing.assert_close(prepared.mc2_mask, expected_mask)
                    torch.testing.assert_close(prepared.hidden_states[:shard_size], local)
                    torch.testing.assert_close(prepared.router_logits[:shard_size], logits)
                    self.assertEqual(prepared.hidden_states.shape[0], len(expected_mask))
                    self.assertEqual(prepared.router_logits.shape[0], len(expected_mask))
                    input_ids = torch.arange(rank * shard_size, (rank + 1) * shard_size)
                    prepared_ids = layer.pad_and_split_input_ids(input_ids)
                    torch.testing.assert_close(prepared_ids[:shard_size], input_ids)
                    self.assertEqual(len(prepared_ids), len(expected_mask))
                    full_ids = torch.arange(num_tokens) + 1
                    local_ids = torch.nn.functional.pad(full_ids, (0, shard_size * 4 - num_tokens)).chunk(4)[rank]
                    with (
                        patch("vllm.model_executor.models.utils.get_tensor_model_parallel_world_size", return_value=4),
                        patch("vllm.model_executor.models.utils.get_tensor_model_parallel_rank", return_value=rank),
                        # Execute the upstream implementation without NPU-only
                        # custom-op dispatch in this CPU unit test.
                        patch(
                            "vllm_ascend.ops.fused_moe.prepare_finalize.sequence_parallel_chunk",
                            side_effect=sequence_parallel_chunk_impl,
                        ),
                    ):
                        prepared_ids = layer.pad_and_split_input_ids(full_ids)
                    torch.testing.assert_close(prepared_ids[:shard_size], local_ids)
                    self.assertEqual(len(prepared_ids), len(expected_mask))
                    torch.testing.assert_close(layer.finalize(prepared.hidden_states, reduce_results=False), local)

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=2)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank", return_value=0)
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch.distributed.all_gather")
    def test_mc2_tp_split_allgather(self, mock_all_gather, mock_get_forward_context, mock_tp_rank, mock_tp_size):
        mock_context = MagicMock()
        mock_context.additional_kwargs = {
            "mc2_mask": torch.tensor([1, 0, 1, 0]),
            "padded_num_tokens": 4,
        }
        mock_get_forward_context.return_value = mock_context

        layer = PrepareAndFinalizeWithMC2(self.moe_config)
        hidden_states = torch.randn(4, 8)
        router_logits = torch.randn(4, 2)

        prepare_output = layer.prepare(hidden_states, router_logits, replace_allreduce=False)
        h_out = prepare_output.hidden_states
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape

        # With TP=2, should split into 2 parts
        self.assertEqual(h_out.shape[0], 2)
        self.assertEqual(padded_hidden_states_shape, torch.Size([4, 8]))

        # Mock all_gather behavior
        def mock_all_gather_func(tensor_list, tensor, group=None):
            tensor_list[0] = tensor
            tensor_list[1] = tensor.clone()

        mock_all_gather.side_effect = mock_all_gather_func

        layer.split_hidden_states = [torch.zeros_like(h_out), torch.zeros_like(h_out)]
        final_result = layer.finalize(
            h_out, reduce_results=False, padded_hidden_states_shape=padded_hidden_states_shape
        )

        # Should concat back to original size
        self.assertEqual(final_result.shape[0], 4)

    def _runner_padding_context(self, mc2_mask, padded_num_tokens, is_padding):
        # One object serves both the Ascend extras and vLLM's forward context.
        context = MagicMock()
        context.additional_kwargs = {
            "mc2_mask": mc2_mask,
            "padded_num_tokens": padded_num_tokens,
            "in_profile_run": False,
        }
        context.is_padding = is_padding
        patches = (
            patch("vllm_ascend.ascend_forward_context.get_forward_context", return_value=context),
            patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_forward_context", return_value=context),
            patch("vllm_ascend.ops.fused_moe.prepare_finalize.is_forward_context_available", return_value=True),
            patch("vllm_ascend.ops.fused_moe.prepare_finalize.dbo_current_ubatch_id", return_value=0),
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return context

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=2)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank")
    def test_mc2_masks_runner_padding_and_caches_per_forward(self, mock_tp_rank, mock_tp_size):
        # 3 real tokens, 3 graph padding rows, 2 DP-alignment rows. The old
        # mask only drops the last 2; the runner's is_padding drops the 3 too.
        reserved = torch.arange(8) < 6
        is_padding = torch.tensor([False, False, False, True, True, True])
        context = self._runner_padding_context(reserved[:8], 8, is_padding)
        expected = {0: [True, True, True, False], 1: [False, False, False, False]}
        for rank in (0, 1):
            with self.subTest(rank=rank):
                context.additional_kwargs.pop(_MC2_RUNNER_PADDING_MASK_KEY, None)
                mock_tp_rank.return_value = rank
                first = PrepareAndFinalizeWithMC2(self.moe_config).prepare(torch.randn(6, 8), torch.randn(6, 2))
                self.assertEqual(first.mc2_mask.tolist(), expected[rank])
                # Later MoE layers reuse the same tensor instead of rebuilding it.
                second = PrepareAndFinalizeWithMC2(self.moe_config).prepare(torch.randn(6, 8), torch.randn(6, 2))
                self.assertIs(second.mc2_mask, first.mc2_mask)
        # The reserved buffer is shared across steps and must stay untouched.
        self.assertEqual(reserved.tolist(), [True] * 6 + [False] * 2)

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=4)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank")
    def test_mc2_sp_masks_runner_padding(self, mock_tp_rank, mock_tp_size):
        from vllm_ascend.models.common.ops.sequence_parallel import _ascend_sp_padding_mask_impl

        # 8 rows after graph padding (5 real), SP chunk of 2 per rank, MC2
        # stride of 4 per rank. Kimi-K3 already slices is_padding at model
        # entry; other models leave the global one for prepare to slice.
        global_is_padding = torch.arange(8) >= 5
        context = self._runner_padding_context(torch.arange(16) < 8, 16, None)
        sp_ops = "vllm_ascend.models.common.ops.sequence_parallel"
        for sliced in (True, False):
            for rank in range(4):
                with (
                    self.subTest(sliced=sliced, rank=rank),
                    patch(f"{sp_ops}.get_tensor_model_parallel_world_size", return_value=4),
                    patch(f"{sp_ops}.get_tensor_model_parallel_rank", return_value=rank),
                    patch("torch.ops.vllm.ascend_sp_padding_mask_impl", side_effect=_ascend_sp_padding_mask_impl),
                ):
                    local = global_is_padding[rank * 2 : (rank + 1) * 2]
                    context.additional_kwargs.pop(_MC2_RUNNER_PADDING_MASK_KEY, None)
                    context.is_padding = local if sliced else global_is_padding
                    mock_tp_rank.return_value = rank
                    layer = PrepareAndFinalizeWithMC2(self.moe_config)
                    prepared = layer.prepare(torch.randn(2, 8), torch.randn(2, 2), replace_allreduce=True)
                    self.assertEqual(prepared.mc2_mask.tolist(), (~local).tolist() + [False, False])

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=1)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank", return_value=0)
    def test_mc2_keeps_mask_without_runner_padding(self, mock_tp_rank, mock_tp_size):
        is_padding = torch.tensor([False, True, True])
        context = self._runner_padding_context(torch.tensor([True, True, True, False]), 4, is_padding)
        cases: dict[str, AbstractContextManager[Any]] = {
            "switch_off": patch(
                "vllm_ascend.ops.fused_moe.prepare_finalize.vllm_envs", MagicMock(VLLM_MOE_SKIP_PADDING=False)
            ),
            "profile_run": patch.dict(context.additional_kwargs, {"in_profile_run": True}),
            "no_is_padding": patch.object(context, "is_padding", None),
            "no_forward_context": patch(
                "vllm_ascend.ops.fused_moe.prepare_finalize.is_forward_context_available", return_value=False
            ),
        }
        for name, case in cases.items():
            with self.subTest(case=name), case:
                prepared = PrepareAndFinalizeWithMC2(self.moe_config).prepare(torch.randn(3, 8), torch.randn(3, 2))
                self.assertEqual(prepared.mc2_mask.tolist(), [True, True, True, False])
        prepared = PrepareAndFinalizeWithMC2(self.moe_config).prepare(torch.randn(3, 8), torch.randn(3, 2))
        self.assertEqual(prepared.mc2_mask.tolist(), [True, False, False, False])

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=1)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank", return_value=0)
    def test_all2all_prepare_finalize(self, mock_tp_rank, mock_tp_size):
        layer = PrepareAndFinalizeWithAll2All(self.moe_config)
        hidden_states = torch.randn(3, 8)
        router_logits = torch.randn(3, 2)

        prepare_output = layer.prepare(hidden_states, router_logits)
        h_out = prepare_output.hidden_states
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape

        # Pad to tp_size=1, so no change
        self.assertEqual(h_out.shape[0], 3)
        self.assertEqual(padded_hidden_states_shape, torch.Size([3, 8]))

        result = layer.finalize(h_out, reduce_results=False, padded_hidden_states_shape=padded_hidden_states_shape)
        self.assertEqual(result.shape[0], 3)

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_world_size", return_value=2)
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_tensor_model_parallel_rank", return_value=0)
    @patch("torch.distributed.all_gather")
    def test_all2all_tp_split_allgather(self, mock_all_gather, mock_tp_rank, mock_tp_size):
        layer = PrepareAndFinalizeWithAll2All(self.moe_config)
        hidden_states = torch.randn(2, 8)
        router_logits = torch.randn(2, 2)

        prepare_output = layer.prepare(hidden_states, router_logits, replace_allreduce=False)
        h_out = prepare_output.hidden_states
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape

        # Split due to TP=2
        self.assertEqual(h_out.shape[0], 1)
        self.assertEqual(padded_hidden_states_shape, torch.Size([2, 8]))

        # Mock all_gather
        def mock_all_gather_func(tensor_list, tensor, group=None):
            tensor_list[0] = tensor
            tensor_list[1] = tensor.clone()

        mock_all_gather.side_effect = mock_all_gather_func

        layer.split_hidden_states = [torch.zeros_like(h_out), torch.zeros_like(h_out)]
        final_result = layer.finalize(
            h_out, reduce_results=False, padded_hidden_states_shape=padded_hidden_states_shape
        )

        # Should concat back
        self.assertEqual(final_result.shape[0], 2)

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.torch_npu.npu_dynamic_quant")
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.torch_npu.npu_dynamic_mx_quant")
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_pcp_group")
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize._EXTRA_CTX", max_tokens_across_pcp=2)
    def test_allgather_pcp_pre_quant_and_pre_routed(
        self, _ctx, mock_get_pcp_group, mock_mx_quantize, mock_dyn_quantize
    ):
        self.moe_config.pcp_size = 2
        self.moe_config.is_sequence_parallel = False
        hidden_1 = torch.ones((1, 64), dtype=torch.bfloat16)
        val_u8 = torch.arange(128, dtype=torch.uint8).reshape(2, 64)
        scale_u8 = torch.tensor([[[120, 121]], [[127, 127]]], dtype=torch.uint8)
        mock_mx_quantize.return_value = (val_u8.view(torch.float8_e4m3fn), scale_u8.view(torch.float8_e8m0fnu))
        w8_val = torch.ones((2, 64), dtype=torch.int8)
        w8_scale = torch.tensor([0.5, 0.25], dtype=torch.float32)
        mock_dyn_quantize.return_value = (w8_val, w8_scale)
        pcp_group = mock_get_pcp_group.return_value
        pcp_group.all_gather.side_effect = lambda tensor, dim: torch.cat((tensor, tensor), dim=dim)
        pcp_group.reduce_scatter.side_effect = lambda tensor, dim: tensor.chunk(2, dim=dim)[0]

        with self.subTest(case="prepare-w4a8mxfp"):
            out = PrepareAndFinalizeWithAllGather(self.moe_config).prepare(
                hidden_1, torch.tensor([[1.0, 2.0]]), quant_type=QuantType.W4A8MXFP
            )
            self.assertEqual(mock_mx_quantize.call_args.args[0].shape, (2, 64))
            self.assertEqual(mock_mx_quantize.call_args.kwargs["dst_type"], torch.float8_e4m3fn)
            self.assertEqual(mock_mx_quantize.call_args.kwargs["scale_alg"], DynamicMXQuantScaleAlg.CEIL)
            self.assertEqual(pcp_group.all_gather.call_count, 3)
            torch.testing.assert_close(pcp_group.all_gather.call_args_list[0].args[0].view(torch.uint8), val_u8)
            torch.testing.assert_close(
                pcp_group.all_gather.call_args_list[1].args[0], torch.tensor([[1.0, 2.0], [0.0, 0.0]])
            )
            torch.testing.assert_close(pcp_group.all_gather.call_args_list[2].args[0].view(torch.uint8), scale_u8)
            self.assertEqual(out.hidden_states.dtype, torch.float8_e4m3fn)
            self.assertEqual(out.pertoken_scale.dtype, torch.float8_e8m0fnu)

        with self.subTest(case="prepare-w8a8"):
            pcp_group.all_gather.reset_mock()
            out = PrepareAndFinalizeWithAllGather(self.moe_config).prepare(
                hidden_1, torch.tensor([[1.0, 2.0]]), quant_type=QuantType.W8A8
            )
            mock_dyn_quantize.assert_called_once()
            self.assertEqual(pcp_group.all_gather.call_count, 3)
            self.assertEqual(out.hidden_states.dtype, torch.int8)
            torch.testing.assert_close(out.pertoken_scale, torch.cat((w8_scale, w8_scale), dim=0))

        with self.subTest(case="pre-routed-w4a8mxfp-native-dtypes-and-finalize"):
            mock_mx_quantize.reset_mock()
            pcp_group.all_gather.reset_mock()
            layer = PrepareAndFinalizeWithAllGather(self.moe_config)
            local_w = torch.tensor([[0.6, 0.4], [0.0, 0.0]], dtype=torch.bfloat16)
            local_ids = torch.tensor([[1, 3], [0, 0]], dtype=torch.int64)
            h_out, w_out, ids_out, scale_out = layer.prepare_pcp_pre_routed(
                hidden_1, local_w, local_ids, quant_type=QuantType.W4A8MXFP, pad_size=1
            )
            self.assertEqual(mock_mx_quantize.call_args.kwargs["scale_alg"], DynamicMXQuantScaleAlg.CEIL)
            self.assertEqual(pcp_group.all_gather.call_count, 4)
            self.assertEqual(h_out.dtype, torch.float8_e4m3fn)
            self.assertEqual(w_out.dtype, torch.bfloat16)
            self.assertEqual(ids_out.dtype, torch.int64)
            assert scale_out is not None
            self.assertEqual(scale_out.dtype, torch.float8_e8m0fnu)
            torch.testing.assert_close(w_out, torch.cat((local_w, local_w), dim=0))
            torch.testing.assert_close(ids_out, torch.cat((local_ids, local_ids), dim=0))
            finalized = layer.finalize(torch.ones((4, 64), dtype=torch.bfloat16), reduce_results=False)
            self.assertEqual(finalized.shape, (1, 64))

        with self.subTest(case="pre-routed-none-no-pad"):
            pcp_group.all_gather.reset_mock()
            layer = PrepareAndFinalizeWithAllGather(self.moe_config)
            hidden_2 = torch.ones((2, 64), dtype=torch.bfloat16)
            local_w = torch.tensor([[0.7, 0.3], [0.5, 0.5]], dtype=torch.float32)
            local_ids = torch.tensor([[2, 4], [1, 0]], dtype=torch.int32)
            h_out, w_out, ids_out, scale_out = layer.prepare_pcp_pre_routed(hidden_2, local_w, local_ids, pad_size=0)
            self.assertEqual(pcp_group.all_gather.call_count, 3)
            self.assertIsNone(scale_out)
            self.assertEqual(h_out.dtype, torch.bfloat16)
            self.assertEqual(w_out.dtype, torch.float32)
            self.assertEqual(ids_out.dtype, torch.int32)

    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_pcp_group")
    @patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_dp_group")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_allgather_prepare_finalize(
        self,
        mock_get_forward_context,
        mock_get_dp_group,
        mock_get_pcp_group,
    ):
        hidden_states = torch.arange(12, dtype=torch.float32).view(3, 4)
        router_logits = torch.arange(6, dtype=torch.float32).view(3, 2)
        input_ids = torch.tensor([11, 22, 33])

        cases = (
            ("none", 1, 1, 3, 0),
            ("dp", 2, 1, 4, 0),
            ("pcp", 1, 2, 3, 4),
            ("dp_pcp", 2, 2, 4, 8),
        )
        for name, dp_size, pcp_size, max_tokens_dp, max_tokens_pcp in cases:
            with self.subTest(name=name):
                mock_context = MagicMock()
                mock_context.additional_kwargs = {
                    "max_tokens_across_dp": max_tokens_dp,
                    "max_tokens_across_pcp": max_tokens_pcp,
                }
                mock_get_forward_context.return_value = mock_context

                mock_dp_group = MagicMock()
                mock_dp_group.all_gather.side_effect = lambda tensor, dim: torch.cat([tensor, tensor + 100], dim=dim)
                mock_dp_group.reduce_scatter.side_effect = lambda tensor, dim, group_size=dp_size: tensor.chunk(
                    group_size, dim=dim
                )[0]
                mock_get_dp_group.return_value = mock_dp_group

                mock_pcp_group = MagicMock()
                mock_pcp_group.all_gather.side_effect = lambda tensor, dim: torch.cat([tensor, tensor + 1000], dim=dim)
                mock_pcp_group.reduce_scatter.side_effect = lambda tensor, dim, group_size=pcp_size: tensor.chunk(
                    group_size, dim=dim
                )[0]
                mock_get_pcp_group.return_value = mock_pcp_group

                self.moe_config.dp_size = dp_size
                self.moe_config.pcp_size = pcp_size
                self.moe_config.is_sequence_parallel = False
                self.moe_config.dp_group = mock_dp_group
                layer = PrepareAndFinalizeWithAllGather(self.moe_config)

                prepared = layer.prepare(hidden_states, router_logits)
                gathered_input_ids = layer.all_gather_input_ids(input_ids)

                expected_input_ids = input_ids
                if dp_size > 1:
                    expected_input_ids = torch.nn.functional.pad(
                        expected_input_ids,
                        (0, max_tokens_dp - expected_input_ids.numel()),
                    )
                    expected_input_ids = torch.cat([expected_input_ids, expected_input_ids + 100])
                if pcp_size > 1:
                    expected_input_ids = torch.nn.functional.pad(
                        expected_input_ids,
                        (0, max_tokens_pcp - expected_input_ids.numel()),
                    )
                    expected_input_ids = torch.cat([expected_input_ids, expected_input_ids + 1000])

                self.assertEqual(prepared.hidden_states.shape[0], expected_input_ids.numel())
                self.assertEqual(prepared.router_logits.shape[0], expected_input_ids.numel())
                self.assertIsNone(prepared.padded_hidden_states_shape)
                torch.testing.assert_close(gathered_input_ids, expected_input_ids)

                finalized = layer.finalize(
                    prepared.hidden_states,
                    reduce_results=False,
                    padded_hidden_states_shape=prepared.padded_hidden_states_shape,
                )
                torch.testing.assert_close(finalized, hidden_states)
                self.assertEqual(mock_dp_group.all_gather.call_count, 3 if dp_size > 1 else 0)
                self.assertEqual(mock_dp_group.reduce_scatter.call_count, 1 if dp_size > 1 else 0)
                self.assertEqual(mock_pcp_group.all_gather.call_count, 3 if pcp_size > 1 else 0)
                self.assertEqual(mock_pcp_group.reduce_scatter.call_count, 1 if pcp_size > 1 else 0)


class TestSequenceParallelPCP(unittest.TestCase):
    def test_ep_path_gathers_inputs_once_without_dp_pcp_collectives(self):
        config = MagicMock()
        config.is_sequence_parallel = True
        config.pcp_size = 2
        config.dp_size = 2
        inputs = torch.arange(12).view(3, 4).float()
        logits = torch.arange(6).view(3, 2).float()
        input_ids = torch.tensor([11, 22, 33])
        gathered_inputs = inputs.repeat(8, 1)
        gathered_logits = logits.repeat(8, 1)
        gathered_input_ids = input_ids.repeat(8)
        with (
            patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_dynamic_mx_quant_scale_alg", return_value=0),
            patch("vllm_ascend.ops.fused_moe.prepare_finalize.get_pcp_group") as pcp_group,
            patch("vllm_ascend.ops.fused_moe.prepare_finalize._EXTRA_CTX", max_tokens_across_pcp=0),
            patch(
                "torch.ops.vllm.maybe_all_gather_and_maybe_unpad",
                side_effect=[gathered_inputs, gathered_logits, gathered_input_ids],
            ) as gather,
            patch("torch.ops.vllm.maybe_pad_and_reduce", return_value=inputs) as reduce,
        ):
            pcp_group.return_value.all_gather.side_effect = lambda x, dim: x.repeat(2, 1)
            layer = PrepareAndFinalizeWithAllGather(config)
            result = layer.prepare(inputs, logits)
            result_input_ids = layer.all_gather_input_ids(input_ids)
            self.assertTrue(torch.equal(result.hidden_states, gathered_inputs))
            self.assertTrue(torch.equal(result.router_logits, gathered_logits))
            self.assertTrue(torch.equal(result_input_ids, gathered_input_ids))
            output = layer.finalize(result.hidden_states, reduce_results=False)
            self.assertTrue(torch.equal(output, inputs))
            self.assertEqual(gather.call_count, 3)
            torch.testing.assert_close(gather.call_args_list[0].args[0], inputs)
            torch.testing.assert_close(gather.call_args_list[1].args[0], logits)
            torch.testing.assert_close(gather.call_args_list[2].args[0], input_ids)
            reduce.assert_called_once_with(gathered_inputs)
            config.dp_group.all_gather.assert_not_called()
            pcp_group.assert_not_called()

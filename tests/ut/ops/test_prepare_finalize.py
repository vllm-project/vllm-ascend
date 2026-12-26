import unittest
from contextlib import AbstractContextManager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.models.utils import sequence_parallel_chunk_impl

from tests.ut.lora.lora_test_utils import make_lora_ctx
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops.fused_moe import prepare_finalize as pf
from vllm_ascend.ops.fused_moe.prepare_finalize import (
    _MC2_RUNNER_PADDING_MASK_KEY,
    PrepareAndFinalizeWithAll2All,
    PrepareAndFinalizeWithAllGather,
    PrepareAndFinalizeWithMC2,
)
from vllm_ascend.quantization.quant_type import QuantType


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
    def test_mc2_skips_runner_padding_mask_for_a5_megamoe(self, mock_tp_rank, mock_tp_size):
        # A5 (CANN_MEGAMOE_MXFP) MegaMoe takes x_active_mask=None, so the
        # masked tensor would be computed only for the operator call to drop
        # it. Every other combination still consumes the mask.
        is_padding = torch.tensor([False, True, True])
        context = self._runner_padding_context(torch.tensor([True, True, True, False]), 4, is_padding)
        cases = {
            # (moe_comm_type, use_mega_moe, a5, expected mask, cache written)
            "a5_megamoe": (MoECommType.FUSED_MC2, True, True, [True, True, True, False], False),
            "a3_megamoe": (MoECommType.FUSED_MC2, True, False, [True, False, False, False], True),
            "plain_fused_mc2": (MoECommType.FUSED_MC2, False, True, [True, False, False, False], True),
            "mc2": (MoECommType.MC2, True, True, [True, False, False, False], True),
        }
        for name, (comm_type, use_mega_moe, is_a5, expected, cache_written) in cases.items():
            with (
                self.subTest(case=name),
                patch(
                    "vllm_ascend.ops.fused_moe.prepare_finalize.get_current_hardware_profile",
                    return_value=SimpleNamespace(
                        supports=lambda capability, a5=is_a5: a5 and capability is HardwareCapability.CANN_MEGAMOE_MXFP
                    ),
                ),
            ):
                context.additional_kwargs.update(moe_comm_type=comm_type, use_mega_moe=use_mega_moe)
                context.additional_kwargs.pop(_MC2_RUNNER_PADDING_MASK_KEY, None)
                prepared = PrepareAndFinalizeWithMC2(self.moe_config).prepare(torch.randn(3, 8), torch.randn(3, 2))
                self.assertEqual(prepared.mc2_mask.tolist(), expected)
                self.assertEqual(_MC2_RUNNER_PADDING_MASK_KEY in context.additional_kwargs, cache_written)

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

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_allgather_and_all2all_lora_prepare_dp_pcp_and_split_indices(self, mock_fc):
        kw = {"max_tokens_across_dp": 3, "max_tokens_across_pcp": 3, "capturing": False}
        mock_fc.return_value = MagicMock(capturing=False, additional_kwargs=kw)
        h, lg, dp_g, mc = torch.randn(2, 4), torch.randn(2, 2), MagicMock(), self.moe_config
        mc.dp_size = 1
        cases: tuple[tuple[int, int, set[int], list[int] | None], ...] = (
            (0, 3, {0, 1}, [0, -1, 0]),
            (1, 3, {0, 1}, [1, -1, -1]),
            (1, 0, {0}, []),
            (1, 3, set(), None),
        )
        for r, n, sl, exp in cases:
            ctx = make_lora_ctx(no_lora=not sl, active=sl, loaded=sl, ep_slots=sl, tokens=[0, -1, 0, 1, -1])
            with (
                patch.object(pf, "get_tensor_model_parallel_world_size", return_value=2),
                patch.object(pf, "get_tensor_model_parallel_rank", return_value=r),
                patch("vllm_ascend.lora.fused_moe.is_forward_context_available", return_value=False),
            ):
                a2a = PrepareAndFinalizeWithAll2All(mc)
                a2a.set_lora_context(ctx)
                h_n, lg_n = torch.randn(n, 8, dtype=torch.bfloat16), torch.randn(n, 2, dtype=torch.bfloat16)
                a2a.prepare(h_n, lg_n, replace_allreduce=True, quant_type=QuantType.W4A8)
            self.assertEqual(ctx.split_lora_indices.tolist() if hasattr(ctx, "split_lora_indices") else None, exp)
        mc.dp_size, mc.pcp_size, mc.is_sequence_parallel, mc.dp_group = 2, 1, False, dp_g
        act = make_lora_ctx(active={0}, loaded={0}, tokens=[-1, 0])
        ag_lyr = PrepareAndFinalizeWithAllGather(mc)
        ag_lyr.set_lora_context(act)
        with self.assertRaisesRegex(NotImplementedError, "data_parallel_size > 1"):
            ag_lyr.prepare(h, lg)
        dp_g.all_gather.assert_not_called()
        pcp_g = MagicMock(all_gather=MagicMock(side_effect=lambda t, dim: torch.cat([t, t], dim=dim)))
        mc.dp_size, mc.pcp_size = 1, 2
        pcp_lyr = PrepareAndFinalizeWithAllGather(mc)
        for ctx, ec, eg in ((act, 3, [-1, 0, -1, -1, 0, -1]), (make_lora_ctx(no_lora=True, tokens=[-1, -1]), 2, None)):
            pcp_g.all_gather.reset_mock()
            pcp_lyr.set_lora_context(ctx)
            with (
                patch.object(pf, "get_pcp_group", return_value=pcp_g),
                patch.object(pf, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_pcp=3)),
            ):
                pcp_lyr.prepare(h, lg)
            got = ctx.gathered_lora_indices.tolist() if hasattr(ctx, "gathered_lora_indices") else None
            self.assertEqual((pcp_g.all_gather.call_count, got), (ec, eg))


@pytest.mark.parametrize("local_rows,stride", [(4, 4), (2, 4), (0, 4)])
def test_flat_ep_uses_single_ep_collective(monkeypatch, local_rows, stride):
    hidden = torch.arange(local_rows * 4, dtype=torch.float32).reshape(local_rows, 4)
    logits = torch.arange(local_rows * 2, dtype=torch.float32).reshape(local_rows, 2)
    ids = torch.arange(local_rows, dtype=torch.int32)
    group = MagicMock()
    group.all_gather.side_effect = lambda x, dim=0: torch.cat([x] * 8, dim=dim)
    group.reduce_scatter.side_effect = lambda x, dim=0: (x * 2).chunk(8, dim=dim)[0]
    monkeypatch.setattr(pf, "get_dynamic_mx_quant_scale_alg", lambda: 0)
    monkeypatch.setattr(pf, "get_ep_group", lambda: group)
    monkeypatch.setattr(pf, "get_pcp_group", lambda: pytest.fail("flat EP must not use PCP group"))
    monkeypatch.setattr(pf, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=stride, max_tokens_across_pcp=0))
    layer = PrepareAndFinalizeWithAllGather(
        SimpleNamespace(is_sequence_parallel=False, tp_size=1, dp_size=2, pcp_size=4, ep_size=8)
    )
    prepared = layer.prepare(hidden, logits)
    assert layer.flat_ep and prepared.hidden_states.shape == (stride * 8, 4)
    assert layer.all_gather_input_ids(ids).shape == (stride * 8,)
    torch.testing.assert_close(layer.finalize(prepared.hidden_states, False), hidden * 2)
    group.reduce_scatter.assert_called_once()


@pytest.mark.parametrize("local_rows,stride", [(4, 4), (3, 4), (0, 4)])
def test_prepare_owner_routes_packs_quantized_hidden_and_routes(monkeypatch, local_rows, stride):
    hidden = torch.arange(local_rows * 8, dtype=torch.bfloat16).reshape(local_rows, 8)
    weights = torch.arange(stride * 6, dtype=torch.float32).reshape(stride, 6) / 100
    ids = torch.tensor([[0, 1, 383, 2**24 - 1, -1, 7]], dtype=torch.int32).repeat(stride, 1)
    quantized = torch.arange(stride * 8, dtype=torch.int8).reshape(stride, 8)
    scales = torch.arange(stride, dtype=torch.float32) + 1
    calls = []

    def quantize(value, indices, **kwargs):
        assert torch.equal(value, torch.nn.functional.pad(hidden, (0, 0, 0, stride - local_rows)))
        assert torch.equal(indices, torch.zeros(stride, 1, dtype=torch.int32))
        assert kwargs["expert_num"] == 1 and kwargs["quant_mode"] == 1
        return quantized, None, None, scales

    def gather(tensor, dim):
        calls.append(tensor)
        return torch.cat([tensor] * 8, dim=dim)

    monkeypatch.setattr(pf.torch_npu, "npu_moe_init_routing_v2", quantize)
    monkeypatch.setattr(pf, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=stride))
    monkeypatch.setattr(pf, "get_ep_group", lambda: SimpleNamespace(all_gather=gather))
    method = PrepareAndFinalizeWithAllGather.__new__(PrepareAndFinalizeWithAllGather)
    gathered_hidden, topk_weights, topk_ids, pertoken_scale = method.prepare_owner_routes(hidden, weights, ids)
    assert method.flat_ep and method.num_tokens == local_rows and len(calls) == 2
    assert torch.equal(gathered_hidden, torch.cat([quantized] * 8))
    assert torch.equal(topk_weights, torch.cat([weights] * 8))
    assert torch.equal(topk_ids, torch.cat([ids] * 8))
    assert torch.equal(pertoken_scale, scales.repeat(8))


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

    def test_ep_path_lora_quant_skip_partial_rank_and_uneven_sp_slicing(self):
        ag, fm = "torch.ops.vllm.maybe_all_gather_and_maybe_unpad", "vllm_ascend.lora.fused_moe"
        x, lg, gs = torch.randn(2, 4, dtype=torch.bfloat16), torch.randn(2, 2, dtype=torch.bfloat16), torch.ones(4)
        gl, dq_ret = torch.tensor([-1, -1, 0, 0], dtype=torch.long), (torch.ones(2, 4, dtype=torch.int8), torch.ones(2))
        with (
            patch.object(pf, "get_dynamic_mx_quant_scale_alg", return_value=0),
            patch.object(pf, "get_tensor_model_parallel_world_size", return_value=2),
            patch.object(pf, "get_tensor_model_parallel_rank", return_value=1),
        ):
            for ctx, ret, exp_quant, exp_gathers in (
                (
                    make_lora_ctx(no_lora=False, active={0}, ep_slots={0}, tokens=[-1, -1, 0, 0]),
                    [x.repeat(2, 1), lg.repeat(2, 1), gl],
                    False,
                    3,
                ),
                (
                    make_lora_ctx(no_lora=True, active=set(), ep_slots=set(), tokens=[-1] * 4),
                    [x.repeat(2, 1), lg.repeat(2, 1)],
                    False,
                    2,
                ),
                (
                    None,
                    [x.repeat(2, 1), lg.repeat(2, 1), gs],
                    True,
                    3,
                ),
            ):
                lyr = PrepareAndFinalizeWithAllGather(MagicMock(is_sequence_parallel=True, pcp_size=1, dp_size=1))
                lyr.set_lora_context(ctx)
                with (
                    patch(ag, side_effect=ret) as g,
                    patch.object(pf.torch_npu, "npu_dynamic_quant", return_value=dq_ret, create=True) as mq,
                ):
                    res = lyr.prepare(x, lg, quant_type=QuantType.W8A8)
                self.assertEqual(
                    (mq.call_count, res.pertoken_scale is gs, g.call_count), (int(exp_quant), exp_quant, exp_gathers)
                )
                if ctx is not None and exp_gathers == 3:
                    self.assertEqual(
                        (g.call_args_list[2].args[0].tolist(), ctx.gathered_lora_indices.tolist()),
                        ([0, 0], gl.tolist()),
                    )
                elif ctx is not None:
                    self.assertFalse(hasattr(ctx, "gathered_lora_indices"))
            gt = [10, -1, 20, 30, 40]
            ctx = make_lora_ctx(active={10}, loaded={10}, ep_slots={10}, tokens=gt)
            ga, ep4 = torch.tensor(gt, dtype=torch.long).repeat(2), SimpleNamespace(world_size=4, rank_in_group=3)
            lyr = PrepareAndFinalizeWithAllGather(MagicMock(is_sequence_parallel=True, pcp_size=2, dp_size=1))
            lyr.set_lora_context(ctx)
            with (
                patch(ag, side_effect=[torch.randn(10, 4), torch.randn(10, 2), ga]) as g,
                patch(f"{fm}.is_forward_context_available", return_value=True),
                patch(f"{fm}.get_forward_context", return_value=SimpleNamespace(dp_metadata=object())),
                patch(f"{fm}.get_ep_group", return_value=ep4),
                patch("vllm_ascend.ops.register_custom_ops._get_ep_local_sizes", return_value=[3, 2, 3, 2]),
            ):
                lyr.prepare(x, lg)
            self.assertEqual(
                (g.call_args_list[2].args[0].tolist(), ctx.gathered_lora_indices.tolist()), ([30, 40], ga.tolist())
            )


@pytest.mark.parametrize("quant_type", [QuantType.W8A8, QuantType.W8A8MXFP])
def test_flat_eligible_8bit_preserves_pcp_prequantization(monkeypatch, quant_type):
    monkeypatch.setattr(pf, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=3, max_tokens_across_pcp=6))
    monkeypatch.setattr(pf, "get_dynamic_mx_quant_scale_alg", lambda: 0)
    dp = SimpleNamespace(all_gather=lambda x, dim: torch.cat([x] * 2, dim=dim))
    pcp_inputs = []

    def gather(x, dim):
        pcp_inputs.append(x)
        return torch.cat([x] * 4, dim=dim)

    monkeypatch.setattr(pf, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
    monkeypatch.setattr(pf, "get_ep_group", lambda: pytest.fail("8-bit path must retain prequantization"))
    dtype = torch.int8 if quant_type == QuantType.W8A8 else torch.float8_e4m3fn
    quantize = MagicMock(side_effect=lambda x, **kwargs: (x.to(dtype), torch.ones(x.shape[0], 1)))
    monkeypatch.setattr(pf.torch_npu, "npu_dynamic_quant", quantize)
    monkeypatch.setattr(pf.torch_npu, "npu_dynamic_mx_quant", quantize)
    config = SimpleNamespace(tp_size=1, dp_size=2, pcp_size=4, ep_size=8, dp_group=dp, is_sequence_parallel=False)
    prepare = PrepareAndFinalizeWithAllGather(config)
    assert prepare.can_use_flat_ep()
    output = prepare.prepare(torch.ones(3, 64, dtype=torch.bfloat16), torch.zeros(3, 8), quant_type=quant_type)
    quantize.assert_called_once()
    assert not prepare.flat_ep
    assert pcp_inputs[0].dtype == output.hidden_states.dtype == dtype
    assert output.hidden_states.shape == (24, 64)
    assert output.pertoken_scale.shape == (24, 1)
    assert len(pcp_inputs) == 3

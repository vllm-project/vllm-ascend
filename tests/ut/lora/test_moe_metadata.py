# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.lora.fused_moe import _recover_moe_lora_routing_allgather
from vllm_ascend.ops.fused_moe import prepare_finalize
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All, PrepareAndFinalizeWithAllGather


def _context():
    wrapper = SimpleNamespace(token_lora_indices=torch.tensor([-1, 0, 0]), lora_config=SimpleNamespace(max_loras=1))
    return SimpleNamespace(punica_wrapper=wrapper, dp_size=2, use_ep=False, top_k=1, ep_rank=0, local_num_experts=2)


class TestMoELoRAMetadata(TestCase):
    def test_dp_padding_and_expert_permutation(self):
        def gather(tensor, dim):
            peer = torch.tensor([0, -1, -1]) if tensor.ndim == 1 else torch.tensor([[3.0], [4.0], [5.0]])
            return torch.cat((tensor, peer), dim=dim)

        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        ctx = layer.lora_context = _context()
        layer.moe_config = SimpleNamespace(
            dp_size=2, pcp_size=1, is_sequence_parallel=False, dp_group=SimpleNamespace(all_gather=gather)
        )
        with patch.object(prepare_finalize, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=3)):
            output = layer.prepare(torch.tensor([[1.0], [2.0]]), torch.ones(2, 1))
        self.assertEqual(output.hidden_states.flatten().tolist(), [1, 2, 0, 3, 4, 5])
        self.assertEqual(ctx.gathered_lora_indices.tolist(), [-1, 0, -1, 0, -1, -1])
        rows = torch.tensor([3, 0, 4, 1, 2, 5])
        routes = torch.tensor([[1], [0], [1], [0], [0], [1]])
        _, slots = _recover_moe_lora_routing_allgather(ctx, rows, routes)
        self.assertEqual(slots.tolist(), [0, 0, -1, -1, -1, -1])

        # Gathered slots alone cannot establish which adapter is resident on an EP peer.
        ctx.use_ep = True
        with self.assertRaisesRegex(ValueError, "cross-DP adapter coordination"):
            _recover_moe_lora_routing_allgather(ctx, rows, routes)

    def test_already_sharded_alltoall_refreshes_slots(self):
        layer = object.__new__(PrepareAndFinalizeWithAll2All)
        layer.tp_rank, layer.tp_size = 1, 2
        ctx = layer.lora_context = _context()
        ctx.split_lora_indices = torch.tensor([-1, 0])
        layer.prepare(torch.ones(2, 3), torch.ones(2, 2), replace_allreduce=True)
        self.assertEqual(ctx.split_lora_indices.tolist(), [0, -1])

    def test_sequence_parallel_gathers_only_the_current_shard(self):
        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        ctx = layer.lora_context = _context()
        layer.moe_config = SimpleNamespace(dp_size=2, is_sequence_parallel=True)
        with (
            patch.object(prepare_finalize, "get_tensor_model_parallel_world_size", return_value=2),
            patch.object(prepare_finalize, "sequence_parallel_chunk", side_effect=lambda x: x.chunk(2)[1]),
            patch.object(
                torch.ops.vllm, "maybe_all_gather_and_maybe_unpad", side_effect=lambda x: torch.cat((x, x)), create=True
            ),
        ):
            layer.prepare(torch.ones(2, 3), torch.ones(2, 2))
        self.assertEqual(ctx.gathered_lora_indices.tolist(), [0, -1, 0, -1])

    def test_rejects_ambiguous_cross_dp_slots(self):
        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        layer.lora_context = _context()
        layer.lora_context.punica_wrapper.lora_config.max_loras = 2
        layer.moe_config = SimpleNamespace(dp_size=2)
        with self.assertRaisesRegex(ValueError, "max-loras"):
            layer.prepare(torch.ones(2, 3), torch.ones(2, 2))

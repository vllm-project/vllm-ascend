# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for the UBTree selector and draft checkpoint loader."""

from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm_ascend.models.qwen3_ubtree import Qwen3UBTreeModel, UBTreeSelector


class TestUBTreeSelector(TestCase):
    def setUp(self):
        self.selector = UBTreeSelector(
            {
                "architecture": "cp",
                "token_factorizer": "target_embedding_mlp",
                "hidden_projection_type": "shared",
                "depth_conditioning": "unary_correction_two_scale",
                "adds_unary_logits": True,
                "depth_condition_count": 15,
                "candidate_k": 64,
                "tree_budget": 64,
                "tree_depth_bonus": 0.0,
                "target_embedding_dim": 4,
                "rank": 256,
                "factorizer_hidden_width": 2,
            }
        )

    @torch.no_grad()
    def test_depth_scales_broadcast_over_predecessors(self):
        conditioner = self.selector.depth_conditioner
        conditioner.unary_log_scale[0] = torch.tensor(2.0).log()
        conditioner.correction_log_scale[-1] = torch.tensor(3.0).log()
        unary = torch.tensor([1.0, 2.0]).expand(2, 15, 2)
        correction = torch.tensor([[1, 0], [-1, 2]], dtype=torch.bfloat16).expand(2, 15, 2, 2)

        scores = conditioner(unary, correction)
        expected = torch.tensor([[2.0, 2.0], [0.0, 4.0]]).expand(2, 15, 2, 2).clone()
        expected[:, 0] = torch.tensor([[3.0, 4.0], [1.0, 6.0]])
        expected[:, -1] = torch.tensor([[4.0, 2.0], [-2.0, 8.0]])
        torch.testing.assert_close(scores, expected)

    @torch.no_grad()
    def test_codebooks_include_last_partial_chunk(self):
        embeddings = nn.Embedding.from_pretrained(torch.arange(-14, 14, dtype=torch.float32).view(7, 4))
        # Each MLP first averages the four inputs, then combines two identical SiLU outputs.
        signs = {"predecessor": 1, "successor": -1}
        for role, sign in signs.items():
            mlp = getattr(self.selector.tied_token_factorizer, f"{role}_mlp")
            mlp.input_projection.weight.fill_(0.25)
            mlp.output_projection.weight.fill_(sign * 0.5)

        self.selector.materialize_cache(embeddings, vocab_size=7, chunk_size=3)
        expected = nn.functional.silu(embeddings.weight.mean(dim=1, keepdim=True)).expand(7, 256)
        for role, sign in signs.items():
            with self.subTest(role=role):
                book = getattr(self.selector, f"{role}_codebook")
                self.assertTrue(book.is_contiguous())
                torch.testing.assert_close(book, sign * expected)
                self.assertNotIn(f"{role}_codebook", self.selector.state_dict())

    def test_load_weights_separates_selector_and_requires_complete_checkpoint(self):
        model = Qwen3UBTreeModel.__new__(Qwen3UBTreeModel)
        nn.Module.__init__(model)
        model.ubtree_selector = self.selector
        weights = {
            "hidden_projection.weight": torch.full((256, 4), 0.25),
            "depth_conditioner.unary_log_scale": torch.ones(15),
            "depth_conditioner.correction_log_scale": torch.zeros(15),
        }
        for role in ("predecessor", "successor"):
            prefix = f"tied_token_factorizer.{role}_mlp"
            weights[f"{prefix}.input_projection.weight"] = torch.ones(2, 4)
            weights[f"{prefix}.output_projection.weight"] = torch.ones(256, 2)

        backbone = {}
        with patch.object(DFlash2Qwen3ForCausalLM, "load_weights", side_effect=backbone.update):
            checkpoint = {f"ubtree_selector.{name}": value for name, value in weights.items()}
            checkpoint["model.hidden_norm.weight"] = torch.ones(4)
            model.load_weights(iter(checkpoint.items()))
            torch.testing.assert_close(backbone, {"hidden_norm.weight": torch.ones(4)})
            torch.testing.assert_close(self.selector.state_dict(), weights)

            del checkpoint["ubtree_selector.hidden_projection.weight"]
            with self.assertRaisesRegex(RuntimeError, "hidden_projection.weight"):
                model.load_weights(iter(checkpoint.items()))

    @torch.no_grad()
    def test_tree_builder_ranks_edges_with_checkpoint_scales_only_for_ubtree(self):
        from vllm_ascend.ops.triton.spec_decode.tree import mega_tree

        unary = torch.tensor([1.0, 0.0]).expand(1, 15, 2)
        correction = torch.tensor([0.0, 1.5]).expand(1, 15, 2, 2)
        conditioner = self.selector.depth_conditioner
        conditioner.unary_log_scale[0] = torch.tensor(2.0).log()
        ids = torch.arange(2).expand_as(unary)
        tokens = torch.empty((1, 15), dtype=torch.int32)
        parents = torch.empty((1, 16), dtype=torch.int32)

        # Replace only the two device kernels. Ranking and normalization use
        # the same PyTorch operations as the production tree builder.
        def top_child(candidate_ids, log_probs, slots, output, parent):
            return slots[0, :, 0, 0]

        with (
            patch.object(mega_tree, "_compute_dflash2_transition_bias", return_value=correction),
            patch.object(mega_tree, "build_tree_from_sorted_child_scores", side_effect=top_child),
        ):
            args = (ids, unary, None, None, None, None, tokens, parents)
            linear_scores = mega_tree.build_dflash2_tree(*args)
            conditioned = mega_tree.build_dflash2_tree(*args, depth_conditioner=conditioner)

        self.assertEqual(linear_scores.tolist(), [1] * 15)
        self.assertEqual(conditioned.tolist(), [0] + [1] * 14)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM


# TODO(vllm-project/vllm#71962): [PATCH] Track TreeHead.draft signature changes while retaining the NPU selector.
class MegaTreeHead:
    """Ascend counterpart of vLLM's ``TreeHead``."""

    def __init__(self, model: "DFlash2Qwen3ForCausalLM", candidate_size: int) -> None:
        selector = getattr(model, "ubtree_selector", None)
        if selector is None:
            selector = model.model.candidate_selector
        else:
            # Target embeddings are shared only after the draft has been loaded.
            selector.materialize_cache(model.model.embed_tokens, model.config.vocab_size)
        self.depth_conditioner = getattr(selector, "depth_conditioner", None)
        self.compute_candidates = model.compute_candidates
        self.candidate_size = candidate_size
        self.predecessor_codebook = selector.predecessor_codebook
        self.successor_codebook = selector.successor_codebook
        self.hidden_projection = selector.hidden_projection
        for book in (self.predecessor_codebook, self.successor_codebook):
            if (
                book.device.type != "npu"
                or book.ndim != 2
                or book.shape[-1] != 256
                or book.dtype != torch.bfloat16
                or not book.is_contiguous()
            ):
                raise ValueError("MegaTree requires contiguous rank-256 BF16 codebooks on Ascend")

    def draft(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        root: torch.Tensor,
        seeds: torch.Tensor,
        temperature: torch.Tensor,
        sample_pos: torch.Tensor,
        sample_idx_mapping: torch.Tensor,
        use_fp64_gumbel: bool,
        parent: torch.Tensor,
        drafts: torch.Tensor,
    ) -> None:
        """Build the next tree with the same interface as vLLM ``TreeHead``.

        MegaTree's candidate selector consumes hidden states instead of a
        vocabulary-logit matrix. The selector remains an internal detail of
        this head, so the public draft contract stays aligned with LiteTree.
        Sampling arguments are accepted for the common contract. MegaTree's
        best-first builder is deterministic and does not use them.
        """
        del logits, seeds, temperature, sample_pos, sample_idx_mapping, use_fp64_gumbel
        num_reqs, depth, _ = hidden.shape
        candidate_ids, unary_logits = self.compute_candidates(
            hidden.reshape(num_reqs * depth, -1), top_k=self.candidate_size
        )
        candidate_ids = candidate_ids.view(num_reqs, depth, self.candidate_size)
        unary_logits = unary_logits.view_as(candidate_ids)
        projected_hidden = hidden
        root_token_ids = root.reshape(num_reqs)
        from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_dflash2_tree

        # Ascend's unquantized GEMM expects a matrix during graph capture.
        projected = self.hidden_projection(projected_hidden.flatten(0, 1)).view(*projected_hidden.shape[:-1], -1)
        build_dflash2_tree(
            candidate_ids.contiguous(),
            unary_logits.contiguous(),
            projected.contiguous(),
            root_token_ids.contiguous(),
            self.predecessor_codebook,
            self.successor_codebook,
            drafts,
            parent,
            depth_conditioner=self.depth_conditioner,
        )

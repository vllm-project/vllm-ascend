# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8 UBTree draft and depth-conditioned selector for MegaTree."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM


class _TokenMLP(nn.Module):
    def __init__(self, hidden_size: int, width: int, rank: int):
        super().__init__()
        self.input_projection = nn.Linear(hidden_size, width, bias=False)
        self.output_projection = nn.Linear(width, rank, bias=False)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.output_projection(F.silu(self.input_projection(embeddings)))


class _TokenFactorizer(nn.Module):
    def __init__(self, hidden_size: int, width: int, rank: int):
        super().__init__()
        self.predecessor_mlp = _TokenMLP(hidden_size, width, rank)
        self.successor_mlp = _TokenMLP(hidden_size, width, rank)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.predecessor_mlp(embeddings), self.successor_mlp(embeddings)), dim=-1)


class _DepthConditioner(nn.Module):
    def __init__(self, depth: int):
        super().__init__()
        self.unary_log_scale = nn.Parameter(torch.zeros(depth))
        self.correction_log_scale = nn.Parameter(torch.zeros(depth))

    def forward(self, unary: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
        alpha = self.unary_log_scale.exp()[:, None, None]
        scale = self.correction_log_scale.exp()[:, None, None]
        scores = alpha * unary.unsqueeze(-2).to(correction.dtype) + scale * correction
        return scores.float()


class UBTreeSelector(nn.Module):
    """CP residual bigram selector. Parameter paths mirror ubtree_selector.*."""

    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        if (
            config["architecture"] != "cp"
            or config["token_factorizer"] != "target_embedding_mlp"
            or config["hidden_projection_type"] != "shared"
            or config["depth_conditioning"] != "unary_correction_two_scale"
            or not config["adds_unary_logits"]
        ):
            raise ValueError("Unsupported UBTree selector architecture")
        self.depth = int(config["depth_condition_count"])
        self.k = int(config["candidate_k"])
        self.budget = int(config["tree_budget"])
        self.depth_bonus = float(config["tree_depth_bonus"])
        hidden_size = int(config["target_embedding_dim"])
        rank = int(config["rank"])
        width = int(config["factorizer_hidden_width"])
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        self.tied_token_factorizer = _TokenFactorizer(hidden_size, width, rank)
        self.depth_conditioner = _DepthConditioner(self.depth)
        if (self.depth, self.k, rank, self.depth_bonus) != (15, 64, 256, 0.0):
            raise ValueError("Expected UBTree B16, 64 candidates, rank 256 and zero depth bonus")
        self.register_buffer("predecessor_codebook", None, persistent=False)
        self.register_buffer("successor_codebook", None, persistent=False)

    @torch.inference_mode()
    def materialize_cache(
        self, embed_tokens: Callable[[torch.Tensor], torch.Tensor], vocab_size: int, chunk_size: int = 4096
    ) -> None:
        """Precompute the two token factors after loading target and draft weights.

        Invoke the embedding lookup on every TP rank to handle sharded tables.
        Rebuild this cache after changing embeddings or factorizer parameters.
        """
        weight = self.hidden_projection.weight
        codebook = weight.new_empty((vocab_size, 2 * weight.shape[0]))
        for start in range(0, vocab_size, chunk_size):
            stop = min(start + chunk_size, vocab_size)
            ids = torch.arange(start, stop, device=weight.device)
            codebook[start:stop] = self.tied_token_factorizer(embed_tokens(ids))
        pred, succ = codebook.chunk(2, dim=-1)
        self.predecessor_codebook = pred.contiguous()
        self.successor_codebook = succ.contiguous()


class Qwen3UBTreeModel(DFlash2Qwen3ForCausalLM):
    """Reuse the TP candidate projection and MegaTree dispatch with a DFlash backbone."""

    model_cls = DFlashQwen3Model
    speculator_config_class = DFlashSpeculatorConfig

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        tree = get_tree_spec_config(vllm_config)
        if tree is None:
            raise ValueError("Qwen3UBTreeModel requires tree_spec_config")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = self.config.ubtree_config
        if not cfg.get("trained") or self.config.dflash_config.get("contract") != "flashflow_anchor_inclusive_v1":
            raise ValueError("Expected trained UBTree selector with anchor-inclusive draft block")
        if self.config.block_size != 16 or self.config.dflash_config["block_size"] != 16:
            raise ValueError("Expected an anchor plus 15 draft positions")
        self.ubtree_selector = UBTreeSelector(cfg)
        if tree.budget is not None and tree.budget > self.ubtree_selector.budget:
            raise ValueError("Tree budget exceeds the UBTree checkpoint limit")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        selector = {}

        def backbone():
            for name, weight in weights:
                name = name.removeprefix("model.")
                if name.startswith("ubtree_selector."):
                    selector[name.removeprefix("ubtree_selector.")] = weight
                else:
                    yield name, weight

        super().load_weights(backbone())
        self.ubtree_selector.load_state_dict(selector, strict=True)

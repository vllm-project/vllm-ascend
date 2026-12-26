from dataclasses import dataclass

import torch


@dataclass
class TreeProposal:
    """Draft workspace in batch order. Column i represents node i+1, with root ID zero."""

    tokens: torch.Tensor
    parents: torch.Tensor
    num_nodes: torch.Tensor

    @classmethod
    def for_tokens(cls, tokens: torch.Tensor) -> "TreeProposal":
        return cls(
            tokens=tokens,
            parents=torch.full_like(tokens, -1, dtype=torch.int32),
            num_nodes=tokens.new_zeros((tokens.shape[0],), dtype=torch.int32),
        )

    def __getitem__(self, rows: slice) -> "TreeProposal":
        return TreeProposal(self.tokens[rows], self.parents[rows], self.num_nodes[rows])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA input projection sharding with request-local recurrent state."""

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.distributed.parallel_state import GroupCoordinator

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.distributed.parallel_state import projection_tp

if TYPE_CHECKING:
    from .kda import Glm5NextLinearAttention


# TODO: Move this shared layout to a model-neutral module under ops/.
class KDAInputProjectionTPLayout:
    def __init__(self, group: GroupCoordinator | None, num_heads: int, head_dim: int):
        self.group = group
        self.size = group.world_size if group is not None else 1
        self.num_heads = num_heads
        self.heads = num_heads // self.size
        self.head_dim = head_dim
        self.width = self.heads * head_dim

    def prepare_input(
        self, hidden: torch.Tensor, gate_group: GroupCoordinator | None = None
    ) -> tuple[torch.Tensor, int]:
        local_tokens = hidden.shape[0]
        if projection_tp is not None and torch.compiler.is_compiling():
            # Dispatch already aligned the input of a compiled layer.
            return hidden, local_tokens
        dp_tokens = _EXTRA_CTX.max_tokens_across_dp
        # Kimi QKV and G reuse the same padded owner tensor. For nested
        # subgroups the wider group determines both exchanges. Non-nested
        # groups retain the common DP bound to keep overlapping peers aligned.
        group = self.group or gate_group
        if group is not None and gate_group is not None:
            if gate_group.world_size % group.world_size == 0:
                group = gate_group
            elif group.world_size % gate_group.world_size:
                group = None
        if projection_tp is not None and group is not None:
            counts = projection_tp.projection_token_counts(group)
            if counts is not None:
                dp_tokens = counts[1]
        capacity = max(local_tokens, dp_tokens) if dp_tokens is not None else local_tokens
        if capacity > local_tokens:
            hidden = F.pad(hidden, (0, 0, 0, capacity - local_tokens))
        return hidden, capacity

    def restore_qkv_beta(self, received: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
        qkv, beta = received.view(self.size, capacity, -1).split((3 * self.width, self.heads), dim=-1)
        qkv = qkv.view(self.size, capacity, 3, self.heads, self.head_dim)
        qkv = qkv.permute(1, 2, 0, 3, 4).reshape(capacity, -1)
        beta = beta.permute(1, 0, 2).reshape(1, capacity, self.num_heads)
        return qkv, beta

    def restore_gate(self, gate: torch.Tensor, capacity: int) -> torch.Tensor:
        gate = gate.view(self.size, capacity, self.heads, self.head_dim)
        return gate.transpose(0, 1).reshape(capacity, self.num_heads, self.head_dim)

    def all_to_all(self, tensor: torch.Tensor) -> torch.Tensor:
        assert self.group is not None
        output = torch.empty_like(tensor)
        dist.all_to_all_single(output, tensor, group=self.group.device_group)
        return output


class KDAInputProjectionTP(KDAInputProjectionTPLayout):
    def project(
        self, layer: "Glm5NextLinearAttention", hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        hidden, capacity = self.prepare_input(hidden)
        if capacity == 0:
            return None
        assert self.group is not None
        gathered = self.group.all_gather(hidden, dim=0)
        projected = layer.in_proj_qkvbfg_a(gathered)[0]
        qkv_beta, forget_a, gate_a = projected.split(
            (3 * self.width + self.heads, self.head_dim, self.head_dim), dim=-1
        )
        sent = qkv_beta.contiguous()
        received = torch.empty_like(sent)
        work = dist.all_to_all_single(received, sent, group=self.group.device_group, async_op=True)
        # Owner-local up-projections avoid sending their full-head outputs and
        # run while the QKV and beta exchange is in flight.
        start = self.group.rank_in_group * capacity
        forget = layer.f_b_proj(forget_a.narrow(0, start, capacity))[0]
        gate = layer.g_b_proj(gate_a.narrow(0, start, capacity))[0]
        assert work is not None
        work.wait()
        qkv, beta = self.restore_qkv_beta(received, capacity)
        forget = forget.view(1, capacity, layer.num_heads, self.head_dim)
        gate = gate.view(capacity, layer.num_heads, self.head_dim)
        return qkv, forget, beta, gate

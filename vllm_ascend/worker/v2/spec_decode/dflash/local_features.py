# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distribute the replicated DFlash context projection over token rows."""

import torch
import torch.nn.functional as F
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.utils.math_utils import cdiv


def project_context_shard(draft: torch.nn.Module, features: list[torch.Tensor], output: torch.Tensor) -> bool:
    """Write projected context in token order, or leave the native storage path in charge.

    The draft receives restored auxiliary tensors, regardless of how the target
    collected them. Only a replicated, row-independent FC can process disjoint
    token slices without synchronizing its inputs.
    """
    model = getattr(draft, "model", None)
    fc = getattr(model, "fc", None)
    if not isinstance(fc, ReplicatedLinear) or not getattr(model, "use_aux_hidden_state", False):
        return False
    if not model_parallel_is_initialized():
        return False

    group = get_tp_group()
    tokens, width = output.shape
    if group.world_size < 2 or tokens < group.world_size or fc.output_size != width:
        return False
    if not features or any(t.ndim != 2 or t.shape[0] < tokens for t in features):
        return False
    if sum(t.shape[1] for t in features) != fc.input_size:
        return False

    # Slice before concatenation to avoid materializing the full FC input on
    # every rank. Pad only the local tail for equal-sized all-gather inputs.
    rows = cdiv(tokens, group.world_size)
    start = group.rank_in_group * rows
    end = min(start + rows, tokens)
    local = torch.cat([t[start:end] for t in features], dim=-1)
    if local.shape[0] < rows:
        local = F.pad(local, (0, 0, 0, rows - local.shape[0]))
    projected = draft.combine_hidden_states(local.to(output.dtype))
    output.copy_(group.all_gather(projected.contiguous(), dim=0)[:tokens])
    return True

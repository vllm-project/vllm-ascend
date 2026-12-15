# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Shared helpers for EPLB mapping tests.

``map_to_physical_with_out`` is a CPU stand-in for the registered
``torch.ops.vllm.ascend_eplb_map_to_physical`` operator, accepting the
``out`` / ``out_dtype`` kwargs that the buffer-reuse path passes. It mirrors
``map_to_physical_for_ascend`` semantics: when ``out`` is given, write
in-place and return it; otherwise allocate (in ``out_dtype`` when given).
"""

import torch

from vllm_ascend.ops.fused_moe.eplb import map_to_physical


def map_to_physical_with_out(
    topk_ids: torch.Tensor,
    expert_replica_routing_table: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    result = map_to_physical(topk_ids, expert_replica_routing_table)
    if out is not None:
        out.copy_(result.to(out.dtype))
        return out
    if out_dtype is not None and result.dtype != out_dtype:
        return result.to(out_dtype)
    return result

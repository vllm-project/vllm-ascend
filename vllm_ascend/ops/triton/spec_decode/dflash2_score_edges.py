# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend dispatch for the upstream DFlash2 candidate-pair scoring kernel."""

import torch
from vllm.model_executor.models.qwen3_dflash2 import (
    dflash2_score_edges_fake as upstream_dflash2_score_edges_fake,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    dflash2_score_edges_impl,
)
from vllm.utils.torch_utils import direct_register_custom_op


def dflash2_score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    if candidate_ids.shape[-1] == 0:
        return candidate_ids.new_empty((*candidate_ids.shape, 0), dtype=torch.float32)
    return dflash2_score_edges_impl(
        predecessor_table,
        successor_table,
        candidate_ids,
        unary_logits,
        hidden,
        anchor_token_ids,
    )


dflash2_score_edges_fake = upstream_dflash2_score_edges_fake

direct_register_custom_op(
    op_name="ascend_dflash2_score_edges",
    op_func=dflash2_score_edges,
    fake_impl=dflash2_score_edges_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

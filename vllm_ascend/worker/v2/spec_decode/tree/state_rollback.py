# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Verification reads committed state only at the tree root."""

import torch


def predecessor_rows(plan):
    rows = torch.arange(plan["n"], device=plan["parent"].device)
    predecessor = torch.where(plan["tree_rows"], plan["parent"], rows - 1)
    return torch.where(plan["local"] > 0, predecessor, -1).long().contiguous()

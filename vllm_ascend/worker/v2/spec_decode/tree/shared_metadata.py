# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Share one per-step tree plan across the target's metadata groups."""


def attach_tree_plan(batch, metadata):
    plan = getattr(batch, "tree_plan", None)
    if plan is None:
        return
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata

    for value in metadata.values():
        if isinstance(value, AscendDSAV41Metadata):
            value.tree_plan = plan

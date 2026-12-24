# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Commit a verified path once, before a subsequent query can reuse scratch."""


def commit_verified(batch, acceptance):
    plan = batch.tree_plan
    active = acceptance.active & (plan["counts"] > 0)
    winners = plan["query_start_loc"][:-1] + acceptance.endpoint_node
    for publish in plan.pop("publish"):
        publish(plan, winners, active)

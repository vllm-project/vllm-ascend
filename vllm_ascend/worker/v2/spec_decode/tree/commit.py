# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Commit a verified path once, before a subsequent query can reuse scratch."""


def commit_verified(batch, acceptance):
    plan = batch.tree_plan
    active = acceptance.active & (plan["counts"] > 0)
    winners = plan["query_start_loc"][:-1] + acceptance.endpoint_node
    for publish in plan.pop("publish"):
        publish(plan, winners, active)


def publish_packed(plan, winners, active):
    import torch

    from vllm_ascend.ops.triton.spec_decode.tree.node_commit import commit_packed_scratch_rows_direct
    from vllm_ascend.ops.triton.spec_decode.tree.state_commit import commit_ring_rows

    # Descriptors use actual component addresses, never backing-storage IDs.
    # Keep the owners alive across all launches on the verification stream.
    descriptors = ([], [])
    for plane, alloc in plan["records"]:
        jobs = descriptors[int(plane.folded)]
        for req, start in enumerate(plan["req_cu"][:-1]):
            jobs.append(plane.descriptor(req, alloc.req_pages_cpu[req], alloc.req_lane_offsets_cpu[req], start))
    for folded, jobs in enumerate(descriptors):
        if not jobs:
            continue
        host = torch.tensor(jobs, dtype=torch.int64, pin_memory=True)
        desc = host.to(winners.device, non_blocking=True)
        commit_packed_scratch_rows_direct[(len(jobs),)](
            desc,
            plan["ancestors"],
            plan["depths"],
            plan["start"],
            winners,
            active,
            MAX_Q=plan["max_q"],
            FOLDED=bool(folded),
        )
    for ring, rows, blocks in plan["rings"]:
        commit_ring_rows[(plan["n_req"], ring.shape[1])](
            ring,
            rows,
            blocks,
            plan["query_start_loc"],
            plan["prefix"],
            plan["counts"],
            active,
            winners,
            plan["depths"],
            plan["ancestors"],
            PAGE=ring.stride(0),
            ROWS=ring.shape[1],
            WIDTH=rows.shape[1],
            MAX_Q=plan["max_q"],
        )
    plan.pop("bound", None)
    plan["records"].clear()
    plan["rings"].clear()

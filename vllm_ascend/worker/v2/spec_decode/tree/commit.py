# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Commit a verified path once, before a subsequent query can reuse scratch."""

import torch


def build_descriptors(plan):
    # Descriptors use actual component addresses, never backing-storage IDs.
    # Keep the owners alive across all launches on the verification stream.
    descriptors = ([], [])
    for plane, alloc in plan["records"]:
        jobs = descriptors[int(plane.folded)]
        for req in range(plan["n_req"]):
            jobs.append(plane.descriptor(req, alloc.req_pages_cpu[req], alloc.req_lane_offsets_cpu[req]))
    return [
        (
            bool(folded),
            torch.tensor(jobs, dtype=torch.int64, pin_memory=True).to(plan["start"].device, non_blocking=True),
        )
        for folded, jobs in enumerate(descriptors)
        if jobs
    ]


def ring_writes(plan, path, ring_size):
    """One writer per physical ring slot, even for prompts longer than the ring."""
    linear = plan["linear_lengths"]
    lengths = torch.where(linear > 0, linear, (path >= 0).sum(1, dtype=torch.int32))
    offsets = lengths[:, None] - 1 - torch.arange(ring_size, device=path.device, dtype=torch.int32)
    local = path.gather(1, offsets.clamp(0, path.shape[1] - 1).long())
    source = plan["query_start_loc"][:-1, None] + torch.where(linear[:, None] > 0, offsets, local)
    requests = torch.arange(path.shape[0], device=path.device, dtype=torch.int32)[:, None]
    requests = torch.where(offsets >= 0, requests, -1)
    return lengths, source.flatten(), requests.flatten(), offsets.flatten()


def commit_rows(plan, descriptors, path):
    from vllm_ascend.ops.triton.compressor.compressor_triton import write_pcp_ring_rows
    from vllm_ascend.ops.triton.spec_decode.tree.node_commit import commit_packed_scratch_rows_direct

    # Linear prompts already wrote their native packed pages. The C2 ring
    # was read-only for the whole batch and needs both types of request.
    if plan["mixed"]:
        path = path.masked_fill(plan["linear_lengths"][:, None] > 0, -1)
    for folded, desc in descriptors:
        commit_packed_scratch_rows_direct[(desc.shape[0],)](
            desc,
            path,
            plan["prefix"],
            STRIDE=path.stride(0),
            MAX_Q=plan["max_q"],
            FOLDED=folded,
        )
    if plan["rings"]:
        lengths, source, requests, offsets = ring_writes(plan, path, plan["rings"][0][0].shape[1])
        zeros = torch.zeros_like(lengths)
        for ring, rows, blocks in plan["rings"]:
            metadata = torch.stack((plan["prefix"].int(), lengths, zeros, zeros, blocks)).int()
            write_pcp_ring_rows(rows, ring, metadata, source, requests, offsets)


def predecessor_rows(plan):
    """Verification reads committed state only at the tree root."""
    rows = torch.arange(plan["n"], device=plan["parent"].device)
    predecessor = torch.where(plan["tree_rows"], plan["parent"], rows - 1)
    return torch.where(plan["local"] > 0, predecessor, -1).long().contiguous()

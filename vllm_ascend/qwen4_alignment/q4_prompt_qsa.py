"""Give every long prompt position the same single-request GBSA tile on actor and rollout."""

from functools import lru_cache

import torch
from vllm_ascend.qwen4_alignment.q4_gbsa import qsa_gbsa_attention

WIDTH = 1024
# At one 256-wide BF16 KV head, two 32K caches occupy 32 MiB per rank.
MAX_CANONICAL_TOKENS = 32768


@lru_cache(maxsize=8)
def _coordinates(device, stream, base):
    with torch.inference_mode(False), torch.no_grad():
        opts = dict(device=device, dtype=torch.int32)
        positions = torch.arange(base, base + WIDTH, **opts)
        tail = ((positions[:, None] + 1) // 4) * 4 + torch.arange(3, **opts)
        groups = torch.arange(512, **opts).expand(WIDTH, -1)
        dummy = torch.cat([groups, torch.where(tail <= positions[:, None], tail, -1)], 1)
        cu = torch.tensor([0, WIDTH], device=device, dtype=torch.int64)
        end = torch.tensor([base + WIDTH], **opts)
        return positions, torch.zeros_like(positions), cu, end, dummy


def prompt_qsa(q, k, v, ids, table, start, output):
    if start < 2048 or table.shape[0] != 1 or len(q) != len(ids):
        raise ValueError("Expected a single sparse prompt interval")
    if start < 8192 and len(q):
        take = min(len(q), 8192 - start)
        from vllm_ascend.qwen4_alignment.q4_prompt_union_lanes import logical_prompt

        logical_prompt(q[:take], k, v, ids[:take], table, start, output[:take], full_prompt=8192)
        if take < len(q):
            prompt_qsa(q[take:], k, v, ids[take:], table, start + take, output[take:])
        return output
    stop = start + len(q)
    live_pages = (stop + 127) // 128
    if table.shape[1] < live_pages:
        raise ValueError("Incomplete live prompt page table")
    stream = torch.npu.current_stream(q.device).npu_stream
    full_pages = ((stop + WIDTH - 1) // WIDTH) * WIDTH // 128
    if 128 * full_pages > MAX_CANONICAL_TOKENS:
        raise ValueError("Canonical attention exceeds its scratch bound")
    real = table[0, :live_pages]
    if full_pages > live_pages:
        real = torch.cat((real, real[:1].expand(full_pages - live_pages)))
    addresses = real.long()
    local_k = k.index_select(0, addresses)
    local_v = v.index_select(0, addresses)
    local_table = torch.arange(full_pages, device=q.device, dtype=table.dtype)[None]
    for base in range(start // WIDTH * WIDTH, stop, WIDTH):
        left, right = max(start, base), min(stop, base + WIDTH)
        src = slice(left - start, right - start)
        dst = slice(left - base, right - base)
        positions, requests, cu, end, dummy = _coordinates(q.device, stream, base)
        npage = (base + WIDTH) // 128
        pages = local_table[:, :npage]
        if right - left == WIDTH:
            query, selection = q[src].contiguous(), ids[src]
        else:
            query = q.new_zeros((WIDTH, *q.shape[1:]))
            selection = dummy.clone()
            query[dst].copy_(q[src])
            selection[dst].copy_(ids[src])
        result = torch.empty_like(query)
        qsa_gbsa_attention(
            query,
            local_k[:npage],
            local_v[:npage],
            selection,
            pages,
            requests,
            positions,
            end,
            result,
            query_start_loc=cu,
            max_query_len=WIDTH,
            packed_stable=True,
        )
        output[src].copy_(result[dst])
    return output

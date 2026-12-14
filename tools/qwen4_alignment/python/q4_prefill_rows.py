"""Run dense and sparse QSA only on their respective packed query rows."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch


prompt_spans = ContextVar("q4_attention_prompt_spans", default=None)


@dataclass
class Group:
    rows: object
    requests: object
    token_request: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    max_count: int
    pages: int


def make_groups(spans, rows, device):
    if spans is None or sum(n for _, n, _ in spans) != rows:
        return None
    from q4_prompt_qsa import MAX_CANONICAL_TOKENS

    groups = [[], []]
    prompt_intervals = []
    offset = 0
    for request, (start, count, prompt_prefix) in enumerate(spans):
        dense = max(0, min(count, 2048 - start))
        grouped = max(dense, min(count, min(prompt_prefix, MAX_CANONICAL_TOKENS) - start))
        if dense:
            groups[0].append((request, offset, dense, start + dense))
        if grouped > dense:
            prompt_intervals.append((request, offset + dense, grouped - dense, start + dense))
        if count > grouped:
            groups[1].append((request, offset + grouped, count - grouped, start + count))
        offset += count
    if all(start + count <= 2048 for start, count, _ in spans):
        return None

    def pack(records):
        if not records:
            return None
        reqs, first, count, lens = zip(*records)
        limit = first[-1] + count[-1]
        if sum(count) == limit - first[0]:
            selection = slice(first[0], limit)
        else:
            selection = torch.tensor(
                [j for _, s, n, _ in records for j in range(s, s + n)], device=device
            )
        take = None if reqs == tuple(range(len(spans))) else torch.tensor(reqs, device=device)
        offsets = [0]
        for size in count:
            offsets.append(offsets[-1] + size)
        # Input segment boundaries are host-owned. Transfer once and share across layers.
        tokens = torch.tensor(
            [i for i, n in enumerate(count) for _ in range(n)], device=device, dtype=torch.int32
        )
        starts = torch.tensor(offsets, device=device, dtype=torch.int64)
        ends = torch.tensor(lens, device=device, dtype=torch.int32)
        return Group(selection, take, tokens, starts, ends, max(count), (max(lens) + 127) // 128)

    return (pack(groups[0]), pack(groups[1]), tuple(prompt_intervals))


def run_groups(groups, q, k, v, ids, table, positions, output):
    from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention
    from q4_logical_sparse import logical
    from q4_prompt_qsa import prompt_qsa

    dense, response, intervals = groups
    for request, offset, count, start in intervals:
        rows = slice(offset, offset + count)
        prompt_qsa(q[rows], k, v, ids[rows], table[request : request + 1], start, output[rows])
    for grouped, group in zip((True, False), (dense, response)):
        if group is None:
            continue
        idx = group.rows
        pages = table[:, : group.pages]
        if group.requests is not None:
            pages = pages.index_select(0, group.requests)
        selection = isinstance(idx, slice)
        qq, ii, pp = (t[idx] if selection else t.index_select(0, idx) for t in (q, ids, positions))
        dst = output[idx] if selection else torch.empty_like(qq)
        if grouped:
            qsa_gbsa_attention(
                qq,
                k,
                v,
                ii,
                pages,
                group.token_request,
                pp,
                group.lengths,
                dst,
                query_start_loc=group.starts,
                max_query_len=group.max_count,
                packed_stable=True,
            )
        else:
            logical(
                qq,
                k,
                v,
                ii,
                pages,
                group.token_request,
                pp,
                group.lengths,
                dst,
                cu=group.starts,
                max_query=group.max_count,
            )
        if not selection:
            output.index_copy_(0, idx, dst)
    return output

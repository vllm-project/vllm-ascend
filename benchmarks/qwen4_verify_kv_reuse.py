# SPDX-License-Identifier: Apache-2.0
"""Offline analysis and matched BF16 GBSA workloads for Qwen4Exp verification."""

import argparse
import json
from itertools import combinations

import torch


def analyze(
    sparse_idx,
    sparse_count,
    visible,
    query_start_loc,
    token_to_req,
    valid_rows,
    block_table,
    *,
    ratio,
    page_size,
    head_dim,
    int8=False,
):
    """Analyze one prepared layer/step outside capture. visible is per row."""
    heads, rows, width = sparse_idx.shape
    if ratio <= 0 or page_size % ratio or page_size <= 0 or head_dim <= 0:
        raise ValueError("Invalid group, page or head size")
    if sparse_count.shape != (heads, rows) or any(x.shape != (rows,) for x in (visible, token_to_req, valid_rows)):
        raise ValueError("Inconsistent row or head dimensions")
    starts = query_start_loc.tolist()
    tables = block_table.tolist()
    if len(starts) != len(tables) + 1 or starts[0] != 0 or starts != sorted(starts) or starts[-1] > rows:
        raise ValueError("Invalid query boundaries")
    valid = valid_rows.tolist()
    if any(valid[starts[-1] :]):
        raise ValueError("Valid row outside query boundaries")
    idx, counts = sparse_idx.tolist(), sparse_count.tolist()
    lengths, owners = visible.tolist(), token_to_req.tolist()
    records = []
    for req, table in enumerate(tables):
        active = [i for i in range(starts[req], starts[req + 1]) if valid[i]]
        if not active:
            continue
        for i in active:
            if not -len(tables) <= owners[i] < len(tables) or owners[i] % len(tables) != req:
                raise ValueError("Request mapping disagrees with query boundaries")
            if not 0 <= lengths[i] <= len(table) * page_size:
                raise ValueError("Invalid visible length")
        for head in range(heads):
            selections = []
            for i in active:
                count = counts[head][i]
                if not 0 <= count <= width:
                    raise ValueError("Invalid sparse count")
                groups = idx[head][i][:count]
                if len(set(groups)) != count:
                    raise ValueError("Duplicate group in row; leave on baseline")
                selected = set()
                for group in groups:
                    if not 0 <= group < lengths[i] // ratio:
                        raise ValueError("Invalid or future complete group")
                    page, offset = divmod(group * ratio, page_size)
                    if table[page] < 0:
                        raise ValueError("Unmapped page")
                    selected.add((group, table[page], offset))
                selections.append(selected)
            union = set.union(*selections)
            m = sum(map(len, selections))
            residuals = [lengths[i] % ratio for i in active]
            records.append(
                dict(
                    request=req,
                    head=head,
                    rows=len(active),
                    M=m,
                    U=len(union),
                    potential=1 - len(union) / m if m else None,
                    pages=len({page for _, page, _ in union}),
                    residual_rows=sum(bool(x) for x in residuals),
                    residual_tokens=sum(residuals),
                    pairwise=[len(a & b) / len(a | b) if a or b else None for a, b in combinations(selections, 2)],
                )
            )
    m = sum(r["M"] for r in records)
    u = sum(r["U"] for r in records)
    kv_bytes = ratio * 2 * head_dim * (1 if int8 else 2)
    return dict(
        M=m,
        U=u,
        potential=1 - u / m if m else None,
        kv_bytes=m * kv_bytes,
        ideal_kv_bytes=u * kv_bytes,
        dynamic_k_scale_bytes=m * ratio * 4 if int8 else 0,
        ideal_dynamic_k_scale_bytes=u * ratio * 4 if int8 else 0,
        records=records,
    )


CASES = ("identical", "partial", "disjoint")


def synthetic(case, q, context, batch):
    """Use four groups per sampled page. Reserve the final page for causal tails."""
    pages = (context + 127) // 128
    if case not in CASES or not 1 <= q <= 8 or pages < 2 or context - q < (pages - 1) * 128:
        raise ValueError("Unsupported case, query count or context")
    sampled = torch.linspace(0, pages - 2, min(128, pages - 1)).long()
    offsets = torch.arange(4).expand(q, 4).clone()
    shared = {"identical": 4, "partial": 2, "disjoint": 0}[case]
    offsets[:, shared:] += torch.arange(q)[:, None] * (4 - shared)
    groups = (sampled[None, :, None] * 32 + offsets[:, None, :]).flatten(1).repeat(batch, 1)
    visible = torch.arange(context - q + 1, context + 1).repeat(batch)
    tail = visible[:, None] // 4 * 4 + torch.arange(3)
    compact = torch.cat((groups, tail.masked_fill(tail >= visible[:, None], -1)), dim=1).int()
    table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages)
    owners = torch.arange(batch, dtype=torch.int32).repeat_interleave(q)
    starts = torch.arange(batch + 1) * q
    return compact, visible, table, owners, starts


def run(args):
    q, batch = args.queries, args.batch
    cases = [args.case] if args.case else list(CASES)
    if args.npu:
        import torch_npu  # noqa: F401

        from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention

        torch.manual_seed(42)
        query = torch.randn(batch * q, 6, 256, dtype=torch.bfloat16, device="npu")
        cache_shape = (batch * (args.context // 128), 128, 1, 256)
        key = torch.randn(cache_shape, dtype=query.dtype, device="npu")
        value = torch.randn_like(key)
        output = torch.empty_like(query)
        lengths = torch.full((batch,), args.context, dtype=torch.int32, device="npu")

    for trial in range(3 if args.npu else 1):
        for case in cases[trial:] + cases[:trial]:
            compact, visible, table, owners, starts = synthetic(case, q, args.context, batch)
            # Synthetic rows contain only valid groups. Never export NPU indices during profiling.
            idx = compact[None, :, :-3]
            counts = torch.full((1, q * batch), idx.shape[-1], dtype=torch.int32)
            report = analyze(
                idx,
                counts,
                visible,
                starts,
                owners,
                torch.ones(batch * q, dtype=torch.bool),
                table,
                ratio=4,
                page_size=128,
                head_dim=256,
            )
            if args.npu:
                compact, positions, table, owners, starts = (
                    t.to("npu") for t in (compact, visible - 1, table, owners, starts)
                )
                inputs = (query, key, value, compact, table, owners, positions, lengths, output)
                for _ in range(5):
                    qsa_gbsa_attention(*inputs, query_start_loc=starts, max_query_len=q)
                torch.npu.synchronize()
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):
                    qsa_gbsa_attention(*inputs, query_start_loc=starts, max_query_len=q)
                end.record()
                end.synchronize()
                report["adapter_ms"] = start.elapsed_time(end) / args.iterations
            print(json.dumps({**vars(args), "case": case, "trial": trial, **report}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, choices=[1, 2, 4, 6, 8], default=4)
    parser.add_argument("--context", type=int, choices=[2048, 8192, 32768, 65536], default=2048)
    parser.add_argument("--batch", type=int, choices=[1, 8, 32], default=1)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--iterations", type=int, default=50)
    options = parser.parse_args()
    if options.iterations < 1:
        parser.error("iterations must be positive")
    run(options)

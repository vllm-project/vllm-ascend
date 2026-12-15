# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check A2/A3 CANN V3 candidate production and QSLI consumption on one leased NPU."""

import argparse
import hashlib
import json
from importlib import import_module
from itertools import accumulate
from typing import NamedTuple

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

HEADS = 64
WIDTH = 128
TOPK = 1024
PAGE_SIZE = 128
CANDIDATE_COUNT = 2048
CANDIDATE_WIDTH = 8


class Fixture(NamedTuple):
    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    query_scale: torch.Tensor
    key_scale: torch.Tensor
    pages: torch.Tensor
    query_counts: tuple[int, ...]
    cache_lengths: tuple[int, ...]
    residuals: tuple[int, ...]
    ratio: int


def make_fixture(query_counts, cache_lengths, residuals, ratio):
    generator = torch.Generator().manual_seed(71)
    num_rows = sum(query_counts)
    num_pages = tuple((length + PAGE_SIZE - 1) // PAGE_SIZE for length in cache_lengths)
    total_pages = sum(num_pages)
    query = torch.randint(-90, 90, (num_rows, HEADS, WIDTH), dtype=torch.int8, generator=generator)
    key = torch.randint(-90, 90, (total_pages, PAGE_SIZE, 1, WIDTH), dtype=torch.int8, generator=generator)
    weights = torch.rand(num_rows, HEADS, generator=generator).half()
    query_scale = torch.rand(num_rows, HEADS, generator=generator).mul_(0.005).add_(0.005).half()
    key_scale = torch.rand(total_pages, PAGE_SIZE, 1, generator=generator).mul_(0.005).add_(0.005).half()
    shuffled = torch.randperm(total_pages, generator=generator)
    pages = torch.zeros((len(num_pages), max(num_pages)), dtype=torch.int32)
    for batch, (ids, count) in enumerate(zip(shuffled.split(num_pages), num_pages)):
        pages[batch, :count] = ids
    return Fixture(query, key, weights, query_scale, key_scale, pages, query_counts, cache_lengths, residuals, ratio)


def to_paged_npu(tensor, stride):
    if stride == 1:
        return tensor.npu()
    storage = torch.empty((tensor.size(0) * stride, *tensor.shape[1:]), dtype=tensor.dtype, device="npu")
    view = storage[::stride]
    view.copy_(tensor)
    return view


def npu_inputs(fixture, stride):
    query, key, weights, q_scale, k_scale, pages, query_counts, lengths, residuals, ratio = fixture
    common = dict(
        cu_seqlens_q=torch.tensor([0, *accumulate(query_counts)], dtype=torch.int32, device="npu"),
        seqused_k=torch.tensor(lengths, dtype=torch.int32, device="npu"),
        cmp_residual_k=torch.tensor(residuals, dtype=torch.int32, device="npu") if ratio > 1 else None,
        max_seqlen_q=max(query_counts),
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    tensors = (query.npu(), to_paged_npu(key, stride), weights.npu(), q_scale.npu(), to_paged_npu(k_scale, stride))
    plan_kwargs = dict(batch_size=len(lengths), max_seqlen_k=max(lengths), **common)
    score_kwargs = dict(block_table=pages.npu(), return_value=0, **common)
    return tensors, plan_kwargs, score_kwargs


def cpu_rows(fixture):
    query, keys, weights, query_scales, key_scales, pages, query_counts, cache_lengths, residuals, ratio = fixture
    row = 0
    for batch, (query_count, cache_len, residual) in enumerate(zip(query_counts, cache_lengths, residuals)):
        num_pages = (cache_len + PAGE_SIZE - 1) // PAGE_SIZE
        table = pages[batch, :num_pages].long()
        k = keys[table].reshape(-1, WIDTH)[:cache_len].float()
        k_scale = key_scales[table].reshape(-1)[:cache_len].float()
        for local_row in range(query_count):
            visible = max(0, (cache_len * ratio + residual - query_count + local_row + 1) // ratio)
            scores = (query[row].float() @ k.T / 1024).clamp_min(0).half().float()
            scores = (scores * (weights[row] * query_scales[row]).float().unsqueeze(-1)).sum(0) * k_scale
            scores[visible:] = -torch.inf
            yield scores, visible
            row += 1


def padded_candidate_rows(fixture):
    generator = torch.Generator().manual_seed(93)
    requested_lengths = (0, 1, 3, 129, 513, 0, 17, 270)
    shape = (sum(fixture.query_counts), 1)
    blocks = torch.full((*shape, CANDIDATE_COUNT), -1, dtype=torch.int32)
    lengths = torch.zeros(shape, dtype=torch.int32)
    row = 0
    for query_count, cache_len in zip(fixture.query_counts, fixture.cache_lengths):
        potential_blocks = (cache_len + CANDIDATE_WIDTH - 1) // CANDIDATE_WIDTH
        for _ in range(query_count):
            randomized = torch.randperm(potential_blocks, generator=generator)[:CANDIDATE_COUNT]
            blocks[row, 0, : randomized.numel()] = randomized.int()
            lengths[row, 0] = min(requested_lengths[row], randomized.numel())
            row += 1
    return blocks, lengths


def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def check_topk(result, cpu, candidate_ids=None, candidate_lengths=None):
    result = result.cpu().reshape(len(cpu), TOPK).long()
    valid_counts = []
    for row, (values, _) in enumerate(cpu):
        if candidate_ids is not None:
            block_ids = torch.arange(values.numel()) // CANDIDATE_WIDTH
            valid_blocks = candidate_ids[row, 0, : candidate_lengths[row, 0]]
            values = values.masked_fill(~torch.isin(block_ids, valid_blocks), -torch.inf)
        found = result[row]
        assert (found >= -1).all(), (row, found.min().item())
        valid = found[found >= 0]
        top = min(TOPK, int(values.isfinite().sum()))
        assert valid.numel() == valid.unique().numel() == top, (row, top, valid)
        assert (valid < values.numel()).all(), (row, valid)
        assert values[valid].isfinite().all(), (row, valid)
        torch.testing.assert_close(
            values[valid].sort(descending=True).values, values.topk(top).values, rtol=1e-4, atol=1e-6
        )
        valid_counts.append(top)
    return {"valid_topk": valid_counts, "topk_sha256": fingerprint(result)}


def check_producer(fixture, cpu, topk, block_ids, block_lengths):
    stats = check_topk(topk, cpu)
    block_ids = block_ids.cpu()
    block_lengths = block_lengths.cpu()
    assert block_ids.shape == (sum(fixture.query_counts), 1, CANDIDATE_COUNT)
    assert block_lengths.shape == block_ids.shape[:-1]
    for row, (scores, visible) in enumerate(cpu):
        block_count = (visible + CANDIDATE_WIDTH - 1) // CANDIDATE_WIDTH
        count = int(block_lengths[row, 0])
        assert count == min(CANDIDATE_COUNT, block_count), (row, count, block_count)
        ids = block_ids[row, 0, :count].long()
        assert ids.unique().numel() == count and ((ids >= 0) & (ids < block_count)).all(), (row, ids)
        if count:
            block_scores = F.pad(scores[:visible], (0, block_count * CANDIDATE_WIDTH - visible), value=-torch.inf)
            block_scores = block_scores.reshape(block_count, CANDIDATE_WIDTH).amax(dim=-1)
            # The producer always includes the block containing the newest visible token.
            block_scores[-1] = torch.inf
            torch.testing.assert_close(
                block_scores[ids].sort(descending=True).values, block_scores.topk(count).values, rtol=1e-4, atol=1e-6
            )
    valid_columns = torch.arange(CANDIDATE_COUNT) < block_lengths.unsqueeze(-1)
    active_ids = block_ids.masked_fill(~valid_columns, -1)
    stats.update(candidate_lengths=block_lengths.flatten().tolist(), candidate_ids_sha256=fingerprint(active_ids))
    return stats


def run_case(name, *, ratio, provider, metadata_lengths):
    residuals = (1, 0) if ratio == 2 else (0, 0)
    if name == "producer":
        fixture = make_fixture((4, 3), (18432, 3072), residuals, ratio)
        stride = 1
    else:
        fixture = make_fixture((5, 3), (6144, 2176), residuals, ratio)
        stride = 2
    tensors, plan_kwargs, score_kwargs = npu_inputs(fixture, stride)
    cpu = list(cpu_rows(fixture))
    print(
        json.dumps(
            dict(
                case=name,
                provider=provider,
                stage="inputs",
                ratio=ratio,
                key_stride=tensors[1].stride(),
                key_scale_stride=tensors[4].stride(),
            )
        ),
        flush=True,
    )

    legacy = provider == "legacy"
    if legacy:
        from vllm_ascend.utils import enable_custom_op

        assert enable_custom_op(), "The isolated legacy vLLM-Ascend extension is required"
        qli_ops = qsli_ops = torch.ops._C_ascend
    else:
        qli_ops = import_module("cann_ops_transformer.ops.attention.quant_lightning_indexer_v2")
        qsli_ops = import_module("cann_ops_transformer.ops.attention.quant_sparse_lightning_indexer")

    plan_args = (HEADS, 1, WIDTH, TOPK, 2)
    score_args = (*tensors, TOPK, 2)
    candidate_kwargs = dict(candidate_topk_blocks=CANDIDATE_COUNT, candidate_block_size=CANDIDATE_WIDTH)
    if name == "producer":
        print(json.dumps(dict(case=name, provider=provider, stage="producer_metadata")), flush=True)
        if legacy:
            plan = qli_ops.npu_quant_lightning_indexer_v2_metadata(*plan_args, **plan_kwargs)
            scores = qli_ops.npu_quant_lightning_indexer_v3(
                *score_args, metadata=plan, candidate_mode=1, **candidate_kwargs, **score_kwargs
            )
        else:
            plan = qli_ops.quant_lightning_indexer_metadata(*plan_args, **candidate_kwargs, **plan_kwargs)
            torch.npu.synchronize()
            scores = qli_ops.quant_lightning_indexer(*score_args, metadata=plan, **candidate_kwargs, **score_kwargs)
        topk, _, blocks, lengths = scores
        stats = check_producer(fixture, cpu, topk, blocks, lengths)
        print(json.dumps(dict(case=name, provider=provider, stage="producer_correct", **stats)), flush=True)
    else:
        blocks, lengths = padded_candidate_rows(fixture)
        blocks, lengths = blocks.npu(), lengths.npu()

    print(
        json.dumps(
            dict(case=name, provider=provider, stage="consumer_metadata", explicit_lengths=metadata_lengths or legacy)
        ),
        flush=True,
    )
    if legacy:
        plan = qsli_ops.npu_quant_sparse_lightning_indexer_metadata(
            *plan_args, candidate_block_length=lengths, **plan_kwargs
        )
    else:
        plan = qsli_ops.quant_sparse_lightning_indexer_metadata(
            *plan_args,
            candidate_block_length=lengths if metadata_lengths else None,
            candidate_block_size=CANDIDATE_WIDTH,
            **plan_kwargs,
        )
    torch.npu.synchronize()
    assert plan.shape == (1024,) and plan.dtype == torch.int32
    print(json.dumps(dict(case=name, provider=provider, stage="consumer_compute")), flush=True)
    if legacy:
        selected, _, _, _ = qli_ops.npu_quant_lightning_indexer_v3(
            *score_args,
            metadata=plan,
            candidate_topk_index=blocks,
            candidate_block_length=lengths,
            candidate_mode=2,
            **candidate_kwargs,
            **score_kwargs,
        )
    else:
        from vllm_ascend.models.deepseek_v41.cann_indexer import pad_cann_qsli_candidates

        # Deliberately dirty tails in the mask fixture exercise the adapter.
        # The model performs this once in V3 before publishing the table.
        blocks = pad_cann_qsli_candidates(blocks, lengths)
        selected, _ = qsli_ops.quant_sparse_lightning_indexer(
            *score_args,
            metadata=plan,
            candidate_block_indices=blocks,
            candidate_block_size=CANDIDATE_WIDTH,
            **score_kwargs,
        )
    stats = check_topk(selected, cpu, blocks.cpu(), lengths.cpu())
    print(json.dumps(dict(case=name, provider=provider, stage="consumer_correct", **stats)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("official", "legacy"), default="official")
    parser.add_argument("--case", choices=("mask", "producer", "all"), default="all")
    parser.add_argument("--ratio", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--metadata-lengths",
        action="store_true",
        help="Probe explicit QSLI plan lengths separately from the documented None branch",
    )
    args = parser.parse_args()
    assert torch.npu.device_count() == 1, "Expose only one leased NPU to this probe"
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    for name in ("mask", "producer") if args.case == "all" else (args.case,):
        run_case(
            name,
            ratio=args.ratio,
            provider=args.provider,
            metadata_lengths=args.metadata_lengths,
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main()

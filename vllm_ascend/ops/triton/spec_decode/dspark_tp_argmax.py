# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _TL_RAND_MIN


@triton.jit
def _partial_argmax(
    logits_ptr,
    scores_ptr,
    ids_ptr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    part = tl.program_id(0)
    row = part // CHUNKS
    col = part % CHUNKS * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(logits_ptr + row * STRIDE + col, col < WIDTH, other=-float("inf")).to(tl.float32)
    # Ignore NaNs but preserve infinities, including an all-negative-infinity row.
    bits = x.to(tl.int32, bitcast=True)
    value = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, -float("inf"), x)
    best = tl.max(value, axis=0)
    first = tl.min(tl.where(value == best, col, WIDTH), axis=0)
    tl.store(scores_ptr + part, best)
    tl.store(ids_ptr + part, first)


@triton.jit(do_not_specialize=["rows"])
def _merge_argmax(
    parts_ptr, out_ptr, rows, WIDTH: tl.constexpr, CHUNKS: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    shard = k // CHUNKS
    offset = (2 * shard * rows + row) * CHUNKS + k % CHUNKS
    scores = tl.load(parts_ptr + offset, shard < TP, other=-float("inf"))
    local = tl.load(parts_ptr + offset + rows * CHUNKS, shard < TP, other=0.0).to(tl.int32, bitcast=True)
    best = tl.max(scores, axis=0)
    winner = tl.min(tl.where((shard < TP) & (scores == best), local + shard * WIDTH, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr + row, winner.to(tl.int64))


def _local_maxima(logits: torch.Tensor) -> torch.Tensor:
    rows, width = logits.shape
    block = 8192
    chunks = triton.cdiv(width, block)
    # Pack FP32 scores and int32 IDs into one collective without a numeric conversion.
    parts = logits.new_empty((2, rows, chunks), dtype=torch.float32)
    _partial_argmax[(rows * chunks,)](
        logits, parts[0], parts[1].view(torch.int32), logits.stride(0), width, chunks, block
    )
    return parts


def dspark_tp_argmax(logits: torch.Tensor, group) -> torch.Tensor:
    """Select the lowest global ID at the maximum score over equal vocabulary shards."""
    rows, width = logits.shape
    gathered = group.all_gather(_local_maxima(logits), dim=0)
    chunks = gathered.shape[-1]
    result = logits.new_empty(rows, dtype=torch.int64)
    tp = group.world_size
    _merge_argmax[(rows,)](gathered, result, rows, width, chunks, tp, triton.next_power_of_2(tp * chunks))
    return result


@triton.jit(do_not_specialize=["start"])
def _mask_stop_tokens_kernel(
    logits, mapping, pos, minimum, counts, stops, start, WIDTH: tl.constexpr, STOP_STRIDE: tl.constexpr
):
    row = tl.program_id(0)
    req = tl.load(mapping + row).to(tl.int32)
    n = tl.load(counts + req)
    active = tl.load(pos + row) + 1 < tl.load(minimum + req)
    # A scalar loop visits only the active stop IDs, including sharded boundary IDs.
    if active:
        for j in range(0, n):
            tok = tl.load(stops + req * STOP_STRIDE + j) - start
            if (tok >= 0) & (tok < WIDTH):
                tl.store(logits + row * WIDTH + tok, -float("inf"))


def mask_stop_tokens_(logits, mapping, pos, minimum, counts, stops, rank):
    """Mask local stop token scores in place on a contiguous TP vocabulary shard."""
    rows, width = logits.shape
    _mask_stop_tokens_kernel[(rows,)](
        logits, mapping, pos, minimum, counts, stops, rank * width, width, stops.stride(0)
    )


@triton.jit
def _verify_argmax(
    choices, draft, cu, mapping, pos, seeds, rates, sampled, count, STRIDE: tl.constexpr, SYNTHETIC: tl.constexpr
):
    q = tl.program_id(0)
    req = tl.load(mapping + q)
    start = tl.load(cu + q)
    end = tl.load(cu + q + 1)
    seed = tl.load(seeds + req)
    keep = True
    length = tl.full((), 1, tl.int32)
    for i in range(end - start - 1):
        if keep:
            row = start + i
            target = tl.load(choices + row)
            proposal = tl.load(draft + row + 1)
            if SYNTHETIC:
                # Match the NPU rejection sampler's per-position random draw.
                step_seed = tl.randint(seed, tl.load(pos + row).to(tl.int32))
                u = tl.max(tl.rand(step_seed, tl.arange(0, 1)).to(tl.float32), axis=0)
                keep &= (tl.maximum(u, _TL_RAND_MIN) < tl.load(rates + i)) & (proposal >= 0)
                target = tl.where(keep, proposal.to(tl.int64), target)
            else:
                keep &= target == proposal
            tl.store(sampled + q * STRIDE + i, target)
            length += keep
    if keep:
        tl.store(sampled + q * STRIDE + length - 1, tl.load(choices + end - 1))
    tl.store(count + q, length)


def verify_greedy_target(
    choices: torch.Tensor,
    draft: torch.Tensor,
    cu: torch.Tensor,
    mapping: torch.Tensor,
    pos: torch.Tensor,
    seeds: torch.Tensor,
    rates: torch.Tensor | None,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return accepted drafts followed by the first rejected target or the bonus token."""
    sampled = choices.new_empty((mapping.numel(), steps + 1))
    count = choices.new_empty(mapping.numel(), dtype=torch.int32)
    _verify_argmax[(mapping.numel(),)](
        choices, draft, cu, mapping, pos, seeds, rates, sampled, count, steps + 1, rates is not None, num_warps=1
    )
    return sampled, count

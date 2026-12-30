# SPDX-License-Identifier: Apache-2.0
"""Fused DFlash2 scoring and budgeted best-first search."""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
)
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import _resolve_triton_ascend_op

index_select_simd = _resolve_triton_ascend_op("index_select_simd")

# Operand rows packed per program by the scoring kernel.
_PACK_ROWS = 16
# Ranked children per parent row. A parent contributes at most one child per
# output slot, so any ranked width >= budget selects the same nodes; the two
# buckets keep the best-first constexpr domain small for JIT warmup.
_RANKED_WIDTHS = (32, 64)


@triton.jit
def _pack_dflash2_score_operands_kernel(
    ids,
    hidden,
    root,
    pred,
    succ,
    left,
    right,
    PRED_VOCAB: tl.constexpr,
    SUCC_VOCAB: tl.constexpr,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
):
    panel = tl.program_id(0)
    batch_depth = panel // (C // ROWS)
    start = panel * ROWS
    row = tl.arange(0, ROWS)
    rank = tl.arange(0, R)
    child = tl.load(ids + start + row).to(tl.int32)
    if batch_depth % D == 0:
        parent = tl.full((ROWS,), tl.load(root + batch_depth // D).to(tl.int32), tl.int32)
    else:
        parent = tl.load(ids + start - C + row).to(tl.int32)
    pred_panel = index_select_simd(pred, 0, parent, [PRED_VOCAB, R], [-1, 0], [-1, R])
    succ_panel = index_select_simd(succ, 0, child, [SUCC_VOCAB, R], [-1, 0], [-1, R])
    state = tl.load(hidden + batch_depth * R + rank).to(tl.float32)
    weighted = (pred_panel.to(tl.float32) * state[None, :]).to(tl.bfloat16)
    offsets = (start + row[:, None]) * R + rank[None, :]
    tl.store(left + offsets, weighted)
    tl.store(right + offsets, succ_panel)


class PackDflash2ScoreOperandsKernel(
    AscendTritonJitKernel["PackDflash2ScoreOperandsKernel.CompileKey"]
):
    kernel = _pack_dflash2_score_operands_kernel

    @dataclass(frozen=True)
    class CompileKey:
        pred_vocab: int
        succ_vocab: int
        rows: int
        depth: int
        candidates: int
        rank: int
        ids_dtype: torch.dtype

    def dispatch(
        self,
        *,
        pred_vocab: int,
        succ_vocab: int,
        rows: int,
        depth: int,
        candidates: int,
        rank: int,
        ids_dtype: torch.dtype,
    ) -> "PackDflash2ScoreOperandsKernel.CompileKey":
        return self.CompileKey(pred_vocab, succ_vocab, rows, depth, candidates, rank, ids_dtype)

    def get_warmup_keys(
        self,
        *,
        pred_vocab: int,
        succ_vocab: int,
        depth: int,
        candidates: int,
        rank: int,
        ids_dtype: torch.dtype,
    ) -> list["PackDflash2ScoreOperandsKernel.CompileKey"]:
        # The whole constexpr set is pinned by the DFlash2 checkpoint and the
        # candidate lattice, so each registration expands to exactly one key.
        return self._trace_dispatch(self.dispatch)(
            pred_vocab=int(pred_vocab),
            succ_vocab=int(succ_vocab),
            rows=_PACK_ROWS,
            depth=int(depth),
            candidates=int(candidates),
            rank=int(rank),
            ids_dtype=ids_dtype,
        )

    def warmup_inputs(self, compile_key: "PackDflash2ScoreOperandsKernel.CompileKey") -> dict[str, Any]:
        return dict(
            ids=TritonWarmupTensor(compile_key.ids_dtype, shape=(compile_key.depth, compile_key.candidates)),
            hidden=TritonWarmupTensor(torch.bfloat16, shape=(compile_key.rank,)),
            root=TritonWarmupTensor(compile_key.ids_dtype, shape=(1,)),
            pred=TritonWarmupTensor(torch.bfloat16, shape=(compile_key.pred_vocab, compile_key.rank)),
            succ=TritonWarmupTensor(torch.bfloat16, shape=(compile_key.succ_vocab, compile_key.rank)),
            left=TritonWarmupTensor(torch.bfloat16, shape=(1, compile_key.candidates, compile_key.rank)),
            right=TritonWarmupTensor(torch.bfloat16, shape=(1, compile_key.candidates, compile_key.rank)),
            PRED_VOCAB=compile_key.pred_vocab,
            SUCC_VOCAB=compile_key.succ_vocab,
            ROWS=compile_key.rows,
            D=compile_key.depth,
            C=compile_key.candidates,
            R=compile_key.rank,
            grid_size=1,
        )

    @kernel_launcher
    def __call__(
        self,
        ids: torch.Tensor,
        hidden: torch.Tensor,
        root: torch.Tensor,
        pred: torch.Tensor,
        succ: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
        *,
        PRED_VOCAB: int,
        SUCC_VOCAB: int,
        ROWS: int,
        D: int,
        C: int,
        R: int,
        grid_size: int,
    ) -> LaunchSpec:
        return (grid_size,), {"enable_auto_bind_sub_block": False}


_PACK_DFLASH2_SCORE_OPERANDS_KERNEL = PackDflash2ScoreOperandsKernel()


def _compute_dflash2_transition_bias(ids, hidden, root, pred, succ):
    requests, depth, candidates = ids.shape
    rank = hidden.shape[-1]
    # The scoring kernel packs fixed rows per program and indexes rank lanes.
    assert candidates % _PACK_ROWS == 0, f"candidates must be a multiple of {_PACK_ROWS}, got {candidates}"
    assert rank > 0 and rank & (rank - 1) == 0, f"rank must be a power of two, got {rank}"
    rows = _PACK_ROWS
    left = pred.new_empty((requests * depth, candidates, rank))
    right = succ.new_empty(left.shape)
    _PACK_DFLASH2_SCORE_OPERANDS_KERNEL(
        ids,
        hidden,
        root,
        pred,
        succ,
        left,
        right,
        PRED_VOCAB=pred.shape[0],
        SUCC_VOCAB=succ.shape[0],
        ROWS=rows,
        D=depth,
        C=candidates,
        R=rank,
        grid_size=requests * depth * candidates // rows,
    )
    return torch.bmm(left, right.transpose(1, 2)).view(requests, depth, candidates, candidates)


@triton.jit
def _add_edge(prefix, edge):
    score = prefix + edge
    low = -3.4028234663852886e38
    return tl.where(score == score, tl.maximum(score, low), low)


@triton.jit(do_not_specialize=["budget", "token_stride"])
def _build_tree_best_first_kernel(
    ids,
    values,
    slot_ids,
    out_tokens,
    out_parents,
    budget,
    token_stride,
    DRAFT_DEPTH: tl.constexpr,
    NUM_CANDIDATES_PER_DEPTH: tl.constexpr,
    NUM_SORTED_CHILDREN: tl.constexpr,
    LANES: tl.constexpr,
    ID_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH
    values += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    slot_ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    lane = tl.arange(0, LANES)
    pending = tl.where(lane == 0, _add_edge(0.0, tl.load(values)), -float("inf"))
    prefixes = tl.full((LANES,), 0.0, tl.float32)
    cursors = tl.full((LANES,), 0, tl.int32)
    descriptor = tl.full((LANES,), 0, tl.int32)
    # Child row probabilities are sorted. Adding the same prefix preserves
    # this order. Rounded ties are resolved in favor of the earlier child.
    for node in tl.range(1, budget + 1):
        best = tl.max(pending, 0)
        parent = tl.min(tl.where(pending == best, lane, LANES), 0)
        own = lane == parent
        cursor = tl.sum(tl.where(own, cursors, 0), 0)
        prefix = tl.sum(tl.where(own, prefixes, 0.0), 0)
        slot = tl.load(slot_ids + cursor).to(tl.int32)
        depth = cursor // (NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN)
        row = ((depth + 1) * NUM_CANDIDATES_PER_DEPTH + slot) * NUM_SORTED_CHILDREN
        next_score = _add_edge(
            prefix,
            tl.load(values + tl.minimum(cursor + 1, DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1)),
        )
        child_score = _add_edge(
            best,
            tl.load(values + tl.minimum(row, DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1)),
        )
        next_score = tl.where(cursor % NUM_SORTED_CHILDREN < NUM_SORTED_CHILDREN - 1, next_score, -float("inf"))
        child_score = tl.where(depth + 1 < DRAFT_DEPTH, child_score, -float("inf"))
        pending = tl.where(lane == node, child_score, tl.where(own, next_score, pending))
        cursors = tl.where(lane == node, row, tl.where(own, cursor + 1, cursors))
        prefixes = tl.where(lane == node, best, prefixes)
        record = depth * NUM_CANDIDATES_PER_DEPTH + slot + ID_BLOCK * parent
        descriptor = tl.where(lane == node - 1, record, descriptor)

    token_index = descriptor % ID_BLOCK
    all_tokens = tl.arange(0, ID_BLOCK)
    ids_ub = tl.load(ids + all_tokens, all_tokens < DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH, other=0).to(tl.int32)
    valid = lane < budget
    tl.store(out_tokens + req * token_stride + lane, tl.gather(ids_ub, token_index, 0), valid)
    tl.store(out_parents + req * (budget + 1) + lane + 1, descriptor // ID_BLOCK, valid)


class BuildTreeBestFirstKernel(AscendTritonJitKernel["BuildTreeBestFirstKernel.CompileKey"]):
    kernel = _build_tree_best_first_kernel

    @dataclass(frozen=True)
    class CompileKey:
        depth: int
        candidates: int
        width: int
        lanes: int
        id_block: int
        ids_dtype: torch.dtype
        slots_dtype: torch.dtype

    def dispatch(
        self,
        *,
        depth: int,
        candidates: int,
        width: int,
        lanes: int,
        id_block: int,
        ids_dtype: torch.dtype,
        slots_dtype: torch.dtype,
    ) -> "BuildTreeBestFirstKernel.CompileKey":
        return self.CompileKey(depth, candidates, width, lanes, id_block, ids_dtype, slots_dtype)

    def get_warmup_keys(
        self,
        *,
        depth: int,
        candidates: int,
        budget: int,
        ids_dtype: torch.dtype,
        slots_dtype: torch.dtype,
    ) -> list["BuildTreeBestFirstKernel.CompileKey"]:
        # Width and LANES are bucketed, so the whole constexpr domain is
        # reachable from the startup configuration alone.
        return self._trace_dispatch(self.dispatch)(
            depth=int(depth),
            candidates=int(candidates),
            width=_ranked_width(int(budget), int(candidates)),
            lanes=max(32, triton.next_power_of_2(int(budget))),
            id_block=triton.next_power_of_2(int(depth) * int(candidates)),
            ids_dtype=ids_dtype,
            slots_dtype=slots_dtype,
        )

    def warmup_inputs(self, compile_key: "BuildTreeBestFirstKernel.CompileKey") -> dict[str, Any]:
        # budget and token_stride are do_not_specialize, so their warmup
        # values only need the inferred integer type.
        return dict(
            ids=TritonWarmupTensor(compile_key.ids_dtype, shape=(compile_key.depth, compile_key.candidates)),
            values=TritonWarmupTensor(
                torch.float32, shape=(compile_key.depth, compile_key.candidates, compile_key.width)
            ),
            slot_ids=TritonWarmupTensor(
                compile_key.slots_dtype, shape=(compile_key.depth, compile_key.candidates, compile_key.width)
            ),
            out_tokens=TritonWarmupTensor(
                torch.int32, shape=(1, compile_key.width), strides=(compile_key.width, 1)
            ),
            out_parents=TritonWarmupTensor(torch.int32, shape=(1, 2)),
            budget=1,
            token_stride=1,
            DRAFT_DEPTH=compile_key.depth,
            NUM_CANDIDATES_PER_DEPTH=compile_key.candidates,
            NUM_SORTED_CHILDREN=compile_key.width,
            LANES=compile_key.lanes,
            ID_BLOCK=compile_key.id_block,
            grid_size=1,
        )

    @kernel_launcher
    def __call__(
        self,
        ids: torch.Tensor,
        values: torch.Tensor,
        slot_ids: torch.Tensor,
        out_tokens: torch.Tensor,
        out_parents: torch.Tensor,
        *,
        budget: int,
        token_stride: int,
        DRAFT_DEPTH: int,
        NUM_CANDIDATES_PER_DEPTH: int,
        NUM_SORTED_CHILDREN: int,
        LANES: int,
        ID_BLOCK: int,
        grid_size: int,
    ) -> LaunchSpec:
        return (grid_size,), {"enable_auto_bind_sub_block": False}


_BUILD_TREE_BEST_FIRST_KERNEL = BuildTreeBestFirstKernel()


def _ranked_width(budget: int, candidates: int) -> int:
    """Bucket the ranked width so the constexpr set stays {32, 64}.

    A parent contributes at most one child per output slot, so any ranked
    width >= budget selects the same nodes as the exact per-budget width.
    """
    return min(candidates, _RANKED_WIDTHS[1] if budget > _RANKED_WIDTHS[0] else _RANKED_WIDTHS[0])


def build_tree_from_sorted_child_scores(
    candidate_token_ids, sorted_child_log_probs, sorted_child_candidate_slots, tokens, parents
):
    requests, depth, candidates = candidate_token_ids.shape
    budget = tokens.shape[1]
    width = sorted_child_log_probs.shape[-1]
    if width not in _RANKED_WIDTHS or width > candidates:
        raise ValueError(
            f"MegaTree best-first expansion requires a ranked width of 32 or 64, got {width}"
        )
    assert 1 <= budget <= 128, f"budget must be in [1, 128], got {budget}"
    # The kernel writes parents at a dense budget+1 row pitch and tokens
    # column-major inside each row; only the token row pitch may be padded.
    assert parents.is_contiguous() and parents.stride(1) == 1, "parents must be contiguous"
    assert tokens.stride(1) == 1, "tokens rows must be inner-contiguous"
    _BUILD_TREE_BEST_FIRST_KERNEL(
        candidate_token_ids,
        sorted_child_log_probs,
        sorted_child_candidate_slots,
        tokens,
        parents,
        budget=budget,
        token_stride=tokens.stride(0),
        DRAFT_DEPTH=depth,
        NUM_CANDIDATES_PER_DEPTH=candidates,
        NUM_SORTED_CHILDREN=width,
        LANES=max(32, triton.next_power_of_2(budget)),
        ID_BLOCK=triton.next_power_of_2(depth * candidates),
        grid_size=requests,
    )


def build_dflash2_tree(
    candidate_ids,
    unary_logits,
    projected_hidden,
    root_token_ids,
    predecessor_codebook,
    successor_codebook,
    tokens,
    parents,
):
    """Fill each request's configured budget from its normalized transition rows."""
    corrections = _compute_dflash2_transition_bias(
        candidate_ids, projected_hidden, root_token_ids, predecessor_codebook, successor_codebook
    )
    scores = corrections.float() + unary_logits.float().unsqueeze(2)
    # Bucket the ranked width to the {32, 64} constexpr domain; see
    # _ranked_width for why this selects the same nodes.
    width = _ranked_width(tokens.shape[1], candidate_ids.shape[-1])
    values, slots = torch.topk(torch.log_softmax(scores, dim=-1), width, dim=-1, sorted=True)
    return build_tree_from_sorted_child_scores(candidate_ids, values, slots, tokens, parents)


def register_mega_tree_warmup(
    *,
    pred_vocab: int,
    succ_vocab: int,
    depth: int,
    candidates: int,
    rank: int,
    budget: int,
    ids_dtype: torch.dtype = torch.int64,
    slots_dtype: torch.dtype = torch.int64,
) -> bool:
    """Register the MegaTree proposal kernels for one draft configuration.

    The codebook shapes and the tree budget are only final once the
    speculator exists, so this runs from ``kernel_warmup`` inside its own
    activation window rather than from any component ``__init__``. No-op
    outside an active window.
    """
    _PACK_DFLASH2_SCORE_OPERANDS_KERNEL.register_warmup(
        pred_vocab=pred_vocab,
        succ_vocab=succ_vocab,
        depth=depth,
        candidates=candidates,
        rank=rank,
        ids_dtype=ids_dtype,
    )
    _BUILD_TREE_BEST_FIRST_KERNEL.register_warmup(
        depth=depth,
        candidates=candidates,
        budget=budget,
        ids_dtype=ids_dtype,
        slots_dtype=slots_dtype,
    )
    return True

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build a verification expert pool, then emit logical IDs and weights."""

import math
from collections.abc import Callable

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.model_executor.expert_pool import CONTRIBUTOR, RESTRICTED
from vllm_ascend.model_executor.expert_pool import UNRESTRICTED as UNRESTRICTED

# Keep the original DeepSeek default for offload and existing pool callers.
TOP_K = 6


@triton.jit
def _pick_expert(score, expert, remaining, BLOCK: tl.constexpr):
    best = tl.max(tl.where(remaining, score, -float("inf")), 0)
    return tl.min(tl.where(remaining & (score == best), expert, BLOCK), 0)


@triton.jit
def _build_pool(
    logits_ptr,
    roles_ptr,
    bias_ptr,
    raw_scores_ptr,
    votes_ptr,
    ROW_STRIDE: tl.constexpr,
    EXPERT_STRIDE: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    SUFFIX_EXPERTS: tl.constexpr,
    CONTRIBUTOR_ROLE: tl.constexpr,
    RESTRICTED_ROLE: tl.constexpr,
    K: tl.constexpr,
    native_ids_ptr=None,
    IS_SIGMOID: tl.constexpr = False,
):
    with tl.extra.cann.extension.scope(core_mode="vector"):
        row = tl.program_id(0)
        expert = tl.arange(0, BLOCK)
        valid = expert < EXPERTS
        role = tl.load(roles_ptr + row)
        selected = tl.full((BLOCK,), False, tl.int1)
        if native_ids_ptr is not None and role == CONTRIBUTOR_ROLE:
            # The exact native anchor votes even if its tie-breaking differs
            # from the fused suffix selection. Invalid IDs match no lanes.
            for slot in tl.static_range(K):
                native_id = tl.load(native_ids_ptr + row * K + slot)
                if native_ids_ptr.dtype.element_ty == tl.int64:
                    # Check the full ID before narrowing it to a lane index.
                    native_id = tl.where((native_id >= 0) & (native_id < EXPERTS), native_id, -1).to(tl.int32)
                selected |= expert == native_id
        elif native_ids_ptr is None or role == RESTRICTED_ROLE:
            x = tl.load(logits_ptr + row * ROW_STRIDE + expert * EXPERT_STRIDE, valid, 0).to(tl.float32)
            if IS_SIGMOID:
                raw = tl.sigmoid(x)
            else:
                # Above 20 softplus rounds to x in FP32. Bound exp even in the
                # unselected branch, preserving small-score rounding and ties.
                SOFTPLUS_THRESHOLD: tl.constexpr = 20.0
                exp_input = tl.where(x > SOFTPLUS_THRESHOLD, SOFTPLUS_THRESHOLD, x)
                softplus = tl.where(x > SOFTPLUS_THRESHOLD, x, tl.log(tl.exp(exp_input) + 1.0))
                raw = tl.sqrt(softplus)
            tl.store(raw_scores_ptr + row * EXPERTS + expert, raw, valid)
            VOTE_STEPS: tl.constexpr = K if native_ids_ptr is None else SUFFIX_EXPERTS
            if native_ids_ptr is None:
                limit = tl.where(role == CONTRIBUTOR_ROLE, K, tl.where(role == RESTRICTED_ROLE, SUFFIX_EXPERTS, 0))
            else:
                limit = SUFFIX_EXPERTS
            if limit > 0:
                score = raw + tl.load(bias_ptr + expert, valid, 0.0)
                remaining = valid & (tl.abs(score) < float("inf"))
                for i in tl.static_range(VOTE_STEPS):
                    picked = _pick_expert(score, expert, remaining, BLOCK)
                    chosen = remaining & (expert == picked)
                    selected = selected | (chosen & (i < limit))
                    remaining = remaining & ~chosen
                if native_ids_ptr is None:
                    tl.atomic_add(votes_ptr + expert, 1, selected, sem="relaxed")
        if native_ids_ptr is not None:
            tl.atomic_add(votes_ptr + expert, 1, valid & selected, sem="relaxed")


@triton.jit
def _finish_route(
    raw_scores_ptr,
    roles_ptr,
    bias_ptr,
    votes_ptr,
    weights_ptr,
    ids_ptr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    RESTRICTED_ROLE: tl.constexpr,
    K: tl.constexpr,
    SCALING: tl.constexpr,
    native_weights_ptr=None,
    native_ids_ptr=None,
    RENORMALIZE: tl.constexpr = True,
):
    with tl.extra.cann.extension.scope(core_mode="vector"):
        row = tl.program_id(0)
        expert = tl.arange(0, BLOCK)
        valid = expert < EXPERTS
        role = tl.load(roles_ptr + row)
        # Triton vectors need power-of-two extents; only the first K lanes are stored.
        OUTPUT_BLOCK: tl.constexpr = triton.next_power_of_2(K)
        out = tl.arange(0, OUTPUT_BLOCK)
        output = row * K + out
        use_native = role != RESTRICTED_ROLE
        if native_ids_ptr is None or role == RESTRICTED_ROLE:
            allowed = tl.load(votes_ptr + expert, valid, 0) > 0
            raw = tl.load(raw_scores_ptr + row * EXPERTS + expert, valid, 0.0)
            score = raw + tl.load(bias_ptr + expert, valid, 0.0)
            remaining = valid & (tl.abs(score) < float("inf")) & ((role != RESTRICTED_ROLE) | allowed)
            ids = tl.full((OUTPUT_BLOCK,), 0, tl.int32)
            for i in tl.static_range(K):
                picked = _pick_expert(score, expert, remaining, BLOCK)
                ids = tl.where(out == i, picked, ids)
                remaining = remaining & (expert != picked)
            # Check all slots once, after the unrolled selection loop.
            selected = (out < K) & (ids < EXPERTS)
            safe_ids = tl.where(selected, ids, 0)
            weights = tl.where(selected, tl.gather(raw, safe_ids, axis=0), 0.0)
            if native_ids_ptr is not None:
                use_native = tl.sum(selected.to(tl.int32), 0) != K
            if RENORMALIZE:
                denom = tl.sum(weights, 0)
                if native_ids_ptr is None:
                    # Keep the legacy denominator floor.
                    NORMALIZATION_EPS: tl.constexpr = 1e-20
                    denom = tl.maximum(denom, NORMALIZATION_EPS)
                else:
                    normalizable = denom > 0.0
                    use_native = use_native | ~normalizable
                    denom = tl.where(normalizable, denom, 1.0)
                weights = weights / denom
            if native_ids_ptr is None or not use_native:
                tl.store(ids_ptr + output, safe_ids.to(ids_ptr.dtype.element_ty), out < K)
                tl.store(weights_ptr + output, (weights * SCALING).to(weights_ptr.dtype.element_ty), out < K)
        if native_ids_ptr is not None and use_native:
            # Copy in the native dtypes, without scaling or arithmetic.
            native_ids = tl.load(native_ids_ptr + output, out < K, 0)
            native_weights = tl.load(native_weights_ptr + output, out < K, 0)
            tl.store(ids_ptr + output, native_ids, out < K)
            tl.store(weights_ptr + output, native_weights, out < K)


def _check_buffer(name, tensor, shape, dtype, device):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} with shape {shape} on the logits device")


def route_experts(
    logits: torch.Tensor,
    roles: torch.Tensor,
    bias: torch.Tensor,
    raw: torch.Tensor,
    votes: torch.Tensor,
    suffix_experts: int,
    scaling: float,
    *,
    reduce_votes: Callable[[torch.Tensor], torch.Tensor] | None = None,
    top_k: int = TOP_K,
    scoring_func: str = "sqrtsoftplus",
    renormalize: bool = True,
    native_weights: torch.Tensor | None = None,
    native_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route FP32 logits through a shared pool, overwriting only ``raw`` and ``votes``.

    All tensors must share a device. Logits may be strided; roles, bias and
    scratch are contiguous. Supplying the contiguous native pair gives anchor
    votes from native IDs and preserves native outputs for all unrestricted and
    underfull rows. Without it, the caller must ensure every restricted row
    has at least ``top_k`` candidates. Scratch must not alias any input.

    The optional ``reduce_votes`` callback combines TP-local votes before
    selection. All participating ranks must invoke it in the same order with
    contiguous INT32 vectors of shape (experts,) on the logits device.
    Metadata checks do not synchronize the device.
    """
    if logits.layout != torch.strided or logits.ndim != 2 or logits.dtype != torch.float32:
        raise ValueError("logits must be a strided 2D FP32 tensor")
    rows, experts = logits.shape
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if experts < top_k:
        raise ValueError(f"expert-pool routing requires at least {top_k} experts")
    if scoring_func not in ("sqrtsoftplus", "sigmoid"):
        raise ValueError("scoring_func must be sqrtsoftplus or sigmoid")
    if type(renormalize) is not bool:
        raise ValueError("renormalize must be a boolean")
    if (native_weights is None) != (native_ids is None):
        raise ValueError("native_weights and native_ids must be provided together")
    buffers: tuple[tuple[str, torch.Tensor, tuple[int, ...], torch.dtype], ...] = (
        ("roles", roles, (rows,), torch.int32),
        ("bias", bias, (experts,), torch.float32),
        ("raw", raw, (rows, experts), torch.float32),
        ("votes", votes, (experts,), torch.int32),
    )
    weight_dtype, id_dtype = torch.float32, torch.int32
    if native_weights is not None and native_ids is not None:
        weight_dtype, id_dtype = native_weights.dtype, native_ids.dtype
        if weight_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("native_weights must have dtype FP16, BF16 or FP32")
        if id_dtype not in (torch.int32, torch.int64):
            raise ValueError("native_ids must have dtype INT32 or INT64")
        buffers += (
            ("native_weights", native_weights, (rows, top_k), weight_dtype),
            ("native_ids", native_ids, (rows, top_k), id_dtype),
        )
    for name, tensor, shape, dtype in buffers:
        _check_buffer(name, tensor, shape, dtype, logits.device)
    if type(suffix_experts) is not int or not 0 <= suffix_experts <= top_k:
        raise ValueError(f"suffix_experts must be an integer in [0, {top_k}]")
    if type(scaling) not in (int, float) or not math.isfinite(scaling):
        raise ValueError("scaling must be a finite number")
    weights = torch.empty((rows, top_k), dtype=weight_dtype, device=logits.device)
    ids = torch.empty((rows, top_k), dtype=id_dtype, device=logits.device)
    if rows == 0:
        return weights, ids
    block = triton.next_power_of_2(experts)
    build_options: dict[str, torch.Tensor | bool] = {}
    finish_options: dict[str, torch.Tensor | bool] = {}
    if scoring_func == "sigmoid":
        build_options["IS_SIGMOID"] = True
    if native_ids is not None and native_weights is not None:
        build_options["native_ids_ptr"] = native_ids
        finish_options.update(native_weights_ptr=native_weights, native_ids_ptr=native_ids)
    if not renormalize:
        finish_options["RENORMALIZE"] = False
    votes.zero_()
    _build_pool[(rows,)](
        logits,
        roles,
        bias,
        raw,
        votes,
        logits.stride(0),
        logits.stride(1),
        experts,
        block,
        suffix_experts,
        CONTRIBUTOR,
        RESTRICTED,
        top_k,
        multibuffer=False,
        **build_options,
    )
    if reduce_votes is not None:
        votes = reduce_votes(votes)
        _check_buffer("reduce_votes result", votes, (experts,), torch.int32, logits.device)
    _finish_route[(rows,)](
        raw,
        roles,
        bias,
        votes,
        weights,
        ids,
        experts,
        block,
        RESTRICTED,
        top_k,
        scaling,
        multibuffer=False,
        **finish_options,
    )
    return weights, ids

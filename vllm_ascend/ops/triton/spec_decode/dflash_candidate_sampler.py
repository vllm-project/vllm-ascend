# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Triton candidate-walk and draft-logits cache operators for DFlash2 on Ascend NPU."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

# Single-warp launch: each program processes one small candidate vector
# [BLOCK_K] (typically top_k <= 64) sequentially across speculative steps.
_DEFAULT_NUM_WARPS = 1
_INT_DTYPES = (torch.int32, torch.int64)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _validate_int(name: str, value: int, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r} ({type(value).__name__})")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _validate_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...],
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on device {device}, got {tensor.device}")
    if tensor.dtype not in allowed_dtypes:
        raise ValueError(f"{name} dtype must be one of {allowed_dtypes}, got {tensor.dtype}")


def _validate_selector_walk_inputs(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    sample_pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    *,
    num_reqs: int,
    num_steps: int,
    top_k: int,
    sample_probabilistic: bool,
    use_fp64: bool,
) -> int:
    num_reqs = _validate_int("num_reqs", num_reqs, min_value=0)
    num_steps = _validate_int("num_steps", num_steps, min_value=1)
    top_k = _validate_int("top_k", top_k, min_value=1)
    if not isinstance(sample_probabilistic, bool):
        raise ValueError(f"sample_probabilistic must be a bool, got {sample_probabilistic!r}")
    if not isinstance(use_fp64, bool):
        raise ValueError(f"use_fp64 must be a bool, got {use_fp64!r}")
    if use_fp64:
        raise ValueError("fp64 gumbel is not supported on NPU")

    if not isinstance(scores, torch.Tensor):
        raise TypeError(f"scores must be a torch.Tensor, got {type(scores).__name__}")
    device = scores.device
    _validate_tensor("scores", scores, device=device, allowed_dtypes=_FLOAT_DTYPES)
    _validate_tensor("candidate_ids", candidate_ids, device=device, allowed_dtypes=_INT_DTYPES)
    _validate_tensor("sample_pos", sample_pos, device=device, allowed_dtypes=_INT_DTYPES)
    _validate_tensor("idx_mapping", idx_mapping, device=device, allowed_dtypes=_INT_DTYPES)
    _validate_tensor("temperature", temperature, device=device, allowed_dtypes=_FLOAT_DTYPES)
    _validate_tensor("seeds", seeds, device=device, allowed_dtypes=(torch.int64,))
    _validate_tensor("draft_tokens", draft_tokens, device=device, allowed_dtypes=_INT_DTYPES)
    _validate_tensor("realized_scores", realized_scores, device=device, allowed_dtypes=_FLOAT_DTYPES)

    if scores.ndim != 4 or scores.shape[0] < num_reqs or scores.shape[1:] != (num_steps, top_k, top_k):
        raise ValueError(
            f"scores must have shape (>= {num_reqs}, {num_steps}, {top_k}, {top_k}), got {tuple(scores.shape)}"
        )
    if candidate_ids.ndim != 3 or candidate_ids.shape[0] < num_reqs or candidate_ids.shape[1:] != (num_steps, top_k):
        raise ValueError(
            f"candidate_ids must have shape (>= {num_reqs}, {num_steps}, {top_k}), got {tuple(candidate_ids.shape)}"
        )
    num_sample = num_reqs * num_steps
    if sample_pos.ndim != 1 or sample_pos.numel() < num_sample:
        raise ValueError(f"sample_pos must be 1-D with at least {num_sample} elements, got {tuple(sample_pos.shape)}")
    if idx_mapping.ndim != 1 or idx_mapping.numel() < num_sample:
        raise ValueError(f"idx_mapping must be 1-D with at least {num_sample} elements, got {tuple(idx_mapping.shape)}")
    if temperature.ndim != 1 or seeds.ndim != 1 or temperature.shape != seeds.shape:
        raise ValueError(
            f"temperature and seeds must be 1-D tensors with matching shapes, "
            f"got {tuple(temperature.shape)} and {tuple(seeds.shape)}"
        )
    if draft_tokens.ndim == 1:
        if not draft_tokens.is_contiguous() or draft_tokens.numel() < num_sample:
            raise ValueError(
                f"1-D draft_tokens must be contiguous with at least {num_sample} elements, "
                f"got shape={tuple(draft_tokens.shape)} contiguous={draft_tokens.is_contiguous()}"
            )
        tokens_stride = num_steps
    elif draft_tokens.ndim == 2:
        if (
            draft_tokens.shape[0] < num_reqs
            or draft_tokens.shape[1] < num_steps
            or draft_tokens.stride(1) != 1
            or draft_tokens.stride(0) < num_steps
        ):
            raise ValueError(
                f"2-D draft_tokens must have shape >= ({num_reqs}, {num_steps}), stride(1) == 1, "
                f"and stride(0) >= {num_steps}, got shape={tuple(draft_tokens.shape)} strides={draft_tokens.stride()}"
            )
        tokens_stride = draft_tokens.stride(0)
    else:
        raise ValueError(f"draft_tokens must be 1-D or 2-D, got {draft_tokens.ndim}-D")
    if not realized_scores.is_contiguous() or realized_scores.numel() < num_sample * top_k:
        raise ValueError(
            f"realized_scores must be contiguous with at least {num_sample * top_k} elements, "
            f"got shape={tuple(realized_scores.shape)} contiguous={realized_scores.is_contiguous()}"
        )
    return tokens_stride


def _validate_cache_draft_logits_inputs(
    draft_logits: torch.Tensor,
    cached_candidate_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    realized_scores: torch.Tensor,
    idx_mapping: torch.Tensor,
    *,
    num_reqs: int,
    num_steps: int,
    cache_steps: int,
    top_k: int,
    max_num_reqs: int,
    draft_logits_row_mapping: torch.Tensor | None,
) -> None:
    num_reqs = _validate_int("num_reqs", num_reqs, min_value=0)
    num_steps = _validate_int("num_steps", num_steps, min_value=1)
    cache_steps = _validate_int("cache_steps", cache_steps, min_value=num_steps)
    top_k = _validate_int("top_k", top_k, min_value=1)

    if not isinstance(draft_logits, torch.Tensor):
        raise TypeError(f"draft_logits must be a torch.Tensor, got {type(draft_logits).__name__}")
    device = draft_logits.device
    _validate_tensor("draft_logits", draft_logits, device=device, allowed_dtypes=_FLOAT_DTYPES)
    _validate_tensor("cached_candidate_ids", cached_candidate_ids, device=device, allowed_dtypes=_INT_DTYPES)
    _validate_tensor("candidate_ids", candidate_ids, device=device, allowed_dtypes=_INT_DTYPES)
    _validate_tensor("realized_scores", realized_scores, device=device, allowed_dtypes=_FLOAT_DTYPES)
    _validate_tensor("idx_mapping", idx_mapping, device=device, allowed_dtypes=_INT_DTYPES)
    if draft_logits_row_mapping is not None:
        _validate_tensor(
            "draft_logits_row_mapping",
            draft_logits_row_mapping,
            device=device,
            allowed_dtypes=_INT_DTYPES,
        )
        if draft_logits_row_mapping.ndim != 1 or draft_logits_row_mapping.shape[0] != max_num_reqs:
            raise ValueError(
                f"draft_logits_row_mapping must be 1-D with shape ({max_num_reqs},), "
                f"got shape {tuple(draft_logits_row_mapping.shape)}"
            )

    if (
        draft_logits.ndim != 3
        or draft_logits.shape[1] < cache_steps
        or draft_logits.shape[2] < 1
        or draft_logits.stride(2) != 1
    ):
        raise ValueError(
            f"draft_logits must be 3-D with shape[1] >= {cache_steps}, shape[2] >= 1, and stride(2) == 1, "
            f"got shape={tuple(draft_logits.shape)} strides={draft_logits.stride()}"
        )
    vocab_size = draft_logits.shape[2]
    if cache_steps > 1 and draft_logits.stride(1) < vocab_size:
        raise ValueError(
            f"draft_logits step stride must be >= {vocab_size} to avoid overlapping step writes, "
            f"got shape={tuple(draft_logits.shape)} strides={draft_logits.stride()}"
        )
    min_row_stride = (cache_steps - 1) * draft_logits.stride(1) + vocab_size if cache_steps > 1 else vocab_size
    if draft_logits.shape[0] > 1 and draft_logits.stride(0) < min_row_stride:
        raise ValueError(
            f"draft_logits row stride must be >= {min_row_stride} to avoid overlapping row writes, "
            f"got shape={tuple(draft_logits.shape)} strides={draft_logits.stride()}"
        )
    if (
        cached_candidate_ids.ndim != 3
        or not cached_candidate_ids.is_contiguous()
        or cached_candidate_ids.shape[0] < draft_logits.shape[0]
        or cached_candidate_ids.shape[1:] != (cache_steps, top_k)
    ):
        raise ValueError(
            f"cached_candidate_ids must be contiguous with shape (>= {draft_logits.shape[0]}, {cache_steps}, {top_k}), "
            f"got shape={tuple(cached_candidate_ids.shape)} contiguous={cached_candidate_ids.is_contiguous()}"
        )
    if candidate_ids.ndim != 3 or candidate_ids.shape[0] < num_reqs or candidate_ids.shape[1:] != (num_steps, top_k):
        raise ValueError(
            f"candidate_ids must have shape (>= {num_reqs}, {num_steps}, {top_k}), got {tuple(candidate_ids.shape)}"
        )
    num_sample = num_reqs * num_steps
    if realized_scores.dtype != draft_logits.dtype:
        raise ValueError(
            f"realized_scores dtype ({realized_scores.dtype}) must match draft_logits dtype ({draft_logits.dtype})"
        )
    if not realized_scores.is_contiguous() or realized_scores.numel() < num_sample * top_k:
        raise ValueError(
            f"realized_scores must be contiguous with at least {num_sample * top_k} elements, "
            f"got shape={tuple(realized_scores.shape)} contiguous={realized_scores.is_contiguous()}"
        )
    if idx_mapping.ndim != 1 or idx_mapping.numel() < num_sample:
        raise ValueError(f"idx_mapping must be 1-D with at least {num_sample} elements, got {tuple(idx_mapping.shape)}")


@triton.jit(
    do_not_specialize=["num_steps", "top_k", "tokens_stride"],
    do_not_specialize_on_alignment=[
        "scores_ptr",
        "candidate_ptr",
        "sample_pos_ptr",
        "req_state_ptr",
        "temperature_ptr",
        "seeds_ptr",
        "tokens_ptr",
        "realized_scores_ptr",
    ],
)
def _selector_walk_kernel_ascend(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps,
    top_k,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    tokens_stride=0,
):
    """Ascend variant of upstream ``_selector_walk_kernel``.

    Uses the upstream stable ``log1p(-u)`` helper (avoiding libdevice log1p
    while preserving the positive Gumbel tail for small uniform draws) and
    Ascend's int32 Philox path. The parameter names mirror upstream so the
    shared ``CandidateSampler`` can invoke it unmodified:
    ``SAMPLE_PROBABILISTIC`` gates greedy vs. probabilistic sampling,
    ``USE_FP64`` is rejected via ``tl.static_assert`` (NPU Triton has no fp64
    philox/rand path), and ``tokens_stride`` defaults to ``0`` (interpreted as
    ``num_steps``) for full-width upstream callers while accepting the full
    ``draft_tokens.stride(0)`` under dynamic speculative decoding.
    """
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0).to(tl.float32)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    # Match upstream: a non-probabilistic draft is always greedy, regardless
    # of the request temperature.
    effective_temp = temperature if SAMPLE_PROBABILISTIC else 0.0
    row_stride = tl.where(tokens_stride > 0, tokens_stride, num_steps).to(tl.int64)
    previous = tl.full((), 0, tl.int32)
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous.to(tl.int64)) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        if effective_temp == 0.0:
            # torch.argmax picks the first NaN even when another candidate is +inf.
            is_nan = scores != scores
            choice_scores = tl.where(tl.max(is_nan.to(tl.int32), axis=0) != 0, is_nan.to(tl.float32), scores)
        else:
            # Verification uses a probability-ratio test, so draft and target
            # draws must use independent noise streams, as in Ascend's sampler.
            position = tl.load(sample_pos_ptr + flat, mask=valid, other=0) - 1 + _DRAFT_NOISE_SALT
            # Int32 offsets select the 32-bit Philox counter path, which
            # consumes both halves of the seed.
            step_seed = spec_step_seed(seed, step)
            gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
            uniform = tl_rand32(gumbel_seed, candidates.to(tl.int32), includes_zero=False)
            noise = -tl.log(-_log1p_neg_stable(uniform))
            sampled_scores = scores / effective_temp + noise
            # An all-NaN proposal ties at -inf and selects the first candidate.
            choice_scores = tl.where(sampled_scores == sampled_scores, sampled_scores, -float("inf"))

        _, index = tl.max(tl.where(mask, choice_scores, -float("inf")), axis=0, return_indices=True)
        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores.to(realized_scores_ptr.dtype.element_ty),
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(
            tokens_ptr + row * row_stride + step,
            token.to(tokens_ptr.dtype.element_ty),
            mask=valid,
        )
        previous = index.to(tl.int32)


@triton.jit(
    do_not_specialize=[
        "draft_logits_stride_0",
        "draft_logits_stride_1",
        "num_steps",
        "cache_steps",
        "top_k",
    ],
    do_not_specialize_on_alignment=[
        "draft_logits_ptr",
        "cached_candidate_ptr",
        "candidate_ptr",
        "scores_ptr",
        "req_state_ptr",
        "draft_logits_row_mapping_ptr",
    ],
)
def _cache_draft_logits_kernel_ascend(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps,
    cache_steps,
    top_k,
    BLOCK_K: tl.constexpr,
):
    """Scatter narrowed DFlash2 candidate scores into full-width draft-logits cache rows."""
    flat = tl.program_id(0).to(tl.int64)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr).to(tl.int64)
    mask = (row >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    # Keep full-width cache rows so a later wider pass clears every cached entry.
    cache_base = (row * cache_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask, other=0).to(tl.int64)
    logits_base = draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    neg_inf = tl.full((BLOCK_K,), -float("inf"), dtype=tl.float32).to(draft_logits_ptr.dtype.element_ty)
    tl.store(logits_base + old_token_ids, neg_inf, mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask, other=0)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask, other=0.0)
    tl.store(logits_base + token_ids.to(tl.int64), scores.to(draft_logits_ptr.dtype.element_ty), mask=mask)
    tl.store(
        cached_candidate_ptr + cache_base + offsets,
        token_ids.to(cached_candidate_ptr.dtype.element_ty),
        mask=mask,
    )


def sample_dflash_candidates(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    sample_pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    *,
    num_reqs: int,
    num_steps: int,
    top_k: int,
    cached_candidate_ids: torch.Tensor | None = None,
    cache_steps: int | None = None,
    draft_logits: torch.Tensor | None = None,
    draft_logits_row_mapping: torch.Tensor | None = None,
    use_fp64: bool = False,
) -> None:
    """Walk DFlash2 conditional scores and optionally scatter sparse draft logits in place.

    All walk and cache arguments are validated before launching either kernel so
    invalid cache parameters never leave ``draft_tokens`` or ``realized_scores``
    partially mutated. Callers must keep ``idx_mapping`` constant across the
    ``num_steps`` contiguous slots belonging to each request ``r``.

    In-place mutations:
        - ``draft_tokens``: writes active entries ``draft_tokens[r, :num_steps]``
          (or 1-D prefix ``draft_tokens[:num_reqs * num_steps]``) for rows whose
          ``idx_mapping[r * num_steps] >= 0``. Trailing columns
          ``[num_steps, stride(0))`` and padded rows (``req_state < 0``) are
          left untouched.
        - ``realized_scores``: writes the leading ``num_reqs * num_steps * top_k``
          contiguous flat elements for valid rows with the realized conditional
          scores selected along each walked path.
        - ``draft_logits`` (when provided): for each valid local row and step
          ``0 <= step < num_steps``, clears previously cached token IDs to
          ``-inf`` and writes the new ``top_k`` realized scores. Steps
          ``[num_steps, cache_steps)`` and rows mapped to ``-1`` are untouched.
        - ``cached_candidate_ids`` (when ``draft_logits`` is provided): updates
          ``cached_candidate_ids[row, step, :top_k]`` with the newly scattered
          token IDs so a subsequent wider pass clears every stale entry.
    """
    if draft_logits is None and draft_logits_row_mapping is not None:
        raise ValueError("draft_logits_row_mapping requires draft_logits")
    if draft_logits is not None and (cached_candidate_ids is None or cache_steps is None):
        raise ValueError("cached_candidate_ids and cache_steps are required when draft_logits is provided")

    # Fail-fast before launching either kernel so invalid cache inputs never partially mutate outputs.
    tokens_stride = _validate_selector_walk_inputs(
        scores=scores,
        candidate_ids=candidate_ids,
        sample_pos=sample_pos,
        idx_mapping=idx_mapping,
        temperature=temperature,
        seeds=seeds,
        draft_tokens=draft_tokens,
        realized_scores=realized_scores,
        num_reqs=num_reqs,
        num_steps=num_steps,
        top_k=top_k,
        sample_probabilistic=draft_logits is not None,
        use_fp64=use_fp64,
    )
    if draft_logits is not None:
        assert cached_candidate_ids is not None and cache_steps is not None
        _validate_cache_draft_logits_inputs(
            draft_logits=draft_logits,
            cached_candidate_ids=cached_candidate_ids,
            candidate_ids=candidate_ids,
            realized_scores=realized_scores,
            idx_mapping=idx_mapping,
            num_reqs=num_reqs,
            num_steps=num_steps,
            cache_steps=cache_steps,
            top_k=top_k,
            max_num_reqs=temperature.shape[0],
            draft_logits_row_mapping=draft_logits_row_mapping,
        )
    if num_reqs == 0:
        return

    block_k = _next_power_of_2(top_k)
    candidate_ids_contig = candidate_ids.contiguous()
    idx_mapping_contig = idx_mapping.contiguous()
    _selector_walk_kernel_ascend[(num_reqs,)](
        scores.contiguous(),
        candidate_ids_contig,
        sample_pos.contiguous(),
        idx_mapping_contig,
        temperature.contiguous(),
        seeds.contiguous(),
        draft_tokens,
        realized_scores,
        num_steps=num_steps,
        top_k=top_k,
        BLOCK_K=block_k,
        SAMPLE_PROBABILISTIC=draft_logits is not None,
        USE_FP64=use_fp64,
        tokens_stride=tokens_stride,
        num_warps=_DEFAULT_NUM_WARPS,
    )
    if draft_logits is not None:
        assert cached_candidate_ids is not None and cache_steps is not None
        row_mapping = draft_logits_row_mapping.contiguous() if draft_logits_row_mapping is not None else None
        _cache_draft_logits_kernel_ascend[(num_reqs * num_steps,)](
            draft_logits,
            cached_candidate_ids,
            candidate_ids_contig,
            realized_scores,
            idx_mapping_contig,
            row_mapping,
            draft_logits.stride(0),
            draft_logits.stride(1),
            num_steps=num_steps,
            cache_steps=cache_steps,
            top_k=top_k,
            BLOCK_K=block_k,
            num_warps=_DEFAULT_NUM_WARPS,
        )

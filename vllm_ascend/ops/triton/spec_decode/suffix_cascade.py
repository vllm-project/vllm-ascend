# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU Triton kernels and launch adapters for suffix -> draft-model cascade.

Adapted from vLLM #76995 (`vllm/v1/worker/gpu/spec_decode/suffix/cascade.py`)
with Ascend NPU guards:
- Empty launch grids (`num_reqs == 0`) return early because Ascend rejects
  `coreDim=0`.
- Minimum power-of-two vector width is clamped to 2 (`_MIN_VECTOR_WIDTH`) to
  avoid single-lane vector lowering issues on A5.
- Vector boolean clears materialize an explicit `tl.zeros([W_PO2], dtype=tl.int1)`
  instead of broadcasting a Python scalar `False`.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

_MIN_VECTOR_WIDTH = 2


@triton.jit
def _suffix_cascade_merge_kernel(
    suffix_drafts_ptr,  # *int64  [B, W]
    suffix_stride,
    suffix_num_valid_ptr,  # *int32  [B]
    suffix_match_len_ptr,  # *int32  [B]
    neural_drafts_ptr,  # *int64  [B, K_NEURAL] (or int32)
    neural_stride,
    last_sampled_ptr,  # *int64  [max_num_reqs]
    idx_mapping_ptr,  # *int32  [B]
    num_sampled_ptr,  # *int32  [B]
    out_drafts_ptr,  # *int64  [B, W]
    out_stride,
    used_suffix_ptr,  # *int8   [B]
    suffix_conf_ptr,  # *fp32   [B, W] (optional)
    neural_conf_ptr,  # *fp32   [B, K_NEURAL] (optional)
    out_conf_ptr,  # *fp32   [B, W] (optional)
    suffix_last_bucket_ptr,  # *int32  [max_num_reqs] (optional)
    neural_valid_ptr,  # *bool   [max_num_reqs, K_NEURAL] (optional)
    neural_valid_stride,
    eff_k_neural,
    min_match: tl.constexpr,
    min_valid: tl.constexpr,
    W: tl.constexpr,
    K_NEURAL: tl.constexpr,
    W_PO2: tl.constexpr,
    ADAPTIVE: tl.constexpr,
    HAS_NEURAL_VALID: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    last_tok = tl.load(last_sampled_ptr + req).to(tl.int64)
    n_valid = tl.load(suffix_num_valid_ptr + b)
    m_len = tl.load(suffix_match_len_ptr + b)

    use_suffix = (m_len >= min_match) & (n_valid >= min_valid) & (num_sampled > 0)
    tl.store(used_suffix_ptr + b, use_suffix.to(tl.int8))

    j = tl.arange(0, W_PO2).to(tl.int64)
    w_mask = j < W
    s_mask = w_mask & (j < n_valid)
    n_mask = w_mask & (j < eff_k_neural)

    s_tok = tl.load(suffix_drafts_ptr + b * suffix_stride + j, mask=s_mask, other=0).to(tl.int64)
    n_tok = tl.load(neural_drafts_ptr + b * neural_stride + j, mask=n_mask, other=0).to(tl.int64)

    s_out = tl.where(j < n_valid, s_tok, last_tok)
    n_out = tl.where(j < eff_k_neural, n_tok, last_tok)
    out = tl.where(use_suffix, s_out, n_out)
    tl.store(out_drafts_ptr + b * out_stride + j, out, mask=w_mask)

    if ADAPTIVE:
        s_conf = tl.load(suffix_conf_ptr + b * suffix_stride + j, mask=s_mask, other=0.0)
        n_conf = tl.load(neural_conf_ptr + b * neural_stride + j, mask=n_mask, other=0.0)
        conf = tl.where(
            use_suffix,
            tl.where(j < n_valid, s_conf, 0.0),
            tl.where(j < eff_k_neural, n_conf, 0.0),
        )
        tl.store(out_conf_ptr + b * out_stride + j, conf, mask=w_mask)
        # Keep each speculator's online acceptance stats uncontaminated by
        # verdicts on drafts proposed by the other speculator.
        if not use_suffix:
            tl.store(suffix_last_bucket_ptr + req, -1)
        elif HAS_NEURAL_VALID:
            nv_mask = j < K_NEURAL
            false_vec = tl.zeros([W_PO2], dtype=tl.int1)
            tl.store(
                neural_valid_ptr + req * neural_valid_stride + j,
                false_vec,
                mask=nv_mask,
            )


@triton.jit
def _suffix_cascade_sparse_logits_kernel(
    draft_logits_ptr,  # *fp32/bf16 [num_rows, W, V]
    logits_stride_0,
    logits_stride_1,
    vocab_size,
    row_mapping_ptr,  # *int32 [max_num_reqs] or None
    idx_mapping_ptr,  # *int32 [B]
    used_suffix_ptr,  # *int8  [B]
    out_drafts_ptr,  # *int64 [B, W]
    out_stride,
    prev_suffix_tok_ptr,  # *int64 [num_rows, W]  (-1 if none written)
    cached_cand_ptr,  # *int64 [num_rows, K_NEURAL, TOP_K] (optional)
    eff_k_neural,
    HAS_SPARSE_CAND: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    W: tl.constexpr,
    K_NEURAL: tl.constexpr,
):
    """Maintain exact one-hot draft logits (`0.0` at suffix/filler token,
    `-inf` elsewhere) when the neural speculator writes sparse top-k candidate
    logits (e.g. DFlash2).
    """
    flat = tl.program_id(0).to(tl.int64)
    b = flat // W
    step = flat % W
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    row = draft_logits_row(req, row_mapping_ptr)
    if row < 0:
        return

    slot_base = draft_logits_ptr + row * logits_stride_0 + step * logits_stride_1
    prev_ptr = prev_suffix_tok_ptr + row * W + step
    prev_tok = tl.load(prev_ptr)
    use_suffix = tl.load(used_suffix_ptr + b) != 0
    is_trailing = step >= eff_k_neural

    if (prev_tok >= 0) & (prev_tok < vocab_size):
        clear_prev = use_suffix | is_trailing
        if (not clear_prev) and HAS_SPARSE_CAND:
            k_offs = tl.arange(0, BLOCK_K)
            k_mask = k_offs < TOP_K
            cands = tl.load(
                cached_cand_ptr + (row * K_NEURAL + step) * TOP_K + k_offs,
                mask=k_mask,
                other=-1,
            )
            in_cands = tl.sum((cands == prev_tok).to(tl.int32), axis=0) > 0
            clear_prev = not in_cands
        if clear_prev:
            tl.store(slot_base + prev_tok, -float("inf"))

    if use_suffix | is_trailing:
        if HAS_SPARSE_CAND and (step < K_NEURAL):
            k_offs = tl.arange(0, BLOCK_K)
            k_mask = k_offs < TOP_K
            cands = tl.load(
                cached_cand_ptr + (row * K_NEURAL + step) * TOP_K + k_offs,
                mask=k_mask,
                other=0,
            )
            valid_cands = k_mask & (cands >= 0) & (cands < vocab_size)
            tl.store(slot_base + cands, -float("inf"), mask=valid_cands)
        tok = tl.load(out_drafts_ptr + b * out_stride + step)
        if (tok >= 0) & (tok < vocab_size):
            tl.store(slot_base + tok, 0.0)
            tl.store(prev_ptr, tok)
        else:
            tl.store(prev_ptr, -1)
    else:
        tl.store(prev_ptr, -1)


@triton.jit
def _suffix_cascade_dense_logits_kernel(
    draft_logits_ptr,  # *fp32/bf16 [num_rows, W, V]
    logits_stride_0,
    logits_stride_1,
    vocab_size,
    row_mapping_ptr,  # *int32 [max_num_reqs] or None
    idx_mapping_ptr,  # *int32 [B]
    used_suffix_ptr,  # *int8  [B]
    out_drafts_ptr,  # *int64 [B, W]
    out_stride,
    prev_suffix_tok_ptr,  # *int64 [num_rows, W]: -2 dirty, -1 -inf, >=0 one-hot
    eff_k_neural,
    W: tl.constexpr,
    K_NEURAL: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Maintain exact one-hot draft logits (`0.0` at suffix/filler token,
    `-inf` elsewhere) when the neural drafter writes full-vocab dense logits.
    """
    flat = tl.program_id(0).to(tl.int64)
    b = flat // W
    step = flat % W
    use_suffix = tl.load(used_suffix_ptr + b) != 0
    if (not use_suffix) and (step < eff_k_neural):
        return

    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    row = draft_logits_row(req, row_mapping_ptr)
    if row < 0:
        return

    slot_base = draft_logits_ptr + row * logits_stride_0 + step * logits_stride_1
    tok = tl.load(out_drafts_ptr + b * out_stride + step)
    valid_tok = (tok >= 0) & (tok < vocab_size)
    next_state = tl.where(valid_tok, tok, -1)

    if step >= K_NEURAL:
        prev_ptr = prev_suffix_tok_ptr + row * W + step
        prev_tok = tl.load(prev_ptr)
        if prev_tok >= -1:
            if valid_tok & (prev_tok == tok):
                return
            if (prev_tok >= 0) & (prev_tok < vocab_size):
                tl.store(slot_base + prev_tok, -float("inf"))
            if valid_tok:
                tl.store(slot_base + tok, 0.0)
            tl.store(prev_ptr, next_state)
            return

    for start in range(0, vocab_size, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < vocab_size
        vals = tl.where(offs == tok, 0.0, -float("inf"))
        tl.store(slot_base + offs, vals, mask=mask)
    if step >= K_NEURAL:
        tl.store(prev_suffix_tok_ptr + row * W + step, next_state)


def launch_suffix_cascade_merge(
    suffix_drafts_ptr: torch.Tensor,
    suffix_stride: int,
    suffix_num_valid_ptr: torch.Tensor,
    suffix_match_len_ptr: torch.Tensor,
    neural_drafts_ptr: torch.Tensor,
    neural_stride: int,
    last_sampled_ptr: torch.Tensor,
    idx_mapping_ptr: torch.Tensor,
    num_sampled_ptr: torch.Tensor,
    out_drafts_ptr: torch.Tensor,
    out_stride: int,
    used_suffix_ptr: torch.Tensor,
    suffix_conf_ptr: torch.Tensor,
    neural_conf_ptr: torch.Tensor,
    out_conf_ptr: torch.Tensor,
    suffix_last_bucket_ptr: torch.Tensor,
    neural_valid_ptr: torch.Tensor,
    neural_valid_stride: int,
    eff_k_neural: int,
    min_match: int,
    min_valid: int,
    W: int,
    K_NEURAL: int,
    W_PO2: int,
    ADAPTIVE: bool,
    HAS_NEURAL_VALID: bool,
    **launch_options,
) -> None:
    """Launch the NPU suffix-cascade merge kernel with empty-grid and width guards."""
    num_reqs = idx_mapping_ptr.shape[0]
    if num_reqs == 0:
        return
    launch_options.update(
        min_match=min_match,
        min_valid=min_valid,
        W=W,
        K_NEURAL=K_NEURAL,
        W_PO2=max(_MIN_VECTOR_WIDTH, triton.next_power_of_2(W)),
        ADAPTIVE=ADAPTIVE,
        HAS_NEURAL_VALID=HAS_NEURAL_VALID,
    )
    _suffix_cascade_merge_kernel[(num_reqs,)](
        suffix_drafts_ptr,
        suffix_stride,
        suffix_num_valid_ptr,
        suffix_match_len_ptr,
        neural_drafts_ptr,
        neural_stride,
        last_sampled_ptr,
        idx_mapping_ptr,
        num_sampled_ptr,
        out_drafts_ptr,
        out_stride,
        used_suffix_ptr,
        suffix_conf_ptr,
        neural_conf_ptr,
        out_conf_ptr,
        suffix_last_bucket_ptr,
        neural_valid_ptr,
        neural_valid_stride,
        eff_k_neural,
        **launch_options,
    )


def launch_suffix_cascade_sparse_logits(
    draft_logits_ptr: torch.Tensor,
    logits_stride_0: int,
    logits_stride_1: int,
    vocab_size: int,
    row_mapping_ptr: torch.Tensor | None,
    idx_mapping_ptr: torch.Tensor,
    used_suffix_ptr: torch.Tensor,
    out_drafts_ptr: torch.Tensor,
    out_stride: int,
    prev_suffix_tok_ptr: torch.Tensor,
    cached_cand_ptr: torch.Tensor,
    eff_k_neural: int,
    HAS_SPARSE_CAND: bool,
    TOP_K: int,
    BLOCK_K: int,
    W: int,
    K_NEURAL: int,
    **launch_options,
) -> None:
    """Launch the NPU sparse draft-logits sync kernel with empty-grid and width guards."""
    num_reqs = idx_mapping_ptr.shape[0]
    if num_reqs == 0 or W == 0:
        return
    launch_options.update(
        HAS_SPARSE_CAND=HAS_SPARSE_CAND,
        TOP_K=TOP_K,
        BLOCK_K=max(_MIN_VECTOR_WIDTH, triton.next_power_of_2(TOP_K)),
        W=W,
        K_NEURAL=K_NEURAL,
    )
    _suffix_cascade_sparse_logits_kernel[(num_reqs * W,)](
        draft_logits_ptr,
        logits_stride_0,
        logits_stride_1,
        vocab_size,
        row_mapping_ptr,
        idx_mapping_ptr,
        used_suffix_ptr,
        out_drafts_ptr,
        out_stride,
        prev_suffix_tok_ptr,
        cached_cand_ptr,
        eff_k_neural,
        **launch_options,
    )


def launch_suffix_cascade_dense_logits(
    draft_logits_ptr: torch.Tensor,
    logits_stride_0: int,
    logits_stride_1: int,
    vocab_size: int,
    row_mapping_ptr: torch.Tensor | None,
    idx_mapping_ptr: torch.Tensor,
    used_suffix_ptr: torch.Tensor,
    out_drafts_ptr: torch.Tensor,
    out_stride: int,
    prev_suffix_tok_ptr: torch.Tensor,
    eff_k_neural: int,
    W: int,
    K_NEURAL: int,
    BLOCK_V: int,
    **launch_options,
) -> None:
    """Launch the NPU dense draft-logits sync kernel with empty-grid guard."""
    num_reqs = idx_mapping_ptr.shape[0]
    if num_reqs == 0 or W == 0:
        return
    launch_options.update(
        W=W,
        K_NEURAL=K_NEURAL,
        BLOCK_V=BLOCK_V,
    )
    _suffix_cascade_dense_logits_kernel[(num_reqs * W,)](
        draft_logits_ptr,
        logits_stride_0,
        logits_stride_1,
        vocab_size,
        row_mapping_ptr,
        idx_mapping_ptr,
        used_suffix_ptr,
        out_drafts_ptr,
        out_stride,
        prev_suffix_tok_ptr,
        eff_k_neural,
        **launch_options,
    )

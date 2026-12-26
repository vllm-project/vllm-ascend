#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
# mypy: ignore-errors

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import torch
import torch.nn.functional as F

from vllm_ascend._310p.ops.fla.l2norm import l2norm_310p
from vllm_ascend.utils import enable_custom_op

CHUNK_SIZE = 64
SUPPORTED_COMPUTE_WY_HEAD_DIMS = (64, 128)
NATIVE_GDN_HEAD_ALIGNMENT = 16
NATIVE_GDN_MAX_HEAD_DIM = 256


@dataclass(frozen=True, slots=True)
class _PackedPrefillMetadata:
    padded_offsets: list[int]
    chunk_indices: list[int]
    output_ranges: list[tuple[int, int, int]]
    state_rows: list[int] | None


def _head_group_size(key_heads: int, value_heads: int) -> int:
    if key_heads <= 0 or value_heads <= 0 or value_heads % key_heads != 0:
        raise ValueError(f"Invalid grouped heads: Hqk={key_heads}, Hv={value_heads}.")
    return value_heads // key_heads


def _expand_qk_to_v_heads(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Expand q/k heads using the validated number of value heads per key head."""
    return x if group_size == 1 else x.repeat_interleave(group_size, dim=-2)


def _iter_seq_ranges(batch_size: int, seq_len: int, cu_seqlens: torch.Tensor | None) -> list[tuple[int, int, int]]:
    if cu_seqlens is None:
        return [(i, 0, seq_len) for i in range(batch_size)]
    offsets = cu_seqlens.reshape(cu_seqlens.shape[0]).tolist()
    return [(i, int(start), int(end)) for i, (start, end) in enumerate(pairwise(offsets))]


def _normalize_chunk_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """
    Normalize inputs to [B, T, H, D] / [B, T, H] while preserving TND support.
    Returns normalized tensors and a flag indicating whether input was TND.
    """
    input_was_tnd = False

    if q.ndim == 3:
        if cu_seqlens is None:
            raise ValueError("TND inputs require `cu_seqlens` for variable-length layout.")
        if k.ndim != 3 or v.ndim != 3:
            raise ValueError("When q is TND, k and v must also be TND.")
        if g.ndim != 2 or beta.ndim != 2:
            raise ValueError("When q is TND, g and beta must be shape [T, H].")
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
        input_was_tnd = True
    elif q.ndim == 4:
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("When q is 4D, k and v must also be 4D.")
        if g.ndim != 3 or beta.ndim != 3:
            raise ValueError("When q is 4D, g and beta must be shape [B, T, H].")
    else:
        raise ValueError(f"Unsupported q ndim={q.ndim}; expected 3D(TND) or 4D(BTHD).")

    return q, k, v, g, beta, input_was_tnd


def _validate_chunk_shapes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> int:
    """Validate the common input shapes and return value heads per key head."""
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError("Variable-length mode expects batch size B=1.")
    if k.shape != q.shape:
        raise ValueError("q and k shapes must match.")
    if v.shape[:2] != q.shape[:2]:
        raise ValueError("v must share batch and token dimensions with q.")
    if g.shape != beta.shape or g.shape[:2] != q.shape[:2] or g.shape[2] != v.shape[2]:
        raise ValueError("g/beta must have shape [B, T, Hv] matching v.")
    key_heads, key_dim = q.shape[-2:]
    value_heads, value_dim = v.shape[-2:]
    if key_dim <= 0 or value_dim <= 0:
        raise ValueError(f"Head dimensions must be positive, got K={key_dim}, V={value_dim}.")
    return _head_group_size(key_heads, value_heads)


def _torch_chunk_gated_delta_rule_chunked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Chunked torch implementation aligned with the Qwen3-Next torch path:
    transformers/models/qwen3_next/modular_qwen3_next.py::torch_chunk_gated_delta_rule

    Shapes:
    query/key: [B, T, H, K]
    value:     [B, T, H, V]
    g/beta:    [B, T, H]
    initial_state: [B, H, V, K]
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm_310p(query)
        key = l2norm_310p(key)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    sequence_length = key.shape[2]
    chunk_size = CHUNK_SIZE
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size

    if pad_size:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))

    total_sequence_length = sequence_length + pad_size
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # reshape to chunks
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    mask_diag = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()

    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask_diag, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)

    mask_upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_inter_chunk = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask_upper, 0)
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state.transpose(-1, -2)
        v_new = v_i - v_prime
        inter_state = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state.transpose(-1, -2)
        core_attn_out[:, :, i] = inter_state + attn_inter_chunk @ v_new
        last_recurrent_state = last_recurrent_state * g[:, :, i, -1, None, None].exp() + v_new.transpose(-1, -2) @ (
            k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]
        )

    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _require_ascend_chunk_ops() -> None:
    ascend_ops = torch.ops._C_ascend if enable_custom_op() else None
    if ascend_ops is None or not (
        hasattr(ascend_ops, "chunk_gated_delta_rule_fwd_h_vllm") and hasattr(ascend_ops, "chunk_fwd_o_vllm")
    ):
        raise RuntimeError("310P chunk-gdr requires enabled AscendC FwdH and FwdO custom ops.")


def _pad_bthd_to_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, seq_len = q.shape[:2]
    padded_len = _ceil_div(seq_len, chunk_size) * chunk_size
    pad_len = padded_len - seq_len
    if pad_len == 0:
        return q, k, v, g, beta

    q_pad = q.new_zeros((batch_size, pad_len, *q.shape[2:]))
    k_pad = k.new_zeros((batch_size, pad_len, *k.shape[2:]))
    v_pad = v.new_zeros((batch_size, pad_len, *v.shape[2:]))
    g_pad = g.new_zeros((batch_size, pad_len, g.shape[-1]))
    beta_pad = beta.new_zeros((batch_size, pad_len, beta.shape[-1]))
    return (
        torch.cat((q, q_pad), dim=1),
        torch.cat((k, k_pad), dim=1),
        torch.cat((v, v_pad), dim=1),
        torch.cat((g, g_pad), dim=1),
        torch.cat((beta, beta_pad), dim=1),
    )


def _pad_varlen_to_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    _PackedPrefillMetadata,
]:
    q_parts: list[torch.Tensor] = []
    k_parts: list[torch.Tensor] = []
    v_parts: list[torch.Tensor] = []
    g_parts: list[torch.Tensor] = []
    beta_parts: list[torch.Tensor] = []
    # Each entry records the output range and its start in the padded input.
    output_ranges: list[tuple[int, int, int]] = []
    padded_offsets = [0]
    chunk_indices: list[int] = []
    nonempty_rows: list[int] = []
    out_cursor = 0

    offsets = cu_seqlens.reshape(cu_seqlens.shape[0]).tolist()
    for seq_idx, (start, end) in enumerate(pairwise(offsets)):
        seq_len = end - start
        if seq_len <= 0:
            continue
        num_chunks = _ceil_div(seq_len, chunk_size)
        padded_len = num_chunks * chunk_size
        pad_len = padded_len - seq_len

        q_seq = q[:, start:end]
        k_seq = k[:, start:end]
        v_seq = v[:, start:end]
        g_seq = g[:, start:end]
        beta_seq = beta[:, start:end]
        if pad_len > 0:
            q_seq = torch.cat((q_seq, q.new_zeros((1, pad_len, *q.shape[2:]))), dim=1)
            k_seq = torch.cat((k_seq, k.new_zeros((1, pad_len, *k.shape[2:]))), dim=1)
            v_seq = torch.cat((v_seq, v.new_zeros((1, pad_len, *v.shape[2:]))), dim=1)
            g_seq = torch.cat((g_seq, g.new_zeros((1, pad_len, g.shape[-1]))), dim=1)
            beta_seq = torch.cat((beta_seq, beta.new_zeros((1, pad_len, beta.shape[-1]))), dim=1)

        q_parts.append(q_seq)
        k_parts.append(k_seq)
        v_parts.append(v_seq)
        g_parts.append(g_seq)
        beta_parts.append(beta_seq)
        output_ranges.append((out_cursor, out_cursor + seq_len, padded_offsets[-1]))
        out_cursor += seq_len
        padded_offsets.append(padded_offsets[-1] + padded_len)
        for chunk_idx in range(num_chunks):
            chunk_indices.extend((len(nonempty_rows), chunk_idx))
        nonempty_rows.append(seq_idx)

    if q_parts:
        q_padded = torch.cat(q_parts, dim=1)
        k_padded = torch.cat(k_parts, dim=1)
        v_padded = torch.cat(v_parts, dim=1)
        g_padded = torch.cat(g_parts, dim=1)
        beta_padded = torch.cat(beta_parts, dim=1)
    else:
        q_padded = q[:, :0]
        k_padded = k[:, :0]
        v_padded = v[:, :0]
        g_padded = g[:, :0]
        beta_padded = beta[:, :0]

    metadata = _PackedPrefillMetadata(
        padded_offsets=padded_offsets,
        chunk_indices=chunk_indices,
        output_ranges=output_ranges,
        state_rows=None if len(nonempty_rows) == len(offsets) - 1 else nonempty_rows,
    )
    return q_padded, k_padded, v_padded, g_padded, beta_padded, metadata


def _compute_kernel_inputs_from_torch_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    *,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the original torch WY prefix and return AscendC kernel layout."""
    batch_size, padded_tokens, _, k_dim = k.shape
    num_v_heads = v.shape[2]
    value_dim = v.shape[-1]
    num_chunks = padded_tokens // chunk_size
    if group_size is None:
        group_size = _head_group_size(k.shape[2], num_v_heads)

    q_kernel = q.transpose(1, 2).contiguous()
    k_kernel = k.transpose(1, 2).contiguous()

    key = _expand_qk_to_v_heads(k, group_size).transpose(1, 2).contiguous().to(torch.float32)
    value = v.transpose(1, 2).contiguous().to(torch.float32)
    g = g.transpose(1, 2).contiguous().to(torch.float32)
    beta = beta.transpose(1, 2).contiguous().to(torch.float32)

    key = key.reshape(batch_size, num_v_heads, num_chunks, chunk_size, k_dim)
    value = value.reshape(batch_size, num_v_heads, num_chunks, chunk_size, value_dim)
    g = g.reshape(batch_size, num_v_heads, num_chunks, chunk_size).cumsum(dim=-1)
    beta = beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    lower_decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float().tril()
    k_beta = key * beta.unsqueeze(-1)
    attn = -(k_beta @ key.transpose(-1, -2) * lower_decay)
    mask_diag = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=k.device),
        diagonal=0,
    )
    attn = attn.masked_fill(mask_diag, 0)
    for row_idx in range(1, chunk_size):
        row = attn[..., row_idx, :row_idx].clone()
        sub = attn[..., :row_idx, :row_idx].clone()
        attn[..., row_idx, :row_idx] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    value = attn @ (value * beta.unsqueeze(-1))
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    u_kernel = value.reshape(batch_size, num_v_heads, padded_tokens, value_dim).to(torch.float16).contiguous()
    w_kernel = k_cumdecay.reshape(batch_size, num_v_heads, padded_tokens, k_dim).to(torch.float16).contiguous()
    g_kernel = g.reshape(batch_size, num_v_heads, padded_tokens).contiguous()
    return q_kernel, k_kernel, w_kernel, u_kernel, g_kernel


def _can_use_npu_compute_wy(q: torch.Tensor, v: torch.Tensor) -> bool:
    """Select native WY after custom-op registration and input preparation."""
    if not hasattr(torch.ops._C_ascend, "chunk_gated_delta_rule_compute_wy"):
        return False
    # The Cube path uses static 64-wide slices, with one slice for 64 and
    # two slices for 128. Other widths use Torch WY in the native pipeline.
    if q.shape[3] not in SUPPORTED_COMPUTE_WY_HEAD_DIMS or v.shape[3] not in SUPPORTED_COMPUTE_WY_HEAD_DIMS:
        return False
    # Mirror host tiling: B<=32, Hv<=64.
    return q.shape[0] <= 32 and v.shape[2] <= 64


def _compute_kernel_inputs_from_npu_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    *,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if g.dtype != torch.float32 or beta.dtype != torch.float16 or not _can_use_npu_compute_wy(q, v):
        return _compute_kernel_inputs_from_torch_wy(q, k, v, g, beta, chunk_size, group_size=group_size)
    # ACLNN makes the inputs contiguous after the adapter preserves their strides.
    return torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(q, k, v, g, beta, chunk_size)


def _unpad_chunk_output(
    out: torch.Tensor,
    output_ranges: list[tuple[int, int, int]] | None,
    total_tokens: int,
    input_was_tnd: bool,
) -> torch.Tensor:
    if output_ranges is not None:
        unpadded = out.new_empty((1, total_tokens, *out.shape[2:]))
        for start, end, padded_start in output_ranges:
            seq_len = end - start
            if seq_len > 0:
                unpadded[:, start:end] = out[:, padded_start : padded_start + seq_len]
        return unpadded[0] if input_was_tnd else unpadded

    return out[:, :total_tokens]


def chunk_gated_delta_rule_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    PyTorch GDN implementation with a vLLM-compatible interface.
    Also used when the 310P AscendC pipeline cannot handle the input shape.
    """
    if head_first:
        raise DeprecationWarning("head_first=True is not supported in the reference implementation.")
    q, k, v, g, beta, input_was_tnd = _normalize_chunk_inputs(q, k, v, g, beta, cu_seqlens)
    group_size = _validate_chunk_shapes(q, k, v, g, beta, cu_seqlens)
    out, final_state = _chunk_gated_delta_rule_pytorch_prepared(
        q,
        k,
        v,
        g,
        beta,
        group_size=group_size,
        scale=q.shape[-1] ** -0.5 if scale is None else scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return (out[0] if input_was_tnd else out), final_state


def _chunk_gated_delta_rule_pytorch_prepared(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    group_size: int,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the Torch recurrence on normalized, validated BTHD inputs."""
    batch_size, total_tokens, _, k_dim = q.shape
    h_v = v.shape[2]
    v_dim = v.shape[-1]

    seq_ranges = _iter_seq_ranges(batch_size, total_tokens, cu_seqlens)
    if initial_state is not None:
        states = initial_state.to(torch.float32).clone()
    else:
        states = torch.zeros(len(seq_ranges), h_v, v_dim, k_dim, dtype=torch.float32, device=q.device)

    out = torch.zeros_like(v)
    for seq_idx, start, end in seq_ranges:
        seq_len = end - start
        if seq_len <= 0:
            continue

        b_idx = 0 if cu_seqlens is not None else seq_idx

        q_seq = _expand_qk_to_v_heads(q[b_idx, start:end], group_size).unsqueeze(0)
        k_seq = _expand_qk_to_v_heads(k[b_idx, start:end], group_size).unsqueeze(0)
        v_seq = v[b_idx, start:end].unsqueeze(0)
        g_seq = g[b_idx, start:end].unsqueeze(0)
        beta_seq = beta[b_idx, start:end].unsqueeze(0)
        init_seq_state = states[seq_idx].unsqueeze(0)

        out_seq, final_state = _torch_chunk_gated_delta_rule_chunked(
            query=q_seq,
            key=k_seq,
            value=v_seq,
            g=g_seq,
            beta=beta_seq,
            scale=scale,
            initial_state=init_seq_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        out[b_idx, start:end] = out_seq[0]
        states[seq_idx] = final_state[0]

    if output_final_state:
        return out, states
    return out, None


def chunk_gated_delta_rule_310(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    export_checkpoint: Callable[[torch.Tensor], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """310P chunk GDN path backed by AscendC fwd_h/fwd_o kernels.

    Native FwdH and FwdO share a shape contract. WY can use Torch inside the
    native pipeline, and shapes outside that contract use Torch for all stages.
    """
    if head_first:
        raise DeprecationWarning("head_first=True is not supported in 310P chunk path.")
    if g is None or beta is None:
        raise RuntimeError("g and beta are required for the AscendC chunk-gdr path.")

    q, k, v, g, beta, input_was_tnd = _normalize_chunk_inputs(q, k, v, g, beta, cu_seqlens)
    group_size = _validate_chunk_shapes(q, k, v, g, beta, cu_seqlens)
    if q.device.type != "npu":
        raise RuntimeError("310P chunk_gated_delta_rule requires NPU inputs.")
    if q.dtype != torch.float16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError(f"q/k/v must share float16 dtype on 310P, got {q.dtype}, {k.dtype}, {v.dtype}.")
    key_dim = q.shape[-1]
    value_heads, value_dim = v.shape[-2:]

    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.to(device="cpu", dtype=torch.int64)
    num_states = q.shape[0] if cu_seqlens is None else cu_seqlens.numel() - 1
    expected_state_shape = (num_states, value_heads, value_dim, key_dim)
    if initial_state is not None:
        if initial_state.device != q.device:
            raise RuntimeError(f"initial_state must be on {q.device}, got {initial_state.device}.")
        if tuple(initial_state.shape) != expected_state_shape:
            raise ValueError(f"initial_state must have shape {expected_state_shape}, got {tuple(initial_state.shape)}.")

    original_tokens = v.shape[1]
    if original_tokens == 0:
        return (v[0] if input_was_tnd else v), (initial_state if output_final_state else None)
    scale = key_dim**-0.5 if scale is None else scale

    # Match both native tilers for the fixed 64-token chunk.
    key_padding = -key_dim % NATIVE_GDN_HEAD_ALIGNMENT
    value_padding = -value_dim % NATIVE_GDN_HEAD_ALIGNMENT
    native_shape = max(key_dim, value_dim) <= NATIVE_GDN_MAX_HEAD_DIM and key_padding == 0 and value_padding == 0
    if not native_shape:
        if export_checkpoint is not None:
            raise ValueError("310P GDN checkpoints require native FwdH shapes")
        # Keep the Torch NPU matmuls and packed-state strides aligned as well.
        # Zero padding leaves the recurrence unchanged at the original widths.
        fallback_state = initial_state
        if key_padding:
            q = F.pad(q, (0, key_padding))
            k = F.pad(k, (0, key_padding))
        if value_padding:
            v = F.pad(v, (0, value_padding))
        if initial_state is not None and (key_padding or value_padding):
            fallback_state = F.pad(initial_state, (0, key_padding, 0, value_padding))
        out, final_state = _chunk_gated_delta_rule_pytorch_prepared(
            q,
            k,
            v,
            g,
            beta,
            group_size=group_size,
            scale=scale,
            initial_state=fallback_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        out = out[..., :value_dim].contiguous()
        if final_state is not None:
            final_state = final_state[..., :value_dim, :key_dim].contiguous()
            if initial_state is not None:
                final_state = final_state.to(initial_state.dtype)
        return (out[0] if input_was_tnd else out), final_state

    _require_ascend_chunk_ops()
    if use_qk_l2norm_in_kernel:
        q = l2norm_310p(q)
        k = l2norm_310p(k)

    if cu_seqlens is None:
        q_pad, k_pad, v_pad, g_pad, beta_pad = _pad_bthd_to_chunk(q, k, v, g, beta, CHUNK_SIZE)
        output_ranges = None
        padded_offsets = None
        chunk_indices = None
        state_rows = None
    else:
        q_pad, k_pad, v_pad, g_pad, beta_pad, metadata = _pad_varlen_to_chunk(q, k, v, g, beta, cu_seqlens, CHUNK_SIZE)
        padded_offsets = metadata.padded_offsets
        chunk_indices = metadata.chunk_indices
        output_ranges = metadata.output_ranges
        state_rows = metadata.state_rows

    if q_pad.shape[1] == 0:
        empty_out = v.new_empty((0, *v.shape[2:])) if input_was_tnd else v.new_empty(v.shape)
        final_state = initial_state if output_final_state else None
        return empty_out, final_state

    q_kernel, k_kernel, w_kernel, u_kernel, g_kernel = _compute_kernel_inputs_from_npu_wy(
        q_pad, k_pad, v_pad, g_pad, beta_pad, CHUNK_SIZE, group_size=group_size
    )

    if initial_state is None:
        state = torch.zeros(
            expected_state_shape,
            dtype=torch.float32,
            device=v.device,
        )
    else:
        state = initial_state
    # Keep the state rows in the same compact order as the offsets and chunk IDs.
    state_row_indices = None
    state_kernel = state
    if state_rows is not None:
        state_row_indices = torch.tensor(state_rows, dtype=torch.long, device=state.device)
        state_kernel = state.index_select(0, state_row_indices)
    state_kernel = state_kernel.transpose(-1, -2).contiguous()

    h, v_new, final_state_kernel = torch.ops._C_ascend.chunk_gated_delta_rule_fwd_h_vllm(
        k_kernel,
        w_kernel,
        u_kernel,
        g=g_kernel,
        gk=None,
        initial_state=state_kernel,
        output_final_state=output_final_state,
        chunk_size=CHUNK_SIZE,
        save_new_value=True,
        cu_seqlens=padded_offsets,
        chunk_indices=chunk_indices,
        use_exp2=False,
        transpose_state_layout=False,
    )
    if export_checkpoint is not None:
        export_checkpoint(h)
    o_kernel = torch.ops._C_ascend.chunk_fwd_o_vllm(
        q_kernel,
        k_kernel,
        v_new,
        h,
        scale,
        g=g_kernel,
        g_gamma=None,
        cu_seqlens=padded_offsets,
        chunk_indices=chunk_indices,
        chunk_size=CHUNK_SIZE,
        transpose_state_layout=False,
    )

    out = o_kernel.transpose(1, 2).contiguous()
    out = _unpad_chunk_output(out, output_ranges, original_tokens, input_was_tnd)
    if not output_final_state:
        return out, None
    final_state = final_state_kernel.transpose(-1, -2).contiguous()
    if state_row_indices is not None:
        final_state = state.clone(memory_format=torch.contiguous_format).index_copy_(0, state_row_indices, final_state)
    return out, final_state

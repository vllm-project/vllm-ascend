# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOVA-KV FP32 head transforms. The input tensors are never modified."""

import torch
from vllm import envs

from ._jit import empty, launch
from .schedule import projection_rows


def _check_transform(x, weight, subtract=None, correction=None):
    if x.ndim not in (3, 4):
        raise ValueError("Expected THD or THGD input")
    heads, dim = x.shape[1], x.shape[-1]
    if (
        dim not in (256, 512)
        or weight.shape != (heads, dim, dim)
        or weight.device != x.device
        or weight.dtype != torch.float32
        or x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not weight.is_contiguous()
    ):
        raise ValueError("Invalid NOVA-KV transform")
    if subtract is not None and correction is not None:
        raise ValueError("NOVA-KV transforms accept either a centering mean or a query correction")
    bias = subtract if subtract is not None else correction
    if bias is not None and (
        bias.shape != (heads, dim) or bias.dtype != torch.float32 or bias.device != x.device or not bias.is_contiguous()
    ):
        raise ValueError("Expected one contiguous NOVA-KV mean vector per head")


def _project_kv(x, weight, bias, out, *, value=None, value_weight=None):
    # The one-sided path has no second input or bias for V. Use read-only aliases
    # in the unused slots so both signatures can share one implementation.
    _, heads, dim = x.shape
    paired = value is not None
    x = x.contiguous()
    launch(
        "head_transform",
        "build_kv",
        (heads, dim, str(x.dtype).split(".")[-1], paired, bias is not None),
        (
            x,
            value.contiguous() if paired else x,
            weight,
            value_weight if paired else weight,
            bias if bias is not None else weight.view(-1, dim)[:heads],
            out,
        ),
    )


def project_pair(key, value, books):
    """Joint K/V projection in [token, K heads then V heads, dim] order."""
    _check_transform(key, books.key.transform, subtract=books.key.mean)
    _check_transform(value, books.value.transform)
    if value.shape != key.shape or value.device != key.device or value.dtype != key.dtype:
        raise ValueError("Mismatched NOVA-KV K/V projection inputs")
    rows, heads, dim = key.shape
    out = empty("pair_projection", (rows, 2 * heads, dim), torch.float32, key.device)
    if rows:
        _project_kv(key, books.key.transform, books.key.mean, out, value=value, value_weight=books.value.transform)
    return out


def _project_batch(x, weight, heads, groups, subtract, correction, transpose, prefill_transform):
    """Contiguous FP32 Cube input is reused across all four output stripes."""
    rows, channels, dim = x.shape[0], heads * groups, x.shape[-1]
    padded = (rows + 63) // 64 * 64
    # Large prefill tiles have no reservation in the decode workspace.
    stage = torch.empty((channels, padded, dim), dtype=torch.float32, device=x.device)
    out = torch.empty((padded, channels, dim), dtype=torch.float32, device=x.device)
    bias = correction if correction is not None else subtract
    mean = torch.empty((rows, channels), dtype=torch.float32, device=x.device) if correction is not None else None
    launch(
        "head_transform",
        "build_stage",
        (heads, groups, str(x.dtype).split(".")[-1], subtract is not None, correction is not None),
        (
            x.contiguous().view(rows, channels, dim),
            bias if bias is not None else weight.view(-1, dim)[:heads],
            stage,
            mean if mean is not None else out.view(-1)[: rows * channels].view(rows, channels),
        ),
    )
    # Ascend L1 GEMM requires NT operands. Q and output already use this order.
    nt_weight = weight
    if not transpose:
        if prefill_transform is None:
            nt_weight = weight.transpose(-1, -2).contiguous()
        elif (
            prefill_transform.shape == weight.shape
            and prefill_transform.dtype == weight.dtype
            and prefill_transform.device == weight.device
            and prefill_transform.is_contiguous()
        ):
            nt_weight = prefill_transform
        else:
            raise ValueError("Invalid NOVA-KV prepacked FP32 projection")
    launch("head_transform", "build_batch", (heads, groups), (stage, nt_weight, out.transpose(0, 1)))
    return out[:rows].view_as(x), mean.view(x.shape[:-1]) if mean is not None else None


def transform(x, weight, *, subtract=None, correction=None, transpose=False, prefill_transform=None):
    """Return the FP32 transformed rows and, for Q only, their FP32 key-mean correction."""
    _check_transform(x, weight, subtract, correction)
    rows, heads, dim = x.shape[0], x.shape[1], x.shape[-1]
    groups = x.shape[2] if x.ndim == 4 else 1
    # Cube and Vector use distinct FP32 reduction trees. Keep identical
    # tokens on the same tree across batch sizes when explicitly requested.
    if rows >= 128 and dim == 256 and not envs.VLLM_BATCH_INVARIANT:
        return _project_batch(x, weight, heads, groups, subtract, correction, transpose, prefill_transform)
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    mean = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device) if correction is not None else None
    if not x.numel():
        return out, mean
    if not transpose and x.ndim == 3 and correction is None:
        _project_kv(x, weight, subtract, out)
        return out, None

    shared = projection_rows(rows, heads, groups, dim, device=x.device)
    bias = correction if correction is not None else subtract
    src = x.contiguous().float().view(-1, dim)
    launch(
        "head_transform",
        "build_grouped",
        (heads, groups, dim, shared, subtract is not None, correction is not None),
        (
            src,
            weight if transpose else weight.transpose(-1, -2).contiguous(),
            bias if bias is not None else weight.view(-1, dim)[:heads],
            out.view(-1, dim),
            # With correction disabled BIAS is never read or written.
            mean.view(-1) if mean is not None else src.view(-1)[: src.shape[0]],
        ),
    )
    return out, mean


def project_query(query, books):
    return transform(query, books.key.inverse, correction=books.key.mean, transpose=True)


def restore_output(values, books):
    return transform(values, books.value.transform, transpose=True)[0]

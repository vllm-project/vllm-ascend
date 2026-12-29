# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Joint K/V encoding and graph planning for NOVA-KV GQA on one TP rank."""

from itertools import product

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv import HEAD_DIM, NUM_GROUPS
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks

from ._jit import plan_codec
from .cache_io import write_both, write_vector
from .decode_bounds import compute_decode_bounds
from .encode import encode_pair, encode_vector
from .schedule import PIPELINE_GROUPS
from .transform import project_query, restore_output

_MAX_JOINT_ROWS = 64


def can_fuse_decode(query, key, value, views, slots, lengths, output):
    """Only uniform, single-token queries may share the decode writer and bounds."""
    rows = lengths.numel()
    if key.ndim != 3 or query.ndim != 3 or key.shape[1] == 0:
        return False
    heads = key.shape[1]
    groups = query.shape[1] // heads
    k, v, scales = views
    return (
        1 <= rows <= _MAX_JOINT_ROWS
        and groups in PIPELINE_GROUPS
        and query.device.type in ("npu", "meta")
        and query.dtype == key.dtype == value.dtype == output.dtype == torch.bfloat16
        and key.shape == value.shape == (rows, heads, HEAD_DIM)
        and query.shape == (rows, heads * groups, HEAD_DIM)
        and output.numel() == query.numel()
        and k.shape == v.shape
        and k.ndim == 4
        and k.shape[1:3] == (heads, NUM_GROUPS)
        and k.shape[3] > 0
        and k.shape[3] % 128 == 0
        and k.dtype == v.dtype == torch.uint8
        and scales.dtype == torch.bfloat16
        and scales.shape == (k.shape[0], heads, 2, k.shape[3])
        and k.stride() == v.stride()
        and k.stride()[1:] == (NUM_GROUPS * k.shape[3], k.shape[3], 1)
        and scales.stride()[1:] == (2 * k.shape[3], k.shape[3], 1)
        and k.stride(0) >= heads * NUM_GROUPS * k.shape[3]
        and scales.stride(0) >= heads * 2 * k.shape[3]
        and slots.shape == lengths.shape == (rows,)
        and slots.dtype in (torch.int32, torch.int64)
        and lengths.dtype in (torch.int32, torch.int64)
        and slots.is_contiguous()
        and lengths.is_contiguous()
        and all(t.device == query.device for t in (key, value, output, *views, slots, lengths))
    )


def prepare_decode(query, key, value, views, slots, lengths, starts, ends, books, *, packed):
    """Write each K/V pair once. Bounds include the newly written current token."""
    rows, heads, dim = key.shape
    codes, rms = encode_pair(key, value, books, packed)
    write_both(views, slots, codes, rms, lengths, starts, ends)
    return project_query(query.reshape(rows, heads, -1, dim), books)


def _meta_like(x):
    return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device="meta")


def reserve_codec(device: torch.device, heads: int, capacity: int) -> None:
    """Allocate joint scratch before profiling. Larger eager batches use the general path."""
    with plan_codec(device, reserve=True):
        books = _meta_books(heads)
        packed = books.decode_books.transpose(-1, -2).contiguous()
        kv = torch.empty((min(capacity, _MAX_JOINT_ROWS), heads, HEAD_DIM), dtype=torch.bfloat16, device="meta")
        encode_pair(kv, kv, books, packed)


def _meta_books(heads: int) -> GQACodebooks:
    from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import tensor_specs

    return GQACodebooks.from_tensors(
        **{name: torch.empty(shape, dtype=dtype, device="meta") for name, (dtype, shape) in tensor_specs(heads).items()}
    )


def register_codec(views, sizes, width: int, groups: int, joint: bool) -> None:
    """Trace both reachable codec paths without allocating device storage or touching data."""
    heads = views[0].shape[1]
    books = _meta_books(heads)
    packed = books.decode_books.transpose(-1, -2).contiguous() if joint else None
    pages = tuple(_meta_like(t) for t in views)
    with plan_codec(views[0].device):
        for rows in sizes:
            kv = torch.empty((rows, heads, HEAD_DIM), device="meta", dtype=torch.bfloat16)
            q = torch.empty((rows, heads * groups, HEAD_DIM), device="meta", dtype=torch.bfloat16)
            grouped = q.view(rows, heads, groups, HEAD_DIM)
            starts = torch.empty(rows, device="meta", dtype=torch.int32)
            ends = torch.empty_like(starts)
            for slot_dtype, length_dtype in product((torch.int64, torch.int32), (torch.int32, torch.int64)):
                lengths = torch.empty(rows // width, device="meta", dtype=length_dtype)
                slots = torch.empty(rows, device="meta", dtype=slot_dtype)
                if joint and can_fuse_decode(q, kv, kv, pages, slots, lengths, q):
                    prepare_decode(q, kv, kv, pages, slots, lengths, starts, ends, books, packed=packed)
                else:
                    for side, book in enumerate((books.key, books.value)):
                        codes, rms = encode_vector(kv, book.transform, book.centers, book.mean)
                        write_vector(pages[side], pages[2], slots, codes, rms, side)
                    compute_decode_bounds(
                        lengths, slots, starts, ends, width, slot_capacity=pages[0].shape[0] * pages[0].shape[-1]
                    )
                    project_query(grouped.float(), books)
            restore_output(grouped.float(), books)

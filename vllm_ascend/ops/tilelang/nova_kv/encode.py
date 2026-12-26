# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-head RMS and nearest-centroid encoding of transformed NOVA-KV vectors."""

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv import SCALE_FLOOR

from ._jit import empty, launch
from .transform import project_pair, transform


def _validate_centers(centers, heads, dim, device, packed):
    groups = dim // 4
    if (
        centers.shape != ((heads, groups, 4, 256) if packed else (heads, groups, 256, 4))
        or centers.dtype != torch.float16
        or centers.device != device
        or not centers.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP16 NOVA-KV centers")


def _encode(values, centers, *, packed, transient):
    rows, heads, dim = values.shape
    groups = dim // 4
    if transient:
        codes = empty("pair_codes", (rows, heads, groups), torch.uint8, values.device)
        rms = empty("pair_rms", (rows, heads), torch.float32, values.device)
    else:
        codes = torch.empty((rows, heads, groups), dtype=torch.uint8, device=values.device)
        rms = torch.empty((rows, heads), dtype=torch.float32, device=values.device)
    if rows:
        launch(
            "vector_quantize",
            "build_normalize",
            (dim, SCALE_FLOOR),
            (values.view(-1, dim), rms.view(-1)),
        )
        tile = 8 if rows <= 8 else 16 if rows <= 32 else 64
        launch(
            "vector_quantize",
            "build_nearest",
            (heads * groups, tile, packed),
            (values.view(rows, -1, 4), centers.view(-1, 1024), codes.view(rows, -1)),
        )
    return codes, rms


def encode_vector(x, matrix, centers, mean=None, *, prefill_transform=None):
    """Return uint8 indices and FP32 RMS. Only the paged writer rounds the RMS to BF16."""
    _, heads, dim = x.shape
    _validate_centers(centers, heads, dim, x.device, packed=False)
    values, _ = transform(x, matrix, subtract=mean, prefill_transform=prefill_transform)
    return _encode(values, centers, packed=False, transient=False)


def encode_pair(key, value, books, packed=None):
    """Use a single search grid for independent K/V centers, with worker-owned scratch."""
    _, heads, dim = key.shape
    centers = packed if packed is not None else books.decode_books
    _validate_centers(centers, 2 * heads, dim, key.device, packed=packed is not None)
    values = project_pair(key, value, books)
    return _encode(values, centers, packed=packed is not None, transient=True)

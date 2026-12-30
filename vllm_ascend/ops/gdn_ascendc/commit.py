# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from ._lib import load_ops
from .verify import _supports_cache


def try_commit(caches, ids: torch.Tensor, lengths: torch.Tensor) -> bool:
    """Validate every layer before launching the first in-place update."""
    if not caches or ids.ndim != 1 or ids.numel() == 0 or lengths.shape != ids.shape:
        return False
    if (
        ids.dtype != torch.int32
        or lengths.dtype != torch.int32
        or not ids.is_contiguous()
        or not lengths.is_contiguous()
    ):
        return False
    if ids.device != lengths.device or ids.device.type != "npu":
        return False
    ops = load_ops()
    if ops is None:
        return False
    layers = [cache.state_pages() for cache in caches]
    for state, replay in layers:
        if not _supports_cache(state, replay, 6) or state.device != ids.device or replay.device != ids.device:
            return False
        if ids.numel() * state.size(1) >= 2**31:
            return False
    stream = torch.npu.current_stream(ids.device).npu_stream
    for state, replay in layers:
        ops[1](
            stream,
            state.data_ptr(),
            replay.data_ptr(),
            ids.data_ptr(),
            lengths.data_ptr(),
            state.stride(0),
            replay.stride(0),
            ids.numel(),
            state.size(0),
            state.size(1),
        )
    return True

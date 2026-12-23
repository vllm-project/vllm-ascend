# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CT INT4 expert loading, layout conversion and bounded-memory post-processing."""

import sys

import torch

_INT4_PACK_FACTOR = 8  # Four bits per code in each INT32.


def unpack_output_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack signed nibbles, materializing one expert at a time."""
    if packed.dtype != torch.int8 or packed.ndim != 2:
        raise ValueError("Expected a 2D signed-nibble INT8 tensor")
    low = ((packed & 0xF) ^ 8) - 8
    high = packed >> 4
    return torch.stack((low, high), dim=1).flatten(0, 1)


def finish_expert_load(layer) -> None:
    """Consume the local write records. Incomplete shards invalidate the entire load."""
    writes = getattr(layer, "_ct_loaded", None)
    if writes is None:
        return
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        param = getattr(layer, name)
        count = len(writes.pop(id(param), ()))
        expected = param.size(0) * (2 if name.startswith("w13") else 1)
        if count != expected:
            writes.clear()
            raise ValueError(f"Incomplete {name}: loaded {count} of {expected} expert shards")
    del layer._ct_loaded


def process_expert_matrix(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce [E,K,N/2] bytes and [E,N] biases with FP32 scratch space for one expert."""
    if weight.dtype != torch.int8 or weight.ndim != 3:
        raise ValueError("Expected packed INT8 [E,N/2,K]")
    experts, stored_n, k = weight.shape
    n = stored_n * 2
    if tuple(scale.shape) != (experts, n, 1):
        raise ValueError(f"Invalid per-channel scale/layout: {weight.shape}, {scale.shape}")
    output = weight.new_empty((experts, k, stored_n))
    bias = torch.empty((experts, n), dtype=torch.float32, device=weight.device)
    for expert in range(experts):
        codes = unpack_output_int4(weight[expert])
        transposed = codes.t().contiguous()
        bias[expert].copy_(8 * (transposed.to(torch.float32) * scale[expert].t()).sum(dim=0))
        output[expert].copy_(weight[expert].t())
        del codes, transposed
    return output, bias


def repack_ct_int4(packed: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Repack CT offset-binary INT32 [N,ceil(K/8)] to signed INT8 [N/2,K] directly in byte space."""
    n, k = shape
    expected = (n, (k + _INT4_PACK_FACTOR - 1) // _INT4_PACK_FACTOR)
    if packed.device.type != "cpu" or packed.dtype != torch.int32 or tuple(packed.shape) != expected or n % 2:
        raise ValueError("Direct CT repack requires CPU INT32 packed weights and even N")
    # A transposed single column can be contiguous with a non-unit final stride.
    if packed.stride(-1) != 1:
        packed = packed.clone(memory_format=torch.contiguous_format)
    data = packed.contiguous().view(torch.uint8)
    if sys.byteorder == "big":
        data = data.reshape(n, -1, 4).flip(-1).flatten(1)
    # Adding/removing the CT offset of 8 toggles each nibble's sign bit.
    even = data[0::2] ^ 0x88
    odd = data[1::2] ^ 0x88
    output = data.new_empty((n // 2, data.shape[1] * 2))
    output[:, 0::2] = (even & 0x0F) | (odd << 4)
    output[:, 1::2] = (even >> 4) | (odd & 0xF0)
    return output[:, :k].contiguous().view(torch.int8)

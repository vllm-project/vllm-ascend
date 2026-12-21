# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu


def prepack_w4a8_weight(weight: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """Repack dense INT32 [..., K, N/8] as 256-column NZ panels for fused MC2.

    Each INT32 packs eight adjacent INT4 values, originally along N and
    then along K. The final shape is [..., N/256, 256, K/8].
    """
    if weight.device.type != "cpu" or weight.dtype != torch.int32 or weight.ndim not in (2, 3):
        raise ValueError("Expected a CPU INT32 tensor with shape [K, N/8] or [E, K, N/8]")
    k, packed_n = weight.shape[-2:]
    panel = 256
    if weight.numel() == 0 or k % panel or (packed_n * 8) % panel:
        raise ValueError("W4A8 panels require positive K and N divisible by 256")

    # Each byte stores two adjacent columns, with the even column in the low nibble.
    # Pair adjacent rows instead. Work one expert at a time to bound temporary storage.
    packed = weight.new_empty((*weight.shape[:-2], packed_n * 8, k // 8))
    for src, dst in zip(weight.view(-1, k, packed_n), packed.view(-1, packed_n * 8, k // 8)):
        data = src.contiguous().view(torch.uint8)
        even, odd = data[::2], data[1::2]
        out = dst.view(torch.uint8)
        out[::2].copy_(((even & 0x0F) | (odd << 4)).T)
        out[1::2].copy_(((even >> 4) | (odd & 0xF0)).T)

    # Give each panel its own NZ matrix. The byte cast selects 32-byte NZ blocks on A3.
    data = packed.unflatten(-2, (-1, panel)).view(torch.int8).npu(device)
    return torch_npu.npu_format_cast(data, 29).view(torch.int32)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu


def _repack_int4(weight: torch.Tensor) -> torch.Tensor:
    """Repack INT4 [K, N/8] or [E, K, N/8] from N-packed to K-packed INT32.

    Run once on CPU before the NPU FRACTAL_NZ cast. The returned [..., N, K/8]
    is for dispatch_ffn_combine(prepacked_w4a8=True) only. Scales and biases
    retain their logical output-channel order.
    """
    if weight.device.type != "cpu" or weight.dtype != torch.int32 or weight.ndim not in (2, 3):
        raise ValueError("Expected a CPU INT32 tensor with shape [K, N/8] or [E, K, N/8]")
    if weight.numel() == 0 or weight.shape[-2] % 8:
        raise ValueError("Expected a nonempty weight with K divisible by 8")

    # Each byte stores two adjacent columns, with the even column in the low nibble.
    # Pair adjacent rows instead. Work one expert at a time to bound temporary storage.
    k, packed_n = weight.shape[-2:]
    packed = weight.new_empty((*weight.shape[:-2], packed_n * 8, k // 8))
    for src, dst in zip(weight.view(-1, k, packed_n), packed.view(-1, packed_n * 8, k // 8)):
        data = src.contiguous().view(torch.uint8)
        even, odd = data[::2], data[1::2]
        out = dst.view(torch.uint8)
        out[::2].copy_(((even & 0x0F) | (odd << 4)).T)
        out[1::2].copy_(((even >> 4) | (odd & 0xF0)).T)
    return packed


def prepack_w4a8_weight(
    weight: torch.Tensor, device: torch.device | None = None, *, tiled: bool = False
) -> torch.Tensor:
    """Create the NPU NZ weight for the prepacked W4A8 fused operator at load time.

    Input is a dense CPU INT32 tensor of shape [K, N/8] or [E, K, N/8].
    With tiled=True, each panel of 256 output columns is a separate NZ
    matrix. The INT32 view has shape [..., N/256, 256, K/8] instead of
    [..., N, K/8]. Use the same layout and prepacked_w4a8=True for both
    projections.
    """
    packed = _repack_int4(weight)
    if tiled:
        if packed.shape[-2] % 256 or weight.shape[-2] % 256:
            raise ValueError("W4A8 panels require K and N divisible by 256")
        # Split N before casting so successive K slices of one panel are adjacent.
        packed = packed.unflatten(-2, (-1, 256))
    # Casting INT32 directly gives a 64-byte NZ block. CATLASS expects 32 bytes.
    data = packed.view(torch.int8).npu(device)
    return torch_npu.npu_format_cast(data, 29).view(torch.int32)

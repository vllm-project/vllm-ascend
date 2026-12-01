# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CT INT4 expert loading, layout conversion and bounded-memory post-processing."""

import sys
from collections.abc import Iterable, Iterator, Mapping

import torch

_INT4_BITS = 4
_INT4_PACK_FACTOR = 32 // _INT4_BITS
INT4_VALUES_PER_BYTE = 2


def pack_output_int4(codes: torch.Tensor) -> torch.Tensor:
    """[N, K] signed INT4 codes -> [N/2, K] signed-nibble bytes."""
    if codes.dtype != torch.int8 or codes.ndim != 2 or codes.shape[0] % 2:
        raise ValueError("Output packing requires an INT8 matrix with even N")
    return ((codes[0::2] & 0xF) | (codes[1::2] << 4)).contiguous()


def unpack_output_int4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_output_int4; only materialize one expert at a time."""
    if packed.dtype != torch.int8 or packed.ndim != 2:
        raise ValueError("Expected a 2D signed-nibble INT8 tensor")
    low = ((packed & 0xF) ^ 8) - 8
    high = packed >> 4
    return torch.stack((low, high), dim=1).flatten(0, 1)


def process_expert_matrix(
    weight: torch.Tensor, scale: torch.Tensor, *, packed_output: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Ascend [E,K,N/2] bytes and FP32 [E,N] correction bias.

    Keep the original bias formula and operation order. FP32 temporaries are
    bounded to ONE expert, rather than all local experts in a layer. The final
    packed destination coexists with the source of this projection only.
    """
    if weight.dtype != torch.int8 or weight.ndim != 3:
        raise ValueError("Expected INT8 [E,N,K] or packed [E,N/2,K]")
    experts, stored_n, k = weight.shape
    n = stored_n * INT4_VALUES_PER_BYTE if packed_output else stored_n
    if n % INT4_VALUES_PER_BYTE or tuple(scale.shape) != (experts, n, 1):
        raise ValueError(f"Invalid per-channel scale/layout: {weight.shape}, {scale.shape}")
    output = torch.empty((experts, k, n // 2), dtype=torch.int8, device=weight.device)
    bias = torch.empty((experts, n), dtype=torch.float32, device=weight.device)
    for expert in range(experts):
        codes = unpack_output_int4(weight[expert]) if packed_output else weight[expert]
        transposed = codes.t().contiguous()
        # Same expression as the old implementation, with E bounded to one.
        bias[expert].copy_(8 * (transposed.to(torch.float32) * scale[expert].t()).sum(dim=0))
        packed = weight[expert] if packed_output else pack_output_int4(codes)
        output[expert].copy_(packed.t())
        del codes, transposed, packed
    return output, bias


def repack_ct_int4(packed: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """CT offset-binary [N,K/8] INT32 -> signed [N/2,K] INT8 bytes.

    Pair output channels directly in byte space, without materializing [N,K]
    INT8 codes. Padded input columns are cropped after packing. This is CPU-only.
    """
    n, k = shape
    expected = (n, (k + _INT4_PACK_FACTOR - 1) // _INT4_PACK_FACTOR)
    if packed.device.type != "cpu" or packed.dtype != torch.int32 or tuple(packed.shape) != expected or n % 2:
        raise ValueError("Direct CT repack requires CPU INT32 packed weights and even N")
    data = packed.contiguous().view(torch.uint8)
    if sys.byteorder == "big":
        data = data.reshape(n, -1, 4).flip(-1).flatten(1)
    # Adding/removing the CT offset of 8 toggles each nibble's sign bit.
    even = data[0::2] ^ 0x88
    odd = data[1::2] ^ 0x88
    output = torch.empty((n // 2, data.shape[1] * 2), dtype=torch.uint8)
    output[:, 0::2] = (even & 0x0F) | (odd << 4)
    output[:, 1::2] = (even >> 4) | (odd & 0xF0)
    return output[:, :k].contiguous().view(torch.int8)


def unpack_packed_moe_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    projection_shapes: Mapping[str, tuple[int, int]],
    *,
    packed_output: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Unpack one CPU matrix at a time, before native TP slicing and fusion.

    Shapes come from the model, so weight_shape may precede or follow the data,
    including in another shard/load_weights call. No tensor buffering is needed.
    Scales and other tensors pass through unchanged; integer codes are never
    dequantized or fitted again.
    """
    for entry in weights:
        name, tensor = entry[:2]
        extra = entry[2:]
        stem, _, suffix = name.rpartition(".")
        if suffix not in ("weight_packed", "weight_shape"):
            yield (name, tensor, *extra)
            continue

        expert, _, projection = stem.rpartition(".")
        if projection not in projection_shapes or not expert.rsplit(".", 1)[-1].isdigit():
            raise ValueError(f"Packed W4A8 requires per-expert 2D projections, got {name!r}")
        shape = projection_shapes[projection]
        tensor = tensor.cpu()
        if suffix == "weight_shape":
            if tensor.dtype != torch.int64 or tensor.ndim != 1 or tuple(tensor.tolist()) != shape:
                raise ValueError(f"Invalid {name}: expected INT64 shape metadata {shape}, got {tensor}")
            continue

        packed_shape = (shape[0], (shape[1] + _INT4_PACK_FACTOR - 1) // _INT4_PACK_FACTOR)
        if tensor.dtype != torch.int32 or tuple(tensor.shape) != packed_shape:
            raise ValueError(
                f"Invalid {name}: expected INT32 packed shape {packed_shape} for {shape}, "
                f"got {tensor.dtype} {tuple(tensor.shape)}"
            )
        if packed_output:
            codes = repack_ct_int4(tensor, shape)
        else:
            # Keep compressed-tensors optional for pure layout conversion users.
            from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

            codes = unpack_from_int32(tensor, _INT4_BITS, torch.Size(shape)).contiguous()
        yield (f"{stem}.weight", codes, *extra)


def install_packed_moe_loader(layer: torch.nn.Module) -> None:
    """Adapt this RoutedExperts instance without changing its compute method."""
    original_load_weights = layer.load_weights

    def load_weights(weights):
        config = layer.moe_config
        hidden = config.hidden_dim_unpadded or config.hidden_dim
        intermediate = config.intermediate_size
        shapes = {
            layer.ckpt_gate_proj_name: (intermediate, hidden),
            layer.ckpt_down_proj_name: (hidden, intermediate),
        }
        if layer.ckpt_up_proj_name is not None:
            shapes[layer.ckpt_up_proj_name] = (intermediate, hidden)
        return original_load_weights(
            unpack_packed_moe_weights(
                weights, shapes, packed_output=getattr(getattr(layer, "scheme", None), "ct_packed_output", False)
            )
        )

    layer.load_weights = load_weights

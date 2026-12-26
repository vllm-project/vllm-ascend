# SPDX-License-Identifier: Apache-2.0
"""Read-only NOVA-KV parameters in physical KV-head order."""

from dataclasses import dataclass

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv import CODEBOOK_SIZE, GROUP_SIZE, HEAD_DIM, NUM_GROUPS


@dataclass(frozen=True)
class NovaCodebook:
    """One vector transform and its FP16 centers in physical head order."""

    transform: torch.Tensor
    centers: torch.Tensor
    mean: torch.Tensor | None = None
    inverse: torch.Tensor | None = None
    prefill_transform: torch.Tensor | None = None


def _head_slice(total_heads: int, rank: int, tp_size: int, heads: int) -> slice:
    """Match vLLM KV head sharding, including replication when TP exceeds the KV head count."""
    if not 0 <= rank < tp_size or heads < 1 or total_heads < 1:
        raise ValueError("Invalid NOVA-KV tensor parallel geometry")
    if total_heads == tp_size * heads:
        start = rank * heads
    elif heads == 1 and tp_size % total_heads == 0:
        start = rank // (tp_size // total_heads)
    else:
        raise ValueError("NOVA-KV artifact does not match tensor parallel geometry")
    return slice(start, start + heads)


def tensor_specs(heads: int) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """Disk and device tensors have the same dtypes and trailing dimensions."""
    transform = (heads, HEAD_DIM, HEAD_DIM)
    centers = (heads, NUM_GROUPS, CODEBOOK_SIZE, GROUP_SIZE)
    return {
        "key_mean": (torch.float32, (heads, HEAD_DIM)),
        "key_transform": (torch.float32, transform),
        "key_inverse": (torch.float32, transform),
        "value_transform": (torch.float32, transform),
        "key_codebooks": (torch.float16, centers),
        "value_codebooks": (torch.float16, centers),
    }


def _validate_tensors(data: dict[str, torch.Tensor], heads: int) -> None:
    specs = tensor_specs(heads)
    if data.keys() != specs.keys():
        raise ValueError(
            f"Invalid NOVA-KV fields: missing {sorted(specs.keys() - data.keys())}, "
            f"unexpected {sorted(data.keys() - specs.keys())}"
        )
    for name, (dtype, shape) in specs.items():
        tensor = data[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Expected a NOVA-KV tensor for {name}")
        if tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(f"NOVA-KV {name}: expected {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}")


@dataclass(frozen=True)
class GQACodebooks:
    key: NovaCodebook
    value: NovaCodebook
    decode_books: torch.Tensor

    @classmethod
    def from_tensors(cls, key_mean, key_transform, key_inverse, value_transform, key_codebooks, value_codebooks):
        if key_mean.ndim != 2 or key_mean.shape[0] == 0:
            raise ValueError("Invalid NOVA-KV mean geometry")
        _validate_tensors(
            dict(
                key_mean=key_mean,
                key_transform=key_transform,
                key_inverse=key_inverse,
                value_transform=value_transform,
                key_codebooks=key_codebooks,
                value_codebooks=value_codebooks,
            ),
            key_mean.shape[0],
        )
        # The fused kernel consumes one tensor. The encoder retains only views.
        packed = torch.cat((key_codebooks, value_codebooks), dim=0).contiguous()
        k, v = packed.chunk(2)
        # The Cube kernel consumes NT operands. Prepare the transposes once per
        # local head before profiling. Do not round or alter the saved FP32 tensors.
        kt = key_transform.transpose(-1, -2).contiguous()
        vt = value_transform.transpose(-1, -2).contiguous()
        return cls(
            NovaCodebook(key_transform, k, key_mean, key_inverse, kt),
            NovaCodebook(value_transform, v, prefill_transform=vt),
            packed,
        )

    @classmethod
    def from_global_tensors(
        cls,
        data: dict[str, torch.Tensor],
        device: torch.device | str,
        rank: int,
        tp_size: int,
        heads: int,
        *,
        total_heads: int,
    ) -> "GQACodebooks":
        """Validate the complete CPU layer before sharding, including heads owned by other ranks."""
        _validate_tensors(data, total_heads)
        for name, tensor in data.items():
            if tensor.device.type != "cpu" or not torch.isfinite(tensor).all():
                raise ValueError(f"Expected finite NOVA-KV CPU tensor for {name}")
        local = _head_slice(total_heads, rank, tp_size, heads)
        # Direct FP32 transforms must keep their low bits, even for a BF16 model.
        tensors = {name: tensor[local].to(device=device).contiguous() for name, tensor in data.items()}
        return cls.from_tensors(**tensors)

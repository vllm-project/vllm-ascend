# SPDX-License-Identifier: Apache-2.0
"""Symmetric four-dimensional NOVA-KV vector quantization for both K and V."""

from dataclasses import dataclass, fields

import torch

GROUP_SIZE = 4
CODEBOOK_SIZE = 256
FORMAT_VERSION = 2
SCALE_FLOOR = 1e-8


def head_transform(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return torch.einsum("thd,hde->the", x.float(), matrix.float())


@dataclass
class NovaCodec:
    key_mean: torch.Tensor
    key_transform: torch.Tensor
    key_inverse: torch.Tensor
    value_transform: torch.Tensor
    codebooks: torch.Tensor
    value_codebooks: torch.Tensor

    def __post_init__(self):
        if self.key_mean.ndim != 2:
            raise ValueError("Invalid NOVA-KV mean geometry")
        heads, dim = self.key_mean.shape
        if heads < 1 or dim < GROUP_SIZE or dim % GROUP_SIZE:
            raise ValueError("Invalid NOVA-KV head geometry")
        for matrix in (self.key_transform, self.key_inverse, self.value_transform):
            if matrix.shape != (heads, dim, dim):
                raise ValueError("Invalid NOVA-KV transform geometry")
        if self.codebooks.shape != (heads, dim // GROUP_SIZE, CODEBOOK_SIZE, GROUP_SIZE):
            raise ValueError("Invalid NOVA-KV codebook geometry")
        if self.value_codebooks.shape != self.codebooks.shape:
            raise ValueError("Invalid NOVA-KV value codebook geometry")
        if self.codebooks.dtype != torch.float16 or self.value_codebooks.dtype != torch.float16:
            raise ValueError("NOVA-KV requires FP16 codebooks for both K and V")
        if not all(getattr(self, field.name).is_floating_point() for field in fields(self)):
            raise ValueError("NOVA-KV artifacts require floating point tensors")
        device = self.key_mean.device
        self._group_index = torch.arange(dim // GROUP_SIZE, device=device, dtype=torch.long)
        self._head_index = torch.arange(heads, device=device, dtype=torch.long)
        # These persistent copies must exist before vLLM profiles memory.
        self._books_float = self.codebooks.float()
        self._book_norms = self._books_float.square().sum(-1).unsqueeze(0)

        self._vbooks_float = self.value_codebooks.float().contiguous()
        self._vbook_norms = self._vbooks_float.square().sum(-1).unsqueeze(0)

    @classmethod
    def load(cls, path: str, device: torch.device, rank: int, tp_size: int, heads: int):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION:
            raise ValueError("Expected a NOVA-KV v2 artifact. Recalibrate legacy scalar-value artifacts.")
        if (
            data.get("vvq_variant") != "paper_vq_us"
            or data.get("codebook_format") != "float16"
            or data.get("center_precision") != "direct_fp16"
            or "encoder_value_codebooks" in data
            or "vvq_gain" in data
        ):
            raise ValueError("Expected symmetric K/V vector quantization with direct FP16 centers")
        for field in fields(cls):
            tensor = data.get(field.name)
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or tensor.ndim == 0:
                raise ValueError(f"Invalid NOVA-KV artifact tensor: {field.name}")
        if data["key_mean"].ndim != 2:
            raise ValueError("Invalid NOVA-KV mean geometry")
        total_heads = data["key_mean"].shape[0]
        if tp_size < 1 or not 0 <= rank < tp_size or heads < 1:
            raise ValueError("Invalid NOVA-KV tensor parallel geometry")
        if total_heads >= tp_size and total_heads == tp_size * heads:
            start = rank * heads
        elif total_heads > 0 and tp_size % total_heads == 0 and heads == 1:
            start = rank // (tp_size // total_heads)
        else:
            raise ValueError("NOVA-KV artifact does not match tensor parallel geometry")
        tensors = {}
        for field in fields(cls):
            tensor = data[field.name]
            if tensor.shape[0] != total_heads or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid NOVA-KV artifact tensor: {field.name}")
            shard = tensor[start : start + heads]
            if field.name not in ("codebooks", "value_codebooks"):
                # Match the calibrated inference boundary. Keep the centers in FP16.
                shard = shard.bfloat16().float()
                if not torch.isfinite(shard).all():
                    raise ValueError(f"NOVA-KV transform exceeds BF16 range: {field.name}")
            tensors[field.name] = shard.to(device=device)
        return cls(**tensors)

    def encode(self, key: torch.Tensor, value: torch.Tensor, chunk_size: int = 256):
        if chunk_size < 1:
            raise ValueError("NOVA-KV codec chunk_size must be positive")
        if key.ndim != 3 or value.shape != key.shape or key.shape[1:] != self.key_mean.shape:
            raise ValueError("NOVA-KV input does not match artifact geometry")
        if not key.shape[0]:
            shape = (*key.shape[:2], key.shape[-1] // GROUP_SIZE)
            return (
                torch.empty(shape, device=key.device, dtype=torch.uint8),
                torch.empty(shape, device=key.device, dtype=torch.uint8),
                torch.empty((*key.shape[:2], 3), device=key.device, dtype=torch.bfloat16),
            )
        # Bound the transformed activations as well as the nearest-centroid search.
        keys, values, scales = [], [], []
        for k, v in zip(key.split(chunk_size), value.split(chunk_size), strict=True):
            transformed = head_transform(k.float() - self.key_mean, self.key_transform)
            rotated = head_transform(v, self.value_transform)
            k_code, k_scale = self._encode_groups(transformed, self._books_float, self._book_norms)
            v_code, v_scale = self._encode_groups(rotated, self._vbooks_float, self._vbook_norms)
            keys.append(k_code)
            values.append(v_code)
            # The reserved third component keeps the existing 134-byte packet pitch.
            scales.append(torch.cat((k_scale, v_scale, torch.zeros_like(v_scale)), -1).bfloat16())
        return torch.cat(keys), torch.cat(values), torch.cat(scales)

    @staticmethod
    def _encode_groups(x, books, norms):
        rms = x.square().mean(-1, keepdim=True).sqrt().clamp_min(SCALE_FLOOR)
        rows = (x / rms).reshape(x.shape[0], x.shape[1], -1, GROUP_SIZE)
        distances = rows.square().sum(-1, keepdim=True) + norms
        distances = distances - 2 * torch.einsum("thgd,hgcd->thgc", rows, books)
        return distances.argmin(-1).to(torch.uint8), rms

    def decode_rotated_value(self, payload, scales):
        tokens, heads, groups = payload.shape
        base = (self._head_index[:, None] * groups + self._group_index) * CODEBOOK_SIZE
        flat = (base + payload.long()).reshape(-1)
        restored = self.value_codebooks.reshape(-1, GROUP_SIZE).index_select(0, flat)
        return restored.view(tokens, heads, groups * GROUP_SIZE).float() * scales[..., 1:2].float()

    def decode(
        self,
        key_indices: torch.Tensor,
        value_payload: torch.Tensor,
        scales: torch.Tensor,
        output_dtype: torch.dtype | None = None,
    ):
        tokens, heads, groups = key_indices.shape
        # Direct table indexing avoids materializing an expanded [T,H,G,256,4]
        # view and the 5-D gather index on every decode step.
        flat_index = (
            self._head_index[None, :, None] * groups + self._group_index[None, None, :]
        ) * CODEBOOK_SIZE + key_indices.long()
        transformed_key = (
            self.codebooks.reshape(-1, GROUP_SIZE)
            .index_select(0, flat_index.reshape(-1))
            .reshape(tokens, heads, groups * GROUP_SIZE)
        )
        key = head_transform(transformed_key.float() * scales[..., :1].float(), self.key_inverse) + self.key_mean
        rotated_value = self.decode_rotated_value(value_payload, scales)
        value = head_transform(rotated_value, self.value_transform.transpose(-1, -2))
        if output_dtype is not None:
            key = key.to(output_dtype)
            value = value.to(output_dtype)
        return key, value


def packet_bytes(head_dim: int) -> int:
    if head_dim < GROUP_SIZE or head_dim % GROUP_SIZE:
        raise ValueError("NOVA-KV head dimension must be divisible by four")
    return head_dim // 2 + 6


def cache_views(raw: torch.Tensor, spec, kernel_block_size: int):
    if isinstance(raw, (tuple, list)):
        raise ValueError("NOVA-KV requires a combined raw cache allocation")
    if raw.dtype not in (torch.int8, torch.uint8) or raw.ndim != 1 or not raw.is_contiguous():
        raise ValueError("NOVA-KV requires a contiguous one-dimensional byte allocation")
    if raw.numel() % spec.page_size_bytes or spec.page_size_bytes % 2 or raw.storage_offset() % 2:
        raise ValueError("NOVA-KV cache pages must be complete and BF16 aligned")
    if spec.block_size * spec.num_kv_heads * packet_bytes(spec.head_size) > spec.page_size_bytes:
        raise ValueError("NOVA-KV page is smaller than its packed contents")
    pages = raw.numel() // spec.page_size_bytes
    shape = (pages, spec.block_size, spec.num_kv_heads, packet_bytes(spec.head_size))
    if spec.block_size != kernel_block_size:
        raise ValueError("NOVA-KV reference backend does not split kernel pages")
    return torch.as_strided(
        raw.view(torch.uint8),
        shape,
        (spec.page_size_bytes, spec.num_kv_heads * shape[-1], shape[-1], 1),
    )

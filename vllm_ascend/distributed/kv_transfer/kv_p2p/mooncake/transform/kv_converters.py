# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""SFA main-cache conversions and the shared Mooncake converter registry."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

import torch

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE, get_sfa_qsfa_packed_head_dim, get_tq_fused_slot_bytes
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.quantization.methods.kv_cache.turboquant import HEAD_DIM
from vllm_ascend.quantization.methods.kv_cache.turboquant.latent import TurboQuantLatent

from . import KVTransform, Plane
from .dsa_converters import BF16ToPackedFP8, IndexerToPackedFP8


class _SFA(KVTransform):
    """Shared SFA layout resolution for the SFA main-cache converters.

    Every SFA converter reuses this ``layouts`` (which SFA layers convert and
    their source/target planes). A concrete converter only declares the format
    pair (``source``/``target``) and how to ``convert`` one row.
    """

    source: ClassVar[str]
    target: ClassVar[str]

    def layouts(self, spec: Any, producer: bool) -> tuple[tuple[Plane, ...], tuple[Plane, ...]] | None:
        if not isinstance(spec, AscendMLAAttentionSpec):
            return None
        fmt = self.source if producer else self.target
        if spec.cache_sparse_sfa_c8 != (fmt == "c8") or spec.cache_sparse_sfa_turboquant != (fmt == "tq4"):
            return None
        rope = spec.qk_rope_head_dim
        if spec.kv_lora_rank != HEAD_DIM or not rope or spec.store_on_host:
            return None
        layouts = {
            "bf16": (Plane(HEAD_DIM, torch.bfloat16), Plane(rope, torch.bfloat16)),
            "c8": (Plane(get_sfa_qsfa_packed_head_dim(HEAD_DIM, rope), torch.int8),),
            "tq4": (Plane(get_tq_fused_slot_bytes(HEAD_DIM, rope), torch.int8),),
        }
        return layouts[self.source], layouts[self.target]


class _ToTQ4(_SFA):
    """Packs a BF16 ``(latent, rope)`` row into the fused TQ4 page."""

    target = "tq4"

    def __init__(self):
        self.quantizer = TurboQuantLatent()

    def convert(self, *parts: torch.Tensor) -> torch.Tensor:
        latent, rope = parts
        # Match the fused attention slot. Decode applies the latent scale
        # to the entire row, including RoPE.
        packed = self.quantizer.compress(latent).reshape(latent.shape[0], -1).view(torch.int8)
        codes, scale_bytes = packed.split((HEAD_DIM // 2, torch.float16.itemsize), dim=-1)
        scale = scale_bytes.contiguous().view(torch.float16)
        normalized = (rope.float() / (scale.float() + 1e-20)).bfloat16()
        return torch.cat((codes, normalized.view(torch.int8), scale_bytes), dim=-1)


class BF16ToTQ4(_ToTQ4):
    """BF16 SFA cache -> TQ4 (uses the shared TQ4 packing)."""

    source = "bf16"
    target = "tq4"
    mode = "bf16_to_tq4"


class C8ToTQ4(_ToTQ4):
    """C8 SFA cache -> TQ4: dequantise to BF16, then reuse the TQ4 packing."""

    source = "c8"
    mode = "c8_to_tq4"

    def convert(self, *parts: torch.Tensor) -> torch.Tensor:
        (rows,) = parts
        tiles = HEAD_DIM // SFA_QSFA_TILE_SIZE
        scale_bytes = tiles * torch.float32.itemsize
        values = rows[:, :HEAD_DIM].reshape(-1, tiles, SFA_QSFA_TILE_SIZE)
        scales = rows[:, -scale_bytes:].contiguous().view(torch.float32)
        latent = (values.float() * scales.unsqueeze(-1)).reshape(-1, HEAD_DIM).bfloat16()
        rope = rows[:, HEAD_DIM:-scale_bytes].contiguous().view(torch.bfloat16)
        return super().convert(latent, rope)


class BF16ToC8(_SFA):
    """BF16 SFA cache -> C8 (int8 block-quantised values + BF16 rope + FP32 scales)."""

    source = "bf16"
    target = "c8"
    mode = "bf16_to_c8"

    def convert(self, *parts: torch.Tensor) -> torch.Tensor:
        # Lazy import: keep the NPU op dependency out of module import time.
        import torch_npu

        latent, rope = parts
        values, scales = torch_npu.npu_dynamic_block_quant(
            latent.unsqueeze(1), dst_type=torch.int8, row_block_size=1, col_block_size=SFA_QSFA_TILE_SIZE
        )
        return torch.cat(
            (values.flatten(1), rope.view(torch.int8), scales.float().contiguous().view(torch.int8).flatten(1)),
            dim=-1,
        )


TRANSFORMS: Mapping[str, type[KVTransform]] = MappingProxyType(
    {
        C8ToTQ4.mode: C8ToTQ4,
        BF16ToTQ4.mode: BF16ToTQ4,
        BF16ToC8.mode: BF16ToC8,
        BF16ToPackedFP8.mode: BF16ToPackedFP8,
        IndexerToPackedFP8.mode: IndexerToPackedFP8,
    }
)

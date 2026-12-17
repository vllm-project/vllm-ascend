# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV storage per physical head, independent of the attention implementation."""

from dataclasses import dataclass, fields

import torch

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.core.kv_cache_interface import AscendPackedAttentionSpec
from vllm_ascend.quantization.methods.kv_cache.nova_kv import GROUP_SIZE


@dataclass(frozen=True)
class NovaVectorSpec:
    dim: int

    def __post_init__(self):
        if self.dim not in (256, 512):
            raise ValueError("NOVA-KV supports 256- or 512-dimensional vectors")

    @property
    def groups(self) -> int:
        return self.dim // GROUP_SIZE


@dataclass(frozen=True)
class NovaCacheLayout:
    vectors: tuple[NovaVectorSpec, ...]
    reserved_scales: int = 0

    def __post_init__(self):
        if not self.vectors or self.reserved_scales < 0:
            raise ValueError("Invalid NOVA-KV cache layout")

    @property
    def scale_count(self) -> int:
        return len(self.vectors) + self.reserved_scales

    @property
    def payload_bytes(self) -> int:
        return sum(v.groups for v in self.vectors) + 2 * self.scale_count

    def components(self, heads: int, page: int):
        shapes = tuple((heads, v.groups, page) for v in self.vectors)
        return (*shapes, (heads, self.scale_count, page)), (torch.uint8,) * len(shapes) + (torch.bfloat16,)


# Preserve the third scale lane and the plane order of the P8 decode kernel.
GQA_LAYOUT = NovaCacheLayout((NovaVectorSpec(256),) * 2, reserved_scales=1)


@dataclass(frozen=True, kw_only=True)
class NovaKVGQACacheSpec(AscendPackedAttentionSpec):
    @classmethod
    def from_spec(cls, spec: FullAttentionSpec):
        if spec.head_size != 256 or spec.head_size_v != 256 or spec.state_content_bytes is not None:
            raise ValueError("NOVA-KV GQA requires unpacked D256 K/V inputs")
        args = {f.name: getattr(spec, f.name) for f in fields(spec) if f.init}
        args.update(dtype=torch.uint8, state_content_bytes=GQA_LAYOUT.payload_bytes)
        return cls(**args)

    def get_packed_cache_layout(self, kernel_block_size: int):
        if kernel_block_size <= 0 or kernel_block_size % 128 or self.block_size % kernel_block_size:
            raise ValueError("NOVA-KV kernel blocks must divide the manager block and be a multiple of 128")
        splits = self.block_size // kernel_block_size
        if self.page_size_bytes % (2 * splits):
            raise ValueError("NOVA-KV split pages must be evenly padded and BF16 aligned")
        return GQA_LAYOUT.components(self.num_kv_heads, kernel_block_size)

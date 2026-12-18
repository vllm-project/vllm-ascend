# SPDX-License-Identifier: Apache-2.0
"""Physical layout of the NOVA-KV dual-vector GQA cache."""

from dataclasses import dataclass, fields
from typing import ClassVar

import torch
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.core.kv_cache_interface import AscendPackedAttentionSpec
from vllm_ascend.quantization.methods.kv_cache.nova_kv import HEAD_DIM, NUM_GROUPS

# The kernel consumes two uint8 index planes followed by BF16 K RMS,
# V RMS, and a reserved zero lane. One slot describes one head and token.
_SCALE_LANES = 3
SLOT_BYTES = 2 * NUM_GROUPS + 2 * _SCALE_LANES


@dataclass(frozen=True, kw_only=True)
class NovaKVGQACacheSpec(AscendPackedAttentionSpec):
    # Keep the compressed page size in hybrid groups. The unified allocator
    # cannot build the three strided views used by the GQA kernels.
    align_kv_cache_with_mamba: ClassVar[bool] = False
    supports_unified_kv_cache: ClassVar[bool] = False

    @classmethod
    def from_spec(cls, spec: FullAttentionSpec) -> "NovaKVGQACacheSpec":
        if spec.head_size != HEAD_DIM or spec.head_size_v != HEAD_DIM or spec.state_content_bytes is not None:
            raise ValueError("NOVA-KV GQA requires unpacked D256 K/V inputs")
        if spec.tokens_per_state != 1 or spec.num_head_slots is not None:
            raise ValueError("NOVA-KV GQA requires one state per token and one slot per KV head")
        if spec.block_size <= 0 or spec.block_size % 128:
            raise ValueError("NOVA-KV requires a positive cache block size divisible by 128")
        args = {f.name: getattr(spec, f.name) for f in fields(spec) if f.init}
        args.update(dtype=torch.uint8, state_content_bytes=SLOT_BYTES)
        return cls(**args)

    def get_packed_cache_layout(self, kernel_block_size: int):
        if kernel_block_size <= 0 or kernel_block_size % 128 or self.block_size % kernel_block_size:
            raise ValueError("NOVA-KV kernel blocks must divide the manager block and be a multiple of 128")
        splits = self.block_size // kernel_block_size
        if self.page_size_bytes % (2 * splits):
            raise ValueError("NOVA-KV split pages must be evenly padded and BF16 aligned")
        codes = (self.num_kv_heads, NUM_GROUPS, kernel_block_size)
        scales = (self.num_kv_heads, _SCALE_LANES, kernel_block_size)
        return (codes, codes, scales), (torch.uint8, torch.uint8, torch.bfloat16)


def nova_kv_cache_spec(spec: KVCacheSpec, *, full_attention: bool, layer_name: str) -> NovaKVGQACacheSpec:
    """Only convert plain full attention, both before and after layout bridging."""
    if not full_attention or type(spec) is not FullAttentionSpec:
        raise ValueError(f"NOVA-KV requires unpacked full attention for {layer_name}")
    return NovaKVGQACacheSpec.from_spec(spec)

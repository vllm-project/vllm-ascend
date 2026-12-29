# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend GQA backend for NOVA-KV packed pages."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionImpl, AttentionLayer, AttentionType
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder, AscendAttentionState, AscendMetadata
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.quantization.methods.kv_cache.nova_kv import HEAD_DIM, NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import KERNEL_BLOCK_SIZE, nova_kv_attention_spec

if TYPE_CHECKING:
    from vllm_ascend.quantization.methods.kv_cache.nova_kv.gqa import NovaKVAttention


class AscendNovaKVBackend(AttentionBackend):
    """Use the packed cache allocator and write K/V once inside forward."""

    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = [NOVA_KV_CACHE_DTYPE]
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.dtype == torch.bfloat16:
            return spec  # A native MTP draft keeps its dense pages.
        return nova_kv_attention_spec(spec)

    @staticmethod
    def get_impl_cls() -> type[AscendNovaKVImpl]:
        return AscendNovaKVImpl

    @staticmethod
    def get_builder_cls() -> type[AscendNovaKVMetadataBuilder]:
        return AscendNovaKVMetadataBuilder

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [HEAD_DIM]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [KERNEL_BLOCK_SIZE]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Let the core pack target, draft and recurrent groups by bytes per block.
        return (KVCacheLayout.BLNHC,)


@dataclass
class AscendNovaKVMetadata(AscendMetadata):
    nova_is_prefilling: list[bool] | None = None
    nova_verify_width: int = 0

    @cached_property
    def request_batches(self) -> list[tuple[slice, slice, int]]:
        """Group adjacent decode requests of equal width once for all layers.

        A zero width marks an individual prefill, including a one-token
        prompt tail. Keep request and token indices separate for MTP.
        """
        batches: list[tuple[slice, slice, int]] = []
        start = 0
        for request, end in enumerate(self.actual_seq_lengths_q):
            if start >= self.num_actual_tokens:
                break  # Native FIA may append a synthetic padding request.
            end = min(end, self.num_actual_tokens)
            if end <= start:
                continue
            prefill = self.nova_is_prefilling is None or self.nova_is_prefilling[request]
            width = 0 if prefill else end - start
            if width and batches and batches[-1][2] == width and batches[-1][0].stop == request:
                requests, tokens, _ = batches[-1]
                batches[-1] = slice(requests.start, request + 1), slice(tokens.start, end), width
            else:
                batches.append((slice(request, request + 1), slice(start, end), width))
            start = end
        return batches


class AscendNovaKVMetadataBuilder(AscendAttentionMetadataBuilder):
    metadata_cls = AscendNovaKVMetadata

    @classmethod
    def get_cudagraph_support(cls, vllm_config: VllmConfig, kv_cache_spec: AttentionSpec) -> AttentionCGSupport:
        if vllm_config.speculative_config is not None:
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendNovaKVMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        assert isinstance(metadata, AscendNovaKVMetadata)
        # Captured buckets need the complete slot buffer, including -1 padding.
        metadata.slot_mapping = common_attn_metadata.slot_mapping
        flags = common_attn_metadata.is_prefilling
        if flags is not None:
            # V2 supplies the scheduler's CPU flags, including non-MTP prompt tails.
            prefilling = flags[: common_attn_metadata.num_reqs].tolist()
            metadata.nova_is_prefilling = prefilling
            if any(prefilling) and metadata.attn_state == AscendAttentionState.DecodeOnly:
                metadata.attn_state = AscendAttentionState.ChunkedPrefill
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata: AscendCommonAttentionMetadata) -> AscendNovaKVMetadata:
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        assert isinstance(metadata, AscendNovaKVMetadata)
        # Mixed eager batches require the actual query boundaries, even with MTP enabled.
        width = metadata.max_query_len or 1
        if self.speculative_config is not None and width > 1:
            metadata.nova_verify_width = width
        return metadata


class AscendNovaKVImpl(AttentionImpl):
    _uses_nova_kv = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        **kwargs,
    ):
        from vllm_ascend.quantization.methods.kv_cache.nova_kv.gqa import validate_nova_kv_attention

        if kv_cache_dtype != NOVA_KV_CACHE_DTYPE:
            raise ValueError(f"NOVA-KV requires {NOVA_KV_CACHE_DTYPE} cache storage")
        self.num_heads = num_heads
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if self.num_kv_heads < 1 or num_heads % self.num_kv_heads:
            raise ValueError("NOVA-KV requires a whole number of query heads per KV head")
        self.num_queries_per_kv = num_heads // self.num_kv_heads
        validate_nova_kv_attention(
            attn_type=attn_type,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            sliding_window=sliding_window,
            alibi_slopes=alibi_slopes,
            sinks=sinks,
            logits_soft_cap=logits_soft_cap,
            head_size=head_size,
            num_queries_per_kv=self.num_queries_per_kv,
        )
        self.kv_cache_dtype = kv_cache_dtype
        self.head_size = head_size
        self.scale = float(scale)
        self.nova_gqa: NovaKVAttention | None = None

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendNovaKVMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("NOVA-KV does not support fused output quantization")
        if self.nova_gqa is None:
            raise RuntimeError("NOVA-KV must be prepared before model execution")
        decode_only = (
            attn_metadata is not None
            and attn_metadata.attn_state == AscendAttentionState.DecodeOnly
            and (attn_metadata.max_query_len or 1) == 1
        )
        return self.nova_gqa.forward(query, key, value, kv_cache, attn_metadata, output, decode_only=decode_only)

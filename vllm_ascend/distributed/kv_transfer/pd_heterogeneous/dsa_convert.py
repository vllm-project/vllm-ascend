# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4 DSA row converters: BF16 to FP8 and INT8/FP16 to packed FP8."""

from __future__ import annotations

import math
from typing import Any

import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.converters import TransferConvert, register
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging import CANONICAL_ROW_BYTES

DSA_CANONICAL_KV_DIM = 512
INDEXER_KEY_DIM = 128


@register("bf16_fp8")
class DsaBf16ToFp8(TransferConvert):
    """Quantize canonical BF16 DSA rows into the local packed FP8 cache."""

    row_bytes = DSA_CANONICAL_KV_DIM * torch.bfloat16.itemsize

    def staging_components(self) -> tuple[tuple[int, int], ...]:
        return ((0, self.row_bytes),)

    def bind(self, target_cache: Any) -> None:
        if not isinstance(target_cache, torch.Tensor) or target_cache.dtype != torch.float8_e4m3fn:
            raise RuntimeError(f"BF16 to FP8 conversion needs a float8_e4m3fn target cache, got {target_cache}")
        if not callable(getattr(torch.ops.cann_ops_transformer, "kv_compress_epilog", None)):
            raise RuntimeError("Missing kv_compress_epilog kernel")
        self._target = target_cache.view(torch.uint8)

    def convert(self, staging: torch.Tensor, rows: int, slots: torch.Tensor) -> None:
        canonical = staging[: rows * self.row_bytes].view(torch.bfloat16).view(rows, DSA_CANONICAL_KV_DIM)
        torch.ops.cann_ops_transformer.kv_compress_epilog(
            cache=self._target,
            x=canonical,
            slot_mapping=slots,
            quant_group_size=64,
            quant_mode="fp8_bf16",
            round_scale=True,
            x_scale=1.0,
        )


@register("int8+fp16_fp8+fp32")
class DsaIndexerToPackedFp8(TransferConvert):
    """Dequantize INT8 indexer keys and re-pack them into the local FP8/FP32 pages."""

    row_bytes = INDEXER_KEY_DIM + torch.float16.itemsize

    def staging_components(self) -> tuple[tuple[int, int], ...]:
        raw_base = self.max_rows * CANONICAL_ROW_BYTES
        return ((raw_base, INDEXER_KEY_DIM), (raw_base + self.max_rows * INDEXER_KEY_DIM, torch.float16.itemsize))

    def bind(self, target_cache: Any) -> None:
        if not isinstance(target_cache, (tuple, list)) or len(target_cache) not in (2, 3):
            raise RuntimeError(f"Invalid packed indexer target components: {target_cache}")
        if len(target_cache) == 3:
            packed = target_cache[2]
        else:
            key_cache, scale_cache = target_cache
            # Same packed-page ABI as
            # vllm_ascend.attention.utils.combine_cache_components: the key rows
            # and their scales are strided views into the same physical pages,
            # with the scales starting right behind the first page's rows. Any
            # other layout would make the alias below read unrelated memory.
            if (
                key_cache.untyped_storage().data_ptr() != scale_cache.untyped_storage().data_ptr()
                or scale_cache.data_ptr() - key_cache.data_ptr()
                != math.prod(key_cache.shape[1:]) * key_cache.element_size()
                or key_cache.stride(0) * key_cache.element_size() != scale_cache.stride(0) * scale_cache.element_size()
            ):
                raise RuntimeError("Indexer key/scale components are not packed page views")
            packed_shape = (
                *key_cache.shape[:-1],
                key_cache.shape[-1] + scale_cache.shape[-1] * scale_cache.element_size() // key_cache.element_size(),
            )
            packed_inner_strides = tuple(math.prod(packed_shape[dim + 1 :]) for dim in range(1, len(packed_shape)))
            packed = torch.as_strided(
                key_cache,
                packed_shape,
                (key_cache.stride(0), *packed_inner_strides),
                storage_offset=key_cache.storage_offset(),
            )
        if not callable(getattr(torch.ops._C_ascend, "indexer_compress_epilog_v2", None)):
            raise RuntimeError("Missing indexer_compress_epilog_v2 kernel")
        self._target = packed.view(torch.uint8)

    def convert(self, staging: torch.Tensor, rows: int, slots: torch.Tensor) -> None:
        (quant_base, quant_row_bytes), (scale_base, scale_row_bytes) = self.staging_components()
        quant = (
            staging[quant_base : quant_base + rows * quant_row_bytes].view(torch.int8).view(rows, 1, INDEXER_KEY_DIM)
        )
        scale = staging[scale_base : scale_base + rows * scale_row_bytes].view(torch.float16).view(rows, 1, 1)
        canonical = (
            staging[: rows * INDEXER_KEY_DIM * torch.bfloat16.itemsize].view(torch.bfloat16).view(rows, INDEXER_KEY_DIM)
        )
        canonical.copy_(quant.to(torch.float32).view(rows, INDEXER_KEY_DIM) * scale.to(torch.float32).view(rows, 1))
        torch.ops._C_ascend.indexer_compress_epilog_v2(
            indexer_compress_cache=self._target,
            x=canonical,
            slot_mapping=slots,
            layout=2,
        )

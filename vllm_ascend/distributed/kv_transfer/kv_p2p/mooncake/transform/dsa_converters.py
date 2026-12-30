# SPDX-License-Identifier: Apache-2.0
"""Local DSA conversion kernels. The P worker only resolves source planes."""

import torch

from . import FusedPullTransform, Plane


class BF16ToPackedFP8(FusedPullTransform):
    mode = "dsa_bf16_to_fp8"

    def layouts(self, spec, producer):
        return (Plane(512, torch.bfloat16),), (Plane(608, torch.float8_e4m3fn),)

    def bind_target(self, caches):
        if not callable(getattr(torch.ops.cann_ops_transformer, "kv_compress_epilog", None)):
            from vllm_ascend.attention.dsa_attn_kv_plan import _get_kv_compress_epilog

            _get_kv_compress_epilog()
        (cache,) = caches
        return cache.view(torch.uint8)

    def convert_into(self, x, *, cache, slots, scratch):
        torch.ops.cann_ops_transformer.kv_compress_epilog(
            cache=cache,
            x=x,
            slot_mapping=slots,
            quant_group_size=64,
            quant_mode="fp8_bf16",
            round_scale=True,
            x_scale=1.0,
        )


class IndexerToPackedFP8(FusedPullTransform):
    mode = "dsa_indexer_int8_to_fp8"
    scratch_bytes = 128 * torch.bfloat16.itemsize

    def layouts(self, spec, producer):
        return (
            (Plane(128, torch.int8), Plane(1, torch.float16)),
            (Plane(128, torch.float8_e4m3fn), Plane(1, torch.float32)),
        )

    def bind_target(self, caches):
        if not callable(getattr(torch.ops._C_ascend, "indexer_compress_epilog_v2", None)):
            raise RuntimeError("Missing indexer_compress_epilog_v2 kernel")
        # Layout 2 stores all FP8 keys before the FP32 scale vector in each page.
        key, scale, *aliases = caches
        blocks, rows = key.shape[:2]
        stride = key.stride(0)
        from vllm_ascend.attention.utils import combine_cache_components

        if stride < rows * 132:
            raise ValueError("Indexer key and scale exceed the physical page")
        packed = combine_cache_components(key, scale).view(torch.uint8)
        if aliases:
            (full,) = aliases
            if (
                full.data_ptr() != key.data_ptr()
                or full.element_size() != 1
                or full.shape[:2] != (blocks, rows)
                or full.stride(0) != stride
                or not full[0].is_contiguous()
                or not rows * 132 <= full[0].numel() <= stride
            ):
                raise ValueError("Invalid indexer page alias")
        return packed

    def convert_into(self, quant, scale, *, cache, slots, scratch):
        # Preserve the source FP16 scale through the multiply, then round once.
        canonical = scratch.view(torch.bfloat16).view(-1, 128)
        canonical.copy_(quant.float() * scale.float())
        torch.ops._C_ascend.indexer_compress_epilog_v2(
            indexer_compress_cache=cache,
            x=canonical,
            slot_mapping=slots,
            layout=2,
        )

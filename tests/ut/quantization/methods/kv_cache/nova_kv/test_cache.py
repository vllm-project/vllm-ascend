# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import torch
from vllm.v1.kv_cache_interface import KVQuantMode

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.qwen3_5_vl import AscendQwen3_5ForConditionalGeneration
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec, nova_kv_page_layout
from vllm_ascend.worker.v2.attn_utils import _reshape_packed_attention_cache


class TestNovaKVCache(unittest.TestCase):
    def test_qwen_hybrid_packing(self):
        layers = ["linear_attention"] * 48 + ["full_attention"] * 16
        draft = SimpleNamespace(get_num_kv_heads=lambda _: 2, get_head_size=lambda: 256)
        plan = AscendQwen3_5ForConditionalGeneration.get_packed_hybrid_block_size
        # TP2 GDN stores a BF16 convolution history and an FP32 recurrent state.
        for dtype, step, draft_tokens, budget, expected in (
            ("auto", 512, 0, 8192, None),
            (NOVA_KV_CACHE_DTYPE, 512, 0, 8192, 1536),
            (NOVA_KV_CACHE_DTYPE, 128, 0, 8192, 1536),
            (NOVA_KV_CACHE_DTYPE, 128, 0, 256, 384),
            (NOVA_KV_CACHE_DTYPE, 128, 1, 8192, 1024),
            (NOVA_KV_CACHE_DTYPE, 128, 3, 8192, 1664),
        ):
            with self.subTest(dtype=dtype, step=step, budget=budget, mtp=draft_tokens):
                page = (3 + draft_tokens) * 5120 * 2 + 24 * 128 * 128 * 4
                config = SimpleNamespace(
                    cache_config=SimpleNamespace(cache_dtype=dtype, block_size=step),
                    model_config=SimpleNamespace(),
                    parallel_config=SimpleNamespace(),
                    scheduler_config=SimpleNamespace(
                        disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=budget
                    ),
                    speculative_config=SimpleNamespace(draft_model_config=draft, draft_parallel_config=None)
                    if draft_tokens
                    else None,
                )
                for text in (
                    SimpleNamespace(num_hidden_layers=64, layer_types=layers),
                    SimpleNamespace(num_hidden_layers=64, layer_types=None, full_attention_interval=4),
                    SimpleNamespace(num_hidden_layers=64),
                ):
                    config.model_config.hf_text_config = text
                    self.assertEqual(plan(config, 2 * 132, page, 128), expected)

    def test_reject_incompatible_cache_before_allocation(self):
        for layout, reason in (
            ({"block_size": 192}, "divisible by 128"),
            ({"block_size": 128, "state_content_bytes": 132}, "unpacked"),
            (
                {
                    "block_size": 128,
                    "dtype": torch.uint8,
                    "kv_quant_mode": KVQuantMode.CUSTOM,
                    "state_content_bytes": 134,
                },
                "unpacked",
            ),
            ({"block_size": 128, "num_head_slots": 1}, "one slot per KV head"),
            ({"block_size": 128, "tokens_per_state": 2}, "one state per token"),
        ):
            with self.subTest(layout=layout), self.assertRaisesRegex(ValueError, reason):
                dense = FullAttentionSpec(num_kv_heads=2, head_size=256, **({"dtype": torch.bfloat16} | layout))
                NovaKVGQACacheSpec.from_spec(dense)

    def test_interleaved_page_cannot_straddle_a_block_or_split_a_scale(self):
        spec = NovaKVGQACacheSpec.from_spec(
            FullAttentionSpec(block_size=256, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
        )
        stride = spec.page_size_bytes * 2
        backing = torch.empty(stride * 3, dtype=torch.int8)
        for offset in (1, spec.page_size_bytes + 2):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "placement"):
                nova_kv_page_layout(spec, backing, offset, stride, 3, 128)

    def test_kernel_blocks_preserve_plane_offsets_and_padding(self):
        page = 128 * 2 * 132 + 64
        spec = NovaKVGQACacheSpec(
            block_size=6144,
            num_kv_heads=2,
            head_size=256,
            dtype=torch.uint8,
            state_content_bytes=132,
            page_size_padded=48 * page,
        )
        storage = torch.full((48 * page + 64,), 251, dtype=torch.uint8)
        key, value, scales = _reshape_packed_attention_cache(storage[32:-32], spec, 128)
        self.assertEqual(key.shape, (48, 2, 64, 128))
        self.assertEqual(key.shape, value.shape)
        self.assertEqual(scales.shape, (48, 2, 2, 128))
        for plane in (key, value, scales):
            self.assertEqual(plane.stride(0) * plane.element_size(), page)
        self.assertEqual(value.data_ptr() - key.data_ptr(), 2 * 64 * 128)
        self.assertEqual(scales.data_ptr() - key.data_ptr(), 4 * 64 * 128)
        for plane in (key, value, scales):
            plane.zero_()
        self.assertTrue((storage[32:-32].view(48, page)[:, -64:] == 251).all())
        self.assertTrue((storage[:32] == 251).all() and (storage[-32:] == 251).all())
        with self.assertRaises(ValueError):
            spec.get_packed_cache_layout(640)

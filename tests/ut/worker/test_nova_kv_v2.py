# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 must allocate the format selected by each attention layer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, KVQuantMode, MambaSpec

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import legacy_manager_config
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec
from vllm_ascend.worker.v2 import attn_utils


def _layer(config, dtype):
    return SimpleNamespace(
        is_draft_layer=False,
        kv_cache_dtype=dtype,
        get_kv_cache_config=lambda _: config,
        get_attn_backend=lambda: AscendAttentionBackend,
    )


class TestNovaKVAllocation(unittest.TestCase):
    def test_hybrid_page_budget_and_reuse(self):
        for heads in (1, 2, 4):
            with self.subTest(heads=heads):
                spec = AttentionSpec(
                    block_size=256,
                    num_kv_heads=heads,
                    head_size=256,
                    dtype=torch.uint8,
                    kv_quant_mode=KVQuantMode.CUSTOM,
                )
                state = MambaSpec(block_size=256, shapes=((65536,),), dtypes=(torch.float32,))
                layers = {
                    "attention": _layer(FullAttentionManager.layer_config(spec), NOVA_KV_CACHE_DTYPE),
                    "recurrent": _layer(KVCacheLayerConfig(legacy_manager_config(state), state), "auto"),
                }
                with patch.object(attn_utils, "get_layers_from_vllm_config", return_value=layers):
                    configs = attn_utils.get_kv_cache_layer_configs(SimpleNamespace())

                packed = configs["attention"].spec
                self.assertIsInstance(packed, NovaKVGQACacheSpec)
                self.assertEqual(packed.page_size_bytes, 256 * heads * 134)
                self.assertEqual(configs["recurrent"].spec, state)
                raw = torch.zeros(2 * packed.page_size_bytes, dtype=torch.uint8)
                key, value, scales = attn_utils._reshape_packed_attention_cache(raw, packed, 128)
                self.assertEqual(key.nbytes + value.nbytes + scales.nbytes, raw.nbytes)
                # Recycle the second manager page without touching the cached prefix.
                for plane in (key, value, scales):
                    plane[:2].fill_(1)
                prefix = raw[: packed.page_size_bytes].clone()
                for plane in (key, value, scales):
                    plane[2:].fill_(2)
                self.assertTrue(torch.equal(prefix, raw[: packed.page_size_bytes]))

    def test_incompatible_spec_is_not_silently_kept(self):
        class UnsupportedLayout(AttentionSpec):
            pass

        spec = UnsupportedLayout(block_size=128, num_kv_heads=1, head_size=256, dtype=torch.uint8)
        layer = _layer(FullAttentionManager.layer_config(spec), NOVA_KV_CACHE_DTYPE)
        with (
            patch.object(attn_utils, "get_layers_from_vllm_config", return_value={"bad": layer}),
            self.assertRaisesRegex(ValueError, "full attention for bad"),
        ):
            attn_utils.get_kv_cache_layer_configs(SimpleNamespace())

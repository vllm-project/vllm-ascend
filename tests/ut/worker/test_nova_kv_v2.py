# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 must allocate the format selected by each attention layer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVQuantMode,
    MambaSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_nova_kv import AscendNovaKVBackend
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, legacy_manager_config
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec
from vllm_ascend.worker.v2 import attn_utils


def _layer(config, dtype, *, draft=False):
    backend = AscendNovaKVBackend if dtype == NOVA_KV_CACHE_DTYPE else AscendAttentionBackend
    return SimpleNamespace(
        is_draft_layer=draft,
        kv_cache_dtype=dtype,
        get_kv_cache_config=lambda _: config,
        get_attn_backend=lambda: backend,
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
                dense = AttentionSpec(block_size=256, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
                state = MambaSpec(block_size=256, shapes=((131072,),), dtypes=(torch.float32,))
                layers = {
                    "attention": _layer(FullAttentionManager.layer_config(spec), NOVA_KV_CACHE_DTYPE),
                    "draft": _layer(FullAttentionManager.layer_config(dense), "bfloat16", draft=True),
                    "recurrent": _layer(KVCacheLayerConfig(legacy_manager_config(state), state), "auto"),
                }
                with patch.object(attn_utils, "get_layers_from_vllm_config", return_value=layers):
                    configs = attn_utils.get_kv_cache_layer_configs(SimpleNamespace())

                packed = configs["attention"].spec
                self.assertIsInstance(packed, NovaKVGQACacheSpec)
                self.assertEqual(packed.page_size_bytes, 256 * heads * 134)
                self.assertFalse(configs["attention"].is_draft)
                self.assertTrue(configs["draft"].is_draft)
                self.assertIs(type(configs["draft"].spec), FullAttentionSpec)
                self.assertEqual(configs["draft"].spec.dtype, torch.bfloat16)
                self.assertEqual(configs["draft"].spec.page_size_padded, state.page_size_bytes)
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

    def test_unified_budget_excludes_nova_backend(self):
        layout = SimpleNamespace(is_layer_compact=True, is_block_compact=True)
        config = SimpleNamespace(cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout))
        backend = SimpleNamespace(supports_unified_kv_cache=True)
        layer = SimpleNamespace(get_attn_backend=lambda: backend)
        dense = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
        dense_group = KVCacheGroupSpec(layer_names=["dense"], kv_cache_spec=dense)
        packed_group = KVCacheGroupSpec(layer_names=["packed"], kv_cache_spec=NovaKVGQACacheSpec.from_spec(dense))
        layers = {"dense": layer, "packed": SimpleNamespace(get_attn_backend=lambda: AscendNovaKVBackend)}
        self.assertTrue(attn_utils.can_use_unified_kv_cache(config, [dense_group], attn_layers=layers))
        self.assertFalse(attn_utils.can_use_unified_kv_cache(config, [dense_group, packed_group], attn_layers=layers))

    def test_model_unified_allocator_respects_packed_layout(self):
        model = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text"))
        config = SimpleNamespace(model_config=model, additional_config={})
        dense = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
        for spec, backend, allowed in (
            (dense, AscendAttentionBackend, True),
            (NovaKVGQACacheSpec.from_spec(dense), AscendNovaKVBackend, False),
        ):
            with self.subTest(spec=type(spec).__name__):
                group = KVCacheGroup(
                    {"gqa": spec}, FullAttentionManager.config(), spec.block_size, dcp_sharded=spec.dcp_sharded
                )
                cache = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[group])
                groups = [AttentionGroup(backend, ["gqa"], spec, 0)]
                unified = attn_utils._can_use_unified_kv_cache(config, cache, KVCacheLayout.LBNHC, groups)
                self.assertEqual(unified, allowed)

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

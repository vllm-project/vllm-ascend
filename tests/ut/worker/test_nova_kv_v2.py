# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 must allocate the format selected by each attention layer."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups, get_kv_cache_groups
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
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, legacy_manager_config
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils


def _layer(config, dtype, *, draft=False):
    backend = AscendNovaKVBackend if dtype == NOVA_KV_CACHE_DTYPE else AscendAttentionBackend
    if isinstance(config.spec, MambaSpec):
        backend = AscendGDNAttentionBackend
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
                probe = AscendNovaKVBackend.customize_spec(spec.copy_with_new_block_size(1))
                self.assertEqual(probe.page_size_bytes * spec.block_size, packed.page_size_bytes)
                self.assertEqual(AscendNovaKVBackend.customize_spec(probe), probe)
                self.assertIs(AscendNovaKVBackend.customize_spec(dense), dense)
                self.assertEqual(packed.page_size_bytes, 256 * heads * 132)
                self.assertFalse(configs["attention"].is_draft)
                self.assertTrue(configs["draft"].is_draft)
                self.assertIs(type(configs["draft"].spec), FullAttentionSpec)
                self.assertEqual(configs["draft"].spec.dtype, torch.bfloat16)
                self.assertEqual(configs["draft"].spec.page_size_bytes, dense.real_page_size_bytes)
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

    def test_interleaved_pages_and_recurrent_block_reuse(self):
        # The TP2 MTP1 block needs 32 KiB of slack to fit four GDN states.
        # MTP3 already fits six. In both cases the draft remains dense.
        for draft, block, groups_expected, padding in ((0, 1664, 13, 0), (1, 1024, 13, 32768), (3, 1664, 9, 0)):
            with self.subTest(draft=draft):
                pages = block // 128
                dense = AttentionSpec(block_size=block, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
                target = AttentionSpec(
                    block_size=block, num_kv_heads=2, head_size=256, dtype=torch.uint8, kv_quant_mode=KVQuantMode.CUSTOM
                )
                state = MambaSpec(
                    block_size=block,
                    shapes=((4 if draft == 1 else 6, 5120), (24, 128, 128)),
                    dtypes=(torch.bfloat16, torch.float32),
                    page_size_padded=None if draft == 1 else 1703936,
                )
                layers = {
                    f"gqa{i}": _layer(FullAttentionManager.layer_config(target), NOVA_KV_CACHE_DTYPE) for i in range(16)
                }
                if draft:
                    layers["mtp"] = _layer(FullAttentionManager.layer_config(dense), "bfloat16", draft=True)
                recurrent = KVCacheLayerConfig(legacy_manager_config(state), state)
                layers.update({f"gdn{i}": _layer(recurrent, "auto") for i in range(48)})
                layout = AscendNovaKVBackend.supported_kv_cache_layouts()[0]
                config = SimpleNamespace(
                    cache_config=SimpleNamespace(
                        get_resolved_kv_cache_layout=lambda layout=layout: layout, prefix_cache_retention_interval=None
                    ),
                    additional_config={},
                    model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text")),
                    scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
                    attention_config=SimpleNamespace(hisparse_config=None),
                )
                with patch.object(attn_utils, "get_layers_from_vllm_config", return_value=layers):
                    configs = attn_utils.get_kv_cache_layer_configs(config)
                groups = get_kv_cache_groups(config, configs)
                self.assertEqual(len(groups), groups_expected)
                cache = get_kv_cache_config_from_groups(config, groups, num_blocks=3)
                if draft:
                    self.assertEqual(configs["mtp"].spec.page_size_bytes, block * 2048)
                stride = block * (16 * 2 * 132 + 2048 * bool(draft)) + padding
                self.assertEqual({d.size for d in cache.kv_cache_tensors}, {3 * stride})
                sizes = [group.block_size for group in groups]
                attn_groups = attn_utils._get_cache_attention_groups(cache, layers, {}, sizes)
                self.assertTrue(attn_utils._can_use_unified_kv_cache(config, cache, layout, attn_groups))
                raw = torch.zeros(3 * stride, dtype=torch.int8)
                with patch.object(attn_utils, "_allocate_int8_cache_tensor", return_value=raw) as allocate:
                    views = attn_utils.unified_allocate_kv_cache(
                        cache, raw.device, layout, sizes, attn_groups=attn_groups, shared_layers={}
                    )
                allocate.assert_called_once_with(raw.numel(), attn_utils.KV_CACHE_BUFFER_ALIGNMENT, raw.device)
                if not vllm_version_is("0.35.0"):
                    # Each manager block has one shared segment. A layer's bytes
                    # are interleaved once per kernel page, including the BF16 draft.
                    self.assertEqual(len(views.memory.segments), 1)
                    self.assertEqual(views.memory.segments[0].length, stride)
                    for name in groups[0].layer_names:
                        spans = views.memory.layer_spans[name]
                        first = views[name][0]
                        self.assertEqual(len(spans), pages)
                        self.assertEqual(sum(s.length for s in spans), configs[name].spec.page_size_bytes)
                        for page, span in enumerate(spans):
                            self.assertEqual(span.offset, first[page].data_ptr() - raw.data_ptr())
                            self.assertEqual(span.block_stride, stride)
                            last = views.memory.span_view(span, 3)[2]
                            self.assertEqual(last.data_ptr(), first[2 * pages + page].data_ptr())
                    for group in groups[1:]:
                        for name in group.layer_names:
                            self.assertEqual(len(views.memory.layer_spans[name]), 1)
                # The first and last blocks carry attention. The middle ID
                # belongs to a recurrent group, then gets recycled for attention.
                for i, name in enumerate(groups[0].layer_names, 1):
                    for j, plane in enumerate(views[name]):
                        self.assertEqual(plane.stride(0) * plane.element_size(), stride // pages)
                        plane[:pages].fill_(3 * i + j)
                        plane[-pages:].fill_(3 * i + j + 1)
                self.assertFalse(raw[stride : 2 * stride].any())
                for i, name in enumerate(groups[1].layer_names, 1):
                    for plane in views[name]:
                        plane[1].fill_(i)
                for i, name in enumerate(groups[1].layer_names, 1):
                    for plane in views[name]:
                        self.assertTrue(torch.all(plane[1] == i))
                # Only the page padding should retain the sentinel after reuse.
                middle = raw[stride : 2 * stride]
                middle.fill_(1)
                for i, name in enumerate(groups[0].layer_names, 1):
                    for j, plane in enumerate(views[name]):
                        self.assertTrue(torch.all(plane[:pages] == 3 * i + j))
                        self.assertTrue(torch.all(plane[-pages:] == 3 * i + j + 1))
                        plane[pages : 2 * pages].zero_()
                self.assertEqual(torch.count_nonzero(middle), padding)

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
                if backend is AscendNovaKVBackend:
                    with patch.object(attn_utils, "get_kvpp_allocation_plan", return_value=object()):
                        self.assertFalse(
                            attn_utils._can_use_unified_kv_cache(config, cache, KVCacheLayout.BLNHC, groups)
                        )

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

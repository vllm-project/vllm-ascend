# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.attention_nova_kv import NovaKVAttentionBackend, NovaKVAttentionImpl, NovaKVMetadataBuilder
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE


def test_selector_uses_effective_layer_dtype(monkeypatch):
    selector = SimpleNamespace(kv_cache_dtype=NOVA_KV_CACHE_DTYPE, use_mla=False, use_sparse=False, use_pcp=False)
    monkeypatch.delitem(sys.modules, "vllm_ascend.ops.tilelang.nova_kv_decode", raising=False)
    selected = NPUPlatform.get_attn_backend_cls(None, selector)
    assert selected == "vllm_ascend.attention.attention_nova_kv.NovaKVAttentionBackend"
    assert "vllm_ascend.ops.tilelang.nova_kv_decode" not in sys.modules
    with pytest.raises(ValueError, match="explicitly selected"):
        NPUPlatform.get_attn_backend_cls("FLASH_ATTN", selector)
    selector.use_mla = True
    with pytest.raises(ValueError, match="dense decoder"):
        NPUPlatform.get_attn_backend_cls(None, selector)
    selector.use_mla = False
    selector.kv_cache_dtype = "bfloat16"
    monkeypatch.setattr(
        NPUPlatform, "_select_attn_backend_cls", lambda cfg: "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
    )
    assert NPUPlatform.get_attn_backend_cls(None, selector).endswith(".AscendAttentionBackend")


def test_cache_type_validation():
    impl = object.__new__(NovaKVAttentionImpl)
    impl._init_kv_cache_dtype(NOVA_KV_CACHE_DTYPE, None)
    assert impl.kv_cache_dtype == torch.uint8
    assert not impl.enable_c8_quant
    with pytest.raises(ValueError, match="soft capping"):
        impl._init_kv_cache_dtype(NOVA_KV_CACHE_DTYPE, 1.0)
    with pytest.raises(ValueError, match="equal"):
        NovaKVAttentionBackend.customize_spec(
            AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, head_size_v=128, dtype=torch.uint8)
        )


def test_mtp_capture_requires_uniform_batches():
    config = SimpleNamespace(speculative_config=None)
    assert NovaKVMetadataBuilder.get_cudagraph_support(config, None) == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    config.speculative_config = SimpleNamespace(method="mtp")
    assert NovaKVMetadataBuilder.get_cudagraph_support(config, None) == AttentionCGSupport.UNIFORM_BATCH


def test_packed_spec_preserves_allocator_padding():
    dense = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16, page_size_padded=262144)
    result = NovaKVAttentionBackend.customize_spec(dense)
    assert result.dtype == torch.uint8
    assert result.state_content_bytes == 134
    assert result.page_size_padded == 262144
    assert result.real_page_size_bytes == 128 * 2 * 134
    assert NovaKVAttentionBackend.customize_spec(result) == result

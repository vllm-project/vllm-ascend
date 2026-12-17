# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec as AttentionSpec
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec


def test_selector_uses_effective_layer_dtype(monkeypatch):
    selector = SimpleNamespace(kv_cache_dtype=NOVA_KV_CACHE_DTYPE, use_mla=False, use_sparse=False, use_pcp=False)
    monkeypatch.delitem(sys.modules, "vllm_ascend.ops.tilelang.nova_kv_decode", raising=False)
    selected = NPUPlatform.get_attn_backend_cls(None, selector)
    assert selected == "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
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
    with pytest.raises(ValueError, match="D256"):
        NovaKVGQACacheSpec.from_spec(
            AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, head_size_v=128, dtype=torch.uint8)
        )


def test_mtp_capture_requires_uniform_batches():
    config = SimpleNamespace(speculative_config=None)
    base = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    spec = NovaKVGQACacheSpec.from_spec(base)
    assert AscendAttentionMetadataBuilder.get_cudagraph_support(config, base) == AttentionCGSupport.ALWAYS
    assert (
        AscendAttentionMetadataBuilder.get_cudagraph_support(config, spec)
        == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    config.speculative_config = SimpleNamespace(method="mtp")
    assert AscendAttentionMetadataBuilder.get_cudagraph_support(config, spec) == AttentionCGSupport.UNIFORM_BATCH


def test_packed_spec_preserves_allocator_padding():
    dense = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16, page_size_padded=262144)
    result = NovaKVGQACacheSpec.from_spec(dense)
    assert result.dtype == torch.uint8
    assert result.state_content_bytes == 134
    assert result.page_size_padded == 262144
    assert result.real_page_size_bytes == 128 * 2 * 134
    assert isinstance(result.copy_with_new_block_size(128), NovaKVGQACacheSpec)

# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.nova_kv import NovaAttentionBackend, NovaMetadataBuilder
from vllm_ascend.patch.worker import patch_nova_kv as patch


def make_config(options=None):
    return SimpleNamespace(
        additional_config={} if options is None else {"nova_kv": options},
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text"), max_model_len=91024),
        use_v2_model_runner=True,
        scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=4, max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name="NONE")),
        cache_config=SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto"),
        speculative_config=None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
    )


def test_disabled_constructor_keeps_original_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(patch, "get_current_vllm_config", lambda: make_config())
    monkeypatch.setattr(patch, "_ORIGINAL_INIT", lambda *args, **kwargs: calls.append((args, kwargs)))
    layer = SimpleNamespace()
    patch.nova_init(layer, 4, 256, 0.0625, prefix="model.layers.0.self_attn.attn")
    assert calls == [((layer, 4, 256, 0.0625), {"prefix": "model.layers.0.self_attn.attn"})]


@pytest.mark.parametrize(
    "v2,batch,length,tokens",
    [(False, 4, 91024, 8192), (True, 33, 91024, 8192), (True, 4, 262145, 8192), (True, 4, 91024, 8193)],
)
def test_unsupported_configuration(monkeypatch, v2, batch, length, tokens):
    config = make_config({"artifact_path": "/artifacts"})
    config.use_v2_model_runner = v2
    config.scheduler_config.max_num_seqs = batch
    config.scheduler_config.max_num_batched_tokens = tokens
    config.model_config.max_model_len = length
    monkeypatch.setattr(patch, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(patch, "is_draft_config_context", lambda: False)
    monkeypatch.setattr(patch, "enable_sp", lambda config: False)
    with pytest.raises(ValueError, match="NOVA-KV"):
        patch.nova_init(SimpleNamespace(), 4, 256, 0.0625)


def test_capture_requires_unique_shard_writers():
    config = make_config()
    config.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError, match="single data-parallel"):
        patch._validate(config, patch.NovaKVConfig(capture_path="/capture"))


def test_mtp_capture_requires_uniform_batches():
    config = make_config()
    assert NovaMetadataBuilder.get_cudagraph_support(config, None) == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    config.speculative_config = SimpleNamespace(method="mtp")
    assert NovaMetadataBuilder.get_cudagraph_support(config, None) == AttentionCGSupport.UNIFORM_BATCH


def test_nova_backend_selected_before_initialization(monkeypatch):
    config = make_config({"artifact_path": "/artifacts"})
    config.use_v2_model_runner = True
    config.scheduler_config.max_num_seqs = 4
    config.model_config.max_model_len = 91024
    monkeypatch.setattr(patch, "is_draft_config_context", lambda: False)
    backend = type("NovaBackend", (NovaAttentionBackend,), {})
    monkeypatch.setattr("vllm_ascend.attention.nova_kv.NovaAttentionBackend", backend)
    monkeypatch.setattr(patch, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(patch, "enable_sp", lambda config: False)
    observed = []
    monkeypatch.setattr(patch, "_ORIGINAL_INIT", lambda *args, **kwargs: observed.append(kwargs["attn_backend"]))
    layer = SimpleNamespace()
    patch.nova_init(layer, 4, 256, 0.0625)
    assert observed == [backend]
    assert layer.align_kv_cache_with_mamba is False
    assert "vllm_ascend.ops.triton.nova_direct_decode" not in sys.modules


def test_packed_spec_preserves_allocator_padding():
    dense = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16, page_size_padded=262144)
    result = NovaAttentionBackend.customize_spec(dense)
    assert result.dtype == torch.uint8
    assert result.state_content_bytes == 134
    assert result.page_size_padded == 262144
    assert result.real_page_size_bytes == 128 * 2 * 134
    assert NovaAttentionBackend.customize_spec(result) == result

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.config import CacheConfig

from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention
from vllm_ascend.models.glm5next.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
from vllm_ascend.ops import kda as kda_ops


def make_layer_and_config(ssm_dtype, conv_dtype="auto"):
    cache_config = CacheConfig(
        mamba_cache_dtype=conv_dtype,
        mamba_ssm_cache_dtype=ssm_dtype,
        mamba_block_size=512,
        enable_prefix_caching=True,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(model_type="glm5_next")),
        cache_config=cache_config,
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        num_speculative_tokens=5,
        num_spec_tokens_for_verification=5,
    )
    layer = Glm5NextLinearAttention.__new__(Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.use_recoverssm = False
    layer.model_config, layer.cache_config = config.model_config, cache_config
    layer.tp_size, layer.num_heads, layer.head_dim, layer.conv_size, layer.num_spec = 1, 64, 128, 4, 5
    config.compilation_config = SimpleNamespace(static_forward_context={"layer": layer})
    return layer, config


@pytest.mark.parametrize(
    ("ssm_dtype", "conv_dtype", "expected_conv", "expected"),
    [
        ("auto", "auto", torch.bfloat16, torch.float32),
        ("float32", "auto", torch.bfloat16, torch.float32),
        ("bfloat16", "auto", torch.bfloat16, torch.bfloat16),
        ("bfloat16", "float32", torch.float32, torch.bfloat16),
    ],
)
def test_kda_state_dtype_matches_model_and_cache_spec(ssm_dtype, conv_dtype, expected_conv, expected):
    layer, config = make_layer_and_config(ssm_dtype, conv_dtype)
    want = (expected_conv, expected)
    assert layer.get_state_dtype() == want
    assert Glm5NextForCausalLM.get_mamba_state_dtype_from_config(config) == want
    assert Glm5NextForConditionalGeneration.get_mamba_state_dtype_from_config(config) == want
    spec = layer.get_kv_cache_config(config).spec
    assert spec.dtypes == want
    state_bytes = 64 * 128 * 128 * torch.empty((), dtype=expected).element_size()
    conv_bytes = 3 * 64 * 128 * (3 + 5) * torch.empty((), dtype=expected_conv).element_size()
    assert spec.page_size_bytes == state_bytes + conv_bytes


def test_kda_rejects_unsupported_recurrent_state_dtype():
    layer, config = make_layer_and_config("float16")
    with pytest.raises(ValueError, match="KDA recurrent state supports only"):
        layer.get_state_dtype()
    with pytest.raises(ValueError, match="KDA recurrent state supports only"):
        Glm5NextForCausalLM.get_mamba_state_dtype_from_config(config)


@pytest.mark.parametrize(
    "case,heads,batched,scheduled,extra,alignment",
    [
        ("limit", 4, 131072, None, None, 32),
        ("scheduled_limit", 8, 131104, 131072, None, 32),
        ("unsupported_heads", 2, 24576, None, None, None),
        ("too_many_tokens", 4, 131073, None, None, None),
        ("no_prefix_cache", 4, 24576, None, None, None),
        ("missing_op", 4, 24576, None, None, None),
        ("shared_buffers", 4, 24576, None, {"use_layerwise": True, "layerwise_num_shared_buffers": 1}, None),
        ("layerwise", 4, 24576, None, {"use_layerwise": True}, None),
        ("bulk", 4, 24576, None, {"use_layerwise": False}, 32),
    ],
)
def test_kda_checkpoint_alignment(monkeypatch, case, heads, batched, scheduled, extra, alignment):
    layer, config = make_layer_and_config("auto")
    layer.local_num_heads = heads
    config.scheduler_config = SimpleNamespace(max_num_batched_tokens=batched, max_num_scheduled_tokens=scheduled)
    config.kv_transfer_config = None
    if extra is not None:
        config.kv_transfer_config = SimpleNamespace(
            kv_connector="AscendStoreConnector", kv_role="kv_producer", kv_connector_extra_config=extra
        )
    layer.cache_config.enable_prefix_caching = case != "no_prefix_cache"
    monkeypatch.setattr(kda_ops, "load_flashinfer_kda", lambda: None if case == "missing_op" else object())
    layer._init_kda_checkpoints(config)
    assert layer.get_cache_checkpoint_alignment() == alignment
    assert layer._ascend_internal_checkpoint_enabled is (alignment is not None)
    assert hasattr(layer, "_checkpoint_exporter") is (alignment is not None)

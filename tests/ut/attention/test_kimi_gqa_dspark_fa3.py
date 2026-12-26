# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.selector import AttentionSelectorConfig

from vllm_ascend.attention import backend_selector
from vllm_ascend.attention.backend_selector import _select_attn_backend_cls
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.patch.platform.patch_kimi_k31_config import KimiK31Config


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"head_size": 128}, True),
        ({"model_type": "kimi-k31"}, True),
        ({"supports_device_lengths": False}, False),
        ({"device": AscendDeviceType.A2}, False),
        ({"device": AscendDeviceType.A5}, False),
        ({"model_tag": "backbone"}, False),
        ({"has_config": False}, False),
        ({"has_spec": False}, False),
        ({"has_wheel": False}, False),
        ({"use_mla": True}, False),
        ({"kv_cache_dtype": "int8"}, False),
        ({"use_dcp": True}, False),
    ],
)
def test_kimi_gqa_dspark_fa3_routing(monkeypatch, overrides, expected):
    options = {
        "device": AscendDeviceType.A3,
        "has_wheel": True,
        "model_tag": "dspark_head",
        "has_config": True,
        "has_spec": True,
        "model_type": KimiK31Config.model_type,
        "supports_device_lengths": KimiK31Config.supports_dspark_device_length_flash_attn,
        "head_size": 64,
        "dtype": torch.bfloat16,
        "kv_cache_dtype": "bfloat16",
        "use_mla": False,
        "use_dcp": False,
    } | overrides

    target = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"],
            model_type=options["model_type"],
            supports_dspark_device_length_flash_attn=options["supports_device_lengths"],
        ),
    )
    config = SimpleNamespace(
        model_config=target,
        speculative_config=SimpleNamespace(
            method="dspark",
            target_model_config=target,
            draft_model_config=SimpleNamespace(architectures=["OtherGQADraftModel"]),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(cache_dtype="int8"),
        quant_config=SimpleNamespace(enable_c8_quant=True),
    )
    if options["kv_cache_dtype"] == "int8":
        config.cache_config.cache_dtype = "auto"
        monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: config)
    profile = get_hardware_profile(options["device"])
    if not options["has_spec"]:
        config.speculative_config = None
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none", lambda: config if options["has_config"] else None
    )
    monkeypatch.setattr("vllm.compilation.backends.model_tag", options["model_tag"])
    monkeypatch.setattr(backend_selector, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: options["device"])
    monkeypatch.setattr(
        backend_selector, "util", SimpleNamespace(find_spec=lambda _: object() if options["has_wheel"] else None)
    )
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(backend_selector, "_validate_flash_attn_backend", lambda *_: False)

    selector = AttentionSelectorConfig(
        head_size=options["head_size"],
        dtype=options["dtype"],
        kv_cache_dtype=options["kv_cache_dtype"],
        block_size=128,
        has_sliding_window=True,
        use_mla=options["use_mla"],
        use_dcp=options["use_dcp"],
    )
    backend = _select_attn_backend_cls(selector)
    assert ("flash_attention_v3" in backend) is expected

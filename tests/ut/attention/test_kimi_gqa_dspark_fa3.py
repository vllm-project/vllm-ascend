# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.selector import AttentionSelectorConfig

from vllm_ascend import platform
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.patch.platform.patch_kimi_k31_config import KimiK31Config


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"head_size": 128, "dtype": torch.float16, "kv_cache_dtype": "float16", "wheel_version": "0.6.0.post2"}, True),
        ({"device": AscendDeviceType.A2}, False),
        ({"wheel_version": "0.5.1.post1"}, False),
        ({"wheel_version": "custom-build"}, False),
        ({"model_tag": "backbone"}, False),
        ({"supports_device_lengths": False}, False),
        ({"use_mla": True}, False),
        ({"kv_cache_dtype": "int8"}, False),
        ({"dtype": torch.float16, "kv_cache_dtype": "auto"}, False),
        ({"head_size": 320}, False),
        ({"pcp": 2}, False),
        ({"dcp": 2}, False),
    ],
)
def test_kimi_gqa_dspark_fa3_routing(monkeypatch, overrides, expected):
    options = {
        "device": AscendDeviceType.A3,
        "wheel_version": "0.6.0",
        "model_tag": "dspark_head",
        "supports_device_lengths": KimiK31Config.supports_dspark_device_length_flash_attn,
        "head_size": 64,
        "dtype": torch.bfloat16,
        "kv_cache_dtype": "bfloat16",
        "use_mla": False,
        "pcp": 1,
        "dcp": 1,
    } | overrides

    target = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"],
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
            prefill_context_parallel_size=options["pcp"],
            decode_context_parallel_size=options["dcp"],
        ),
        cache_config=SimpleNamespace(cache_dtype="int8"),
        quant_config=SimpleNamespace(enable_c8_quant=True),
    )
    profile = get_hardware_profile(options["device"])
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr("vllm.compilation.backends.model_tag", options["model_tag"])
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(platform, "version", lambda _: options["wheel_version"])
    monkeypatch.setattr(platform, "util", SimpleNamespace(find_spec=lambda _: object()))
    monkeypatch.setattr(platform, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(platform, "_validate_flash_attn_backend", lambda *_: False)

    selector = AttentionSelectorConfig(
        head_size=options["head_size"],
        dtype=options["dtype"],
        kv_cache_dtype=options["kv_cache_dtype"],
        block_size=128,
        has_sliding_window=True,
        use_mla=options["use_mla"],
    )
    backend = platform.NPUPlatform._select_attn_backend_cls(selector)
    assert ("flash_attention_v3" in backend) is expected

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
    profile = get_hardware_profile(options["device"])
    if not options["has_spec"]:
        config.speculative_config = None
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none", lambda: config if options["has_config"] else None
    )
    monkeypatch.setattr("vllm.compilation.backends.model_tag", options["model_tag"])
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: options["device"])
    monkeypatch.setattr(
        platform, "util", SimpleNamespace(find_spec=lambda _: object() if options["has_wheel"] else None)
    )
    monkeypatch.setattr(platform, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(platform, "_validate_flash_attn_backend", lambda *_: False)

    selector = AttentionSelectorConfig(
        head_size=options["head_size"],
        dtype=options["dtype"],
        kv_cache_dtype=options["kv_cache_dtype"],
        block_size=128,
        has_sliding_window=True,
        use_mla=options["use_mla"],
        use_dcp=options["use_dcp"],
    )
    backend = platform.NPUPlatform._select_attn_backend_cls(selector)
    assert ("flash_attention_v3" in backend) is expected


@pytest.mark.parametrize("hnd,use_fa3", [(False, True), (True, True), (False, False)])
def test_sliding_draft_kv_layout_follows_selected_backend(monkeypatch, hnd, use_fa3):
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
    from vllm_ascend.worker.v2 import attn_utils

    layer_name = "model.layers.0.attn"
    spec = attn_utils.SlidingWindowSpec(
        block_size=128, num_kv_heads=2, head_size=64, dtype=torch.bfloat16, sliding_window=256, is_draft=True
    )
    num_blocks = 3
    item_shape = (2, 128, 64) if hnd else (128, 2, 64)
    raw = torch.zeros((2, num_blocks, *item_shape), dtype=spec.dtype)
    backend_name = (
        ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")
        if use_fa3
        else ("vllm_ascend.attention.attention_v1", "AscendAttentionBackend")
    )
    backend = SimpleNamespace(
        full_cls_name=lambda: backend_name,
        uses_contiguous_cache_components=True,
        get_kv_cache_shape=lambda *_: raw.shape,
    )
    spec = attn_utils._set_sliding_draft_cache_layout(spec, SimpleNamespace(get_attn_backend=lambda: backend))
    assert isinstance(spec, attn_utils.AscendContiguousSlidingWindowSpec) is use_fa3
    grouped_spec = attn_utils.UniformTypeKVCacheSpecs.from_specs({layer_name: spec})
    assert grouped_spec is not None
    cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=grouped_spec)],
    )
    group = attn_utils.AttentionGroup(
        backend=backend, layer_names=[layer_name], kv_cache_spec=spec, kv_cache_group_id=0
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", SimpleNamespace)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: False)

    key, value = attn_utils._reshape_kv_cache_v2(
        attn_groups=[group],
        kv_cache_raw_tensors={layer_name: raw.view(torch.int8).flatten()},
        cache_dtype="auto",
        kernel_block_sizes=[spec.block_size],
        shared_kv_cache_layers={},
        kv_cache_config=cache_config,
    )[layer_name]
    assert key.is_contiguous() is use_fa3
    assert value.is_contiguous() is use_fa3
    planes = raw if use_fa3 else raw.view(num_blocks, 2, *item_shape).transpose(0, 1)
    assert key.data_ptr() == planes[0].data_ptr()
    assert value.data_ptr() == planes[1].data_ptr()
    key[1].fill_(7)
    value[2].fill_(-9)
    assert torch.all(planes[0, 1] == 7) and torch.all(planes[1, 2] == -9)
    assert torch.count_nonzero(planes[1, :2]) == 0

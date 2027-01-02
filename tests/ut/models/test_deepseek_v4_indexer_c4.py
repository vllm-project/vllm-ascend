# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""HiFloat4 indexer cache selection and its packed, padded cache spec."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.models.deepseek_v4.indexer import (
    AscendDeepseekV4IndexerCache,
    get_indexer_kv_format,
)

_INDEXER_MODULE = "vllm_ascend.models.deepseek_v4.indexer"
_A5_INDEXER_CAPABILITIES = (HardwareCapability.DSV4_COMPRESSED_CACHE,)


def _profile(supports_compressed_cache: bool) -> SimpleNamespace:
    return SimpleNamespace(
        supports=lambda capability: supports_compressed_cache and capability in _A5_INDEXER_CAPABILITIES
    )


def _vllm_config(indexer_kv_dtype: str) -> SimpleNamespace:
    attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
    attention_config.resolve_indexer_kv_dtype = lambda default: (
        default if attention_config.indexer_kv_dtype == "auto" else attention_config.indexer_kv_dtype
    )
    return SimpleNamespace(attention_config=attention_config, model_config=SimpleNamespace(dtype=torch.bfloat16))


def test_hif4_is_selectable_only_with_the_compressed_cache_platform() -> None:
    with patch(f"{_INDEXER_MODULE}.get_current_hardware_profile", return_value=_profile(True)):
        assert get_indexer_kv_format(_vllm_config("hif4")) == "hif4"

    with (
        patch(f"{_INDEXER_MODULE}.get_current_hardware_profile", return_value=_profile(False)),
        pytest.raises(ValueError, match="is not supported by the DeepSeek V4"),
    ):
        get_indexer_kv_format(_vllm_config("hif4"))


@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_hif4_indexer_cache_spec_packs_rows_and_keeps_the_c4_page_bucket(block_size: int) -> None:
    from vllm_ascend.models.layer.attention import layer as layer_module

    a5_profile = SimpleNamespace(supports=lambda capability: capability in _A5_INDEXER_CAPABILITIES)
    cache_config = SimpleNamespace(block_size=block_size, cache_dtype="auto")
    vllm_config = _vllm_config("hif4")
    vllm_config.cache_config = cache_config

    with patch.object(layer_module, "get_current_hardware_profile", return_value=a5_profile):
        a5_block_sizes = layer_module.get_dsv4_block_sizes()
        with (
            patch.object(layer_module, "DSV4_BLOCK_SIZES", a5_block_sizes),
            patch(f"{_INDEXER_MODULE}.get_current_hardware_profile", return_value=a5_profile),
        ):
            cache = AscendDeepseekV4IndexerCache.__new__(AscendDeepseekV4IndexerCache)
            cache.compress_ratio = 4
            cache.cache_config = cache_config
            spec = cache.get_kv_cache_spec(vllm_config)

    assert spec.num_states == block_size
    assert spec.block_size == block_size * 4
    assert spec.tokens_per_state == 4
    assert (spec.head_size, spec.scale_dim, spec.scale_dtype) == (64, 2, torch.float32)
    assert spec.dtype == torch.uint8
    # 64 packed value bytes plus two float32 block scales: 72 bytes per row.
    assert spec.real_page_size_bytes == block_size * 72
    assert spec.unpadded_page_size_bytes == block_size * 72
    # Keep the shared C4 state-page bucket so all mixed KV groups align.
    assert spec.page_size_padded == block_size * 132
    assert spec.page_size_bytes == spec.page_size_padded

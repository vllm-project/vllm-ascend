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
"""The indexer C4 selection on the KV cache side: cache dtype and cache spec."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.models.deepseek_v4.indexer import AscendDeepseekV4IndexerCache, get_indexer_k_dtype

_CURRENT_PROFILE = "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile"

HEAD_DIM = 128
LOGICAL_BLOCK_SIZE = 128
COMPRESS_RATIO = 4


def _vllm_config(indexer_kv_dtype: str = "auto") -> SimpleNamespace:
    attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
    attention_config.resolve_indexer_kv_dtype = lambda default: (
        default if indexer_kv_dtype == "auto" else indexer_kv_dtype
    )
    return SimpleNamespace(
        attention_config=attention_config,
        cache_config=SimpleNamespace(block_size=LOGICAL_BLOCK_SIZE),
    )


def _profile(supports_compressed_cache: bool) -> SimpleNamespace:
    def supports(capability) -> bool:
        return supports_compressed_cache and capability == HardwareCapability.DSV4_COMPRESSED_CACHE

    return SimpleNamespace(supports=supports)


@pytest.mark.parametrize("indexer_kv_dtype", ["hif4", "mxfp4"])
def test_c4_cache_requires_the_compressed_cache_platform(indexer_kv_dtype: str) -> None:
    with (
        patch(_CURRENT_PROFILE, return_value=_profile(False)),
        pytest.raises(ValueError, match="requires the DeepSeek V4 compressed-cache platform"),
    ):
        get_indexer_k_dtype(_vllm_config(indexer_kv_dtype))


def test_c4_cache_spec_packs_values_and_charges_the_scale_plane() -> None:
    cache = SimpleNamespace(
        head_dim=HEAD_DIM,
        compress_ratio=COMPRESS_RATIO,
        dtype=torch.uint8,
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    spec = AscendDeepseekV4IndexerCache.get_kv_cache_spec(cache, _vllm_config("hif4"))

    assert spec.dtype is torch.uint8
    assert spec.head_size == HEAD_DIM // 2
    assert spec.scale_dim == 2
    assert spec.scale_dtype is torch.float32
    assert spec.tokens_per_state == COMPRESS_RATIO
    assert spec.block_size == LOGICAL_BLOCK_SIZE * COMPRESS_RATIO
    row_bytes = HEAD_DIM // 2 + 2 * 4
    num_states = spec.block_size // spec.tokens_per_state
    assert spec.real_page_size_bytes == num_states * row_bytes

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
"""The indexer C4 switch on the KV cache side: cache dtype and cache spec."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device import indexer_c4
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.models.deepseek_v4.indexer import AscendDeepseekV4IndexerCache, get_indexer_k_dtype

_HIF4_ENABLED = "vllm_ascend.device.indexer_c4.hif4_enabled"
_CURRENT_PROFILE = "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile"

HEAD_DIM = 128
LOGICAL_BLOCK_SIZE = 128
COMPRESS_RATIO = 4


def _vllm_config(indexer_kv_dtype: str = "auto") -> SimpleNamespace:
    # No resolve_indexer_kv_dtype: the HiFloat4 branch returns before it is consulted.
    return SimpleNamespace(
        attention_config=SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype),
        cache_config=SimpleNamespace(block_size=LOGICAL_BLOCK_SIZE),
    )


def _profile(supports_compressed_cache: bool) -> SimpleNamespace:
    def supports(capability) -> bool:
        return supports_compressed_cache and capability == HardwareCapability.DSV4_COMPRESSED_CACHE

    return SimpleNamespace(supports=supports)


@pytest.mark.parametrize("indexer_kv_dtype", ["auto", "fp8"])
def test_hifloat4_switch_returns_the_packed_uint8_cache(indexer_kv_dtype: str) -> None:
    with patch(_HIF4_ENABLED, return_value=True), patch(_CURRENT_PROFILE, return_value=_profile(True)):
        assert get_indexer_k_dtype(_vllm_config(indexer_kv_dtype)) is torch.uint8


def test_hifloat4_switch_requires_the_compressed_cache_platform() -> None:
    with (
        patch(_HIF4_ENABLED, return_value=True),
        patch(_CURRENT_PROFILE, return_value=_profile(False)),
        pytest.raises(ValueError, match="enable_indexer_cache_hif4 requires"),
    ):
        get_indexer_k_dtype(_vllm_config())


def test_c4_cache_spec_packs_values_and_charges_the_scale_plane() -> None:
    cache = SimpleNamespace(
        head_dim=HEAD_DIM,
        compress_ratio=COMPRESS_RATIO,
        dtype=torch.uint8,
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    with patch(_HIF4_ENABLED, return_value=True), patch("vllm_ascend.device.indexer_c4.log_spec") as log_spec:
        spec = AscendDeepseekV4IndexerCache.get_kv_cache_spec(cache, _vllm_config())
        # Read the geometry while the switch is on; outside this block MX answers.
        row_bytes = indexer_c4.row_bytes(HEAD_DIM)
        page_size_bytes = spec.page_size_bytes

    assert spec.dtype is torch.uint8
    assert spec.head_size == HEAD_DIM // 2
    assert spec.scale_dim == 2
    assert spec.scale_dtype is torch.float32
    assert spec.tokens_per_state == COMPRESS_RATIO
    assert spec.block_size == LOGICAL_BLOCK_SIZE * COMPRESS_RATIO
    assert row_bytes == HEAD_DIM // 2 + 2 * 4
    num_states = spec.block_size // spec.tokens_per_state
    assert spec.real_page_size_bytes == num_states * row_bytes
    log_spec.assert_called_once_with(HEAD_DIM, spec.block_size, page_size_bytes)

#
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
#

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.platforms import Platform

from vllm_ascend import utils
from vllm_ascend.core import kv_cache_config_builder
from vllm_ascend.platform import NPUPlatform

MOCK_MODEL_CONFIGS = [
    SimpleNamespace(hf_config=SimpleNamespace(), use_mla=True, is_hybrid=False),
    SimpleNamespace(hf_config=None, use_mla=True, is_hybrid=False),
    SimpleNamespace(use_mla=True, is_hybrid=False),
]


@pytest.mark.parametrize("is_release_034", [True, False])
@pytest.mark.parametrize("model_config", MOCK_MODEL_CONFIGS)
def test_kv_cache_config_builder_handles_mock_config_without_model_type(model_config, is_release_034):
    vllm_config = SimpleNamespace(
        model_config=model_config,
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=None,
    )
    builder = object.__new__(kv_cache_config_builder.AscendKVCacheConfigBuilder)
    non_empty_groups = [SimpleNamespace(layer_names=["layer_0"])]
    base_cls = kv_cache_config_builder.AscendKVCacheConfigBuilder.__mro__[1]

    with ExitStack() as stack:
        for attr, val in (
            ("vllm_version_is", is_release_034),
            ("is_step5_kv_cache_spec", False),
            ("get_step5_kv_cache_groups", None),
            ("get_qwen4_exp_kv_cache_groups", None),
            ("is_deepseek_v41_cache", False),
            ("group_and_unify_kv_cache_specs", None),
            ("_get_kimi_k3_dspark_mixed_kv_cache_groups", None),
            ("_get_replicated_draft_pools", None),
            ("_get_native_replicated_draft_pools", None),
            ("is_step5_groups", False),
            ("_get_glm5_next_cache_layout", None),
            ("get_qwen4_exp_pool_bytes_per_block", None),
            ("get_qwen4_exp_kv_cache_config", None),
            ("_is_deepseek_v4_groups", False),
            ("_has_deepseek_v4_layout", False),
        ):
            stack.enter_context(patch.object(kv_cache_config_builder, attr, return_value=val))
        stack.enter_context(patch.object(kv_cache_config_builder, "legacy_group_view", side_effect=lambda g: g))
        stack.enter_context(
            patch.object(kv_cache_config_builder.tq_cache, "uses_turboquant_groups", return_value=False)
        )
        stack.enter_context(
            patch.object(
                kv_cache_config_builder, "_attach_transfer_and_speculation_metadata", side_effect=lambda _, c: c
            )
        )
        base_groups = stack.enter_context(patch.object(base_cls, "get_kv_cache_groups", return_value=["base_group"]))
        base_pool = stack.enter_context(patch.object(base_cls, "_get_pool_bytes_per_block", return_value=64))
        base_cfg = stack.enter_context(
            patch.object(base_cls, "get_kv_cache_config_from_groups", return_value=SimpleNamespace(num_blocks=4))
        )

        assert builder.get_kv_cache_groups(vllm_config, {}, resolve_dcp_interleave=False) == ["base_group"]
        assert builder._get_pool_bytes_per_block(vllm_config, []) == 64
        if is_release_034:
            cfg = kv_cache_config_builder.get_ascend_kv_cache_config_from_groups(vllm_config, non_empty_groups, 1024)
        else:
            cfg = builder.get_kv_cache_config_from_groups(vllm_config, non_empty_groups, 1024)
        assert cfg.num_blocks == 4
        base_groups.assert_called_once()
        base_pool.assert_called_once()
        base_cfg.assert_called_once_with(vllm_config, non_empty_groups, 1024)


@pytest.mark.parametrize("model_config", MOCK_MODEL_CONFIGS)
def test_block_size_planning_hooks_handle_mock_config_without_model_type(model_config):
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(
            block_size=16,
            cache_dtype="auto",
            enable_prefix_caching=True,
            mamba_cache_mode="none",
        ),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=False,
            disable_hybrid_kv_cache_manager=True,
        ),
        speculative_config=None,
        kv_transfer_config=None,
    )
    backend = SimpleNamespace()

    utils.refresh_block_size(vllm_config)
    assert vllm_config.cache_config.block_size == 128

    with (
        patch.object(Platform, "_align_hybrid_block_size") as base_align,
        patch.object(Platform, "update_block_size_for_backend") as base_update,
    ):
        NPUPlatform._align_hybrid_block_size(vllm_config, backend)
        NPUPlatform.update_block_size_for_backend(vllm_config)

    base_align.assert_called_once_with(vllm_config, backend)
    base_update.assert_called_once_with(vllm_config)

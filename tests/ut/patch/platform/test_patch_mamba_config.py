# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from vllm.config import CacheConfig, ParallelConfig
from vllm.model_executor.models.config import (
    HybridAttentionMambaModelConfig,
    MambaModelConfig,
)
from vllm.platforms.interface import Platform

from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim
from vllm_ascend.models.glm5next.model import Glm5NextForCausalLM
from vllm_ascend.models.kimi_k3.kimi_k3 import AscendKimiK3ForConditionalGeneration
from vllm_ascend.patch.platform.patch_mamba_config import (
    _get_sparse_index_kpool,
    _using_kv_store,
)
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import get_mamba_cache_mode


def _model_config(**text_config):
    return SimpleNamespace(
        hf_text_config=SimpleNamespace(**text_config),
        hf_config=SimpleNamespace(),
    )


def test_sparse_index_kpool_detection_is_model_agnostic():
    model_config = _model_config(
        model_type="another_hybrid_model",
        index_topk=2048,
        index_kpool=4,
    )

    assert _get_sparse_index_kpool(model_config) == 4


def test_dense_model_with_index_kpool_field_uses_generic_layout():
    model_config = _model_config(
        model_type="glm5_next",
        index_topk=None,
        index_kpool=4,
    )

    assert _get_sparse_index_kpool(model_config) is None


def test_sparse_indexer_without_kpool_uses_generic_layout():
    model_config = _model_config(index_topk=2048)

    assert _get_sparse_index_kpool(model_config) is None


@pytest.mark.parametrize("index_kpool", [None, 0, 1, "4"])
def test_active_sparse_index_kpool_requires_valid_ratio(index_kpool):
    model_config = _model_config(
        index_topk=2048,
        index_kpool=index_kpool,
    )

    with pytest.raises(ValueError, match="integer greater than 1"):
        _get_sparse_index_kpool(model_config)


def _config(
    *,
    connector=None,
    disable_hybrid=False,
    prefix_caching=False,
    speculative_method=None,
):
    return SimpleNamespace(
        use_flashinfer_replayssm=False,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=disable_hybrid,
        ),
        kv_transfer_config=connector,
        speculative_config=(None if speculative_method is None else SimpleNamespace(method=speculative_method)),
        cache_config=SimpleNamespace(
            block_size=128,
            mamba_page_size_padded=8192,
            enable_prefix_caching=prefix_caching,
            prefix_cache_retention_interval=0,
            mamba_block_size=None,
        ),
        model_config=SimpleNamespace(max_model_len=4096, hf_config=SimpleNamespace(model_type="dummy")),
    )


def _run(config):
    with patch.object(
        MambaModelConfig, "verify_and_update_config", wraps=MambaModelConfig.verify_and_update_config
    ) as upstream:
        HybridAttentionMambaModelConfig.verify_and_update_config(config)
    upstream.assert_called_once_with(config)


def test_hybrid_config_preserves_noncontiguous_page_sizes():
    config = _config()

    _run(config)

    assert config.cache_config.block_size == 128
    assert config.cache_config.mamba_page_size_padded == 8192
    assert config.cache_config.mamba_block_size == 4096


@pytest.mark.parametrize("cache_dtype", ["fp8", "int8", "auto"])
@pytest.mark.parametrize("block_size", [None, 128, 2048])
@pytest.mark.parametrize("use_mla", [True, False])
def test_kpool_page_alignment_preserves_packed_and_regular_geometry(cache_dtype, block_size, use_mla):
    config = _config(prefix_caching=True)
    config.cache_config.cache_dtype = cache_dtype
    config.cache_config.block_size = block_size
    config.cache_config.mamba_page_size_padded = None
    config.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    config.model_config = SimpleNamespace(
        architecture="DummyHybridModel",
        use_mla=use_mla,
        dtype=torch.bfloat16,
        max_model_len=4096,
        hf_text_config=SimpleNamespace(index_topk=2048, index_kpool=4, kv_lora_rank=512, qk_rope_head_dim=64),
        hf_config=SimpleNamespace(),
        get_num_kv_heads=lambda _parallel_config: 1 if use_mla else 2,
        get_head_size=lambda: 128,
    )
    dummy_model_cls = SimpleNamespace(
        get_mamba_state_shape_from_config=lambda _config: ((256, 256), (256, 441)),
        get_mamba_state_dtype_from_config=lambda _config: (torch.bfloat16, torch.bfloat16),
    )
    packed_token_page_size = get_sfa_qsfa_packed_head_dim(512, 64)
    assert packed_token_page_size == 512 + 64 * 2 + (512 // 128) * 4

    with patch(
        "vllm_ascend.patch.platform.patch_mamba_config.ModelRegistry.resolve_model_cls",
        return_value=(dummy_model_cls, None),
    ) as resolve:
        _run(config)

    resolve.assert_called_once_with(config.model_config.architecture, model_config=config.model_config)
    if use_mla and cache_dtype in ("fp8", "int8"):
        expected_token_page_size = packed_token_page_size
        expected_block_size = 640
    else:
        expected_token_page_size = 1152 if use_mla else 1024 if cache_dtype == "auto" else 512
        minimum_block_size = 384 if cache_dtype == "auto" else 768
        expected_block_size = max(block_size or 128, minimum_block_size)
    assert config.cache_config.block_size == expected_block_size
    padded_page_size = config.cache_config.mamba_page_size_padded
    assert isinstance(padded_page_size, int)
    assert padded_page_size == expected_block_size * expected_token_page_size
    assert padded_page_size >= 356864
    assert config.cache_config.mamba_block_size == expected_block_size


class TestPoolPDCommonBlock(TestCase):
    @staticmethod
    def glm_config(pcp, requested, connector, cache_dtype, ssm_dtype, num_spec):
        config = _config(prefix_caching=True, mamba_cache_mode="align")
        config.kv_transfer_config = SimpleNamespace(kv_connector=connector)
        config.cache_config = CacheConfig(
            block_size=requested,
            cache_dtype=cache_dtype,
            mamba_ssm_cache_dtype=ssm_dtype,
            enable_prefix_caching=True,
        )
        config.parallel_config = ParallelConfig(
            tensor_parallel_size=4,
            prefill_context_parallel_size=pcp,
            distributed_executor_backend="mp",
        )
        config.speculative_config = SimpleNamespace(num_speculative_tokens=num_spec) if num_spec else None
        # Geometry from the reference GLM-5.3-Flash model, after HF config
        # normalization: 64 KDA heads, dim 128, conv length 4, no RoPE bytes.
        config.model_config = SimpleNamespace(
            architecture="Glm5NextForCausalLM",
            use_mla=True,
            dtype=torch.bfloat16,
            max_model_len=8192,
            hf_text_config=SimpleNamespace(
                index_topk=2048,
                index_kpool=4,
                kv_lora_rank=512,
                qk_rope_head_dim=0,
                linear_num_heads=64,
                linear_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
            hf_config=SimpleNamespace(),
            get_num_kv_heads=lambda _parallel: 1,
        )
        return config

    def test_glm_auto_block_is_independent_of_pcp_and_survives_backend_alignment(self):
        for connector, cache_dtype, ssm_dtype, num_spec, expected in (
            ("LayerwisePoolConnector", "fp8", "bfloat16", 0, (1152, 1152, 1152)),
            ("LayerwisePoolConnector", "fp8", "bfloat16", 3, (1152, 1152, 1152)),
            ("LayerwisePoolConnector", "auto", "bfloat16", 0, (640, 640, 640)),
            ("LayerwisePoolConnector", "fp8", "float32", 0, (2176, 2176, 2176)),
            ("LayerwisePoolConnector", "fp8", "bfloat16", 5, (1280, 1280, 1280)),
            ("AscendStoreConnector", "fp8", "bfloat16", 0, (1152, 640, 384)),
        ):
            for requested in (None, 128, 4096):
                for pcp, minimum in zip((1, 2, 4), expected, strict=True):
                    with self.subTest(
                        connector=connector,
                        dtype=cache_dtype,
                        ssm=ssm_dtype,
                        num_spec=num_spec,
                        requested=requested,
                        pcp=pcp,
                    ):
                        config = self.glm_config(pcp, requested, connector, cache_dtype, ssm_dtype, num_spec)
                        parallel = config.parallel_config
                        before = Glm5NextForCausalLM.get_mamba_state_shape_from_config(config)
                        native_verify = MambaModelConfig.verify_and_update_config
                        with (
                            patch.object(MambaModelConfig, "verify_and_update_config", wraps=native_verify),
                            patch(
                                "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
                                return_value=(Glm5NextForCausalLM, None),
                            ),
                        ):
                            HybridAttentionMambaModelConfig.verify_and_update_config(config)
                            block = max(requested or 128, minimum) if connector == "LayerwisePoolConnector" else minimum
                            self.assertEqual(config.cache_config.block_size, block)
                            # Model construction later lets the backend pick a
                            # preferred size again. The second pass must agree.
                            if cache_dtype in ("fp8", "int8"):
                                if requested is None:
                                    config.cache_config.block_size = 128
                                NPUPlatform._align_hybrid_block_size(config, SimpleNamespace())
                            else:
                                HybridAttentionMambaModelConfig.verify_and_update_config(config)
                        self.assertEqual(config.cache_config.block_size, block)
                        self.assertEqual(config.cache_config.mamba_block_size, block)
                        token_bytes = 1024 if cache_dtype == "auto" else 528
                        self.assertEqual(config.cache_config.mamba_page_size_padded, block * token_bytes)
                        self.assertIs(config.parallel_config, parallel)
                        self.assertEqual(parallel.prefill_context_parallel_size, pcp)
                        self.assertEqual(parallel.world_size, 4 * pcp)
                        self.assertEqual(Glm5NextForCausalLM.get_mamba_state_shape_from_config(config), before)
                        self.assertEqual(config.cache_config.user_specified_block_size, requested is not None)

    def test_explicit_common_block_survives_different_state_sizes(self):
        for connector, requested, expected in (
            ("LayerwisePoolConnector", 1152, (1152, 1152)),
            ("LayerwisePoolConnector", 128, (640, 1152)),
            ("AscendStoreConnector", 1152, (640, 1152)),
        ):
            for state_factor, expected_block in enumerate(expected, start=1):
                with self.subTest(connector=connector, requested=requested, state_factor=state_factor):
                    config = _config(
                        connector=SimpleNamespace(kv_connector=connector),
                        prefix_caching=True,
                        mamba_cache_mode="align",
                    )
                    config.cache_config.cache_dtype = "fp8"
                    config.cache_config.block_size = requested
                    config.cache_config.user_specified_block_size = True
                    config.parallel_config = SimpleNamespace(tensor_parallel_size=4)
                    config.model_config = SimpleNamespace(
                        architecture="DummyHybridModel",
                        use_mla=True,
                        dtype=torch.bfloat16,
                        max_model_len=4096,
                        hf_text_config=SimpleNamespace(
                            index_topk=2048, index_kpool=4, kv_lora_rank=512, qk_rope_head_dim=64
                        ),
                        hf_config=SimpleNamespace(),
                        get_num_kv_heads=lambda _parallel: 1,
                    )
                    model = SimpleNamespace(
                        get_mamba_state_shape_from_config=lambda _config, state_factor=state_factor: (
                            (256 * state_factor, 256),
                            (256 * state_factor, 441),
                        ),
                        get_mamba_state_dtype_from_config=lambda _config: (torch.bfloat16, torch.bfloat16),
                    )
                    with patch(
                        "vllm_ascend.patch.platform.patch_mamba_config.ModelRegistry.resolve_model_cls",
                        return_value=(model, None),
                    ):
                        _run(config)
                    self.assertEqual(config.cache_config.block_size, expected_block)
                    self.assertEqual(config.cache_config.mamba_block_size, expected_block)
                    self.assertEqual(config.cache_config.mamba_page_size_padded, expected_block * 656)


@pytest.mark.parametrize("cache_dtype", ["int8", "fp8"])
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_backend_alignment_preserves_kpool_c8_page_geometry(cache_dtype, prefix_caching):
    config = _config(prefix_caching=prefix_caching)
    config.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    config.cache_config.cache_dtype = cache_dtype
    config.cache_config.user_specified_block_size = False
    config.cache_config.user_specified_mamba_block_size = False
    config.cache_config.kv_cache_dtype_skip_layers = []
    config.cache_config.mamba_page_size_padded = None
    config.model_config = SimpleNamespace(
        architecture="DummyHybridModel",
        is_hybrid=True,
        use_mla=True,
        dtype=torch.bfloat16,
        max_model_len=133120,
        hf_text_config=SimpleNamespace(index_topk=2048, index_kpool=4, kv_lora_rank=512, qk_rope_head_dim=0),
        hf_config=SimpleNamespace(),
        get_num_kv_heads=lambda _parallel_config: 1,
        get_head_size=lambda: 512,
    )
    # GLM-5.3-Flash's convolution and recurrent-state pages occupy 4,587,520 bytes.
    model_cls = SimpleNamespace(
        get_mamba_state_shape_from_config=lambda _config: ((8, 24576), (64, 128, 128)),
        get_mamba_state_dtype_from_config=lambda _config: (torch.bfloat16, torch.float32),
    )
    backend = SimpleNamespace(
        get_preferred_block_size=lambda _default: 128,
        get_supported_kernel_block_sizes=lambda: [128],
    )

    with (
        patch.object(MambaModelConfig, "verify_and_update_config", wraps=MambaModelConfig.verify_and_update_config),
        patch("vllm.model_executor.models.ModelRegistry.resolve_model_cls", return_value=(model_cls, None)),
        patch("vllm.config.vllm.set_current_vllm_config", return_value=nullcontext()),
    ):
        HybridAttentionMambaModelConfig.verify_and_update_config(config)
        runner_block_size = config.cache_config.block_size
        assert runner_block_size == 8704

        # The backend pass resets the preferred block to 128. Generic MLA
        # sizing omits the 16 scale bytes and changes it to 8960 instead.
        for _ in range(2):
            config.cache_config.block_size = backend.get_preferred_block_size(128)
            NPUPlatform._align_hybrid_block_size(config, backend)
            assert config.cache_config.block_size == runner_block_size
            assert config.cache_config.mamba_page_size_padded == runner_block_size * 528
            assert config.cache_config.block_size // 4 % 16 == 0
            expected_mamba_block_size = runner_block_size if prefix_caching else config.model_config.max_model_len
            assert config.cache_config.mamba_block_size == expected_mamba_block_size


@pytest.mark.parametrize(
    "use_mla,cache_dtype,kpool",
    [(True, "auto", True), (True, "int8", False), (False, "int8", True)],
)
def test_backend_alignment_delegates_regular_cache_geometry(use_mla, cache_dtype, kpool):
    config = _config()
    config.cache_config.cache_dtype = cache_dtype
    config.model_config.use_mla = use_mla
    config.model_config.hf_text_config = SimpleNamespace(**({"index_kpool": 4} if kpool else {}))
    backend = SimpleNamespace()

    with patch.object(Platform, "_align_hybrid_block_size") as upstream:
        NPUPlatform._align_hybrid_block_size(config, backend)

    upstream.assert_called_once_with(config, backend)


@pytest.mark.parametrize("tp_size", [8, 16])
@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16", "int8", "fp8", "turboquant_4bit_nc"])
def test_kimi_k31_platform_alignment_preserves_native_pages(tp_size, prefix_caching, cache_dtype):
    config = _config(prefix_caching=prefix_caching)
    config.parallel_config = SimpleNamespace(tensor_parallel_size=tp_size)
    config.cache_config.cache_dtype = cache_dtype
    config.cache_config.mamba_block_size = 131072
    config.cache_config.mamba_page_size_padded = 66502656
    config.attention_config = SimpleNamespace(resolve_indexer_kv_dtype=lambda _default: "fp8")
    config.model_config = SimpleNamespace(
        architecture="KimiK3ForConditionalGeneration",
        use_mla=True,
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(model_type="kimi_k31"),
        hf_text_config=SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            dsa_config=SimpleNamespace(index_head_dim=128),
            linear_attn_config={"full_attn_layers": [4, 5], "kda_layers": [1, 2, 3]},
        ),
        get_num_kv_heads=lambda _parallel: 1,
        get_head_size=lambda: 576,
    )
    local_heads = 96 // tp_size

    class KimiGeometry(AscendKimiK3ForConditionalGeneration):
        # Keep the real model's inherited cache-layout hook. A namespace with
        # only state getters hides #66037's new whole-row packed selection.
        @classmethod
        def get_mamba_state_shape_from_config(cls, _config):
            return ((3, local_heads * 384), (local_heads, 128, 128))

        @classmethod
        def get_mamba_state_dtype_from_config(cls, _config):
            return (torch.bfloat16, torch.float32)

    model_cls = KimiGeometry
    if cache_dtype in ("int8", "fp8"):
        expected_block_size, token_bytes = 12288 // tp_size, 656
    elif cache_dtype == "turboquant_4bit_nc":
        # A large requested block covers the recurrent state even with TQ4.
        expected_block_size, token_bytes = 4096, 386
    else:
        expected_block_size, token_bytes = 6144 // tp_size, 1152

    with (
        patch("vllm.model_executor.models.ModelRegistry.resolve_model_cls", return_value=(model_cls, None)),
        patch("vllm.config.vllm.set_current_vllm_config", return_value=nullcontext()),
        patch("vllm.model_executor.layers.mamba.abstract.get_mamba_prefill_checkpoint_alignment", return_value=128),
        patch.object(NPUPlatform, "_find_non_ssm_backends", return_value=[AscendSFABackend]),
    ):
        for _ in range(2):
            config.cache_config.block_size = 4096 if cache_dtype == "turboquant_4bit_nc" else 128
            NPUPlatform._align_hybrid_block_size(config, AscendSFABackend)
            assert config.cache_config.block_size == expected_block_size
            assert config.cache_config.mamba_page_size_padded == expected_block_size * token_bytes
            assert config.cache_config.mamba_block_size == (expected_block_size if prefix_caching else 131072)


@pytest.mark.parametrize(
    "connector",
    [
        SimpleNamespace(kv_connector="AscendStoreConnector"),
        SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [{"kv_connector": "AscendStoreConnector"}],
            },
        ),
    ],
)
def test_using_kv_store_recognizes_supported_connectors(connector):
    assert _using_kv_store(_config(connector=connector))


@pytest.mark.parametrize(
    "connector",
    [
        None,
        SimpleNamespace(kv_connector="OtherConnector"),
        SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config=None,
        ),
    ],
)
def test_using_kv_store_rejects_unrelated_connectors(connector):
    assert not _using_kv_store(_config(connector=connector))


def test_kv_store_aligns_mamba_cache_for_prefix_caching():
    config = _config(
        connector=SimpleNamespace(kv_connector="AscendStoreConnector"),
        prefix_caching=True,
    )

    _run(config)

    assert config.cache_config.enable_prefix_caching
    assert config.cache_config.mamba_block_size == config.cache_config.block_size


def test_disabled_hybrid_manager_does_not_force_align_mode():
    config = _config(
        connector=SimpleNamespace(kv_connector="AscendStoreConnector"),
        disable_hybrid=True,
        prefix_caching=True,
    )

    _run(config)

    assert config.cache_config.enable_prefix_caching
    assert config.cache_config.mamba_block_size == config.cache_config.block_size


def test_extract_hidden_states_does_not_force_align_mode():
    config = _config(
        connector=SimpleNamespace(kv_connector="AscendStoreConnector"),
        prefix_caching=True,
        speculative_method="extract_hidden_states",
    )

    _run(config)

    assert config.cache_config.enable_prefix_caching
    assert config.cache_config.mamba_block_size == config.cache_config.block_size


@pytest.mark.parametrize(
    "disable_hybrid, speculative_method",
    [(False, None), (True, None), (False, "extract_hidden_states")],
)
def test_kv_store_without_prefix_caching_keeps_native_mamba_policy(disable_hybrid, speculative_method):
    config = _config(
        connector=SimpleNamespace(kv_connector="AscendStoreConnector"),
        disable_hybrid=disable_hybrid,
        speculative_method=speculative_method,
    )

    _run(config)

    assert not config.cache_config.enable_prefix_caching
    assert config.cache_config.mamba_block_size == config.model_config.max_model_len
    assert get_mamba_cache_mode(config.cache_config) == "none"


@pytest.mark.parametrize("legacy_mode", ["none", "align", "all"])
def test_cache_config_rejects_removed_mamba_cache_mode(legacy_mode):
    with pytest.raises(ValidationError, match="mamba_cache_mode"):
        CacheConfig(**{"mamba_cache_mode": legacy_mode})

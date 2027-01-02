# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import builtins
import importlib.util
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_engram_patch_is_noop_without_upstream_config(monkeypatch):
    original_import = builtins.__import__

    def without_engram(name, *args, **kwargs):
        if name == "vllm.config.engram":
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_engram)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    root = Path(__file__).resolve().parents[4]
    namespace = runpy.run_path(str(root / "vllm_ascend/patch/platform/patch_engram_config.py"))
    assert "verify_model_config" not in namespace


@pytest.fixture
def engram_config():
    config_module = pytest.importorskip("vllm.config.engram")
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM", hf_text_config=SimpleNamespace(engram_layer_ids=[1])
        ),
        speculative_config=None,
        engram_config=config_module.EngramConfig(cpu_offload=True, dp_shared_memory=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            data_parallel_size=4,
            data_parallel_size_local=2,
            nnodes=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            use_ubatching=False,
        ),
        load_config=SimpleNamespace(load_format="safetensors"),
    )


@pytest.mark.parametrize(
    "draft,shared,dp,pcp",
    [
        (False, None, 1, 1),
        (False, None, 4, 1),
        (True, None, 1, 2),
        (True, None, 4, 1),
        (False, False, 2, 2),
        (True, True, 4, 1),
        (False, True, 1, 2),
        (False, True, 2, 2),
    ],
)
def test_native_engram_resolution_on_npu(engram_config, draft, shared, dp, pcp):
    from vllm.config import EngramConfig, VllmConfig
    from vllm.platforms import current_platform

    from vllm_ascend.models.config import _validate_engram_config

    config = engram_config
    config.parallel_config.data_parallel_size = dp
    config.parallel_config.prefill_context_parallel_size = pcp
    original = EngramConfig(cpu_offload=True, dp_shared_memory=shared) if shared is not None else None
    config.engram_config = original
    if draft:
        target = config.model_config
        config.model_config = SimpleNamespace(architecture="DeepseekV41DSparkModel")
        config.speculative_config = SimpleNamespace(target_model_config=target, draft_model_config=config.model_config)
    assert not current_platform.is_cuda()
    VllmConfig._resolve_and_verify_engram_config(config)
    _validate_engram_config(config)
    assert type(config.engram_config) is EngramConfig
    if original is not None:
        assert config.engram_config is original
    expected_dp_shared_memory = (dp > 1 or pcp > 1) if shared is None else shared
    assert config.engram_config.dp_shared_memory == expected_dp_shared_memory


@pytest.mark.parametrize(
    "section,field,value,error",
    [
        ("model_config", "architecture", "UnsupportedModel", "non-empty n-gram"),
        ("engram_config", "embedding_across_dp", True, "embedding_across_dp"),
        ("parallel_config", "tensor_parallel_size", 16, "TP=1/2/4/8"),
        ("parallel_config", "decode_context_parallel_size", 2, "DCP=1"),
        ("parallel_config", "data_parallel_size", 1, "dp_shared_memory requires"),
        ("parallel_config", "enable_elastic_ep", True, "elastic EP"),
        ("load_config", "load_format", "pt", "indexed safetensors"),
    ],
)
def test_ascend_engram_limits(engram_config, section, field, value, error):
    from vllm.config import VllmConfig

    from vllm_ascend.models.config import _validate_engram_config

    setattr(getattr(engram_config, section), field, value)
    with pytest.raises(ValueError, match=error):
        VllmConfig._resolve_and_verify_engram_config(engram_config)
        _validate_engram_config(engram_config)


@pytest.mark.parametrize("role", [None, "kv_consumer", "kv_both", "kv_producer"])
def test_engram_dcp_exception_is_producer_only(engram_config, role, monkeypatch):
    from vllm.config import KVTransferConfig

    from vllm_ascend.feature_validation import _validate_target_dcp_config
    from vllm_ascend.models.config import _validate_engram_config
    from vllm_ascend.models.deepseek_v41 import cache_config

    validate_layout = Mock()
    monkeypatch.setattr(cache_config, "validate_producer_dcp_cache_layout", validate_layout)
    engram_config.parallel_config.prefill_context_parallel_size = 2
    engram_config.parallel_config.decode_context_parallel_size = 2
    engram_config.model_config.use_mla = True
    engram_config.attention_config = SimpleNamespace(backend=None)
    engram_config.kv_transfer_config = (
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "MooncakeConnectorV2", "kv_role": role},
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": role,
                        "kv_connector_extra_config": {"use_layerwise": True},
                    },
                ],
            },
        )
        if role
        else None
    )
    if role == "kv_producer":
        _validate_target_dcp_config(engram_config)
        _validate_engram_config(engram_config)
        validate_layout.assert_called_once_with(engram_config)
    else:
        with pytest.raises(ValueError, match="pure KV producer"):
            _validate_target_dcp_config(engram_config)
        with pytest.raises(ValueError, match="Engram requires DCP=1"):
            _validate_engram_config(engram_config)
        validate_layout.assert_not_called()


def test_engram_patch_retains_layer_check(engram_config):
    engram_config.model_config.hf_text_config.engram_layer_ids = []
    with pytest.raises(ValueError, match="non-empty n-gram"):
        engram_config.engram_config.verify_model_config(engram_config.model_config)


@pytest.mark.parametrize("architecture", ["HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration"])
@pytest.mark.parametrize("shared", [False, True])
def test_hy4_engram_resolution_preserves_requested_storage(engram_config, architecture, shared):
    pytest.importorskip(
        "vllm.models.hy_v4_flash.common.model",
        reason="HY4 Engram resolution requires the paired vLLM main revision",
    )
    from vllm.config import EngramConfig, VllmConfig

    from vllm_ascend.models.config import _validate_engram_config

    config = engram_config
    config.model_config.architecture = architecture
    config.engram_config = EngramConfig(cpu_offload=True, dp_shared_memory=shared)
    VllmConfig._resolve_and_verify_engram_config(config)
    _validate_engram_config(config)
    assert config.engram_config.dp_shared_memory is shared
    config.model_config.hf_text_config.engram_layer_ids = []
    with pytest.raises(ValueError, match="non-empty n-gram"):
        config.engram_config.verify_model_config(config.model_config)


def test_cross_node_hbm_engram_config(engram_config, monkeypatch):
    from vllm.config import EngramConfig, VllmConfig

    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models import config as model_config

    monkeypatch.setattr(model_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))

    engram_config.parallel_config.tensor_parallel_size = 1
    engram_config.parallel_config.data_parallel_size = 16
    engram_config.parallel_config.data_parallel_size_local = 8
    engram_config.engram_config = EngramConfig(cpu_offload=False, dp_shared_memory=False, embedding_across_dp=True)
    VllmConfig._resolve_and_verify_engram_config(engram_config)
    model_config._validate_engram_config(engram_config)
    assert engram_config.engram_config.embedding_across_dp


def test_platform_leaves_non_engram_models_alone(engram_config):
    from vllm_ascend.models.config import _validate_engram_config

    engram_config.engram_config = None
    engram_config.model_config.architecture = "OtherModel"
    _validate_engram_config(engram_config)
    assert engram_config.engram_config is None


@pytest.mark.parametrize("architecture", ["Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"])
def test_qwen4_ple_resolution_and_validation_on_npu(engram_config, architecture):
    from vllm.config import EngramConfig, VllmConfig

    from vllm_ascend.models.config import _validate_engram_config

    config = engram_config
    config.model_config = SimpleNamespace(
        architecture=architecture,
        hf_text_config=SimpleNamespace(ple_layer_ids=[2]),
    )
    config.engram_config = None

    VllmConfig._resolve_and_verify_engram_config(config)
    _validate_engram_config(config)
    assert type(config.engram_config) is EngramConfig
    assert config.engram_config.cpu_offload is True
    assert config.engram_config.dp_shared_memory is True


def test_qwen4_moe_ple_limits(engram_config):
    from vllm.config import EngramConfig, VllmConfig

    from vllm_ascend.models.config import _validate_engram_config

    config = engram_config
    config.model_config = SimpleNamespace(
        architecture="Qwen4MoeForConditionalGeneration",
        hf_text_config=SimpleNamespace(ple_layer_ids=[2]),
    )

    config.engram_config = EngramConfig(cpu_offload=True, disk_offload=True)
    with pytest.raises(ValueError, match="disk_offload requires"):
        VllmConfig._resolve_and_verify_engram_config(config)

    config.engram_config = EngramConfig(cpu_offload=True, embedding_across_dp=True)
    with pytest.raises(ValueError, match="ETP=TP without THP"):
        _validate_engram_config(config)

    config.engram_config = EngramConfig(cpu_offload=True, dp_shared_memory=False, use_thp=True)
    with pytest.raises(ValueError, match="ETP=TP without THP"):
        _validate_engram_config(config)

    config.model_config.hf_text_config.ple_layer_ids = []
    config.engram_config = EngramConfig(cpu_offload=True)
    with pytest.raises(ValueError, match="non-empty n-gram"):
        config.engram_config.verify_model_config(config.model_config)


def test_bigtensorloader_matches_default_loader_engram_auto_infer(engram_config):
    from vllm.config import EngramConfig, VllmConfig

    from vllm_ascend.models.config import _validate_engram_config

    engram_config.engram_config = None
    engram_config.load_config.load_format = "bigtensorloader"
    VllmConfig._resolve_and_verify_engram_config(engram_config)
    _validate_engram_config(engram_config)
    # The loader stays neutral: an unconfigured run auto-infers the same
    # host-offload engram config as the default loader.
    assert type(engram_config.engram_config) is EngramConfig
    assert engram_config.engram_config.cpu_offload


def test_bigtensorloader_retains_explicit_engram_config(engram_config):
    from vllm.config import VllmConfig

    from vllm_ascend.models.config import _validate_engram_config

    explicit_config = engram_config.engram_config
    engram_config.load_config.load_format = "bigtensorloader"
    VllmConfig._resolve_and_verify_engram_config(engram_config)
    _validate_engram_config(engram_config)
    assert engram_config.engram_config is explicit_config


@pytest.mark.parametrize(
    "load_format",
    ["auto", "safetensors", "rfork", "dummy", "bigtensorloader"],
)
def test_every_admitted_load_format_passes_engram_validation(engram_config, load_format):
    # The admission list in _validate_engram_config must match the loaders
    # that actually reach it: every admitted format validates the same
    # resolved config.
    from vllm_ascend.models.config import _validate_engram_config

    engram_config.load_config.load_format = load_format
    _validate_engram_config(engram_config)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN configuration and model/layer descriptor contract tests."""

import runpy
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig

helpers = runpy.run_path(str(Path(__file__).parents[3] / "vllm_ascend/models/qwen_gdn_recoverssm.py"))


def make_config():
    return NS(
        model_config=NS(
            dtype=torch.bfloat16,
            hf_text_config=NS(
                model_type="qwen3_5_moe_text",
                linear_num_key_heads=16,
                linear_num_value_heads=32,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        speculative_config=NS(method="mtp", num_speculative_tokens=4),
        cache_config=NS(
            use_replayssm=True,
            enable_prefix_caching=False,
            mamba_ssm_cache_dtype="auto",
            mamba_cache_dtype="auto",
        ),
        mamba_config=NS(enable_stochastic_rounding=False),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=None,
    )


def base_shapes(config):
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    hf = config.model_config.hf_text_config
    spec = config.speculative_config
    return MambaStateShapeCalculator.gated_delta_net_state_shape(
        config.parallel_config.tensor_parallel_size,
        hf.linear_num_key_heads,
        hf.linear_num_value_heads,
        hf.linear_key_head_dim,
        hf.linear_value_head_dim,
        hf.linear_conv_kernel_dim,
        (spec.num_speculative_tokens or 0) if spec is not None else 0,
    )


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_target_geometry_and_recoverssm_record_layout_agree(tp):
    config = make_config()
    config.parallel_config.tensor_parallel_size = tp
    helpers["validate_qwen_gdn_recoverssm"](config)
    original = base_shapes(config)
    expected = (*original, (32 // tp, 5, 257))

    assert helpers["gdn_mamba_state_shape_from_config"](config) == expected
    expected_dtypes = (torch.bfloat16, torch.bfloat16, torch.float32)
    assert helpers["gdn_mamba_state_dtype_from_config"](config) == expected_dtypes
    config.cache_config.use_replayssm = False
    assert not helpers["_uses_gdn_recoverssm"](config)


@pytest.mark.parametrize(
    "section,field,value,message",
    [
        ("speculative_config", "num_speculative_tokens", 0, "requires speculative decoding"),
        (None, "speculative_config", None, "requires speculative decoding"),
        ("cache_config", "mamba_ssm_cache_dtype", "float16", "BF16 or FP32 SSM"),
        ("cache_config", "mamba_cache_dtype", "float32", "BF16 convolution"),
        ("model_config", "dtype", torch.float16, "BF16 activations"),
        ("mamba_config", "enable_stochastic_rounding", True, "stochastic rounding"),
        ("parallel_config", "tensor_parallel_size", 3, "divide key and value heads"),
        ("parallel_config", "pipeline_parallel_size", 2, "PP=PCP=DCP=1"),
        ("parallel_config", "prefill_context_parallel_size", 2, "PP=PCP=DCP=1"),
        ("parallel_config", "decode_context_parallel_size", 2, "PP=PCP=DCP=1"),
        (None, "kv_transfer_config", NS(kv_connector="AscendStoreConnector"), "requires Mooncake"),
    ],
)
def test_rejects_unsupported_execution_before_allocation(section, field, value, message):
    config = make_config()
    setattr(getattr(config, section) if section else config, field, value)
    with pytest.raises(ValueError, match=message):
        helpers["validate_qwen_gdn_recoverssm"](config)


def test_310p_rejects_recoverssm_and_preserves_native_mtp(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models import qwen_gdn_recoverssm
    from vllm_ascend.patch.platform import patch_replayssm_config

    profile = get_hardware_profile(AscendDeviceType._310P)
    monkeypatch.setattr(qwen_gdn_recoverssm, "get_current_hardware_profile", lambda: profile)
    config = make_config()
    config.cache_config.use_kda_recoverssm = False
    original_validate = Mock(return_value=config)
    monkeypatch.setattr(patch_replayssm_config, "_original_validate", original_validate)

    with pytest.raises(ValueError, match=r"--use-replayssm.*310P"):
        patch_replayssm_config.validate_mamba_cached_kernel(config)
    assert config.cache_config.use_kda_recoverssm is False
    original_validate.assert_not_called()

    config.cache_config.use_replayssm = False
    assert patch_replayssm_config.validate_mamba_cached_kernel(config) is config
    original_validate.assert_called_once_with(config)
    assert config.cache_config.use_kda_recoverssm is False


def test_speculative_methods_share_recoverssm_validation():
    for method in ("mtp", "eagle3", "dspark"):
        config = make_config()
        config.speculative_config.method = method
        helpers["validate_qwen_gdn_recoverssm"](config)


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("method", ["mtp", "dspark", "eagle3"])
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_pd_configuration_preserves_the_same_state_layout(connector, role, method, prefix_caching):
    config = make_config()
    config.cache_config.enable_prefix_caching = prefix_caching
    config.speculative_config.method = method
    config.parallel_config.tensor_parallel_size = 4
    config.kv_transfer_config = NS(kv_connector=connector, kv_role=role)
    helpers["validate_qwen_gdn_recoverssm"](config)

    original = base_shapes(config)
    assert helpers["gdn_mamba_state_shape_from_config"](config) == (
        *original,
        (8, 5, 257),
    )
    assert helpers["gdn_mamba_state_dtype_from_config"](config) == (
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
    )


@pytest.mark.parametrize(
    "role,architecture,model_type,pd_connector",
    [
        ("kv_producer", "Qwen4ExpForCausalLM", "qwen4_exp_text", "MooncakeConnectorV2"),
        ("kv_consumer", "Qwen4MoeForConditionalGeneration", "qwen4_moe_text", "MooncakePullConnector"),
    ],
)
def test_qwen4_memcache_pd_delegates_pool_policy(role, architecture, model_type, pd_connector):
    config = make_config()
    config.model_config.hf_config = NS(architectures=[architecture])
    config.model_config.hf_text_config.model_type = model_type
    pd = {"kv_connector": pd_connector, "kv_role": role}
    # AscendStore owns backend selection. Exercise both MemCache and a different backend.
    backend = "memcache" if role == "kv_consumer" else "mooncake"
    store = {"kv_connector": "AscendStoreConnector", "kv_role": role, "kv_connector_extra_config": {"backend": backend}}
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector", kv_role=role, kv_connector_extra_config={"connectors": [pd, store]}
    )
    validate = helpers["validate_qwen_gdn_recoverssm"]
    validate(config)

    if role == "kv_consumer":
        # Qwen3.5 must still reject the same valid connector pair.
        config.model_config = make_config().model_config
        with pytest.raises(ValueError, match="requires MooncakeConnectorV2 or MooncakePullConnector"):
            validate(config)
        return

    for children, error in (
        ([], "non-empty connectors list"),
        ([store], "Mooncake P/D child connector"),
        ([pd, {**store, "kv_role": "kv_consumer"}], r"connectors\[1\]\.kv_role"),
        ([pd, {**store, "kv_connector": ["AscendStoreConnector"]}], r"connectors\[1\]\.kv_connector must be a string"),
        ([pd, pd], "Unexpected or duplicate"),
        ([pd, store, store], "Unexpected or duplicate"),
        ([pd, {**store, "kv_connector": "MooncakeLayerwiseConnector"}], "Unexpected or duplicate"),
    ):
        config.kv_transfer_config.kv_connector_extra_config["connectors"] = children
        with pytest.raises(ValueError, match=error):
            validate(config)


@pytest.mark.parametrize("connector", ["AscendStoreConnector", "MooncakeLayerwiseConnector", "MultiConnector", None])
def test_pd_rejects_connectors_without_the_supported_state_transfer_contract(connector):
    config = make_config()
    config.kv_transfer_config = NS(kv_connector=connector, kv_role="kv_consumer")
    with pytest.raises(ValueError, match="requires MooncakeConnectorV2 or MooncakePullConnector"):
        helpers["validate_qwen_gdn_recoverssm"](config)


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_pd_rejects_incompatible_tensor_parallel_layout(connector, role, prefix_caching):
    config = make_config()
    config.cache_config.enable_prefix_caching = prefix_caching
    config.parallel_config.tensor_parallel_size = 3
    config.kv_transfer_config = NS(kv_connector=connector, kv_role=role)
    with pytest.raises(ValueError, match="TP size must divide key and value heads"):
        helpers["validate_qwen_gdn_recoverssm"](config)


@pytest.mark.parametrize("model_type", ["qwen3_next", "qwen3_5_text", "qwen3_5_moe_text"])
def test_target_selector_enables_qwen_gdn_architectures(model_type):
    config = make_config()
    config.model_config.hf_text_config.model_type = model_type
    assert helpers["_uses_gdn_recoverssm"](config)
    config.cache_config.use_replayssm = False
    assert not helpers["_uses_gdn_recoverssm"](config)


@pytest.mark.parametrize("model_type", ["glm5_next_text", "kimi_k3", "qwen3"])
def test_target_selector_does_not_enable_models_without_gdn_fields(model_type):
    config = make_config()
    config.model_config.hf_text_config = NS(model_type=model_type)
    assert not helpers["is_gdn_model"](config)
    assert not helpers["_uses_gdn_recoverssm"](config)


def test_target_selector_rejects_unregistered_derivatives():
    config = make_config()
    config.model_config.hf_text_config.model_type = "custom_qwen_derivative"
    assert not helpers["_uses_gdn_recoverssm"](config)
    del config.model_config.hf_text_config.linear_conv_kernel_dim
    assert not helpers["is_gdn_model"](config)
    assert not helpers["_uses_gdn_recoverssm"](config)


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_non_pd_preserves_state_geometry_with_or_without_prefix_caching(prefix_caching):
    config = make_config()
    config.cache_config.enable_prefix_caching = prefix_caching
    helpers["validate_qwen_gdn_recoverssm"](config)

    assert helpers["gdn_mamba_state_shape_from_config"](config) == (*base_shapes(config), (32, 5, 257))


@pytest.mark.parametrize("tp", [1, 4])
def test_state_helpers_append_records_only_when_active(tp):
    config = make_config()
    config.parallel_config.tensor_parallel_size = tp
    original = base_shapes(config)
    expected = (*original, (32 // tp, 5, 257))
    assert helpers["gdn_mamba_state_shape_from_config"](config) == expected
    assert helpers["gdn_mamba_state_dtype_from_config"](config) == (
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
    )
    config.cache_config.use_replayssm = False
    assert helpers["gdn_mamba_state_shape_from_config"](config) == original
    assert helpers["gdn_mamba_state_dtype_from_config"](config) == (
        torch.bfloat16,
        torch.bfloat16,
    )


@pytest.mark.parametrize(
    "ssm_dtype,expected", [("auto", torch.bfloat16), ("bfloat16", torch.bfloat16), ("float32", torch.float32)]
)
def test_checkpoint_dtype_is_preserved(ssm_dtype, expected):
    config = make_config()
    config.cache_config.mamba_ssm_cache_dtype = ssm_dtype
    helpers["validate_qwen_gdn_recoverssm"](config)
    assert helpers["gdn_mamba_state_dtype_from_config"](config) == (
        torch.bfloat16,
        expected,
        torch.float32,
    )


@pytest.mark.parametrize("architecture", sorted(helpers["_GDN_ARCHITECTURES"]))
def test_selector_accepts_only_registered_architectures(architecture):
    config = make_config()
    config.model_config.hf_config = NS(architectures=[architecture])
    assert helpers["_uses_gdn_recoverssm"](config)
    config.model_config.hf_config.architectures = ["CustomQwenForCausalLM"]
    assert not helpers["_uses_gdn_recoverssm"](config)


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("num_spec", [None, 0, 1, 4])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("ssm_dtype", ["auto", "bfloat16", "float32"])
def test_registered_model_and_layer_descriptors_agree(tp, num_spec, enabled, ssm_dtype):
    # Load the same worker patch that supplies descriptors to the V2 GDN layer.
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
    from vllm.model_executor.models.qwen3_next import Qwen3NextForCausalLM

    import vllm_ascend.patch.worker.patch_qwen3_5  # noqa: F401
    from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
    from vllm_ascend.models.qwen3_5_vl import (
        AscendQwen3_5ForConditionalGeneration,
        AscendQwen3_5MoeForConditionalGeneration,
    )

    config = make_config()
    config.parallel_config.tensor_parallel_size = tp
    if num_spec is None:
        config.speculative_config = None
    else:
        config.speculative_config.num_speculative_tokens = num_spec
    config.cache_config.use_replayssm = enabled
    config.cache_config.mamba_ssm_cache_dtype = ssm_dtype
    layer = NS(
        model_config=config.model_config,
        cache_config=config.cache_config,
        tp_size=tp,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        num_spec=num_spec or 0,
        use_gdn_recoverssm=helpers["_uses_gdn_recoverssm"](config),
    )
    base_dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(torch.bfloat16, "auto", ssm_dtype)
    active = enabled and (num_spec or 0) > 0
    expected_dtypes = (*base_dtypes, torch.float32) if active else base_dtypes
    expected_shapes = AscendGatedDeltaNetAttention.get_state_shape(cast(AscendGatedDeltaNetAttention, layer))
    assert AscendGatedDeltaNetAttention.get_state_dtype(cast(AscendGatedDeltaNetAttention, layer)) == expected_dtypes
    assert len(expected_shapes) == len(expected_dtypes) == (3 if active else 2)
    if active:
        assert expected_shapes[2] == (32 // tp, num_spec + 1, 257)
    for model_cls, architecture, model_type in (
        (Qwen3_5ForCausalLM, "Qwen3_5ForCausalLM", "qwen3_5_text"),
        (Qwen3_5MoeForCausalLM, "Qwen3_5MoeForCausalLM", "qwen3_5_moe_text"),
        (Qwen3NextForCausalLM, "Qwen3NextForCausalLM", "qwen3_next"),
        (AscendQwen3_5ForConditionalGeneration, "Qwen3_5ForConditionalGeneration", "qwen3_5_text"),
        (AscendQwen3_5MoeForConditionalGeneration, "Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe_text"),
    ):
        config.model_config.hf_config = NS(architectures=[architecture])
        config.model_config.hf_text_config.model_type = model_type
        assert helpers["_uses_gdn_recoverssm"](config) == active
        assert helpers["gdn_mamba_state_shape_from_config"](config) == expected_shapes
        assert helpers["gdn_mamba_state_dtype_from_config"](config) == expected_dtypes
        assert model_cls.get_mamba_state_shape_from_config(config) == expected_shapes
        # Repeated calls must not append another replay view.
        assert model_cls.get_mamba_state_shape_from_config(config) == expected_shapes
        assert model_cls.get_mamba_state_dtype_from_config(config) == expected_dtypes


@pytest.mark.parametrize("num_spec", [None, 0])
def test_no_speculation_keeps_base_descriptors_but_explicit_enable_is_invalid(num_spec):
    config = make_config()
    config.speculative_config = None if num_spec is None else NS(num_speculative_tokens=num_spec)
    assert not helpers["_uses_gdn_recoverssm"](config)
    assert helpers["gdn_mamba_state_shape_from_config"](config) == base_shapes(config)
    assert helpers["gdn_mamba_state_dtype_from_config"](config) == (torch.bfloat16, torch.bfloat16)
    with pytest.raises(ValueError, match="requires speculative decoding"):
        helpers["validate_qwen_gdn_recoverssm"](config)


def test_unsupported_architecture_keeps_base_descriptors():
    config = make_config()
    config.model_config.hf_config = NS(architectures=["CustomQwenForCausalLM"])
    assert helpers["gdn_mamba_state_shape_from_config"](config) == base_shapes(config)
    assert helpers["gdn_mamba_state_dtype_from_config"](config) == (torch.bfloat16, torch.bfloat16)


@pytest.mark.parametrize(
    ("architecture", "model_type", "enabled"),
    [
        ("Qwen4ExpForCausalLM", "qwen4_exp_text", True),
        ("Qwen4ExpForConditionalGeneration", "qwen4_exp_text", False),
        ("Qwen4MoeForConditionalGeneration", "qwen4_moe_text", True),
    ],
)
def test_qwen4exp_descriptors_and_selector_boundaries(architecture, model_type, enabled):
    from vllm_ascend.models.qwen4_exp.model import AscendQwen4ExpForCausalLM, AscendQwen4ExpForConditionalGeneration

    config = make_config()
    config.model_config.hf_config = NS(architectures=[architecture])
    config.model_config.hf_text_config.model_type = model_type
    config.cache_config.use_replayssm = enabled
    cls: Any = (
        AscendQwen4ExpForCausalLM if architecture.endswith("ForCausalLM") else AscendQwen4ExpForConditionalGeneration
    )
    expected = helpers["gdn_mamba_state_shape_from_config"](config)
    assert helpers["is_qwen4_exp_gdn_model"](config) is True
    assert cls.get_mamba_state_shape_from_config(config) == expected and len(expected) == (3 if enabled else 2)
    assert cls.get_mamba_state_dtype_from_config(config) == helpers["gdn_mamba_state_dtype_from_config"](config)

    # Non-Qwen4 and draft configs must not match Qwen4 GDN selector.
    config.model_config.hf_config = NS(architectures=["Qwen3_5ForCausalLM"])
    assert not helpers["is_qwen4_exp_gdn_model"](config)
    config.model_config.hf_config = NS(architectures=[architecture])
    config.speculative_config.draft_model_config = config.model_config
    assert not helpers["is_qwen4_exp_gdn_model"](config)


def test_internal_qwen4_mtp_config_has_private_non_recovery_cache(monkeypatch):
    from vllm.config import CacheConfig

    from vllm_ascend.models.qwen4_exp import mtp as qwen4_mtp

    cache = CacheConfig(use_replayssm=True)
    cache.use_kda_recoverssm = True
    draft_model = NS(architectures=["Qwen4ExpMTP"], hf_text_config=NS(model_type="qwen4_exp_mtp"), max_model_len=4096)
    target_model = NS(
        architectures=["Qwen4ExpForCausalLM"],
        hf_text_config=NS(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
        max_model_len=4096,
    )
    target_cfg = NS(
        cache_config=cache,
        model_config=target_model,
        speculative_config=NS(draft_model_config=draft_model, target_model_config=target_model),
        quant_config=None,
    )
    monkeypatch.setattr(
        qwen4_mtp,
        "_upstream_make_draft_vllm_config",
        lambda cfg, start, *rest: NS(cache_config=cfg.cache_config, quant_config=None),
    )
    draft_cfg = qwen4_mtp._make_draft_vllm_config(target_cfg, 36)
    assert draft_cfg.cache_config is not cache
    assert not draft_cfg.cache_config.use_replayssm and not draft_cfg.cache_config.use_kda_recoverssm
    assert target_cfg.cache_config is cache and cache.use_replayssm and cache.use_kda_recoverssm


def make_standard_replay_config():
    config = make_config()
    config.model_config.architecture = "Qwen4MoeForConditionalGeneration"
    config.model_config.hf_text_config.model_type = "qwen4_moe_text"
    config.speculative_config = None
    config.cache_config.use_replayssm = False
    config.parallel_config.tensor_parallel_size = 4
    return config


@pytest.mark.parametrize("length", ["0", False, 0.0])
def test_standard_replay_rejects_non_integer_lengths(length):
    from vllm_ascend.ascend_config import AscendConfig

    with pytest.raises(ValueError, match="gdn_replay_length"):
        AscendConfig(sparse_kv_offload_config=NS(enabled=False), gdn_replay_length=length)


def test_standard_replay_on_a5_requires_triton(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models import qwen_gdn_recoverssm

    profile = get_hardware_profile(AscendDeviceType.A5)
    monkeypatch.setattr(qwen_gdn_recoverssm, "get_current_hardware_profile", lambda: profile)
    config = make_standard_replay_config()
    config.additional_config = {"gdn_replay_length": 4}
    with pytest.raises(ValueError, match="Ascend C"):
        qwen_gdn_recoverssm.validate_replay(config)
    config.additional_config["gdn_replay_backend"] = "triton"
    qwen_gdn_recoverssm.validate_replay(config)


def test_standard_replay_is_opt_in_and_uses_paged_history():
    config = make_standard_replay_config()
    original = base_shapes(config)
    assert helpers["gdn_mamba_state_shape_from_config"](config) == original
    config.additional_config = {"gdn_replay_length": 16}
    helpers["validate_replay"](config)
    assert helpers["gdn_mamba_state_shape_from_config"](config) == (*original, (8, 4136))
    assert helpers["gdn_mamba_state_dtype_from_config"](config)[2] == torch.float32
    config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix caching"):
        helpers["validate_replay"](config)
    config.cache_config.enable_prefix_caching = False
    config.additional_config.update(gdn_replay_compact_k=True, gdn_replay_length=4)
    helpers["validate_replay"](config)
    assert helpers["gdn_mamba_state_shape_from_config"](config) == (*original, (8, 808))
    config.additional_config["gdn_replay_length"] = 16
    helpers["validate_replay"](config)
    assert helpers["gdn_mamba_state_shape_from_config"](config) == (*original, (8, 3112))
    config.additional_config["gdn_replay_backend"] = "triton"
    with pytest.raises(ValueError, match="compact_k"):
        helpers["validate_replay"](config)
    config.additional_config["gdn_replay_length"] = 5
    with pytest.raises(ValueError, match="gdn_replay_length"):
        helpers["validate_replay"](config)

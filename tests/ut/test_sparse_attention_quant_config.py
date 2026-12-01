# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import TypeAdapter, ValidationError

from vllm_ascend.ascend_config import AscendConfig, SparseAttentionQuantConfig, draft_config_context


def make_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"]),
            hf_text_config=SimpleNamespace(num_hidden_layers=60),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1, nnodes=1
        ),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(cache_dtype="fp8"),
    )


def test_default_preserves_native_behavior():
    config = SparseAttentionQuantConfig()
    assert not config.enable_a8c4
    config.validate(make_config())


def test_draft_does_not_inherit_target_a8c4():
    config = make_config()
    config.additional_config = {
        "sparse_attention_quant_config": {"enable_a8c4": True, "fp8_decode_layer_ids": [0, 1, 58, 59]}
    }
    with draft_config_context():
        draft = SparseAttentionQuantConfig.from_vllm_config(config)
        assert not draft.enable_a8c4 and not draft.fp8_decode_layer_ids
    target = SparseAttentionQuantConfig.from_vllm_config(config)
    assert target.enable_a8c4 and target.fp8_decode_layer_ids == (0, 1, 58, 59)
    assert config.additional_config["sparse_attention_quant_config"]["enable_a8c4"]


def test_typed_draft_config_masks_a8c4_before_validation():
    config = AscendConfig(
        sparse_kv_offload_config={},
        sparse_attention_quant_config={"enable_a8c4": True, "fp8_decode_layer_ids": [0, 59]},
    )

    # Stop at the next validator after observing the effective sparse config,
    # so this regression does not depend on unrelated full VllmConfig fields.
    class ValidationReached(Exception):
        pass

    def observe(sparse_config, vllm_config):
        assert not sparse_config.enable_a8c4
        assert not sparse_config.fp8_decode_layer_ids
        raise ValidationReached

    with (
        draft_config_context(),
        patch.object(SparseAttentionQuantConfig, "validate", observe),
        pytest.raises(ValidationReached),
    ):
        config.derive_and_validate(make_config())


def test_draft_scope_restores_target_config_after_error():
    config = make_config()
    config.additional_config = {"sparse_attention_quant_config": {"enable_a8c4": True}}
    with pytest.raises(RuntimeError, match="draft loading failed"), draft_config_context():
        with draft_config_context():
            assert not SparseAttentionQuantConfig.from_vllm_config(config).enable_a8c4
        assert not SparseAttentionQuantConfig.from_vllm_config(config).enable_a8c4
        raise RuntimeError("draft loading failed")
    assert SparseAttentionQuantConfig.from_vllm_config(config).enable_a8c4


def test_typed_config_rejects_invalid_boolean():
    with pytest.raises(ValidationError):
        TypeAdapter(SparseAttentionQuantConfig).validate_python({"enable_a8c4": "invalid"})


def test_supported_single_node_config():
    with patch("vllm_ascend.ascend_config.is_950", return_value=True):
        SparseAttentionQuantConfig(enable_a8c4=True).validate(make_config())


@pytest.mark.parametrize("layers", [[], [0, 1, 58, 59], list(range(60))])
def test_fp8_decode_layer_selection(layers):
    config = TypeAdapter(SparseAttentionQuantConfig).validate_python(
        {"enable_a8c4": True, "fp8_decode_layer_ids": layers}
    )
    with patch("vllm_ascend.ascend_config.is_950", return_value=True):
        config.validate(make_config())
    assert config.fp8_decode_layer_ids == tuple(layers)
    assert [layer for layer in range(60) if not config.use_a8c4_for_decode(layer)] == layers


@pytest.mark.parametrize("layers", [[-1], [1.5], [True], ["1"]])
def test_fp8_decode_layer_ids_require_nonnegative_integers(layers):
    with pytest.raises(ValidationError):
        SparseAttentionQuantConfig(enable_a8c4=True, fp8_decode_layer_ids=layers)


@pytest.mark.parametrize("layers,message", [([0, 0], "unique"), ([60], r"\[0, 60\)")])
def test_fp8_decode_layer_ids_reject_duplicates_and_out_of_range(layers, message):
    with pytest.raises(ValueError, match=message):
        SparseAttentionQuantConfig(enable_a8c4=True, fp8_decode_layer_ids=layers).validate(make_config())


def test_fp8_decode_layer_ids_require_a8c4():
    with pytest.raises(ValueError, match="requires enable_a8c4"):
        SparseAttentionQuantConfig(fp8_decode_layer_ids=(0,)).validate(make_config())


@pytest.mark.parametrize("pp_size,nnodes", [(2, 1), (4, 1), (2, 2), (1, 2)])
def test_pipeline_and_multi_node_configs_are_supported(pp_size, nnodes):
    config = make_config()
    config.parallel_config.pipeline_parallel_size = pp_size
    config.parallel_config.nnodes = nnodes
    with patch("vllm_ascend.ascend_config.is_950", return_value=True):
        SparseAttentionQuantConfig(enable_a8c4=True).validate(config)


@pytest.mark.parametrize("field", ["prefill_context_parallel_size", "decode_context_parallel_size"])
def test_context_parallelism_is_rejected(field):
    config = make_config()
    setattr(config.parallel_config, field, 2)
    with (
        patch("vllm_ascend.ascend_config.is_950", return_value=True),
        pytest.raises(ValueError, match="context parallelism"),
    ):
        SparseAttentionQuantConfig(enable_a8c4=True).validate(config)


def make_transfer(prefill_tp=4, decode_tp=4, connector="MooncakeConnectorV1"):
    topology = {
        "prefill": {"tp_size": prefill_tp, "pp_size": 2, "dp_size": 1},
        "decode": {"tp_size": decode_tp, "pp_size": 1, "dp_size": 4},
    }
    return SimpleNamespace(
        kv_connector=connector, get_from_extra_config=lambda key, default: topology.get(key, default)
    )


@pytest.mark.parametrize("pp_size,nnodes", [(2, 1), (1, 2)])
def test_mooncake_pd_config_is_supported(pp_size, nnodes):
    config = make_config()
    config.parallel_config.pipeline_parallel_size = pp_size
    config.parallel_config.nnodes = nnodes
    config.kv_transfer_config = make_transfer()
    with patch("vllm_ascend.ascend_config.is_950", return_value=True):
        SparseAttentionQuantConfig(enable_a8c4=True).validate(config)


@pytest.mark.parametrize("prefill_tp,decode_tp", [(4, 8), (8, 4), (None, None), (0, 0)])
def test_pd_requires_matching_tp_sizes(prefill_tp, decode_tp):
    config = make_config()
    config.kv_transfer_config = make_transfer(prefill_tp, decode_tp)
    with patch("vllm_ascend.ascend_config.is_950", return_value=True), pytest.raises(ValueError, match="matching"):
        SparseAttentionQuantConfig(enable_a8c4=True).validate(config)


def test_connector_without_full_page_contract_is_rejected():
    config = make_config()
    config.kv_transfer_config = make_transfer(connector="MooncakeConnectorV2")
    with patch("vllm_ascend.ascend_config.is_950", return_value=True), pytest.raises(ValueError, match="full-page"):
        SparseAttentionQuantConfig(enable_a8c4=True).validate(config)


@pytest.mark.parametrize(
    "hardware,architecture,dtype",
    [
        (False, "MiniMaxM3SparseForCausalLM", "fp8"),
        (True, "OtherModel", "fp8"),
        (True, "MiniMaxM3SparseForCausalLM", "auto"),
    ],
)
def test_unsupported_device_model_or_cache_is_rejected(hardware, architecture, dtype):
    config = make_config()
    config.model_config.hf_config.architectures = [architecture]
    config.cache_config.cache_dtype = dtype
    with patch("vllm_ascend.ascend_config.is_950", return_value=hardware), pytest.raises(ValueError):
        SparseAttentionQuantConfig(enable_a8c4=True).validate(config)

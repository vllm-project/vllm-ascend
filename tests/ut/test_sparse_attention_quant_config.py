# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.ascend_config import AscendConfig, SparseAttentionQuantConfig, draft_config_context


def make_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"])),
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
    config.additional_config = {"sparse_attention_quant_config": {"enable_a8c4": True}}
    with draft_config_context():
        assert not SparseAttentionQuantConfig.from_vllm_config(config).enable_a8c4
    assert SparseAttentionQuantConfig.from_vllm_config(config).enable_a8c4
    assert config.additional_config["sparse_attention_quant_config"]["enable_a8c4"]


def test_typed_draft_config_masks_a8c4_before_validation():
    config = AscendConfig(sparse_kv_offload_config={}, sparse_attention_quant_config={"enable_a8c4": True})

    # Stop at the next validator after observing the effective sparse config,
    # so this regression does not depend on unrelated full VllmConfig fields.
    class ValidationReached(Exception):
        pass

    def observe(sparse_config, vllm_config):
        assert not sparse_config.enable_a8c4
        raise ValidationReached

    with (
        draft_config_context(),
        patch.object(SparseAttentionQuantConfig, "validate", observe),
        pytest.raises(ValidationReached),
    ):
        config.derive_and_validate(make_config())

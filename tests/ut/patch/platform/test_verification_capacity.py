# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
import importlib.util
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from vllm.config import CUDAGraphMode

from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig
from vllm_ascend.patch.platform import patch_verification_capacity as capacity


@pytest.fixture
def config():
    target = NS(
        architecture="KimiK31ForConditionalGeneration",
        max_model_len=4096,
        hf_text_config=NS(max_position_embeddings=4096),
        enforce_eager=False,
        original_max_model_len=4096,
    )
    draft = NS(max_model_len=4096, hf_text_config=NS(max_position_embeddings=4096))
    with patch("vllm_ascend.ascend_config.get_ascend_config") as ascend:
        ascend.return_value.finegrained_tp_config.requires_graph.return_value = True
        scheduler_config = Mock(spec=RecomputeSchedulerConfig, async_scheduling=True)
        scheduler_config.public_max_model_len = None
        scheduler_config.decode_verification_capacity = None
        yield NS(
            model_config=target,
            scheduler_config=scheduler_config,
            cache_config=NS(enable_prefix_caching=False, mamba_block_size=4096, block_size=768),
            speculative_config=NS(
                method="dspark",
                num_speculative_tokens=3,
                draft_model_config=draft,
                max_model_len=None,
                enable_adaptive_verification=False,
            ),
            compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
            parallel_config=NS(data_parallel_size=2, pipeline_parallel_size=1),
            kv_transfer_config=NS(kv_role="kv_consumer", is_kv_consumer=True, is_kv_producer=False),
        )


def test_internal_capacity_keeps_public_limit_without_position_headroom(config):
    assert capacity.compute_verification_capacity(config) == 4102
    capacity.reserve_verification_capacity(config)

    # The target and draft declare 4096 positions; the verification tail is
    # still admitted and its RoPE lookup is clamped separately.
    assert config.model_config.max_model_len == 4608
    assert config.speculative_config.draft_model_config.max_model_len == 4608
    assert config.cache_config.mamba_block_size == 4608
    assert config.scheduler_config.public_max_model_len == 4096
    assert config.scheduler_config.decode_verification_capacity == 4102
    # Reserving twice is idempotent.
    capacity.reserve_verification_capacity(config)
    assert config.scheduler_config.decode_verification_capacity == 4102


def test_rejection_reserve(config):
    # The async scheduler skips when computed + 2 - placeholders >= limit.
    # The last eligible step has four pending placeholders and computed=4097.
    computed = 4096 + 4 - 3
    assert capacity.compute_verification_capacity(config) == computed + 4 + 1
    config.scheduler_config.async_scheduling = False
    assert capacity.compute_verification_capacity(config) == 4099


def test_prefix_caching_keeps_its_mamba_granularity(config):
    config.cache_config.enable_prefix_caching = True
    config.cache_config.mamba_block_size = 768
    capacity.reserve_verification_capacity(config)
    assert config.cache_config.mamba_block_size == 768
    assert config.model_config.max_model_len == 4608
    assert config.scheduler_config.decode_verification_capacity == 4102


@pytest.mark.parametrize(
    "change",
    [
        lambda c: setattr(c, "kv_transfer_config", None),
        lambda c: c.kv_transfer_config.__setattr__("kv_role", "kv_producer"),
        lambda c: c.speculative_config.__setattr__("num_speculative_tokens", 0),
        lambda c: c.parallel_config.__setattr__("data_parallel_size", 1),
        lambda c: c.parallel_config.__setattr__("pipeline_parallel_size", 2),
        lambda c: c.model_config.__setattr__("enforce_eager", True),
        lambda c: c.model_config.__setattr__("original_max_model_len", -1),
        lambda c: c.speculative_config.__setattr__("enable_adaptive_verification", True),
        lambda c: c.compilation_config.__setattr__("cudagraph_mode", CUDAGraphMode.NONE),
        lambda c: setattr(c, "scheduler_config", NS(async_scheduling=True)),
    ],
)
def test_capacity_is_not_enabled_outside_the_decode_graph_contract(config, change, monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.ascend_config.get_ascend_config",
        lambda: NS(finegrained_tp_config=NS(requires_graph=lambda _config: True)),
    )
    change(config)
    assert capacity.compute_verification_capacity(config) is None


def test_capacity_requires_graph_only_fine_grained_tp(config, monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.ascend_config.get_ascend_config",
        lambda: NS(finegrained_tp_config=NS(requires_graph=lambda _config: False)),
    )
    assert capacity.compute_verification_capacity(config) is None


@pytest.mark.parametrize("method", ["eagle", "mtp", "dflash", "standalone_ar"])
def test_capacity_does_not_depend_on_speculative_method(config, method):
    config.speculative_config.method = method
    assert capacity.compute_verification_capacity(config) == 4102


@pytest.mark.parametrize("architecture", ["Qwen3MoeForCausalLM", "DeepseekV3ForCausalLM", "Glm4MoeForCausalLM"])
def test_capacity_does_not_depend_on_model_architecture(config, architecture):
    config.model_config.architecture = architecture
    assert capacity.compute_verification_capacity(config) == 4102


def test_renderer_entry_guard_is_reverted():
    # #27480 must not be restored: graph-only fine-grained TP should not make
    # the API reject a request for using the full public context.
    assert importlib.util.find_spec("vllm_ascend.patch.platform.patch_token_budget") is None

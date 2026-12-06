# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# ruff: noqa: E402
"""Dispatch contract of ``AscendKVCacheConfigBuilder``.

Locks the grouping precedence (GLM-Next, Qwen4-Exp MTP, Ascend shared-tuple
layouts, Kimi-K3 DSpark, then vLLM's generic grouping) and the TurboQuant pool
accounting, all of which now live in the builder rather than in a monkey patch.
"""

import unittest`nfrom types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

pytest.importorskip(
    "vllm.v1.core.kv_cache_config_builder",
    reason="the pluggable KV cache builder requires the v0.33.0 lane or newer",
)

import torch
from vllm.config import KVTransferConfig
from vllm.v1.core import kv_cache_config_builder as upstream_builder_module
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core import kv_cache_config_builder as builder_module
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMLAAttentionSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendSlidingWindowMLASpec,
    register_ascend_kv_cache_specs,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import (
    SLOT_BYTES,
    TURBOQUANT_CACHE_DTYPE,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache as tq_cache
from vllm_ascend.utils import vllm_version_is


@pytest.fixture(autouse=True)
def registered_specs():
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()


def make_runtime():
    return SimpleNamespace(
        model_config=SimpleNamespace(supports_kv_cache_grouping=False, hf_config=SimpleNamespace(model_type="qwen3")),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
    )


def generic_specs():
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    return {"layer.a": spec, "layer.b": spec}


def builder_inputs(specs):
    return specs if vllm_version_is("0.34.0") else make_layer_cache_configs(specs)


def test_kimi_k31_grouping_precedes_generic_hybrid_promotion(monkeypatch):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = "kimi_k31"
    runtime.scheduler_config.disable_hybrid_kv_cache_manager = True
    specs = generic_specs()
    paired = Mock(side_effect=ValueError("Paired SFA cache requires the hybrid KV cache manager."))
    promote = Mock()
    monkeypatch.setattr(builder_module, "paired_sfa_cache_groups", paired)
    monkeypatch.setattr(builder_module, "unify_hybrid_kv_cache_specs", promote)
    inputs = builder_inputs(specs)
    with pytest.raises(ValueError, match="requires the hybrid KV cache manager"):
        AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    expected_kwargs = {} if vllm_version_is("0.34.0") else {"layer_configs": inputs}
    paired.assert_called_once_with(runtime, specs, **expected_kwargs)
    promote.assert_not_called()


def test_kimi_k31_builder_uses_paired_grouping_and_pool_accounting(monkeypatch):
    runtime = make_runtime()
    runtime.model_config.hf_config.model_type = "kimi_k31"
    specs = generic_specs()
    groups = [KVCacheGroupSpec(["layer.a"], specs["layer.a"])]
    paired = Mock(return_value=groups)
    pool = Mock(return_value=14487552)
    monkeypatch.setattr(builder_module, "paired_sfa_cache_groups", paired)
    monkeypatch.setattr(builder_module, "paired_sfa_pool_bytes", pool)
    builder = AscendKVCacheConfigBuilder()
    inputs = builder_inputs(specs)
    resolved = builder.get_kv_cache_groups(runtime, inputs)
    expected_kwargs = {} if vllm_version_is("0.34.0") else {"layer_configs": inputs}
    paired.assert_called_once_with(runtime, specs, **expected_kwargs)
    if vllm_version_is("0.34.0"):
        assert resolved is groups
    else:
        assert [get_group_layer_layouts(group) for group in resolved] == [{"layer.a": specs["layer.a"]}]
    assert builder._get_pool_bytes_per_block(runtime, resolved) == 14487552
    pool.assert_called_once_with(groups)


@pytest.mark.parametrize("draft_sharded", [True, False])
def test_kimi_grouping_requires_matching_dcp_layout(draft_sharded):
    target = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    draft = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, dcp_sharded=draft_sharded
    )
    state = MambaSpec(block_size=16, shapes=((32, 16),), dtypes=(torch.bfloat16,))
    assert target.page_size_bytes == draft.page_size_bytes == state.page_size_bytes
    specs = {
        "language_model.model.layers.0.attn": target,
        "language_model.model.layers.1.state": state,
        "model.layers.0.attn": draft,
    }
    groups = builder_module._get_kimi_k3_dspark_mixed_kv_cache_groups(specs)
    if draft_sharded:
        assert groups is not None
        assert set(groups[0].layer_names) == {"language_model.model.layers.0.attn", "model.layers.0.attn"}
    else:
        assert groups is None


def test_generic_uniform_spec_falls_back_to_default_grouping():
    runtime = make_runtime()
    specs = builder_inputs(generic_specs())
    result = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, specs)
    expected = DefaultKVCacheConfigBuilder().get_kv_cache_groups(runtime, specs)
    assert result == expected
    assert len(result) == 1
    assert set(result[0].layer_names) == {"layer.a", "layer.b"}


@pytest.mark.parametrize(
    ("backend", "supported_backends", "error"),
    [
        ("memcache", ("memcache",), None),
        ("mooncake", ("memcache", "mooncake"), None),
        ("mooncake", ("memcache",), "requires the memcache backend"),
        ("memcache", None, "requires an explicitly supported backend"),
    ],
)
def test_layerwise_offload_budget_uses_one_block_backing(monkeypatch, backend, supported_backends, error):
    runtime = make_runtime()
    runtime.model_config.hf_text_config = SimpleNamespace(model_type="test_cache_reuse_model")
    runtime.cache_config = SimpleNamespace(
        num_gpu_blocks_override=None,
        prefix_cache_retention_interval=0,
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
    )
    runtime.model_config.get_total_num_hidden_layers = lambda: 4
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"backend": backend, "use_layerwise": True, "layerwise_num_shared_buffers": 1},
    )
    builder = AscendKVCacheConfigBuilder()
    spec = generic_specs()["layer.a"]
    layers = {f"model.layers.{layer}.attn": spec for layer in range(4)}
    if vllm_version_is("0.34.0"):
        groups = [KVCacheGroupSpec(list(layers), spec)]
    else:
        from vllm.v1.kv_cache_interface import KVCacheGroup

        groups = [KVCacheGroup.from_layers(make_layer_cache_configs(layers))]
    rules = {FullAttentionSpec: True}
    kwargs = {} if supported_backends is None else {"supported_backends": supported_backends}
    policy = cache_planner.CacheReusePolicy(spec_reuse_rules=rules, **kwargs)
    monkeypatch.setattr(builder_module, "get_cache_reuse_policy", lambda _: policy)
    monkeypatch.setattr(cache_planner, "get_cache_reuse_policy", lambda _: policy)

    if error is not None:
        with pytest.raises(ValueError, match=error):
            builder._get_pool_bytes_per_block(runtime, groups)
        return

    backing_bytes_per_block = builder._get_pool_bytes_per_block(runtime, groups)
    assert backing_bytes_per_block is not None and backing_bytes_per_block == 2 * spec.page_size_bytes
    native_config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert native_config.num_blocks == 3
    assert get_layerwise_reuse_backing_bytes(native_config) == 3 * backing_bytes_per_block
    assert LAYERWISE_REUSE_BACKING_BYTES not in runtime.kv_transfer_config.kv_connector_extra_config


def test_glm_next_layout_takes_precedence_over_ascend_grouping(monkeypatch):
    specs = generic_specs()
    sentinel = [KVCacheGroupSpec(["layer.a"], specs["layer.a"])]
    glm_mock = Mock(return_value=sentinel)
    ascend_mock = Mock()
    monkeypatch.setattr(builder_module, "is_glm5_next_cache_spec", lambda spec: True)
    monkeypatch.setattr(builder_module, "get_glm5_next_kv_cache_groups", glm_mock)
    monkeypatch.setattr(builder_module, "group_and_unify_kv_cache_specs", ascend_mock)
    result = AscendKVCacheConfigBuilder().get_kv_cache_groups(make_runtime(), builder_inputs(specs))
    if vllm_version_is("0.34.0"):
        assert result is sentinel
    else:
        assert [get_group_layer_layouts(group) for group in result] == [{"layer.a": specs["layer.a"]}]
    ascend_mock.assert_not_called()


def test_ascend_layout_takes_precedence_over_kimi_dspark(monkeypatch):
    sentinel = [KVCacheGroupSpec(["tuple"], generic_specs()["layer.a"])]
    ascend_mock = Mock(return_value=sentinel)
    kimi_mock = Mock(return_value=None)
    monkeypatch.setattr(builder_module, "is_glm5_next_cache_spec", lambda spec: False)
    monkeypatch.setattr(builder_module, "is_deepseek_v41_cache", lambda spec: True)
    monkeypatch.setattr(builder_module, "group_cache_specs", Mock(return_value=[]))
    monkeypatch.setattr(builder_module, "make_cache_groups", ascend_mock)
    monkeypatch.setattr(builder_module, "group_layer_configs", ascend_mock)
    monkeypatch.setattr(builder_module, "_get_kimi_k3_dspark_mixed_kv_cache_groups", kimi_mock)
    assert AscendKVCacheConfigBuilder().get_kv_cache_groups(make_runtime(), builder_inputs(generic_specs())) is sentinel
    kimi_mock.assert_not_called()


def test_turboquant_groups_use_packed_pool_bytes():
    tq_spec = AscendSlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=SLOT_BYTES,
        dtype=torch.uint8,
        sliding_window=128,
        cache_dtype_str=TURBOQUANT_CACHE_DTYPE,
        model_version="deepseek_v4",
    )
    uniform = UniformTypeKVCacheSpecs.from_specs({"l0": tq_spec, "l1": tq_spec})
    groups = [KVCacheGroupSpec(layer_names=["l0", "l1"], kv_cache_spec=uniform)]
    builder = AscendKVCacheConfigBuilder()
    assert tq_cache.uses_turboquant_groups(groups)
    pool_bytes = builder._get_pool_bytes_per_block(make_runtime(), groups)
    assert pool_bytes == tq_cache.pool_bytes_per_block(groups)
    assert pool_bytes >= sum(spec.page_size_bytes for spec in uniform.kv_cache_specs.values())
    runtime = make_runtime()
    runtime.cache_config = SimpleNamespace(prefix_cache_retention_interval=4096)
    config = builder_module._get_kv_cache_config_deepseek_v4_main(runtime, groups, num_blocks=3)
    assert config.num_blocks == 3 and config.prefix_cache_retention_interval == 4096
    assert config.kv_cache_tensors == tq_cache.cache_config(groups, num_blocks=3)[1]


@pytest.mark.parametrize("override", [None, 11])
def test_core_applies_capacity_and_converges_worker_layouts(monkeypatch, override):
    builder = AscendKVCacheConfigBuilder()
    config = make_runtime()
    config.cache_config = SimpleNamespace(
        num_gpu_blocks_override=override, prefix_cache_retention_interval=None, enable_extensible_kv_cache=False
    )
    config.model_config.original_max_model_len = config.model_config.max_model_len = 16
    config.max_in_flight_tokens = config.model_config.max_model_len
    config.parallel_config = SimpleNamespace(tensor_parallel_size=1, decode_context_parallel_size=1)
    spec = LegacyMLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, model_version="deepseek_v4"
    )
    if vllm_version_is("0.34.0"):
        uniform = UniformTypeKVCacheSpecs.from_specs({"target": spec})
        groups = [KVCacheGroupSpec(["target"], uniform)]
        specs = {"target": uniform}
    else:
        from vllm.v1.kv_cache_interface import KVCacheGroup

        specs = make_layer_cache_configs({"target": spec})
        groups = [KVCacheGroup.from_layers(specs)]
    monkeypatch.setattr(upstream_builder_module, "get_kv_cache_config_builder", lambda _: builder)
    if hasattr(kv_cache_planning, "get_kv_cache_config_builder"):
        monkeypatch.setattr(kv_cache_planning, "get_kv_cache_config_builder", lambda _: builder)
    p = builder._get_pool_bytes_per_block(config, groups)
    results = kv_cache_planning.get_kv_cache_configs(config, [specs, specs], [100 * p, 80 * p], groups)
    expected_n = override if override is not None else 80
    expected = builder.get_kv_cache_config_from_groups(config, groups, expected_n)
    assert [result.num_blocks for result in results] == [expected_n, expected_n]
    assert all(result.kv_cache_tensors == expected.kv_cache_tensors for result in results)
    # A later materialization follows Core's current N without reapplying override.
    config.cache_config.num_gpu_blocks_override = 99
    replanned = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    assert replanned.num_blocks == 3
    assert {tensor.size for tensor in replanned.kv_cache_tensors} == {3 * p}


def _builder() -> AscendKVCacheConfigBuilder:
    # Skip __init__: the override under test does not read instance state,
    # and the parent constructor requires a populated VllmConfig.
    return AscendKVCacheConfigBuilder.__new__(AscendKVCacheConfigBuilder)


class TestPoolBytesDispatch(unittest.TestCase):
    """The three-branch dispatch of ``_get_pool_bytes_per_block``."""

    def _groups(self):
        return [MagicMock(), MagicMock()]

    def test_glm_layout_wins_and_short_circuits(self):
        builder = _builder()
        groups = self._groups()
        with (
            patch.object(builder_module, "_get_glm5_next_cache_layout", return_value=object()) as layout,
            patch.object(builder_module, "get_glm5_next_pool_bytes_per_block", return_value=4096) as glm_bytes,
            patch.object(builder_module, "get_qwen4_exp_pool_bytes_per_block", return_value=8192) as qwen_bytes,
            patch.object(
                builder_module.DefaultKVCacheConfigBuilder, "_get_pool_bytes_per_block", return_value=1024
            ) as default,
        ):
            self.assertEqual(builder._get_pool_bytes_per_block(MagicMock(), groups), 4096)
        layout.assert_called_once_with(groups)
        glm_bytes.assert_called_once_with(groups)
        qwen_bytes.assert_not_called()
        default.assert_not_called()

    def test_glm_byte_count_result_is_returned_verbatim(self):
        # When a GLM layout is detected, the GLM helper's return value is
        # forwarded without further filtering (including None).
        builder = _builder()
        groups = self._groups()
        with (
            patch.object(builder_module, "_get_glm5_next_cache_layout", return_value=object()),
            patch.object(builder_module, "get_glm5_next_pool_bytes_per_block", return_value=None),
            patch.object(builder_module, "get_qwen4_exp_pool_bytes_per_block", return_value=8192) as qwen_bytes,
            patch.object(builder_module.DefaultKVCacheConfigBuilder, "_get_pool_bytes_per_block", return_value=1024),
        ):
            self.assertIsNone(builder._get_pool_bytes_per_block(MagicMock(), groups))
        qwen_bytes.assert_not_called()

    def test_qwen_layout_used_when_glm_layout_absent(self):
        builder = _builder()
        groups = self._groups()
        with (
            patch.object(builder_module, "_get_glm5_next_cache_layout", return_value=None),
            patch.object(builder_module, "get_glm5_next_pool_bytes_per_block", return_value=4096) as glm_bytes,
            patch.object(builder_module, "get_qwen4_exp_pool_bytes_per_block", return_value=1234) as qwen_bytes,
            patch.object(
                builder_module.DefaultKVCacheConfigBuilder, "_get_pool_bytes_per_block", return_value=1024
            ) as default,
        ):
            self.assertEqual(builder._get_pool_bytes_per_block(MagicMock(), groups), 1234)
        glm_bytes.assert_not_called()
        qwen_bytes.assert_called_once_with(groups)
        default.assert_not_called()

    def test_default_fallback_when_no_model_layout_matches(self):
        builder = _builder()
        groups = self._groups()
        vllm_config = MagicMock()
        with (
            patch.object(builder_module, "_get_glm5_next_cache_layout", return_value=None),
            patch.object(builder_module, "get_qwen4_exp_pool_bytes_per_block", return_value=None),
            patch.object(
                builder_module.DefaultKVCacheConfigBuilder, "_get_pool_bytes_per_block", return_value=777
            ) as default,
        ):
            self.assertEqual(builder._get_pool_bytes_per_block(vllm_config, groups), 777)
        default.assert_called_once_with(vllm_config, groups)

    def test_empty_groups_still_dispatch_through_glm_check_first(self):
        # Even with no groups the GLM layout probe runs first.
        builder = _builder()
        with (
            patch.object(builder_module, "_get_glm5_next_cache_layout", return_value=object()) as layout,
            patch.object(builder_module, "get_glm5_next_pool_bytes_per_block", return_value=2048),
            patch.object(builder_module, "get_qwen4_exp_pool_bytes_per_block", return_value=4096) as qwen_bytes,
        ):
            self.assertEqual(builder._get_pool_bytes_per_block(MagicMock(), []), 2048)
        layout.assert_called_once_with([])
        qwen_bytes.assert_not_called()

    def test_subclass_relationship(self):
        self.assertTrue(issubclass(AscendKVCacheConfigBuilder, builder_module.DefaultKVCacheConfigBuilder))


class TestDispatchPrecedenceMatrix(unittest.TestCase):
    """Exhaustive (glm_layout, qwen_bytes) -> source matrix."""

    def _run(self, glm_layout, qwen_bytes):
        builder = _builder()
        with (
            patch.object(builder_module, "_get_glm5_next_cache_layout", return_value=glm_layout),
            patch.object(builder_module, "get_glm5_next_pool_bytes_per_block", return_value=111),
            patch.object(builder_module, "get_qwen4_exp_pool_bytes_per_block", return_value=qwen_bytes),
            patch.object(builder_module.DefaultKVCacheConfigBuilder, "_get_pool_bytes_per_block", return_value=222),
        ):
            result = builder._get_pool_bytes_per_block(MagicMock(), [MagicMock()])
        # Distinct sentinel values make the source observable: the qwen helper
        # is probed in the default-fallback branch as well, so "was it called"
        # is not a reliable branch marker.
        if result == 111:
            source = "glm"
        elif result == 222:
            source = "default"
        else:
            source = "qwen"
        return result, source

    def test_glm_layout_present(self):
        result, source = self._run(object(), 333)
        self.assertEqual((result, source), (111, "glm"))

    def test_only_qwen_layout(self):
        result, source = self._run(None, 333)
        self.assertEqual((result, source), (333, "qwen"))

    def test_qwen_returns_none_falls_to_default(self):
        result, source = self._run(None, None)
        self.assertEqual((result, source), (222, "default"))

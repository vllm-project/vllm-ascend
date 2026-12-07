# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi sliding drafts share the allocator without sharing target ownership."""

from dataclasses import dataclass, replace
from math import lcm
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from tests.ut.core.test_paired_sfa_cache import make_config, make_specs
from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec
from vllm_ascend.models.kimi_k3 import paired_sfa_cache
from vllm_ascend.models.kimi_k3.paired_sfa_cache import (
    paired_sfa_cache_config,
    paired_sfa_cache_groups,
    paired_sfa_pool_bytes,
)


@dataclass(frozen=True, kw_only=True)
class DraftWindowSpec(SlidingWindowSpec):
    """Represent the spec-owned draft role on either cache API's layouts."""

    is_draft: bool = True


@dataclass(frozen=True)
class LayerCacheConfig:
    spec: KVCacheSpec
    is_draft: bool


def window_config(target_block=12288, *, dcp=1):
    config = make_config()
    config.model_config.max_model_len = 143360
    config.max_in_flight_tokens = 128
    config.parallel_config = SimpleNamespace(decode_context_parallel_size=dcp)
    target = {
        name: replace(spec, block_size=target_block, page_size_padded=target_block * 656)
        if isinstance(spec, MambaSpec)
        else replace(spec, block_size=target_block)
        for name, spec in make_specs().items()
    }
    return config, target


def window_spec(**overrides):
    kwargs = dict(
        block_size=128,
        num_kv_heads=16,
        head_size=64,
        dtype=torch.bfloat16,
        sliding_window=2048,
        extra_retained_tokens=3,
        is_draft=True,
        dcp_sharded=False,
    )
    return DraftWindowSpec(**(kwargs | overrides))


@pytest.mark.parametrize(
    ("target_block", "dtype", "expected_block"),
    [
        (1536, torch.bfloat16, 128),
        (3072, torch.bfloat16, 384),
        (12288, torch.bfloat16, 1536),
        (12288, torch.float32, 768),
    ],
)
@pytest.mark.parametrize("draft_sharded", [False, True])
def test_window_owns_its_group_and_fits_target_page(target_block, dtype, expected_block, draft_sharded):
    config, target = window_config(target_block)
    original = window_spec(dtype=dtype, dcp_sharded=draft_sharded)
    name = "model.layers.93.attn"
    inputs = target | {name: original}
    before = inputs.copy()
    target_groups = paired_sfa_cache_groups(config, target)

    groups = paired_sfa_cache_groups(config, inputs)

    assert groups[:-1] == target_groups
    assert inputs == before
    assert groups[-1].layer_names == [name]
    resized = groups[-1].kv_cache_spec.kv_cache_specs[name]
    assert isinstance(resized, SlidingWindowSpec)
    assert resized.block_size == expected_block
    assert resized.block_size % original.block_size == 0
    assert lcm(target_block, resized.block_size) == target_block
    assert resized.page_size_bytes <= target_block * 656
    assert resized.page_size_padded is None
    assert resized.sliding_window == original.sliding_window
    assert resized.extra_retained_tokens == original.extra_retained_tokens
    assert resized.dcp_sharded == original.dcp_sharded


@pytest.mark.parametrize("dcp", [1, 8])
def test_five_layer_window_uses_native_pages_and_one_shared_pool(dcp):
    config, target = window_config(dcp=dcp)
    draft = {f"model.layers.{layer}.attn": window_spec() for layer in range(93, 98)}
    groups = paired_sfa_cache_groups(config, target | draft)
    target_groups = paired_sfa_cache_groups(config, target)
    assert [len(group.layer_names) for group in groups] == [48, 23, 23, 23, 5]
    assert groups[:-1] == target_groups
    assert paired_sfa_pool_bytes(groups) == paired_sfa_pool_bytes(target_groups) + 5 * 6 * 1024**2
    plan = paired_sfa_cache_config(config, groups, num_blocks=65)
    assert not getattr(plan, "independent_pool_ranges", {})
    assert {plan.num_blocks_of(tensor) for tensor in plan.kv_cache_tensors} == {65}
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {65 * paired_sfa_pool_bytes(groups)}
    for tensor in plan.kv_cache_tensors:
        assert tensor.offset + len(tensor.layers) * tensor.layer_stride <= tensor.size
    for original, resized in zip(draft.values(), groups[-1].kv_cache_spec.kv_cache_specs.values(), strict=True):
        assert original.block_size == 128
        assert resized.block_size // original.block_size == 12
        assert lcm(12288 * dcp, resized.block_size) == 12288 * dcp


def test_window_peak_reservation_falls_from_nineteen_blocks_to_three():
    config, target = window_config()
    original = window_spec()
    groups = paired_sfa_cache_groups(config, target | {"model.layers.93.attn": original})
    resized = groups[-1].kv_cache_spec.kv_cache_specs["model.layers.93.attn"]
    assert original.max_memory_usage_bytes(config) // original.page_size_bytes == 19
    assert resized.max_memory_usage_bytes(config) // resized.page_size_bytes == 3


def test_window_drops_inherited_target_padding_without_mutating_input():
    config, target = window_config()
    original = window_spec(page_size_padded=12288 * 656)
    groups = paired_sfa_cache_groups(config, target | {"model.layers.93.attn": original})
    resized = groups[-1].kv_cache_spec.kv_cache_specs["model.layers.93.attn"]
    assert original.page_size_padded == 12288 * 656
    assert resized.block_size == 1536
    assert resized.page_size_padded is None
    assert resized.page_size_bytes == 6 * 1024**2


def test_different_window_geometry_keeps_separate_block_tables():
    config, target = window_config()
    draft = {
        "model.layers.93.attn": window_spec(),
        "model.layers.94.attn": window_spec(num_kv_heads=8),
        "model.layers.95.attn": window_spec(sliding_window=4096),
    }
    groups = paired_sfa_cache_groups(config, target | draft)
    assert [len(group.layer_names) for group in groups] == [48, 23, 23, 23, 1, 1, 1]
    assert [group.kv_cache_spec.block_size for group in groups[4:]] == [1536, 3072, 1536]


def test_one_kernel_page_larger_than_target_is_not_shrunk_or_padded():
    config, target = window_config(target_block=1536)
    original = window_spec(num_kv_heads=64)
    groups = paired_sfa_cache_groups(config, target | {"model.layers.93.attn": original})
    resized = groups[-1].kv_cache_spec.kv_cache_specs["model.layers.93.attn"]
    assert resized == original
    assert groups[0].kv_cache_spec.block_size == 1536


@pytest.mark.parametrize("reported_version", ["0.34.0", "0.34.1", "0.35.0"])
def test_spec_owned_window_sizing_is_independent_of_version(monkeypatch, reported_version):
    config, target = window_config()
    name = "model.layers.93.attn"
    original = window_spec()
    monkeypatch.setattr(paired_sfa_cache, "vllm_version_is", lambda version: version == reported_version)

    groups = paired_sfa_cache_groups(config, target | {name: original})

    resized = groups[-1].kv_cache_spec.kv_cache_specs[name]
    assert groups[-1].layer_names == [name]
    assert resized.block_size == 1536
    assert resized.sliding_window == original.sliding_window
    assert original.block_size == 128


def test_layer_config_window_policy_is_not_rewritten(monkeypatch):
    config, target = window_config()
    name = "model.layers.93.attn"
    original = window_spec()
    specs = target | {name: original}
    layer_configs = {key: LayerCacheConfig(spec, key == name) for key, spec in specs.items()}
    # The native manager supplies coverage independently of spec geometry.
    # Stub this API plumbing so the contract also runs on released vLLM.
    native_group = Mock()
    native_group.max_num_blocks_per_req.return_value = 12
    monkeypatch.setattr(
        paired_sfa_cache,
        "KVCacheGroup",
        SimpleNamespace(from_layers=Mock(return_value=native_group)),
        raising=False,
    )

    groups = paired_sfa_cache_groups(config, specs, layer_configs=layer_configs)

    assert groups[:-1] == paired_sfa_cache_groups(config, target)
    assert groups[-1].layer_names == [name]
    assert groups[-1].kv_cache_spec.kv_cache_specs[name] is original
    assert specs[name] is original
    assert original.block_size == 128
    assert layer_configs[name].spec is original

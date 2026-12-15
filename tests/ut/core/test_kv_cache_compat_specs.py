# SPDX-License-Identifier: Apache-2.0
"""Group layout reads across the vLLM versions around ``KVCacheGroup.distinct_specs``."""

from dataclasses import replace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kvi

from tests.ut.kv_cache_config_utils import pipeline_stage
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.core.kv_cache_compat import (
    KV_CACHE_PLANNED_ACROSS_STAGES,
    get_group_layer_layouts,
    get_group_layout,
    get_group_specs,
    get_max_stage_bytes_per_block,
    get_whole_group_specs,
    legacy_group_view,
)
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="native KV cache groups require the main lane")


def _attention(head_size: int) -> kvi.AttentionSpec:
    return kvi.AttentionSpec(block_size=16, num_kv_heads=1, head_size=head_size, dtype=torch.float32)


def _mixed_group() -> kvi.KVCacheGroup:
    """A group of three attention layers with two layouts."""
    layers = make_layer_cache_configs({"l0": _attention(8), "l1": _attention(16), "l2": _attention(8)})
    return kvi.KVCacheGroup.from_layers(layers)


def _held(group: kvi.KVCacheGroup, *layer_names: str) -> kvi.KVCacheGroup:
    """`group` as seen by the pipeline stage that holds only `layer_names` of it."""
    return replace(group, kv_cache_specs={name: group.kv_cache_specs[name] for name in layer_names})


@pytest.fixture
def stage_local_groups(monkeypatch):
    """vLLM #71176: a group carries the layouts of the layers it holds, not of the whole model."""
    monkeypatch.delattr(kvi.KVCacheGroup, "distinct_specs", raising=False)


def test_group_specs_are_the_distinct_layouts_in_first_seen_order():
    group = _mixed_group()
    assert get_group_specs(group) == (_attention(8), _attention(16))
    assert get_group_specs(_held(group, "l1", "l2")) == (_attention(16), _attention(8))


@pytest.mark.skipif(KV_CACHE_PLANNED_ACROSS_STAGES, reason="vLLM #71176 removed KVCacheGroup.distinct_specs")
def test_group_specs_keep_the_layouts_vllm_carries_on_a_projected_group():
    group = _mixed_group()
    projected = replace(
        group,
        kv_cache_specs={"l0": group.kv_cache_specs["l0"]},
        unprojected_specs=group.distinct_specs,
    )
    assert get_group_specs(projected) == (_attention(8), _attention(16))


def test_group_specs_of_a_stage_local_group_cover_its_layers(stage_local_groups):
    group = _mixed_group()
    assert get_group_specs(_held(group, "l0", "l2")) == (_attention(8),)
    assert get_group_specs(_held(group, "l1")) == (_attention(16),)
    assert get_group_specs(_held(group)) == ()


def test_whole_group_specs_come_from_the_planned_groups(stage_local_groups):
    group = _mixed_group()
    config = kvi.KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[_held(group, "l0", "l2")])
    # A config built outside planning holds the group as the stage does.
    assert get_whole_group_specs(config, 0) == (_attention(8),)
    config.global_kv_cache_groups = (group,)
    assert get_whole_group_specs(config, 0) == (_attention(8), _attention(16))


def test_group_layout_of_a_stage_local_group_describes_its_layers(stage_local_groups):
    group = _mixed_group()
    assert get_group_layout(_held(group, "l0", "l2")) == _attention(8)
    assert get_group_layer_layouts(legacy_group_view(_held(group))) == {}


def test_max_stage_bytes_per_block():
    stages = (pipeline_stage(64, {"a"}), pipeline_stage(96, {"b"}))
    config = kvi.KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[])
    assert get_max_stage_bytes_per_block(config) is None
    config.pipeline_stages = stages
    assert get_max_stage_bytes_per_block(config) == 96

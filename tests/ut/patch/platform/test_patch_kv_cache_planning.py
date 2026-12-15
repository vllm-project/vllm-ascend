# SPDX-License-Identifier: Apache-2.0
"""``patch_kv_cache_planning`` keeps builder-defined metadata on the scheduler's config."""

import sys
from functools import cached_property

import pytest
import vllm.v1.core.kv_cache_planning as planning
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.patch.platform import patch_kv_cache_planning


class _PlannedConfig(KVCacheConfig):
    """A config whose class declares a value that is not one of its fields."""

    @cached_property
    def declared_value(self) -> int:
        return 1


def _config() -> _PlannedConfig:
    return _PlannedConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[])


@pytest.fixture
def stage_planning(monkeypatch):
    """vLLM #71176 planning: the scheduler's config is built, not copied from a worker's."""
    scheduler_config, worker_config = _config(), _config()
    monkeypatch.setattr(
        planning,
        "plan_kv_cache",
        lambda *args, **kwargs: (scheduler_config, [worker_config]),
        raising=False,
    )
    engine_core = sys.modules.get("vllm.v1.engine.core")
    if engine_core is not None:
        monkeypatch.delattr(engine_core, "plan_kv_cache", raising=False)
    patch_kv_cache_planning.apply_patch()
    return scheduler_config, worker_config


def test_scheduler_config_carries_the_builder_attributes(stage_planning):
    scheduler_config, worker_config = stage_planning
    worker_config.kv_transfer_config = "transfer"
    worker_config.dspark_draft_only_group_ids = (0, 3)
    assert worker_config.declared_value == 1

    returned_scheduler, returned_workers = planning.plan_kv_cache(None)

    assert returned_scheduler is scheduler_config
    assert returned_workers == [worker_config]
    assert scheduler_config.kv_transfer_config == "transfer"
    assert scheduler_config.dspark_draft_only_group_ids == (0, 3)
    # A value the class declares, such as a cached property, describes that worker's groups.
    assert "declared_value" not in vars(scheduler_config)
    assert scheduler_config.declared_value == 1


def test_fields_of_the_scheduler_config_are_kept(stage_planning):
    """A field without a default is no class attribute, so ``dir`` alone would not protect it."""
    scheduler_config, worker_config = stage_planning
    tensors, groups = scheduler_config.kv_cache_tensors, scheduler_config.kv_cache_groups
    worker_config.num_blocks = 7
    worker_config.kv_cache_tensors = ["worker tensors"]
    worker_config.kv_cache_groups = ["worker groups"]

    planning.plan_kv_cache(None)

    assert scheduler_config.num_blocks == 4
    assert scheduler_config.kv_cache_tensors is tensors
    assert scheduler_config.kv_cache_groups is groups


def test_engine_core_resolves_the_patched_planner(stage_planning):
    # ``patch_engine_core`` has imported the module by now.
    engine_core = sys.modules.get("vllm.v1.engine.core")
    assert engine_core is not None
    assert engine_core.plan_kv_cache is planning.plan_kv_cache


def test_without_stage_planning_nothing_is_patched(monkeypatch):
    monkeypatch.delattr(planning, "plan_kv_cache", raising=False)

    patch_kv_cache_planning.apply_patch()

    assert not hasattr(planning, "plan_kv_cache")

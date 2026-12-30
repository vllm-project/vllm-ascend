from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.base import ECLookupResult
from vllm.distributed.ec_transfer.ec_connector.mooncake.scheduler import ECMooncakeScheduler
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.scheduler import Scheduler

import vllm_ascend.patch.platform.patch_ec_pool_budget  # noqa: F401
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import (
    AscendECMooncakeScheduler,
    AscendStoreLoadScheduler,
)


def _request(keys):
    features = []
    for index, key in enumerate(keys):
        position = SimpleNamespace(
            offset=2 * index,
            length=2,
            get_num_embeds=lambda: 2,
            get_embeds_indices_in_range=lambda start, end: (start, end),
        )
        features.append(SimpleNamespace(identifier=key, modality="image", mm_position=position))
    return SimpleNamespace(
        request_id="-".join(keys),
        mm_features=features,
        has_encoder_inputs=True,
        num_computed_tokens=0,
        ec_transfer_params=None,
        get_num_encoder_embeds=lambda index: 2,
    )


def _scheduler(pool_bytes=512, cache_rows=6, hits=()):
    connector_scheduler = object.__new__(AscendECMooncakeScheduler)
    connector_scheduler._pool_bytes = pool_bytes
    connector_scheduler._step_pool_sizes = {}
    connector_scheduler._is_producer = True
    connector_scheduler._cross_encoder_cache = True
    connector_scheduler._model_config = SimpleNamespace(dtype=torch.float32, multimodal_config=None)
    connector_scheduler._vllm_config = SimpleNamespace(
        model_config=connector_scheduler._model_config,
        ec_transfer_config=SimpleNamespace(mm_encoder_output_widths={"image": 4}),
    )
    loading = AscendStoreLoadScheduler(
        4096, connector_scheduler._describe_store_input, lambda expected: set(expected) & set(hits)
    )
    loading._pool_bytes = pool_bytes
    connector_scheduler._store_loading = loading
    manager = EncoderCacheManager(cache_rows)
    loading.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    engine = object.__new__(Scheduler)
    engine.encoder_cache_manager = manager
    engine.is_encoder_decoder = False
    engine.is_mm_encoder_only = True
    engine.scheduler_config = SimpleNamespace(disable_chunked_mm_input=False)
    engine.vllm_config = connector_scheduler._vllm_config
    engine.ec_connector = SimpleNamespace(
        _scheduler=connector_scheduler,
        lookup_cache_item=lambda key: ECLookupResult.MISS,
        get_cache_publication_rows=lambda request, index: None,
        prepare_encoder_inputs=lambda request, indices, blocked: loading.prepare(
            request, indices, blocked, reserve=manager.reserve_loads
        ),
    )
    return engine, connector_scheduler, manager


def _plan(engine, request):
    return engine._plan_encoder_inputs(request, 0, len(request.mm_features) * 2, 100, 0)


@pytest.mark.parametrize("pool_bytes,cache_rows,width,cost", [(512, 6, 4, 256), (2048, 4, 4, 256), (1024, 6, 32, 512)])
def test_selection_uses_smaller_pool_or_cache_budget_without_shrinking_cache(pool_bytes, cache_rows, width, cost):
    engine, connector, manager = _scheduler(pool_bytes, cache_rows)
    connector._vllm_config.ec_transfer_config.mm_encoder_output_widths["image"] = width
    result = _plan(engine, _request(["a", "b", "c"]))
    assert result[0] == [0, 1] and result[1] == 4
    assert manager.cache_size == cache_rows
    assert set(connector._step_pool_sizes) == {"a", "b"}
    assert sum(connector._step_pool_sizes.values()) == 2 * cost
    assert "can_allocate" not in vars(manager)


def test_get_and_encoding_share_step_budget_and_deferred_encoding_is_refunded():
    engine, connector, manager = _scheduler(hits=["hit", "later-hit"])
    result = _plan(engine, _request(["hit", "deferred-encode"]))
    assert result[0] == [] and result[1] == 0
    assert connector._step_pool_sizes == {"hit": 256}
    assert [spec.identifier for spec in connector._store_loading.metadata().values()] == ["hit"]
    local = _request(["local"])
    assert _plan(engine, local)[0] == [0]
    manager.allocate(local, 0)
    assert _plan(engine, _request(["later-hit"]))[1] == 0
    assert set(connector._store_loading._entries) == {"hit"}
    assert sum(connector._step_pool_sizes.values()) == 512
    # A new scheduling step uses total configured capacity, even with a prior GET pending.
    with patch.object(ECMooncakeScheduler, "build_connector_meta", return_value="dispatched"):
        assert connector.build_connector_meta(None) == "dispatched"
    assert _plan(engine, _request(["later-hit"]))[1] == 0
    assert set(connector._store_loading._entries) == {"hit", "later-hit"}
    assert connector._step_pool_sizes == {"later-hit": 256}


def test_step_budget_spans_requests_but_cache_hits_and_duplicate_inputs_are_not_charged_twice():
    engine, connector, manager = _scheduler(pool_bytes=256)
    cached = _request(["cached"])
    manager.allocate(cached, 0)
    assert _plan(engine, _request(["cached", "a", "a"]))[0] == [1]
    assert connector._step_pool_sizes == {"a": 256}
    assert _plan(engine, _request(["b"]))[0] == []
    assert "can_allocate" not in vars(manager)


def test_pool_admission_accounts_for_header_alignment_and_rejects_impossible_output():
    engine, connector, manager = _scheduler(pool_bytes=256)
    request = _request(["a"])
    # Two rows of width 32 occupy all 256 bytes: optional PUT header is omitted.
    connector._vllm_config.ec_transfer_config.mm_encoder_output_widths["image"] = 32
    assert _plan(engine, request)[0] == [0]
    connector._step_pool_sizes.clear()
    connector._vllm_config.ec_transfer_config.mm_encoder_output_widths["image"] = 33
    with pytest.raises(ValueError, match="increase ec_buffer_size"):
        _plan(engine, request)
    assert connector._step_pool_sizes == {} and "can_allocate" not in vars(manager)


def test_planning_error_restores_custom_manager_admission_and_step_budget():
    _, connector, manager = _scheduler()
    original = manager.can_allocate
    manager.can_allocate = original
    request = _request(["a"])

    def fail():
        assert manager.can_allocate(request, 0, 100, 0)
        raise RuntimeError("planning interrupted")

    with pytest.raises(RuntimeError, match="planning interrupted"):
        connector.plan_pool_inputs(manager, request, fail)
    assert manager.can_allocate is original and connector._step_pool_sizes == {}


@pytest.mark.parametrize("role", ["consumer", "none", "other"])
def test_other_roles_retain_core_cache_admission(role):
    engine, connector, manager = _scheduler(pool_bytes=256)
    connector._is_producer = False
    if role == "none":
        engine.ec_connector = None
    elif role == "other":
        engine.ec_connector._scheduler = SimpleNamespace(
            _is_producer=True, plan_pool_inputs=lambda *args: pytest.fail("other connector must not be intercepted")
        )
    assert _plan(engine, _request(["a", "b", "c"]))[0] == [0, 1, 2]
    assert connector._step_pool_sizes == {} and "can_allocate" not in vars(manager)

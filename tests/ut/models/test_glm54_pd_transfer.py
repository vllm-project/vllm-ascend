# SPDX-License-Identifier: Apache-2.0

import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparseDestinationCaches
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
from vllm_ascend.hisparse.binding import _bind_glm54_window_views
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("stride", [1, 3])
def test_window_addresses_round_trip(dtype, stride):
    spec = Glm54WindowCacheSpec(
        block_size=128,
        head_size=C8_ROW_BYTES,
        num_kv_heads=1,
        dtype=dtype,
        sliding_window=128,
        uses_packed_sfa_main_cache=True,
    )
    group = NS(role="default", kv_cache_spec=spec, kv_cache_specs={"window": spec}, layer_names=["window"])
    slab = torch.zeros((4 * stride, 1, 128, C8_ROW_BYTES), dtype=dtype)
    caches = {"window": slab[::stride]}
    context = {"window": NS()}
    _bind_glm54_window_views(NS(kv_cache_groups=[group]), caches, context)
    assert context["window"].hisparse_block_stride == stride
    assert caches["window"][0].shape[0] == 3 * stride + 1
    _HiSparseDestinationCaches._bind_indexer_caches(caches, [group], context)
    assert caches["window"][0].shape == (4, 128, 1, C8_ROW_BYTES)
    for page in range(4):
        assert caches["window"][0][page].data_ptr() == slab[page * stride].data_ptr()


@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_push_defers_draft_event_until_context_is_written(monkeypatch, method):
    monkeypatch.setattr(torch.npu, "Event", Mock())
    state = NS(
        metadata=NS(num_computed_tokens=128, num_scheduled_tokens=17),
        available_layers={},
        layers_to_send={},
        destinations={},
        error=None,
        start_time=time.monotonic(),
    )
    names = {"main": ("target", 26), "indexer": ("target", 26), "window": ("target", 54), method: ("draft", 26)}
    worker = NS(
        kv_transfer_config=NS(is_kv_producer=True),
        _reqs_send_state={"r": state},
        _prefilling_request_ids=["r"],
        _layer_index_by_name=names,
        _layer_names_by_index={i: [name for name in names if names[name] == i] for i in names.values()},
        _layer_indices=names,
        _shared_layer_indices={},
        _last_layer_index=None,
        _process_sending_requests=Mock(),
        delay_free=True,
        _send_completions=Mock(),
    )
    MooncakePushConnectorWorker.save_kv_layer(worker, "main")
    assert set(state.available_layers) == {"main", "indexer"}
    MooncakePushConnectorWorker.save_kv_layer(worker, "window")
    assert set(state.available_layers) == {"main", "indexer", "window"}
    worker._send_completions.assert_not_called()
    MooncakePushConnectorWorker.wait_for_save(worker)
    assert set(state.available_layers) == set(names)
    assert all(end == 145 for end, _ in state.available_layers.values())
    worker._send_completions.assert_called_once()

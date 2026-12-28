# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.models.qwen4_exp import hisparse_import
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.models.qwen4_exp.cache_config import qsa_resident_max_len
from vllm_ascend.utils import vllm_version_is


def test_native_pages_require_core_device_residency():
    transfer = NS(kv_connector="HiSparseConnector", kv_role="kv_consumer", kv_connector_extra_config={})
    config = NS(kv_transfer_config=transfer, model_config=NS(max_model_len=4096))
    assert qsa_resident_max_len(config) is None
    transfer.kv_connector_extra_config["qsa_resident_max_len"] = config.model_config.max_model_len
    if vllm_version_is("0.35.0"):
        with pytest.raises(NotImplementedError, match="HiSparseDeviceManager"):
            qsa_resident_max_len(config)
    else:
        assert qsa_resident_max_len(config) == config.model_config.max_model_len


def test_failed_refill_step_is_not_hidden_by_next_forward(monkeypatch):
    from vllm_ascend.models.qwen4_exp import hisparse_connector as connector_module

    # A cold interval needs the output check even with the LRU disabled.
    monkeypatch.setattr(connector_module, "qsa_cold_range", lambda _: (0, 96))
    monkeypatch.setattr(connector_module.AscendHiSparseConnectorWorker, "_init_dma", lambda self: None)
    monkeypatch.setattr(connector_module.AscendHiSparseConnectorWorker, "start_step", lambda *args, **kwargs: None)
    cls = connector_module.QSAHiSparseConnectorWorker
    worker = cls.__new__(cls)
    worker.vllm_config = NS()
    runtime = NS(host_pool=NS(), device="cpu")
    worker.cache_handles = [NS(runtime=runtime)]
    worker._init_dma()
    results = []
    connector = connector_module._QSARefillOutput(NS(transfer_results_taker=lambda: results.append), worker)
    worker.start_step(NS(qsa_imports={}), None, num_tokens=1)
    runtime.host_pool._qsa_refill_failed.fill_(1)
    failed_step = connector.transfer_results_taker()
    worker.start_step(NS(qsa_imports={}), None, num_tokens=1)
    next_step = connector.transfer_results_taker()
    with pytest.raises(RuntimeError, match="selected cold group"):
        failed_step(1)
    next_step(2)
    assert results == [1, 2]


def test_pull_skips_cold_pages_and_invalidates_only_the_reused_slot(monkeypatch):
    # C4 keeps two pages per block. The six middle pages stay on Host.
    layer = NS(qsa_kv_format=QSAKVCacheFormat.MXFP4_C4, _qsa_cold_range=(2, 8), _qsa_lru_groups=32)
    config = NS(compilation_config=NS(static_forward_context={"a": layer, "b": layer}))
    caches = [
        NS(
            view=NS(cache=torch.empty(8)),
            runtime=NS(device_group_index=i, host_pool=NS()),
            lane=i,
            queue=torch.full((3, 32), 42),
            host=torch.arange(12),
            device=torch.zeros(48, dtype=torch.long),
        )
        for i in range(2)
    ]
    worker = NS(
        vllm_config=config,
        cache_layer_names=("a", "b"),
        cache_handles=caches,
        host_num_blocks=12,
        residency=torch.empty(2, 3, 16),
        request_state_indices=torch.tensor([2, 0]),
    )

    def refill(host, pages, src, dst, start, end, stats):
        pages[dst] = host[src]

    monkeypatch.setattr(hisparse_import, "get_offload_views", lambda layer, cache: cache)
    monkeypatch.setattr(hisparse_import, "qsa_refill_pages", refill)
    host_ids = (4, 7, 3, 2, 5, 8, 6, 10, 1, 9)
    imports = {"new": (host_ids, ((2, 5, 1), (3, 6, 2)))}
    hisparse_import.restore_qsa_imports(worker, imports, ["other", "new"])

    for i, cache in enumerate(caches):
        assert cache.queue[0].eq(0).all() and cache.queue[1:].eq(42).all()
        assert cache.device.count_nonzero() == 4
        assert cache.device[torch.tensor([12, 15, 6, 9]) + i * 7].tolist() == [4, 7, 1, 9]

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

from tests.ut.distributed.ec_transfer.test_mooncake_async_store_get import pool_get as pool_get
from vllm_ascend.distributed import ec_transfer as ec_transfer_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import connector as connector_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import AscendECMooncakeConnector
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import (
    AscendECMooncakeScheduler,
)


def _producer_config():
    ec = ECTransferConfig(ec_connector="ECMooncakeConnector", ec_role="ec_producer", ec_buffer_size=512)
    ec.ec_connector_extra_config = {"cross_encoder_cache": True, "store_read_buffer_bytes": 512}
    ec.mm_encoder_output_widths = {"image": 4}
    return SimpleNamespace(
        ec_transfer_config=ec,
        lora_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, data_parallel_index=0
        ),
        model_config=SimpleNamespace(model="model", revision=None, dtype=torch.float32, multimodal_config=None),
    )


@pytest.mark.parametrize("kind", ["hit", "lookup_miss", "get_miss", "oversized"])
def test_pool_scheduler_loads_capacity_prefix_then_remaining_image(request, kind):
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler as core_scheduler
    from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeWorkerMetadata
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.request import Request

    executor, store, _, _, native, source, _, _ = request.getfixturevalue("pool_get")
    config = _producer_config()
    with patch.object(core_scheduler, "ensure_mooncake_available"):
        scheduler = AscendECMooncakeScheduler(config)
    scheduler._store_lookup_client = store.store_client
    native.batch_is_exist.side_effect = lambda keys: [
        int(kind != "lookup_miss" or not key.endswith(":b")) for key in keys
    ]
    if kind == "get_miss":
        original_get = native.batch_get_into.side_effect

        def get(keys, addresses, sizes):
            results = original_get(keys, addresses, sizes)
            return [-704 if key.endswith(":b") else size for key, size in zip(keys, results, strict=True)]

        native.batch_get_into.side_effect = get
    if kind == "oversized":
        describe = scheduler._store_loading._describe
        from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import TensorSpec

        scheduler._store_loading._describe = lambda req, i: (
            TensorSpec((2, 128), "torch.float32", 1024) if i == 1 else describe(req, i)
        )
    manager = EncoderCacheManager(4)
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import AscendECMooncakeConnector

    connector = object.__new__(AscendECMooncakeConnector)
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorBase

    ECConnectorBase.__init__(connector, config, ECConnectorRole.SCHEDULER)
    connector._scheduler = scheduler
    connector.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    connector.bind_encoder_cache_reservation(manager.reserve_loads)
    item = Request(
        "r",
        [1] * 6,
        SamplingParams(max_tokens=1),
        None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None, modality="image", identifier=key, mm_position=PlaceholderRange(offset=2 * i, length=2)
            )
            for i, key in enumerate(("a", "b", "c"))
        ],
    )
    try:
        assert "store_prefetch" not in config.ec_transfer_config.ec_connector_extra_config
        for input_ids, expected in [([0, 1], ["a", "b"]), ([2], ["c"])]:
            assert not connector.prepare_encoder_inputs(item, input_ids)
            assert all(manager.get_cached_num_encoder_embeds(item, i) is None for i in input_ids)
            loads = scheduler._store_loading.metadata()
            selected = expected if kind not in ("lookup_miss", "oversized") else [key for key in expected if key != "b"]
            assert [spec.identifier for spec in loads.values()] == selected
            queries = native.batch_is_exist.call_count
            if input_ids == [0, 1]:
                shared = Request("shared", [1] * 6, SamplingParams(max_tokens=1), None, mm_features=item.mm_features)
                assert not connector.prepare_encoder_inputs(shared, [0])
                assert not scheduler._store_loading.metadata()
                assert native.batch_is_exist.call_count == queries
                manager.free(shared)
                scheduler.request_finished(shared)
            for load_id, spec in loads.items():
                executor.submit(load_id, spec, "npu:0")
            for _, future in executor._loads.values():
                future.result(timeout=3)
            cache = {}
            failed, copied = executor.progress(cache)
            failed_ids = {load_id for load_id, spec in loads.items() if kind == "get_miss" and spec.identifier == "b"}
            assert failed == dict.fromkeys(failed_ids, False) and copied == set(loads) - failed_ids
            assert native.batch_is_exist.call_count == queries
            assert all(torch.equal(tensor, source) for tensor in cache.values())
            scheduler.update_connector_output(
                SimpleNamespace(
                    ec_connector_worker_meta=ECMooncakeWorkerMetadata(store_read_results=failed, store_copy_done=copied)
                )
            )
            assert not scheduler._store_loading.has_pending()
            for i in input_ids:
                expected_count = None if i == 1 and kind != "hit" else 2
                assert manager.get_cached_num_encoder_embeds(item, i) == expected_count
            assert connector.prepare_encoder_inputs(item, input_ids)
            manager.free(item)
        assert [len(call.args[0]) for call in native.batch_get_into.call_args_list] == (
            [1, 1] if kind in ("lookup_miss", "oversized") else [1, 1, 1]
        )
        assert manager.num_freeable_slots == 4
    finally:
        scheduler.request_finished(item)
        scheduler._store_lookup_client = None
        scheduler.close()


def test_explicit_cpu_prefetch_is_rejected_without_mutating_engine_config():
    config = _producer_config()
    from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig

    config.ec_transfer_config.ec_connector_extra_config["store_prefetch"] = False
    with pytest.raises(ValueError, match="prefetch was removed"):
        MooncakeECConfig.from_vllm_config(config)
    assert config.ec_transfer_config.ec_connector_extra_config["store_prefetch"] is False


def test_real_factory_resolves_ascend_worker_with_core_store_scheduler():
    from vllm.config import ECTransferConfig

    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import AscendECMooncakeScheduler

    with patch.object(ECConnectorFactory, "_registry", dict(ECConnectorFactory._registry)):
        ec_transfer_module._replace_mooncake_connector()
        config = ECTransferConfig(ec_connector="ECMooncakeConnector", ec_role="ec_producer")
        assert ECConnectorFactory.get_connector_class(config) is AscendECMooncakeConnector
        assert connector_module.AscendECMooncakeScheduler is AscendECMooncakeScheduler


def test_real_worker_constructs_without_a_core_cpu_loader():
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.distributed.ec_transfer.ec_connector.mooncake import worker as core_worker

    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import worker as ascend_worker

    config = _producer_config()
    with (
        patch.object(core_worker, "ensure_mooncake_available"),
        patch.object(ascend_worker, "ensure_mooncake_available"),
        patch.object(torch.npu, "current_device", return_value=0),
    ):
        connector = AscendECMooncakeConnector(config, ECConnectorRole.WORKER)
    worker = connector._worker
    try:
        assert worker._store_loader is None
        assert len(worker._store_config) == 5
        assert not hasattr(worker, "_async_store_get")
        with patch.object(worker, "_initialize_output_store", return_value=MagicMock()) as initialize:
            worker.start_services()
        initialize.assert_called_once()
        from vllm.distributed.ec_transfer.ec_connector.async_loading import ECAsyncLoadWorker

        assert isinstance(worker._store_loader, ECAsyncLoadWorker)
        assert worker._store_loader._loads == {}
    finally:
        connector.shutdown()

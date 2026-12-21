"""Regression tests for SFA PD transfer into SparseKVOffloadManager."""

import asyncio
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import msgspec
import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.distributed.kv_transfer.kv_connector.factory import (  # noqa: E402
    KVConnectorFactory,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole  # noqa: E402

from examples.disaggregated_prefill_v1 import (  # noqa: E402
    load_balance_proxy_layerwise_server_example as proxy_example,
)
from examples.disaggregated_prefill_v1.load_balance_proxy_layerwise_server_example import (  # noqa: E402
    get_api_request_ids,
)
from vllm_ascend.distributed.kv_transfer import register_connector  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector import (  # noqa: E402
    SfaRemoteD2HConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (  # noqa: E402
    DSparkContextDescriptor,
    DSparkContextReceiver,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (  # noqa: E402
    BATCH_KV_TRANSFER_PARAMS,
    MF_META_ACK,
    READ_READY_BATCH,
    SFAPD_PROTOCOL_VERSION,
    CopySfaTailDest,
    LayerMetadata,
    SendTask,
    SfaPDProducerReqMeta,
    get_external_request_id,
    infer_sfa_component_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.read_thread import (  # noqa: E402
    ConsumerReadState,
    MembPullReadThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import (  # noqa: E402
    METASERVER_MAX_RETRY_DELAY_SECONDS,
    METASERVER_MAX_TOTAL_RETRIES,
    METASERVER_RETRY_DELAY_SECONDS,
    SFAPDRD2HProducerScheduler,
    SFAPDRD2HScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.send_thread import (  # noqa: E402
    PD_READ_TIMEOUT_SECONDS,
    MembPullSendingThread,
    ProducerSendState,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker import (  # noqa: E402
    SFAPDRD2HConsumerWorker,
    SFAPDRD2HProducerWorker,
    _resolve_pd_read_timeout_s,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots import (  # noqa: E402
    CopySfaTopkSlotAllocator,
)
from vllm_ascend.distributed.kv_transfer.utils.memfabric_transfer_engine import (  # noqa: E402
    BACKEND_MEMFABRIC,
)


@pytest.mark.parametrize("device_id", [0, 1, 3])
def test_send_thread_uses_worker_device(device_id):
    state = ProducerSendState(
        last_layer_idx=0,
        layer_metadata={},
        p_session="test-session",
        main_group_idx=0,
        indexer_group_idx=0,
        block_sizes=(),
        layer_storage_slots={},
    )
    thread = MembPullSendingThread(ready_event=threading.Event(), state=state, device_id=device_id)
    thread._stopped = True
    module = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.send_thread"
    with patch(f"{module}.torch.npu.set_device") as set_device:
        thread.start()
        thread.join(timeout=5)

        assert not thread.is_alive()
        set_device.assert_called_once_with(device_id)
        assert thread.ready_event.is_set()
        assert thread.startup_error is None


def test_send_thread_reports_device_binding_failure():
    thread = MembPullSendingThread(
        ready_event=threading.Event(),
        state=ProducerSendState(0, {}, "test-session", 0, 0, (), {}),
        device_id=3,
    )
    thread._stopped = True
    module = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.send_thread"
    error = RuntimeError("could not bind to NPU")
    with patch(f"{module}.torch.npu.set_device", side_effect=error) as set_device:
        thread.run()

        assert thread.startup_error is error
        assert thread.ready_event.is_set()
        set_device.assert_called_once_with(3)


def test_sfa_remote_d2h_connector_is_registered():
    with (
        patch.object(KVConnectorFactory, "_registry", {}),
        patch.object(KVConnectorFactory, "register_connector") as mock_register,
    ):
        register_connector()

    mock_register.assert_any_call(
        "SfaRemoteD2HConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector",
        "SfaRemoteD2HConnector",
    )


@pytest.mark.parametrize("pp_size", [1, 2])
def test_prefill_pp_uses_default_store_without_extra_topology_guard(pp_size):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer",
            is_kv_producer=True,
            is_kv_consumer=False,
            kv_connector_extra_config={"transfer_backend": "memfabric"},
            engine_id="prefill",
        ),
    )
    cache_config = MagicMock()
    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector.KVConnectorBase_V1.__init__",
            return_value=None,
        ),
        patch("vllm_ascend.ascend_config.init_ascend_config"),
        patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
        ),
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector.SFAPDRD2HProducerScheduler"
        ) as scheduler,
    ):
        connector = SfaRemoteD2HConnector(config, KVConnectorRole.SCHEDULER, cache_config)

    scheduler.assert_called_once_with(config, cache_config, "prefill")
    assert connector.connector_scheduler is scheduler.return_value
    assert connector.is_producer


def test_infer_separate_main_and_indexer_groups():
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["model.layers.0.self_attn.indexer"]),
            SimpleNamespace(layer_names=["model.layers.0.self_attn"]),
        ]
    )

    assert infer_sfa_component_group_ids(config) == (1, 0)


def test_infer_uniform_group_uses_same_block_ids():
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[
                    "model.layers.0.self_attn",
                    "model.layers.0.self_attn.indexer",
                ]
            )
        ]
    )

    assert infer_sfa_component_group_ids(config) == (0, 0)


def test_completion_prompt_list_registers_each_vllm_child_request_id():
    assert get_api_request_ids(
        "/completions",
        "parent",
        {"prompt": ["first", "second", "third"]},
    ) == ["cmpl-parent-0", "cmpl-parent-1", "cmpl-parent-2"]


def test_token_id_prompt_list_remains_one_vllm_request():
    assert get_api_request_ids(
        "/completions",
        "parent",
        {"prompt": [1, 2, 3]},
    ) == ["cmpl-parent-0"]


def test_batch_metaserver_dispatches_prompt_list_once():
    async def run_test():
        parent_request_id = "parent"
        request_ids = ("cmpl-parent-0", "cmpl-parent-1", "cmpl-parent-2")
        request_record = ({"prompt": ["a", "b", "c"]}, 3, "/completions", parent_request_id)
        state = SimpleNamespace(
            req_data_dict={request_id: request_record for request_id in request_ids},
            metaserver_lock=asyncio.Lock(),
            metaserver_params={parent_request_id: {}},
            metaserver_expected_ids={parent_request_id: request_ids},
            metaserver_dispatch_tasks={},
            metaserver_ready_events={parent_request_id: asyncio.Event()},
        )
        requests = []
        for request_id in request_ids:
            request = MagicMock()
            request.json = AsyncMock(
                return_value={
                    "request_id": request_id,
                    "do_remote_decode": True,
                    "remote_port": 1234,
                }
            )
            requests.append(request)

        dispatch = AsyncMock()
        with (
            patch.object(proxy_example, "proxy_state", state),
            patch.object(proxy_example, "dispatch_prefill_batch", dispatch),
        ):
            responses = await asyncio.gather(*(proxy_example.metaserver(request) for request in requests))

        assert responses == [{"status": "ok"}] * len(request_ids)
        dispatch.assert_awaited_once()
        assert dispatch.await_args is not None
        dispatched_params = dispatch.await_args.args[-1]
        assert set(dispatched_params) == set(request_ids)

    asyncio.run(run_test())


def _make_read_thread() -> MembPullReadThread:
    thread = MembPullReadThread.__new__(MembPullReadThread)
    thread.tp_rank = 0
    thread._state = ConsumerReadState(
        num_blocks=16,
        tp_size=1,
        layer_metadata={},
        main_name_to_idx={},
        cpu_pools=[],
        main_gva_bases=[],
        main_block_lens=[],
        indexer_tensors=[],
        indexer_scale_tensors=[],
        dest_blocks_by_req={"req-0": ([3, 4], [8])},
        get_offload_layer_id=lambda _: 0,
    )
    return thread


def _make_layer(
    k_cpu_ptr: int | None,
    v_cpu_ptr: int | None,
    *,
    has_indexer: bool = True,
) -> dict:
    return {
        "layer_name": "model.layers.0.self_attn",
        "pool_idx": 0,
        "offload_id": 0,
        "p_k_base": 1000,
        "p_v_base": 2000,
        "p_k_len": 10,
        "p_v_len": 20,
        "k_cpu_ptr": k_cpu_ptr,
        "v_cpu_ptr": v_cpu_ptr,
        "indexer": (
            {
                "p_dsa_base": 7000,
                "block_len": 5,
                "d_base": 8000,
                "shape": (16, 1, 1, 5),
            }
            if has_indexer
            else None
        ),
        "scale": None,
    }


def test_read_descriptors_use_independent_main_and_indexer_block_ids():
    thread = _make_read_thread()

    local, peer, lengths, info = thread._build_req_descriptors(
        _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000),
        "req-0",
        p_main_block_ids=[1, 2],
        p_indexer_block_ids=[7],
        want_info=True,
    )

    assert local == [3030, 4060, 8040]
    assert peer == [1010, 2020, 7035]
    assert lengths == [20, 40, 5]
    assert info is not None
    assert info["n_main"] == 2
    assert info["n_indexer"] == 1


def test_non_tp0_read_descriptors_still_transfer_indexer():
    thread = _make_read_thread()

    local, peer, lengths, info = thread._build_req_descriptors(
        _make_layer(k_cpu_ptr=None, v_cpu_ptr=None),
        "req-0",
        p_main_block_ids=[1, 2],
        p_indexer_block_ids=[7],
        want_info=True,
    )

    assert local == [8040]
    assert peer == [7035]
    assert lengths == [5]
    assert info is not None
    assert info["n_main"] == 0
    assert info["n_indexer"] == 1


def test_non_tp0_resolves_broadcast_main_gva_without_cpu_tensor():
    thread = _make_read_thread()
    layer_name = "model.layers.0.self_attn"
    thread._state.main_name_to_idx = {layer_name: 0}
    thread._state.cpu_pools = [None]
    thread._state.main_gva_bases = [(3000, 4000)]
    thread._state.main_block_lens = [(10, 20)]
    thread._state.indexer_tensors = [None]
    thread._state.indexer_scale_tensors = [None]

    layer = thread._resolve_read_layer(
        layer_name,
        {
            layer_name: {
                "base_addrs": [1000, 2000],
                "block_len": [10, 20],
                "block_size_scale": [1, 1],
                "main_tensor_count": 2,
                "has_indexer": False,
            }
        },
    )

    assert layer is not None
    assert layer["k_cpu_ptr"] == 3000
    assert layer["v_cpu_ptr"] == 4000


@pytest.mark.parametrize(
    ("p_has_scale", "d_has_scale"),
    [(True, False), (False, True)],
)
def test_resolve_read_layer_rejects_asymmetric_indexer_scale_presence(p_has_scale, d_has_scale):
    thread = _make_read_thread()
    layer_name = "model.layers.0.self_attn"
    thread._state.main_name_to_idx = {layer_name: 0}
    thread._state.main_gva_bases = [(3000, 4000)]
    thread._state.main_block_lens = [(10, 20)]
    thread._state.indexer_tensors = [
        SimpleNamespace(
            shape=(16, 1, 1, 5),
            element_size=lambda: 1,
            data_ptr=lambda: 8000,
        )
    ]
    thread._state.indexer_scale_tensors = [
        SimpleNamespace(
            shape=(16, 1),
            element_size=lambda: 1,
            data_ptr=lambda: 9000,
        )
        if d_has_scale
        else None
    ]
    base_addrs = [1000, 2000, 7000]
    block_len = [10, 20, 5]
    block_size_scale = [1, 1, 1]
    if p_has_scale:
        base_addrs.append(9000)
        block_len.append(1)
        block_size_scale.append(1)

    with pytest.raises(
        RuntimeError,
        match=rf"indexer scale presence mismatch.*P={p_has_scale}, D={d_has_scale}",
    ):
        thread._resolve_read_layer(
            layer_name,
            {
                layer_name: {
                    "base_addrs": base_addrs,
                    "block_len": block_len,
                    "block_size_scale": block_size_scale,
                    "main_tensor_count": 2,
                    "has_indexer": True,
                }
            },
        )


@pytest.mark.parametrize(
    (
        "k_cpu_ptr",
        "v_cpu_ptr",
        "has_indexer",
        "expected_local",
        "expected_peer",
        "expected_lengths",
    ),
    [
        (None, None, True, [8040], [7035], [5]),
        (None, None, False, [], [], []),
        (3000, 4000, False, [3030, 4060], [1010, 2020], [20, 40]),
        (3000, 4000, True, [3030, 4060, 8040], [1010, 2020, 7035], [20, 40, 5]),
    ],
    ids=[
        "non-tp0-indexer",
        "non-tp0-main-only-noop",
        "tp0-main-only",
        "tp0-indexer",
    ],
)
def test_read_descriptors_cover_tp_ownership_and_optional_indexer(
    k_cpu_ptr,
    v_cpu_ptr,
    has_indexer,
    expected_local,
    expected_peer,
    expected_lengths,
):
    thread = _make_read_thread()

    local, peer, lengths, _ = thread._build_req_descriptors(
        _make_layer(
            k_cpu_ptr=k_cpu_ptr,
            v_cpu_ptr=v_cpu_ptr,
            has_indexer=has_indexer,
        ),
        "req-0",
        p_main_block_ids=[1, 2],
        p_indexer_block_ids=[7] if has_indexer else [],
        want_info=True,
    )

    assert local == expected_local
    assert peer == expected_peer
    assert lengths == expected_lengths


def test_non_tp0_main_only_layer_acknowledges_without_memfabric_read():
    thread = _make_read_thread()
    thread.engine = MagicMock()
    layer = _make_layer(k_cpu_ptr=None, v_cpu_ptr=None, has_indexer=False)
    thread._resolve_read_layer = MagicMock(return_value=layer)  # type: ignore[method-assign]

    thread._do_read_batch(
        layer["layer_name"],
        [("req-0", [1, 2], [], 0, 0)],
        p_session="p-session",
        p_layer_meta={},
    )

    thread.engine.batch_transfer_sync_read.assert_not_called()


def test_tp_ranks_split_main_blocks_into_disjoint_contiguous_ranges():
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000, has_indexer=False)
    expected = [
        ([3000, 4000], [1000, 2000], [20, 40]),
        ([3020, 4040], [1020, 2040], [20, 40]),
    ]

    for tp_rank, (expected_local, expected_peer, expected_lengths) in enumerate(expected):
        thread = _make_read_thread()
        thread.tp_rank = tp_rank
        thread._state.tp_size = 2
        thread._state.dest_blocks_by_req["req-0"] = ([0, 1, 2, 3], [])

        local, peer, lengths, info = thread._build_req_descriptors(
            layer,
            "req-0",
            p_main_block_ids=[0, 1, 2, 3],
            p_indexer_block_ids=[],
            want_info=True,
        )

        assert local == expected_local
        assert peer == expected_peer
        assert lengths == expected_lengths
        assert info is not None
        assert info["n_main"] == 2


def test_tp_rank_without_blocks_in_small_chunk_acknowledges_without_read():
    thread = _make_read_thread()
    thread.tp_rank = 1
    thread._state.tp_size = 2
    thread.engine = MagicMock()
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000, has_indexer=False)
    thread._resolve_read_layer = MagicMock(return_value=layer)  # type: ignore[method-assign]

    thread._do_read_batch(
        layer["layer_name"],
        [("req-0", [1], [], 0, 0)],
        p_session="p-session",
        p_layer_meta={},
    )

    thread.engine.batch_transfer_sync_read.assert_not_called()


def test_small_chunks_rotate_across_tp_ranks():
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000, has_indexer=False)

    for chunk_start in range(4):
        for tp_rank in range(4):
            thread = _make_read_thread()
            thread.tp_rank = tp_rank
            thread._state.tp_size = 4
            thread._state.dest_blocks_by_req["req-0"] = ([0, 1, 2, 3], [])

            local, _, _, _ = thread._build_req_descriptors(
                layer,
                "req-0",
                p_main_block_ids=[chunk_start],
                p_indexer_block_ids=[],
                want_info=False,
                main_start_block=chunk_start,
            )

            assert bool(local) is (tp_rank == chunk_start)


def _make_consumer_worker_for_completion_test():
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    worker._d2h_pending_release_req_ids = ()
    worker.tp_rank = 0
    worker.tp_size = 2
    worker.request_map = {"req-0": "req-0-internal"}
    worker._dest_blocks_by_req = {"req-0": ([1, 2], [3])}
    worker._cpu_blocks_by_req = {}
    worker._invalid_block_ids = set()
    worker._pending_done = set()
    worker._terminal_ext_ids = set()
    worker._mf_read_thread = MagicMock()
    worker._mf_read_thread.get_and_clear_failed.return_value = set()
    return worker


def test_consumer_completion_waits_for_every_tp_rank():
    worker = _make_consumer_worker_for_completion_test()
    worker._mf_read_thread.get_and_clear_done.side_effect = [{"req-0"}, set()]
    worker._gather_tp_read_status = MagicMock(
        side_effect=[
            [({"req-0"}, set()), (set(), set())],
            [({"req-0"}, set()), ({"req-0"}, set())],
        ]
    )

    assert worker.get_finished() == (set(), set())
    assert worker.get_finished() == (set(), {"req-0-internal"})


def test_consumer_load_errors_are_unioned_across_tp():
    worker = _make_consumer_worker_for_completion_test()
    worker._mf_read_thread.get_and_clear_done.return_value = set()
    worker._mf_read_thread.get_and_clear_failed.return_value = set()
    worker._gather_tp_read_status = MagicMock(return_value=[({"req-0"}, set()), ({"req-0"}, {"req-0"})])

    assert worker.get_finished() == (set(), {"req-0-internal"})

    assert worker.get_block_ids_with_load_errors() == {1, 2, 3}
    assert worker.get_block_ids_with_load_errors() == set()


def test_failed_tp_rank_remains_terminal_until_other_ranks_finish():
    worker = _make_consumer_worker_for_completion_test()
    worker._mf_read_thread.get_and_clear_done.return_value = set()
    worker._mf_read_thread.get_and_clear_failed.side_effect = [{"req-0"}, set()]
    worker._gather_tp_read_status = MagicMock(
        side_effect=[
            [({"req-0"}, {"req-0"}), (set(), set())],
            [({"req-0"}, set()), ({"req-0"}, set())],
        ]
    )

    assert worker.get_finished() == (set(), set())
    assert worker.get_finished() == (set(), {"req-0-internal"})
    assert worker._gather_tp_read_status.call_args_list[1].args[0] == {"req-0"}


def test_owned_component_without_descriptors_still_fails():
    thread = _make_read_thread()
    thread.engine = MagicMock()
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000, has_indexer=False)
    thread._resolve_read_layer = MagicMock(return_value=layer)  # type: ignore[method-assign]
    thread._build_req_descriptors = MagicMock(  # type: ignore[method-assign]
        return_value=([], [], [], None)
    )

    with pytest.raises(RuntimeError, match="built no transfer descriptors"):
        thread._do_read_batch(
            layer["layer_name"],
            [("req-0", [1, 2], [], 0, 0)],
            p_session="p-session",
            p_layer_meta={},
        )

    thread.engine.batch_transfer_sync_read.assert_not_called()


def test_read_descriptor_rejects_missing_destination_blocks():
    thread = _make_read_thread()
    thread._state.dest_blocks_by_req.clear()

    with pytest.raises(RuntimeError, match="no destination blocks"):
        thread._build_req_descriptors(
            _make_layer(k_cpu_ptr=None, v_cpu_ptr=None, has_indexer=False),
            "req-0",
            p_main_block_ids=[1],
            p_indexer_block_ids=[],
            want_info=False,
        )


def test_read_descriptor_waits_for_late_destination_blocks():
    thread = _make_read_thread()
    thread._state.dest_blocks_by_req.clear()
    thread._stop_event = threading.Event()

    def register_late_dest_blocks():
        time.sleep(0.02)
        thread._state.dest_blocks_by_req["req-0"] = ([3, 4], [])

    register_thread = threading.Thread(target=register_late_dest_blocks)
    register_thread.start()
    try:
        local, peer, lengths, info = thread._build_req_descriptors(
            _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000, has_indexer=False),
            "req-0",
            p_main_block_ids=[1, 2],
            p_indexer_block_ids=[],
            want_info=True,
        )
    finally:
        register_thread.join(timeout=1)

    assert local == [3030, 4060]
    assert peer == [1010, 2020]
    assert lengths == [20, 40]
    assert info is not None


def test_read_descriptor_rejects_incomplete_indexer_transfer():
    thread = _make_read_thread()

    with pytest.raises(RuntimeError, match="indexer destination range is incomplete"):
        thread._build_req_descriptors(
            _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000),
            "req-0",
            p_main_block_ids=[1, 2],
            p_indexer_block_ids=[7, 9],
            want_info=False,
        )


def test_main_only_layer_uses_chunk_destination_slice():
    thread = _make_read_thread()

    local, peer, lengths, info = thread._build_req_descriptors(
        _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000, has_indexer=False),
        "req-0",
        p_main_block_ids=[2],
        p_indexer_block_ids=[],
        want_info=True,
        main_start_block=1,
    )

    assert local == [3040, 4080]
    assert peer == [1020, 2040]
    assert lengths == [10, 20]
    assert info is not None
    assert info["d_main_ids"] == [4]
    assert info["n_indexer"] == 0


def test_send_thread_wires_both_cache_group_block_lists():
    layer_name = "model.layers.0.self_attn"
    thread = MembPullSendingThread.__new__(MembPullSendingThread)
    thread._state = ProducerSendState(
        last_layer_idx=0,
        main_group_idx=1,
        indexer_group_idx=0,
        block_sizes=(32, 16),
        layer_metadata={
            layer_name: LayerMetadata(
                tensor_group_idx=[1, 1, 0],
                kv_caches_base_addr=[1000, 2000, 3000],
                block_len=[10, 20, 5],
                block_size_scale=[1, 1, 1],
                main_tensor_count=2,
                has_indexer=True,
            )
        },
        layer_storage_slots={0: (0, 1)},
        p_session="p-session",
    )
    thread.last_layer_idx = 0
    thread._p_save_events = {}
    thread._pending_reads_by_layer = {}
    thread._pending_read_paths_by_layer = {}
    thread._storage_read_errors = {}
    thread.storage_send_done_events = [threading.Event(), threading.Event()]
    for event in thread.storage_send_done_events:
        event.set()
    thread._mf_meta_sent_paths = set()
    thread._peer_engine_ids = {}
    thread._send_mf_meta = MagicMock()  # type: ignore[method-assign]
    dealer = MagicMock()
    thread._ensure_dealer = MagicMock(return_value=dealer)  # type: ignore[method-assign]
    encoder = MagicMock()
    encoder.encode.side_effect = lambda value: value
    req_meta = SfaPDProducerReqMeta(
        local_block_ids=[[7], [3, 4]],
        token_ids=[],
        remote_block_ids=[],
        remote_block_size=[],
        remote_engine_id=None,
        remote_host="127.0.0.1",
        remote_port=1234,
        remote_te_rpc_port=None,
        remote_layer_metadata=None,
        metaserver=None,
        remote_tp_size=None,
        remote_pcp_size=None,
        remote_dcp_size=None,
        chunk_finish=True,
        local_transed_tokens=0,
        local_computed_tokens=32,
    )

    thread._process_send_task(
        SendTask(
            send_request={"req-0": req_meta},
            layer_idx=0,
            layer_name=layer_name,
        ),
        encoder,
    )

    sent_message = dealer.send.call_args.args[0]
    assert sent_message[0] == READ_READY_BATCH
    assert sent_message[3] == [("req-0", [3, 4], [7], 0, 0)]
    assert sent_message[4] == ["req-0"]
    # Contributor identity defaults: single contributor group (member 0 of ratio 1).
    assert sent_message[5] == 0
    assert sent_message[6] == 1


def test_send_thread_slices_each_group_at_chunk_boundaries():
    layer_name = "model.layers.0.self_attn"
    thread = MembPullSendingThread.__new__(MembPullSendingThread)
    thread._state = ProducerSendState(
        last_layer_idx=1,
        main_group_idx=0,
        indexer_group_idx=1,
        block_sizes=(16, 32),
        layer_metadata={
            layer_name: LayerMetadata(
                tensor_group_idx=[0, 0, 1],
                kv_caches_base_addr=[1000, 2000, 3000],
                block_len=[10, 20, 5],
                block_size_scale=[1, 1, 1],
                main_tensor_count=2,
                has_indexer=True,
            )
        },
        layer_storage_slots={0: (0, 1)},
        p_session="p-session",
    )
    thread.last_layer_idx = 1
    thread._p_save_events = {}
    thread._pending_reads_by_layer = {}
    thread._pending_read_paths_by_layer = {}
    thread._storage_read_errors = {}
    thread.storage_send_done_events = [threading.Event(), threading.Event()]
    for event in thread.storage_send_done_events:
        event.set()
    thread._mf_meta_sent_paths = {"tcp://127.0.0.1:1234"}
    thread._peer_engine_ids = {}
    dealer = MagicMock()
    thread._ensure_dealer = MagicMock(return_value=dealer)  # type: ignore[method-assign]
    encoder = MagicMock()
    encoder.encode.side_effect = lambda value: value
    req_meta = SfaPDProducerReqMeta(
        local_block_ids=[[10, 11, 12], [20, 21]],
        token_ids=[],
        remote_block_ids=[],
        remote_block_size=[],
        remote_engine_id=None,
        remote_host="127.0.0.1",
        remote_port=1234,
        remote_te_rpc_port=None,
        remote_layer_metadata=None,
        metaserver=None,
        remote_tp_size=None,
        remote_pcp_size=None,
        remote_dcp_size=None,
        chunk_finish=False,
        local_transed_tokens=16,
        local_computed_tokens=40,
    )

    thread._process_send_task(
        SendTask(
            send_request={"req-0": req_meta},
            layer_idx=0,
            layer_name=layer_name,
        ),
        encoder,
    )

    sent_message = dealer.send.call_args.args[0]
    assert sent_message[3] == [("req-0", [11], [20], 1, 0)]
    assert sent_message[5] == 0
    assert sent_message[6] == 1


@pytest.mark.parametrize("all_groups", [False, True])
def test_producer_scheduler_cleans_request_state_on_finish(all_groups):
    scheduler = SFAPDRD2HProducerScheduler.__new__(SFAPDRD2HProducerScheduler)
    request = SimpleNamespace(request_id="req-0")
    scheduler._reqs_need_send_layerwise = {"req-0": MagicMock()}

    if all_groups:
        result = scheduler.request_finished_all_groups(request, ([1], [2]))
    else:
        result = scheduler.request_finished(request, [1])

    assert result == (False, None)
    assert "req-0" not in scheduler._reqs_need_send_layerwise


def test_producer_scheduler_resolves_batch_metadata_by_external_request_id():
    scheduler = SFAPDRD2HProducerScheduler.__new__(SFAPDRD2HProducerScheduler)
    scheduler._reqs_need_send_layerwise = {}
    child_params = {
        "do_remote_decode": True,
        "remote_cached_tokens": 16,
        "remote_host": "decode-1",
        "remote_port": 1234,
    }
    request = SimpleNamespace(
        request_id="cmpl-parent-1-12345678",
        kv_transfer_params={
            "do_remote_decode": True,
            BATCH_KV_TRANSFER_PARAMS: {
                "cmpl-parent-0": {
                    "do_remote_decode": True,
                    "remote_cached_tokens": 0,
                },
                "cmpl-parent-1": child_params,
            },
        },
    )
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1, 2], [3])

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=0)

    assert request.kv_transfer_params is child_params
    send_req_info = scheduler._reqs_need_send_layerwise[request.request_id]
    assert send_req_info.local_transferred_tokens == 16
    assert send_req_info.local_block_ids == [[1, 2], [3]]


def test_producer_scheduler_rejects_missing_batch_metadata():
    scheduler = SFAPDRD2HProducerScheduler.__new__(SFAPDRD2HProducerScheduler)
    scheduler._reqs_need_send_layerwise = {}
    request = SimpleNamespace(
        request_id="cmpl-parent-1-12345678",
        kv_transfer_params={
            "do_remote_decode": True,
            BATCH_KV_TRANSFER_PARAMS: {
                "cmpl-parent-0": {
                    "do_remote_decode": True,
                    "remote_cached_tokens": 0,
                }
            },
        },
    )

    with pytest.raises(RuntimeError, match="cmpl-parent-1"):
        scheduler.update_state_after_alloc(request, MagicMock(), num_external_tokens=0)


def test_storage_slot_gate_is_shared_across_reuse_ring_boundary():
    thread = MembPullSendingThread.__new__(MembPullSendingThread)
    thread._state = ProducerSendState(
        last_layer_idx=5,
        layer_metadata={},
        p_session="p-session",
        main_group_idx=0,
        indexer_group_idx=0,
        block_sizes=(),
        layer_storage_slots={1: (0,), 5: (0,)},
    )
    thread.storage_send_done_events = [threading.Event()]
    thread.storage_send_done_events[0].set()
    thread._storage_read_errors = {}
    thread._pending_reads_by_layer = {}
    thread._pending_read_paths_by_layer = {}

    thread.mark_layer_pending(5)
    storage_event = thread.get_storage_send_event(0)
    assert storage_event is not None
    assert not storage_event.is_set()
    # Completing the last occupant opens the same gate observed by the first
    # occupant in the next scheduler step.
    thread._signal_layer_done(5)
    assert storage_event.is_set()
    thread.mark_layer_pending(1)
    assert not storage_event.is_set()


def test_pd_read_wait_continues_after_log_interval_until_read_done():
    event = MagicMock()
    event.wait.side_effect = [False, True]
    send_thread = MagicMock()
    send_thread.get_storage_send_event.return_value = event
    send_thread.get_storage_error.return_value = None
    send_thread.is_alive.return_value = True
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    worker.kv_send_layer_thread = send_thread
    worker.layer_storage_slots = {0: (0,)}

    worker.wait_for_layer_send(0)

    assert event.wait.call_count == 2
    send_thread.is_alive.assert_called_once_with()


def test_pd_read_wait_fails_when_send_thread_stops():
    event = MagicMock()
    event.wait.return_value = False
    send_thread = MagicMock()
    send_thread.get_storage_send_event.return_value = event
    send_thread.get_storage_error.return_value = None
    send_thread.is_alive.return_value = False
    send_thread.startup_error = None
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    worker.kv_send_layer_thread = send_thread
    worker.layer_storage_slots = {0: (0,)}

    with pytest.raises(RuntimeError, match="send thread stopped"):
        worker.wait_for_layer_send(0)


def test_pd_read_wait_propagates_read_failed():
    event = MagicMock()
    event.wait.return_value = True
    send_thread = MagicMock()
    send_thread.get_storage_send_event.return_value = event
    send_thread.get_storage_error.return_value = "memfabric read failed"
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    worker.kv_send_layer_thread = send_thread
    worker.layer_storage_slots = {0: (0,)}

    with pytest.raises(RuntimeError, match="memfabric read failed"):
        worker.wait_for_layer_send(0)


def test_pd_read_wait_rejects_missing_layer_mapping():
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    worker.kv_send_layer_thread = MagicMock()
    worker.layer_storage_slots = {0: (0,)}

    with pytest.raises(RuntimeError, match="mapping is missing layer 1"):
        worker.wait_for_layer_send(1)


def test_resolve_pd_read_timeout_s_validates_config():
    default_cfg = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config={}))
    assert _resolve_pd_read_timeout_s(default_cfg) == PD_READ_TIMEOUT_SECONDS
    custom_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"pd_read_timeout_s": 45})
    )
    assert _resolve_pd_read_timeout_s(custom_cfg) == 45.0
    for invalid in (0, -5, float("inf"), float("nan")):
        bad_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"pd_read_timeout_s": invalid})
        )
        with pytest.raises(ValueError, match="pd_read_timeout_s"):
            _resolve_pd_read_timeout_s(bad_cfg)


def test_send_thread_times_out_stalled_peer_read_and_releases_storage_event():
    layer_name = "model.layers.0.self_attn"
    context = MagicMock()
    dealer = MagicMock()
    dealer.poll.return_value = False
    context.socket.return_value = dealer
    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.send_thread.zmq.Context", return_value=context):
        thread = MembPullSendingThread(
            ready_event=threading.Event(),
            state=ProducerSendState(
                last_layer_idx=0,
                main_group_idx=0,
                indexer_group_idx=1,
                block_sizes=(16, 16),
                layer_metadata={
                    layer_name: LayerMetadata(
                        tensor_group_idx=[0, 0],
                        kv_caches_base_addr=[1000, 2000],
                        block_len=[10, 20],
                        block_size_scale=[1, 1],
                        main_tensor_count=2,
                        has_indexer=False,
                    )
                },
                layer_storage_slots={0: (0,)},
                p_session="p-session",
            ),
            device_id=0,
            pd_read_timeout_s=5.0,
        )
    thread._mf_meta_sent_paths.add("tcp://127.0.0.1:1234")
    thread._peer_engine_ids["tcp://127.0.0.1:1234"] = "decode-0"
    req_meta = SfaPDProducerReqMeta(
        local_block_ids=[[1], []],
        token_ids=[],
        remote_block_ids=[],
        remote_block_size=[],
        remote_engine_id="decode-0",
        remote_host="127.0.0.1",
        remote_port=1234,
        remote_te_rpc_port=None,
        remote_layer_metadata=None,
        metaserver=None,
        remote_tp_size=None,
        remote_pcp_size=None,
        remote_dcp_size=None,
        chunk_finish=True,
        local_transed_tokens=0,
        local_computed_tokens=16,
    )
    now = [100.0]
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.send_thread.time.monotonic",
        side_effect=lambda: now[0],
    ):
        thread._process_send_task(
            SendTask(send_request={"req-0": req_meta}, layer_idx=0, layer_name=layer_name),
            msgspec.msgpack.Encoder(),
        )
        assert not thread.storage_send_done_events[0].is_set()
        thread._drain_read_replies(msgspec.msgpack.Decoder(type=tuple))
        assert not thread.storage_send_done_events[0].is_set()
        assert thread.get_storage_error(0) is None

        now[0] = 105.5
        thread._drain_read_replies(msgspec.msgpack.Decoder(type=tuple))

    assert thread.storage_send_done_events[0].is_set()
    assert thread._pending_reads_by_layer == {}
    assert thread._pending_read_paths_by_layer == {}
    assert thread._pending_read_start_times == {}
    storage_error = thread.get_storage_error(0)
    assert storage_error is not None
    assert "Timed out waiting for D to read layer 0" in storage_error


def test_send_thread_run_loop_unblocks_producer_wait_on_peer_timeout():
    layer_name = "model.layers.0.self_attn"
    context = MagicMock()
    dealer = MagicMock()
    # First poll succeeds for MF_META_ACK; subsequent polls return False (peer crashed).
    dealer.poll.side_effect = [True] + [False] * 1000
    dealer.recv_multipart.return_value = [msgspec.msgpack.encode((MF_META_ACK, SFAPD_PROTOCOL_VERSION))]
    context.socket.return_value = dealer
    module = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.send_thread"
    with (
        patch(f"{module}.zmq.Context", return_value=context),
        patch(f"{module}.torch.npu.set_device"),
    ):
        thread = MembPullSendingThread(
            ready_event=threading.Event(),
            state=ProducerSendState(
                last_layer_idx=0,
                main_group_idx=0,
                indexer_group_idx=1,
                block_sizes=(16, 16),
                layer_metadata={
                    layer_name: LayerMetadata(
                        tensor_group_idx=[0, 0],
                        kv_caches_base_addr=[1000, 2000],
                        block_len=[10, 20],
                        block_size_scale=[1, 1],
                        main_tensor_count=2,
                        has_indexer=False,
                    )
                },
                layer_storage_slots={0: (0,)},
                p_session="p-session",
            ),
            device_id=0,
            pd_read_timeout_s=0.05,
        )
        thread.start()
        assert thread.ready_event.wait(timeout=2.0)
        try:
            worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
            worker.kv_send_layer_thread = thread
            worker.layer_storage_slots = {0: (0,)}
            worker.pd_read_timeout_s = 2.0

            req_meta = SfaPDProducerReqMeta(
                local_block_ids=[[1], []],
                token_ids=[],
                remote_block_ids=[],
                remote_block_size=[],
                remote_engine_id="decode-0",
                remote_host="127.0.0.1",
                remote_port=1234,
                remote_te_rpc_port=None,
                remote_layer_metadata=None,
                metaserver=None,
                remote_tp_size=None,
                remote_pcp_size=None,
                remote_dcp_size=None,
                chunk_finish=True,
                local_transed_tokens=0,
                local_computed_tokens=16,
            )
            thread.mark_layer_pending(0)
            thread.send_queue.put(SendTask(send_request={"req-0": req_meta}, layer_idx=0, layer_name=layer_name))

            with pytest.raises(RuntimeError, match="Timed out waiting for D to read layer 0"):
                worker.wait_for_layer_send(0)
            assert thread.storage_send_done_events[0].is_set()
        finally:
            thread.stop(timeout=2.0)


def test_producer_wait_for_pd_read_completion_times_out_if_event_never_sets():
    event = threading.Event()
    send_thread = MagicMock()
    send_thread.get_storage_send_event.return_value = event
    send_thread.get_storage_error.return_value = None
    send_thread.is_alive.return_value = True
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    worker.kv_send_layer_thread = send_thread
    worker.layer_storage_slots = {0: (0,)}
    worker.pd_read_timeout_s = 0.05

    start = time.monotonic()
    with pytest.raises(RuntimeError, match="Timed out waiting for D to read physical KV storage slot 0 for layer 0"):
        worker.wait_for_layer_send(0)
    elapsed = time.monotonic() - start

    assert elapsed < 2.0
    send_thread._fail_layer.assert_called_once()
    assert send_thread._fail_layer.call_args.args[0] == 0


def test_save_kv_layer_requires_send_thread_without_marking_dispatched():
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    worker._backend = BACKEND_MEMFABRIC
    worker.kv_send_layer_thread = None
    worker._pd_dispatched_layers = set()
    worker.current_layer = 0

    with pytest.raises(RuntimeError, match=r"register_kv_caches\(\)"):
        worker.save_kv_layer(
            "model.layers.0.self_attn",
            [],
            MagicMock(),
            SimpleNamespace(requests={"req-0": MagicMock()}),
        )

    assert worker._pd_dispatched_layers == set()
    assert worker.current_layer == 0


def test_main_only_and_indexer_layers_share_their_physical_main_slot():
    main_only = LayerMetadata(
        tensor_group_idx=[0, 0],
        kv_caches_base_addr=[1000, 2000],
        block_len=[10, 20],
        block_size_scale=[1, 1],
        main_tensor_count=2,
        has_indexer=False,
    )
    with_indexer = LayerMetadata(
        tensor_group_idx=[0, 0, 0],
        kv_caches_base_addr=[1000, 2000, 3000],
        block_len=[10, 20, 5],
        block_size_scale=[1, 1, 1],
        main_tensor_count=2,
        has_indexer=True,
    )

    slots = SFAPDRD2HProducerWorker._infer_layer_storage_slots(
        {
            "model.layers.1.self_attn": main_only,
            "model.layers.5.self_attn": with_indexer,
        }
    )

    assert slots[1] == (0,)
    assert slots[5][0] == 0
    assert len(slots[5]) == 2


def test_consumer_scheduler_closes_remote_prefill_before_rendezvous():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx = 0
    scheduler.indexer_group_idx = 1
    scheduler.engine_id = "decode-engine"
    scheduler.side_channel_host = "decode-host"
    scheduler.side_channel_port = 1234
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
    )
    scheduler._request_trackers = {}
    scheduler._reqs_need_recv = set()
    scheduler._metaserver_lock = threading.Lock()
    scheduler._cancelled_metaserver_requests = set()
    scheduler._submit_metaserver_request = MagicMock()  # type: ignore[method-assign]
    params = {
        "do_remote_prefill": True,
        "metaserver": "http://metaserver",
    }
    request = SimpleNamespace(
        request_id="req-0",
        kv_transfer_params=params,
        num_computed_tokens=0,
    )
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1], [2])

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=0)

    assert params["do_remote_prefill"] is False
    scheduler._submit_metaserver_request.assert_called_once()


def test_metaserver_treats_legacy_http_error_as_delivered():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    response = MagicMock()
    response.is_error = True
    response.status_code = 500
    client = MagicMock()
    client.post.return_value = response

    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value = client
        scheduler._access_metaserver("http://metaserver", {"request_id": "req-0"})

    client.post.assert_called_once_with(
        "http://metaserver",
        json={"request_id": "req-0"},
    )
    timeout = client_cls.call_args.kwargs["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect is not None and timeout.connect > 0
    assert timeout.read is not None and timeout.read > 0
    assert timeout.write is not None and timeout.write > 0
    assert timeout.pool is not None and timeout.pool > 0


@pytest.mark.parametrize("status_code", [400, 404, 502, 503])
def test_metaserver_raises_on_non_legacy_http_errors(status_code):
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    request = httpx.Request("POST", "http://metaserver")
    response = httpx.Response(status_code, request=request)
    client = MagicMock()
    client.post.return_value = response

    with (
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.httpx.Client") as client_cls,
        pytest.raises(httpx.HTTPStatusError),
    ):
        client_cls.return_value.__enter__.return_value = client
        scheduler._access_metaserver("http://metaserver", {"request_id": "req-0"})

    client.post.assert_called_once_with(
        "http://metaserver",
        json={"request_id": "req-0"},
    )


def test_metaserver_does_not_replay_on_read_timeout():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    client = MagicMock()
    client.post.side_effect = httpx.ReadTimeout("read timed out")

    with (
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.httpx.Client") as client_cls,
        pytest.raises(httpx.ReadTimeout),
    ):
        client_cls.return_value.__enter__.return_value = client
        scheduler._access_metaserver("http://metaserver", {"request_id": "req-0"})

    client.post.assert_called_once()


def test_metaserver_retries_transport_errors():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    response = MagicMock(is_error=False)
    client = MagicMock()
    client.post.side_effect = [
        httpx.ConnectError("connection refused"),
        response,
    ]

    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value = client
        scheduler._access_metaserver("http://metaserver", {"request_id": "req-0"})

    assert client.post.call_count == 2


def test_metaserver_callback_retries_without_changing_request_state():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._shutdown_event = threading.Event()
    scheduler._metaserver_retry_timers = {}
    scheduler._cancelled_metaserver_requests = set()
    failed_future: Future[None] = Future()
    scheduler._metaserver_futures = {"req-0": failed_future}
    failed_future.set_exception(RuntimeError("metaserver unavailable"))

    retry_timer = MagicMock()
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.threading.Timer",
        return_value=retry_timer,
    ):
        scheduler._on_metaserver_done(
            failed_future,
            request_id="req-0",
            url="http://metaserver",
            message={"request_id": "req-0"},
        )

    assert "req-0" not in scheduler._metaserver_futures
    assert scheduler._metaserver_retry_timers["req-0"] is retry_timer
    retry_timer.start.assert_called_once_with()


def test_metaserver_callback_clears_completed_future():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._shutdown_event = threading.Event()
    scheduler._metaserver_retry_timers = {}
    scheduler._cancelled_metaserver_requests = set()
    succeeded_future: Future[None] = Future()
    scheduler._metaserver_futures = {"req-0": succeeded_future}
    succeeded_future.set_result(None)

    scheduler._on_metaserver_done(
        succeeded_future,
        request_id="req-0",
        url="http://metaserver",
        message={"request_id": "req-0"},
    )

    assert "req-0" not in scheduler._metaserver_futures


def test_metaserver_retries_are_bounded_with_exponential_backoff_and_fail_load():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx = 0
    scheduler.indexer_group_idx = 1
    scheduler._dspark_context_groups = ()
    scheduler._request_trackers = {"req-0-12345678": ([10, 11], [20])}
    scheduler._dspark_context_requests = {}
    scheduler._reqs_need_recv = {"req-0-12345678"}
    scheduler._dspark_pending_recv = set()
    scheduler._deferred_finished_req_ids = set()
    scheduler._deferred_finished_timestamps = {}
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(1)
    slot = scheduler._copy_sfa_slot_allocator.bind("req-0-12345678")
    scheduler._copy_sfa_bindings = {"req-0-12345678": (slot, 0, 0, 128, False)}
    scheduler._d2h_pending_releases = {}
    scheduler._metaserver_lock = threading.Lock()
    scheduler._shutdown_event = threading.Event()
    scheduler._metaserver_futures = {}
    scheduler._metaserver_retry_timers = {}
    scheduler._metaserver_delivered_requests = set()
    scheduler._cancelled_metaserver_requests = set()
    scheduler._failed_recv_req_ids = set()
    scheduler._pending_worker_failed_req_ids = set()
    scheduler._pending_aborted_recv_req_ids = set()

    scheduled_delays: list[float] = []

    def _make_timer(delay: float, fn: object, kwargs: object = None) -> MagicMock:
        scheduled_delays.append(delay)
        return MagicMock()

    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.threading.Timer") as timer_cls:
        timer_cls.side_effect = _make_timer
        for retry_round in range(METASERVER_MAX_TOTAL_RETRIES):
            failed_future: Future[None] = Future()
            scheduler._metaserver_futures["req-0-12345678"] = failed_future
            failed_future.set_exception(httpx.ConnectError("connection refused"))
            scheduler._on_metaserver_done(
                failed_future,
                request_id="req-0-12345678",
                url="http://metaserver",
                message={"request_id": "req-0"},
                retry_round=retry_round,
            )
            assert "req-0-12345678" in scheduler._metaserver_retry_timers
            assert "req-0-12345678" not in scheduler._failed_recv_req_ids

        # Exhausting total retry rounds stops scheduling timers and records failure.
        scheduler._metaserver_retry_timers.clear()
        final_future: Future[None] = Future()
        scheduler._metaserver_futures["req-0-12345678"] = final_future
        final_future.set_exception(httpx.ConnectError("connection refused"))
        scheduler._on_metaserver_done(
            final_future,
            request_id="req-0-12345678",
            url="http://metaserver",
            message={"request_id": "req-0"},
            retry_round=METASERVER_MAX_TOTAL_RETRIES,
        )

    expected_delays = [
        min(METASERVER_RETRY_DELAY_SECONDS * (2**i), METASERVER_MAX_RETRY_DELAY_SECONDS)
        for i in range(METASERVER_MAX_TOTAL_RETRIES)
    ]
    assert scheduled_delays == expected_delays
    assert "req-0-12345678" not in scheduler._metaserver_retry_timers
    assert "req-0-12345678" in scheduler._failed_recv_req_ids

    meta = scheduler.build_connector_meta(MagicMock())
    assert "req-0-12345678" in meta.failed_recv_req_ids
    assert "req-0-12345678" not in scheduler._request_trackers
    assert scheduler._copy_sfa_slot_allocator.can_bind("req-next")

    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.request_map = {}
    worker._dest_blocks_by_req = {}
    worker._cpu_blocks_by_req = {}
    worker.copy_sfa_slots_by_req = {}
    worker._copy_sfa_tail_by_req = {}
    worker._pending_done = set()
    worker._terminal_ext_ids = set()
    worker._invalid_block_ids = set()
    worker._d2h_pending_release_req_ids = set()
    worker._metaserver_failed_ext_ids = set()
    worker._aborted_recv_req_ids = set()
    worker.start_load_kv(meta)
    done_sending, done_recving = worker.get_finished()
    assert done_sending == set()
    assert done_recving == {"req-0-12345678"}
    assert worker.get_block_ids_with_load_errors() == {10, 11, 20}
    assert "req-0-12345678" not in worker.copy_sfa_slots_by_req


@pytest.mark.parametrize(
    "error",
    [
        httpx.HTTPStatusError(
            "not found",
            request=httpx.Request("POST", "http://metaserver"),
            response=httpx.Response(404, request=httpx.Request("POST", "http://metaserver")),
        ),
        httpx.ReadTimeout("read timed out"),
    ],
)
def test_metaserver_terminal_error_does_not_schedule_retry(error):
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._shutdown_event = threading.Event()
    scheduler._metaserver_retry_timers = {}
    scheduler._cancelled_metaserver_requests = set()
    scheduler._failed_recv_req_ids = set()
    failed_future: Future[None] = Future()
    scheduler._metaserver_futures = {"req-0": failed_future}
    failed_future.set_exception(error)

    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.threading.Timer") as timer_cls:
        scheduler._on_metaserver_done(
            failed_future,
            request_id="req-0",
            url="http://metaserver",
            message={"request_id": "req-0"},
        )

    timer_cls.assert_not_called()
    assert "req-0" not in scheduler._metaserver_retry_timers
    assert "req-0" in scheduler._failed_recv_req_ids


def _make_dspark_abort_scheduler(*, max_num_seqs: int = 1, expiry_s: float = 300.0):
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
    scheduler.block_size = [128, 128, 128]
    scheduler.main_group_idx = 0
    scheduler.indexer_group_idx = 1
    scheduler._dspark_context_groups = (2,)
    scheduler._request_trackers = {}
    scheduler._dspark_context_requests = {}
    scheduler._reqs_need_recv = set()
    scheduler._dspark_pending_recv = set()
    scheduler._deferred_finished_req_ids = set()
    scheduler._deferred_finished_timestamps = {}
    scheduler._deferred_finished_expiry_seconds = expiry_s
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(max_num_seqs)
    scheduler._copy_sfa_bindings = {}
    scheduler._d2h_pending_releases = {}
    scheduler._metaserver_lock = threading.Lock()
    scheduler._shutdown_event = threading.Event()
    scheduler._metaserver_futures = {}
    scheduler._metaserver_retry_timers = {}
    scheduler._metaserver_delivered_requests = set()
    scheduler._cancelled_metaserver_requests = set()
    scheduler._failed_recv_req_ids = set()
    scheduler._pending_worker_failed_req_ids = set()
    scheduler._pending_aborted_recv_req_ids = set()
    return scheduler


def _seed_dspark_request(scheduler: SFAPDRD2HScheduler, req_id: str) -> DSparkContextDescriptor:
    ext_id = get_external_request_id(req_id)
    descriptor = DSparkContextDescriptor(ext_id, "gen-1", 6, (2, 22, 38, 58, 74), 4)
    slot = scheduler._copy_sfa_slot_allocator.bind(req_id)
    scheduler._request_trackers[req_id] = ([1], [2])
    scheduler._dspark_context_requests[req_id] = (descriptor, {2: (3,)})
    scheduler._reqs_need_recv.add(req_id)
    scheduler._dspark_pending_recv.add(req_id)
    scheduler._copy_sfa_bindings[req_id] = (slot, 0, 0, 6, False)
    return descriptor


def test_aborted_dspark_request_on_retry_timer_cancels_and_releases_slots_immediately():
    scheduler = _make_dspark_abort_scheduler(max_num_seqs=1)
    req_id = "req-abort-12345678"
    descriptor = _seed_dspark_request(scheduler, req_id)
    retry_timer = MagicMock()
    # Retry timer active with no in-flight HTTP call -> metaserver was never delivered.
    scheduler._metaserver_retry_timers[req_id] = retry_timer

    next_req = SimpleNamespace(
        request_id="req-next-12345678",
        kv_transfer_params={"do_remote_prefill": True},
        prompt_token_ids=[1] * 128,
    )
    assert scheduler.get_num_new_matched_tokens(next_req, 0) == (None, False)

    delay_free, _ = scheduler.request_finished_all_groups(SimpleNamespace(request_id=req_id), ([1], [2], [3]))
    assert delay_free is False
    retry_timer.cancel.assert_called_once_with()
    assert req_id in scheduler._cancelled_metaserver_requests
    assert req_id not in scheduler._dspark_context_requests
    assert req_id not in scheduler._dspark_pending_recv
    assert req_id not in scheduler._deferred_finished_req_ids
    assert scheduler._copy_sfa_slot_allocator.get(req_id) is None
    assert scheduler.get_num_new_matched_tokens(next_req, 0) == (128, True)

    meta = scheduler.build_connector_meta(MagicMock())
    assert req_id in meta.aborted_recv_req_ids

    receiver = DSparkContextReceiver(max_requests=1)
    receiver.register_request(descriptor)
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.request_map = {descriptor.request_id: req_id}
    worker._dest_blocks_by_req = {descriptor.request_id: ([1], [2])}
    worker._dspark_draft_blocks_by_req = {descriptor.request_id: {2: (3,)}}
    worker._cpu_blocks_by_req = {req_id: 1}
    worker.copy_sfa_slots_by_req = {req_id: 0}
    worker._copy_sfa_tail_by_req = {}
    worker._pending_done = set()
    worker._terminal_ext_ids = set()
    worker._invalid_block_ids = set()
    worker._dspark_context_receiver = receiver
    worker._dspark_pending_recv = {req_id}
    worker._deferred_finished_req_ids = set()
    worker._d2h_pending_release_req_ids = set()
    worker._metaserver_failed_ext_ids = set()
    worker._aborted_recv_req_ids = set()
    worker.start_load_kv(meta)
    assert worker.get_finished({req_id}) == (set(), {req_id})
    assert receiver.get_descriptor(descriptor.request_id) is None


def test_aborted_dspark_request_stops_retrying_when_inflight_metaserver_fails():
    scheduler = _make_dspark_abort_scheduler(max_num_seqs=1)
    req_id = "req-inflight-12345678"
    _seed_dspark_request(scheduler, req_id)
    in_flight_future: Future[None] = Future()
    scheduler._metaserver_futures[req_id] = in_flight_future

    delay_free, _ = scheduler.request_finished_all_groups(SimpleNamespace(request_id=req_id), ([1], [2], [3]))
    assert delay_free is True
    assert req_id in scheduler._deferred_finished_req_ids

    in_flight_future.set_exception(httpx.ConnectError("connection refused"))
    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.threading.Timer") as timer_cls:
        scheduler._on_metaserver_done(
            in_flight_future,
            request_id=req_id,
            url="http://metaserver",
            message={"request_id": "req-inflight"},
        )
    timer_cls.assert_not_called()
    assert req_id not in scheduler._metaserver_retry_timers
    assert req_id in scheduler._failed_recv_req_ids

    next_req = SimpleNamespace(
        request_id="req-next-12345678",
        kv_transfer_params={"do_remote_prefill": True},
        prompt_token_ids=[1] * 128,
    )
    assert scheduler.get_num_new_matched_tokens(next_req, 0) == (128, True)
    assert req_id not in scheduler._dspark_context_requests
    assert scheduler._copy_sfa_slot_allocator.get(req_id) is None


def test_expired_deferred_dspark_request_releases_slots_to_prevent_deadlock():
    scheduler = _make_dspark_abort_scheduler(max_num_seqs=1, expiry_s=60.0)
    req_id = "req-stale-12345678"
    _seed_dspark_request(scheduler, req_id)
    scheduler._metaserver_delivered_requests.add(req_id)

    now = [1000.0]
    next_req = SimpleNamespace(
        request_id="req-next-12345678",
        kv_transfer_params={"do_remote_prefill": True},
        prompt_token_ids=[1] * 128,
    )
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.time.monotonic",
        side_effect=lambda: now[0],
    ):
        delay_free, _ = scheduler.request_finished_all_groups(SimpleNamespace(request_id=req_id), ([1], [2], [3]))
        assert delay_free is True
        assert scheduler.get_num_new_matched_tokens(next_req, 0) == (None, False)

        now[0] = 1061.0
        assert scheduler.get_num_new_matched_tokens(next_req, 0) == (128, True)

    assert req_id not in scheduler._dspark_context_requests
    assert req_id not in scheduler._deferred_finished_req_ids
    assert scheduler._copy_sfa_slot_allocator.get(req_id) is None
    meta = scheduler.build_connector_meta(MagicMock())
    assert req_id in meta.aborted_recv_req_ids


@pytest.mark.parametrize(
    ("p_tp", "d_tp", "p_rank", "expected_d_rank"),
    [
        (8, 8, 7, 7),
        (8, 4, 0, 0),
        (8, 4, 3, 1),
        (8, 4, 7, 3),
        # 16 -> 4 fold (tp_ratio=4): the unequal-TP topology this connector targets.
        (16, 4, 0, 0),
        (16, 4, 3, 0),
        (16, 4, 4, 1),
        (16, 4, 15, 3),
    ],
)
def test_prefill_to_decode_tp_rank_mapping(p_tp, d_tp, p_rank, expected_d_rank):
    assert (
        SFAPDRD2HProducerWorker._map_prefill_rank_to_decode_rank(
            prefill_tp_size=p_tp,
            decode_tp_size=d_tp,
            prefill_tp_rank=p_rank,
        )
        == expected_d_rank
    )


@pytest.mark.parametrize(
    ("dp_rank", "tp_size", "expected_port"),
    [
        # Single-host DP4 (tp_size=4): global ranks 0..3 -> disjoint port ranges.
        (0, 4, 1000),
        (1, 4, 1004),
        (2, 4, 1008),
        (3, 4, 1012),
        # Multi-host DP4: same global-rank formula applies per host (host disambiguates).
        (3, 4, 1012),
        # Unequal-TP decode side (D tp_size=4), wider DP.
        (5, 4, 1020),
    ],
)
def test_d_side_control_plane_port_uses_global_dp_rank(dp_rank, tp_size, expected_port):
    """SFAPDRD2HScheduler must derive the TP control-plane port from the GLOBAL
    data_parallel_rank (never the per-host local rank) so single-host and
    multi-host DP both get disjoint per-engine port ranges."""
    kv_port = 1000
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16))],
        num_blocks=8,
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_port=kv_port, engine_id="d0"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=0,  # SPMD local rank; must NOT drive the port
            data_parallel_size=8,
            data_parallel_size_local=4,
        ),
    )
    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.get_ip",
            return_value="decode-host",
        ),
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.infer_sfa_component_group_ids",
            return_value=(0, 0),
        ),
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler.ThreadPoolExecutor",
            return_value=MagicMock(),
        ),
    ):
        scheduler = SFAPDRD2HScheduler(vllm_config, use_layerwise=True, kv_cache_config=kv_cache_config)

    assert scheduler.side_channel_port == expected_port
    # Guard: never derive the port from the per-host local rank (which is 0 here).
    assert scheduler.side_channel_port != kv_port + 0 * tp_size or dp_rank == 0


@pytest.mark.parametrize(
    ("p_tp", "d_tp", "p_rank"),
    [
        (4, 8, 0),
        (8, 3, 0),
        (0, 1, 0),
        (8, 4, 8),
    ],
)
def test_prefill_to_decode_tp_rank_mapping_rejects_invalid_topology(
    p_tp,
    d_tp,
    p_rank,
):
    with pytest.raises(ValueError):
        SFAPDRD2HProducerWorker._map_prefill_rank_to_decode_rank(
            prefill_tp_size=p_tp,
            decode_tp_size=d_tp,
            prefill_tp_rank=p_rank,
        )


def test_read_thread_propagates_bind_failure_without_hanging():
    state = _make_read_thread()._state
    thread = MembPullReadThread(
        tp_rank=0,
        side_channel_port=12345,
        engine=MagicMock(),
        state=state,
    )

    with patch(
        "vllm.utils.network_utils.make_zmq_socket",
        side_effect=OSError("address already in use"),
    ):
        thread.start()
        assert thread.ready_event.wait(timeout=1)
        thread.join(timeout=1)

    assert isinstance(thread.startup_error, OSError)
    assert not thread.is_alive()


def test_scheduler_shutdown_cancels_rendezvous_and_executor():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._shutdown_event = threading.Event()
    scheduler._metaserver_retry_timers = {}
    scheduler._cancelled_metaserver_requests = set()
    pending_future: Future[None] = Future()
    scheduler._metaserver_futures = {"req-0": pending_future}
    scheduler.executor = MagicMock()

    scheduler.shutdown()

    assert pending_future.cancelled()
    scheduler.executor.shutdown.assert_called_once_with(
        wait=False,
        cancel_futures=True,
    )


def test_connector_shutdown_delegates_to_active_components():
    connector = SfaRemoteD2HConnector.__new__(SfaRemoteD2HConnector)
    connector.connector_worker = MagicMock()
    connector.connector_scheduler = MagicMock()

    connector.shutdown()

    connector.connector_worker.shutdown.assert_called_once_with()
    connector.connector_scheduler.shutdown.assert_called_once_with()


def test_connector_layerwise_reuse_wait_delegates_to_existing_gate():
    connector = SfaRemoteD2HConnector.__new__(SfaRemoteD2HConnector)
    connector.connector_worker = MagicMock()

    connector.wait_for_layer_reuse(3)

    connector.connector_worker.wait_for_layer_reuse.assert_called_once_with(3)


# ---------------------------------------------------------------------------
# Contributor-group split (unequal P/D TP)
# ---------------------------------------------------------------------------


def _make_indexer_only_read_thread(indexer_dest: list[int], main_dest: list[int] | None = None) -> MembPullReadThread:
    thread = MembPullReadThread.__new__(MembPullReadThread)
    thread.tp_rank = 0
    thread._state = ConsumerReadState(
        num_blocks=64,
        tp_size=1,
        layer_metadata={},
        main_name_to_idx={},
        cpu_pools=[],
        main_gva_bases=[],
        main_block_lens=[],
        indexer_tensors=[],
        indexer_scale_tensors=[],
        dest_blocks_by_req={"req-0": (main_dest or [], indexer_dest)},
        get_offload_layer_id=lambda _: 0,
    )
    return thread


def test_member0_pulls_main_and_indexer_slice():
    # ratio=2: member 0 pulls main (replicated, no split) + its indexer half.
    thread = _make_indexer_only_read_thread([10, 11, 12, 13], main_dest=[20, 21])
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000)

    local, peer, lengths, info = thread._build_req_descriptors(
        layer,
        "req-0",
        p_main_block_ids=[1, 2],
        p_indexer_block_ids=[7, 8, 9, 10],
        want_info=True,
        group_member_idx=0,
        ratio=2,
    )

    assert info is not None
    assert info["n_main"] == 2  # member 0 pulls the whole main share
    assert info["n_indexer"] == 2  # and the first half of the indexer
    # indexer half = d blocks [10, 11] -> d_base 8000 + {10,11}*5. Adjacent
    # indexer blocks coalesce into one transfer, so assert the pulled d-block
    # ids rather than individual local pointers.
    assert info["d_indexer_ids"] == [10, 11]
    assert 8050 in local  # coalesced head of [10, 11]
    assert 8060 not in local and 8065 not in local


def test_nonzero_member_skips_main_and_pulls_other_indexer_slice():
    thread = _make_indexer_only_read_thread([10, 11, 12, 13])
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000)

    local, peer, lengths, info = thread._build_req_descriptors(
        layer,
        "req-0",
        p_main_block_ids=[1, 2],
        p_indexer_block_ids=[7, 8, 9, 10],
        want_info=True,
        group_member_idx=1,
        ratio=2,
    )

    assert info is not None
    assert info["n_main"] == 0  # main is contributor-0 only
    assert info["n_indexer"] == 2  # second half of the indexer
    # main K/V destinations absent
    assert 3000 not in local and 4000 not in local
    # indexer second half = d blocks [12, 13]; adjacent blocks coalesce, so
    # assert the pulled d-block ids rather than individual local pointers.
    assert info["d_indexer_ids"] == [12, 13]
    assert 8060 in local  # coalesced head of [12, 13]
    assert 8050 not in local and 8055 not in local


def test_indexer_slices_are_disjoint_and_cover_full_range():
    thread = _make_indexer_only_read_thread([10, 11, 12, 13])
    layer = _make_layer(k_cpu_ptr=None, v_cpu_ptr=None)
    covered: set[int] = set()
    for member in range(4):
        local, _, _, info = thread._build_req_descriptors(
            layer,
            "req-0",
            p_main_block_ids=[],
            p_indexer_block_ids=[7, 8, 9, 10],
            want_info=True,
            group_member_idx=member,
            ratio=4,
        )
        assert info is not None
        d_ids = set(info["d_indexer_ids"])
        assert covered.isdisjoint(d_ids)
        covered |= d_ids
    assert covered == {10, 11, 12, 13}


def test_ratio_one_degenerates_to_full_pull():
    thread = _make_indexer_only_read_thread([10, 11, 12, 13], main_dest=[20, 21])
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000)

    _, _, _, info = thread._build_req_descriptors(
        layer,
        "req-0",
        p_main_block_ids=[1, 2],
        p_indexer_block_ids=[7, 8, 9, 10],
        want_info=True,
        group_member_idx=0,
        ratio=1,
    )

    assert info is not None
    assert info["n_main"] == 2
    assert info["n_indexer"] == 4  # full indexer, no split


def _make_completion_thread() -> MembPullReadThread:
    thread = MembPullReadThread.__new__(MembPullReadThread)
    thread._done_requests = set()
    thread._failed_requests = set()
    thread._done_contributors = {}
    thread._expected_ratio = {}
    thread._lock = threading.Lock()
    return thread


def test_request_done_requires_all_contributors():
    thread = _make_completion_thread()
    thread._record_chunk_done(["req-0"], 0, 4)
    thread._record_chunk_done(["req-0"], 1, 4)
    thread._record_chunk_done(["req-0"], 2, 4)
    assert "req-0" not in thread._done_requests
    thread._record_chunk_done(["req-0"], 3, 4)
    assert "req-0" in thread._done_requests
    # contributor state released once complete
    assert "req-0" not in thread._done_contributors
    assert "req-0" not in thread._expected_ratio


def test_duplicate_contributor_does_not_double_count():
    thread = _make_completion_thread()
    thread._record_chunk_done(["req-0"], 0, 3)
    thread._record_chunk_done(["req-0"], 0, 3)  # same member re-delivers
    thread._record_chunk_done(["req-0"], 1, 3)
    assert "req-0" not in thread._done_requests  # still missing member 2


def test_ratio_one_completes_immediately():
    thread = _make_completion_thread()
    thread._record_chunk_done(["req-0"], 0, 1)
    assert "req-0" in thread._done_requests


def test_discard_requests_clears_partial_contributor_state():
    thread = _make_completion_thread()
    thread._record_chunk_done(["req-0"], 0, 4)
    assert "req-0" in thread._done_contributors
    thread.discard_requests({"req-0"})
    assert "req-0" not in thread._done_contributors
    assert "req-0" not in thread._expected_ratio


def test_pp_request_done_waits_for_every_stage_and_rejects_topology_change():
    thread = _make_completion_thread()

    for contributor in range(3):
        thread._record_chunk_done(["req-0"], contributor, 4)
    assert "req-0" not in thread._done_requests

    thread._record_chunk_done(["req-mismatch"], 0, 4)
    thread._record_chunk_done(["req-mismatch"], 1, 2)
    assert "req-mismatch" in thread._failed_requests
    assert "req-mismatch" not in thread._done_requests

    thread._record_chunk_done(["req-0"], 3, 4)
    assert "req-0" in thread._done_requests


def test_stage_local_reuse_translates_to_global_layer():
    worker = SFAPDRD2HProducerWorker.__new__(SFAPDRD2HProducerWorker)
    worker.pp_rank = 1
    worker.pp_size = 2
    worker.stage_layer_names = ["model.layers.6.self_attn", "model.layers.7.self_attn"]
    worker.wait_for_layer_send = MagicMock()  # type: ignore[method-assign]

    worker.wait_for_layer_reuse(0)

    worker.wait_for_layer_send.assert_called_once_with(6)


def test_pp_producer_requires_structured_mf_meta_ack():
    thread = MembPullSendingThread.__new__(MembPullSendingThread)
    thread.timeout = 0.01
    thread._state = ProducerSendState(
        last_layer_idx=6,
        layer_metadata={},
        p_session="p-session",
        main_group_idx=0,
        indexer_group_idx=0,
        block_sizes=(16,),
        layer_storage_slots={},
        producer_pp_rank=1,
        producer_pp_size=2,
    )
    thread._mf_meta_sent_paths = set()
    dealer = MagicMock()
    dealer.poll.return_value = True
    dealer.recv_multipart.return_value = [b"ACK"]

    with pytest.raises(RuntimeError, match="PP-aware D"):
        thread._send_mf_meta("tcp://d:1", dealer, msgspec.msgpack.Encoder())

    dealer.reset_mock()
    dealer.recv_multipart.return_value = [msgspec.msgpack.encode((MF_META_ACK, SFAPD_PROTOCOL_VERSION))]

    thread._send_mf_meta("tcp://d:1", dealer, msgspec.msgpack.Encoder())

    assert "tcp://d:1" in thread._mf_meta_sent_paths


def test_consumer_scheduler_binds_copy_sfa_tail_at_alloc():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx = 0
    scheduler.indexer_group_idx = 1
    scheduler.engine_id = "decode-engine"
    scheduler.side_channel_host = "decode-host"
    scheduler.side_channel_port = 1234
    scheduler.block_size = [128, 128]
    scheduler.main_block_size = 128
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
    )
    scheduler._request_trackers = {}
    scheduler._reqs_need_recv = set()
    scheduler._dspark_pending_recv = set()
    scheduler._deferred_finished_req_ids = set()
    scheduler._copy_sfa_bindings = {}
    scheduler._d2h_pending_releases = {}
    scheduler._copy_sfa_hot_tokens = 8192
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(4)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._cancelled_metaserver_requests = set()
    scheduler._metaserver_futures = {}
    scheduler._metaserver_retry_timers = {}
    scheduler._submit_metaserver_request = MagicMock()  # type: ignore[method-assign]
    params = {"do_remote_prefill": True, "metaserver": "http://metaserver"}
    request = SimpleNamespace(
        request_id="req-tail",
        kv_transfer_params=params,
        num_computed_tokens=0,
        prompt_token_ids=list(range(10367)),
    )
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1, 2], [3])

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=10367)
    meta = scheduler.build_connector_meta(MagicMock())

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.pool_slot == 0
    assert req_meta.tail_tokens == 127
    assert req_meta.tail_block_index == 80
    assert req_meta.kv_tokens == 10367

    from unittest.mock import patch as _patch

    _cfg = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=True))
    with _patch("vllm_ascend.ascend_config.get_ascend_config", return_value=_cfg):
        finished, _ = scheduler.request_finished_all_groups(request, ([1, 2], [3]))
    # Delayed D2H keeps the request-owned row reserved until every worker
    # retires the batches referencing it (finished_sending handshake).
    assert finished
    assert scheduler._copy_sfa_slot_allocator.get("req-tail") == 0
    scheduler.update_connector_output(SimpleNamespace(finished_sending=["req-tail"], finished_recving=[]))
    assert scheduler._copy_sfa_slot_allocator.get("req-tail") is None


def test_cancelled_receive_completes_once_and_releases_row_once():
    # Review regression: a DSpark request cancelled while its KV receive is
    # still in flight resolves its transport DONE in the same step its
    # delayed-D2H row becomes releasable. The worker must terminal-ack it
    # through finished_recving alone (also reporting it in finished_sending
    # would hit the core scheduler's membership assert on the request that
    # the finished_recving pass already freed), and the scheduler must
    # release the resident row exactly once for that acknowledgement.
    receiver = MagicMock()
    receiver.get_descriptor.return_value = None
    receiver.ready_requests.return_value = {"ext-req-cancel"}
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    worker.tp_size = 1
    worker.tp_rank = 0
    worker._terminal_ext_ids = {"ext-req-cancel"}
    worker.request_map = {"ext-req-cancel": "req-cancel"}
    worker._pending_done = set()
    worker._invalid_block_ids = set()
    worker._dest_blocks_by_req = {}
    worker._dspark_context_receiver = receiver
    worker._dspark_pending_recv = {"req-cancel"}
    worker._deferred_finished_req_ids = set()
    worker.offload_manager = MagicMock()
    worker.offload_manager.d2h_slot_releasable.return_value = True
    worker.copy_sfa_slots_by_req = {"req-cancel": 0}
    worker._cleanup_request_state = MagicMock()  # type: ignore[method-assign]

    done_sending, done_recving = worker.get_finished({"req-cancel"})

    # Single terminal acknowledgement: finished_recving only.
    assert done_recving == {"req-cancel"}
    assert "req-cancel" not in done_sending
    # Worker-side cleanup kept: the resident row released exactly once.
    worker.offload_manager.release_d2h_slots.assert_called_once_with([0])
    assert worker._d2h_pending_release_req_ids == set()
    assert "req-cancel" not in worker._dspark_pending_recv
    cleanup_targets = [call_args.args[0] for call_args in worker._cleanup_request_state.call_args_list]
    assert {"req-cancel"} in cleanup_targets

    # Scheduler side: reserve the delayed release the way the finish path
    # does, then feed the worker's actual output through the completion
    # handler; a duplicate re-delivery must not re-release the row.
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx = 0
    scheduler.indexer_group_idx = 1
    scheduler.engine_id = "decode-engine"
    scheduler.side_channel_host = "decode-host"
    scheduler.side_channel_port = 1234
    scheduler.block_size = [128, 128]
    scheduler.main_block_size = 128
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
    )
    scheduler._request_trackers = {}
    scheduler._reqs_need_recv = set()
    scheduler._dspark_pending_recv = set()
    scheduler._deferred_finished_req_ids = set()
    scheduler._copy_sfa_bindings = {}
    scheduler._d2h_pending_releases = {}
    scheduler._copy_sfa_hot_tokens = 8192
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(4)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._cancelled_metaserver_requests = set()
    scheduler._metaserver_futures = {}
    scheduler._metaserver_retry_timers = {}
    scheduler._submit_metaserver_request = MagicMock()  # type: ignore[method-assign]
    params = {"do_remote_prefill": True, "metaserver": "http://metaserver"}
    request = SimpleNamespace(
        request_id="req-cancel",
        kv_transfer_params=params,
        num_computed_tokens=0,
        prompt_token_ids=list(range(10367)),
    )
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1, 2], [3])

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=10367)
    from unittest.mock import patch as _patch

    _cfg = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=True))
    with _patch("vllm_ascend.ascend_config.get_ascend_config", return_value=_cfg):
        finished, _ = scheduler.request_finished_all_groups(request, ([1, 2], [3]))
    assert finished
    reserved_slot = scheduler._copy_sfa_slot_allocator.get("req-cancel")
    assert reserved_slot is not None
    assert "req-cancel" in scheduler._d2h_pending_releases

    allocator = scheduler._copy_sfa_slot_allocator
    release_calls: list[str] = []
    original_release = allocator.release

    def _count_release(req_id: str) -> None:
        release_calls.append(req_id)
        original_release(req_id)

    allocator.release = _count_release  # type: ignore[method-assign]

    output = SimpleNamespace(finished_sending=list(done_sending), finished_recving=list(done_recving))
    scheduler.update_connector_output(output)
    assert scheduler._copy_sfa_slot_allocator.get("req-cancel") is None
    assert release_calls == ["req-cancel"]
    assert scheduler._d2h_pending_releases == {}
    # Re-delivering the same acknowledgement stays idempotent.
    scheduler.update_connector_output(output)
    assert release_calls == ["req-cancel"]


def test_consumer_scheduler_binds_copy_sfa_dense_row_at_alloc():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx = 0
    scheduler.indexer_group_idx = 1
    scheduler.engine_id = "decode-engine"
    scheduler.side_channel_host = "decode-host"
    scheduler.side_channel_port = 1234
    scheduler.block_size = [128, 128]
    scheduler.main_block_size = 128
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
    )
    scheduler._request_trackers = {}
    scheduler._reqs_need_recv = set()
    scheduler._copy_sfa_bindings = {}
    scheduler._d2h_pending_releases = {}
    scheduler._copy_sfa_hot_tokens = 8192
    scheduler._copy_sfa_slot_allocator = CopySfaTopkSlotAllocator(4)
    scheduler._metaserver_lock = threading.Lock()
    scheduler._cancelled_metaserver_requests = set()
    scheduler._metaserver_futures = {}
    scheduler._metaserver_retry_timers = {}
    scheduler._submit_metaserver_request = MagicMock()  # type: ignore[method-assign]
    params = {"do_remote_prefill": True, "metaserver": "http://metaserver"}
    request = SimpleNamespace(
        request_id="req-dense",
        kv_transfer_params=params,
        num_computed_tokens=0,
        # 128-aligned short prompt: the tail-only path produced no destination
        # at all; the dense path must still bind and copy the full row.
        prompt_token_ids=list(range(4096)),
    )
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1, 2], [3])

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=4096)
    meta = scheduler.build_connector_meta(MagicMock())

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.pool_slot == 0
    assert req_meta.dense is True
    assert req_meta.tail_tokens == 0
    assert req_meta.tail_block_index == 0
    assert req_meta.kv_tokens == 4096


def test_consumer_worker_records_copy_sfa_slot_for_runner():
    worker = SFAPDRD2HConsumerWorker.__new__(SFAPDRD2HConsumerWorker)
    worker.request_map = {}
    worker._dest_blocks_by_req = {}
    worker._cpu_blocks_by_req = {}
    worker.copy_sfa_slots_by_req = {}
    worker._copy_sfa_tail_by_req = {}
    metadata = SimpleNamespace(
        requests=[
            SimpleNamespace(
                req_id="req-tail-internal",
                main_block_ids=[1],
                indexer_block_ids=[2],
                pool_slot=3,
                tail_tokens=7,
                tail_block_index=4,
                kv_tokens=1024,
                dense=False,
            ),
            # Short request: no incomplete tail block, but the dense flag must
            # still create the destination so the pull thread D2Ds the row.
            SimpleNamespace(
                req_id="req-dense-internal",
                main_block_ids=[5],
                indexer_block_ids=[6],
                pool_slot=1,
                tail_tokens=0,
                tail_block_index=0,
                kv_tokens=4096,
                dense=True,
            ),
        ]
    )

    worker.start_load_kv(metadata)

    assert worker.copy_sfa_slots_by_req["req-tail-internal"] == 3
    dest = worker._copy_sfa_tail_by_req[get_external_request_id("req-tail-internal")]
    assert dest.pool_slot == 3
    assert dest.tail_tokens == 7
    assert dest.tail_block_index == 4
    assert dest.dense is False
    assert dest.kv_tokens == 1024

    assert worker.copy_sfa_slots_by_req["req-dense-internal"] == 1
    dense_dest = worker._copy_sfa_tail_by_req[get_external_request_id("req-dense-internal")]
    assert dense_dest.pool_slot == 1
    assert dense_dest.dense is True
    assert dense_dest.kv_tokens == 4096


def test_connector_exposes_copy_sfa_slot_bindings():
    connector = SfaRemoteD2HConnector.__new__(SfaRemoteD2HConnector)
    connector.connector_worker = SimpleNamespace(copy_sfa_slots_by_req={"req-a": 2})
    assert connector.get_copy_sfa_slot_bindings() == {"req-a": 2}


def _make_tail_read_thread(*, tp_rank: int = 0, tp_size: int = 1) -> MembPullReadThread:
    thread = _make_read_thread()
    thread.tp_rank = tp_rank
    thread._state.tp_size = tp_size
    thread._state.dest_blocks_by_req["req-0"] = ([9], [])
    thread._state.copy_sfa_tail_by_req["req-0"] = CopySfaTailDest(pool_slot=1, tail_tokens=3, tail_block_index=0)
    thread._state.topk_k_bases = [100_000]
    thread._state.topk_v_bases = [200_000]
    thread._state.topk_row_tokens = 256
    thread._state.topk_hot_tokens = 128
    thread._state.block_size = 128
    return thread


def test_copy_sfa_tail_d2d_appends_to_every_decode_rank():
    layer = _make_layer(k_cpu_ptr=None, v_cpu_ptr=None, has_indexer=False)
    layer["p_k_len"] = 1280
    layer["p_v_len"] = 2560
    thread = _make_tail_read_thread()

    local, peer, lengths, _ = thread._build_req_descriptors(
        layer,
        "req-0",
        p_main_block_ids=[5],
        p_indexer_block_ids=[],
        want_info=False,
    )

    # dst_token = slot 1 * 256 + 128 + 0 = 384
    assert local == [100_000 + 384 * 10, 200_000 + 384 * 20]
    assert peer == [1000 + 5 * 1280, 2000 + 5 * 2560]
    assert lengths == [3 * 10, 3 * 20]


def test_copy_sfa_tail_d2d_skips_when_last_block_is_not_in_chunk():
    layer = _make_layer(k_cpu_ptr=3000, v_cpu_ptr=4000, has_indexer=False)
    layer["p_k_len"] = 1280
    layer["p_v_len"] = 2560
    thread = _make_tail_read_thread()
    thread._state.copy_sfa_tail_by_req["req-0"] = CopySfaTailDest(pool_slot=1, tail_tokens=3, tail_block_index=8)
    thread._state.dest_blocks_by_req["req-0"] = ([0], [])

    local, peer, lengths, _ = thread._build_req_descriptors(
        layer,
        "req-0",
        p_main_block_ids=[1],
        p_indexer_block_ids=[],
        want_info=False,
        main_start_block=0,
    )

    assert local == [3000, 4000]
    assert peer == [1000 + 1280, 2000 + 2560]
    assert lengths == [1280, 2560]


def _make_dense_read_thread() -> MembPullReadThread:
    thread = _make_read_thread()
    thread.tp_rank = 0
    thread._state.tp_size = 1
    # Enough D-side main blocks for the descriptor-range validation to accept
    # multi-block chunks.
    thread._state.dest_blocks_by_req["req-0"] = ([9, 10, 11, 12, 13], [])
    thread._state.copy_sfa_tail_by_req["req-0"] = CopySfaTailDest(
        pool_slot=1, tail_tokens=0, tail_block_index=0, dense=True, kv_tokens=200
    )
    thread._state.topk_k_bases = [100_000]
    thread._state.topk_v_bases = [200_000]
    thread._state.topk_row_tokens = 512
    thread._state.topk_hot_tokens = 256
    thread._state.block_size = 128
    return thread


def test_copy_sfa_dense_d2d_copies_all_prompt_blocks_into_row():
    layer = _make_layer(k_cpu_ptr=None, v_cpu_ptr=None, has_indexer=False)
    layer["p_k_len"] = 1280
    layer["p_v_len"] = 2560
    thread = _make_dense_read_thread()

    local, peer, lengths, _ = thread._build_req_descriptors(
        layer,
        "req-0",
        p_main_block_ids=[5, 6, 7],
        p_indexer_block_ids=[],
        want_info=False,
    )

    # Row 1, blocks 0..1 at tokens [512, 640); the last block is partial
    # (200 - 128 = 72 tokens). Consecutive P blocks coalesce into one run.
    assert local == [100_000 + 512 * 10, 200_000 + 512 * 20]
    assert peer == [1000 + 5 * 1280, 2000 + 5 * 2560]
    assert lengths == [128 * 10 + 72 * 10, 128 * 20 + 72 * 20]


def test_copy_sfa_dense_d2d_skips_chunk_outside_prompt_blocks():
    layer = _make_layer(k_cpu_ptr=None, v_cpu_ptr=None, has_indexer=False)
    layer["p_k_len"] = 1280
    layer["p_v_len"] = 2560
    thread = _make_dense_read_thread()

    # The chunk carries blocks 3..4 but the 200-token prompt only owns blocks
    # 0..1: nothing to D2D from this chunk.
    local, peer, lengths, _ = thread._build_req_descriptors(
        layer,
        "req-0",
        p_main_block_ids=[8, 9],
        p_indexer_block_ids=[],
        want_info=False,
        main_start_block=3,
    )

    assert local == []
    assert peer == []
    assert lengths == []


def test_consumer_scheduler_reports_every_pulled_group_as_loaded():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx = 1
    scheduler.indexer_group_idx = 0
    scheduler._dspark_context_groups = (2,)
    pulling = SimpleNamespace(kv_transfer_params={"do_remote_prefill": True})

    assert scheduler.get_loaded_kv_cache_group_ids(pulling) == (0, 1, 2)
    # The rendezvous clears the flag once the pull is registered, and a request
    # without it restores no remote blocks.
    for params in ({"do_remote_prefill": False}, {}):
        assert scheduler.get_loaded_kv_cache_group_ids(SimpleNamespace(kv_transfer_params=params)) == ()


def test_consumer_scheduler_without_dspark_reports_only_main_and_indexer():
    scheduler = SFAPDRD2HScheduler.__new__(SFAPDRD2HScheduler)
    scheduler.main_group_idx = 0
    scheduler.indexer_group_idx = 0
    scheduler._dspark_context_groups = ()

    request = SimpleNamespace(kv_transfer_params={"do_remote_prefill": True})

    assert scheduler.get_loaded_kv_cache_group_ids(request) == (0,)


def test_producer_scheduler_reports_no_loaded_group():
    scheduler = SFAPDRD2HProducerScheduler.__new__(SFAPDRD2HProducerScheduler)
    request = SimpleNamespace(kv_transfer_params={"do_remote_decode": True})

    assert scheduler.get_loaded_kv_cache_group_ids(request) == ()


def test_loaded_group_ids_hook_is_version_gated():
    assert "get_loaded_kv_cache_group_ids" in SfaRemoteD2HConnector.__dict__


def test_connector_reports_the_groups_its_scheduler_restores():
    connector = SfaRemoteD2HConnector.__new__(SfaRemoteD2HConnector)
    connector.connector_scheduler = MagicMock()
    connector.connector_scheduler.get_loaded_kv_cache_group_ids.return_value = (0, 1)

    assert connector.get_loaded_kv_cache_group_ids(MagicMock()) == (0, 1)

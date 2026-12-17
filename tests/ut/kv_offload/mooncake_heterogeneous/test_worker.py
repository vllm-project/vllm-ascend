# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous import (
    worker as worker_module,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.metadata import (
    MooncakeHeterogeneousConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.worker import (
    MooncakeHeterogeneousConnectorWorker,
)

from .helpers import (
    DECODE_HOST,
    DECODE_RPC_PORT,
    FUSED_BLOCK_BYTES,
    LAYER_NAMES,
    make_kv_caches,
    make_layout,
    make_vllm_config,
)

# Worker
# --------------------------------------------------------------------------


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> MooncakeHeterogeneousConnectorWorker:
    def initialize_base(self, vllm_config, engine_id, kv_cache_config):
        self.vllm_config = vllm_config
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self.engine_id = engine_id
        self.kv_cache_config = kv_cache_config
        self.num_blocks = 4
        self.tp_rank = 0
        self.side_channel_host = "127.0.0.1"
        self.engine = MagicMock()
        self.engine.batch_transfer_sync_write.return_value = 0
        self.te_rpc_port = DECODE_RPC_PORT
        self.xfer_handshake_metadata = None

    monkeypatch.setattr(MooncakeBaseConnectorWorker, "__init__", initialize_base)
    # The NPU backend is faked only when a real device is absent, so install the
    # stream-sync stub for the duration of the test.
    monkeypatch.setattr(worker_module.torch, "npu", MagicMock(), raising=False)
    instance = MooncakeHeterogeneousConnectorWorker(make_vllm_config(), "engine-p", MagicMock())
    instance.layer_name_to_spec_index = {}
    instance.kv_cache_specs = []
    return instance


def send_metadata(
    transfer_id: str = "transfer-0", block_ids: tuple[int, ...] = (0, 1)
) -> MooncakeHeterogeneousConnectorMetadata:
    metadata = MooncakeHeterogeneousConnectorMetadata()
    metadata.add_send_request("p-request", transfer_id, list(block_ids))
    return metadata


def test_transport_engine_selection_uses_the_heterogeneous_transport(
    worker: MooncakeHeterogeneousConnectorWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = MagicMock()
    global_te = MagicMock()
    global_te.get_transfer_engine.return_value = engine
    monkeypatch.setattr(worker_module, "global_te", global_te)
    worker._rdma_host = "10.10.0.2"
    worker._device_name = "mlx5_2"
    worker._verify_build = False

    assert worker._get_transfer_engine("npu:0") is engine
    global_te.get_transfer_engine.assert_called_once_with(
        "10.10.0.2", device_name="mlx5_2", heterogeneous=True, verify_heterogeneous_build=False
    )


def test_host_defaults_fall_back_to_the_side_channel(
    worker: MooncakeHeterogeneousConnectorWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_te = MagicMock()
    monkeypatch.setattr(worker_module, "global_te", global_te)

    worker._get_transfer_engine("npu:0")

    global_te.get_transfer_engine.assert_called_once_with(
        "127.0.0.1", device_name="npu:0", heterogeneous=True, verify_heterogeneous_build=True
    )
    assert worker.advertise_host == "127.0.0.1"


def test_advertise_host_prefers_config_then_rdma_host(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    worker._rdma_host = "10.10.0.2"
    assert worker.advertise_host == "10.10.0.2"

    worker._advertise_host = "203.0.113.7"
    assert worker.advertise_host == "203.0.113.7"


def test_adapter_port_follows_kv_port_and_tp_rank(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    assert worker.adapter_port == 5000 + worker.tp_rank


def test_layer_metadata_records_base_address_and_block_bytes(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    caches = make_kv_caches()

    worker._build_layer_metadata(caches)

    for layer_name, cache_pair in caches.items():
        descriptor = worker.layer_metadata[layer_name]
        assert descriptor.kv_caches_base_addr == [cache_pair[0].data_ptr(), cache_pair[1].data_ptr()]
        assert descriptor.block_len == [FUSED_BLOCK_BYTES // 2] * 2


def test_mamba_layers_are_rejected_at_registration(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    worker.layer_name_to_spec_index = {"model.layers.0.linear_attn": 0}
    worker.kv_cache_specs = [MagicMock(spec=MambaSpec)]

    # Failing here beats streaming state Decode cannot interpret.
    with pytest.raises(NotImplementedError, match="Mamba"):
        worker._validate_supported_specs()


def test_supported_layers_pass_validation(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    worker.layer_name_to_spec_index = {"model.layers.0.self_attn": 0}
    worker.kv_cache_specs = [MagicMock()]

    worker._validate_supported_specs()


def test_register_kv_caches_skips_the_v2_handshake(
    worker: MooncakeHeterogeneousConnectorWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    caches = make_kv_caches()
    monkeypatch.setattr(
        MooncakeBaseConnectorWorker,
        "register_kv_caches",
        lambda self, kv_caches: setattr(self, "kv_caches", kv_caches),
    )
    worker.adapter = MagicMock()
    start_bootstrap = MagicMock()
    monkeypatch.setattr(worker, "_start_bootstrap", start_bootstrap)
    worker.layer_name_to_spec_index = {name: 0 for name in LAYER_NAMES}
    worker.kv_cache_specs = [MagicMock(), MagicMock()]

    worker.register_kv_caches(caches)

    # Decode learns addresses from the bootstrap server, not this payload.
    assert worker.xfer_handshake_metadata is None
    assert set(worker.layer_metadata) == set(LAYER_NAMES)
    worker.adapter.start.assert_called_once_with()
    start_bootstrap.assert_called_once_with()


def test_destination_blocks_are_selected_by_transfer_id(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    layout = {"req_blocks": {"d-other": ("transfer-other", [[9, 9]]), "d-mine": ("transfer-0", [[3, 4]])}}

    # Picking "the first entry" would overwrite another request's blocks.
    assert worker._destination_block_ids(layout, "transfer-0") == [3, 4]
    assert worker._destination_block_ids({"req_blocks": {}}, "transfer-0") == []
    assert worker._destination_block_ids({}, "transfer-0") == []


@pytest.mark.parametrize(
    "local,destination,expected",
    [
        ([1, 2, 3, 4], [3, 4], [3, 4]),
        ([1, 2], [3, 4], [1, 2]),
        ([1], [3, 4], None),
        ([1, 2], [], None),
    ],
)
def test_block_count_alignment(
    worker: MooncakeHeterogeneousConnectorWorker, local: list[int], destination: list[int], expected: list[int] | None
) -> None:
    assert worker._align_block_ids("p", "t", local, destination) == expected


def test_split_cache_is_merged_into_the_fused_layout(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    layer_name = LAYER_NAMES[0]
    k_cache = torch.arange(2 * 2 * 1 * 2, dtype=torch.float32).reshape(2, 2, 1, 2)
    v_cache = -k_cache - 1
    worker.kv_caches = {layer_name: [k_cache, v_cache]}

    fused = worker._merge_into_destination_layout(layer_name, [1])

    assert fused is not None
    # (blocks, tokens, heads, dim) -> (blocks, heads, tokens, 2 * dim), k first.
    assert fused.shape == (1, 1, 2, 4)
    for token in range(2):
        assert torch.equal(fused[0, 0, token, :2], k_cache[1, token, 0, :])
        assert torch.equal(fused[0, 0, token, 2:], v_cache[1, token, 0, :])


def test_merge_selects_the_requested_blocks(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    layer_name = LAYER_NAMES[0]
    k_cache = torch.arange(4 * 2 * 1 * 2, dtype=torch.float32).reshape(4, 2, 1, 2)
    worker.kv_caches = {layer_name: [k_cache, k_cache + 100]}

    fused = worker._merge_into_destination_layout(layer_name, [3, 1])

    assert fused is not None
    assert torch.equal(fused[0, 0, :, :2], k_cache[3, :, 0, :])
    assert torch.equal(fused[1, 0, :, :2], k_cache[1, :, 0, :])


@pytest.mark.parametrize("caches", [[torch.zeros(4, 2, 1, 2)], [torch.zeros(4, 2, 2), torch.zeros(4, 2, 2)]])
def test_unconvertible_cache_is_transferred_raw(
    worker: MooncakeHeterogeneousConnectorWorker, caches: list[torch.Tensor]
) -> None:
    worker.kv_caches = {"odd": caches}

    assert worker._merge_into_destination_layout("odd", [0]) is None


def test_contiguous_decode_blocks_are_coalesced(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    """Consecutive blocks on both ends become one transfer entry per layer."""
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    layout = make_layout(destination_block_ids=[3, 4], decode_block_len=FUSED_BLOCK_BYTES)

    addresses = worker._build_transfer_addresses("transfer-0", [0, 1], [3, 4], layout)
    assert addresses is not None
    sources, destinations, lengths = addresses

    # Two layers, one entry each: the two blocks are contiguous on both sides.
    assert len(sources) == len(destinations) == len(lengths) == len(LAYER_NAMES)
    assert lengths == [2 * FUSED_BLOCK_BYTES] * len(LAYER_NAMES)
    for layer_index in range(len(LAYER_NAMES)):
        base = 0x10000 + layer_index * 0x1000
        assert destinations[layer_index] == base + 3 * FUSED_BLOCK_BYTES
        # The merged run starts at the first staged block of the layer.
        assert sources[layer_index] == worker._staging["transfer-0"][layer_index].data_ptr()
    assert len(worker._staging["transfer-0"]) == len(LAYER_NAMES)


def test_non_contiguous_decode_blocks_are_not_coalesced(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    # Decode allocated the two blocks apart, so no run can be merged.
    layout = make_layout(destination_block_ids=[3, 9], decode_block_len=FUSED_BLOCK_BYTES)

    addresses = worker._build_transfer_addresses("transfer-0", [0, 1], [3, 9], layout)
    assert addresses is not None
    sources, destinations, lengths = addresses

    per_layer = 2
    assert len(sources) == len(destinations) == len(lengths) == len(LAYER_NAMES) * per_layer
    assert lengths == [FUSED_BLOCK_BYTES] * len(lengths)
    for layer_index in range(len(LAYER_NAMES)):
        start = layer_index * per_layer
        base = 0x10000 + layer_index * 0x1000
        assert destinations[start : start + per_layer] == [base + 3 * FUSED_BLOCK_BYTES, base + 9 * FUSED_BLOCK_BYTES]
        assert sources[start + 1] - sources[start] == FUSED_BLOCK_BYTES


def test_source_length_uses_the_staged_stride_and_destination_its_own_size(
    worker: MooncakeHeterogeneousConnectorWorker,
) -> None:
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    layout = make_layout(destination_block_ids=[0, 1], decode_block_len=2 * FUSED_BLOCK_BYTES)

    addresses = worker._build_transfer_addresses("transfer-0", [0, 1], [0, 1], layout)
    assert addresses is not None
    _sources, destinations, lengths = addresses

    assert lengths[0] == FUSED_BLOCK_BYTES
    assert destinations[1] - destinations[0] == 2 * FUSED_BLOCK_BYTES


def test_raw_sized_cache_falls_back_to_direct_addresses(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    single = torch.zeros(4, 2, 8)
    worker.kv_caches = {"plain": [single]}
    worker._build_layer_metadata(worker.kv_caches)
    layout = {
        "layer_metadata": {"plain": {"kv_caches_base_addr": [0x2000], "block_len": [64]}},
        "req_blocks": {"d-0": ("transfer-0", [[1]])},
    }

    addresses = worker._build_transfer_addresses("transfer-0", [2], [1], layout)
    assert addresses is not None
    sources, destinations, lengths = addresses

    assert sources == [single.data_ptr() + 2 * single.stride(0) * single.element_size()]
    assert destinations == [0x2000 + 64]
    assert lengths == [single.stride(0) * single.element_size()]


def test_missing_decode_layer_fails_the_whole_request(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    """A partially described layout must never be reported as a successful push."""
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    partial = make_layout(destination_block_ids=[3, 4], decode_block_len=FUSED_BLOCK_BYTES)
    partial["layer_metadata"].pop(LAYER_NAMES[0])
    worker.adapter = MagicMock()
    worker.adapter.get_remote_metadata.return_value = partial

    worker.start_load_kv(send_metadata())

    worker.engine.batch_transfer_sync_write.assert_not_called()
    worker.adapter.mark_transfer_done.assert_called_once_with("transfer-0", ok=False)
    assert worker.get_transfer_results().finished_sending == {"p-request"}


def test_timed_out_transfer_is_abandoned_in_the_adapter(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    """A timeout must tell the adapter, so late metadata cannot open a dead round."""
    worker.adapter = MagicMock()
    worker.adapter.get_remote_metadata.return_value = None
    worker.adapter.wait_for_metadata.return_value = None

    worker.start_load_kv(send_metadata())

    worker.adapter.abandon_transfer.assert_called_once_with("transfer-0")
    assert worker.get_transfer_results().finished_sending == {"p-request"}


def test_ready_transfer_is_pushed_before_a_missing_one_is_awaited(
    worker: MooncakeHeterogeneousConnectorWorker,
) -> None:
    """A request whose layout already arrived must not queue behind a stalled one."""
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    ready_layout = make_layout(
        transfer_id="transfer-ready", destination_block_ids=[3, 4], decode_block_len=FUSED_BLOCK_BYTES
    )
    events: list[tuple] = []
    worker.adapter = MagicMock()
    worker.adapter.get_remote_metadata.side_effect = (
        lambda transfer_id: ready_layout if transfer_id == "transfer-ready" else None
    )

    def _wait(transfer_id, timeout_s, poll_interval_s):
        events.append(("wait", transfer_id))
        return None

    def _write(*args, **kwargs):
        events.append(("write",))
        return 0

    worker.adapter.wait_for_metadata.side_effect = _wait
    worker.engine.batch_transfer_sync_write.side_effect = _write

    metadata = MooncakeHeterogeneousConnectorMetadata()
    metadata.add_send_request("p-missing", "transfer-missing", [0, 1])
    metadata.add_send_request("p-ready", "transfer-ready", [0, 1])

    worker.start_load_kv(metadata)

    # The ready request is transferred before anything waits on the stalled one.
    assert events[0] == ("write",)


def test_metadata_waits_share_one_deadline(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    """The batch must not multiply the timeout by the number of stalled requests."""
    import time as time_module

    worker._metadata_timeout_s = 1.0
    worker.adapter = MagicMock()
    worker.adapter.get_remote_metadata.return_value = None
    timeouts: list[float] = []

    def _wait(transfer_id, timeout_s, poll_interval_s):
        timeouts.append(timeout_s)
        time_module.sleep(0.4)
        return None

    worker.adapter.wait_for_metadata.side_effect = _wait
    metadata = MooncakeHeterogeneousConnectorMetadata()
    metadata.add_send_request("p-a", "transfer-a", [0, 1])
    metadata.add_send_request("p-b", "transfer-b", [0, 1])

    worker.start_load_kv(metadata)

    assert len(timeouts) == 2
    # The second wait gets what is left of one shared budget, not a fresh timeout.
    assert timeouts[1] < timeouts[0]
    assert timeouts[0] <= 1.0


def test_start_load_kv_rejects_foreign_metadata(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    with pytest.raises(TypeError, match="Unexpected connector metadata"):
        worker.start_load_kv(MooncakeConnectorMetadata())


def test_missing_decode_metadata_fails_the_request_and_releases_blocks(
    worker: MooncakeHeterogeneousConnectorWorker,
) -> None:
    worker.adapter = MagicMock()
    worker.adapter.wait_for_metadata.return_value = None

    worker.start_load_kv(send_metadata())

    worker.engine.batch_transfer_sync_write.assert_not_called()
    # Reporting the request is the only thing that frees the Prefill blocks.
    assert worker.get_transfer_results().finished_sending == {"p-request"}


def test_successful_push_writes_every_layer_and_reports_finished(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    worker.adapter = MagicMock()
    layout = make_layout(destination_block_ids=[3, 4], decode_block_len=FUSED_BLOCK_BYTES)
    worker.adapter.get_remote_metadata.return_value = layout
    worker.adapter.wait_for_metadata.return_value = layout

    worker.start_load_kv(send_metadata())

    worker.engine.batch_transfer_sync_write.assert_called_once()
    session_id, sources, destinations, lengths = worker.engine.batch_transfer_sync_write.call_args[0]
    assert session_id == f"{DECODE_HOST}:{DECODE_RPC_PORT}"
    # Contiguous decode blocks coalesce into one entry per layer.
    assert len(sources) == len(destinations) == len(lengths) == len(LAYER_NAMES)
    worker.adapter.mark_transfer_done.assert_called_once_with("transfer-0", ok=True)
    assert worker.get_transfer_results().finished_sending == {"p-request"}


def test_failed_push_still_releases_the_request(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    worker.engine.batch_transfer_sync_write.return_value = -1
    worker.adapter = MagicMock()
    layout = make_layout(destination_block_ids=[3, 4], decode_block_len=FUSED_BLOCK_BYTES)
    worker.adapter.get_remote_metadata.return_value = layout
    worker.adapter.wait_for_metadata.return_value = layout

    worker.start_load_kv(send_metadata())

    worker.adapter.mark_transfer_done.assert_called_once_with("transfer-0", ok=False)
    assert worker.get_transfer_results().finished_sending == {"p-request"}


def test_transfer_engine_exception_still_reports_failure(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    """A raising native transfer must not skip completion reporting."""
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    worker.engine.batch_transfer_sync_write.side_effect = RuntimeError("driver boom")
    worker.adapter = MagicMock()
    layout = make_layout(destination_block_ids=[3, 4], decode_block_len=FUSED_BLOCK_BYTES)
    worker.adapter.get_remote_metadata.return_value = layout
    worker.adapter.wait_for_metadata.return_value = layout

    worker.start_load_kv(send_metadata())

    # Reporting is what releases the blocks and unblocks Decode.
    worker.adapter.mark_transfer_done.assert_called_once_with("transfer-0", ok=False)
    assert worker.get_transfer_results().finished_sending == {"p-request"}


def test_bootstrap_registration_retries_transient_errors(
    worker: MooncakeHeterogeneousConnectorWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout while the server starts up must be retried, not fatal."""
    import httpx

    attempts = []

    class _TimingOutClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, *args, **kwargs):
            attempts.append(1)
            raise httpx.ConnectTimeout("bootstrap server not up yet")

    monkeypatch.setattr(worker_module, "make_zmq_path", lambda scheme, host, port: f"{scheme}://{host}:{port}")
    monkeypatch.setattr(worker_module, "get_mooncake_bootstrap_addr", lambda _config: ("127.0.0.1", 1234))
    monkeypatch.setattr(worker_module, "should_launch_bootstrap_server", lambda _config: False)
    monkeypatch.setattr(worker_module, "_BOOTSTRAP_RETRIES", 2)
    monkeypatch.setattr(worker_module, "_BOOTSTRAP_INTERVAL_S", 0)
    monkeypatch.setattr(httpx, "Client", _TimingOutClient)

    worker._start_bootstrap()

    assert len(attempts) == 2


def test_transfer_without_decode_blocks_is_failed(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    worker.adapter = MagicMock()
    worker.adapter.wait_for_metadata.return_value = make_layout(destination_block_ids=[])

    worker.start_load_kv(send_metadata())

    worker.engine.batch_transfer_sync_write.assert_not_called()
    worker.adapter.mark_transfer_done.assert_called_once_with("transfer-0", ok=False)
    assert worker.get_transfer_results().finished_sending == {"p-request"}


def test_staging_buffers_are_released_after_completion(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    caches = make_kv_caches()
    worker.kv_caches = caches
    worker._build_layer_metadata(caches)
    worker.adapter = MagicMock()
    layout = make_layout(destination_block_ids=[3, 4], decode_block_len=FUSED_BLOCK_BYTES)
    worker.adapter.get_remote_metadata.return_value = layout
    worker.adapter.wait_for_metadata.return_value = layout

    worker.start_load_kv(send_metadata())
    assert worker._staging["transfer-0"]

    worker.get_transfer_results()

    # The write is done, so the async source memory can be reclaimed.
    assert "transfer-0" not in worker._staging


def test_completions_are_reported_once(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    worker.adapter = MagicMock()
    worker.adapter.wait_for_metadata.return_value = None
    worker.start_load_kv(send_metadata())

    assert worker.get_transfer_results().finished_sending == {"p-request"}
    assert worker.get_transfer_results().finished_sending == set()


def test_prefill_reports_no_load_errors(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    assert worker.get_block_ids_with_load_errors() == set()


def test_shutdown_stops_adapter_and_bootstrap(worker: MooncakeHeterogeneousConnectorWorker) -> None:
    worker.adapter = MagicMock()
    worker.bootstrap_server = MagicMock()
    bootstrap_server: MagicMock = worker.bootstrap_server

    worker.shutdown()

    worker.adapter.stop.assert_called_once_with()
    bootstrap_server.shutdown.assert_called_once_with()
    assert worker.bootstrap_server is None


def test_worker_rejects_non_positive_metadata_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MooncakeBaseConnectorWorker, "__init__", lambda self, *args: None)

    with pytest.raises(ValueError, match="metadata timeouts must be positive"):
        MooncakeHeterogeneousConnectorWorker(
            make_vllm_config(extra_config={"metadata_timeout_s": 0}), "engine-p", MagicMock()
        )


def test_extra_config_must_be_a_dict() -> None:
    vllm_config = make_vllm_config()
    vllm_config.kv_transfer_config.kv_connector_extra_config = ["not-a-dict"]

    with pytest.raises(ValueError, match="must be a dict"):
        worker_module.extra_config_of(vllm_config)


@pytest.mark.parametrize(
    "extra_config,message",
    [
        ({"rdma_host": 5}, "rdma_host must be a string"),
        ({"port_offset": "8"}, "port_offset must be a number"),
        ({"metadata_timeout_s": True}, "metadata_timeout_s must be a number"),
        ({"verify_mooncake_build": "yes"}, "verify_mooncake_build must be a boolean"),
    ],
)
def test_extra_config_values_are_validated(
    monkeypatch: pytest.MonkeyPatch, extra_config: dict[str, Any], message: str
) -> None:
    monkeypatch.setattr(MooncakeBaseConnectorWorker, "__init__", lambda self, *args: None)

    with pytest.raises(ValueError, match=message):
        MooncakeHeterogeneousConnectorWorker(make_vllm_config(extra_config=extra_config), "engine-p", MagicMock())

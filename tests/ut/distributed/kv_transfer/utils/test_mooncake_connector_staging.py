# SPDX-License-Identifier: Apache-2.0
"""Staging batch geometry, bank reuse order, and Host boundary checks."""

from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from ..kv_p2p.mooncake_sfa.test_dsa_pd_mooncake_connector_v2 import make_reader

CHUNK = 2 * 1024 * 1024


@pytest.mark.parametrize("window,batch_chunks", [(1, [1, 1, 1]), (2, [2, 1]), (4, [3])])
def test_single_bank_reuses_staging_and_waits_once_per_batch(monkeypatch, window, batch_chunks):
    reader = make_reader(MagicMock(), window=window)
    host = torch.empty(3 * CHUNK, dtype=torch.int8)
    reader.kv_registry.register_offloaded_tensor(host)
    staging = reader._dsa_pd_mooncake_staging_tensor
    copies: list[tuple[int, int, int]] = []

    def copy(src, dst, lengths, count):
        copies.extend(zip(dst.tolist(), lengths.tolist(), (src - staging.data_ptr()).tolist()))

    reader.host_kv.manager.copy_sfa_kv = copy
    reader.engine.batch_transfer_sync_read.return_value = 0
    sync, stream, event = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(torch.npu, "synchronize", sync)
    monkeypatch.setattr(torch.npu, "stream", stream)
    monkeypatch.setattr(torch.npu, "Event", event)
    with patch(
        "vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine.global_te.register_buffer"
    ) as register:
        assert reader.batch_transfer_sync_read("peer", [host.data_ptr()], [0xA00000], [host.nbytes], "r") == 0
    consumed = 0
    expected_reads, expected_copies = [], []
    for chunks in batch_chunks:
        expected_reads.append(
            call(
                "peer",
                [staging.data_ptr() + i * CHUNK for i in range(chunks)],
                [0xA00000 + (consumed + i) * CHUNK for i in range(chunks)],
                [CHUNK] * chunks,
            )
        )
        expected_copies.append((host.data_ptr() + consumed * CHUNK, chunks * CHUNK, 0))
        consumed += chunks
    assert reader.engine.batch_transfer_sync_read.call_args_list == expected_reads
    assert copies == expected_copies
    assert sync.call_count == len(batch_chunks)
    stream.assert_not_called()
    event.assert_not_called()
    register.assert_not_called()


@pytest.mark.parametrize(
    "banks,window,chunks,order",
    [
        (2, 2, 2, ["read", "rec0", "read", "rec1", "wait0", "wait1"]),
        (2, 4, 6, ["read", "rec0", "read", "rec1", "wait0", "read", "rec0", "wait0", "wait1"]),
        (
            4,
            4,
            6,
            [
                "read",
                "rec0",
                "read",
                "rec1",
                "read",
                "rec2",
                "read",
                "rec3",
                "wait0",
                "read",
                "rec0",
                "wait1",
                "read",
                "rec1",
                "wait0",
                "wait1",
                "wait2",
                "wait3",
            ],
        ),
    ],
)
def test_multibank_waits_before_reuse_and_drains_on_own_stream(monkeypatch, banks, window, chunks, order):
    reader = make_reader(MagicMock(), pipeline=True, window=window)
    reader._staging_bank_count = banks
    reader._landing_streams = [MagicMock() for _ in range(banks)]
    host = torch.empty(chunks * CHUNK, dtype=torch.int8)
    reader.kv_registry.register_offloaded_tensor(host)
    trace: list[str] = []
    copies: list[tuple[int, int, int]] = []
    events = [MagicMock() for _ in range(banks)]
    for index, event in enumerate(events):
        event.record.side_effect = lambda *_, index=index: trace.append(f"rec{index}")
        event.synchronize.side_effect = lambda index=index: trace.append(f"wait{index}")
    event_factory, stream, sync = MagicMock(side_effect=events), MagicMock(), MagicMock()
    monkeypatch.setattr(torch.npu, "Event", event_factory)
    monkeypatch.setattr(torch.npu, "stream", stream)
    monkeypatch.setattr(torch.npu, "synchronize", sync)

    def copy(src, dst, lengths, count):
        copies.extend(
            zip(dst.tolist(), lengths.tolist(), (src - reader._dsa_pd_mooncake_staging_tensor.data_ptr()).tolist())
        )

    reader.host_kv.manager.copy_sfa_kv = copy

    def read(*_):
        trace.append("read")
        return 0

    reader.engine.batch_transfer_sync_read.side_effect = read
    with patch(
        "vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine.global_te.register_buffer"
    ) as register:
        assert reader.batch_transfer_sync_read("peer", [host.data_ptr()], [0xA00000], [host.nbytes], "r") == 0
    # Fresh banks start without waiting; reuse waits first; final drain visits every bank.
    assert trace == order
    batch_chunks = window // banks
    batch_banks = [i % banks for i in range(chunks // batch_chunks)]
    assert reader.engine.batch_transfer_sync_read.call_count == len(batch_banks)
    assert event_factory.call_count == banks
    assert stream.call_args_list == [call(reader._landing_streams[index]) for index in batch_banks]
    for index, event in enumerate(events):
        count = batch_banks.count(index)
        assert event.record.call_args_list == [call(reader._landing_streams[index])] * count
        assert event.synchronize.call_count == count
    assert copies == [
        (host.data_ptr() + i * batch_chunks * CHUNK, batch_chunks * CHUNK, index * batch_chunks * CHUNK)
        for i, index in enumerate(batch_banks)
    ]
    sync.assert_not_called()
    register.assert_not_called()


def test_offloaded_staging_read_holds_shared_lock():
    reader = make_reader(MagicMock())
    host = torch.empty(4096, dtype=torch.int8)
    reader.kv_registry.register_offloaded_tensor(host)

    def locked(*_):
        assert reader._dsa_pd_mooncake_staging_lock.locked()
        return 0

    reader._batch_transfer_sync_read_with_optional_staging_unlocked = locked
    assert reader.batch_transfer_sync_read("peer", [host.data_ptr()], [0xA00000], [host.nbytes], "r") == 0
    assert not reader._dsa_pd_mooncake_staging_lock.locked()


def test_coalesce_merges_only_fully_contiguous_neighbours():
    reader = make_reader(MagicMock())
    chunk = CHUNK
    host = torch.empty(5 * chunk, dtype=torch.int8)
    staging = torch.empty(3 * chunk, dtype=torch.int8)
    base = host.data_ptr()
    banks = (SimpleNamespace(slot_base=0, slot_count=3),)

    def copies(transfers):
        targets = {dst: (host, dst - base) for dst, _, _ in transfers}
        plan = reader._prepare_dsa_pd_mooncake_bank_plan(transfers, targets, staging, chunk, banks)
        return [(copy.destination, copy.length, copy.staging_offset) for batch in plan for copy in batch.copies]

    # Fully contiguous slots merge, but staging gaps and Host gaps do not.
    assert copies([(base, 10 * chunk, 3 * chunk)]) == [(base, 3 * chunk, 0)]
    assert copies([(base, 10 * chunk, chunk // 2), (base + chunk // 2, 12 * chunk, chunk // 2)]) == [
        (base, chunk // 2, 0),
        (base + chunk // 2, chunk // 2, chunk),
    ]
    assert copies([(base, 10 * chunk, chunk), (base + 2 * chunk, 11 * chunk, chunk)]) == [
        (base, chunk, 0),
        (base + 2 * chunk, chunk, chunk),
    ]
    # Reusing the bank starts a new batch and cannot extend the previous copy.
    assert copies([(base, 10 * chunk, 4 * chunk)]) == [(base, 3 * chunk, 0), (base + 3 * chunk, chunk, 0)]
    assert copies([]) == []
    assert copies([(base, 10 * chunk, chunk)]) == [(base, chunk, 0)]
    reader.engine.batch_transfer_sync_read.assert_not_called()


def test_plan_rejects_coalescing_across_host_tensor_boundary():
    reader = make_reader(MagicMock())
    chunk = CHUNK
    storage = torch.empty(2 * chunk, dtype=torch.int8)
    first, second = (storage[:chunk], storage[chunk:])
    staging = torch.empty(2 * chunk, dtype=torch.int8)
    banks = (SimpleNamespace(slot_base=0, slot_count=2),)
    with pytest.raises(RuntimeError, match="Host KV tensor boundary"):
        reader._prepare_dsa_pd_mooncake_bank_plan(
            [(first.data_ptr(), 10 * chunk, chunk), (second.data_ptr(), 11 * chunk, chunk)],
            {first.data_ptr(): (first, 0), second.data_ptr(): (second, 0)},
            staging,
            chunk,
            banks,
        )
    reader.engine.batch_transfer_sync_read.assert_not_called()

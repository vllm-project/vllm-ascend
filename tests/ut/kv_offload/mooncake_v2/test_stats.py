# SPDX-License-Identifier: Apache-2.0

import copy
import pickle
import threading

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats


def test_stats_record_reduce_and_reset() -> None:
    stats = MooncakeKVConnectorStats(data={})
    stats.record_transfer(0.01, 2**20)
    stats.record_transfer(0.03, 3 * 2**20)
    stats.record_failed_transfer()

    reduced = stats.reduce()

    assert reduced["Num successful transfers"] == 2
    assert reduced["Num failed transfers"] == 1
    assert reduced["Avg xfer time (ms)"] == 20.0
    assert reduced["Avg MB per transfer"] == 2.0
    assert reduced["Throughput (MB/s)"] == 100.0

    previous = stats.clone_and_reset()
    assert previous.num_successful_transfers == 2
    assert stats.is_empty()


def test_stats_aggregate_ignores_empty_and_merges_nonempty() -> None:
    stats = MooncakeKVConnectorStats(data={})
    empty = MooncakeKVConnectorStats(data={})
    other = MooncakeKVConnectorStats(data={})
    other.record_transfer(0.1, 1024)
    other.record_failed_transfer()

    assert stats.aggregate(empty) is stats
    stats.aggregate(other)

    assert stats.data["transfer_duration"] == [0.1]
    assert stats.data["bytes_transferred"] == [1024]
    assert stats.data["num_failed_transfers"] == [1]


def test_stats_survive_pickle_and_deepcopy() -> None:
    """Worker statistics cross the worker-to-engine pickle channel."""
    stats = MooncakeKVConnectorStats(data={})
    stats.record_transfer(0.01, 2**20)
    stats.record_failed_transfer()

    restored = pickle.loads(pickle.dumps(stats))
    assert restored.data["transfer_duration"] == [0.01]
    assert restored.data["bytes_transferred"] == [2**20]
    assert restored.data["num_failed_transfers"] == [1]
    # The rebuilt lock is usable, i.e. the object was not left lock-less.
    restored.record_transfer(0.02, 1)
    assert restored.num_successful_transfers == 2

    deep = copy.deepcopy(stats)
    deep.record_failed_transfer()
    assert deep.data["num_failed_transfers"] == [1, 1]
    assert stats.data["num_failed_transfers"] == [1]


def test_stats_clone_and_reset_hands_samples_off_independently() -> None:
    stats = MooncakeKVConnectorStats(data={})
    stats.record_transfer(0.5, 10)

    snapshot = stats.clone_and_reset()

    assert stats.is_empty()
    assert snapshot.num_successful_transfers == 1
    # Recording on the snapshot after the hand-off must not touch the producer,
    # and a later snapshot must not see samples recorded after the first drain.
    snapshot.record_transfer(0.25, 5)
    assert snapshot.num_successful_transfers == 2
    assert stats.is_empty()

    stats.record_transfer(0.125, 1)
    assert stats.num_successful_transfers == 1
    assert snapshot.data["transfer_duration"] == [0.5, 0.25]


def test_stats_recording_is_safe_while_draining() -> None:
    """The receiving thread records while the engine thread drains."""
    stats = MooncakeKVConnectorStats(data={})
    samples_per_writer = 200
    errors: list[BaseException] = []

    def write() -> None:
        try:
            for value in range(samples_per_writer):
                stats.record_transfer(0.001, value + 1)
        except BaseException as error:  # noqa: BLE001 - surfaced below
            errors.append(error)

    writers = [threading.Thread(target=write) for _ in range(4)]
    for writer in writers:
        writer.start()
    drained: list[MooncakeKVConnectorStats] = []
    for _ in range(10):
        drained.append(stats.clone_and_reset())
    for writer in writers:
        writer.join()
    drained.append(stats.clone_and_reset())

    assert not errors
    assert sum(snapshot.num_successful_transfers for snapshot in drained) == 4 * samples_per_writer

# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the process-shared Engram directory and physical reader."""
import multiprocessing as mp
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch.distributed as dist

import vllm_ascend.ops  # noqa: F401  # Register ops before Engram imports device_op.
from vllm_ascend.models.deepseek_v41.engram.ssd.engine import SSDFillEngine
from vllm_ascend.models.deepseek_v41.engram.ssd.shared_directory import SharedDirectory


def _layout(peers=2):
    window, regular, banks = 96, 64, 2
    return SimpleNamespace(window_rows=window, banks=banks, participants=peers, regular_slots=regular,
                           capacity=regular + 2 * banks * peers * window)


@pytest.mark.parametrize("row_bytes", [264, 288])
@pytest.mark.parametrize("split", [False, True])
def test_native_reader_completes_each_layer_without_python_fill(tmp_path, row_bytes, split, monkeypatch):
    layout = _layout(peers=1)
    # Both local files and the packed file end at a 4 KiB boundary.
    size, base = 512, 1024
    packed = np.random.default_rng(17).integers(0, 256, ((base + size), row_bytes), dtype=np.uint8)
    paths = [tmp_path / "first.bin"]
    (packed[:size] if split else packed).tofile(paths[0])
    if split:
        paths.append(tmp_path / "second.bin")
        packed[base:].tofile(paths[1])
    codes = np.zeros((layout.capacity, 256), np.uint8)
    scales = np.zeros((layout.capacity, row_bytes - 256), np.uint8)
    with SSDFillEngine(paths, layer_rows=[size, size], layer_bases=[0, base], row_bytes=row_bytes,
                       threads_per_disk=2, qd=2, io_nr=4) as engine:
        def unexpected_fill(*args):
            raise AssertionError("per-window Python fill invoked")

        monkeypatch.setattr(engine, "fill", unexpected_fill)
        shared = SharedDirectory(layout, [(0, size), (base, base + size)], timeout_s=2)
        try:
            shared.start_reader(engine, codes, scales)
            for step in (1, 2, 3):
                for layer, offset in enumerate((0, base)):
                    rows = np.array([15, 3, 15, 31], np.int32) + offset
                    if step == 3:
                        rows = np.insert(rows, 1, -1)  # Compacted read positions now differ from query indices.
                    lease = shared.reserve(0, layer, step, rows, np.empty_like(rows), force_full_reads=step == 3)
                    try:
                        shared.publish(lease)
                    except BaseException:
                        shared.abort(lease)
                        raise
                    valid = np.flatnonzero(rows >= 0)
                    destinations = [lease.slots[valid]]
                    if step == 3:
                        # All rows are warm. The forced copies go into the bank-0, rank-0 scratch lane.
                        destinations.append(layout.regular_slots + layer * layout.window_rows + valid)
                        assert lease.slots[1] == -1
                    for slots in destinations:
                        np.testing.assert_array_equal(codes[slots], packed[rows[valid], :256])
                        np.testing.assert_array_equal(scales[slots], packed[rows[valid], 256:])
                    shared.retire(lease)
                assert shared.reader_counts() == ((step, (3, 3, 7)[step - 1]),) * 2
        finally:
            shared.close()


@pytest.fixture
def table(tmp_path):
    packed = np.zeros((2048, 288), np.uint8)
    packed.view("<u4")[:, 0] = np.arange(2048)
    path = tmp_path / "weights.bin"
    packed.tofile(path)
    return path


def _open_engine(table):
    return SSDFillEngine([table], layer_rows=[1000, 1000], layer_bases=[0, 1000],
                         threads_per_disk=2, qd=4, io_nr=8)


@pytest.mark.parametrize("short_read", [False, True])
def test_joined_publisher_waits_for_other_channels_physical_read(table, short_read):
    layout = _layout(peers=1)
    shared = SharedDirectory(layout, [(0, 1000), (1000, 2000)], timeout_s=3)
    codes = np.zeros((layout.capacity, 256), np.uint8)
    with _open_engine(table) as reader, ThreadPoolExecutor(1) as pool:
        shared.start_reader(reader, codes, np.zeros((layout.capacity, 32), np.uint8))
        rows = np.array([15], np.int32)
        insertion, joined = (shared.reserve(bank, 0, 1, rows, np.empty_like(rows)) for bank in (0, 1))
        assert joined.stats["joined"] == 1
        waiting = pool.submit(shared.publish, joined)
        deadline = time.monotonic() + 3
        while shared.reader_counts()[0] != (1, 0):
            assert time.monotonic() < deadline, "joined window never posted"
            time.sleep(0.001)
        assert not waiting.done()
        if short_read:
            os.truncate(table, 0)
            with pytest.raises(RuntimeError, match="Input/output error"):
                shared.publish(insertion)
            with pytest.raises(RuntimeError, match="Input/output error"):
                waiting.result(timeout=3)
            assert shared.reader_counts()[0] == (1, 0)
            shared.abort(insertion)
            shared.abort(joined)
        else:
            shared.publish(insertion)
            waiting.result(timeout=3)
            assert shared.reader_counts()[0] == (2, 1)
            assert codes.view("<u4")[joined.slots[0], 0] == 15
            shared.retire(insertion)
            shared.retire(joined)
        shared.close()


def _worker(rank, directory, scenario, results, start_second, second_fill):
    try:
        dist.init_process_group("gloo", init_method="file://" + directory + "/rendezvous", rank=rank, world_size=2)
        group = SimpleNamespace(rank_in_group=rank, world_size=2, cpu_group=dist.group.WORLD)
        layout = _layout()
        if scenario == "attach_mismatch":
            if rank == 1:
                layout.regular_slots += 64
                layout.capacity += 64
            with pytest.raises(RuntimeError, match="ranks computed different.*metadata sizes"):
                SharedDirectory(layout, [(0, 1000), (1000, 2000)], group=group)
            dist.destroy_process_group()
            results.put(None)
            return
        crash = scenario in ("owner_exit", "missing_peer")
        shared = SharedDirectory(layout, [(0, 1000), (1000, 2000)], group=group, timeout_s=0.5 if crash else 10)
        codes = np.memmap(Path(directory) / "codes", mode="r+", dtype=np.uint8, shape=(layout.capacity, 256))
        plane = codes.view("<u4")[:, 0]
        if rank == 0:
            table = Path(directory) / "weights.bin"
            reader = _open_engine(table)
            shared.start_reader(reader, codes, np.empty((layout.capacity, 32), np.uint8))
            if scenario == "io_failure":
                os.truncate(table, 0)  # Force a real short O_DIRECT completion on both independent opens.
        if crash:
            dist.barrier()
            if rank == int(scenario == "missing_peer"):
                os._exit(0)  # Exercise real worker loss without orderly directory cleanup.

        def reserve(bank, layer, step, values, full=False, window=0):
            rows = np.asarray(values, dtype=np.int32)
            return shared.reserve(bank, layer, step, rows, np.empty_like(rows),
                                  channel=bank, window=window, force_full_reads=full)

        first = reserve(0, 0, 1, [11, 11, 12, -1], window=int(scenario == "mismatch" and rank == 1))
        if scenario != "success":
            with pytest.raises(RuntimeError) as caught:
                shared.publish(first)
            if rank == 0 and scenario == "io_failure":
                assert isinstance(caught.value.__cause__, OSError)
                assert shared.reader_counts() == ((0, 0), (0, 0))
            shared.abort(first)
        else:
            assert shared.publish(first, total_count=rank + 1, wants_prefetch=bool(rank)) == (2, True)
            assert first.slots[0] == first.slots[1] and first.slots[3] == -1
            np.testing.assert_array_equal(plane[first.slots[:3]], [11, 11, 12])
            # While the demand lease is still pinned, force collisions in its shards.
            second = reserve(1, 0, 1, range(60, 156) if rank == 0 else [], True)
            if rank:
                assert start_second.wait(5)
                assert not second_fill.wait(0.2), "reader filled before an empty rank posted its lane"
            else:
                start_second.set()
            shared.publish(second)
            if rank == 0:
                second_fill.set()
                assert second.stats["spill_rows"] > 0
                np.testing.assert_array_equal(plane[second.slots], np.arange(60, 156))
            np.testing.assert_array_equal(plane[first.slots[:3]], [11, 11, 12])
            shared.retire(second)
            forced = reserve(1, 0, 2, [11, 11, 12, -1], True)
            shared.publish(forced)
            np.testing.assert_array_equal(forced.slots, first.slots)
            shared.retire(forced)
            shared.retire(first)
            final = reserve(0, 1, 2, [1011, 1012] if rank else [])
            shared.publish(final)
            if rank:
                np.testing.assert_array_equal(plane[final.slots], [1011, 1012])
            shared.retire(final)
            if rank == 0:
                assert shared.reader_counts() == ((3, 104), (1, 2))
        if not crash:
            dist.barrier()
        shared.close()
        if rank == 0:
            reader.close()
        dist.destroy_process_group()
        results.put(None)
    except BaseException:
        results.put(traceback.format_exc())


@pytest.mark.parametrize("scenario", ["success", "io_failure", "mismatch", "owner_exit", "missing_peer", "attach_mismatch"])
def test_independent_workers_share_wait_all_directory(tmp_path, table, scenario):
    np.memmap(tmp_path / "codes", mode="w+", dtype=np.uint8, shape=(_layout().capacity, 256)).flush()
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    gates = ctx.Event(), ctx.Event()
    children = [ctx.Process(target=_worker, args=(r, str(tmp_path), scenario, results, *gates)) for r in range(2)]
    try:
        for child in children:
            child.start()
        for _ in range(1 if scenario in ("owner_exit", "missing_peer") else 2):
            error = results.get(timeout=90)
            assert error is None, error
    finally:
        for child in children:
            child.join(timeout=3)
            if child.is_alive():
                child.kill()
                child.join()


def test_missing_reader_timeout_and_stale_generation(table):
    layout = _layout(peers=1)
    rows = np.array([3], np.int32)
    for start_reader in (True, False):
        shared = SharedDirectory(layout, [(0, 1000), (1000, 2000)], timeout_s=0.25)
        if start_reader:
            engine = _open_engine(table)
            shared.start_reader(engine, np.empty((layout.capacity, 256), np.uint8),
                                np.empty((layout.capacity, 32), np.uint8))
        lease = shared.reserve(0, 0, 1, rows, np.empty_like(rows))
        if start_reader:
            shared.publish(lease)
            shared.retire(lease)
            lease = shared.reserve(0, 0, 1, rows, np.empty_like(rows))
        with pytest.raises(RuntimeError, match="Protocol error" if start_reader else "timed out"):
            shared.publish(lease)
        shared.abort(lease)
        shared.close()
        if start_reader:
            engine.close()


def test_close_keeps_backing_until_reader_exits(table, monkeypatch):
    layout = _layout(peers=1)
    release = threading.Event()
    shared = SharedDirectory(layout, [(0, 1000), (1000, 2000)], timeout_s=0.15)
    serve = shared._lib.sd_serve

    def delayed_serve(*args):
        assert release.wait(5)
        serve(*args)

    monkeypatch.setattr(shared._lib, "sd_serve", delayed_serve)
    with _open_engine(table) as engine:
        shared.start_reader(engine, np.empty((layout.capacity, 256), np.uint8),
                            np.empty((layout.capacity, 32), np.uint8))
        rows = np.array([15], np.int32)
        lease = shared.reserve(0, 0, 1, rows, np.empty_like(rows))
        try:
            with pytest.raises(RuntimeError, match="timed out"):
                shared.publish(lease)
            shared.abort(lease)
            with pytest.raises(RuntimeError, match="has not drained"):
                shared.close()
        finally:
            release.set()
            shared.close()

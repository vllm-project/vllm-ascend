"""NDS direct load: SSD-only layerwise keys are read into an HBM staging buffer.

The feature follows the memcache LocalService config: it is active when
``ubsio.nds.enabled`` is true in ``MMC_LOCAL_CONFIG_PATH``. Every test therefore also
asserts that the legacy path is untouched when ``nds_direct_load`` is off.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch  # noqa: E402

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
import tests.ut.distributed.ascend_store.test_pool_worker as _tpw  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (  # noqa: E402
    MmcDirect,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (  # noqa: E402
    KVCacheStoreLayerRecvingThread,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (  # noqa: E402
    LayerBlockRange,
    LayerLoadTask,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (  # noqa: E402
    MEMCACHE_SSD_HIT_GVA,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (  # noqa: E402
    LoadSpec,
    ReqMeta,
)

# Layerwise objects of one block (all layers); sizes are 64-byte aligned in practice.
OBJECT_BYTES = 1024


def _key_info(gva):
    """DRAM copy info; gva 0 -> the SDK's SSD sentinel without a readable copy."""
    return SimpleNamespace(size=lambda: OBJECT_BYTES, gva_list=lambda: [MEMCACHE_SSD_HIT_GVA if gva == 0 else gva])


# What the SDK really returns for an SSD-only key when DRAM cannot take the rewarm:
# the layer-wise query reports it as missing (size 0), the plain query (flag 0)
# reports the storage object with its size.
_LAYERWISE_MISSING = SimpleNamespace(size=lambda: 0, gva_list=lambda: [])
_STORAGE_ONLY = SimpleNamespace(size=lambda: OBJECT_BYTES, gva_list=lambda: [])


def _use_storage_query(worker, infos):
    worker.m_store.batch_get_key_info_storage.side_effect = None
    worker.m_store.batch_get_key_info_storage.return_value = infos


def _multi_block_request(block_hashes):
    block_ids = list(range(7, 7 + len(block_hashes)))
    return ReqMeta(
        req_id="indexed-load",
        token_len_chunk=16 * len(block_hashes),
        target_token_len=16 * len(block_hashes),
        block_ids=block_ids,
        block_ids_by_group=[block_ids],
        block_hashes=block_hashes,
        load_spec=LoadSpec(0, 16 * len(block_hashes), True),
        block_ids_np=np.asarray(block_ids, dtype=np.int64),
        block_ids_by_group_np=[np.asarray(block_ids, dtype=np.int64)],
    )


class TestNdsSsdOnlyClassification(unittest.TestCase):
    _make_gva_worker = _tpw.TestKVPoolWorkerProcessLayerData._make_gva_worker
    _make_gva_request = staticmethod(_tpw.TestKVPoolWorkerProcessLayerData._make_gva_request)
    _make_multi_block_gva_request = staticmethod(_multi_block_request)

    def test_ssd_only_key_is_reported_only_when_enabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                worker = self._make_gva_worker()
                worker.nds_direct_load = enabled
                worker.m_store.batch_add_lease.return_value = [-3101]
                worker.m_store.batch_get_key_info.return_value = [_LAYERWISE_MISSING]
                _use_storage_query(worker, [_STORAGE_ONLY])

                lookup = worker._data_plane._lease_lookup_gvas(["ssd"])

                self.assertEqual(lookup.gvas, [0])
                self.assertEqual(lookup.ssd_only, {"ssd": OBJECT_BYTES} if enabled else {})
                # The storage tier is only asked when the feature is on.
                self.assertEqual(worker.m_store.batch_get_key_info_storage.call_count, 1 if enabled else 0)
                # Legacy contract of the public helper is unchanged.
                self.assertEqual(worker._data_plane._lease_load_gvas(["ssd"]), [0])

    def test_storage_query_failure_keeps_the_key_missing(self):
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.m_store.batch_add_lease.return_value = [-3101]
        worker.m_store.batch_add_lease.return_value = [-3101, -3101]
        worker.m_store.batch_get_key_info.return_value = [_LAYERWISE_MISSING, _LAYERWISE_MISSING]
        # first call: SDK failure; second call: only missing / DRAM keys come back
        worker.m_store.batch_get_key_info_storage.side_effect = [None, [_LAYERWISE_MISSING, _key_info(301)]]
        missing: set[str] = set()

        lookup = worker._data_plane._lease_lookup_gvas(["a", "b"], missing_keys=missing)

        self.assertEqual(lookup.ssd_only, {})
        self.assertEqual(missing, {"a", "b"})

    def test_ssd_only_key_found_after_lease_retry_is_reported(self):
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.m_store.batch_add_lease.side_effect = [[-3101], [0]]
        worker.m_store.batch_get_key_info.side_effect = [[_key_info(0)], [_key_info(0)]]
        _use_storage_query(worker, [_LAYERWISE_MISSING])

        lookup = worker._data_plane._lease_lookup_gvas(["ssd"])

        self.assertEqual(lookup.gvas, [0])
        self.assertEqual(lookup.ssd_only, {"ssd": OBJECT_BYTES})

    def test_resident_key_is_never_ssd_only(self):
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.m_store.batch_add_lease.return_value = [0]
        worker.m_store.batch_get_key_info.return_value = [_key_info(301)]
        _use_storage_query(worker, [])

        lookup = worker._data_plane._lease_lookup_gvas(["resident"])

        self.assertEqual(lookup.gvas, [301])
        self.assertEqual(lookup.ssd_only, {})

    def test_rewarmed_key_with_ssd_blob_is_read_through_nds(self):
        # The layer-wise query would rewarm the key into DRAM and return a GVA; the
        # G2L copy then costs ~7 ms per row. With an SSD source blob listed, NDS wins.
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        rewarmed = SimpleNamespace(size=lambda: OBJECT_BYTES, gva_list=lambda: [301], type_list=lambda: [1, 2])
        _use_storage_query(worker, [rewarmed])

        lookup = worker._data_plane._lease_lookup_gvas(["rewarmed"])

        self.assertEqual(lookup.gvas, [0])
        self.assertEqual(lookup.ssd_only, {"rewarmed": OBJECT_BYTES})
        worker.m_store.batch_get_key_info.assert_not_called()
        worker.m_store.batch_add_lease.assert_not_called()

    def test_dram_only_key_keeps_the_gva_route_in_nds_mode(self):
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.m_store.batch_add_lease.return_value = [0]
        worker.m_store.batch_get_key_info.return_value = [_key_info(301)]
        # No SSD blob in the descriptor (DRAM-only, e.g. written in this step).
        _use_storage_query(worker, [_key_info(301)])

        lookup = worker._data_plane._lease_lookup_gvas(["dram-only"])

        self.assertEqual(lookup.gvas, [301])
        self.assertEqual(lookup.ssd_only, {})

    def test_prepare_load_plans_ssd_only_blocks_with_gva_zero(self):
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.nds_staging_bytes = 1 << 20
        request = self._make_multi_block_gva_request(["h0", "h1"])
        keys = [worker._make_layerwise_full_key(0, "h0"), worker._make_layerwise_full_key(0, "h1")]
        worker.m_store.batch_add_lease.return_value = [0]  # only the DRAM key needs a lease
        worker.m_store.batch_get_key_info.return_value = [_key_info(201)]
        # NDS-first: the plain query decides the route. Key 0 has only a DRAM copy
        # (no SSD blob) -> GVA route; key 1 is storage-only -> NDS route.
        _use_storage_query(worker, [_key_info(201), _STORAGE_ONLY])

        worker._data_plane._prepare_load_gvas([request])

        self.assertTrue(request.load_spec.can_load)
        self.assertEqual(request.transfer.load_block_gvas_np.tolist(), [201, 0])
        worker.m_store.batch_get_key_info.assert_called_once()
        self.assertEqual(worker.m_store.batch_get_key_info.call_args.args[0], [keys[0]])
        self.assertEqual(request.transfer.load_ssd_keys_by_group, [{1: (keys[1], OBJECT_BYTES)}])
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())

    def test_prepare_load_without_nds_keeps_legacy_contract(self):
        worker = self._make_gva_worker()
        worker.nds_direct_load = False
        request = self._make_multi_block_gva_request(["h0", "h1"])
        worker.m_store.batch_add_lease.return_value = [0, 0]
        worker.m_store.batch_get_key_info.return_value = [_key_info(201), _key_info(0)]
        _use_storage_query(worker, [_STORAGE_ONLY] * 2)

        worker._data_plane._prepare_load_gvas([request])

        # No DRAM copy, no NDS: the request cannot be served and fails exactly as before.
        self.assertFalse(request.load_spec.can_load)
        self.assertIsNone(request.transfer.load_ssd_keys_by_group)

    def test_prepare_load_does_not_limit_ssd_bytes_at_planning_time(self):
        # Objects are streamed through the staging buffer in waves, so a step may
        # plan far more SSD bytes than the buffer holds.
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.nds_staging_bytes = 0
        request = self._make_multi_block_gva_request(["h0", "h1"])
        key = worker._make_layerwise_full_key(0, "h1")
        worker.m_store.batch_add_lease.return_value = [0, 0]
        worker.m_store.batch_get_key_info.return_value = [_key_info(0), _key_info(0)]
        _use_storage_query(worker, [_STORAGE_ONLY] * 2)

        worker._data_plane._prepare_load_gvas([request])

        self.assertTrue(request.load_spec.can_load)
        self.assertEqual(request.transfer.load_block_gvas_np.tolist(), [0, 0])
        keys = [worker._make_layerwise_full_key(0, "h0"), key]
        keys = [worker._make_layerwise_full_key(0, "h0"), key]
        self.assertEqual(
            request.transfer.load_ssd_keys_by_group,
            [{0: (keys[0], OBJECT_BYTES), 1: (keys[1], OBJECT_BYTES)}],
        )
        self.assertEqual(request.transfer.load_keys, keys)

    def test_unaligned_ssd_object_is_still_direct_loaded(self):
        # Real layerwise objects are only 64-byte aligned (497280 B for DSV4-Flash);
        # the memcache LocalFS NDS route reads the exact payload length.
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.m_store.batch_add_lease.return_value = [0]
        worker.m_store.batch_get_key_info.return_value = [_LAYERWISE_MISSING]
        _use_storage_query(worker, [SimpleNamespace(size=lambda: 1000, gva_list=lambda: [])])
        lookup = worker._data_plane._lease_lookup_gvas(["ssd"])
        self.assertEqual(lookup.ssd_only, {"ssd": 1000})

    def test_zero_size_storage_object_stays_missing(self):
        worker = self._make_gva_worker()
        worker.nds_direct_load = True
        worker.m_store.batch_add_lease.return_value = [0]
        worker.m_store.batch_get_key_info.return_value = [_LAYERWISE_MISSING]
        _use_storage_query(worker, [None])
        missing = set()
        lookup = worker._data_plane._lease_lookup_gvas(["ssd"], missing_keys=missing)
        self.assertEqual(lookup.ssd_only, {})
        self.assertEqual(missing, {"ssd"})


class TestNdsReceiver(unittest.TestCase):
    def _make_receiver(self, staging_bytes=1024, block_len=(4, 4), stride=(8, 8), kv_bytes=128):
        receiver = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
        self.kv0 = torch.zeros(kv_bytes, dtype=torch.uint8)
        self.kv1 = torch.zeros(kv_bytes, dtype=torch.uint8)
        database = SimpleNamespace(
            group_block_len={0: list(block_len)},
            group_kv_caches_base_addr={0: [self.kv0.data_ptr(), self.kv1.data_ptr()]},
            group_block_stride={0: list(stride)},
            group_layer_cache_entry_offsets={0: [0, 1, 2]},
        )
        receiver.group_builders = [LayerBatchBuilder(database, 4, 2)]
        receiver.layer_batch_builder = receiver.group_builders[0]
        receiver.m_store = MagicMock()
        staging = torch.zeros(staging_bytes, dtype=torch.uint8)
        receiver._nds_staging_flat = staging
        receiver._nds_staging_addr = staging.data_ptr()
        receiver._nds_staging_bytes = staging_bytes
        # configure_nds_staging() sorts the ranges; mirror that (allocation order varies).
        receiver._nds_kv_ranges = sorted(
            ((t.data_ptr(), t.data_ptr() + t.numel(), t) for t in (self.kv0, self.kv1)), key=lambda item: item[0]
        )
        receiver._nds_range_starts = [start for start, _, _ in receiver._nds_kv_ranges]
        receiver._nds_copy_stream = MagicMock()
        receiver._nds_copy_event = MagicMock()
        receiver._nds_placed_step = None
        receiver._nds_placed_rows = set()
        receiver.nds_stats = {}
        self.staging = staging
        self.stride = stride[0]
        return receiver

    @staticmethod
    def _task(block_id=7, key="ssd-key", size=8):
        plan = [{}]
        plan[0][0] = (key, size)  # block index 0 -> block_id
        request = SimpleNamespace(
            req_id="req",
            block_ids=[block_id],
            block_ids_by_group=[[block_id]],
            transfer=SimpleNamespace(load_ssd_keys_by_group=plan),
        )
        request.get_block_ids_array = lambda group_id: None  # noqa: E731  (fallback: block_ids_by_group)
        shared = SharedBlockData(
            np.array([block_id], dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            ["req"],
            [False],
            ssd_blocks=[(key, size, block_id, "req")],
        )
        return LayerTransferTask(0, [LayerBlockRange(request, 0, 1)], shared_block_data=shared)

    @staticmethod
    def _task_without_plan():
        request = SimpleNamespace(req_id="plain", transfer=SimpleNamespace(load_ssd_keys_by_group=None))
        request.get_block_ids_array = lambda group_id: None  # noqa: E731
        shared = SharedBlockData(np.array([9], dtype=np.int64), np.array([9000], dtype=np.int64), ["plain"], [False])
        return LayerTransferTask(0, [LayerBlockRange(request, 0, 1)], shared_block_data=shared)

    def test_collect_ssd_blocks_lists_planned_blocks_only(self):
        receiver = self._make_receiver()
        builder = receiver.group_builders[0]
        task = self._task()
        request = task.block_ranges[0].request

        self.assertEqual(builder._collect_ssd_blocks(task), [("ssd-key", 8, 7, "req")])
        request.transfer.load_ssd_keys_by_group = None
        self.assertEqual(builder._collect_ssd_blocks(task), [])

    def test_disabled_receiver_is_a_noop(self):
        receiver = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
        receiver.m_store = MagicMock()
        task = self._task()
        self.assertTrue(receiver._nds_copy_layer(LayerLoadTask((), [task], 0), [(task, None)], 0))
        receiver.m_store.batch_get_into_hbm.assert_not_called()

    def _fill(self, keys, addrs, sizes):
        base = self.staging.data_ptr()
        for key, addr, size in zip(keys, addrs, sizes, strict=True):
            self.staging[addr - base : addr - base + size] = torch.arange(size, dtype=torch.uint8) + 1
        return [0] * len(keys)

    def test_first_layer_places_all_layers_and_later_layers_skip(self):
        receiver = self._make_receiver()
        receiver.m_store.batch_get_into_hbm.side_effect = self._fill
        task = self._task()
        data = LayerLoadTask((), [task], 0, step_seq=3)

        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertTrue(receiver._nds_copy_layer(data, [(task, None)], 0))
            # Object layout: layer 0 = bytes [0, 4), layer 1 = bytes [4, 8); block 7 at stride 8.
            off = 7 * self.stride
            np.testing.assert_array_equal(self.kv0.numpy()[off : off + 4], np.arange(1, 5, dtype=np.uint8))
            np.testing.assert_array_equal(self.kv1.numpy()[off : off + 4], np.arange(5, 9, dtype=np.uint8))
            # Later layers of the same step: served already, no further SDK call.
            self.assertTrue(receiver._nds_copy_layer(data, [(task, None)], 1))
            # A task without an SSD plan never triggers a read either.
            self.assertTrue(receiver._nds_copy_layer(data, [(self._task_without_plan(), None)], 1))

        receiver.m_store.batch_get_into_hbm.assert_called_once_with(["ssd-key"], [self.staging.data_ptr()], [8])
        self.assertEqual(receiver.nds_stats["steps"], 1)
        self.assertEqual(receiver.nds_stats["objects"], 1)
        self.assertEqual(receiver.nds_stats["entries"], 2)

    def test_large_step_is_streamed_in_staging_sized_waves(self):
        receiver = self._make_receiver(staging_bytes=1024, block_len=(300, 300), stride=(512, 512), kv_bytes=8192)
        receiver.m_store.batch_get_into_hbm.side_effect = self._fill
        a = self._task(7, "a", 600)
        b = self._task(8, "b", 600)
        data = LayerLoadTask((), [a, b], 0, step_seq=1)

        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertTrue(receiver._nds_copy_layer(data, [(a, None), (b, None)], 0))

        calls = receiver.m_store.batch_get_into_hbm.call_args_list
        self.assertEqual([[k for k in c.args[0]] for c in calls], [["a"], ["b"]])
        self.assertEqual([c.args[1] for c in calls], [[self.staging.data_ptr()]] * 2)
        self.assertEqual(receiver.nds_stats["waves"], 2)
        self.assertEqual(receiver.nds_stats["objects"], 2)
        for block_id, first in ((7, 1), (8, 1)):
            off = block_id * 512
            np.testing.assert_array_equal(self.kv0.numpy()[off : off + 8], np.arange(first, first + 8, dtype=np.uint8))
            # layer 1 lives at object offset 300
            np.testing.assert_array_equal(self.kv1.numpy()[off : off + 8], np.arange(301, 309, dtype=np.uint8))

    def test_same_key_for_two_requests_fills_both_blocks_with_one_read(self):
        receiver = self._make_receiver()
        receiver.m_store.batch_get_into_hbm.side_effect = self._fill
        a = self._task(7, "shared", 8)
        b = self._task(9, "shared", 8)
        data = LayerLoadTask((), [a, b], 0, step_seq=5)

        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertTrue(receiver._nds_copy_layer(data, [(a, None), (b, None)], 0))

        receiver.m_store.batch_get_into_hbm.assert_called_once()
        for block_id in (7, 9):
            off = block_id * self.stride
            np.testing.assert_array_equal(self.kv0.numpy()[off : off + 4], np.arange(1, 5, dtype=np.uint8))
            np.testing.assert_array_equal(self.kv1.numpy()[off : off + 4], np.arange(5, 9, dtype=np.uint8))
        self.assertEqual(receiver.nds_stats["entries"], 4)

    def test_vectorized_scatter_matches_the_row_loop(self):
        receiver = self._make_receiver()
        receiver._nds_aranges = {}
        self._fill(["shared"], [self.staging.data_ptr()], [8])
        rows = [("shared", 8, 7, "req"), ("shared", 8, 9, "req")]
        placed = set()
        self.assertTrue(receiver._nds_scatter_objects(receiver.group_builders[0], rows, {"shared": 0}, placed))
        self.assertEqual(placed, {("shared", 7), ("shared", 9)})
        self.assertEqual(receiver.nds_stats["entries"], 4)  # 2 blocks x 2 cache entries
        for block_id in (7, 9):
            off = block_id * self.stride
            np.testing.assert_array_equal(self.kv0.numpy()[off : off + 4], np.arange(1, 5, dtype=np.uint8))
            np.testing.assert_array_equal(self.kv1.numpy()[off : off + 4], np.arange(5, 9, dtype=np.uint8))
        # A destination outside every registered range must fail instead of writing.
        self.assertFalse(
            receiver._nds_scatter_objects(receiver.group_builders[0], [("shared", 8, 1000, "r")], {"shared": 0}, set())
        )

    def test_copy_layer_fails_when_object_size_breaks_the_layout(self):
        receiver = self._make_receiver()
        # block_len=(4,4) over 2 layers -> shard_bytes=8; smaller objects cannot be scattered,
        # while whole shards (+ optional 512B-alignment padding) are accepted.
        builder = receiver.group_builders[0]
        self.assertFalse(builder.ssd_object_size_ok(4))
        self.assertTrue(builder.ssd_object_size_ok(8))
        self.assertTrue(builder.ssd_object_size_ok(16))  # DCP: two shards
        self.assertTrue(builder.ssd_object_size_ok(8 + 384))  # padded tail
        receiver.m_store.batch_get_into_hbm.return_value = [0]
        task = self._task(size=4)
        data = LayerLoadTask((), [task], 0, step_seq=1)
        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertFalse(receiver._nds_copy_layer(data, [(task, None)], 0))
        receiver.m_store.batch_get_into_hbm.assert_not_called()

    def test_copy_layer_fails_when_nds_read_fails(self):
        receiver = self._make_receiver()
        receiver.m_store.batch_get_into_hbm.return_value = [-3020]
        task = self._task()
        data = LayerLoadTask((), [task], 0, step_seq=1)

        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertFalse(receiver._nds_copy_layer(data, [(task, None)], 0))
        self.assertEqual(receiver.nds_stats["failed_objects"], 1)
        self.assertFalse(torch.any(self.kv0 != 0))

    def test_pack_wave_respects_capacity_and_alignment(self):
        receiver = self._make_receiver(staging_bytes=3072)
        receiver.m_store.batch_get_into_hbm.side_effect = self._fill
        # 600 @ 0, 600 @ 1024 (-> 1624), 600 @ 2048 (-> 2648 <= 3072); a 4th would not fit.
        wave = receiver._nds_pack_wave({"a": 600, "b": 600, "c": 600, "e": 600})
        self.assertEqual(wave, [("a", 600), ("b", 600), ("c", 600)])
        wave = receiver._nds_pack_wave({"a": 3, "b": 5, "c": 1533, "d": 600})
        self.assertEqual(wave, [("a", 3), ("b", 5), ("c", 1533)])  # d needs 2560+600 > 3072
        offsets = receiver._nds_read_wave(wave)
        self.assertEqual(offsets, {"a": 0, "b": 512, "c": 1024})
        addrs = receiver.m_store.batch_get_into_hbm.call_args.args[1]
        self.assertEqual(addrs, [receiver._nds_staging_addr + off for off in (0, 512, 1024)])
        # A single object larger than the buffer is still surfaced so the caller can fail it.
        self.assertEqual(receiver._nds_pack_wave({"huge": 4096}), [("huge", 4096)])
        self.assertEqual(receiver._nds_pack_wave({}), [])

    def test_step_larger_than_staging_swaps_in_the_grown_buffer(self):
        receiver = self._make_receiver(staging_bytes=64, block_len=(32, 32), stride=(512, 512), kv_bytes=8192)
        big = torch.zeros(4096, dtype=torch.uint8)
        receiver._nds_grow_staging = MagicMock(return_value=big)

        def fill_big(keys, addrs, sizes):
            base = big.data_ptr()
            for key, addr, size in zip(keys, addrs, sizes, strict=True):
                big[addr - base : addr - base + size] = torch.arange(size, dtype=torch.uint8) + 1
            return [0] * len(keys)

        receiver.m_store.batch_get_into_hbm.side_effect = fill_big
        a = self._task(7, "a", 64)
        b = self._task(8, "b", 64)
        data = LayerLoadTask((), [a, b], 0, step_seq=1)

        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertTrue(receiver._nds_copy_layer(data, [(a, None), (b, None)], 0))

        # 128 bytes wanted, buffer swapped before packing, so one wave into the new buffer.
        receiver._nds_grow_staging.assert_called_once_with(128)
        self.assertIs(receiver._nds_staging_flat, big)
        self.assertEqual(receiver._nds_staging_bytes, 4096)
        receiver.m_store.batch_get_into_hbm.assert_called_once()
        base = big.data_ptr()
        self.assertEqual([a - base for a in receiver.m_store.batch_get_into_hbm.call_args.args[1]], [0, 512])
        self.assertEqual(receiver.nds_stats["waves"], 1)
        self.assertGreater(int(big.sum()), 0)

    def test_growth_declined_keeps_reading_in_waves(self):
        receiver = self._make_receiver(staging_bytes=64, block_len=(32, 32), stride=(512, 512), kv_bytes=8192)
        receiver._nds_grow_staging = MagicMock(return_value=None)
        receiver.m_store.batch_get_into_hbm.side_effect = self._fill
        a = self._task(7, "a", 64)
        b = self._task(8, "b", 64)
        data = LayerLoadTask((), [a, b], 0, step_seq=1)

        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertTrue(receiver._nds_copy_layer(data, [(a, None), (b, None)], 0))

        receiver._nds_grow_staging.assert_called_once_with(128)
        self.assertEqual(receiver._nds_staging_bytes, 64)
        self.assertEqual(receiver.nds_stats["waves"], 2)


class TestNdsObjectPadding(unittest.TestCase):
    """UBSIO only uses the NDS DMA engine for 512-byte aligned object lengths."""

    @staticmethod
    def _plane(**worker_attrs):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane

        attrs = {
            "group_block_len": {0: [300, 214]},
            "page_size_bytes": 514,
            "put_step": 1,
            "dcp_size": 1,
            "dcp_rank": 0,
            "nds_direct_load": False,
        }
        attrs.update(worker_attrs)
        return GvaDataPlane(SimpleNamespace(**attrs))

    def test_group_object_layout_pads_only_when_enabled(self):
        self.assertEqual(self._plane().group_object_layout(0), (514, 0))
        self.assertEqual(self._plane(nds_direct_load=True).group_object_layout(0), (512 + 512, 0))
        # Already aligned sizes are untouched.
        self.assertEqual(self._plane(nds_direct_load=True, group_block_len={0: [512]}).group_object_layout(0), (512, 0))
        # DCP: every rank computes the same padded size, the shard offset is kept.
        self.assertEqual(
            self._plane(nds_direct_load=True, put_step=2, dcp_size=2, dcp_rank=1).group_object_layout(0), (1536, 514)
        )

    def test_nds_pad_copies_point_at_the_object_tail(self):
        database = SimpleNamespace(
            group_block_len={0: [300, 300]},
            group_kv_caches_base_addr={0: [11, 22]},
            group_block_stride={0: [600, 600]},
            group_layer_cache_entry_offsets={0: [0, 1, 2]},
        )
        builder = LayerBatchBuilder(database, 1024, 2)
        self.assertEqual(builder.nds_pad_bytes, 424)
        np.testing.assert_array_equal(builder.nds_pad_copies(np.array([1000, 2000]), 0)[0], [1600, 2600])
        gvas, pad = builder.nds_pad_copies(np.array([1300, 2300]), 1)
        np.testing.assert_array_equal(gvas, [1600, 2600])
        self.assertEqual(pad, 424)
        self.assertIsNone(LayerBatchBuilder(database, 600, 2).nds_pad_copies(np.array([1000]), 0))
        # Two cache entries per layer: rows are pairs, a trailing half row is rejected.
        wide = SimpleNamespace(
            group_block_len={0: [300, 300, 300, 300]},
            group_kv_caches_base_addr={0: [11, 22, 33, 44]},
            group_block_stride={0: [1200, 1200, 1200, 1200]},
            group_layer_cache_entry_offsets={0: [0, 2, 4]},
        )
        wide_builder = LayerBatchBuilder(wide, 1536, 2)
        self.assertEqual(wide_builder.nds_pad_bytes, 1536 - 1200)
        np.testing.assert_array_equal(
            wide_builder.nds_pad_copies(np.array([1000, 1100, 2000, 2100]), 0)[0], [2200, 3200]
        )
        self.assertIsNone(wide_builder.nds_pad_copies(np.array([1000, 2000, 3000]), 0))
        # Unallocated objects (GVA 0) have no pool memory to pad and are dropped.
        gvas, pad = wide_builder.nds_pad_copies(np.array([1000, 1100, 0, 0, 2000, 2100]), 0)
        np.testing.assert_array_equal(gvas, [2200, 3200])
        self.assertEqual(pad, 336)
        self.assertIsNone(wide_builder.nds_pad_copies(np.array([0, 0, 0, 0]), 0))

    def test_only_the_last_dcp_shard_owns_the_padding(self):
        database = SimpleNamespace(
            group_block_len={0: [514]},
            group_kv_caches_base_addr={0: [11]},
            group_block_stride={0: [514]},
            group_layer_cache_entry_offsets={0: [0, 1]},
        )
        self.assertEqual(LayerBatchBuilder(database, 1536, 1, layer_byte_offset=0).nds_pad_bytes, 0)
        self.assertEqual(LayerBatchBuilder(database, 1536, 1, layer_byte_offset=514).nds_pad_bytes, 508)

    def test_copy_nds_padding_writes_tail_before_publication(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
            KVCacheStoreLayerSendingThread,
        )

        database = SimpleNamespace(
            group_block_len={0: [300, 300]},
            group_kv_caches_base_addr={0: [11, 22]},
            group_block_stride={0: [600, 600]},
            group_layer_cache_entry_offsets={0: [0, 1, 2]},
        )
        builder = LayerBatchBuilder(database, 1024, 2)
        builder.build_addrs = MagicMock(return_value=SimpleNamespace(gvas_array=np.array([1000, 2000])))
        sender = KVCacheStoreLayerSendingThread.__new__(KVCacheStoreLayerSendingThread)
        sender.group_builders = [builder]
        sender.layer_batch_builder = builder
        sender._batch_copy = MagicMock(return_value=0)
        sender.nds_pad_stats = {}
        task = LayerTransferTask(
            0, [], shared_block_data=object(), group_id=0, layer_idx_in_group=0, write_finish_keys=["k"]
        )
        sender._nds_pad_src_addr = 0
        self.assertTrue(sender._copy_nds_padding([task]))
        sender._batch_copy.assert_not_called()  # padding disabled: nothing to do
        sender._nds_pad_src_addr = 99
        self.assertTrue(sender._copy_nds_padding([task]))
        gvas, addrs, sizes, direction = sender._batch_copy.call_args.args
        np.testing.assert_array_equal(gvas, [1600, 2600])
        self.assertEqual((addrs, sizes, direction), ([99, 99], [424, 424], 0))
        self.assertEqual(sender.nds_pad_stats, {"objects": 2, "logged": 1})
        sender._batch_copy.return_value = -1
        self.assertFalse(sender._copy_nds_padding([task]))


class TestZeroGvaRowsNeverReachTheSdk(unittest.TestCase):
    """GVA-0 rows handed to the native batch copy stall the UDMA path (~10 s per call)."""

    def test_positive_gva_rows_filters_and_keeps_order(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
            positive_gva_rows,
        )

        gvas = np.array([0, 5, 0, 7, 9], dtype=np.int64)
        addrs = np.array([10, 11, 12, 13, 14], dtype=np.int64)
        sizes = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        rows = positive_gva_rows(gvas, addrs, sizes)
        np.testing.assert_array_equal(rows[0], [5, 7, 9])
        np.testing.assert_array_equal(rows[1], [11, 13, 14])
        np.testing.assert_array_equal(rows[2], [2, 4, 5])
        # All valid: the original arrays are returned untouched.
        self.assertIs(positive_gva_rows(addrs, addrs, addrs)[0], addrs)
        self.assertIsNone(positive_gva_rows(np.zeros(3, dtype=np.int64), addrs[:3], addrs[:3]))
        self.assertIsNone(positive_gva_rows(np.zeros(0, dtype=np.int64), addrs[:0], addrs[:0]))

    def test_receiver_skips_sdk_copy_when_every_row_is_ssd_only(self):
        case = TestNdsReceiver()
        receiver = case._make_receiver()
        receiver.m_store.batch_get_into_hbm.side_effect = case._fill
        receiver._wait_for_reuse_saves = MagicMock(return_value=True)
        receiver.load_disabled = threading.Event()
        receiver.external_slot_release_waiter = None
        receiver._nds_placed_step = None
        receiver.final_layer_id = 99
        receiver.layer_load_finished_events = [threading.Event() for _ in range(100)]
        receiver._batch_copy = MagicMock(return_value=0)
        task = case._task()  # SSD-only block: SharedBlockData gvas are all zero
        task.shared_block_data.block_gvas_arr = np.zeros(1, dtype=np.int64)
        data = LayerLoadTask((), [task], 0, step_seq=3)
        data.load_gate = None
        data.uses_scheduler_lease = False
        with (
            patch.object(torch.npu, "device", MagicMock(), create=True),
            patch.object(torch.npu, "stream", MagicMock(), create=True),
        ):
            self.assertTrue(receiver._copy_gva_layers(data))
        receiver._batch_copy.assert_not_called()
        receiver.m_store.batch_get_into_hbm.assert_called_once()  # served by NDS instead

    def test_receiver_passes_only_valid_rows_to_the_sdk(self):
        case = TestNdsReceiver()
        receiver = case._make_receiver()
        receiver._wait_for_reuse_saves = MagicMock(return_value=True)
        receiver.load_disabled = threading.Event()
        receiver.external_slot_release_waiter = None
        receiver._nds_placed_step = None
        receiver.final_layer_id = 99
        receiver.layer_load_finished_events = [threading.Event() for _ in range(100)]
        receiver._batch_copy = MagicMock(return_value=0)
        request = SimpleNamespace(req_id="r", transfer=SimpleNamespace(load_ssd_keys_by_group=None))
        request.get_block_ids_array = lambda group_id: None  # noqa: E731
        shared = SharedBlockData(
            np.array([3, 7], dtype=np.int64), np.array([0, 4096], dtype=np.int64), ["r", "r"], [False, False]
        )
        task = LayerTransferTask(0, [LayerBlockRange(request, 0, 2)], shared_block_data=shared)
        data = LayerLoadTask((), [task], 0)
        data.load_gate = None
        data.uses_scheduler_lease = False
        self.assertTrue(receiver._copy_gva_layers(data))
        receiver._batch_copy.assert_called_once()
        gvas = receiver._batch_copy.call_args.args[0]
        # One cache entry per layer here -> the zero-GVA block's row is gone.
        self.assertEqual(gvas.tolist(), [4096])


class TestMemcacheNdsConfig(unittest.TestCase):
    """``_memcache_nds_enabled`` parses the same ``key = value`` file as UBSIO."""

    _make_gva_worker = _tpw.TestKVPoolWorkerProcessLayerData._make_gva_worker

    def _enabled(self, text):
        import tempfile

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

        with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False, encoding="utf-8") as handle:
            handle.write(text)
            path = handle.name
        with patch.dict("os.environ", {"MMC_LOCAL_CONFIG_PATH": path}):
            return pool_worker._memcache_nds_enabled()

    def test_true_values_and_comment_lines(self):
        for text in (
            "ock.mmc.local_service.dram.size = 32MB\nubsio.nds.enabled = true\n",
            "## comment\n  ubsio.nds.enabled = True   # trailing comment\n",
            "ubsio.nds.enabled=1\n",
            "ubsio.nds.enabled = yes\n",
        ):
            with self.subTest(text=text):
                self.assertTrue(self._enabled(text))

    def test_false_missing_or_commented_out(self):
        for text in (
            "ubsio.nds.enabled = false\n",
            "ubsio.nds.enabled = 0\n",
            "# ubsio.nds.enabled = true\n",
            "ock.mmc.local_service.storage.enabled = true\n",
            "",
        ):
            with self.subTest(text=text):
                self.assertFalse(self._enabled(text))

    def test_missing_env_or_unreadable_file_is_disabled(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("MMC_LOCAL_CONFIG_PATH", None)
            self.assertFalse(pool_worker._memcache_nds_enabled())
        with patch.dict("os.environ", {"MMC_LOCAL_CONFIG_PATH": "/nonexistent/mmc-local.conf"}):
            self.assertFalse(pool_worker._memcache_nds_enabled())

    def test_worker_flag_follows_the_memcache_config(self):
        import tempfile

        for text, expected in (("ubsio.nds.enabled = true\n", True), ("ubsio.nds.enabled = false\n", False)):
            with self.subTest(text=text), tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False) as handle:
                handle.write(text)
                with patch.dict("os.environ", {"MMC_LOCAL_CONFIG_PATH": handle.name}):
                    worker = self._make_gva_worker()
                    self.assertEqual(worker.nds_direct_load, expected)
                    self.assertEqual(worker._collect_kv_cache_tensor_ranges, expected)


class TestNdsStagingSizing(unittest.TestCase):
    """The staging buffer is sized by the code: floor from the object layout, growth
    from the bytes a step actually reads, bounded by a KV-cache-derived cap."""

    def _worker(self, staging_bytes=64, largest_object=32, cap=256):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

        # Plenty of free HBM unless a test says otherwise.
        patcher = patch.object(pool_worker, "_nds_free_device_bytes", return_value=1 << 40)
        patcher.start()
        self.addCleanup(patcher.stop)
        worker = pool_worker.LayerwiseKVPoolWorker.__new__(pool_worker.LayerwiseKVPoolWorker)
        worker._nds_free_keep_bytes = 0  # tests that care patch _nds_free_device_bytes / this
        worker.m_store = MagicMock()
        worker.kv_cache_tensor_ranges = [(0, 1, torch.zeros(1, dtype=torch.uint8))]
        worker._nds_staging_tensor = torch.zeros(staging_bytes, dtype=torch.uint8)
        worker._nds_largest_object_bytes = largest_object
        worker._nds_staging_cap_bytes = cap
        worker._nds_staging_cap_logged = False
        return worker

    def test_target_is_a_power_of_two_within_the_cap_and_never_shrinks(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
            _NDS_STAGING_MAX_BYTES,
            _NDS_STAGING_MIN_BYTES,
            _nds_next_pow2,
            _nds_staging_target,
        )

        self.assertEqual(_nds_next_pow2(1), 1)
        self.assertEqual(_nds_next_pow2(3), 4)
        self.assertEqual(_nds_next_pow2(4), 4)
        self.assertEqual(_nds_next_pow2(5), 8)
        # Floor for tiny objects, exact power of two for larger ones, capped at the max.
        self.assertEqual(
            _nds_staging_target(1024, _NDS_STAGING_MAX_BYTES, _NDS_STAGING_MIN_BYTES), _NDS_STAGING_MIN_BYTES
        )
        self.assertEqual(
            _nds_staging_target(100 * 1024 * 1024, _NDS_STAGING_MAX_BYTES, _NDS_STAGING_MIN_BYTES), 128 * 1024 * 1024
        )
        self.assertEqual(
            _nds_staging_target(10 << 30, _NDS_STAGING_MAX_BYTES, _NDS_STAGING_MIN_BYTES), _NDS_STAGING_MAX_BYTES
        )
        # KV-cache-derived cap: 5% of 2 GB = 100 MB -> 128 MB.
        self.assertEqual(
            _nds_staging_target(int(2 * 1024**3 * 0.05), _NDS_STAGING_MAX_BYTES, _NDS_STAGING_MIN_BYTES),
            128 * 1024 * 1024,
        )

    def test_growth_follows_the_step_and_reregisters_the_buffer(self):
        worker = self._worker(staging_bytes=64, cap=256)
        old = worker._nds_staging_tensor
        new = worker._grow_nds_staging(100)  # -> 128 bytes
        self.assertEqual(new.numel(), 128)
        self.assertIs(worker._nds_staging_tensor, new)
        worker.m_store.register_buffer.assert_called_once()
        self.assertEqual(worker.m_store.register_buffer.call_args.args[0][0].size_bytes, 128)
        worker.m_store.unregister_buffer.assert_called_once_with([old.data_ptr()], [64])
        # Smaller or equal requests never shrink or re-register.
        worker.m_store.reset_mock()
        self.assertIsNone(worker._grow_nds_staging(64))
        self.assertIsNone(worker._grow_nds_staging(10))
        worker.m_store.register_buffer.assert_not_called()

    def test_growth_stops_at_the_cap_and_logs_once(self):
        worker = self._worker(staging_bytes=64, cap=256)
        self.assertEqual(worker._grow_nds_staging(10_000).numel(), 256)  # clamp to the cap
        worker.m_store.reset_mock()
        self.assertIsNone(worker._grow_nds_staging(10_000))
        self.assertTrue(worker._nds_staging_cap_logged)
        worker.m_store.register_buffer.assert_not_called()

    def test_object_larger_than_the_cap_still_fits(self):
        worker = self._worker(staging_bytes=64, largest_object=400, cap=256)
        self.assertEqual(worker._grow_nds_staging(400).numel(), 512)

    def test_allocation_failure_keeps_the_current_buffer(self):
        worker = self._worker(staging_bytes=64, cap=256)
        with patch.object(worker, "_alloc_nds_staging", side_effect=RuntimeError("oom")):
            self.assertIsNone(worker._grow_nds_staging(100))
        self.assertEqual(worker._nds_staging_tensor.numel(), 64)
        worker.m_store.unregister_buffer.assert_not_called()

    def test_explicit_size_disables_growth(self):
        worker = self._worker(staging_bytes=64, cap=64)
        self.assertIsNone(worker._grow_nds_staging(100))
        worker.m_store.register_buffer.assert_not_called()

    def test_growth_leaves_vllms_free_hbm_margin_alone(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

        worker = self._worker(staging_bytes=64, cap=256)
        worker._nds_free_keep_bytes = 400  # of 500 free bytes, 400 must stay free
        with patch.object(pool_worker, "_nds_free_device_bytes", return_value=500):
            # 64 resident + 128 new = 192 <= 500 - 400? no: 500 - 128 = 372 < 400 -> declined
            self.assertIsNone(worker._grow_nds_staging(100))
            self.assertTrue(worker._nds_staging_cap_logged)
            worker.m_store.register_buffer.assert_not_called()
        with patch.object(pool_worker, "_nds_free_device_bytes", return_value=1000):
            self.assertEqual(worker._grow_nds_staging(100).numel(), 128)

    def test_unknown_free_hbm_never_grows(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

        worker = self._worker(staging_bytes=64, cap=256)
        with patch.object(pool_worker, "_nds_free_device_bytes", return_value=None):
            self.assertIsNone(worker._grow_nds_staging(100))
        worker.m_store.register_buffer.assert_not_called()

    def test_free_hbm_query_failure_is_unknown(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

        with patch.object(torch.npu, "mem_get_info", side_effect=RuntimeError("unsupported"), create=True):
            self.assertIsNone(pool_worker._nds_free_device_bytes(torch.device("cpu")))
        with patch.object(torch.npu, "mem_get_info", return_value=(4096, 8192), create=True):
            self.assertEqual(pool_worker._nds_free_device_bytes(torch.device("cpu")), 4096)


class TestNdsBackend(unittest.TestCase):
    def test_batch_get_key_info_storage_uses_the_plain_flag(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
            MemcacheBackend,
        )

        backend = MemcacheBackend.__new__(MemcacheBackend)
        backend._lazy_init = False
        backend._store_initialized = True
        backend.store = MagicMock()
        backend.store.batch_get_key_info.return_value = [_STORAGE_ONLY]
        self.assertEqual(backend.batch_get_key_info_storage(["ssd"]), [_STORAGE_ONLY])
        backend.store.batch_get_key_info.assert_called_once_with(["ssd"], 0)

    def test_batch_get_into_hbm_uses_g2l_direction(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
            MemcacheBackend,
        )

        backend = MemcacheBackend.__new__(MemcacheBackend)
        backend._lazy_init = False
        backend._store_initialized = True
        backend.store = MagicMock()
        backend.store.batch_get_into.return_value = [0, 0]
        addrs = [0x1000, 0x2000]
        self.assertEqual(backend.batch_get_into_hbm(["k0", "k1"], addrs, [512, 512]), [0, 0])
        backend.store.batch_get_into.assert_called_once_with(["k0", "k1"], addrs, [512, 512], MmcDirect.COPY_G2L.value)

    def test_batch_get_into_hbm_rejects_unaligned_addresses_or_non_positive_sizes(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
            MemcacheBackend,
        )

        backend = MemcacheBackend.__new__(MemcacheBackend)
        backend._lazy_init = False
        backend._store_initialized = True
        backend.store = MagicMock()
        self.assertEqual(backend.batch_get_into_hbm(["k0"], [0x1001], [512]), [-1])
        self.assertEqual(backend.batch_get_into_hbm(["k0"], [0x1000], [0]), [-1])
        backend.store.batch_get_into.assert_not_called()
        # Exact (unaligned) object lengths are passed through untouched.
        backend.store.batch_get_into.return_value = [0]
        self.assertEqual(backend.batch_get_into_hbm(["k0"], [0x1000], [497280]), [0])
        backend.store.batch_get_into.assert_called_once_with(["k0"], [0x1000], [497280], MmcDirect.COPY_G2L.value)


if __name__ == "__main__":
    unittest.main()

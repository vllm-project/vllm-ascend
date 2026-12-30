# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

from vllm_ascend.kvtc.kvtc_config import uses_kvtc
from vllm_ascend.kvtc.kvtc_offload_connector import AscendKVTCOffloadConnector
from vllm_ascend.kvtc.manager import KVTCOffloadMetadata
from vllm_ascend.kvtc.worker import KVTCOffloadWorker


class TestKVTCTransfers(unittest.TestCase):
    def setUp(self):
        transfer = SimpleNamespace(
            kv_connector="AscendKVTCOffloadConnector",
            kv_connector_module_path="vllm_ascend.kvtc.kvtc_offload_connector",
            kv_connector_extra_config={"kcr": 4, "vcr": 4, "svd_path": "worker.pt"},
        )
        self.config = SimpleNamespace(kv_transfer_config=transfer)
        self.worker = KVTCOffloadWorker(self.config, None, 8192)
        self.worker._registered = True
        self.worker._layout = SimpleNamespace(fingerprint="geometry")
        self.worker.num_gpu_blocks = 16
        self.worker.num_cpu_blocks = 12
        self.worker.shift_threshold = 8
        self.worker.block_size = 16
        self.worker.rope_rows = 128
        self.meta = KVTCOffloadMetadata(
            load_event=0,
            load_event_to_reqs={0: ["a", "b"]},
            load_gpu_blocks=[3, 4, 4],
            load_cpu_blocks=[9, 2, 2],
            load_block_token_starts=[0, 32, 32],
            store_event=1,
            store_gpu_blocks=[6],
            store_cpu_blocks=[5],
            store_block_token_starts=[16],
            kvtc_layout_fingerprint="geometry",
        )

    def test_external_registration_and_disabled_config(self):
        transfer = self.config.kv_transfer_config
        self.assertIs(KVConnectorFactory.get_connector_class(transfer), AscendKVTCOffloadConnector)
        self.assertTrue(uses_kvtc(self.config))
        transfer.kv_connector = "SimpleCPUOffloadConnector"
        self.assertFalse(uses_kvtc(self.config))
        self.config.kv_transfer_config = None
        self.assertFalse(uses_kvtc(self.config))

    def test_mixed_load_deduplicates_and_preserves_positions(self):
        self.worker.bind_connector_metadata(self.meta)
        self.assertEqual(self.worker._load_plan, ([1], [3], [2], [4], [32]))
        event = Mock()
        event.query.side_effect = [False, True]
        self.worker._load_events.append((0, event))
        self.assertEqual(self.worker.get_finished(set()), (None, None))
        self.assertEqual(self.worker.get_finished(set()), (None, {"a", "b"}))
        self.assertEqual(self.worker.get_finished(set()), (None, None))

    def test_bad_store_cannot_leave_an_issued_load(self):
        for name, value in (
            ("store_cpu_blocks", [0]),
            ("store_cpu_blocks", [2]),
            ("store_cpu_blocks", [9]),
            ("store_gpu_blocks", [3]),
            ("store_gpu_blocks", [4]),
            ("store_block_token_starts", [120]),
            ("store_gpu_blocks", [16]),
            ("load_cpu_blocks", [9, 2, 1]),
            ("kvtc_layout_fingerprint", "wrong"),
        ):
            with self.subTest(field=name):
                original = getattr(self.meta, name)
                setattr(self.meta, name, value)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.worker.bind_connector_metadata(self.meta)
                self.assertFalse(self.worker._pending_load_event_indices)
                setattr(self.meta, name, original)

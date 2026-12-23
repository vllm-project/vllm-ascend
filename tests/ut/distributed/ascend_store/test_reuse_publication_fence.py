# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as module
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.profile import KVPoolProfile


class TestReusePublicationFence(unittest.TestCase):
    def test_wait_for_previous_save_drains_once(self):
        worker = module.LayerwiseKVPoolWorker.__new__(module.LayerwiseKVPoolWorker)
        worker._attention_saved_layers = {1}
        worker.kv_send_thread = object()
        worker.num_layers = 4
        worker.current_layer = 1
        worker._pool_profile = KVPoolProfile.from_config({"backend": "memcache"}, True)
        worker.pp_size = 2
        worker.layerwise_key_layers = 2

        with patch.object(worker, "_wait_for_final_layer_save") as wait:
            worker.wait_for_previous_save()
            worker.wait_for_previous_save()

        wait.assert_called_once_with(2)
        self.assertFalse(worker._attention_saved_layers)

    def test_block_key_offload_drains_inline_at_tail(self):
        worker = module.LayerwiseKVPoolWorker.__new__(module.LayerwiseKVPoolWorker)
        worker._pool_profile = KVPoolProfile.from_config({}, True)
        worker.layerwise_offload = True
        worker.block_key_hybrid = True
        worker.num_layers = 2
        worker.current_layer = 1
        worker.kv_send_thread = object()
        calls = []
        with (
            patch.object(worker, "_submit_layer_save", side_effect=lambda layer: calls.append(("submit", layer))),
            patch.object(worker, "_finish_attention_window", side_effect=lambda: calls.append(("backlog", None))),
            patch.object(
                worker, "_wait_for_final_layer_save", side_effect=lambda layers: calls.append(("wait", layers))
            ),
        ):
            worker.save_kv_layer(module.AscendConnectorMetadata(set()))
        self.assertEqual(calls, [("submit", 1), ("backlog", None), ("wait", 2)])
        self.assertEqual(worker.current_layer, 2)

    def test_fence_order_and_scope(self):
        for transfer, reuse, tp_size, pcp_size, barriers in [
            (True, True, 16, 4, ["tp", "pcp"]),
            (True, True, 1, 4, ["pcp"]),
            (True, True, 16, 1, ["tp"]),
            (True, True, 1, 1, []),
            (True, False, 16, 4, []),
            (False, True, 16, 4, ["tp", "pcp"]),
        ]:
            for requests in ([], [object()]):
                with self.subTest(
                    transfer=transfer, reuse=reuse, tp_size=tp_size, pcp_size=pcp_size, empty=not requests
                ):
                    worker = module.LayerwiseKVPoolWorker.__new__(module.LayerwiseKVPoolWorker)
                    worker._pool_profile = KVPoolProfile.from_config({"backend": "memcache"}, True)
                    worker.use_kvpp = False
                    worker._pool_profile = KVPoolProfile.from_config(
                        {"backend": "memcache" if transfer else "mooncake"}, True
                    )
                    worker.layerwise_offload = reuse
                    worker.pcp_size = pcp_size
                    worker.tp_size = tp_size
                    worker._save_disabled = threading.Event()
                    worker.kv_recv_thread = None
                    calls: list[str] = []
                    tp_group = SimpleNamespace(barrier=lambda calls=calls: calls.append("tp"))
                    pcp_group = SimpleNamespace(barrier=lambda calls=calls: calls.append("pcp"))
                    with (
                        patch.object(
                            worker, "wait_for_previous_save", side_effect=lambda calls=calls: calls.append("drain")
                        ),
                        patch.object(
                            worker,
                            "_compute_reachable_store_masks",
                            side_effect=lambda _, calls=calls: calls.append("mask"),
                        ),
                        patch.object(
                            worker,
                            "process_layer_data",
                            side_effect=lambda _, *, store_masks, calls=calls: calls.append("prepare"),
                        ) as prepare,
                        patch.object(module, "get_tp_group", return_value=tp_group),
                        patch.object(module, "get_pcp_group", return_value=pcp_group),
                        patch.object(module, "reset_attention_load_gate"),
                    ):
                        metadata = module.AscendConnectorMetadata(set())
                        metadata.requests = requests
                        worker.prepare_layerwise_step(metadata)
                    prepare.assert_called_once_with(requests, store_masks=[None] * len(requests))
                    self.assertEqual(calls, ["drain", *(["mask"] if requests else []), *barriers, "prepare"])

    def test_failed_local_save_does_not_query(self):
        worker = module.LayerwiseKVPoolWorker.__new__(module.LayerwiseKVPoolWorker)
        worker._pool_profile = KVPoolProfile.from_config({"backend": "memcache"}, True)
        worker._attention_saved_layers = {1}
        worker.current_layer = 1
        worker.num_layers = 2
        worker._pool_profile = KVPoolProfile.from_config({"backend": "memcache"}, True)
        worker.pp_size = 1
        worker.kv_send_thread = object()
        with (
            patch.object(worker, "_wait_for_final_layer_save", side_effect=RuntimeError("save failed")) as wait,
            patch.object(worker, "process_layer_data") as prepare,
            patch.object(module, "get_tp_group") as group,
            self.assertRaisesRegex(RuntimeError, "save failed"),
        ):
            worker.prepare_layerwise_step(module.AscendConnectorMetadata(set()))
        prepare.assert_not_called()
        group.assert_not_called()
        wait.assert_called_once_with(2)
        self.assertEqual(worker._attention_saved_layers, {1})

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker


class TestMooncakeV2LocalDecodeBenchmark(unittest.TestCase):
    def _make_vllm_config(self, *, local_bench: bool = True, is_consumer: bool = True, tp_size: int = 1):
        extra = {"local_decode_benchmark": local_bench}
        transfer = MagicMock()
        transfer.is_kv_consumer = is_consumer
        transfer.kv_role = "kv_consumer" if is_consumer else "kv_producer"
        transfer.get_from_extra_config.side_effect = lambda key, default=None: extra.get(key, default)
        vllm_config = MagicMock()
        vllm_config.kv_transfer_config = transfer
        vllm_config.parallel_config.tensor_parallel_size = tp_size
        return vllm_config

    def test_pull_worker_local_decode_benchmark_fills_blocks_and_finishes(self):
        vllm_config = self._make_vllm_config(local_bench=True, is_consumer=True, tp_size=1)
        kv_cache_config = MagicMock()
        kv_cache_config.transfer_group_ids = [0, 1]

        fake_filler = MagicMock()
        fake_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector")
        fake_mod.DecodeBenchConnectorWorker = MagicMock(return_value=fake_filler)  # type: ignore[attr-defined]
        fake_stream = MagicMock()

        with (
            patch.dict(sys.modules, {fake_mod.__name__: fake_mod}),
            patch.object(torch, "npu", MagicMock(current_stream=MagicMock(return_value=fake_stream)), create=True),
        ):
            worker = MooncakePullConnectorWorker(vllm_config, "d-0", kv_cache_config)
            self.assertIsNone(worker.get_handshake_metadata())
            self.assertIsNone(worker.get_kv_connector_stats())
            self.assertEqual(worker.get_block_ids_with_load_errors(), set())

            kv_caches = {"layer0": torch.zeros(1)}
            worker.register_kv_caches(kv_caches)
            fake_filler.register_kv_caches.assert_called_once_with(kv_caches)

            req_a = MagicMock(local_block_ids=([0, 3, 1], [0, 5]))
            req_b = MagicMock(local_block_ids=([3, 2], [5, 7]))
            meta = MagicMock(requests={"req-a": req_a, "req-b": req_b})
            worker.start_load_kv(meta)

            self.assertEqual(
                fake_filler._fill_blocks.call_args_list,
                [unittest.mock.call(0, [1, 2, 3], 0), unittest.mock.call(1, [5, 7], 0)],
            )
            fake_stream.synchronize.assert_called_once()

            results = worker.get_transfer_results()
            self.assertEqual(results.finished_sending, set())
            self.assertEqual(results.finished_recving, {"req-a", "req-b"})
            self.assertEqual(worker.get_finished(), (set(), set()))

    def test_pull_worker_local_decode_benchmark_rejects_invalid_role_or_tp(self):
        kv_cache_config = MagicMock(transfer_group_ids=[0])
        for is_consumer, tp_size in ((False, 1), (True, 2)):
            with self.subTest(is_consumer=is_consumer, tp_size=tp_size):
                cfg = self._make_vllm_config(local_bench=True, is_consumer=is_consumer, tp_size=tp_size)
                with self.assertRaisesRegex(ValueError, "Local Decode benchmark requires a KV consumer with TP1"):
                    MooncakePullConnectorWorker(cfg, "d-0", kv_cache_config)

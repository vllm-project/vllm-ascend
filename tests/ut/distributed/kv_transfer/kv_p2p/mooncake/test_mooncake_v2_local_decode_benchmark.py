# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    MooncakePullConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
)


class _StubDecodeBenchFiller:
    def __init__(self, fill_mean: float = 0.0, fill_std: float = 0.0) -> None:
        self.fill_mean = fill_mean
        self.fill_std = fill_std
        self.kv_caches: dict[str, torch.Tensor | tuple[torch.Tensor, ...]] | None = None
        self.group_to_layers: dict[int, list[str]] = {0: ["layer0"], 1: ["layer1"]}
        self._zero_fill_group_ids: set[int] = set()
        self._fp8_dtypes: dict[str, torch.dtype] = {}
        self.fill_calls: list[tuple[int, list[int], float, float, torch.dtype]] = []

    def register_kv_caches(self, kv_caches) -> None:
        self.kv_caches = kv_caches

    def _fill_block_tensor(
        self,
        kv_cache: torch.Tensor,
        block_ids: list[int],
        fill_mean: float,
        fill_std: float,
        fill_dtype: torch.dtype,
    ) -> None:
        idx = torch.tensor(block_ids, dtype=torch.long, device=kv_cache.device)
        kv_cache[idx] = fill_mean
        self.fill_calls.append((id(kv_cache), list(block_ids), fill_mean, fill_std, fill_dtype))


class TestMooncakeV2LocalDecodeBenchmark(unittest.TestCase):
    def _make_vllm_config(
        self,
        *,
        local_bench: bool = True,
        is_consumer: bool = True,
        tp_size: int = 1,
        pp_size: int = 1,
    ):
        extra = {"local_decode_benchmark": local_bench}
        transfer = MagicMock()
        transfer.is_kv_consumer = is_consumer
        transfer.kv_role = "kv_consumer" if is_consumer else "kv_producer"
        transfer.get_from_extra_config.side_effect = lambda key, default=None: extra.get(key, default)
        vllm_config = MagicMock()
        vllm_config.kv_transfer_config = transfer
        vllm_config.parallel_config.tensor_parallel_size = tp_size
        vllm_config.parallel_config.pipeline_parallel_size = pp_size
        return vllm_config

    def test_pull_worker_local_decode_benchmark_preserves_existing_request_blocks(self):
        vllm_config = self._make_vllm_config(local_bench=True, is_consumer=True, tp_size=1, pp_size=1)
        kv_cache_config = MagicMock(transfer_group_ids=[0, 1], num_blocks=8)

        filler = _StubDecodeBenchFiller(fill_mean=0.25, fill_std=0.0)
        fake_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector")
        fake_mod.DecodeBenchConnectorWorker = MagicMock(return_value=filler)  # type: ignore[attr-defined]
        fake_stream = MagicMock()

        k_cache = torch.full((8, 4), -1.0)
        v_cache = torch.full((8, 4), -2.0)
        single_cache = torch.full((8, 4), -3.0)
        kv_caches = {"layer0": (k_cache, v_cache), "layer1": single_cache}

        with (
            patch.dict(sys.modules, {fake_mod.__name__: fake_mod}),
            patch.object(torch, "npu", MagicMock(current_stream=MagicMock(return_value=fake_stream)), create=True),
        ):
            worker = MooncakePullConnectorWorker(vllm_config, "d-0", kv_cache_config)
            self.assertIsNone(worker.get_handshake_metadata())
            self.assertIsNone(worker.get_kv_connector_stats())
            self.assertEqual(worker.get_block_ids_with_load_errors(), set())

            worker.register_kv_caches(kv_caches)

            # Admit first request on blocks [1, 2] (group 0) and [5] (group 1).
            req_a = MagicMock(local_block_ids=([0, 2, 1], [0, 5]))
            worker.start_load_kv(MagicMock(requests={"req-a": req_a}))
            self.assertEqual(worker.get_transfer_results().finished_recving, {"req-a"})

            # Simulate req-a decoding into its allocated blocks.
            k_cache[[1, 2]] = 9.0
            v_cache[[1, 2]] = 7.0
            single_cache[[5]] = 5.0

            # Admit second request on blocks [3, 4] (group 0) and [6, 7] (group 1).
            req_b = MagicMock(local_block_ids=([4, 3], [7, 6]))
            worker.start_load_kv(MagicMock(requests={"req-b": req_b}))

            # Second request's blocks are filled, while block 0 and req-a's blocks are preserved.
            self.assertTrue(torch.all(k_cache[[3, 4]] == 0.25))
            self.assertTrue(torch.all(v_cache[[3, 4]] == 0.25))
            self.assertTrue(torch.all(single_cache[[6, 7]] == 0.25))
            self.assertTrue(torch.all(k_cache[[1, 2]] == 9.0))
            self.assertTrue(torch.all(v_cache[[1, 2]] == 7.0))
            self.assertTrue(torch.all(single_cache[[5]] == 5.0))
            self.assertTrue(torch.all(k_cache[0] == -1.0))
            self.assertTrue(torch.all(v_cache[0] == -2.0))
            self.assertTrue(torch.all(single_cache[0] == -3.0))

            self.assertEqual(fake_stream.synchronize.call_count, 2)
            results = worker.get_transfer_results()
            self.assertEqual(results.finished_sending, set())
            self.assertEqual(results.finished_recving, {"req-b"})
            self.assertEqual(worker.get_finished(), (set(), set()))

    def test_pull_worker_local_decode_benchmark_rejects_non_block_indexed_layout(self):
        vllm_config = self._make_vllm_config(local_bench=True, is_consumer=True, tp_size=1, pp_size=1)
        kv_cache_config = MagicMock(transfer_group_ids=[0], num_blocks=8)

        filler = _StubDecodeBenchFiller(fill_mean=0.0, fill_std=0.0)
        filler.group_to_layers = {0: ["hybrid_layer"]}
        fake_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector")
        fake_mod.DecodeBenchConnectorWorker = MagicMock(return_value=filler)  # type: ignore[attr-defined]

        with (
            patch.dict(sys.modules, {fake_mod.__name__: fake_mod}),
            patch.object(torch, "npu", MagicMock(current_stream=MagicMock()), create=True),
        ):
            worker = MooncakePullConnectorWorker(vllm_config, "d-0", kv_cache_config)
            worker.register_kv_caches({"hybrid_layer": (torch.zeros(2, 4),)})
            req = MagicMock(local_block_ids=([1],))
            with self.assertRaisesRegex(ValueError, "block-indexed KV cache tensors"):
                worker.start_load_kv(MagicMock(requests={"req-a": req}))

    def test_pull_worker_local_decode_benchmark_rejects_invalid_role_tp_or_pp(self):
        kv_cache_config = MagicMock(transfer_group_ids=[0], num_blocks=8)
        for is_consumer, tp_size, pp_size in ((False, 1, 1), (True, 2, 1), (True, 1, 2)):
            with self.subTest(is_consumer=is_consumer, tp_size=tp_size, pp_size=pp_size):
                cfg = self._make_vllm_config(
                    local_bench=True,
                    is_consumer=is_consumer,
                    tp_size=tp_size,
                    pp_size=pp_size,
                )
                with self.assertRaisesRegex(
                    ValueError, "Local Decode benchmark requires a KV consumer with TP1 and PP1"
                ):
                    MooncakePullConnectorWorker(cfg, "d-0", kv_cache_config)

    def test_pull_scheduler_local_decode_benchmark_allows_minimal_kv_transfer_params(self):
        vllm_config = self._make_vllm_config(local_bench=True, is_consumer=True, tp_size=1, pp_size=1)
        scheduler = object.__new__(MooncakePullConnectorScheduler)
        scheduler.kv_transfer_config = vllm_config.kv_transfer_config
        scheduler._local_decode_benchmark = True
        scheduler._recving_thread = None
        scheduler._heartbeat_thread = None
        scheduler._reqs_need_recv = {}
        scheduler._reqs_recv_info = {}
        scheduler._reqs_in_batch = set()
        scheduler._log_mamba_request_allocation = MagicMock()

        request = MagicMock(
            request_id="req-minimal",
            num_prompt_tokens=1024,
            kv_transfer_params={"do_remote_prefill": True},
        )
        blocks = MagicMock()
        blocks.get_unhashed_block_ids_all_groups.return_value = ([1, 2],)
        blocks.get_block_ids.return_value = ([1, 2],)

        scheduler.update_state_after_alloc(request, blocks, num_external_tokens=1024)
        self.assertEqual(request.kv_transfer_params["do_remote_prefill"], False)
        self.assertEqual(scheduler._reqs_recv_info, {})

        meta = scheduler.build_connector_meta(MagicMock())
        self.assertIn("req-minimal", meta.requests)
        req_meta = meta.requests["req-minimal"]
        self.assertEqual(req_meta.local_block_ids, ([1, 2],))
        self.assertEqual(req_meta.remote_num_prompt_tokens, 1024)

        delay_free, finished_params = scheduler.request_finished(request, ([1, 2],))
        self.assertFalse(delay_free)
        self.assertIsNone(finished_params)

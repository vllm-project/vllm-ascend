# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Actual GLM pool bytes across independent P/D PCP head partitions."""

import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import validate_shared_pool
from vllm_ascend.distributed.kv_transfer.pd_pool.connector import LayerwisePoolConnector
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDMetadata, PoolPDRequest
from vllm_ascend.distributed.kv_transfer.pd_pool.parallel import PoolPDParallelConfig
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_pd_handoff_completion import glm_pcp_transfer
from .test_shared_io import MemoryBackend
from .test_shared_transfer import step


class TestIndependentPCP(unittest.TestCase):
    def test_core_defers_global_completion_until_last_pcp_reader_drains(self):
        from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

        for failed in (False, True):
            with self.subTest(failed=failed):
                aggregator = KVOutputAggregator(4)  # TP2 x PCP2

                def result(done, failure=False):
                    kv = KVConnectorOutput(
                        finished_recving={"d"} if done else None,
                        failed_recving={"d"} if failure else set(),
                    )
                    # IPC gives each response its own object. Do not hand the
                    # aggregator Core's process-global EMPTY singleton here.
                    return replace(ModelRunnerOutput.with_kv_conn_output_only(kv), kv_connector_output=kv)

                first = aggregator.aggregate([result(True), result(True, failed), result(True), result(False)])
                self.assertFalse(first.kv_connector_output.finished_recving)
                self.assertFalse(first.kv_connector_output.failed_recving)
                last = aggregator.aggregate([result(False), result(False), result(False), result(True)])
                self.assertEqual(last.kv_connector_output.finished_recving, {"d"})
                self.assertEqual(last.kv_connector_output.failed_recving, {"d"} if failed else set())

    def test_glm_payloads_and_reference_budget_across_independent_pcp(self):
        from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

        pairs = [
            (p, d, False, False, 7) for p, d in ((1, 2), (2, 1), (2, 2), (2, 3), (3, 2), (1, 4), (4, 1), (3, 4), (4, 3))
        ]
        pairs.extend(((1, 2, True, False, 4), (3, 2, True, True, 7), (2, 3, False, True, 5), (2, 2, True, False, 9)))
        for orientation in ("SD", "DS"):
            with patch.dict("os.environ", VLLM_SSM_CONV_STATE_LAYOUT=orientation):
                get_conv_state_layout.cache_clear()
                for producer_pcp, consumer_pcp, layerwise, mtp, end in pairs:
                    with self.subTest(
                        orientation=orientation,
                        producer=producer_pcp,
                        consumer=consumer_pcp,
                        layerwise=layerwise,
                        mtp=mtp,
                        end=end,
                    ):
                        self._round_trip(producer_pcp, consumer_pcp, orientation, layerwise, mtp, end)
        get_conv_state_layout.cache_clear()

    def _round_trip(self, producer_pcp, consumer_pcp, orientation, layerwise, mtp, cache_end):
        backend, commons, consumers, writers = MemoryBackend(), [], [], []
        tp = 2
        source = PoolPDParallelConfig(tp, producer_pcp)
        request = PoolPDRequest(
            "p",
            cache_end + 1,
            "original",
            [[1, 2, 3], [1, 2, 3], [1], [1, 2, 3]] + ([[1, 2, 3], [1, 2, 3], [1]] if mtp else []),
            [bytes([i]) for i in range(1, 9)],
            cache_tokens=cache_end,
            handoff_ttl_s=60,
            handoff_id="a" * 32,
            producer_parallel=source,
        )

        def common(rank, pcp, pcp_rank, writing):
            result = glm_pcp_transfer(
                backend,
                tp,
                rank,
                pcp,
                pcp_rank,
                writing,
                layerwise,
                kv_dtype=torch.float8_e4m3fn,
                orientation=orientation,
                store_tp=tp,
                mtp=mtp,
            )
            commons.append(result[0])
            return result

        event = lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None)
        try:
            with patch.object(torch.npu, "Event", event):
                for pcp_rank in range(producer_pcp):
                    for rank in range(tp):
                        transfer, caches, _ = common(rank, producer_pcp, pcp_rank, True)
                        validate_shared_pool(transfer.worker.vllm_config, transfer.worker.kv_cache_config)
                        writer = PoolPDWorker(SimpleNamespace(shared_pool=transfer))
                        writer.handoff_store_tp = tp
                        full = ReqMeta(
                            "p",
                            block_ids_by_group=request.block_ids,
                            block_hashes=request.block_hashes,
                            can_save=True,
                            save_end_token=cache_end // 4 * 4,
                        )
                        writer.prepare(PoolPDMetadata(step(full), tails=[request]))
                        if layerwise:
                            for owner in caches:
                                writer.save_layer(owner)
                        writer.finish()
                        writers.append(writer)
                pinned = Counter(backend.soft_pins)
                self.assertTrue(pinned)
                for pcp_rank in range(consumer_pcp):
                    for rank in range(tp):
                        transfer, actual, padding = common(rank, consumer_pcp, pcp_rank, False)
                        validate_shared_pool(transfer.worker.vllm_config, transfer.worker.kv_cache_config)
                        _, wanted, _ = common(rank, consumer_pcp, pcp_rank, True)
                        receiver = PoolPDWorker(SimpleNamespace(shared_pool=transfer))
                        receiver.handoff_store_tp = tp
                        blocks = [list(ids) for ids in request.block_ids]
                        blocks[2] = [2]
                        if mtp:
                            blocks[6] = [2]
                        incoming = replace(request, request_id="d", block_ids=blocks)
                        if (producer_pcp, consumer_pcp, pcp_rank, rank, orientation, layerwise) == (
                            1,
                            2,
                            0,
                            0,
                            "SD",
                            False,
                        ):
                            sliced = tuple(
                                plan
                                for plan in receiver._plans(incoming, tail_only=False, writing=False)
                                if plan.partial_read
                            )
                            self.assertTrue(sliced)
                            backend.fail_copy = True
                            try:
                                with (
                                    patch.object(receiver, "_plans", return_value=sliced),
                                    self.assertRaisesRegex(RuntimeError, "MemCache copy failed"),
                                ):
                                    receiver._restore(incoming)
                            finally:
                                backend.fail_copy = False
                            self.assertFalse(backend.leases)
                            self.assertEqual(backend.soft_pins, pinned)
                        connector = object.__new__(LayerwisePoolConnector)
                        connector.worker = receiver
                        connector.bind_connector_metadata(PoolPDMetadata(step(), receives=[incoming]))
                        # Receiving "d" is independent of this rank's compute
                        # batch: another decode request, an empty local batch,
                        # or no-forward (no input-batch kwargs) must all work.
                        load_kwargs = (
                            {"request_ids": ["other-local-decode"]}
                            if pcp_rank == 0
                            else {"request_ids": []}
                            if pcp_rank % 2
                            else {}
                        )
                        connector.start_load_kv(None, **load_kwargs)
                        result = connector.get_transfer_results(set())
                        self.assertEqual(result.finished_recving, {"d"})
                        self.assertFalse(result.failed_recving)
                        consumers.append((receiver, incoming))
                        if consumer_pcp > 1:
                            self.assertEqual(backend.soft_pins, pinned)
                        for name, tensors in actual.items():
                            if name.endswith("kda"):
                                for value, expected in zip(tensors, wanted[name], strict=True):
                                    block = (cache_end - 1) // 4 + 1
                                    torch.testing.assert_close(value[block], expected[block], rtol=0, atol=0)
                            elif name.endswith("tail"):
                                torch.testing.assert_close(tensors[0][2], wanted[name][0][1], rtol=0, atol=0)
                            else:
                                ratio = 4 if name.endswith("indexer") else 1
                                for value, expected in zip(tensors, wanted[name], strict=True):
                                    if not value.numel():
                                        continue
                                    for token in range(cache_end // ratio):
                                        block, row = divmod(token, 4 // ratio)
                                        kernel, offset = divmod(row, value.shape[1])
                                        page = (block + 1) * (4 // ratio // value.shape[1]) + kernel
                                        self.assertTrue(
                                            torch.equal(
                                                value[page, offset].view(torch.uint8),
                                                expected[page, offset].view(torch.uint8),
                                            )
                                        )
                        self.assertTrue(torch.all(padding == 0xA5))
                # Simulate the release metadata only after ALL worker receives
                # have completed. A repeated metadata delivery is idempotent.
                for receiver, incoming in consumers:
                    receiver._release_handoff(incoming, completed=True)
                    receiver._release_handoff(incoming, completed=True)
                self.assertFalse(backend.soft_pins)
                self.assertFalse(backend.leases)
                # A second handoff can use the same immutable pool objects.
                # Complete local hits have no destination blocks or reads,
                # but must still consume exactly their own handoff budget.
                hit = replace(
                    request, handoff_id="b" * 32, local_tokens=cache_end, block_ids=[[] for _ in request.block_ids]
                )
                for writer in writers:
                    writer.handoff_requests = [hit]
                    writer._protect_handoffs()
                    writer.handoff_requests.clear()
                self.assertEqual(backend.soft_pins, pinned)
                for receiver, _ in consumers:
                    receiver._restore(hit)
                if consumer_pcp > 1:
                    self.assertEqual(backend.soft_pins, pinned)
                for receiver, _ in consumers:
                    receiver._release_handoff(hit, completed=True)
                self.assertFalse(backend.soft_pins)
        finally:
            for transfer in commons:
                transfer.close()


if __name__ == "__main__":
    unittest.main()

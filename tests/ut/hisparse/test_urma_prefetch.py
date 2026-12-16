# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for single-stream device-descriptor HiSparse URMA prefetch."""

import contextlib
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from vllm_ascend.hisparse import urma_copy as fc
from vllm_ascend.hisparse import urma_sync as fs


class DevicePrefetchTest(unittest.TestCase):
    def test_frame_batches_split_at_max_batch(self):
        cap = fc.MAX_BATCH + 17
        bins = (cap + fc.MAX_BATCH - 1) // fc.MAX_BATCH
        raw = torch.zeros(20 * cap + 4 * bins, dtype=torch.uint8)
        frame = fc.UrmaDescriptorFrame(raw, cap)
        self.assertEqual(len(frame.batches), 2)
        self.assertEqual(frame.batches[0][0].numel(), fc.MAX_BATCH)
        self.assertEqual(frame.batches[1][0].numel(), 17)
        self.assertEqual(frame.batches[0][3].shape, (1,))
        self.assertEqual(frame.batches[1][3].shape, (1,))

    def test_device_packets_order_and_bank_reuse(self):
        trace = []
        device = torch.device("cpu")

        class Event:
            def __init__(self):
                self.stream = None

            def record(self, stream):
                self.stream = stream.index
                trace.append(("record", stream.index))

        producer = NS(
            npu_stream=99,
            stream_id=99,
            index=99,
            device=device,
            wait_event=lambda event: trace.append(("reuse", event.stream)),
        )
        compute = NS(
            npu_stream=100,
            stream_id=100,
            index=100,
            device=device,
            wait_event=lambda event: trace.append(("join", event.stream)),
        )
        lane = NS(
            npu_stream=1,
            stream_id=1,
            index=1,
            device=device,
            wait_event=lambda event: trace.append(("ready", event.stream)),
        )
        bank = torch.empty((3, 128), dtype=torch.uint8)
        ws = NS(urma_resources=NS(stream=lane), descriptor_bank=bank, descriptor_producer_ptr=99)
        arena = NS(sparse_copy=lambda *_: trace.append(("copy",)) or 0)
        bindings = [(arena, 0, 0, 0)] * 3
        graph = NS()
        npu = NS(Event=Event, stream=lambda _: contextlib.nullcontext())

        with patch.object(torch, "npu", npu, create=True), fs.capture_scope(graph):
            t1 = fc.capture_device(ws, 2, 2, bindings, producer, lambda b, s: trace.append(("build", s)))
            for layer in range(3):
                t1.wait_layer(layer, compute)
            # Second group reusing the same bank must wait on bank_release from compute.
            t2 = fc.capture_device(ws, 2, 2, bindings, producer, lambda b, s: trace.append(("build", s)))
            for layer in range(3):
                t2.wait_layer(layer, compute)

        self.assertEqual(trace.count(("build", 4)), 2)
        self.assertEqual(trace.count(("copy",)), 6)
        self.assertIn(("reuse", 100), trace)
        self.assertEqual(len(getattr(graph, fs._DEVICE_WAITS_ATTR)), 2)

    def test_missing_follower_wait_raises(self):
        graph = NS()
        producer = NS(stream_id=99, device=torch.device("cpu"))
        bank = torch.empty((3, 128), dtype=torch.uint8)
        npu = NS(Event=lambda: NS())
        with (
            self.assertRaisesRegex(RuntimeError, "Missing follower completion wait"),
            patch.object(torch, "npu", npu, create=True),
            fs.capture_scope(graph),
        ):
            fs.capture_device_waits(producer, bank)


if __name__ == "__main__":
    unittest.main()

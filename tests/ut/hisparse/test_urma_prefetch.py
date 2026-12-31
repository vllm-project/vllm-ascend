# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for single-stream device-descriptor HiSparse URMA prefetch."""

import contextlib
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from vllm_ascend.hisparse.urma import layout as fl
from vllm_ascend.hisparse.urma import prefetch as fc
from vllm_ascend.hisparse.urma import sync as fs


class DevicePrefetchTest(unittest.TestCase):
    def test_packet_layout_hand_computed_boundaries(self):
        # Independently hand-computed reference values (do not derive expected via production helpers).
        cases = [
            (65_535, 1, 0, 524_280, 1_048_560, 1_310_700, 1_310_704, 1_310_720),
            (65_536, 1, 0, 524_288, 1_048_576, 1_310_720, 1_310_724, 1_310_784),
            (65_537, 2, 0, 524_296, 1_048_592, 1_310_740, 1_310_748, 1_310_784),
        ]
        for slots, bins, src_off, dst_off, size_off, cnt_off, used, stride in cases:
            layout = fl.urma_packet_layout(slots)
            self.assertEqual(layout.slots, slots)
            self.assertEqual(layout.bins, bins)
            self.assertEqual(layout.src_offset_bytes, src_off)
            self.assertEqual(layout.dst_offset_bytes, dst_off)
            self.assertEqual(layout.sizes_offset_bytes, size_off)
            self.assertEqual(layout.counts_offset_bytes, cnt_off)
            self.assertEqual(layout.used_bytes, used)
            self.assertEqual(layout.aligned_stride_bytes, stride)
            self.assertEqual(layout.dst_offset_i64, slots)
            self.assertEqual(layout.sizes_offset_i32, 4 * slots)
            self.assertEqual(layout.counts_offset_i32, 5 * slots)
        self.assertEqual(fc.MAX_BATCH, 65_536)

    def test_frame_views_respect_hand_computed_byte_offsets_and_neighbor_isolation(self):
        # For N = 3: src=[0,24), dst=[24,48), sizes=[48,60), counts=[60,64), used=64, stride=64 (or larger bank=128).
        bank = torch.full((3, 128), 0xA5, dtype=torch.uint8)
        pkt = bank[1]
        pkt[0:24].view(torch.int64).copy_(torch.tensor([1001, 1002, 1003], dtype=torch.int64))
        pkt[24:48].view(torch.int64).copy_(torch.tensor([2001, 2002, 2003], dtype=torch.int64))
        pkt[48:60].view(torch.int32).copy_(torch.tensor([656, 0, 656], dtype=torch.int32))
        pkt[60:64].view(torch.int32).copy_(torch.tensor([3], dtype=torch.int32))

        frame = fc.UrmaDescriptorFrame(pkt, 3)
        src, dst, sizes, counts = frame.columns(frame.npu)
        self.assertEqual(src.tolist(), [1001, 1002, 1003])
        self.assertEqual(dst.tolist(), [2001, 2002, 2003])
        self.assertEqual(sizes.tolist(), [656, 0, 656])
        self.assertEqual(counts.tolist(), [3])
        # Tail bytes in packet 1 and neighboring packets 0 and 2 remain untouched.
        self.assertTrue(torch.all(pkt[64:] == 0xA5))
        self.assertTrue(torch.all(bank[0] == 0xA5))
        self.assertTrue(torch.all(bank[2] == 0xA5))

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
        trace: list[tuple[str, object]] = []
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
        # A 33-row graph spans two batches per follower, even when K fits in one.
        rows, topk = 33, 2048
        bank = fc.allocate_descriptor_bank(device, rows * topk)
        ws = NS(urma_resources=NS(stream=lane), descriptor_bank=bank, descriptor_producer_ptr=99)

        def sparse_copy(src, *_args):
            trace.append(("copy", src.numel()))
            return 0

        arena = NS(sparse_copy=sparse_copy)
        bindings = [(arena, 0, 0, 0)] * 3
        graph = NS()
        npu = NS(Event=Event, stream=lambda _: contextlib.nullcontext())

        with patch.object(torch, "npu", npu, create=True), fs.capture_scope(graph):
            cases = [(None, 2), (0, 1), (3072, 1), (65_536, 1), (65_537, 2)]
            for limit, batches in cases:
                with self.subTest(limit=limit):
                    start = len(trace)
                    ticket = fc.capture_device(
                        ws, rows, topk, bindings, producer, lambda b, s: trace.append(("build", s)), limit=limit
                    )
                    for layer in range(3):
                        ticket.wait_layer(layer, compute)
                    sizes = [size for op, size in trace[start:] if op == "copy"]
                    self.assertEqual(sizes, [65_536, 2048][:batches] * 3)

        self.assertEqual(trace.count(("build", rows * topk)), len(cases))
        self.assertEqual(trace.count(("reuse", 100)), len(cases) - 1)
        self.assertEqual(len(getattr(graph, fs._DEVICE_WAITS_ATTR)), len(cases))

    def test_c8_plan_lives_through_last_attention(self):
        trace: list[int | str] = []
        compute = NS(stream_id=2, device="npu", npu_stream=2, wait_event=trace.append)
        producer = NS(stream_id=1, device="npu", wait_event=trace.append)
        npu = NS(Event=lambda: NS(record=lambda stream: trace.append("release")), current_stream=lambda: compute)
        ops = [object() for _ in range(3)]
        bank = torch.empty(1)
        with patch.object(torch, "npu", npu, create=True), fs.capture_scope(NS()):
            ticket = fs.capture_device_waits(producer, bank)
            ticket.payload_events = [[i, "plan"] for i in range(3)]
            ticket.c8_plan = torch.empty((1, 2056), dtype=torch.int32)
            for i, op in enumerate(ops):
                fs.defer_follower_wait(op, ticket, i)
                self.assertIs(fs.wait_for_follower(op), ticket)
                self.assertIsNone(fs.wait_for_follower(op))
                self.assertNotIn("release", trace)
                if i == 2:
                    with self.assertRaisesRegex(RuntimeError, "Cannot reuse"):
                        fs.capture_device_waits(producer, bank)
                ticket.finish_c8(compute)
            self.assertEqual(trace, [0, "plan", 1, "plan", 2, "plan", "release"])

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

    def test_c8_residual_rejects_invalid_buffers_before_launch(self):
        from vllm_ascend.ops.triton.hisparse import build_urma_c8_residual

        # Contiguous, differently offset views can still share most of a plan row.
        storage = torch.full((3, 2056), -1, dtype=torch.int32)
        plan = storage[:2]
        mapped = torch.zeros((2, 2048), dtype=torch.int32)
        owner = torch.zeros(256, dtype=torch.int32)
        output = torch.empty_like(plan)
        for indices, table, target, reason in (
            (mapped, owner, storage[1:], "Overlapping"),
            (mapped, owner[:-1], output, "owner table"),
            (mapped.long(), owner, output, "C8 plan"),
            (mapped, owner, output[:, :-1], "C8 plan"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                build_urma_c8_residual(plan, indices, table, target, 256, 144, 128)

    def test_default_urma_descriptor_lanes_scales_with_vector_cores(self):
        from vllm_ascend.ops.triton import hisparse as triton_hisparse
        from vllm_ascend.ops.triton import triton_utils

        cases = [
            # (num_vectorcore, rows, topk, block, expected_lanes)
            (56, 1, 2048, 128, 16),
            (56, 2, 2048, 128, 14),
            (56, 3, 2048, 128, 9),
            (56, 4, 2048, 128, 7),
            (56, 8, 2048, 128, 4),
            (56, 11, 2048, 128, 3),
            (56, 16, 2048, 128, 2),
            (56, 17, 2048, 128, 2),
            (56, 18, 2048, 128, 2),
            (56, 32, 2048, 128, 1),
            (64, 16, 2048, 128, 2),
            (72, 8, 2048, 128, 5),
            (72, 16, 2048, 128, 2),
            (72, 32, 2048, 128, 1),
            (144, 1, 16384, 128, 64),
        ]
        for vector_cores, rows, topk, block, expected in cases:
            with (
                patch.object(triton_utils, "init_device_properties_triton") as init_mock,
                patch.object(triton_utils, "get_vectorcore_num", return_value=vector_cores),
            ):
                self.assertEqual(
                    triton_hisparse._default_urma_descriptor_lanes(rows, topk, block),
                    expected,
                    msg=f"vector_cores={vector_cores} rows={rows}",
                )
                init_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()

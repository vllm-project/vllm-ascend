# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU regression checks for descriptors, graph ordering and changing plans."""

import contextlib
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from vllm_ascend.hisparse import urma_copy as cc


def packet(capacity):
    n = 20 * capacity + 4 * ((capacity + cc.MAX_BATCH - 1) // cc.MAX_BATCH)
    return torch.zeros(n, dtype=torch.uint8), torch.empty(n, dtype=torch.uint8)


def offsets(values):
    return np.asarray(values, dtype=np.uintp)


class CapturedCopyTest(unittest.TestCase):
    def test_bin_boundary_and_replay_after_empty(self):
        n = cc.MAX_BATCH + 1
        frame = cc.Frame(*packet(n), n)
        indices = np.arange(n, dtype=np.uintp)
        src = indices * 656
        src[-1] = cc._ZERO
        dst = indices[::-1].copy() * 1024
        lengths = np.full(n, 656, dtype=np.uintp)
        for live in (n, 0, cc.MAX_BATCH, 3):
            cc.fill_frame(frame, src[:live], dst[:live], lengths[:live], host_base=2**45, hot_base=2**46, zero_base=42)
            frame.npu.copy_(frame.cpu)
            self.assertEqual(
                [int(b[3].item()) for b in frame.batches], [min(cc.MAX_BATCH, live), max(0, live - cc.MAX_BATCH)]
            )
            remaining = live
            for j, (source, destination, size, count) in enumerate(frame.batches):
                k = int(count.item())
                begin = j * cc.MAX_BATCH
                ids = indices[begin : begin + k]
                np.testing.assert_array_equal(source[:k].numpy(), np.where(ids == n - 1, 42, ids * 656 + 2**45))
                np.testing.assert_array_equal(destination[:k].numpy(), dst[begin : begin + k] + 2**46)
                np.testing.assert_array_equal(size[:k].numpy(), lengths[begin : begin + k])
                remaining -= k
            self.assertEqual(remaining, 0)
        with self.assertRaises(ValueError):
            cc.fill_frame(frame, src[:-1], dst, lengths, host_base=0, hot_base=0, zero_base=0)
        for length in (0, 1 << 31):
            with self.assertRaises(ValueError):
                cc.fill_frame(frame, src[:1], dst[:1], offsets([length]), host_base=0, hot_base=0, zero_base=0)

    def test_capture_layer_order_and_dynamic_replay(self):
        from vllm_ascend.hisparse import urma_sync as follower_sync
        from vllm_ascend.hisparse.urma_prefetch import shard_spans

        lanes = 8
        capacity = 33
        slots = (capacity + lanes - 1) // lanes
        tasks = []
        plans = []
        actual = []
        current = []

        def enqueue(name, action=lambda: None):
            tasks.append((name, action))

        @contextlib.contextmanager
        def on_lane(lane):
            current.append(lane.index)
            try:
                yield
            finally:
                current.pop()

        real_frame = cc.Frame

        def frame(*args):
            result = real_frame(*args)
            raw = result.npu
            result.npu = NS(copy_=lambda src, **kw: enqueue("metadata", lambda: raw.copy_(src)), device="npu:0")
            return result

        def sparse(src, dst, lengths, count, device):
            lane = current[-1]
            self.assertEqual(device, "npu:0")

            def execute():
                n = int(count.item())
                actual.append((lane, list(zip(src[:n].tolist(), dst[:n].tolist(), lengths[:n].tolist()))))

            enqueue("aicpu", execute)
            return 0

        streams = tuple(NS(index=i, wait_stream=lambda producer: enqueue("fork")) for i in range(lanes))
        producer = NS(index=lanes)
        ticket = NS(completion_flag=lambda layer, shard: (layer, shard))

        def publish(stream, *, layers, prepare):
            self.assertEqual(layers, 3)
            ticket.prepare = prepare
            return ticket

        def signal(op, flag, ptr):
            layer, shard = flag
            self.assertEqual(shard, ptr)
            enqueue(f"{op}-{layer}")

        acl = NS(
            consume=lambda flag, ptr: signal("consume", flag, ptr),
            write=lambda flag, val, ptr: signal("release", flag, ptr),
        )
        sync = NS(publish_group=publish, _acl=lambda: acl, _pointer=lambda lane: lane.index)
        npu = NS(stream=on_lane, Event=lambda: NS(record=lambda lane: enqueue("event")))
        arena = NS(sparse_copy=sparse)
        bindings = [(arena, i * 1000, 10000 + i * 1000, 99999) for i in range(3)]
        layout = (capacity, capacity, 2, 1, 2)

        def spans(ws, rows, k, layout):
            return shard_spans(*plans[-1], layout[2])

        ws = NS(
            capacity=capacity,
            payload=NS(streams=streams, frames={capacity: [[packet(slots) for _ in streams] for _ in range(3)]}),
        )

        with (
            patch.object(cc, "sync", sync),
            patch.object(cc, "Frame", frame),
            patch.object(torch, "npu", npu, create=True),
        ):
            result = cc.capture(ws, 1, capacity, [layout] * 3, bindings, producer, spans)
        self.assertIs(result, ticket)
        self.assertEqual([len(a) for a in ticket.payload_events], [lanes] * 3)
        self.assertEqual(
            [name for name, _ in tasks],
            [
                "fork",
                "consume-0",
                "metadata",
                "aicpu",
                "event",
                "consume-1",
                "metadata",
                "aicpu",
                "event",
                "consume-2",
                "metadata",
                "aicpu",
                "release-3",
                "event",
            ]
            * lanes,
        )

        with patch.object(follower_sync, "SHARDS", lanes):
            for count in (capacity, 0, 1, 7, 8, capacity):
                src = np.arange(count, dtype=np.uintp) * 10
                if count:
                    src[-1] = cc._ZERO
                dst = np.arange(count, dtype=np.uintp)[::-1] * 2
                sizes = np.full(count, 2, dtype=np.uintp)
                plans.append((src, dst, sizes))
                submit = ticket.prepare()
                for layer in range(3):
                    for shard in range(lanes):
                        submit(layer, shard)
                actual.clear()
                for _, execute in tasks:
                    execute()
                for layer in range(3):
                    gathered = []
                    for shard in range(lanes):
                        observed_shard, descriptors = actual[shard * 3 + layer]
                        self.assertEqual(observed_shard, shard)
                        self.assertEqual(len(descriptors), count // lanes + int(shard < count % lanes))
                        gathered.extend(descriptors)
                    expected = [
                        (99999 if a == cc._ZERO else int(a) + layer * 1000, int(d) + 10000 + layer * 1000, 2)
                        for a, d in zip(src, dst, strict=True)
                    ]
                    self.assertEqual(gathered, expected)

    def test_join_covers_every_lane_for_each_consumer(self):
        from vllm_ascend.hisparse import urma_sync as fs

        producer = NS(stream_id=1, device="npu:0")
        compute = NS(stream_id=2, device="npu:0", wait_event=lambda e: waits.append(e))
        ticket = fs.LayerWaits(producer)
        waits = []
        ticket.payload_events = [[(layer, lane) for lane in range(8)] for layer in range(3)]
        with patch.object(fs, "capturing", return_value=True):
            for layer in range(3):
                ticket.wait_layer(layer, compute)
                self.assertEqual(waits[layer * 8 :], ticket.payload_events[layer])

    def test_device_packets_need_no_host_replay_hook(self):
        from vllm_ascend.hisparse import urma_sync as fs

        class Event:
            def record(self, stream):
                self.stream = stream.index
                trace.append(("record", stream.index))

        trace = []
        device = torch.device("cpu")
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
        lanes = tuple(
            NS(npu_stream=i + 1, index=i, wait_event=lambda event: trace.append(("ready", event.stream)))
            for i in range(8)
        )
        bank = torch.empty((3, 8, 64), dtype=torch.uint8)
        resources = NS(streams=lanes)
        arena = NS(sparse_copy=lambda *_: trace.append(("copy",)) or 0)
        graph = NS(_arm_urma_replay=None)
        npu = NS(Event=Event, stream=lambda _: contextlib.nullcontext())
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(fs, "_acl", side_effect=AssertionError("unexpected Host handshake")),
            fs.capture_scope(graph, require_arm_hook=True),
        ):
            build = lambda memory, slots: trace.append(("build", memory.data_ptr(), slots))
            workspace = NS(payload=resources, bank=bank, bank_producer=99)
            ticket = cc.capture_device(workspace, 2, 8, [(arena,)] * 3, producer, build)
            with self.assertRaisesRegex(RuntimeError, "before all follower waits"):
                cc.capture_device(workspace, 2, 8, [(arena,)] * 3, producer, build)
            for layer in range(3):
                ticket.wait_layer(layer, compute)
            first_group = list(trace)
            second = cc.capture_device(workspace, 2, 8, [(arena,)] * 3, producer, build)
            for layer in range(3):
                second.wait_layer(layer, compute)
        self.assertIsNone(graph._arm_urma_replay)
        self.assertEqual(graph._urma_device_waits, (ticket, second))
        self.assertEqual(ticket.descriptor_ready.stream, 99)
        fs.close_graph(graph)
        self.assertFalse(hasattr(graph, "_urma_device_waits"))
        self.assertEqual(trace[:2], [("build", bank.data_ptr(), 2), ("record", 99)])
        for lane in range(8):
            offset = 2 + 7 * lane
            self.assertEqual(trace[offset : offset + 7], [("ready", 99)] + [("copy",), ("record", lane)] * 3)
        self.assertEqual(first_group[-25:-1], [("join", lane) for lane in range(8)] * 3)
        self.assertEqual(
            trace[len(first_group) - 1 : len(first_group) + 2],
            [("record", 100), ("reuse", 100), ("build", bank.data_ptr(), 2)],
        )


if __name__ == "__main__":
    unittest.main()

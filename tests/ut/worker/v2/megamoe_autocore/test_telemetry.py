# SPDX-License-Identifier: Apache-2.0
"""Host-only checks. Fake events deliberately do not implement synchronize()."""

import json
import tempfile
import unittest
from pathlib import Path

from vllm_ascend.worker.v2.megamoe_autocore.telemetry import (
    WIDTH,
    AsyncLog,
    EventRing,
    GroupTelemetry,
    summarize,
    summarize_quality,
)


class Stream:
    def __init__(self):
        self.waits = []
        self.us = 0

    def wait_event(self, event):
        self.waits.append(event)
        self.us = max(self.us, event.us)


class Event:
    def __init__(self, enable_timing=False):
        self.timing = enable_timing
        self.ready = True

    def record(self, stream):
        self.us = stream.us

    def query(self):
        return self.ready

    def elapsed_time(self, other):
        assert self.timing and other.timing and self.ready and other.ready
        return (other.us - self.us) / 1000.0


class Device:
    Stream = Stream
    Event = Event

    def __init__(self):
        self.main = Stream()

    def current_stream(self):
        return self.main


def record(ring, step, usec=200, **kwargs):
    ticket = ring.begin(step)
    ring.mark_graph_start(ticket, 4, 20, 12)
    ring._npu.main.us += usec // 2
    ring.mark_graph_end(ticket)
    ring._npu.main.us += usec - usec // 2
    ring.finish(ticket, **kwargs)
    return ticket


class TestRing(unittest.TestCase):
    def test_observer_joins_late_side_stream_and_defers_cpu_read(self):
        device = Device()
        ring = EventRing(device)
        side = Event()
        side.us = 800
        reads = []

        def ready_data():
            reads.append(True)
            return {"route_rows": 2048}

        ticket = record(ring, 1, dependencies=[side], metadata=ready_data)
        self.assertEqual(device.main.waits, [])
        self.assertEqual(ring._observer.waits, [ticket.events.main_end, side])
        ticket.events.end.ready = False
        self.assertEqual(ring.poll(), [])
        self.assertEqual(reads, [])
        ticket.events.end.ready = True
        (sample,) = ring.poll()
        self.assertEqual((sample.target_graph_us, sample.device_step_us), (100, 800))
        self.assertEqual(reads, [True])
        self.assertEqual(ring.encode(1).route_rows, 2048)
        self.assertEqual(len(ring.encode(1)), WIDTH)

    def test_no_overtake_no_overwrite_recovery_after_drop(self):
        ring = EventRing(Device(), capacity=2)
        head = record(ring, 1)
        head.events.end.ready = False
        record(ring, 2)
        self.assertEqual(ring.poll(), [])
        self.assertIsNone(record(ring, 3))
        self.assertEqual(ring.dropped, 1)
        head.events.end.ready = True
        self.assertEqual([s.step_id for s in ring.poll()], [1, 2])
        record(ring, 4, metadata={"route_rows": lambda: 32})
        ring.poll()
        self.assertEqual(ring.watermark, 4)
        self.assertEqual(ring.encode(4).route_rows, 32)
        self.assertNotEqual(ring.encode(3).status, 0)
        self.assertNotEqual(ring.encode(1).status, 0)

    def test_partial_dependency_keeps_graph_time_only(self):
        ring = EventRing(Device())
        reads = []
        record(ring, 1, dependencies=[None], metadata=lambda: reads.append(1))
        record(ring, 2, complete=False, metadata={"route_rows": lambda: reads.append(2)})
        for sample in ring.poll():
            self.assertEqual(sample.reason, "incomplete_timing")
            self.assertIsNone(sample.device_step_us)
            self.assertEqual(sample.target_graph_us, 100)
        self.assertEqual(ring.invalid, 2)
        self.assertEqual(reads, [])
        self.assertLess(ring.watermark, 1)

    def test_background_jsonl(self):
        with tempfile.NamedTemporaryFile(dir=".", delete=False) as handle:
            file = Path(handle.name)
        try:
            log = AsyncLog(file, batch_size=16)
            ring = EventRing(Device(), rank=3, log=log)
            record(ring, 1, metadata={"verified": 3, "accepted": 2})
            ring.poll()
            log.close()
            row = json.loads(file.read_text(encoding="utf-8"))
            self.assertEqual((row["rank"], row["accepted"], row["step_id"]), (3, 2, 1))
            self.assertEqual(log.errors + log.dropped, 0)
        finally:
            file.unlink(missing_ok=True)


class TestAggregation(unittest.TestCase):
    def setUp(self):
        self.rings = [EventRing(Device(), rank=i, capacity=8) for i in range(16)]
        self.ns = 100000
        self.group = GroupTelemetry(clock_ns=lambda: self.ns)

    def columns(self, step):
        for i, ring in enumerate(self.rings):
            record(ring, step, 400 if i == step else 200, metadata={"route_rows": 2 if i == 0 else 1})
            ring.poll()
        return [r.encode(step) for r in self.rings]

    def test_rotating_straggler(self):
        results = [self.group.resolve(self.columns(step), step + 1) for step in range(1, 5)]
        self.assertEqual(results[0].route_skew, 32 / 17)
        stats = summarize(results)
        self.assertEqual(stats["mean_us"], 400)
        self.assertEqual(stats["slow_ranks"], {1: 1, 2: 1, 3: 1, 4: 1})

    def test_coalesced_watermark_no_interpolation(self):
        self.assertIsNone(self.group.resolve([r.encode(None) for r in self.rings], 1))
        self.assertEqual(self.group.resolve(self.columns(1), 2).completed_us, 100)
        self.columns(2)
        third = self.columns(3)
        self.ns = 900000
        second = self.group.resolve([r.encode(2) for r in self.rings], 4)
        self.assertIsNone(second.completed_us)
        self.assertEqual((self.group.span, self.group.lag, self.group.wall_us_per_step), (2, 1, 400))
        self.ns = 1100000
        self.assertEqual(self.group.resolve(third, 5).completed_us, 900)
        self.assertIsNone(self.group.wall_us_per_step)

    def test_any_invalid_rank_or_missing_step_discards_window(self):
        for fault in [
            dict(config_epoch=1),
            dict(graph_id=2),
            dict(cores=24),
            dict(rank=0),
            dict(group_epoch=20),
            dict(step_id=2),
            dict(status=1),
            dict(watermark=0),
        ]:
            with self.subTest(fault=fault):
                self.setUp()
                cols = self.columns(1)
                cols[-1] = cols[-1]._replace(**fault)
                sample = self.group.resolve(cols, 2)
                self.assertFalse(sample.valid)
                with self.assertRaises(ValueError):
                    summarize([sample])
        self.assertFalse(self.group.resolve(cols[:-1], 2).valid)

    def test_no_duplicate_or_missing_ids(self):
        first = self.columns(1)
        self.assertTrue(self.group.resolve(first, 2).valid)
        self.assertEqual(self.group.resolve(first, 3).reason, "out_of_order")
        self.assertEqual(self.group.resolve(self.columns(3), 4).reason, "gap")
        self.assertTrue(self.group.resolve(self.columns(4), 5).valid)

    def test_quality_uses_actual_totals_and_missing_is_unknown(self):
        rows = [
            dict(rank=0, drafted=3, verified=3, accepted=1, committed=1, frequency_mhz=1200),
            dict(rank=0, drafted=2, verified=1, accepted=1, committed=2),
        ]
        stats = summarize_quality(rows)
        self.assertEqual(stats["acceptance_rate"], 0.5)
        self.assertEqual(stats["committed"], 3)
        self.assertEqual(stats["frequency"][0]["coverage"], 0.5)
        self.assertEqual(stats["frequency"][0]["mean_mhz"], 1200)
        self.assertIsNone(summarize_quality([dict(rank=1, verified=0, accepted=0)])["acceptance_rate"])
        self.assertIsNone(summarize_quality([dict(rank=1, verified=3, committed=4)])["accepted"])


if __name__ == "__main__":
    unittest.main()

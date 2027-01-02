# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU invariants for the opt-in shared replica planner."""

import itertools
import unittest

import numpy as np

from vllm_ascend.distributed.eplb.cross_layer_plan import (
    SharedPlan,
    _loads,
    _peak,
    _place,
    _quotas,
    _refine,
    calibrate,
    graph_slots,
    initial_batches,
)


def verify_plan(plan, layers, ranks, experts):
    table, budget = plan
    assert table.shape == (layers, ranks, experts // ranks + 1)
    assert np.all(np.sort(table[:, :, :-1].reshape(layers, -1), axis=1) == np.arange(experts))
    assert np.all((table >= -1) & (table < experts))
    for layer in table:
        for row in layer:
            assert len(np.unique(row)) == len(row)
    active = table[:, :, -1] >= 0
    actual = active.sum(0)
    assert np.ptp(actual) <= 1 and int(actual.max()) <= budget <= max(1, layers - 3)
    slots = graph_slots(plan)
    assert (slots >= 0).all() and (slots < budget).all()
    start = table.copy()
    start[:, :, -1] = -1
    used = set()
    for batch in initial_batches(plan):
        endpoints: set[int] = set()
        changed = set()
        for layer_id, d, e in batch:
            (s,) = np.flatnonzero((start[layer_id, :, :-1] == e).any(1))
            addr = (d, int(slots[layer_id, d]))
            assert s != d and s not in endpoints and d not in endpoints
            assert layer_id not in changed and addr not in used
            assert start[layer_id, d, -1] < 0
            start[layer_id, d, -1] = e
            used.add(addr)
            endpoints.update((s, d))
            changed.add(layer_id)
    np.testing.assert_array_equal(start, table)


class TestSharedPlan(unittest.TestCase):
    def test_layout(self):
        for layers, ranks, width in [(8, 4, 5), (6, 2, 1), (7, 8, 3), (1, 2, 2), (18, 16, 4)]:
            rng = np.random.default_rng(107)
            n = ranks * width
            base = rng.lognormal(0, 2, (layers, n))
            a, b = [rng.poisson(base, size=(bins, layers, n)) for bins in (7, 10)]
            original = a.copy()
            result = calibrate(a, b, ranks, 0.67)
            verify_plan(result, layers, ranks, n)
            np.testing.assert_array_equal(a, original)
            np.testing.assert_array_equal(result.layout, calibrate(a, b, ranks, 0.67).layout)
            # Aggregate costs are symmetric. Different summation order can break ties in the last placement pass.
            reverse = calibrate(b, a, ranks, 0.67)
            self.assertEqual(result.budget, reverse.budget)
            verify_plan(reverse, layers, ranks, n)

    def test_cold_and_dominant(self):
        a = np.ones((3, 13, 64))
        a[:, 1] = 0
        a[:, 2, 0] = 10000
        a[:, 3, :3] = 1000
        plan = calibrate(a, a, 8, 0.67)
        verify_plan(plan, 13, 8, 64)
        used = (plan.layout[:, :, -1] >= 0).sum(1)
        self.assertEqual(used[1], 0)
        self.assertGreater(used[2], 1)
        self.assertEqual((plan.layout[2] == 0).sum(), 8)
        self.assertGreaterEqual(len(np.unique(plan.layout[3, :, -1][plan.layout[3, :, -1] >= 0])), 2)

    def test_invalid(self):
        a = np.ones((6, 8, 12))
        for b in (a[:0], a[:, :4], a[:, :, 1:], a * 0, -a, a * np.nan, a * np.inf, a.sum(0)):
            with self.assertRaises(ValueError):
                calibrate(a, b, 4, 0.67)
        for r, z in ((1, 0.67), (5, 0.67), (4, -1), (4, np.nan)):
            with self.assertRaises(ValueError):
                calibrate(a, a, r, z)
        with self.assertRaises(ValueError):
            graph_slots(SharedPlan(np.zeros((2, 2, 3), dtype=int), 1))

    def test_optimal_quota_at_fixed_tolerance(self):
        for seed in range(10):
            r = 3
            cost = np.random.default_rng(seed).random((r + 1, 5))
            q = _quotas(cost, r)
            allowed = [
                (sum(a), sum(cost[a[i], i] for i in range(5)))
                for a in itertools.product(range(r + 1), repeat=5)
                if sum(a) <= 2 * r
            ]
            limit = min(x[1] for x in allowed) * 1.01
            self.assertEqual(sum(q), min(size for size, loss in allowed if loss <= limit))
            self.assertLessEqual(cost[q, np.arange(5)].sum(), limit)

    def test_refinement(self):
        rng = np.random.default_rng(19)
        h = _loads(rng.poisson(4, size=(11, 9, 24)), 4)
        layout = _place(h, 4, np.array([0, 1, 2, 3, 4, 3, 2, 1, 0]), 0.67)
        old = layout.copy()
        before = _peak(h, layout)
        _refine(layout, h)
        self.assertTrue(np.all(_peak(h, layout) <= before + 1e-9))
        np.testing.assert_array_equal(old[:, :, -1], layout[:, :, -1])
        for original, updated in zip(old, layout):
            for e in original[:, -1]:
                if e >= 0:
                    np.testing.assert_array_equal(original == e, updated == e)

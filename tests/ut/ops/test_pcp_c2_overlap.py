# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the actual scheduling helper with deterministic stream/tensor doubles.

This module also runs directly with unittest and no installed torch/vLLM.
It validates Python ordering, not NPU execution or ACL event capture.
"""

import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


class _Tensor:
    def __init__(self, backend, name, shape=(8, 128)):
        self.backend, self.name, self.shape = backend, name, shape

    def record_stream(self, stream):
        self.backend.trace.append(("record", self.name, stream.name))

    def new_empty(self, shape, dtype):
        return _Tensor(self.backend, "empty", shape)

    def item(self):
        raise AssertionError("The scheduling helper must not read device values")


class _Backend:
    def __init__(self):
        self.trace = []
        self.main = self._make_stream("main")
        self.pool = self._make_stream("pool")
        self.current = self.main
        self.Stream = Mock(side_effect=AssertionError("Streams must be prepared by the worker"))

    def _make_stream(self, name):
        backend = self

        class Stream:
            def wait_stream(self, other):
                backend.trace.append(("wait", self.name, other.name))

        stream = Stream()
        stream.name = name
        return stream

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous


def _load_real_helper(backend):
    root = Path(__file__).resolve().parents[3]
    path = root / "vllm_ascend/ops/pcp_c2_overlap.py"
    spec = importlib.util.spec_from_file_location("_pcp_c2_protocol_under_test", path)
    module = importlib.util.module_from_spec(spec)
    fake_torch = ModuleType("torch")
    fake_torch.npu = backend
    fake_torch.bfloat16 = "bf16"
    with patch.dict(sys.modules, {"torch": fake_torch}):
        spec.loader.exec_module(module)
    return module.gather_and_pool_pcp_c2


class TestPCPC2OverlapProtocol(unittest.TestCase):
    def setUp(self):
        self.backend = _Backend()
        self.run_overlap = _load_real_helper(self.backend)

    def _case(self, rows=8, gather_error=None):
        backend = self.backend

        def tensor(name, shape=(rows, 128)):
            return _Tensor(backend, name, shape)

        kv, scores = tensor("kv"), tensor("scores")
        send, previous = tensor("send", (2, 256)), tensor("previous", (2,))
        controls = tensor("controls", (5, 2))
        metadata = SimpleNamespace(c2_ring_metadata=controls)
        compressor = SimpleNamespace(
            _pcp_c2_pool_stream=backend.pool,
            _ring_pooled=tensor("output"),
            state_cache=SimpleNamespace(kv_cache=tensor("ring", (3, 32, 1, 256))),
        )
        gathered, latent = tensor("gathered", (8, 256)), tensor("latent")
        calls = []

        def pool(k, s, meta, *, prev_rows, prev_row_indices, pool_phase):
            self.assertIs(k, kv)
            self.assertIs(s, scores)
            self.assertIs(meta, metadata)
            self.assertIs(prev_row_indices, previous)
            self.assertIs(backend.current, backend.pool if pool_phase == 1 else backend.main)
            self.assertIs(prev_rows, send if pool_phase == 1 else gathered)
            calls.append(pool_phase)
            backend.trace.append(("pool", pool_phase))
            return compressor._ring_pooled if pool_phase == 1 else latent

        def gather(value):
            self.assertIs(value, send)
            self.assertIs(backend.current, backend.main)
            backend.trace.append(("gather",))
            if gather_error is not None:
                raise gather_error
            return gathered

        compressor.pool_projected = Mock(side_effect=pool)
        gather = Mock(side_effect=gather)
        return SimpleNamespace(
            compressor=compressor, kv=kv, scores=scores, metadata=metadata, send=send,
            previous=previous, gather=gather, gathered=gathered, latent=latent, calls=calls,
        )

    def _run(self, case):
        return self.run_overlap(
            case.compressor, case.kv, case.scores, case.metadata, case.send, case.previous, case.gather,
        )

    def test_fork_precedes_collective_and_join_precedes_boundary_pool(self):
        self._run(self._case())
        actual = [event for event in self.backend.trace if event[0] != "record"]
        self.assertEqual(actual, [
            ("wait", "pool", "main"), ("pool", 1), ("gather",),
            ("wait", "main", "pool"), ("pool", 2),
        ])

    def test_all_cross_stream_tensors_register_lifetime(self):
        self._run(self._case())
        recorded = [event for event in self.backend.trace if event[0] == "record"]
        self.assertEqual({event[1] for event in recorded},
                         {"kv", "scores", "send", "previous", "controls", "ring", "output"})
        self.assertTrue(all(event[2] == "pool" for event in recorded))

    def test_return_values_are_final_phase_and_actual_gather(self):
        case = self._case()
        latent, gathered = self._run(case)
        self.assertIs(latent, case.latent)
        self.assertIs(gathered, case.gathered)

    def test_empty_physical_rank_still_participates_once(self):
        case = self._case(rows=0)
        latent, gathered = self._run(case)
        self.assertEqual(latent.shape, (0, 128))
        self.assertIs(gathered, case.gathered)
        case.gather.assert_called_once_with(case.send)
        case.compressor.pool_projected.assert_not_called()
        self.assertEqual(self.backend.trace, [("gather",)])

    def test_metadata_contents_remain_device_controlled(self):
        case = self._case()
        case.metadata.used_length = _Tensor(self.backend, "used", (2,))
        self._run(case)
        self.assertEqual(case.calls, [1, 2])

    def test_missing_stream_fails_before_collective(self):
        case = self._case()
        case.compressor._pcp_c2_pool_stream = None
        with self.assertRaisesRegex(RuntimeError, "prepared before graph capture"):
            self._run(case)
        case.gather.assert_not_called()
        case.compressor.pool_projected.assert_not_called()

    def test_collective_exception_propagates_without_retry_or_phase_two(self):
        error = RuntimeError("injected collective failure")
        case = self._case(gather_error=error)
        with self.assertRaises(RuntimeError) as caught:
            self._run(case)
        self.assertIs(caught.exception, error)
        case.gather.assert_called_once()
        self.assertEqual(case.calls, [1])
        self.assertIs(self.backend.current, self.backend.main)

    def test_consecutive_calls_do_not_reuse_previous_gather(self):
        first, second = self._case(), self._case()
        first_result = self._run(first)
        second_result = self._run(second)
        self.assertIs(first_result[1], first.gathered)
        self.assertIs(second_result[1], second.gathered)
        self.assertIsNot(first_result[1], second_result[1])
        self.assertEqual(first.calls, [1, 2])
        self.assertEqual(second.calls, [1, 2])

    def test_no_stream_created_inside_runtime_or_capture_body(self):
        self._run(self._case())
        self.backend.Stream.assert_not_called()

    def test_original_calling_stream_is_restored(self):
        self._run(self._case())
        self.assertIs(self.backend.current, self.backend.main)


if __name__ == "__main__":
    unittest.main()

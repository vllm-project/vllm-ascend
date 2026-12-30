# SPDX-License-Identifier: Apache-2.0
"""CPU interpretation of the real walker body and its production launch args.

This does not compile Triton or replace the separately prepared NPU probe.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
SOURCE = ROOT / "vllm_ascend/worker/v2/spec_decode/tree/rejection_sampler.py"


class Vector(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype)


def vector(x):
    return np.asarray(x).view(Vector)


class Pointer:
    def __init__(self, array, offset=0):
        self.array = np.asarray(array).reshape(-1)
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.array, self.offset + offset)


class TL:
    int32 = np.int32
    constexpr = object
    row = 0

    @classmethod
    def program_id(cls, dim):
        return vector(cls.row)

    @staticmethod
    def arange(start, end):
        return vector(np.arange(start, end))

    @staticmethod
    def full(shape, value, dtype):
        return vector(np.full(shape, value, dtype=dtype))

    @staticmethod
    def where(condition, left, right):
        return vector(np.where(condition, left, right))

    @staticmethod
    def min(value, axis):
        return vector(np.min(value, axis))

    @staticmethod
    def load(pointer, mask=True, other=0):
        index, valid = np.broadcast_arrays(np.asarray(pointer.offset, dtype=np.int64), mask)
        result = np.full(index.shape, other, dtype=pointer.array.dtype)
        if np.any(valid):
            selected = index[valid]
            if np.any(selected < 0) or np.any(selected >= pointer.array.size):
                raise AssertionError("unmasked invalid load")
            result[valid] = pointer.array[selected]
        return vector(result)

    @staticmethod
    def store(pointer, value, mask=True):
        index, values, valid = np.broadcast_arrays(np.asarray(pointer.offset, dtype=np.int64), value, mask)
        if np.any(valid):
            pointer.array[index[valid]] = values[valid]


def actual_walk():
    module = ast.parse(SOURCE.read_text())
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "_walk")
    node.decorator_list = []
    namespace = {"tl": TL}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_walk"]


class PlaceholderGuardTest(unittest.TestCase):
    def run_row(self, root_position, prompt_len=1153, tokens=(999, 40), targets=(40, 1459), active=True, mapping=19):
        slots = len(tokens)
        # Physical row zero deliberately has a different position; the selected
        # root is at row2. Prompt slot0 is also deliberately misleading.
        positions = np.array([-99, -98, root_position, *([root_position + 1] * (slots - 1))], dtype=np.int64)
        indices = np.arange(2, 2 + slots, dtype=np.int64)
        prefix = np.full(24, 9999, dtype=np.int32)
        if mapping >= 0:
            prefix[mapping] = prompt_len
        path = np.full(slots, -1, dtype=np.int32)
        samples = np.zeros(slots, dtype=np.int64)
        count = np.zeros(1, dtype=np.int32)
        arrays = [
            np.array([-1] + [0] * (slots - 1), dtype=np.int32),
            np.array(tokens, dtype=np.int64),
            np.array(targets, dtype=np.int64),
            np.array([0, slots], dtype=np.int32),
            np.array([active], dtype=np.int8),
            path,
            samples,
            count,
            positions,
            indices,
            np.array([mapping], dtype=np.int32),
            prefix,
        ]
        TL.row = 0
        actual_walk()(*[Pointer(x) for x in arrays], slots, slots, 1 << (slots - 1).bit_length())
        return samples.tolist(), path.tolist(), int(count[0]), slots - int(count[0]) if active else 0

    def test_native_placeholder_boundary_and_genuine_acceptance(self):
        cases = [(1152, [40, 0], [0, -1], 1, 1), (1153, [40, 1459], [0, 1], 2, 0), (1154, [40, 1459], [0, 1], 2, 0)]
        for root, samples, path, count, rejected in cases:
            with self.subTest(root=root):
                self.assertEqual(self.run_row(root), (samples, path, count, rejected))

    def test_wide_fork_second_leaf_and_rejection(self):
        self.assertEqual(
            self.run_row(1152, tokens=(999, 39, 40), targets=(40, 10, 20)), ([40, 0, 0], [0, -1, -1], 1, 2)
        )
        self.assertEqual(
            self.run_row(1153, tokens=(999, 39, 40), targets=(40, 10, 20)), ([40, 20, 0], [0, 2, -1], 2, 1)
        )
        self.assertEqual(self.run_row(1153, tokens=(999, 7), targets=(40, 20)), ([40, 0], [0, -1], 1, 1))

    def test_nonzero_request_slot_and_inactive_row(self):
        self.assertEqual(self.run_row(1153, prompt_len=1153, mapping=19)[2], 2)
        self.assertEqual(self.run_row(1153, prompt_len=2000, mapping=3)[2], 1)
        self.assertEqual(self.run_row(1153, active=False, mapping=-1), ([0, 0], [-1, -1], 0, 0))

    def test_empty_padding_no_invalid_gpu_pointer_reads(self):
        arrays = [
            np.array([-1, 0], dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.array([0, 0], dtype=np.int32),
            np.array([False]),
            np.full(2, -1, dtype=np.int32),
            np.zeros(2, dtype=np.int64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.array([-1], dtype=np.int32),
            np.zeros(24, dtype=np.int32),
        ]
        TL.row = 0
        actual_walk()(*[Pointer(x) for x in arrays], 2, 2, 2)
        self.assertEqual(arrays[7].tolist(), [0])
        self.assertEqual(arrays[5].tolist(), [-1, -1])

    def test_inactive_logit_without_query_does_not_dereference_negative_row(self):
        arrays = [
            np.array([-1, 0], dtype=np.int32),
            np.array([7]),
            np.array([8]),
            np.array([0, 1], dtype=np.int32),
            np.array([False]),
            np.full(2, -1, dtype=np.int32),
            np.zeros(2, dtype=np.int64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.array([-1], dtype=np.int64),
            np.array([-1], dtype=np.int32),
            np.zeros(24, dtype=np.int32),
        ]
        TL.row = 0
        actual_walk()(*[Pointer(x) for x in arrays], 2, 2, 2)
        self.assertEqual(arrays[7].tolist(), [0])
        self.assertEqual(arrays[5].tolist(), [-1, -1])

    def test_actual_launch_preserves_original_position_and_slot_tensors(self):
        module = ast.parse(SOURCE.read_text())
        sampler = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TreeRejectionSampler")
        method = next(n for n in sampler.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        call = next(
            n
            for n in ast.walk(method)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Subscript)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "_walk"
        )
        seen = []

        class Launch:
            def __getitem__(self, grid):
                return lambda *args: seen.append(args)

        batch = NS(
            input_ids=np.array([888, 40, 2688]),
            logits_indices=np.array([1, 2]),
            positions=object(),
            idx_mapping=object(),
        )
        prompt = object()
        owner = NS(sampler=NS(req_states=NS(prefill_len=NS(gpu=prompt))))
        namespace = dict(
            _walk=Launch(),
            num_reqs=1,
            parents=object(),
            input_batch=batch,
            target_token_ids=object(),
            cu=object(),
            active=object(),
            path=object(),
            sampled=object(),
            num_sampled=object(),
            self=owner,
            slots=2,
            width=2,
            triton=NS(next_power_of_2=lambda x: 2),
        )
        eval(compile(ast.Expression(call), str(SOURCE), "eval"), namespace)
        args = seen[0]
        self.assertIs(args[8], batch.positions)
        self.assertIs(args[9], batch.logits_indices)
        self.assertIs(args[10], batch.idx_mapping)
        self.assertIs(args[11], prompt)
        self.assertEqual(args[1].tolist(), [40, 2688])


if __name__ == "__main__":
    unittest.main()

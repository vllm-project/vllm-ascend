# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU control-flow checks of the actual Host-UVA kernel body.

This small evaluator checks which loads/stores execute, not Triton compilation,
NPU memory transactions, or BF16/FP8 conversion accuracy.
"""

import ast
import unittest
from pathlib import Path

import numpy as np


class _Pointer:
    def __init__(self, data, offset=0):
        self.data, self.offset = data, offset
        self.reads = []

    def __add__(self, offset):
        pointer = _Pointer(self.data, self.offset + offset)
        pointer.reads = self.reads
        return pointer


class _Language:
    """Evaluate row control flow with bounds-checked, counted CPU loads."""

    def __init__(self, program):
        self.program = program

    int64 = np.int64
    int8 = np.int8
    uint8 = np.uint8
    float32 = np.float32
    bfloat16 = np.float32
    float8e4nv = np.float32
    arange = staticmethod(np.arange)
    where = staticmethod(np.where)
    zeros_like = staticmethod(np.zeros_like)
    full = staticmethod(np.full)
    reshape = staticmethod(np.reshape)
    pointer_type = staticmethod(lambda dtype: dtype)

    def program_id(self, axis):
        return self.program

    @staticmethod
    def load(pointer):
        offset = pointer.offset
        assert np.all(np.asarray(offset) >= 0)
        assert np.all(np.asarray(offset) < len(pointer.data))
        pointer.reads.append(np.asarray(offset).size)
        return pointer.data[offset]

    @staticmethod
    def store(pointer, value):
        pointer.data[pointer.offset] = value


class _CpuCasts(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            # Test values are exactly representable; pointer casts are identities.
            return node.func.value
        return node


def _load_kernel(language):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/engram_lookup.py"
    tree = ast.parse(source.read_text())
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_engram_host_uva_gather_dequant_kernel"
    )
    kernel.decorator_list = []
    for arg in kernel.args.args:
        arg.annotation = None
    tree = ast.fix_missing_locations(_CpuCasts().visit(ast.Module(body=[kernel], type_ignores=[])))
    namespace = {
        "tl": language,
        "_decode_e8m0": lambda scales: np.exp2(scales.astype(np.int32) - 127).astype(np.float32),
    }
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace[kernel.name]


class TestEngramHostUvaControlFlow(unittest.TestCase):
    def _run_case(self, storage, tp, rank, ids_kind, tokens):
        width, group, chunk = 64, 32, 2
        local_heads, pad_heads = 24 // tp, 24 // tp + 1
        head_start = rank * local_heads
        vocab_start, table_rows = 10 + rank * 6, 6
        vocab_end = vocab_start + table_rows
        quantized, mxfp8 = storage != "bf16", storage == "mxfp8"
        codes = (np.arange(table_rows * width) % 7 - 3).astype(np.float32)
        scales = np.full(table_rows * width // group, 127 if mxfp8 else 2, dtype=np.float32)
        code_chunks = [_Pointer(part) for part in np.split(codes, table_rows // chunk)]
        scale_chunks = [_Pointer(part) for part in np.split(scales, table_rows // chunk)]
        code_table, scale_table = _Pointer(code_chunks), _Pointer(scale_chunks)
        # Every boundary and both sides of a chunk boundary, plus foreign heads.
        selected = np.array(
            [
                -1,
                vocab_start - 1,
                vocab_start,
                vocab_start + 1,
                vocab_start + 2,
                vocab_end - 1,
                vocab_end,
                vocab_end + 1,
            ]
        )
        selected = np.resize(selected, (tokens, local_heads))
        if ids_kind == "valid":
            selected = vocab_start + np.arange(tokens * local_heads).reshape(tokens, local_heads) % table_rows
        elif ids_kind == "invalid":
            selected.fill(-1)
        # Layer slices can have a token stride wider than the number of heads.
        ids_stride = 48
        ids = np.full((tokens, ids_stride), -1, dtype=np.int64)
        ids[:, head_start : head_start + local_heads] = selected
        output = np.full((tokens, pad_heads, width), 99, dtype=np.float32)
        expected = output.copy()
        owned_count = 0
        for token in range(tokens):
            for head in range(local_heads):
                index = selected[token, head]
                if vocab_start <= index < vocab_end:
                    owned_count += 1
                    start = (index - vocab_start) * width
                    expected[token, head] = codes[start : start + width] * (2 if storage == "int8" else 1)
                else:
                    expected[token, head] = 0
        language = _Language(0)
        kernel = _load_kernel(language)
        for program in range(tokens * local_heads):
            language.program = program
            kernel(
                code_table,
                scale_table,
                _Pointer(ids.ravel()),
                _Pointer(output.ravel()),
                tokens * local_heads,
                vocab_start,
                vocab_end,
                ids_stride,
                chunk,
                width,
                group,
                head_start,
                local_heads,
                pad_heads,
                quantized,
                mxfp8,
            )
        np.testing.assert_array_equal(output, expected)
        self.assertEqual(sum(code_table.reads), owned_count)
        self.assertEqual(sum(sum(part.reads) for part in code_chunks), owned_count * width)
        self.assertEqual(sum(scale_table.reads), owned_count if quantized else 0)
        scale_lanes = width // group if mxfp8 else width
        self.assertEqual(sum(sum(part.reads) for part in scale_chunks), owned_count * scale_lanes if quantized else 0)
        # Reuse the same dirty output with DEAD_ID: all local rows must be zero.
        ids.fill(-1)
        code_table.reads.clear()
        scale_table.reads.clear()
        for program in range(tokens * local_heads):
            language.program = program
            kernel(
                code_table,
                scale_table,
                _Pointer(ids.ravel()),
                _Pointer(output.ravel()),
                tokens * local_heads,
                vocab_start,
                vocab_end,
                ids_stride,
                chunk,
                width,
                group,
                head_start,
                local_heads,
                pad_heads,
                quantized,
                mxfp8,
            )
        np.testing.assert_array_equal(output[:, :local_heads], 0)
        np.testing.assert_array_equal(output[:, local_heads:], 99)
        self.assertEqual(code_table.reads, [])
        self.assertEqual(scale_table.reads, [])

    def test_lookup_loads_only_owned_rows(self):
        for storage in ("bf16", "int8", "mxfp8"):
            for tp in (1, 2, 8):
                for rank in range(tp):
                    for kind in ("valid", "invalid", "mixed"):
                        for tokens in (0, 1, 7):
                            with self.subTest(storage=storage, tp=tp, rank=rank, kind=kind, tokens=tokens):
                                self._run_case(storage, tp, rank, kind, tokens)


if __name__ == "__main__":
    unittest.main()

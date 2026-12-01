# SPDX-License-Identifier: Apache-2.0
"""CPU execution of the preparation kernel body; NPU compilation is tested separately."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.ut.models.qwen4_exp.gbsa_reference import reference_prepare


class _Value(np.ndarray):
    def to(self, dtype, bitcast=False):
        return (self.view(dtype) if bitcast else self.astype(dtype)).view(_Value)


def _value(value):
    return np.asarray(value).view(_Value)


class _Pointer:
    def __init__(self, storage, offset=0):
        self.storage, self.offset = storage, offset

    def __add__(self, offset):
        return _Pointer(self.storage, self.offset + offset)


class _Language:
    int32, int64, float32 = np.int32, np.int64, np.float32
    uint32, uint64 = np.uint32, np.uint64
    constexpr = object
    static_range = staticmethod(range)
    row = 0

    def program_id(self, axis):
        return _value(self.row)

    @staticmethod
    def arange(start, end):
        return _value(np.arange(start, end, dtype=np.int32))

    @staticmethod
    def load(pointer, mask=True, other=0):
        offsets, mask = np.broadcast_arrays(pointer.offset, mask)
        result = np.full(offsets.shape, other, dtype=pointer.storage.dtype)
        result[mask] = pointer.storage[offsets[mask]]
        return _value(result)

    @staticmethod
    def store(pointer, value, mask=True):
        offsets, values, mask = np.broadcast_arrays(pointer.offset, value, mask)
        pointer.storage[offsets[mask]] = values[mask]

    @staticmethod
    def sum(value, axis):
        return _value(np.sum(value, axis=axis, dtype=value.dtype))

    @staticmethod
    def max(value, axis):
        return _value(np.max(value, axis=axis))

    @staticmethod
    def cumsum(value, axis):
        return _value(np.cumsum(value, axis=axis, dtype=value.dtype))

    @staticmethod
    def minimum(a, b):
        return _value(np.minimum(a, b))

    @staticmethod
    def maximum(a, b):
        return _value(np.maximum(a, b))

    @staticmethod
    def where(condition, a, b):
        return _value(np.where(condition, a, b))

    @staticmethod
    def gather(value, indices, axis):
        return _value(np.take(value, indices, axis=axis))


class _Kernel:
    def __init__(self, function, language):
        self.function, self.language = function, language

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs.pop("num_warps")
            pointers = []
            for argument in args:
                if isinstance(argument, torch.Tensor):
                    storage = argument.as_strided(
                        (argument.untyped_storage().nbytes() // argument.element_size(),), (1,), storage_offset=0
                    ).numpy()
                    argument = _Pointer(storage, argument.storage_offset())
                pointers.append(argument)
            for row in range(grid[0]):
                self.language.row = row
                self.function(*pointers, **kwargs)

        return launch


def load_triton_functions(source, names, namespace):
    # NumPy and Triton expose integer widths in bytes and bits respectively.
    module = ast.parse(source.read_text().replace(".dtype.primitive_bitwidth", ".dtype.itemsize * 8"))
    functions = [node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    module.body[:] = functions
    exec(compile(module, str(source), "exec"), namespace)


def load_cpu_preparation():
    root = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton"
    language = _Language()
    namespace = {
        "torch": torch,
        "tl": language,
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    }
    load_triton_functions(root / "sharded_indexer.py", {"dcp_local_length"}, namespace)
    load_triton_functions(
        root / "qwen4_exp/gbsa_input_preparation.py",
        {"_prepare_qsa_gbsa_rows_kernel", "prepare_qsa_gbsa_inputs"},
        namespace,
    )
    namespace["_prepare_qsa_gbsa_rows_kernel"] = _Kernel(namespace["_prepare_qsa_gbsa_rows_kernel"], language)
    return namespace["prepare_qsa_gbsa_inputs"]


def make_inputs(groups, tail, pattern, dtype, rows=7):
    generator = torch.Generator().manual_seed(803)
    compact = torch.full((rows, 2 * (groups + 3)), -1, dtype=dtype)[:, ::2]
    selections = torch.randperm(groups, generator=generator).to(dtype)
    compact[:, :groups] = selections
    if pattern == "holes":
        compact[:, 1:groups:3] = -1
        compact[:, 2:groups:5] = groups + 1
    elif pattern == "prefix":
        compact[:, groups // 2 : groups] = -1
    elif pattern == "invalid":
        compact[:, :groups] = -1
    lengths = torch.tensor([groups * 4 + tail, 0, 3, 17], dtype=dtype).repeat_interleave(2)[::2]
    requests = torch.tensor([0, 1, 2, 3, -1, 0, 0], dtype=dtype)[:rows].repeat_interleave(2)[::2]
    positions = (lengths[requests.long()] - 1).repeat_interleave(2)[::2]
    for row, (position, request) in enumerate(zip(positions.tolist(), requests.tolist())):
        length = int(lengths[request])
        visible = min(max(position + 1, 0), length)
        tail_start = visible // 4 * 4
        tail = torch.arange(tail_start, visible, dtype=dtype)
        compact[row, groups : groups + tail.numel()] = tail
    table = torch.randint(0, 100, (4, 86), dtype=dtype, generator=generator)[:, ::2]
    return compact, positions, lengths, requests, table


@pytest.mark.parametrize("groups", [1, 2, 31, 128, 511, 512])
@pytest.mark.parametrize("tail", range(4))
@pytest.mark.parametrize("pattern", ["full", "prefix", "holes", "invalid"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("heads", [1, 2])
def test_kernel_integer_semantics(groups, tail, pattern, dtype, heads):
    compact, positions, lengths, requests, table = make_inputs(groups, tail, pattern, dtype)
    expected = reference_prepare(compact, positions, lengths, requests, table, heads)
    actual = load_cpu_preparation()(compact, positions, lengths, requests, table, heads)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_empty_preparation():
    compact, positions, lengths, requests, table = make_inputs(512, 1, "holes", torch.int32, rows=0)
    actual = load_cpu_preparation()(compact, positions, lengths, requests, table, 2)
    expected = reference_prepare(compact, positions, lengths, requests, table, 2)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_context_chunks_preserve_global_selection_and_mtp_tail():
    lengths = torch.tensor([4102, 17], dtype=torch.int32)
    positions = torch.tensor([4098, 4100, -1, 16], dtype=torch.int32)
    requests = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
    compact = torch.full((4, 515), -1, dtype=torch.int32)
    compact[:3, :512] = torch.randperm(512, generator=torch.Generator().manual_seed(7))
    compact[:3, 512:] = torch.arange(4096, 4099)
    compact[3, :2] = torch.tensor([0, 2])
    compact[3, 512] = 16
    original = compact.clone()
    prepare = load_cpu_preparation()
    covered = [[] for _ in positions]
    for start in range(0, 4102, 1024):
        chunk_starts = torch.full_like(lengths, start)
        chunk_lengths = (lengths - start).clamp(0, 1024)
        table = torch.zeros((2, 8), dtype=torch.int32)
        indices, counts, visible, *_ = prepare(
            compact,
            positions,
            lengths,
            requests,
            table,
            2,
            context_starts=chunk_starts,
            context_lengths=chunk_lengths,
        )
        for row in range(4):
            selected = [4 * group + token for group in indices[0, row, : counts[0, row]].tolist() for token in range(4)]
            end = int(visible[row])
            selected.extend(range(end // 4 * 4, end))
            covered[row].extend(start + token for token in selected)
    expected = list(range(2048)) + [4096, 4097, 4098]
    assert sorted(covered[0]) == sorted(covered[1]) == expected
    assert covered[2] == []
    assert sorted(covered[3]) == [0, 1, 2, 3, 8, 9, 10, 11, 16]
    torch.testing.assert_close(compact, original)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_pack_wide_positions_and_strided_buffers(dtype):
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton/qwen4_exp/qsa.py"
    module = ast.parse(source.read_text())
    kernel_node = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_pack_qsa_group_indices_kernel"
    )
    kernel_node.decorator_list = []
    module.body = [kernel_node]
    language = _Language()
    namespace = {"tl": language}
    exec(compile(module, str(source), "exec"), namespace)
    kernel = _Kernel(namespace["_pack_qsa_group_indices_kernel"], language)
    positions = torch.tensor([-2, -1, 0, 1, 2, 3, 4, 7, 2047, 4095, 16383, 2147483646], dtype=dtype)
    rows = positions.numel()
    indices = torch.arange(rows * 1024, dtype=torch.int32).reshape(rows, 1024)[:, ::2]
    lengths = torch.tensor([0, 4096, 32768], dtype=dtype)
    for request_id in [-1, 0, 1, 2, 3]:
        requests = torch.full((rows,), request_id, dtype=torch.int32)
        storage = torch.full((rows, 2051), -777, dtype=torch.int32)
        output = storage[:, :515]
        kernel[(rows,)](
            indices,
            positions,
            lengths,
            requests,
            output,
            *indices.stride(),
            lengths.stride(0),
            *output.stride(),
            rows,
            3,
            BLOCK_TOPK=512,
            COMPRESS_RATIO=4,
            OUTPUT_WIDTH=515,
            num_warps=1,
        )
        expected = torch.full_like(storage, -777)
        for row, position in enumerate(positions.tolist()):
            length = int(lengths[request_id]) if 0 <= request_id < 3 else 0
            complete = max(0, min((position + 1) // 4, length // 4, 512))
            expected[row, :515] = -1
            expected[row, :complete] = indices[row, :complete]
            start = ((position + 1) // 4) * 4
            for offset in range(3):
                if offset < (position + 1) - start and start + offset < length:
                    expected[row, 512 + offset] = start + offset
        torch.testing.assert_close(storage, expected, rtol=0, atol=0)

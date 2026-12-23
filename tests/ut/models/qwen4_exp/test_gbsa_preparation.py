# SPDX-License-Identifier: Apache-2.0
"""CPU execution of the preparation kernel body; NPU compilation is tested separately."""

import ast
import runpy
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


def _sort(value, dim, descending):
    ordered = np.sort(value, axis=dim)
    return _value(np.flip(ordered, axis=dim) if descending else ordered)


class _Pointer:
    def __init__(self, storage, offset=0):
        self.storage, self.offset = storage, offset

    def __add__(self, offset):
        return _Pointer(self.storage, self.offset + offset)


class _Language:
    int32, int64, float32 = np.int32, np.int64, np.float32
    constexpr = object
    static_range = staticmethod(range)
    row = 0
    extra = SimpleNamespace(cann=SimpleNamespace(extension=SimpleNamespace(sort=_sort)))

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


def load_cpu_preparation():
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton/qwen4_exp/gbsa_input_preparation.py"
    module = ast.parse(source.read_text())
    module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    language = _Language()
    for node in module.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    namespace = {
        **runpy.run_path(str(source.with_name("qsa_layout.py"))),
        "torch": torch,
        "tl": language,
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    }
    exec(compile(module, str(source), "exec"), namespace)
    for name in ("_copy_qsa_compact_rows_kernel", "_prepare_qsa_gbsa_rows_kernel"):
        namespace[name] = _Kernel(namespace[name], language)
    return namespace["prepare_qsa_gbsa_inputs"]


@pytest.mark.parametrize("groups", [1, 2, 16, 17, 31, 128, 511, 512])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("sort_complete_groups", [False, True])
def test_kernel_integer_semantics_sort_modes(groups, dtype, sort_complete_groups):
    compact, positions, lengths, requests, table = make_inputs(groups, 2, "holes", dtype)
    expected = reference_prepare(
        compact, positions, lengths, requests, table, 2, sort_complete_groups=sort_complete_groups
    )
    actual = load_cpu_preparation()(
        compact, positions, lengths, requests, table, 2, sort_complete_groups=sort_complete_groups
    )
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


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


# Original suite cross-multiplied groups (6) x tail (4) x pattern (4) x dtype
# (2) x heads (2) into 384 identical-body cases; each axis keeps a sweep over
# a fixed baseline below.
_GBSA_BASELINE = dict(groups=512, tail=2, pattern="holes", dtype=torch.int32, heads=2)


def _run_kernel_integer_semantics(groups, tail, pattern, dtype, heads):
    compact, positions, lengths, requests, table = make_inputs(groups, tail, pattern, dtype)
    expected = reference_prepare(compact, positions, lengths, requests, table, heads)
    actual = load_cpu_preparation()(compact, positions, lengths, requests, table, heads)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("pattern", ["full", "prefix", "holes", "invalid"])
@pytest.mark.parametrize("tail", range(4))
def test_kernel_integer_semantics_pattern_matrix(tail, pattern, dtype):
    _run_kernel_integer_semantics(512, tail, pattern, dtype, 2)


@pytest.mark.parametrize("groups", [1, 2, 31, 128, 511, 512])
def test_kernel_integer_semantics_groups_sweep(groups):
    _run_kernel_integer_semantics(groups, 2, "holes", torch.int32, 2)


def test_kernel_integer_semantics_heads_sweep():
    for heads in (1, 2):
        _run_kernel_integer_semantics(512, 2, "holes", torch.int32, heads)


def test_empty_preparation():
    compact, positions, lengths, requests, table = make_inputs(512, 1, "holes", torch.int32, rows=0)
    actual = load_cpu_preparation()(compact, positions, lengths, requests, table, 2)
    expected = reference_prepare(compact, positions, lengths, requests, table, 2)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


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


def test_request_layout_reuses_pages_and_preserves_per_token_tail():
    prepare = load_cpu_preparation()
    positions = torch.tensor([3, 4, 5, 7, 8])
    lengths = torch.tensor([6, 9], dtype=torch.int32)
    requests = torch.tensor([0, 0, 0, 1, 1])
    boundaries = torch.tensor([0, 3, 5], dtype=torch.int64)
    table = torch.tensor([[17], [3]], dtype=torch.int32)
    indices = torch.tensor([[0, 1, -1, -1, -1]] * 5)
    old = prepare(indices, positions, lengths, requests, table, 1)
    idx, count, kv_lens, cu_q, pages = prepare(indices, positions, lengths, requests, table, 1, boundaries)
    torch.testing.assert_close(idx, old[0])
    torch.testing.assert_close(count, old[1])
    assert kv_lens is lengths and cu_q is boundaries and pages is table


def test_verify_overlap_prepared_rows():
    from benchmarks.qwen4_verify_kv_reuse import analyze

    compact = torch.tensor(
        [[1, 3, 16, -1, -1], [2, 3, 16, 17, -1], [-1, -1, 16, 17, 18], [1, -1, -1, -1, -1], [3, 3, -1, -1, -1]]
    )
    lengths = torch.tensor([19, 16], dtype=torch.int32)
    owners = torch.tensor([0, 0, 0, -1, 1])
    table = torch.tensor([[7], [9]], dtype=torch.int32)
    positions = torch.tensor([16, 17, 18, 15, 15])
    idx, counts, visible, _, _ = load_cpu_preparation()(compact, positions, lengths, owners, table, 2)
    counts[1].zero_()
    args = (idx, counts, visible, torch.tensor([0, 3, 5]), owners, torch.tensor([True] * 4 + [False]), table)
    report = analyze(*args, ratio=4, page_size=128, head_dim=256)
    first, empty, other, _ = report["records"]
    assert (first["M"], first["U"], first["potential"]) == (4, 3, 0.25)
    assert first["pairwise"] == [1 / 3, 0, 0]
    assert first["residual_tokens"] == 6
    assert empty["potential"] is None
    assert other["U"] == 1
    assert (report["M"], report["U"]) == (5, 4)
    assert report["potential"] == pytest.approx(0.2)
    assert report["kv_bytes"] == 5 * 4 * 2 * 256 * 2
    idx[0, 0, 1] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        analyze(*args, ratio=4, page_size=128, head_dim=256)
    idx[0, 0, 1] = 4
    with pytest.raises(ValueError, match="future"):
        analyze(*args, ratio=4, page_size=128, head_dim=256)


@pytest.mark.parametrize("q", [1, 2, 4, 6, 8])
def test_verify_matched_workloads(q):
    from benchmarks.qwen4_verify_kv_reuse import CASES, analyze, synthetic

    for case, fraction in zip(CASES, [1, 0.5, 0]):
        compact, visible, table, owners, starts = synthetic(case, q, 2048, 2)
        lengths = torch.full((2,), 2048, dtype=torch.int32)
        idx, counts, _, _, _ = reference_prepare(compact, visible - 1, lengths, owners, table, 1)
        result = analyze(
            idx,
            counts,
            visible,
            starts,
            owners,
            torch.ones(2 * q, dtype=torch.bool),
            table,
            ratio=4,
            page_size=128,
            head_dim=256,
        )
        assert result["M"] == 2 * q * 60
        assert result["potential"] == pytest.approx(fraction * (1 - 1 / q))
        assert [record["pages"] for record in result["records"]] == [15, 15]

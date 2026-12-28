# SPDX-License-Identifier: Apache-2.0
"""Exercise production GBSA preparation and packing on CPU with a Triton interpreter."""

import ast
import runpy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import _Language, _Pointer, _value, load_cpu_preparation

ROOT = Path(__file__).resolve().parents[4]


class _PackingLanguage(_Language):
    def program_id(self, axis):
        return _value(self.program_ids[axis])


def _packing_kernel(function, language):
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                kwargs.pop("num_warps")
                pointers = []
                for tensor in args:
                    if not isinstance(tensor, torch.Tensor):
                        pointers.append(tensor)
                        continue
                    storage = tensor.as_strided(
                        (tensor.untyped_storage().nbytes() // tensor.element_size(),), (1,), storage_offset=0
                    )
                    if storage.dtype == torch.bfloat16:
                        storage = storage.view(torch.int16)
                    pointers.append(_Pointer(storage.numpy(), tensor.storage_offset()))
                for language.program_ids in np.ndindex(grid):
                    function(*pointers, **kwargs)

            return launch

    return Kernel()


def load_cpu_packing():
    source = ROOT / "vllm_ascend/ops/triton/batch_invariant/gbsa_packing.py"
    module = ast.parse(source.read_text())
    module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    for node in module.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    language = _PackingLanguage()
    namespace = {
        "torch": torch,
        "tl": language,
        "triton": SimpleNamespace(
            cdiv=lambda n, d: (n + d - 1) // d,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        ),
    }
    exec(compile(module, str(source), "exec"), namespace)
    namespace["_pack_selected_blocks"] = _packing_kernel(namespace["_pack_selected_blocks"], language)
    return namespace["pack_selected_kv"]


def load_cpu_adapter(enabled):
    namespace = {
        "torch": torch,
        **runpy.run_path(str(ROOT / "vllm_ascend/ops/gbsa.py")),
        **runpy.run_path(str(ROOT / "vllm_ascend/ops/triton/qwen4_exp/qsa_layout.py")),
        # This isolated CPU harness loads kernels without importing the NPU worker.
        "use_batch_invariant_impl": lambda target, name, **options: lambda impl: impl,
        "prepare_qsa_gbsa_inputs": load_cpu_preparation(),
        "pack_selected_kv": load_cpu_packing(),
    }
    for path in ("ops/batch_invariant/gbsa.py", "models/qwen4_exp/gbsa.py"):
        source = ROOT / "vllm_ascend" / path
        module = ast.parse(source.read_text())
        module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
        exec(compile(module, str(source), "exec"), namespace)
    if enabled:
        namespace["qsa_gbsa_attention"] = namespace["batch_invariant_gbsa"]
    return namespace


def make_metadata():
    metadata = torch.arange(1024, dtype=torch.int32)
    metadata[:3] = torch.tensor([0x5341534D, 8, 272])
    return metadata


def test_non_split_schedule_preserves_payload_and_is_idempotent():
    select = load_cpu_adapter(True)["_use_batch_invariant_gbsa_schedule"]
    metadata = make_metadata()
    expected = metadata.clone()
    expected[5:11] = torch.tensor([0, 0, 0, 2, 0, 0])
    select(metadata)
    torch.testing.assert_close(metadata, expected, rtol=0, atol=0)
    select(metadata)
    torch.testing.assert_close(metadata, expected, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", ["dtype", "size", "magic", "version", "header_size"])
def test_non_split_schedule_rejects_unknown_layout_before_mutation(invalid):
    metadata = make_metadata()
    if invalid == "dtype":
        metadata = metadata.long()
    elif invalid == "size":
        metadata = metadata[:-1]
    else:
        metadata[{"magic": 0, "version": 1, "header_size": 2}[invalid]] += 1
    before = metadata.clone()
    select = load_cpu_adapter(True)["_use_batch_invariant_gbsa_schedule"]
    select(make_metadata())  # A valid buffer must not authorize the next one.
    with pytest.raises(RuntimeError, match="metadata|scheduling"):
        select(metadata)
    torch.testing.assert_close(metadata, before, rtol=0, atol=0)


def make_packing_inputs(length, groups, heads, dim, dtype):
    generator = torch.Generator().manual_seed(38198)
    rows = 4
    pages = (length + 127) // 128
    # Interleaved K/V pages and sliced metadata reproduce non-contiguous sources.
    backing = torch.randn(rows * pages, 2, 128, heads, dim, generator=generator).to(dtype)
    table = torch.zeros(rows, pages * 2, dtype=torch.int32)[:, ::2]
    table.copy_(torch.randperm(rows * pages, generator=generator).reshape(rows, pages))
    indices = torch.full((heads, rows, groups * 2), -1, dtype=torch.int32)[:, :, ::2]
    counts = torch.zeros(heads, rows * 2, dtype=torch.int32)[:, ::2]
    visible = torch.full((rows,), length, dtype=torch.int32)
    for row in range(rows):
        full_count = max(0, min(length // 4, groups) - row)
        selected = torch.randperm(length // 4, generator=generator)[:full_count].tolist()
        indices[:, row, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
        counts[:, row] = len(selected)
    return backing, table, indices, counts, visible


def assert_packed_values(packed, backing, table, indices, counts, visible):
    keys, values, packed_indices, lengths, packed_table = packed
    rows = table.shape[0]
    capacity = keys.shape[0] // rows * 128
    torch.testing.assert_close(packed_table.cpu(), torch.arange(keys.shape[0], dtype=table.dtype).reshape(rows, -1))
    for row in range(rows):
        selected = indices[0, row, : counts[0, row]].tolist()
        tokens = [token for block in selected for token in range(block * 4, block * 4 + 4) if token < visible[row]]
        tokens.extend(range(int(visible[row]) // 4 * 4, int(visible[row])))
        assert lengths[row].item() == len(tokens)
        for head in range(indices.shape[0]):
            expected_indices = torch.full((indices.shape[-1],), -1, dtype=indices.dtype)
            expected_indices[: len(selected)] = torch.arange(len(selected), dtype=indices.dtype)
            torch.testing.assert_close(packed_indices[head, row].cpu(), expected_indices)
        for component, actual in enumerate((keys, values)):
            expected = torch.zeros(capacity, backing.shape[-2], backing.shape[-1], dtype=backing.dtype)
            for slot, token in enumerate(tokens):
                expected[slot] = backing[table[row, token // 128], component, token % 128].cpu()
            torch.testing.assert_close(
                actual.reshape(rows, capacity, *actual.shape[2:])[row].cpu(), expected, rtol=0, atol=0
            )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize(
    "length,groups,dim", [(4, 8, 7), (129, 33, 7), (130, 33, 7), (131, 33, 7), (20481, 512, 7), (305, 76, 256)]
)
def test_packing_preserves_values_under_page_relocation_and_batch_permutation(dtype, heads, length, groups, dim):
    backing, table, indices, counts, visible = make_packing_inputs(length, groups, heads, dim, dtype)
    original = backing.clone()
    pack = load_cpu_packing()
    packed = pack(backing[:, 0], backing[:, 1], table, indices, counts, visible)
    assert_packed_values(packed, backing, table, indices, counts, visible)

    page_order = torch.arange(backing.shape[0] - 1, -1, -1)
    relocated = torch.empty_like(backing)
    relocated[page_order] = backing
    relocated_table = page_order[table].to(table.dtype)
    order = [3, 0, 2, 1]
    mixed = pack(
        relocated[:, 0], relocated[:, 1], relocated_table[order], indices[:, order], counts[:, order], visible[order]
    )
    rows = len(order)
    for component in (0, 1):
        shape = (rows, -1, heads, dim)
        torch.testing.assert_close(
            mixed[component].reshape(shape), packed[component].reshape(shape)[order], rtol=0, atol=0
        )
    for row in range(rows):
        solo = pack(
            relocated[:, 0],
            relocated[:, 1],
            relocated_table[row : row + 1],
            indices[:, row : row + 1],
            counts[:, row : row + 1],
            visible[row : row + 1],
        )
        for component in (0, 1):
            torch.testing.assert_close(
                solo[component], packed[component].reshape(rows, *solo[component].shape)[row], rtol=0, atol=0
            )
    torch.testing.assert_close(backing, original, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["native", "packed", "fixed_packed"])
@pytest.mark.parametrize("precomputed", [False, True])
@pytest.mark.parametrize("rows", [1, 32, 33, 65])
def test_adapter_routes_all_rows_and_uses_matching_metadata(mode, precomputed, rows):
    enabled = mode != "native"
    namespace = load_cpu_adapter(enabled)
    calls = []
    metadata = make_metadata()
    prepared = metadata.clone() if precomputed else None
    generated = []

    def build_metadata(indices, counts, *args, **kwargs):
        generated.append((indices.clone(), kwargs["seqused_kv"].clone(), metadata.clone()))
        return generated[-1][2]

    namespace["generic_block_sparse_attention_metadata"] = build_metadata

    def attention(query, keys, values, indices, counts, block_shape, **kwargs):
        received = kwargs["metadata"]
        if precomputed and not enabled:
            assert received is prepared
            assert not generated
        else:
            assert received is generated[-1][2]
            assert received is not prepared
            torch.testing.assert_close(indices, generated[-1][0])
            torch.testing.assert_close(kwargs["seqused_kv"], generated[-1][1])
        expected = metadata.clone()
        if enabled:
            expected[5:11] = torch.tensor([0, 0, 0, 2, 0, 0])
        torch.testing.assert_close(received, expected)
        assert kwargs["cu_seqlens_q"].tolist() == list(range(len(query) + 1))
        calls.append(len(query))
        table = kwargs["block_table"]
        # Read the first selected value through the exact page table passed to CANN.
        first_token = indices[0, :, 0].long() * 4
        pages = table[torch.arange(len(query)), first_token // 128].long()
        first_value = values[pages, first_token % 128, 0, 0]
        return query + first_value[:, None, None], torch.empty(0)

    namespace["generic_block_sparse_attention"] = attention
    if not enabled:

        def unexpected_packing(*args):
            pytest.fail("packing must only run in batch-invariant mode")

        namespace["pack_selected_kv"] = unexpected_packing
    query = torch.arange(rows, dtype=torch.bfloat16)[:, None, None].expand(rows, 2, 8).clone()
    backing = (torch.arange(rows * 2 * 128 * 8) % 251).to(torch.bfloat16).reshape(rows, 2, 128, 1, 8)
    table = torch.arange(rows - 1, -1, -1, dtype=torch.int32)[:, None]
    compact = torch.tensor([1, 0, -1, -1, -1], dtype=torch.int32).repeat(rows, 1)
    lengths = torch.full((rows,), 9, dtype=torch.int32)
    output = torch.full_like(query, float("nan"))
    dispatch = namespace["qsa_gbsa_attention"]
    if mode == "packed":
        dispatch = partial(namespace["batch_invariant_gbsa"], fixed_width=False)
    result = dispatch(
        query,
        backing[:, 0],
        backing[:, 1],
        compact,
        table,
        torch.arange(rows),
        lengths - 1,
        lengths,
        output,
        prepared_metadata=prepared,
    )
    assert result is output
    expected = query + backing[table[:, 0].long(), 1, 4, 0, 0][:, None, None]
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    expected_calls = [min(32, rows - start) for start in range(0, rows, 32)] if enabled else [rows]
    if mode == "fixed_packed":
        expected_calls[-1] = 32
    assert calls == expected_calls
    assert len(generated) == (0 if precomputed and not enabled else len(calls))
    if prepared is not None:
        torch.testing.assert_close(prepared, metadata, rtol=0, atol=0)


@pytest.mark.parametrize("hnd", [False, True])
def test_packed_prefill_keeps_each_rows_visible_tail(hnd):
    namespace = load_cpu_adapter(True)
    namespace["generic_block_sparse_attention_metadata"] = lambda *args, **kwargs: make_metadata()
    calls = []

    def attention(query, keys, values, indices, counts, block_shape, **kwargs):
        calls.append(kwargs["seqused_kv"].tolist())
        assert kwargs["cu_seqlens_q"].tolist() == list(range(33))
        assert counts.tolist() == [[0, 1] + [0] * 30]
        return query, None

    namespace["generic_block_sparse_attention"] = attention
    query = torch.zeros(3, 1, 8, dtype=torch.bfloat16)
    keys = torch.zeros(2, 128, 1, 8, dtype=query.dtype)
    if hnd:
        keys = keys.transpose(1, 2)
    namespace["qsa_gbsa_attention"](
        query,
        keys,
        keys,
        torch.tensor([[-1, 0, 1, 2], [0, -1, -1, -1], [-1, 0, -1, -1]], dtype=torch.int32),
        torch.tensor([[1], [0]], dtype=torch.int32),
        torch.tensor([0, 0, 1]),
        torch.tensor([2, 3, 0]),
        torch.tensor([4, 1]),
        torch.empty_like(query),
        query_start_loc=torch.tensor([0, 2, 3]),
        max_query_len=2,
    )
    assert calls == [[3, 4] + [1] * 30]

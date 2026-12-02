# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the optional native Ascend DeepSelect TopK adapter and indexer callsite."""

from __future__ import annotations

import functools
import sys
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_ascend.ops import deep_select
from vllm_ascend.ops.triton import glm5_next_lightning_indexer as glm_indexer


@pytest.fixture(autouse=True)
def _clear_deep_select_cache() -> Iterator[None]:
    deep_select._load_deep_select_interface.cache_clear()
    yield
    deep_select._load_deep_select_interface.cache_clear()


class _KernelLauncher:
    """Subscriptable stand-in for Triton ``kernel[grid](...)`` launches."""

    def __init__(self, grid_fn: Any) -> None:
        self._grid_fn = grid_fn

    def __getitem__(self, grid: Any) -> Any:
        return self._grid_fn(grid)


class _FakeAscendDeepSelect:
    """CPU stand-in faithful to Ascend ``deep_select.interface`` C++ contracts.

    Enforces 32B row/base alignment, bf16 (int32-only, unsorted) vs fp32
    (int32/int64, sorted requires return_value), ``0 < topk <= 4096``,
    ``0 < vocab_size < 2M``, and 32B-aligned output slicing ``[:, :topk]``.
    """

    def __init__(self, align_bytes: tuple[int, int] = (32, 32)) -> None:
        self._align_bytes = align_bytes
        self.calls: list[dict[str, Any]] = []
        # Mirror real deep_select.interface's @lru_cache on get_stride_requirement.
        self.get_stride_requirement = functools.lru_cache(maxsize=1)(lambda: self._align_bytes)

    def _aligned_empty(self, dim0: int, dim1: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        out_align = self._align_bytes[1] // dtype.itemsize
        rounded = ((dim1 + out_align - 1) // out_align) * out_align
        return torch.empty((dim0, rounded), dtype=dtype, device=device)[:, :dim1]

    def topk(
        self,
        input: torch.Tensor,
        topk: int,
        sorted: bool = False,
        indices_type: torch.dtype = torch.int64,
        return_value: bool = True,
        abort_when_nan_found: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        elem = input.element_size()
        assert input.ndim == 2 and input.stride(1) == 1
        assert (input.stride(0) * elem) % self._align_bytes[0] == 0
        assert (input.storage_offset() * elem) % self._align_bytes[0] == 0
        assert 0 < topk <= 4096 and input.shape[0] > 0 and 0 < input.shape[1] < 2 * 1024 * 1024
        assert not (sorted and not return_value)
        if input.dtype == torch.bfloat16:
            assert not sorted and indices_type == torch.int32
        else:
            assert input.dtype == torch.float32 and indices_type in (torch.int32, torch.int64)

        self.calls.append(
            {
                "shape": tuple(input.shape),
                "dtype": input.dtype,
                "topk": topk,
                "sorted": sorted,
                "indices_type": indices_type,
                "return_value": return_value,
                "abort_when_nan_found": abort_when_nan_found,
            }
        )
        rows = input.shape[0]
        out_val = self._aligned_empty(rows, topk, input.dtype, input.device) if return_value else None
        out_idx = self._aligned_empty(rows, topk, indices_type, input.device)
        vals, idxs = torch.topk(input, topk, dim=-1, sorted=True)
        if not sorted:
            # Flip unsorted outputs so callers relying on descending order fail immediately.
            vals = vals.flip(-1)
            idxs = idxs.flip(-1)
        if out_val is not None:
            out_val.copy_(vals)
        out_idx.copy_(idxs.to(indices_type))
        return out_val, out_idx


def _install_fake_module(
    monkeypatch: pytest.MonkeyPatch,
    backend: _FakeAscendDeepSelect | None = None,
    *,
    allow_cpu_device: bool = True,
) -> _FakeAscendDeepSelect:
    """Install a fake ``deep_select.interface`` in ``sys.modules`` (keeps real ``@cache``)."""
    fake = _FakeAscendDeepSelect() if backend is None else backend
    pkg = ModuleType("deep_select")
    iface = ModuleType("deep_select.interface")
    iface.topk = fake.topk  # type: ignore[attr-defined]
    iface.get_stride_requirement = fake.get_stride_requirement  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deep_select", pkg)
    monkeypatch.setitem(sys.modules, "deep_select.interface", iface)
    deep_select._load_deep_select_interface.cache_clear()
    if allow_cpu_device:
        monkeypatch.setattr(deep_select, "_is_supported_device", lambda d: d.type in ("npu", "cpu", "meta"))
    return fake


def test_absent_and_invalid_alignment_fall_back_silently(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "deep_select", raising=False)
    monkeypatch.delitem(sys.modules, "deep_select.interface", raising=False)
    deep_select._load_deep_select_interface.cache_clear()
    monkeypatch.setattr(deep_select.importlib, "import_module", lambda name: (_ for _ in ()).throw(ImportError(name)))

    x = torch.randn(4, 32, dtype=torch.float32)
    assert deep_select.is_deep_select_supported(x, 5, sorted=True) is False
    vals, idxs = deep_select.topk_with_deep_select(x, 5, sorted=True, indices_dtype=torch.int32)
    ref_vals, ref_idxs = torch.topk(x, 5, dim=-1, sorted=True)
    assert vals is not None and torch.equal(vals, ref_vals) and torch.equal(idxs, ref_idxs.to(torch.int32))

    # Invalid alignment pairs (zero, bool, wrong arity, not divisible by element size) disable dispatch.
    monkeypatch.setattr(deep_select, "_is_supported_device", lambda d: d.type in ("npu", "cpu"))
    for bad_req in ((0, 32), (True, 32), (32,), (32, 2), (32, 12)):
        bad_mod = SimpleNamespace(topk=lambda *a, **kw: None, get_stride_requirement=lambda r=bad_req: r)
        monkeypatch.setattr(deep_select, "_load_deep_select_interface", lambda m=bad_mod: m)
        assert deep_select.is_deep_select_supported(x, 5, sorted=True, indices_dtype=torch.int64) is False


@pytest.mark.parametrize(
    "dtype,indices_dtype,sorted_val,return_val,topk,vocab_size,expected",
    [
        (torch.bfloat16, torch.int32, False, False, 16, 64, True),
        (torch.bfloat16, torch.int32, False, True, 4096, 4096, True),
        (torch.bfloat16, torch.int64, False, False, 16, 64, False),
        (torch.bfloat16, torch.int32, True, True, 16, 64, False),
        (torch.float32, torch.int64, True, True, 16, 64, True),
        (torch.float32, torch.int32, False, False, 512, 1024, True),
        (torch.float32, torch.int64, True, False, 16, 64, False),
        (torch.float16, torch.int32, False, True, 16, 64, False),
        (torch.int32, torch.int32, False, True, 16, 64, False),
        (torch.float32, torch.int64, False, True, 0, 64, False),
        (torch.float32, torch.int64, False, True, True, 64, False),
        (torch.float32, torch.int64, False, True, 4097, 8192, False),
        (torch.float32, torch.int64, False, True, 128, 64, False),
        (torch.float32, torch.int64, True, True, 8, 66, False),
        (torch.bfloat16, torch.int32, False, False, 8, 24, False),
    ],
)
def test_is_deep_select_supported_contract_matrix(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    indices_dtype: torch.dtype,
    sorted_val: bool,
    return_val: bool,
    topk: Any,
    vocab_size: int,
    expected: bool,
) -> None:
    _install_fake_module(monkeypatch)
    x = torch.empty((2, vocab_size), dtype=dtype, device="meta")
    assert (
        deep_select.is_deep_select_supported(
            x, topk, sorted=sorted_val, indices_dtype=indices_dtype, return_value=return_val
        )
        is expected
    )


def test_device_shape_bounds_and_storage_offset_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real device guard rejects CPU tensors.
    _install_fake_module(monkeypatch, allow_cpu_device=False)
    assert deep_select.is_deep_select_supported(torch.randn(2, 64, dtype=torch.float32), 8) is False

    _install_fake_module(monkeypatch, allow_cpu_device=True)
    # Zero batch would launch an invalid 0-block Ascend kernel.
    assert deep_select.is_deep_select_supported(torch.empty((0, 64), dtype=torch.float32), 8) is False
    # Ascend MAX_VOCAB_SIZE is strictly < 2M.
    assert (
        deep_select.is_deep_select_supported(
            torch.empty((2, deep_select.MAX_ASCEND_VOCAB_SIZE), dtype=torch.bfloat16, device="meta"),
            16,
            indices_dtype=torch.int32,
        )
        is False
    )
    assert (
        deep_select.is_deep_select_supported(
            torch.empty((2, deep_select.MAX_ASCEND_VOCAB_SIZE - 16), dtype=torch.bfloat16, device="meta"),
            16,
            indices_dtype=torch.int32,
        )
        is True
    )
    # Transposed non-unit last stride rejected.
    assert deep_select.is_deep_select_supported(torch.randn(64, 8, dtype=torch.float32).t(), 4) is False

    # Column-sliced view with aligned row stride (72*4=288) but unaligned base offset (1*4=4) rejected.
    backing = torch.randn(4, 72, dtype=torch.float32)
    assert deep_select.is_deep_select_supported(backing[:, 1:65], 8, sorted=True) is False
    # Aligned offset (8*4=32) accepted.
    assert deep_select.is_deep_select_supported(backing[:, 8:72], 8, sorted=True) is True


@pytest.mark.parametrize("mode", ["cold_absent", "warm_absent", "installed"])
def test_torch_compile_fullgraph_dynamic_without_patching_loader(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Prove Dynamo never traces into importlib/@cache across absent & installed states."""
    fake: _FakeAscendDeepSelect | None = None
    if mode == "installed":
        fake = _install_fake_module(monkeypatch)
    else:
        # Setting sys.modules entries to None forces real importlib._gcd_import
        # to raise ModuleNotFoundError without monkeypatching importlib.
        monkeypatch.setitem(sys.modules, "deep_select", None)
        monkeypatch.setitem(sys.modules, "deep_select.interface", None)
        deep_select._load_deep_select_interface.cache_clear()
        if mode == "warm_absent":
            assert deep_select._get_deep_select_alignment() is None

    torch._dynamo.reset()
    compile_count = 0
    captured_ops: list[Any] = []

    def _counting_eager(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> torch.fx.GraphModule:
        nonlocal compile_count
        compile_count += 1
        captured_ops.extend(node.target for node in gm.graph.nodes if node.op == "call_function")
        return gm

    @torch.compile(backend=_counting_eager, fullgraph=True, dynamic=True)
    def _compiled_topk(scores: torch.Tensor) -> torch.Tensor:
        _, indices = deep_select.topk_with_deep_select(
            scores, 8, sorted=True, indices_dtype=torch.int64, return_value=False
        )
        return indices

    for batch in (4, 7, 13):
        scores = torch.randn(batch, 128, dtype=torch.float32)
        actual = _compiled_topk(scores)
        expected = torch.topk(scores, 8, dim=-1, sorted=True).indices
        assert torch.equal(actual, expected)

    assert compile_count == 1
    if fake is not None:
        assert len(fake.calls) == 3
        assert fake.calls[0]["return_value"] is True  # sorted=True requires return_value=True
        assert any(
            op in (torch.ops.vllm_ascend.deep_select_topk, torch.ops.vllm_ascend.deep_select_topk.default)
            for op in captured_ops
        )


@pytest.mark.parametrize("require_contiguous", [True, False])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_torch_compile_aot_eager_unaligned_topk_strides(
    monkeypatch: pytest.MonkeyPatch,
    require_contiguous: bool,
    batch_size: int,
) -> None:
    """Fake and runtime strides must match for unaligned topk=5 under aot_eager."""
    fake = _install_fake_module(monkeypatch)

    # Check meta-tensor fake strides directly too.
    x_meta = torch.empty((batch_size, 64), dtype=torch.float32, device="meta")
    v_meta, i_meta = torch.ops.vllm_ascend.deep_select_topk(
        x_meta, 5, True, torch.int32, True, require_contiguous, 32, True
    )
    expected_stride = (5, 1) if require_contiguous else (8, 1)
    assert v_meta.stride() == expected_stride and i_meta.stride() == expected_stride

    torch._dynamo.reset()

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _compiled(scores: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        vals_out, idxs_out = deep_select.topk_with_deep_select(
            scores,
            5,
            sorted=True,
            indices_dtype=torch.int32,
            return_value=True,
            require_contiguous_output=require_contiguous,
        )
        # Ensure Dynamo never elides downstream .contiguous() when output is strided.
        return vals_out, idxs_out, idxs_out.contiguous()

    torch.manual_seed(17)
    x = torch.randn(batch_size, 64, dtype=torch.float32)
    vals, idxs, idxs_contig = _compiled(x)
    assert vals is not None
    assert vals.stride() == expected_stride and idxs.stride() == expected_stride
    if require_contiguous:
        assert vals.is_contiguous() and idxs.is_contiguous()
    else:
        assert idxs_contig.is_contiguous()
        if batch_size > 1:
            assert not vals.is_contiguous() and not idxs.is_contiguous()
            assert idxs_contig.stride() == (5, 1)
    ref_vals, ref_idxs = torch.topk(x, 5, dim=-1, sorted=True)
    assert torch.equal(vals, ref_vals) and torch.equal(idxs, ref_idxs.to(torch.int32))
    assert torch.equal(idxs_contig, ref_idxs.to(torch.int32))
    assert len(fake.calls) == 1

    # Unaligned column-sliced view passed into a compiled graph must fall back safely
    # without invoking backend.topk and without violating aot_eager output strides.
    backing = torch.randn(batch_size, 72, dtype=torch.float32)
    unaligned_view = backing[:, 1:65]
    u_vals, u_idxs, u_contig = _compiled(unaligned_view)
    assert u_vals is not None
    assert u_vals.stride() == expected_stride and u_idxs.stride() == expected_stride
    u_ref_vals, u_ref_idxs = torch.topk(unaligned_view, 5, dim=-1, sorted=True)
    assert torch.equal(u_vals, u_ref_vals) and torch.equal(u_idxs, u_ref_idxs.to(torch.int32))
    assert torch.equal(u_contig, u_ref_idxs.to(torch.int32))
    assert len(fake.calls) == 1


@pytest.mark.parametrize("pack_tail", [False, True])
def test_glm5_next_lightning_indexer_callsite_preserves_pack_tail_and_contiguity(
    monkeypatch: pytest.MonkeyPatch,
    pack_tail: bool,
) -> None:
    fake = _install_fake_module(monkeypatch)
    pool_size, index_topk, max_pool_seq_len = 4, 20, 16  # selected=5 (unaligned)
    lowest = glm_indexer.NEG_INF_SENTINEL

    def _ref_score_grid(grid: Any) -> Any:
        def _launch(qbar, cache, ends, pool_lens, table, positions, scores, start, rows, *args):
            scores.fill_(lowest)
            for r in range(rows):
                visible = min((int(positions[start + r].item()) + 1) // pool_size, int(pool_lens[0].item()))
                for p in range(visible):
                    scores[r, p] = float(p + 1)

        return _launch

    observed: list[tuple[tuple[int, ...], tuple[int, ...], torch.dtype]] = []

    def _ref_expand_grid(grid: Any) -> Any:
        def _launch(pool_ids, topk_scores, positions, ends, output, rows, start, last_q, selected, has_pools, *args):
            observed.append((pool_ids.stride(), topk_scores.stride(), pool_ids.dtype))
            for r in range(rows):
                tok = start + r
                pos = int(positions[tok].item())
                row_out = torch.full((output.shape[1],), -1, dtype=torch.int32)
                for c in range(index_topk):
                    p = c // pool_size
                    if p < selected and float(topk_scores[r, p].item()) > lowest:
                        row_out[c] = int(pool_ids[r, p].item()) * pool_size + (c % pool_size)
                tail_start = (pos + 1) // pool_size * pool_size
                tail_col = min(tail_start, index_topk) if pack_tail else index_topk
                for t in range((pos + 1) - tail_start):
                    row_out[tail_col + t] = tail_start + t
                output[tok] = row_out

        return _launch

    monkeypatch.setattr(glm_indexer, "_glm5_next_lightning_indexer_score_kernel", _KernelLauncher(_ref_score_grid))
    monkeypatch.setattr(glm_indexer, "_expand_pool_indices", _KernelLauncher(_ref_expand_grid))

    # Row 0: pos=13 -> 3 visible pools [0..11] + tail [12, 13]. When pack_tail=True,
    # tail writes cols 12..13 (lane 3); unsorted flipped pool_ids overwrite a valid pool.
    result = glm_indexer.glm5_next_lightning_indexer_triton(
        torch.randn(2, 4, 8, dtype=torch.bfloat16),
        torch.randn(1, 16, 1, 8, dtype=torch.bfloat16),
        torch.randn(2, 4, dtype=torch.bfloat16),
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([max_pool_seq_len], dtype=torch.int32),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.tensor([13, 65], dtype=torch.int64),
        index_topk=index_topk,
        index_kpool=pool_size,
        max_pool_seq_len=max_pool_seq_len,
        pack_tail=pack_tail,
        allow_cache_packing=False,
    )
    assert len(fake.calls) == 1
    assert fake.calls[0]["sorted"] is pack_tail
    assert fake.calls[0]["indices_type"] == torch.int32
    assert observed == [((5, 1), (5, 1), torch.int32)]

    row0 = result[0, 0]
    assert torch.equal(row0[row0 >= 0].sort().values, torch.arange(14, dtype=torch.int32))
    row1 = result[1, 0]
    assert torch.equal(row1[:index_topk].sort().values, torch.arange(44, 64, dtype=torch.int32))
    assert torch.equal(row1[index_topk : index_topk + 2], torch.tensor([64, 65], dtype=torch.int32))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.triton import prepare_indexer_indices as pii


@pytest.mark.parametrize(("ratio", "pos_dtype", "chunk"), [(2, torch.int64, 16384 * 512), (1, torch.int32, 8)])
def test_prepare_indexer_indices_fast_sort_equivalence(monkeypatch, ratio, pos_dtype, chunk):
    s = pii._FAST_SORT_SENTINEL
    monkeypatch.setattr(pii, "_FAST_SORT_MIN_ELEMENTS", 1)
    monkeypatch.setattr(pii, "_FAST_SORT_MAX_CHUNK_ELEMENTS", chunk)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    monkeypatch.setattr(pii, "_PREPARE_INDEXER_INDICES_KERNEL", lambda **kw: pytest.fail("must use fast sort"))

    # Rows: full, partial (-1 & out-of-window), zero-visible, sentinel boundary, negative pos.
    sel = torch.tensor([[7, 2, 5, 0], [4, 2, -1, 0], [0, 1, -1, 2], [s, s - 1, 0, -1], [0, 1, 2, 3]], dtype=torch.int32)
    pos = torch.tensor([19, 5, 0, 2 * s - 1, -1] if ratio == 2 else [9, 2, -2, s - 1, -1], dtype=pos_dtype)
    expected = [[0, 2, 5, 7], [0, 2, -1, -1], [-1, -1, -1, -1], [0, s - 1, -1, -1], [-1, -1, -1, -1]]
    out, lens = torch.full((5, 4), -9, dtype=torch.int32), torch.zeros((5, 1), dtype=torch.int32)

    res = pii.prepare_indexer_indices(sel, pos, ratio, indices_output=out, lengths_output=lens, max_model_len=ratio * s)
    assert res is out and out.tolist() == expected and lens.tolist() == [[4], [2], [0], [2], [0]]

    res_new = pii.prepare_indexer_indices(sel, pos, ratio, max_model_len=ratio * s)
    assert res_new.dtype == torch.int32 and res_new.is_contiguous() and res_new.tolist() == expected


@pytest.mark.parametrize(
    ("rows", "max_model_len", "capturing"),
    [
        (2, None, False),
        (2, 0, False),
        (1, 2 * pii._FAST_SORT_SENTINEL, False),
        (2, 2 * (pii._FAST_SORT_SENTINEL + 1), False),
        (2, 2 * pii._FAST_SORT_SENTINEL, True),
    ],
)
def test_prepare_indexer_indices_falls_back_to_triton(monkeypatch, rows, max_model_len, capturing):
    monkeypatch.setattr(pii, "_FAST_SORT_MIN_ELEMENTS", 8)
    monkeypatch.setattr(pii, "get_vectorcore_num", lambda: 1)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing, raising=False)
    triton_kernel = Mock()
    monkeypatch.setattr(pii, "_PREPARE_INDEXER_INDICES_KERNEL", triton_kernel)
    monkeypatch.setattr(pii, "_fast_prepare_indexer_indices", lambda *a, **k: pytest.fail("must use triton"))
    pii.prepare_indexer_indices(
        torch.zeros((rows, 4), dtype=torch.int32),
        torch.arange(rows, dtype=torch.int64),
        2,
        max_model_len=max_model_len,
    )
    triton_kernel.assert_called_once()

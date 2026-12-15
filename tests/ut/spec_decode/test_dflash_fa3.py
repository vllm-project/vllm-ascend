# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.attention.flash_attention_v3 import _mask_retired_dflash_pages


def test_swa_page_boundary_and_replay():
    tables = torch.arange(4 * 20, dtype=torch.int32).reshape(4, 20)
    original = tables.clone()
    pages = torch.arange(20).view(1, -1)
    dst = torch.empty_like(tables)
    offsets = torch.tensor([0, 1, 9, 12, 19])
    # At 2174 the last token of page zero is live. At 2175 it is retired.
    seq = torch.tensor([1, 2174 + 8, 2175 + 3, 2303 + 7])
    out = _mask_retired_dflash_pages(tables, seq, offsets, pages, dst, 128, 2048)
    expected = tables.clone()
    expected[2, 0] = tables[2, 15]
    expected[3, :2] = tables[3, 16]
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(tables, original)
    # Reusing the captured buffer with short sequences must clear stale aliases.
    replay = _mask_retired_dflash_pages(tables, offsets.diff(), offsets, pages, dst, 128, 2048)
    assert replay.data_ptr() == out.data_ptr()
    torch.testing.assert_close(replay, original)

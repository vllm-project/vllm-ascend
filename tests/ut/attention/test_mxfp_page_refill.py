# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch


def test_scale_page_refill_uses_async_copy_for_large_batches():
    from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages

    pages = object.__new__(MXFPScalePages)
    state = MagicMock()
    device = SimpleNamespace(type="npu")
    blocks = list(range(2050))
    with (
        patch("vllm.utils.torch_utils.async_tensor_h2d", return_value=torch.tensor(blocks)) as copy,
        patch("torch.arange", return_value=torch.tensor([0, 1])),
    ):
        pages.layouts = MagicMock()
        pages.layouts.items.return_value = [((device, 2), [state])]
        pages.refill(blocks)
    copy.assert_called_once_with(blocks, device=device, dtype=torch.long)
    torch.testing.assert_close(state.refill_pages.call_args.args[0], torch.arange(4100))


def test_mxfp_page_writers_keep_last_exact_alias():
    from vllm_ascend.attention.mxfp_v_scale import _last_page_writers

    pages = torch.zeros((4, 4), dtype=torch.uint8)
    views = [pages, pages[1:], pages.T, pages.view_as(pages), pages[:, :2]]
    states = [SimpleNamespace(value_scale_cache=view) for view in views]
    assert [id(state) for state in _last_page_writers(states)] == [id(state) for state in states[1:]]
    assert _last_page_writers([]) == []

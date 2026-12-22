# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import sfa_v2_prefill


@pytest.mark.parametrize("pages", [[], [[1]], [1.0]])
def test_prepare_rejects_invalid_page_table(pages):
    tensor = torch.tensor(pages, dtype=torch.float32 if pages == [1.0] else torch.int32)
    with pytest.raises(ValueError, match="CPU int32"):
        sfa_v2_prefill.SparsePrefillPlan.prepare(tensor, torch.device("cpu"))


@pytest.mark.parametrize(
    ("pages", "valid", "layout", "mode"),
    [
        ([2, 3], True, "TND", 3),
        ([3, 2], True, "TND", 0),
        ([3, 2], False, "PA_BSND", 3),
        ([2, 4], True, "PA_BSND", 3),
        ([2, 2], True, "PA_BSND", 3),
    ],
)
def test_dispatch_preserves_token_order(monkeypatch, pages, valid, layout, mode):
    native = Mock()
    monkeypatch.setattr(sfa_v2_prefill.torch_npu, "npu_sparse_flash_attention", native)
    table = torch.tensor(pages, dtype=torch.int32)
    plan = sfa_v2_prefill.SparsePrefillPlan.prepare(table, table.device, map_pages=True)
    table.zero_()
    query = torch.empty(64, 64, 512, dtype=torch.bfloat16)
    kv = torch.empty(5, 128, 1, 512, dtype=torch.bfloat16)
    indices = torch.tensor([127, 0, 128, 3], dtype=torch.int32).repeat(64, 1, 256)
    plan(query, kv, indices, torch.tensor([64]), torch.tensor([256]), None, 1.0, full_valid_topk=valid)

    (_, key, value, selected), kwargs = native.call_args
    assert key is value
    assert kwargs["layout_kv"] == layout
    assert kwargs["sparse_mode"] == mode
    if layout == "TND":
        assert kwargs["block_table"] is None
        assert key.data_ptr() == kv[2].data_ptr()
        assert key.shape == (256, 1, 512)
    else:
        assert key is kv
        assert kwargs["block_table"].tolist() == [pages]
    if mode == 0:
        expected = torch.tensor([255, 128, 0, 131], dtype=torch.int32).repeat(64, 1, 256)
        assert torch.equal(selected, expected)
    else:
        assert selected is indices

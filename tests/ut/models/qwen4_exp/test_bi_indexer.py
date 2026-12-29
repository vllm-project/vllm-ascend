# SPDX-License-Identifier: Apache-2.0
"""Request boundaries and new output storage in the BI indexer."""

import pytest
import torch

from tests.ut.models.qwen4_exp import test_lightning_indexer_v2 as native_tests
from vllm_ascend.ops.batch_invariant.lightning_indexer import select_prefill

selector = native_tests.selector


def test_bi_prefill_rebuilds_one_schedule_per_live_request(selector):
    module, bindings, packing, _ = selector
    inputs = native_tests._inputs()
    metadata = inputs["attn_metadata"]

    metadata.qsa_lightning_v2_metadata = torch.empty(1024, dtype=torch.int32)
    inputs["query"] = inputs["query"][:3]
    output = select_prefill([0, 2, 4, 6], module, **inputs)
    assert output is inputs["out"]
    assert (output[:3] == 7).all() and (output[3:] == 99).all()
    calls = bindings.lightning_indexer_v2.call_args_list
    assert len(calls) == bindings.lightning_indexer_v2_metadata.call_count == 2
    for i, (call, size) in enumerate(zip(calls, [2, 1], strict=True)):
        assert call.args[1] is inputs["compressed_key_cache"]
        assert call.kwargs["cu_seqlens_q"].tolist() == [0, size]
        assert call.kwargs["block_table"].tolist() == metadata.block_table[i : i + 1].tolist()
        assert call.kwargs["metadata"] is not metadata.qsa_lightning_v2_metadata
        assert call.kwargs["seqused_k"].tolist() == [int(metadata.seq_lens[i]) // 4]
        assert call.kwargs["cmp_residual_k"].tolist() == [int(metadata.seq_lens[i]) % 4]
    packing.pack_qsa_group_indices_npu.assert_called_once()
    assert packing.pack_qsa_group_indices_npu.call_args.args[3].tolist() == [0, 0, 1]


def test_new_output_never_inherits_prefilled_flag(selector, monkeypatch):
    module, _, _, _ = selector
    monkeypatch.setattr(module, "use_qsa_hotpath", lambda: False)
    inputs = native_tests._inputs()
    inputs.update(out=None, out_prefilled=True)
    allocate = torch.empty

    def marked(*args, **kwargs):
        output = allocate(*args, **kwargs)
        if output.shape == (6, 2051):
            output.fill_(12345)
        return output

    monkeypatch.setattr(torch, "empty", marked)
    actual = select_prefill([0, 2, 4, 6], module, **inputs)
    assert torch.all(actual[:, 515:] == -1)
    supplied = inputs["out"] = torch.full_like(actual, 17)
    assert select_prefill([0, 2, 4, 6], module, **inputs) is supplied
    assert torch.all(supplied[:, 515:] == 17)


@pytest.mark.parametrize("rows", [1, 63, 64, 65, 129])
def test_long_prefill_indexes_each_visible_prefix(selector, rows):
    module, bindings, packing, _ = selector
    inputs = native_tests._inputs()
    metadata = inputs["attn_metadata"]
    metadata.qsa_bi_prefill_max_len = 8192
    metadata.seq_lens = torch.tensor([8192, 4096], dtype=torch.int32)
    metadata.query_start_loc = torch.tensor([0, (rows + 1) // 2, rows], dtype=torch.int32)
    metadata.num_actual_tokens = rows
    metadata.token_to_req = (torch.arange(rows) >= (rows + 1) // 2).long()
    metadata.logical_positions = torch.arange(rows) + 5288 - metadata.token_to_req * 3000
    inputs["query"] = torch.empty(rows, 4, 128, dtype=torch.bfloat16)
    inputs["out"] = torch.empty(rows, 515, dtype=torch.int32)
    select_prefill(metadata.query_start_loc.tolist(), module, **inputs)
    calls = bindings.lightning_indexer_v2.call_args_list
    assert len(calls) == bindings.lightning_indexer_v2_metadata.call_count == (rows + 63) // 64
    for i, call in enumerate(calls):
        span = slice(i * 64, (i + 1) * 64)
        visible = metadata.logical_positions[span] + 1
        assert call.kwargs["cu_seqlens_q"].tolist() == list(range(len(visible) + 1))
        assert torch.equal(call.kwargs["block_table"], metadata.block_table[metadata.token_to_req[span]])
        assert torch.equal(call.kwargs["seqused_k"] * 4 + call.kwargs["cmp_residual_k"], visible)
    packing.pack_qsa_group_indices_npu.assert_called_once()


def test_long_prefill_padding_has_no_visible_keys(selector):
    module, bindings, _, _ = selector
    inputs = native_tests._inputs()
    metadata = inputs["attn_metadata"]
    metadata.qsa_bi_prefill_max_len = 8192
    metadata.seq_lens[:2] = torch.tensor([8192, 5292])
    metadata.logical_positions[:4] = torch.tensor([8190, 8191, 5290, 5291])
    metadata.token_to_req[4:] = -1

    output = select_prefill([0, 2, 4, 6], module, **inputs)

    kwargs = bindings.lightning_indexer_v2.call_args.kwargs
    assert kwargs["seqused_k"][-2:].tolist() == [0, 0]
    assert kwargs["cmp_residual_k"][-2:].tolist() == [0, 0]
    assert torch.equal(kwargs["block_table"][-2:], metadata.block_table[:1].expand(2, -1))
    assert torch.all(output[4:] == -1)

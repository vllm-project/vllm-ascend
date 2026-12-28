# SPDX-License-Identifier: Apache-2.0
"""Request boundaries and new output storage in the BI indexer."""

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

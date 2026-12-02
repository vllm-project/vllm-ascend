# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch


@pytest.mark.parametrize("case", ["negative_tail", "underflow", "empty"])
@pytest.mark.parametrize("head", [0, 63])
@pytest.mark.parametrize("query_rows", [6, 96])
def test_negative_tail_and_denominator_guard(monkeypatch, case, head, query_rows):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.catlass import mixed_quant_sparse_flash_mla_quant_mode2 as op

    latent = torch.ones(32, 128, 512)
    if case == "underflow":
        latent[..., 0] = -448
    else:
        latent[0, 0, 0] = -448
    latent = latent.to(torch.float8_e4m3fn)
    rope = torch.zeros(32, 128, 64, dtype=torch.bfloat16)
    scales = torch.ones(32, 128, 4)
    cache = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2).npu()
    query = torch.zeros(query_rows, 64, 576, dtype=torch.bfloat16)
    query[:, head, 0] = 2
    q = query.npu()
    table = torch.arange(32, dtype=torch.int32).unsqueeze(0).npu()
    ids = torch.arange(2048, dtype=torch.int32).reshape(1, 1, -1).expand(query_rows, 1, -1).contiguous()
    if case == "empty":
        ids.fill_(-1)
    ids = ids.npu()
    starts = torch.tensor([0, query_rows], dtype=torch.int32, device="npu")
    lengths = torch.tensor([4096], dtype=torch.int32, device="npu")
    guards = []
    empty = torch.empty

    def capture(*args, **kwargs):
        result = empty(*args, **kwargs)
        if result.ndim == 2 and result.shape[0] > query_rows and result.shape[1] == 16 and result.device == q.device:
            guards.append(result)
        return result

    monkeypatch.setattr(op.torch, "empty", capture)

    def attend():
        return op.run(
            q,
            2,
            ori_kv=cache,
            ori_sparse_indices=ids,
            ori_block_table=table,
            cu_seqlens_q=starts,
            seqused_ori_kv=lengths,
            softmax_scale=0.0625,
            ori_mask_mode=3,
            layout_q="TND",
            layout_kv="PA_BSND",
            query_offsets_cpu=(0, query_rows),
        )[0]

    output = attend()
    torch.npu.synchronize()
    flags = guards[-1].view(torch.int32).cpu()
    flags = flags[:query_rows] if query_rows == 6 else flags[-query_rows:]
    assert int(((flags[:, 0] | flags[:, 8]) != 0).sum()) == (query_rows if case == "underflow" else 0)
    values = latent.float().reshape(-1, 512)[:2048]
    keys = torch.cat([values, torch.zeros(2048, 64)], dim=1)
    reference = ((query[0].float() @ keys.T) * 0.0625).softmax(-1) @ values
    if case == "empty":
        reference.zero_()
    torch.testing.assert_close(output.cpu().float(), reference.expand(query_rows, -1, -1), rtol=0.008, atol=0.01)
    assert torch.isfinite(output).all()

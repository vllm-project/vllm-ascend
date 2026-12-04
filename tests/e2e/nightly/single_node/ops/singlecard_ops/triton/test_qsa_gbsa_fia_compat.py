# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_non128_gbsa_fallback_matches_selected_token_attention(dtype, monkeypatch):
    import torch_npu
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.models.qwen4_exp import gbsa

    def unexpected_gbsa(*args, **kwargs):
        pytest.fail("The compatibility path must bypass GBSA metadata")

    monkeypatch.setenv("VLLM_ASCEND_QSA_GBSA_NATIVE_HEAD_DIM", "128")
    monkeypatch.setattr(gbsa, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE))
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", unexpected_gbsa)
    torch.manual_seed(31)
    query = torch.randn(2, 4, 256, dtype=dtype)
    keys, values = torch.randn(4, 128, 2, 256, dtype=dtype), torch.randn(4, 128, 2, 256, dtype=dtype)
    table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    compact = torch.tensor([[0, -1, -1, -1]] * 2, dtype=torch.int32)
    lengths = torch.tensor([5, 129], dtype=torch.int32)
    expected = []
    for row, length in enumerate(lengths.tolist()):
        selected = torch.tensor([0, 1, 2, 3, length - 1])
        physical = table[row, selected // 128].long()
        k = keys[physical, selected % 128].float().repeat_interleave(2, 1)
        v = values[physical, selected % 128].float().repeat_interleave(2, 1)
        probabilities = (torch.einsum("hd,shd->hs", query[row].float(), k) / 256**0.5).softmax(-1)
        expected.append(torch.einsum("hs,shd->hd", probabilities, v))
    actual = gbsa.qsa_gbsa_attention(
        query.npu(),
        keys.npu(),
        values.npu(),
        compact.npu(),
        table.npu(),
        torch.tensor([0, 1], dtype=torch.int32, device="npu"),
        (lengths - 1).npu(),
        lengths.npu(),
        torch.empty_like(query, device="npu"),
    )
    torch_npu.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), torch.stack(expected).to(dtype), rtol=3e-2, atol=3e-2)

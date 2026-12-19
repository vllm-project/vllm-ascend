# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("seq_len", [16016, 16391])
@torch.inference_mode()
def test_cached_swa_read_reclears_poisoned_null_page(seq_len, graph_mode):
    device = torch.device("npu:0")
    torch.manual_seed(1)
    key = torch.randn(18, 2, 128, 256, dtype=torch.bfloat16, device=device)
    value = torch.randn_like(key)
    query = torch.randn(7, 16, 256, dtype=torch.bfloat16, device=device)
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).to(device)
    table = torch.zeros(1, (seq_len + 127) // 128, dtype=torch.int32, device=device)
    table[0, -17:] = torch.arange(1, 18, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        attn_state=AscendAttentionState.ChunkedPrefill,
        block_tables=table,
        seq_lens_list=[seq_len],
        actual_seq_lengths_q=[7],
    )
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.key_cache, impl.value_cache = key, value
    impl.kv_cache_dtype = torch.bfloat16
    impl.use_bnsd_kv_cache = True
    impl.sliding_window = 2048

    def read():
        keys, values, block_size, blocks, lengths = impl._get_fia_params(None, None, metadata)
        result, _ = torch_npu.npu_fused_infer_attention_score(
            query=query,
            key=keys,
            value=values,
            atten_mask=mask,
            block_table=blocks,
            input_layout="TND",
            block_size=block_size,
            actual_seq_lengths=[7],
            actual_seq_lengths_kv=lengths,
            num_key_value_heads=2,
            num_heads=16,
            scale=256**-0.5,
            sparse_mode=4,
            pre_tokens=2048,
            next_tokens=0,
        )
        return result

    key[0].zero_()
    value[0].zero_()
    expected = read().clone()
    valid_key, valid_value = key[1:].clone(), value[1:].clone()
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = read()
        torch.npu.synchronize()

    for _ in range(2):
        # Reproduce writes by another dummy/idle step between real reads.
        key[0].fill_(float("nan"))
        value[0].fill_(float("nan"))
        if graph_mode:
            graph.replay()
        else:
            actual = read()
        assert torch.count_nonzero(key[0]) == 0
        assert torch.count_nonzero(value[0]) == 0
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(key[1:], valid_key, rtol=0, atol=0)
        torch.testing.assert_close(value[1:], valid_value, rtol=0, atol=0)

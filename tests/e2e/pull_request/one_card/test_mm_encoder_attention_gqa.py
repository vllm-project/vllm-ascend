# SPDX-License-Identifier: Apache-2.0
"""Validate native GQA on the Ascend multimodal encoder attention path."""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config import CompilationConfig, VllmConfig
from vllm.config.vllm import get_cached_compilation_config

from vllm_ascend.ops.mm_encoder_attention import AscendMMEncoderAttention
from vllm_ascend.worker import encoder_acl_graph
from vllm_ascend.worker.encoder_acl_graph import (
    set_encoder_forward_context,
    set_encoder_graph_params,
    update_encoder_graph_params,
)

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend NPU")


@pytest.fixture(autouse=True)
def default_vllm_config():
    mock_vllm_config = MagicMock(spec=VllmConfig)
    mock_vllm_config.compilation_config = CompilationConfig()
    with patch("vllm.config.vllm.get_current_vllm_config", return_value=mock_vllm_config):
        get_cached_compilation_config.cache_clear()
        yield
    get_cached_compilation_config.cache_clear()


def _sdpa_reference(query, key, value, cu_seqlens, scale):
    bsz, q_len, num_heads, head_size = query.shape
    num_kv_heads = key.shape[2]
    flat_q = query.reshape(bsz * q_len, num_heads, head_size)
    flat_k = key.reshape(bsz * q_len, num_kv_heads, head_size)
    flat_v = value.reshape(bsz * q_len, num_kv_heads, head_size)
    output = torch.zeros_like(flat_q)
    q_start = 0
    for q_end in cu_seqlens.tolist()[1:]:
        segment = torch.nn.functional.scaled_dot_product_attention(
            flat_q[q_start:q_end].transpose(0, 1).unsqueeze(0),
            flat_k[q_start:q_end].transpose(0, 1).unsqueeze(0),
            flat_v[q_start:q_end].transpose(0, 1).unsqueeze(0),
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
            enable_gqa=num_heads > num_kv_heads,
        )
        output[q_start:q_end] = segment.squeeze(0).transpose(0, 1)
        q_start = q_end
    return output.reshape(bsz, q_len, num_heads, head_size)


def test_mm_encoder_attention_gqa_eager_and_aclgraph():
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size = 4, 2, 72
    bsz, q_len = 3, 4
    scale = head_size**-0.5
    cu_seqlens = torch.tensor([0, 3, 10, 12], dtype=torch.int32)
    layer = AscendMMEncoderAttention(
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        num_kv_heads=num_kv_heads,
    )

    query = torch.randn(bsz, q_len, num_heads, head_size, dtype=torch.bfloat16, device="npu")
    key = torch.randn(bsz, q_len, num_kv_heads, head_size, dtype=torch.bfloat16, device="npu")
    value = torch.randn_like(key)
    output = layer.forward_oot(query, key, value, cu_seqlens=cu_seqlens)
    torch.npu.synchronize()
    expected = _sdpa_reference(query.float().cpu(), key.float().cpu(), value.float().cpu(), cu_seqlens, scale)
    torch.testing.assert_close(output.float().cpu(), expected, rtol=2e-2, atol=2e-2)

    token_budget = bsz * q_len
    uniform_cu_seqlens = torch.arange(0, (bsz + 1) * q_len, step=q_len, dtype=torch.int32)
    set_encoder_graph_params([token_budget])
    try:
        query = torch.randn(bsz, q_len, num_heads, head_size, dtype=torch.bfloat16, device="npu")
        key = torch.randn(bsz, q_len, num_kv_heads, head_size, dtype=torch.bfloat16, device="npu")
        value = torch.randn_like(key)
        layer.forward_oot(query, key, value, cu_seqlens=uniform_cu_seqlens)
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with (
            set_encoder_forward_context(token_budget, True),
            torch.npu.graph(graph),
        ):
            output = layer.forward_oot(query, key, value, cu_seqlens=uniform_cu_seqlens)
        torch.npu.synchronize()

        new_query = torch.randn_like(query)
        new_key = torch.randn_like(key)
        new_value = torch.randn_like(value)
        query.copy_(new_query)
        key.copy_(new_key)
        value.copy_(new_value)
        update_stream = torch.npu.Stream()
        update_stream.wait_stream(torch.npu.current_stream())
        graph.replay()
        with set_encoder_forward_context(
            token_budget,
            False,
            cu_seqlens_cpu=uniform_cu_seqlens,
        ):
            update_encoder_graph_params(update_stream, token_budget)
        torch.npu.synchronize()
        expected = _sdpa_reference(
            new_query.float().cpu(),
            new_key.float().cpu(),
            new_value.float().cpu(),
            uniform_cu_seqlens,
            scale,
        )
        torch.testing.assert_close(output.float().cpu(), expected, rtol=2e-2, atol=2e-2)
    finally:
        encoder_acl_graph._encoder_graph_params = None
        encoder_acl_graph._reset_encoder_forward_context()

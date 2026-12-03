# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.ops.triton.linearnorm.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
    triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out,
    triton_split_qkv_rmsnorm_mrope_with_gate_out,
)


@pytest.mark.parametrize("tokens", [0, 1, 17, 2048, 4096])
@pytest.mark.parametrize(("q_heads", "kv_heads"), [(12, 1), (24, 2)])
@pytest.mark.parametrize("three_axes", [False, True])
def test_separate_projection_matches_packed_and_preserves_pcp_payload(tokens, q_heads, kv_heads, three_axes):
    torch.manual_seed(1047)
    device = torch.device("npu", torch.npu.current_device())
    main_width = 2 * q_heads * 256 + 2 * kv_heads * 256
    qkv = torch.randn((tokens, main_width), dtype=torch.bfloat16, device=device)
    indexer = torch.randn((tokens, 640), dtype=torch.bfloat16, device=device)
    packed = torch.cat((qkv, indexer), dim=1)  # Reference only; no cat in the production path.
    positions = torch.arange(tokens + 1, dtype=torch.int64, device=device)
    if three_axes:
        positions = torch.stack((positions, positions + 1, positions + 2))[:, :tokens]
    else:
        positions = positions[:tokens]
    kwargs = dict(
        q_weight=torch.randn(256, dtype=torch.bfloat16, device=device) * 0.1,
        k_weight=torch.randn(256, dtype=torch.bfloat16, device=device) * 0.1,
        index_q_weight=torch.randn(128, dtype=torch.bfloat16, device=device) * 0.1,
        cos_sin=torch.randn((8192, 64), dtype=torch.bfloat16, device=device),
        positions=positions,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_size=256,
        index_num_q_heads=4,
        index_head_size=128,
        eps=1e-6,
        index_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=64,
    )
    gate_reference = torch.empty((tokens, q_heads * 256), dtype=torch.bfloat16, device=device)
    gate_actual = torch.empty_like(gate_reference)
    reference = triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(packed, gate_output=gate_reference, **kwargs)
    actual = torch.ops.vllm.triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
        qkv, gate_output=gate_actual, index_projection=indexer, **kwargs
    )
    torch.npu.synchronize()
    for want, got in zip((*reference, gate_reference), (*actual, gate_actual)):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    # Also compare with the previously deployed, two-kernel preparation path.
    gate_old = torch.empty_like(gate_actual)
    old_q, old_k, old_v = triton_split_qkv_rmsnorm_mrope_with_gate_out(
        qkv,
        kwargs["q_weight"],
        kwargs["k_weight"],
        kwargs["cos_sin"],
        gate_old,
        q_heads,
        kv_heads,
        256,
        1e-6,
        [11, 11, 10],
        True,
        rope_dim=64,
        positions=positions,
        weight_offset=1.0,
    )
    old_index_q = triton_qsa_rmsnorm_mrope(
        indexer[:, :512].view(tokens, 4, 128),
        kwargs["index_q_weight"],
        kwargs["cos_sin"],
        1e-6,
        [11, 11, 10] if three_axes else [],
        64,
        positions=positions,
    )
    for want, got in zip(
        (old_q, old_k, old_v, old_index_q, gate_old),
        (actual[0], actual[1][:, 0], actual[1][:, 1], actual[2], gate_actual),
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert actual[-1].shape == (tokens, 67)
    # Simulate the rank-major payload plus the PCP restore permutation.
    restored = torch.arange(tokens - 1, -1, -1, device=device)
    raw = actual[-1].index_select(0, restored)
    key = raw[:, :64].contiguous().view(torch.bfloat16)
    torch.testing.assert_close(key, indexer[:, 512:].index_select(0, restored), rtol=0, atol=0)
    expected_positions = positions.T if three_axes else positions[:, None].expand(-1, 3)
    torch.testing.assert_close(raw[:, 64:], expected_positions.index_select(0, restored).int(), rtol=0, atol=0)


def test_separate_projection_graph_replays_changed_input_values():
    device = torch.device("npu", torch.npu.current_device())
    tokens = 17
    qkv = torch.randn((tokens, 13312), dtype=torch.bfloat16, device=device)
    indexer = torch.randn((tokens, 640), dtype=torch.bfloat16, device=device)
    gate = torch.empty((tokens, 6144), dtype=torch.bfloat16, device=device)
    kwargs = dict(
        q_weight=torch.zeros(256, dtype=torch.bfloat16, device=device),
        k_weight=torch.zeros(256, dtype=torch.bfloat16, device=device),
        index_q_weight=torch.zeros(128, dtype=torch.bfloat16, device=device),
        cos_sin=torch.randn((512, 64), dtype=torch.bfloat16, device=device),
        positions=torch.arange(tokens, dtype=torch.int64, device=device).repeat(3, 1),
        num_q_heads=24,
        num_kv_heads=2,
        head_size=256,
        index_num_q_heads=4,
        index_head_size=128,
        eps=1e-6,
        index_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=64,
    )

    def call():
        return torch.ops.vllm.triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
            qkv, index_projection=indexer, gate_output=gate, **kwargs
        )

    call()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = call()
    for _ in range(3):
        qkv.normal_()
        indexer.normal_()
        kwargs["positions"].add_(1)
        reference = call()
        reference_gate = gate.clone()
        graph.replay()
        torch.npu.synchronize()
        for want, got in zip(reference, actual):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        torch.testing.assert_close(gate, reference_gate, rtol=0, atol=0)

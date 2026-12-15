# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-device accuracy and graph probes for official Kimi owner-local QLI."""

import os

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.context_parallel.kimi_qli import (
    build_dcp_metadata,
    dcp_visible_lengths,
    select_dcp_candidates,
    select_local_prefix_candidates,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("provider", ["production", "a5_direct_v3"])
@torch.inference_mode()
def test_official_kimi_qli_ragged_prefix_graph(rank, provider):
    device_type = get_ascend_device_type()
    if device_type not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("requires a CANN 9.3 QLI platform")
    if provider == "a5_direct_v3" and device_type != AscendDeviceType.A5:
        pytest.skip("explicit mode 1 V3 probe requires Ascend 950")
    if provider == "a5_direct_v3" and os.environ.get("VLLM_ASCEND_TEST_A5_QLI_V3") != "1":
        pytest.skip("set VLLM_ASCEND_TEST_A5_QLI_V3=1 to probe FP8 V3")

    device = torch.device("npu", 0)
    is_a5 = device_type == AscendDeviceType.A5
    direct = device_type == AscendDeviceType.A3 or provider == "a5_direct_v3"
    mode = 1 if is_a5 else 2
    quant_dtype = torch.float8_e4m3fn if is_a5 else torch.int8
    scale_dtype = torch.float32 if is_a5 else torch.float16
    world, interleave, rows, dim, page_size, topk = 4, 8, 68, 128, 128, 32
    heads = 32 if is_a5 else 64
    pages_host = torch.tensor([[3, 0], [1, 4], [5, 2]], dtype=torch.int32)
    table = pages_host.to(device)
    # Keep the same physical-page layout for both providers. Metadata only
    # changes on replay, including zero-key ranks and inactive query rows.
    backing_k = torch.zeros(12, page_size, 1, dim).to(quant_dtype).to(device)
    backing_scale = torch.ones(12, page_size, 1, device=device, dtype=scale_dtype)
    key = backing_k[::2]
    key_scale = backing_scale[::2]
    value = ((torch.arange(6 * page_size) * 7) % 29 - 6).reshape(6, page_size).float()
    logical = torch.zeros(key.shape)
    logical[..., 0, 0] = value
    key.copy_(logical.to(quant_dtype).to(device))
    value = value.to(quant_dtype).float()
    query = torch.ones(rows, heads, dim).to(quant_dtype).to(device)
    weights = torch.ones(rows, heads, device=device, dtype=scale_dtype)
    q_scale = torch.ones_like(weights)
    q_bounds = torch.tensor([0, 4, 4, 67], dtype=torch.int32, device=device)
    global_lens = torch.tensor([365, 21, 97], dtype=torch.int32, device=device)

    def local_length(total):
        return total // (world * interleave) * interleave + (total % (world * interleave) - rank * interleave).clamp(
            0, interleave
        )

    def call():
        local = local_length(global_lens)
        visible = dcp_visible_lengths(rows, q_bounds, local, global_lens, world, rank, interleave)
        if direct:
            arguments = dict(
                quant_mode=mode, global_seq_lens=global_lens, cp_world=world, cp_rank=rank, cp_interleave=interleave
            )
            metadata = build_dcp_metadata(q_bounds, local, num_heads_q=heads, head_dim=dim, topk=topk, **arguments)
            return select_dcp_candidates(
                query,
                key,
                weights,
                q_scale,
                key_scale,
                table,
                q_bounds,
                local,
                metadata=metadata,
                visible_lengths=visible,
                topk=topk,
                **arguments,
            )
        return select_local_prefix_candidates(
            query, key, weights, q_scale, key_scale, table, q_bounds, visible, quant_mode=mode, topk=topk
        )

    def check(outputs, bounds, totals):
        indices, scores = (t.cpu() for t in outputs)
        assert indices.dtype == torch.int32
        assert scores.dtype == torch.bfloat16
        assert indices.shape == scores.shape == (rows, 1, topk)
        for row in range(rows):
            request = next((b for b in range(len(totals)) if bounds[b] <= row < bounds[b + 1]), None)
            expected = torch.empty(0)
            if request is not None:
                visible = int(local_length(torch.tensor(max(0, totals[request] - bounds[request + 1] + row + 1))))
                expected = (value[pages_host[request]].flatten()[:visible] * heads).clamp_min(0)
                if device_type == AscendDeviceType.A3:
                    # Native INT8 QLI dequantizes the QK accumulator by 1/1024.
                    expected = expected / 1024
            row_ids, row_scores = indices[row, 0], scores[row, 0]
            count = min(expected.numel(), topk)
            valid_ids = row_ids[:count].long()
            assert (row_ids[count:] == -1).all()
            assert torch.isneginf(row_scores[count:]).all()
            assert ((valid_ids >= 0) & (valid_ids < expected.numel())).all()
            assert valid_ids.unique().numel() == count
            if count:
                # Compare indices and scores as pairs. Boundary ties must keep
                # the same smaller-index winner as the local comparator.
                winners = expected.argsort(descending=True, stable=True)[:count]
                torch.testing.assert_close(valid_ids.sort().values, winners.sort().values, rtol=0, atol=0)
                torch.testing.assert_close(row_scores[:count].float(), expected[valid_ids].float(), rtol=0, atol=0)

    check(call(), q_bounds.cpu().tolist(), global_lens.cpu().tolist())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = call()
    for bounds, totals in (
        ([0, 4, 4, 67], [365, 21, 97]),
        ([0, 2, 2, 65], [0, 90, 68]),
        ([0, 4, 4, 67], [365, 21, 97]),
    ):
        q_bounds.copy_(torch.tensor(bounds, dtype=torch.int32))
        global_lens.copy_(torch.tensor(totals, dtype=torch.int32))
        captured[0].fill_(0)
        captured[1].fill_(0)
        graph.replay()
        torch.npu.synchronize()
        check(captured, bounds, totals)

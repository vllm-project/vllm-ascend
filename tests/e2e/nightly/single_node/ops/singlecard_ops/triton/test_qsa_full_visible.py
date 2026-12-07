# SPDX-License-Identifier: Apache-2.0
"""NPU contract and native LI/Union/GBSA comparisons; no speculative decode."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches
from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention
from vllm_ascend.models.qwen4_exp.gbsa_union import qsa_union_gbsa_attention
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu, qsa_full_visible_indices_npu


def _sets(indices):
    return [set(x for x in row[:512] if x >= 0) for row in indices.cpu().tolist()]


def _assert_bf16_close(actual, expected):
    error = (actual.float() - expected.float()).abs()
    assert torch.isfinite(error).all()
    assert (error <= 2**-6 + 2**-6 * expected.float().abs()).float().mean().item() >= 0.99
    assert error.max().item() <= 1


@pytest.mark.parametrize("budget", [512, 1024, 2048, 4096])
@torch.inference_mode()
def test_all_lengths_padding_and_stable_strided_output(budget):
    width = budget + 3
    groups_count = budget // 4
    compact_width = groups_count + 3
    positions = torch.cat((torch.arange(width), torch.tensor([-1, -2, 7, 7]))).to("npu", torch.int64)
    mapping = torch.cat((torch.zeros(width), torch.tensor([0, -1, -1, 99]))).to("npu", torch.int32)
    lengths = torch.tensor([width, 0], dtype=torch.int32, device="npu")[::2]
    rows = positions.numel()
    storage = torch.full((rows + 2, width + 7), 42, dtype=torch.int32, device="npu")
    out = storage[1:-1, 3 : 3 + width]
    pointer = out.data_ptr()
    actual = qsa_full_visible_indices_npu(positions, lengths, mapping, 4, budget, out)
    assert actual is out and actual.data_ptr() == pointer
    groups = torch.arange(groups_count, dtype=torch.int32, device="npu").repeat(rows, 1)
    packed = pack_qsa_group_indices_npu(groups, positions, lengths, mapping, 4, budget)
    torch.testing.assert_close(actual[:, :compact_width], packed, atol=0, rtol=0)
    assert torch.all(actual[:, compact_width:] == -1)
    assert torch.all(storage[0] == 42) and torch.all(storage[-1] == 42)
    assert torch.all(storage[1:-1, :3] == 42) and torch.all(storage[1:-1, 3 + width :] == 42)


@pytest.mark.parametrize(
    "visible,query_len",
    [(1, 1), (3, 3), (4, 4), (2047, 2047), (2048, 2048), (2049, 2049), (2051, 2051), (2051, 3), (2051, 1)],
)
@torch.inference_mode()
def test_native_selection_and_existing_consumers(visible, query_len):
    torch.manual_seed(20261207)
    device = "npu"
    positions = torch.arange(visible - query_len, visible, dtype=torch.int64, device=device)
    mapping = torch.zeros(query_len, dtype=torch.int32, device=device)
    lengths = torch.tensor([visible], dtype=torch.int32, device=device)
    starts_cpu = torch.tensor([0, query_len], dtype=torch.int32)
    starts = starts_cpu.to(device)
    compressed = torch.randn((1, 512, 1, 128), dtype=torch.bfloat16, device=device)
    index_query = torch.randn((query_len, 4, 128), dtype=torch.bfloat16, device=device)
    metadata = SimpleNamespace(
        num_actual_tokens=query_len,
        seq_lens=lengths,
        logical_positions=positions,
        token_to_req=mapping,
        query_start_loc=starts,
        block_table=torch.zeros((1, 1), dtype=torch.int32, device=device),
    )
    baseline = qsa_select_paged_tokens_lightning_v2(index_query, compressed, metadata, 2048, 4)
    candidate = qsa_full_visible_indices_npu(positions, lengths, mapping, 4, 2048)
    assert _sets(candidate) == _sets(baseline)
    torch.testing.assert_close(candidate[:, 512:], baseline[:, 512:], atol=0, rtol=0)
    # Both existing consumers receive the same cache and query. In particular,
    # Union's per-row masks must tolerate the deterministic ascending order.
    pages = math.ceil(visible / 128)
    table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    keys = torch.randn((pages, 128, 1, 256), dtype=torch.bfloat16, device=device)
    values = torch.randn_like(keys)
    query = torch.randn((query_len, 4, 256), dtype=torch.bfloat16, device=device)
    before = (compressed.clone(), keys.clone(), values.clone())
    plan = build_qsa_request_plan(starts_cpu, query_len, torch.tensor([True]))
    plan = prepare_qsa_union_batches(plan, positions.int() + 1, lengths, table)
    prepared = plan.prepared_union_batches[0]
    for consumer in ("union", "gbsa"):
        outputs = []
        for selected in (baseline, candidate):
            output = torch.empty_like(query)
            args = (query, keys, values, selected[:, :515], table, mapping, positions, lengths, output)
            if consumer == "union":
                result = qsa_union_gbsa_attention(*args, request_index=0, prepared=prepared)
            else:
                result = qsa_gbsa_attention(*args)
            outputs.append(result.clone())
        _assert_bf16_close(outputs[1], outputs[0])
    for original, current in zip(before, (compressed, keys, values)):
        torch.testing.assert_close(original, current, atol=0, rtol=0)

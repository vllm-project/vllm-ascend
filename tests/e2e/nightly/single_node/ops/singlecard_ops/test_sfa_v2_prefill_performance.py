# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Relative latency regression on an idle Ascend 950DT, including per-call index remapping."""

from statistics import median

import pytest
import torch
import torch_npu

from vllm_ascend.attention.sfa_v2_prefill import SparsePrefillPlan


def _latency_us(call):
    for _ in range(5):
        call()
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(10):
        call()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000 / 10


@pytest.mark.parametrize("permuted", [False, True], ids=["sequential", "permuted"])
@torch.inference_mode()
def test_sfa_v2_prefill_performance(permuted, record_property):
    if not torch.npu.is_available() or "950DT" not in torch.npu.get_device_name():
        pytest.skip("The latency threshold was calibrated on Ascend 950DT")

    rows, heads, length, topk = 96, 64, 131072, 1024
    rng = torch.Generator(device="cpu").manual_seed(89114)
    device = torch.device("npu", torch.npu.current_device())
    pages = torch.arange(2, 2 + length // 128, dtype=torch.int32, device="cpu")
    if permuted:
        pages = pages[torch.randperm(len(pages), generator=rng, device="cpu")]
    plan = SparsePrefillPlan.prepare(pages, device, map_pages=permuted)
    query = torch.randn(rows, heads, 512, dtype=torch.bfloat16, device=device)
    kv = torch.randn(len(pages) + 4, 128, 1, 512, dtype=torch.bfloat16, device=device)
    ids = (
        torch.stack(
            [torch.randperm(length - rows, dtype=torch.int32, generator=rng, device="cpu")[:topk] for _ in range(rows)]
        )
        .unsqueeze(1)
        .to(device)
    )
    sinks = torch.zeros(heads, dtype=torch.float32, device=device)
    qlen, klen = (torch.tensor([n], dtype=torch.int32, device=device) for n in (rows, length))

    def baseline():
        return torch_npu.npu_sparse_flash_attention(
            query,
            kv,
            kv,
            ids,
            scale_value=512**-0.5,
            block_table=plan.table,
            actual_seq_lengths_query=qlen,
            actual_seq_lengths_kv=klen,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_block_size=1,
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
            sinks=sinks,
        )

    def candidate():
        return plan(query, kv, ids, qlen, klen, sinks, 512**-0.5, full_valid_topk=True)

    for expected, actual in zip(baseline(), candidate(), strict=True):
        assert torch.equal(expected, actual)

    samples = {baseline: [], candidate: []}
    for pair in [(baseline, candidate), (candidate, baseline)] * 3:
        for call in pair:
            samples[call].append(_latency_us(call))
    native_us, optimized_us = (median(samples[call]) for call in (baseline, candidate))
    record_property("native_us", native_us)
    record_property("optimized_us", optimized_us)
    print(f"permuted={permuted} native={native_us:.3f} us optimized={optimized_us:.3f} us")
    # Same-card measurements historically saved over 20% on these two shapes.
    assert optimized_us <= 0.90 * native_us, f"Expected >=10% reduction: {native_us=:.3f}, {optimized_us=:.3f}"

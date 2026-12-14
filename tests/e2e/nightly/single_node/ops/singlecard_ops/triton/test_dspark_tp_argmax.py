# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode.dspark_tp_argmax import (
    _local_maxima,
    dspark_tp_argmax,
    mask_stop_tokens_,
    verify_greedy_target,
)
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_dspark_tp_argmax(dtype):
    x = torch.randn(30, 200064, dtype=dtype)
    x[0, 50015] = x[0, 150048] = float("inf")
    x[1] = float("nan")
    x[2] = -float("inf")
    x[3, 0] = float("nan")
    x[3, -1] = float("inf")
    expected = x.masked_fill(x.isnan(), -float("inf")).argmax(1)
    first, *others = x.npu().chunk(4, dim=1)
    peers = [_local_maxima(shard) for shard in others]
    group = SimpleNamespace(world_size=4, all_gather=lambda part, dim: torch.cat([part, *peers], dim))
    assert torch.equal(dspark_tp_argmax(first, group).cpu(), expected)


@pytest.mark.parametrize("synthetic", [False, True])
def test_dspark_verify_greedy_target(synthetic):
    # A masked stop, a rejected placeholder and a full acceptance including the bonus.
    steps, vocab = 3, 32768
    ids = torch.arange(12, dtype=torch.int32, device="npu") + 10
    logits = torch.zeros(12, vocab, dtype=torch.bfloat16, device="npu")
    logits.scatter_(1, ids.long()[:, None], 1.0)
    pos = torch.arange(12, device="npu", dtype=torch.int64) + 8
    mapping = torch.tensor([2, 0, 1], device="npu", dtype=torch.int32)
    expanded = mapping.repeat_interleave(steps + 1)
    cu = torch.arange(0, 13, 4, dtype=torch.int32, device="npu")
    local_pos = torch.arange(4, dtype=torch.int32, device="npu").repeat(3)
    seeds = torch.tensor([82, 24, 135], device="npu", dtype=torch.int64)
    draft = ids.roll(1)
    draft[5] = -1
    rates = torch.tensor([1.0, 0.6724347, 1.0], device="npu") if synthetic else None
    minimum = torch.tensor([0, 0, 10], device="npu", dtype=torch.int32)
    counts = torch.ones_like(minimum)
    stops = torch.tensor([[0], [1], [10]], device="npu", dtype=torch.int32)
    local = logits[:, : vocab // 4].contiguous()
    mask_stop_tokens_(local, expanded, pos, minimum, counts, stops, 0)
    peers = [_local_maxima(x) for x in logits.chunk(4, 1)[1:]]
    group = SimpleNamespace(world_size=4, all_gather=lambda part, dim: torch.cat([part, *peers], dim))
    chosen = dspark_tp_argmax(local, group)
    logits[0, 10] = -float("inf")
    expected, n = rejection_sample(
        logits.float(),
        None,
        draft,
        cu,
        pos,
        mapping,
        expanded,
        local_pos,
        torch.zeros(3, device="npu"),
        seeds,
        steps,
        rates,
        use_entropy_verify=False,
    )
    actual, m = verify_greedy_target(chosen, draft, cu, mapping, pos, seeds, rates, steps)
    torch.testing.assert_close(n, m)
    mask = torch.arange(steps + 1)[None, :] < n.cpu()[:, None]
    torch.testing.assert_close(actual.cpu()[mask], expected.cpu()[mask])

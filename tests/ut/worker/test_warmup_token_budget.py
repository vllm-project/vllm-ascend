# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Contracts for the V2 warmup memory budget.

Regression: the warmup batch used to be scaled from the rank-local free memory.
Two ranks freely differ by a few tens of MB, which was enough to pick different
``max_num_tokens`` values (observed on A2: 147 vs 151 for the same 1024 budget).
Upstream ``warmup_kernels`` derives the synthetic request count from that value,
so the ranks ran 29 vs 30 requests and the collectives inside the warmup never
completed (device idle, then ``507034`` after the sync timeout). The budget must
therefore be reduced across ranks before it is used.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed

from vllm_ascend.worker.worker import _min_free_bytes_across_ranks, _warmup_token_budget

HEADROOM = 16 << 30


def _fake_dist(monkeypatch, *, world_size: int, min_free_bytes: int | None = None) -> Mock:
    """Install a fake world group whose CPU all-reduce yields ``min_free_bytes``."""
    cpu_group = Mock(name="cpu_group")
    all_reduce = Mock()

    def _all_reduce(tensor, op=None, group=None):
        assert op == torch.distributed.ReduceOp.MIN
        assert tensor.dtype == torch.int64
        assert tensor.device.type == "cpu"
        assert group is cpu_group
        if min_free_bytes is not None:
            tensor.fill_(min_free_bytes)

    all_reduce.side_effect = _all_reduce
    world = SimpleNamespace(world_size=world_size, cpu_group=cpu_group)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr("vllm_ascend.worker.worker.get_world_group", lambda: world)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return all_reduce


@pytest.mark.parametrize(
    "free_bytes,max_tokens,max_seqs,tokens_per_req,expected_tokens",
    [
        (HEADROOM, 8192, 256, 5, 8192),
        (HEADROOM - 1, 8192, 256, 5, 255 * 5),
        (8 << 30, 8192, 256, 5, 128 * 5),
        ((8 << 30) - 1, 8192, 256, 5, 127 * 5),
        (5704 << 20, 8192, 256, 5, 89 * 5),  # scaling 8192 to 2852 tokens still admitted all 256 prompts
        (2_483_011_584, 1024, 256, 5, 29 * 5),  # token-limited MTP3 run from #25902
        (4 << 30, 8192, 192, 5, 48 * 5),
        (4 << 30, 1024, 256, 5, 51 * 5),  # token limited
        (2 << 30, 8192, 65, 2, 8 * 2),  # odd batch, no speculation
        (0, 8192, 256, 5, 0),  # no free memory
        (HEADROOM, 4, 1, 5, 0),  # even the full budget cannot fit a prompt
        (4 << 30, 8192, 3, 2, 2),  # a non-speculative batch may shrink to one
    ],
)
def test_warmup_token_budget(free_bytes, max_tokens, max_seqs, tokens_per_req, expected_tokens):
    assert _warmup_token_budget(free_bytes, HEADROOM, max_tokens, max_seqs, tokens_per_req) == expected_tokens


def test_min_free_bytes_without_distributed():
    def _raise():
        raise AssertionError("distributed must not be queried when it is unavailable")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.distributed, "is_available", lambda: False)
        mp.setattr(torch.distributed, "is_initialized", _raise)
        assert _min_free_bytes_across_ranks(1234) == 1234

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.distributed, "is_available", lambda: True)
        mp.setattr(torch.distributed, "is_initialized", lambda: False)
        assert _min_free_bytes_across_ranks(1234) == 1234


def test_min_free_bytes_single_rank_skips_the_collective(monkeypatch):
    all_reduce = _fake_dist(monkeypatch, world_size=1)
    assert _min_free_bytes_across_ranks(1234) == 1234
    all_reduce.assert_not_called()


def test_min_free_bytes_reduces_across_ranks(monkeypatch):
    all_reduce = _fake_dist(monkeypatch, world_size=4, min_free_bytes=2_483_011_584)
    assert _min_free_bytes_across_ranks(2_538_110_976) == 2_483_011_584
    all_reduce.assert_called_once()


def test_all_ranks_derive_the_same_budget(monkeypatch):
    """All ranks must use the same request count even when local rounding differs."""
    readings = [(8 << 30) - 1, 8 << 30, 9 << 30, 16 << 30]
    _fake_dist(monkeypatch, world_size=len(readings), min_free_bytes=min(readings))

    budgets = {_warmup_token_budget(_min_free_bytes_across_ranks(read), HEADROOM, 8192, 256, 5) for read in readings}
    assert budgets == {127 * 5}

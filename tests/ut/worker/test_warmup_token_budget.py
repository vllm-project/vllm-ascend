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


def test_budget_is_unchanged_when_headroom_is_available():
    assert _warmup_token_budget(HEADROOM, HEADROOM, 1024) == 1024
    assert _warmup_token_budget(HEADROOM * 2, HEADROOM, 1024) == 1024


def test_budget_scales_with_free_memory():
    # The value measured on the hung run: 2.31 GiB free out of a 16 GiB budget.
    assert _warmup_token_budget(2_483_011_584, HEADROOM, 1024) == 147
    assert _warmup_token_budget(2_538_110_976, HEADROOM, 1024) == 151


def test_budget_never_drops_to_zero():
    assert _warmup_token_budget(0, HEADROOM, 1024) == 1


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
    """Two ranks with the free-memory values from the bug report agree after reduction."""
    readings = [2_483_011_584, 2_538_110_976, 2_537_418_752, 2_537_795_584]
    _fake_dist(monkeypatch, world_size=len(readings), min_free_bytes=min(readings))

    budgets = {_warmup_token_budget(_min_free_bytes_across_ranks(read), HEADROOM, 1024) for read in readings}
    assert budgets == {147}


@pytest.mark.parametrize("local, size, calls", [(True, 4, 1), (False, 4, 0), (True, 1, 0)])
def test_local_dflash_profile_sync(monkeypatch, local, size, calls):
    from vllm_ascend.worker import worker

    world = Mock(world_size=size)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(worker, "get_world_group", lambda: world)
    transfer = SimpleNamespace(
        is_kv_consumer=True, is_kv_producer=False, get_from_extra_config={"local_decode_benchmark": local}.get
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash"),
        cache_config=SimpleNamespace(cache_dtype="mxfp8"),
        kv_transfer_config=transfer,
    )
    worker._sync_local_decode_profile(config)
    assert world.barrier.call_count == calls
    config.speculative_config.method = "mtp"
    worker._sync_local_decode_profile(config)
    assert world.barrier.call_count == calls

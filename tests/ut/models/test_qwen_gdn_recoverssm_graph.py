# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for synchronous Qwen GDN group merge and graph capture."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import recoverssm_gdn as ctx_mod
from vllm_ascend.models.qwen_gdn_recoverssm_graph import (
    GDNCommitExecutor,
    GDNCommitJob,
    commit_bucket,
    commit_buckets,
)


def _make_context(monkeypatch, pages=4, hk=2, hv=4, window=4, bind_commit=None):
    monkeypatch.setattr(ctx_mod, "is_conv_state_dim_first", lambda: True)
    channels = (2 * hk + hv) * 128
    layer = SimpleNamespace(
        kv_cache=[
            torch.empty(pages, channels, window + 2, dtype=torch.bfloat16),
            torch.empty(pages, hv, 128, 128, dtype=torch.float32),
            torch.empty(pages, hv, window, 257, dtype=torch.float32),
        ],
        num_k_heads=hk,
        tp_size=1,
    )
    return ctx_mod.GDNRecoverSSMCommitContext.create(
        [layer], spec_query_len=window, max_num_reqs=4, bind_commit=bind_commit
    )


def test_commit_buckets_cover_capacity():
    assert commit_bucket(1, 5) == 1
    assert commit_bucket(3, 5) == 4
    assert commit_bucket(5, 5) == 5
    assert commit_buckets(5) == (5, 4, 2, 1)


@pytest.mark.parametrize("merge_groups", [False, True])
def test_executor_merges_compatible_groups_only_when_inputs_match(monkeypatch, merge_groups):
    calls = []
    binder = Mock(side_effect=lambda ctx: lambda *args: calls.append((len(ctx.layer_caches), args[:3])))
    ctx_a = _make_context(monkeypatch, bind_commit=binder)
    ctx_b = _make_context(monkeypatch, bind_commit=binder)

    indices = torch.tensor([1, 2], dtype=torch.int32)
    offsets = torch.tensor([0, 4, 8], dtype=torch.int32)
    accepted = torch.tensor([2, 3], dtype=torch.int32)
    jobs = (
        GDNCommitJob(ctx_a, indices, offsets, None, None, None, None),
        GDNCommitJob(ctx_b, indices, offsets, None, None, None, None),
    )

    executor = GDNCommitExecutor(capacity=4, capture_commit=False, merge_groups=merge_groups)
    executor.submit(jobs, accepted)
    if merge_groups:
        assert [c[0] for c in calls] == [2]
    else:
        assert [c[0] for c in calls] == [1, 1]

    # Distinct page tables must never be merged even when merge_groups=True.
    calls.clear()
    other_indices = torch.tensor([2, 1], dtype=torch.int32)
    separate = (
        GDNCommitJob(ctx_a, indices, offsets, None, None, None, None),
        GDNCommitJob(ctx_b, other_indices, offsets, None, None, None, None),
    )
    executor.submit(separate, accepted)
    assert [c[0] for c in calls] == [1, 1]

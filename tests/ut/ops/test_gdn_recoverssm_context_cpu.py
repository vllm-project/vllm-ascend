# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise real cache binding and validation on CPU; replace only kernel launches."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import recoverssm_gdn as context_module


@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("channel_first", [False, True])
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_context_owns_pool_views_and_backend_is_bound_once(monkeypatch, ratio, dtype, channel_first, backend):
    monkeypatch.setattr(context_module, "is_conv_state_dim_first", lambda: channel_first)
    pages, hk, hv, window, channels = 5, 2, 2 * ratio, 4, (4 + 2 * ratio) * 128
    caches = []
    for gap in (128, 256):
        # Same inner shapes, different physical page pitches.
        state = torch.empty(pages, hv * 16384 + gap, dtype=dtype)[:, : hv * 16384].view(pages, hv, 128, 128)
        replay = torch.empty(pages, hv * window * 257 + gap)[:, : hv * window * 257].view(pages, hv, window, 257)
        conv = torch.empty(pages, channels, 6, dtype=torch.bfloat16)
        caches.append(
            NS(kv_cache=[conv if channel_first else conv.transpose(-1, -2), state, replay], num_k_heads=hk, tp_size=1)
        )
    launches = Mock()
    for name in ("prepare_commit_plan", "compact_conv_state", "gdn_recoverssm_commit"):
        monkeypatch.setattr(context_module, name, getattr(launches, name))
    binder = Mock(return_value=launches.tilelang)
    ctx = context_module.GDNRecoverSSMCommitContext.create(
        caches,
        spec_query_len=window,
        max_num_reqs=3,
        bind_commit=binder if backend == "tilelang" else None,
    )
    assert ctx.layer_caches[0].checkpoint is caches[0].kv_cache[1]
    assert ctx.layer_caches[1].checkpoint is caches[1].kv_cache[1]
    assert ctx.layer_caches[0].checkpoint.stride(0) != ctx.layer_caches[1].checkpoint.stride(0)
    assert ctx.commit_plan.capacity == 3
    accepted = torch.tensor([0, 2, 4], dtype=torch.int32)
    pages = torch.tensor([0, 2, 1], dtype=torch.int32)
    offsets = torch.tensor([0, 0, 2, 6], dtype=torch.int32)
    for _ in range(2):
        ctx.commit(accepted, pages, offsets)
    if backend == "tilelang":
        binder.assert_called_once_with(ctx)
        assert [c[0] for c in launches.mock_calls] == ["tilelang", "tilelang"]
        assert launches.tilelang.call_args.args[:3] == (accepted, pages, offsets)
    else:
        binder.assert_not_called()
        assert [c[0] for c in launches.mock_calls] == [
            "prepare_commit_plan",
            "compact_conv_state",
            "gdn_recoverssm_commit",
        ] * 2

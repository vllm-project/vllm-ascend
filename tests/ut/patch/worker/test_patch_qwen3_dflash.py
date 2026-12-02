# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.patch.worker.patch_qwen3_dflash import precompute_and_store_context_kv


def _make_model(windows):
    num_layers = len(windows)
    caches = [torch.full((64, 2, 1, 2), torch.nan) for _ in windows]
    layers = []
    attn_layers = []

    def rotate(positions, keys, _):
        return keys + positions.unsqueeze(1).to(keys.dtype), None

    for layer_idx, window in enumerate(windows):

        def write(attn, keys, values, cache, slots):
            valid = slots != PAD_SLOT_ID
            cache[slots[valid]] = torch.stack((keys[valid], values[valid]), dim=1)

        attn = SimpleNamespace(kv_cache=caches[layer_idx], impl=SimpleNamespace(do_kv_cache_update=write))
        attn_layers.append(attn)
        layers.append(
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    sliding_window=window,
                    k_norm=nn.Identity(),
                    rotary_emb=rotate,
                    v_scale=None,
                )
            )
        )

    model = SimpleNamespace(
        _num_attn_layers=num_layers,
        _kv_size=2,
        _head_dim=2,
        _num_kv_heads=1,
        layers=layers,
        _attn_layers=attn_layers,
    )
    projected_states = []

    def project(states, num_ctx, num_layers, num_kv_heads, head_dim):
        projected_states.append(states.clone())
        keys = states[:, :2].view(1, num_ctx, num_kv_heads, head_dim).repeat(num_layers, 1, 1, 1)
        return keys, keys + 100

    model._project_context_kv = project
    return model, caches, projected_states


def _run(model, states, positions, slots):
    precompute_and_store_context_kv(model, states, positions, slots)


@pytest.mark.parametrize(
    ("slots", "resident_rows"),
    [
        (
            torch.tensor([10, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID, 12, 13]),
            torch.tensor([0, 4, 5]),
        ),
        (
            [
                torch.tensor([10, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID, 12, 13]),
                torch.tensor([20, 21, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID, 23]),
            ],
            torch.tensor([0, 1, 4, 5]),
        ),
    ],
    ids=["shared-slots", "per-layer-slots"],
)
def test_evicted_context_compaction_preserves_resident_cache_values(slots, resident_rows):
    states = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    positions = torch.arange(6) + 20

    baseline, baseline_caches, _ = _make_model([None, None])
    compacted, compacted_caches, projected_states = _make_model([2, 3])
    _run(baseline, states, positions, slots)
    _run(compacted, states, positions, slots)

    torch.testing.assert_close(projected_states[0], states[resident_rows])
    for baseline_cache, compacted_cache in zip(baseline_caches, compacted_caches, strict=True):
        torch.testing.assert_close(compacted_cache, baseline_cache, equal_nan=True)


def test_fully_evicted_context_skips_all_projection_rows():
    states = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    slots = torch.full((6,), PAD_SLOT_ID)
    model, caches, projected_states = _make_model([2, 2])

    _run(model, states, torch.arange(6), slots)

    assert not projected_states
    for cache in caches:
        assert torch.isnan(cache).all()


@pytest.mark.parametrize(
    ("windows", "num_ctx", "slots", "capturing"),
    [
        ([2, 2], 2, torch.tensor([4, 5]), False),
        ([2, None], 4, torch.tensor([4, 5, 6, 7]), False),
        ([2, 2], 4, None, False),
        ([2, 2], 4, [torch.tensor([4, 5, 6, 7]), None], False),
        ([2, 2], 4, torch.tensor([4, 5, 6, 7]), True),
    ],
    ids=["short-context", "mixed-attention", "dummy-run", "missing-group-slots", "graph-capture"],
)
def test_context_compaction_bypasses_unsupported_paths(monkeypatch, windows, num_ctx, slots, capturing):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing)
    states = torch.arange(num_ctx * 3, dtype=torch.float32).reshape(num_ctx, 3)
    model, _, projected_states = _make_model(windows)

    _run(model, states, torch.arange(num_ctx), slots)

    torch.testing.assert_close(projected_states[0], states)

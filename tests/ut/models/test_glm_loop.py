# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.glm_loop.ops import merge_banks, run_loop, window_indices


@pytest.mark.parametrize("capture", [False, True])
def test_loop_boundaries(capture):
    mapping = (*range(54), *range(26, 78))
    layout = SimpleNamespace(
        effective_to_physical=mapping,
        region_boundaries=(26, 54, 82),
        cycle_starts=(26, 54),
        first_coda_slot=82,
        effective_layers=106,
    )
    calls = []

    def layer(index, second=False):
        def step(positions, x, residual):
            calls.append((index, second))
            if residual is None:
                residual = x
            else:
                residual.add_(x)
            return torch.full_like(x, 2 if second else 1), residual

        return step

    layers = [layer(i) for i in range(78)]
    replay = {i: layer(i - 28, True) for i in range(54, 82)}
    aux = (82, 88, 94, 100, 106) if capture else ()
    stream, states = run_loop(
        layout,
        layers,
        replay,
        (0.5, 0.25),
        lambda gate, x: gate,
        None,
        torch.zeros(1),
        aux,
    )
    assert calls == [(p, 54 <= i < 82) for i, p in enumerate(mapping)]
    # 26 + 28*0.5 + 56*0.25 = 54 at coda entry.
    assert [s.item() for s in states] == ([54, 60, 66, 72, 78] if capture else [])
    assert stream.item() == 78


def test_packed_window():
    actual = window_indices(torch.tensor([2, 3]), torch.tensor([2, 7]), 4, 3)
    expected = torch.tensor([[[0, -1, -1]], [[1, 0, -1]], [[6, 5, 4]], [[-1, -1, -1]]], dtype=torch.int32)
    torch.testing.assert_close(actual, expected)


def test_merge_banks_matches_joint_softmax():
    generator = torch.Generator().manual_seed(7)
    logits = torch.randn(3, 2, 8, generator=generator) + 1000
    values = torch.randn(3, 2, 8, 4, generator=generator)

    def bank(part):
        scores = logits[:, :, part]
        peak = scores.amax(-1)
        total = (scores - peak.unsqueeze(-1)).exp().sum(-1)
        out = (scores.softmax(-1).unsqueeze(-1) * values[:, :, part]).sum(-2)
        return out, peak.unsqueeze(0), total.unsqueeze(0)

    a, b = bank(slice(3)), bank(slice(3, None))
    torch.testing.assert_close(merge_banks(a, b), bank(slice(None))[0])
    empty = (torch.full_like(a[0], torch.nan), a[1], torch.zeros_like(a[2]))
    torch.testing.assert_close(merge_banks(empty, b), b[0])
    torch.testing.assert_close(merge_banks(empty, empty), torch.zeros_like(a[0]))

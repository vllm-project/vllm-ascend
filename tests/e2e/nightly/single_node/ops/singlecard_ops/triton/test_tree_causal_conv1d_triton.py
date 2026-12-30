# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree import tree_conv


@pytest.mark.parametrize("width", [2, 3, 4, 5])
@pytest.mark.parametrize("dim_first", [False, True], ids=["column-first", "dim-first"])
def test_tree_conv_matches_causal_window(width, dim_first, monkeypatch):
    monkeypatch.setattr(tree_conv, "is_conv_state_dim_first", lambda: dim_first)
    device = "npu"
    conv_dim = 128
    history = torch.tensor([2.0, 3.0, 5.0, 7.0], dtype=torch.float32)[-(width - 1) :]
    activations = torch.tensor([11.0, 13.0], dtype=history.dtype)
    # Distinct last two weights catch tap 4 reusing tap 3 when width is 5.
    tap_weights = torch.tensor([1.0, -1.0, 4.0, 2.0, 3.0], dtype=history.dtype)[-width:]
    x = activations.to(device).unsqueeze(1).repeat(1, conv_dim)
    weight = tap_weights.to(device).repeat(conv_dim, 1)

    # Two nodes on one branch. The second node's window includes the first node.
    nodes = activations.numel()
    conv_state = torch.zeros((1, width - 1 + nodes, conv_dim), dtype=x.dtype, device=device)
    conv_state[0, : width - 1, :] = history.to(device).unsqueeze(1)
    if dim_first:
        conv_state = conv_state.transpose(1, 2).contiguous()

    # Negative taps address anchored history columns, positive taps packed
    # activations; each node's window is the last `width` of its signal.
    window_rows = (torch.arange(nodes).unsqueeze(1) + torch.arange(width) - (width - 1)).int().to(device)
    out = tree_conv.tree_causal_conv1d_triton(
        x,
        weight,
        conv_state,
        cache_indices=torch.zeros((1, nodes), dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, nodes], dtype=torch.int32, device=device),
        window_rows=window_rows,
        prefix_src=torch.arange(width - 1, dtype=torch.int32, device=device).unsqueeze(0),
        bias=None,
        activation=False,
    )

    signal = torch.cat((history, activations))
    expected = (signal.unfold(0, width, 1) * tap_weights).sum(dim=1)
    torch.testing.assert_close(out.cpu(), expected.unsqueeze(1).expand_as(x), rtol=0, atol=0)

    state_columns = conv_state.transpose(1, 2) if dim_first else conv_state
    torch.testing.assert_close(state_columns[0, width - 2 : width - 2 + nodes], x, rtol=0, atol=0)


@pytest.mark.parametrize("width", [2, 3, 4, 5])
@pytest.mark.parametrize("dim_first", [False, True])
def test_tree_conv_root_only_continues_accepted_branch(width, dim_first, monkeypatch):
    """Two consecutive root-only steps advance the committed history."""
    monkeypatch.setattr(tree_conv, "is_conv_state_dim_first", lambda: dim_first)
    channels = 128
    history = torch.tensor([2.0, 3.0, 5.0, 7.0])[-(width - 1) :]
    taps = torch.arange(1, width + 1, dtype=torch.float32)
    # The sentinel column between the history values must never be read.
    columns = torch.cat((history[:1], torch.tensor([99.0]), history[1:], torch.zeros(1)))
    state = columns[:, None].repeat(1, channels).unsqueeze(0).npu()
    if dim_first:
        state = state.transpose(1, 2).contiguous()
    saved = state.transpose(1, 2) if dim_first else state
    prefix = ([0] + list(range(2, width)))[-(width - 1) :]
    # Committed taps name anchored columns; the final tap reads the root row.
    window = torch.tensor(list(range(-(width - 1), 0)) + [0], dtype=torch.int32)[None, :].npu()
    signal = list(history)
    for root in (11.0, 13.0):
        out = tree_conv.tree_causal_conv1d_triton(
            torch.full((1, channels), root, device="npu"),
            taps.repeat(channels, 1).npu(),
            state,
            cache_indices=torch.zeros((1, 3), dtype=torch.int32, device="npu"),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
            window_rows=window,
            prefix_src=torch.tensor([prefix], dtype=torch.int32, device="npu"),
            bias=None,
            activation=False,
        )
        signal.append(root)
        expected = torch.tensor(signal[-width:]) @ taps
        torch.testing.assert_close(out.cpu(), expected.expand(1, channels), rtol=0, atol=0)
        # The page keeps the newest width-1 columns of the signal.
        torch.testing.assert_close(
            saved[0, : width - 1, 0].cpu(),
            torch.tensor(signal[-(width - 1) :]),
            rtol=0,
            atol=0,
        )
        # The next root-only step resumes from the columns just committed.
        prefix = list(range(width - 1))


@pytest.mark.parametrize("budget", [1, 3, 16, 32, 128])
@pytest.mark.parametrize("dim_first", [False, True])
def test_tree_conv_follows_each_nodes_ancestors(budget, dim_first, monkeypatch):
    monkeypatch.setattr(tree_conv, "is_conv_state_dim_first", lambda: dim_first)
    width, conv_dim = 5, 128
    slots = budget + 1
    # Nodes 1 and 2 are siblings. Node 3 descends from node 1, skipping node 2.
    paths = [[0], [0, 1], [0, 2], [0, 1, 3]]
    paths.extend([0, 2, node] for node in range(4, slots))
    paths = paths[:slots]

    def window_from_path(path):
        # The window is the last `width` values of history plus this path's
        # activations: older taps stay committed, newer ones name nodes.
        start = len(path) - 1
        row = []
        for tap in range(width):
            index = start + tap
            row.append(index - (width - 1) if index < width - 1 else path[index - (width - 1)])
        return row

    window_rows = torch.tensor([window_from_path(path) for path in paths], dtype=torch.int32).npu()

    history = torch.tensor([2.0, 3.0, 5.0, 7.0])
    activations = torch.arange(11, 11 + slots, dtype=torch.float32)
    tap_weights = torch.tensor([1.0, -1.0, 4.0, 2.0, 3.0])
    x = activations[:, None].repeat(1, conv_dim).npu()
    weight = tap_weights.repeat(conv_dim, 1).npu()
    raw_columns = torch.zeros((1, width - 1 + slots, conv_dim), device="npu")
    raw_columns[0, : width - 1] = history.npu()[:, None]
    conv_state = raw_columns.transpose(1, 2) if dim_first else raw_columns
    out = tree_conv.tree_causal_conv1d_triton(
        x,
        weight,
        conv_state,
        cache_indices=torch.zeros((1, slots), dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, slots], dtype=torch.int32, device="npu"),
        window_rows=window_rows,
        prefix_src=torch.arange(width - 1, dtype=torch.int32, device="npu").unsqueeze(0),
        bias=None,
        activation=False,
    )

    # Build the reference windows directly from the specified root-to-node paths.
    windows = torch.stack([torch.cat((history, activations[path]))[-width:] for path in paths])
    expected = (windows * tap_weights).sum(dim=1)
    torch.testing.assert_close(out.cpu(), expected[:, None].expand_as(x), rtol=0, atol=0)
    saved_columns = conv_state.transpose(1, 2) if dim_first else conv_state
    torch.testing.assert_close(saved_columns[0, width - 2 : width - 2 + slots], x, rtol=0, atol=0)


def test_tree_conv_bias_and_silu_match_reference():
    """Bias and SiLU accumulate in FP32; sigmoid ULPs allow a small tolerance."""
    width, conv_dim = 4, 128
    history = torch.tensor([2.0, 3.0, 5.0], dtype=torch.float32)
    activations = torch.tensor([11.0, 13.0], dtype=torch.float32)
    tap_weights = torch.tensor([1.0, -1.0, 4.0, 2.0], dtype=torch.float32)
    bias = torch.linspace(-0.5, 0.5, conv_dim, dtype=torch.float32)
    x = activations.unsqueeze(1).repeat(1, conv_dim).npu()
    weight = tap_weights.repeat(conv_dim, 1).npu()

    nodes = activations.numel()
    conv_state = torch.zeros((1, width - 1 + nodes, conv_dim), device="npu")
    conv_state[0, : width - 1, :] = history.unsqueeze(1).npu()
    window_rows = (torch.arange(nodes).unsqueeze(1) + torch.arange(width) - (width - 1)).int().npu()
    out = tree_conv.tree_causal_conv1d_triton(
        x,
        weight,
        conv_state,
        cache_indices=torch.zeros((1, nodes), dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, nodes], dtype=torch.int32, device="npu"),
        window_rows=window_rows,
        prefix_src=torch.arange(width - 1, dtype=torch.int32, device="npu").unsqueeze(0),
        bias=bias.npu(),
        activation=True,
    )

    signal = torch.cat((history, activations)).unfold(0, width, 1)
    pre = (signal * tap_weights).sum(dim=1)[:, None] + bias[None, :]
    expected = pre * torch.sigmoid(pre)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-6)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree import tree_conv
from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import build_gdn_tree_state_and_conv_indices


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

    node_offsets = torch.arange(nodes, dtype=torch.int32, device=device).unsqueeze(1)
    window_rows = node_offsets + torch.arange(width, dtype=torch.int32, device=device)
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
    torch.testing.assert_close(state_columns[0, width - 1 :, :], x, rtol=0, atol=0)


@pytest.mark.parametrize("width", [2, 3, 4, 5])
@pytest.mark.parametrize("dim_first", [False, True])
def test_tree_conv_root_only_continues_accepted_branch(width, dim_first, monkeypatch):
    """A step without drafts has no saved path to advance its next window."""
    monkeypatch.setattr(tree_conv, "is_conv_state_dim_first", lambda: dim_first)
    channels = 128
    # The preceding step accepted sibling 2. Ignore sibling 1's sentinel.
    history = [1, 2, 3, 4][-(width - 1) :]
    columns = torch.tensor(history + [5, 99, 6], dtype=torch.float32)
    state = columns[:, None].repeat(1, channels).unsqueeze(0).npu()
    if dim_first:
        state = state.transpose(1, 2).contiguous()
    prefix = [*range(width), width + 1][-(width - 1) :]
    taps = torch.arange(1, width + 1, dtype=torch.float32)
    for root in (7, 8):
        out = tree_conv.tree_causal_conv1d_triton(
            torch.full((1, channels), float(root), device="npu"),
            taps.repeat(channels, 1).npu(),
            state,
            cache_indices=torch.zeros((1, 3), dtype=torch.int32, device="npu"),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
            window_rows=torch.arange(width, dtype=torch.int32, device="npu")[None, :],
            prefix_src=torch.tensor([prefix], dtype=torch.int32, device="npu"),
            bias=None,
            activation=False,
        )
        window = torch.arange(root - width + 1, root + 1, dtype=torch.float32)
        torch.testing.assert_close(out.cpu(), (window @ taps).expand_as(out), rtol=0, atol=0)
        saved = state.transpose(1, 2) if dim_first else state
        torch.testing.assert_close(saved[0, : width - 1, 0].cpu(), window[1:], rtol=0, atol=0)
        prefix = list(range(width - 1))


@pytest.mark.parametrize("budget", [1, 3, 16, 32, 128])
def test_tree_conv_follows_each_nodes_ancestors(budget):
    width, conv_dim = 5, 128
    slots = budget + 1
    # Nodes 1 and 2 are siblings. Node 3 descends from node 1, skipping node 2.
    paths = [[0], [0, 1], [0, 2], [0, 1, 3]]
    paths.extend([0, 2, node] for node in range(4, slots))
    paths = paths[:slots]
    parents = torch.tensor([[path[-2] for path in paths[1:]]], device="npu")
    depths = torch.tensor([[len(path) - 1 for path in paths[1:]]], device="npu")
    counts = torch.tensor([budget], dtype=torch.int32, device="npu")
    _, window_rows, prefix_src = build_gdn_tree_state_and_conv_indices(
        parents,
        counts,
        depths,
        torch.ones_like(counts),
        torch.zeros((1, 16), dtype=torch.int32, device="npu"),
        torch.zeros_like(counts),
        width,
    )

    history = torch.tensor([2.0, 3.0, 5.0, 7.0])
    activations = torch.arange(11, 11 + slots, dtype=torch.float32)
    tap_weights = torch.tensor([1.0, -1.0, 4.0, 2.0, 3.0])
    x = activations[:, None].repeat(1, conv_dim).npu()
    weight = tap_weights.repeat(conv_dim, 1).npu()
    state_columns = torch.zeros((1, width - 1 + slots, conv_dim), device="npu")
    state_columns[0, : width - 1] = history.npu()[:, None]
    conv_state = state_columns.transpose(1, 2) if tree_conv.is_conv_state_dim_first() else state_columns
    out = tree_conv.tree_causal_conv1d_triton(
        x,
        weight,
        conv_state,
        cache_indices=torch.zeros((1, slots), dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, slots], dtype=torch.int32, device="npu"),
        window_rows=window_rows,
        prefix_src=prefix_src,
        bias=None,
        activation=False,
    )

    # Build the reference windows directly from the specified root-to-node paths.
    windows = torch.stack([torch.cat((history, activations[path]))[-width:] for path in paths])
    expected = (windows * tap_weights).sum(dim=1)
    torch.testing.assert_close(out.cpu(), expected[:, None].expand_as(x), rtol=0, atol=0)
    torch.testing.assert_close(state_columns[0, width - 1 :], x, rtol=0, atol=0)

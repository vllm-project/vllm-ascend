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


# Real Qwen3.8-27B GDN geometry: 2 * key_dim + value_dim = 2 * 2048 + 6144 with
# the width-4 depthwise short convolution, over a serving-shaped batch that
# includes one full padding row.
REAL_CONV_DIM = 10240
REAL_ROW_TOKENS = (33, 33, 17, 0, 33)


def _real_shape_inputs():
    """Random ancestor paths keep each window mixing history and activations."""
    torch.manual_seed(29328)
    rows = len(REAL_ROW_TOKENS)
    qsl = [0]
    for n in REAL_ROW_TOKENS:
        qsl.append(qsl[-1] + n)
    tokens = qsl[-1]
    x = (torch.randn(tokens, REAL_CONV_DIM) * 0.5).bfloat16()
    weight = (torch.randn(REAL_CONV_DIM, 4) * 0.25).bfloat16()
    bias = (torch.randn(REAL_CONV_DIM) * 0.1).bfloat16()
    columns = 4 - 1 + max(REAL_ROW_TOKENS) + 1
    state = (torch.randn(rows, columns, REAL_CONV_DIM) * 0.5).bfloat16()
    cache = torch.arange(rows, dtype=torch.int32).unsqueeze(1)
    prefix = torch.arange(3, dtype=torch.int32).unsqueeze(0).repeat(rows, 1)
    # Node t descends from a random earlier node, so windows cover branching
    # draft paths instead of straight chains.
    window = torch.zeros(tokens, 4, dtype=torch.int32)
    for r, n in enumerate(REAL_ROW_TOKENS):
        paths = [[0]]
        for t in range(1, n):
            paths.append(paths[int(torch.randint(0, t, (1,)))] + [t])
        for t, path in enumerate(paths):
            for tap in range(4):
                idx = len(path) - 1 + tap
                if idx < 3:
                    window[qsl[r] + t, tap] = idx - 3
                else:
                    window[qsl[r] + t, tap] = qsl[r] + path[idx - 3]
    return x, weight, bias, state, cache, torch.tensor(qsl, dtype=torch.int32), prefix, window, qsl


def _reference_real_shape(x, weight, bias, state, prefix, window, qsl):
    """FP32 eager mirror: committed taps read the pre-call page, node taps x."""
    tokens, conv_dim = x.shape
    out = torch.empty(tokens, conv_dim, dtype=torch.float32)
    saved = torch.empty_like(state, dtype=torch.float32)
    orig = state.float()
    for r, n in enumerate(REAL_ROW_TOKENS):
        if n == 0:
            continue
        hist = orig[r, :3]
        for t in range(n):
            row = window[qsl[r] + t]
            acc = torch.zeros(conv_dim, dtype=torch.float32)
            for tap in range(4):
                src = int(row[tap])
                val = hist[src + 3] if src < 0 else x[src].float()
                acc += val * weight[:, tap].float()
            acc += bias.float()
            acc = acc * torch.sigmoid(acc)
            out[qsl[r] + t] = acc
            saved[r, 2 + t] = x[qsl[r] + t].float()
        # The kernel shifts the newest width-2 anchors into columns 0..1.
        saved[r, 0] = orig[r, 1]
        saved[r, 1] = orig[r, 2]
    return out, saved


def test_tree_conv_real_serving_shape_matches_reference():
    """BF16 at the real GDN conv_dim with bias + SiLU and a padding row."""
    x, weight, bias, state, cache, qsl, prefix, window, qsl_list = _real_shape_inputs()
    col0 = state.clone()
    device_x = x.npu()
    device_weight = weight.npu()
    device_state = state.npu()
    device_cache = cache.npu()
    device_qsl = qsl.npu()
    device_window = window.npu()
    device_prefix = prefix.npu()
    device_bias = bias.npu()
    out = tree_conv.tree_causal_conv1d_triton(
        device_x,
        device_weight,
        device_state,
        device_cache,
        device_qsl,
        device_window,
        device_prefix,
        device_bias,
        True,
    )
    golden, saved = _reference_real_shape(x, weight, bias, col0, prefix, window, qsl_list)
    # BF16 outputs compare within the BF16 resolution; the in-place state
    # pages hold bf16-rounded values and match the reference exactly.
    torch.testing.assert_close(out.cpu().float(), golden, rtol=1e-2, atol=1e-3)
    mask = torch.zeros_like(saved, dtype=torch.bool)
    for r, n in enumerate(REAL_ROW_TOKENS):
        if n:
            mask[r, : 2 + n] = True
    torch.testing.assert_close(device_state.cpu().float()[mask], saved[mask], rtol=0, atol=0)


def test_tree_conv_rejects_invalid_state_layout():
    """A conv_state whose channel count disagrees with x is rejected up front."""
    x = torch.zeros(4, 128, dtype=torch.bfloat16, device="npu")
    weight = torch.zeros(128, 4, dtype=torch.bfloat16, device="npu")
    state = torch.zeros(1, 6, 64, dtype=torch.bfloat16, device="npu")
    cache = torch.zeros((1, 4), dtype=torch.int32, device="npu")
    qsl = torch.tensor([0, 4], dtype=torch.int32, device="npu")
    window = torch.zeros(4, 4, dtype=torch.int32, device="npu")
    prefix = torch.zeros(1, 3, dtype=torch.int32, device="npu")
    with pytest.raises(ValueError):
        tree_conv.tree_causal_conv1d_triton(x, weight, state, cache, qsl, window, prefix, None, False)

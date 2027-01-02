# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU metadata wiring checks; numerical index coverage lives in the NPU tests."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/dsa_v41.py"
WINDOW = 128


def _load_query_inputs():
    # Load the real metadata method without importing the NPU-only model stack.
    nodes = ast.parse(SOURCE.read_text(encoding="utf-8")).body
    views_cls = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "DecodeReplayPrefixViews")
    builder = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "AscendDSAV41MetadataBuilder")
    prepare = next(n for n in builder.body if isinstance(n, ast.FunctionDef) and n.name == "_prepare_query_inputs")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, views_cls, prepare], type_ignores=[]))
    scope = {"torch": torch, "build_replay_swa_visible_lens": Mock()}
    exec(compile(module, str(SOURCE), "exec"), scope)
    return scope["_prepare_query_inputs"], scope


def _inputs(scope, a5=True):
    positions = torch.tensor(list(range(33792, 33920)) + [0, 1, 639, 0, 0])
    req = SimpleNamespace(
        seq_lens=torch.tensor([33920, 2, 640], dtype=torch.int32),
        cache_kind="swa",
        positions=positions,
        num_reqs=3,
        num_actual_tokens=131,
        num_input_tokens=133,
        storage_block_size=128,
    )
    common = SimpleNamespace(
        query_start_loc=torch.tensor([0, 128, 130, 131], dtype=torch.int32),
        replay_start=None,
        max_seq_len=33920,
        causal=True,
    )
    indices = torch.empty((133, 1, WINDOW), dtype=torch.int32) if a5 else None
    lengths = torch.empty((133, 1), dtype=torch.int32) if a5 else None
    backend = Mock(return_value=(indices, lengths))
    builder = SimpleNamespace(
        _window_size=WINDOW,
        _a5_causal_swa_indices=indices,
        _a5_causal_swa_lengths=lengths,
        _window_replay_views=scope["DecodeReplayPrefixViews"](),
        _device_backend=SimpleNamespace(build_window_indices=backend),
        common_v41_batch_metadata={},
        common_v41_smla_metadata={},
        _uses_a5_packed_cache=a5,
    )
    return builder, common, req, backend


@pytest.mark.parametrize("prime_cache", [False, True])
def test_a5_replay_forwards_visible_lengths_and_bypasses_cached_windows(prime_cache):
    prepare, scope = _load_query_inputs()
    builder, common, req, backend = _inputs(scope)
    visible_lengths = torch.empty((req.num_actual_tokens, 1), dtype=torch.int32)
    visible_builder = scope["build_replay_swa_visible_lens"]
    visible_builder.return_value = visible_lengths
    if prime_cache:
        prepare(builder, common, req)
    common.replay_start = torch.tensor([33792, 0, 639], dtype=torch.int32)

    assert prepare(builder, common, req) == common.max_seq_len

    visible_builder.assert_called_once()
    assert visible_builder.call_args.args[3] is common.replay_start
    assert backend.call_count == 1 + int(prime_cache)
    assert backend.call_args.kwargs.get("visible_lengths") is visible_lengths
    assert req.ori_sparse_indices is backend.return_value[0]
    assert req.ori_topk_length is backend.return_value[1]
    assert (req.ori_mask_mode, req.ori_win_left, req.ori_win_right) == (4, WINDOW - 1, 0)


def test_a5_ordinary_causal_windows_still_reuse_the_batch_cache():
    prepare, scope = _load_query_inputs()
    builder, common, req, backend = _inputs(scope)
    prepare(builder, common, req)
    first_indices, first_lengths = req.ori_sparse_indices, req.ori_topk_length
    prepare(builder, common, req)
    backend.assert_called_once()
    assert req.ori_sparse_indices is first_indices
    assert req.ori_topk_length is first_lengths
    assert backend.call_args.kwargs.get("visible_lengths") is None


def test_scalar_band_replay_keeps_its_per_token_lengths():
    prepare, scope = _load_query_inputs()
    builder, common, req, backend = _inputs(scope, a5=False)
    visible_lengths = torch.empty((req.num_actual_tokens, 1), dtype=torch.int32)
    scope["build_replay_swa_visible_lens"].return_value = visible_lengths
    common.replay_start = torch.tensor([33792, 0, 639], dtype=torch.int32)
    prepare(builder, common, req)
    backend.assert_not_called()
    assert req.ori_sparse_indices is None
    assert req.ori_topk_length is visible_lengths


def test_noncausal_explicit_indices_keep_their_existing_lengths():
    prepare, scope = _load_query_inputs()
    builder, common, req, backend = _inputs(scope)
    common.causal = False
    indices = torch.tensor([[[2, 4, -1]], [[1, 3, 5]]], dtype=torch.int32)
    prepare(builder, common, req, ori_sparse_indices=indices)
    backend.assert_not_called()
    assert req.ori_sparse_indices is indices
    assert req.ori_topk_length.tolist() == [[2], [3]]
    assert (req.ori_mask_mode, req.ori_win_left, req.ori_win_right) == (0, WINDOW - 1, 0)


@pytest.mark.parametrize(
    ("variant", "reuse"),
    [
        ("same", True),
        ("same_floor_view", True),
        ("no_batch_owner", False),
        ("null_batch", False),
        ("full_graph", False),
        ("non_pcp", False),
        ("other_batch", False),
        ("other_floor", False),
        ("other_positions", False),
        ("other_padding", False),
        ("other_q_offsets", False),
        ("other_seq_lens", False),
        ("other_window", False),
    ],
)
def test_pcp_window_reuse_is_scoped_to_logical_coordinates(variant, reuse):
    prepare, scope = _load_query_inputs()
    owner, common, req, first = _inputs(scope)
    follower, _, second_req, second = _inputs(scope)
    common.pcp_context = None if variant == "non_pcp" else object()
    common.replay_start = torch.tensor([33792, 0, 639], dtype=torch.int32)
    if variant == "null_batch":
        owner.common_v41_batch_metadata["batch"] = None
    elif variant != "no_batch_owner":
        owner.common_v41_batch_metadata["batch"] = {"positions": req.positions}
    follower.common_v41_batch_metadata = owner.common_v41_batch_metadata
    second_req.positions = req.positions
    second_req.seq_lens = req.seq_lens
    kwargs = {"full_graph_mode": variant == "full_graph"}
    prepare(owner, common, req, **kwargs)
    if variant == "same_floor_view":
        common.replay_start = common.replay_start[:]
    if variant == "other_floor":
        common.replay_start = common.replay_start + 1
    if variant == "other_positions":
        second_req.positions = req.positions.clone()
    if variant == "other_batch":
        follower.common_v41_batch_metadata = {"batch": {"positions": req.positions}}
    if variant == "other_padding":
        second_req.num_input_tokens -= 1
    if variant == "other_q_offsets":
        common.query_start_loc = common.query_start_loc.clone()
    if variant == "other_seq_lens":
        second_req.seq_lens = req.seq_lens.clone()
    if variant == "other_window":
        follower._window_size -= 1
    prepare(follower, common, second_req, **kwargs)
    first.assert_called_once()
    assert second.call_count == int(not reuse)
    assert (req.ori_sparse_indices is second_req.ori_sparse_indices) == reuse
    assert (req.ori_topk_length is second_req.ori_topk_length) == reuse
    assert (req.ori_mask_mode, req.ori_win_left, req.ori_win_right) == (4, WINDOW - 1, 0)


def test_pcp_a5_replay_window_values_match_rebuild_with_padding():
    prepare, scope = _load_query_inputs()
    nodes = ast.parse(SOURCE.read_text(encoding="utf-8")).body
    visible = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "build_replay_swa_visible_lens")
    exec(compile(ast.Module(body=[visible], type_ignores=[]), str(SOURCE), "exec"), scope)
    _, common, req, _ = _inputs(scope)
    common.pcp_context = object()
    common.replay_start = torch.tensor([33792, 0, 639], dtype=torch.int32)

    def build(positions, window, *, visible_lengths, indices_output, lengths_output):
        cols = torch.arange(window)
        lengths_output.zero_()
        lengths_output[: len(visible_lengths)] = visible_lengths
        start = positions.view(-1, 1) + 1 - lengths_output
        indices_output[:, 0] = torch.where(cols < lengths_output, start + cols, -1)
        return indices_output, lengths_output

    def run(share_batch):
        batch = {"batch": {"positions": req.positions}}
        calls = Mock(side_effect=build)
        outputs = []
        for _ in range(20):
            owner, _, row, _ = _inputs(scope)
            row.positions, row.seq_lens = req.positions, req.seq_lens
            owner._device_backend.build_window_indices = calls
            owner.common_v41_batch_metadata = batch if share_batch else {"batch": {"positions": req.positions}}
            prepare(owner, common, row)
            outputs.append((row.ori_sparse_indices, row.ori_topk_length))
        return outputs, calls.call_count

    baseline, before = run(False)
    reused, after = run(True)
    assert (before, after) == (20, 1)
    for (ref_idx, ref_len), (idx, lengths) in zip(baseline, reused):
        assert torch.equal(idx, ref_idx) and torch.equal(lengths, ref_len)
        assert lengths[-5:, 0].tolist() == [1, 2, 1, 0, 0]
        assert idx[-3, 0, 0].item() == 639
        assert (idx[-2:] == -1).all()

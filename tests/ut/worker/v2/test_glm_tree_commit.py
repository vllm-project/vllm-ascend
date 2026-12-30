# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch checks for the GLM W16 commit layout."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.v2 import tree_spec_manager as tree


def batch_info():
    return NS(
        num_reqs=2,
        num_tokens=32,
        idx_mapping=torch.tensor([1, 0]),
        spec_tree_path=torch.tensor([[0, 2, 5] + [-1] * 13, [-1] * 16], dtype=torch.int32),
        positions=torch.arange(32),
        query_start_loc=torch.tensor([0, 16, 32]),
        tree_target_graph_desc=None,
    )


@pytest.fixture
def commit_env(monkeypatch):
    runner = NS(
        cudagraph_manager=None, req_states=NS(num_computed_tokens=NS(gpu=torch.tensor([0, 0]))), max_model_len=128
    )
    launch = Mock()
    monkeypatch.setattr(tree, "_build_kv_tables", lambda _: {})
    monkeypatch.setattr(tree, "fused_tree_commit", launch)
    return tree.TreeCommitCoordinator(runner), launch


def test_eager_commit_refreshes_addresses(monkeypatch, commit_env):
    batch = batch_info()
    mv = Mock(side_effect=lambda data, **kw: torch.tensor(data, **kw))
    monkeypatch.setattr(tree, "async_copy_to_gpu", mv)
    committer, launch = commit_env
    fallback = Mock(side_effect=AssertionError("packed queries must use the fused commit"))
    monkeypatch.setattr(tree, "compact_draft_inputs", fallback)
    steps = [
        [torch.randn((32, 34), dtype=torch.bfloat16)[:, :32], torch.randn((32, 66), dtype=torch.bfloat16)]
        for _ in range(2)
    ]
    for i, (hidden, aux) in enumerate(steps, 1):
        with committer.sampling(NS(input_batch=batch, hidden_states=hidden, aux_hidden_states=[aux])):
            committer.commit(batch)
        assert launch.call_count == mv.call_count == i
        path, active = launch.call_args.args[1:3]
        assert path.data_ptr() == batch.spec_tree_path[:, 1:].data_ptr()
        assert path.stride() == (16, 1)
        assert active.tolist() == [True, False]
        table = launch.call_args.kwargs["query"]
        assert table["bases"].tolist() == [hidden.data_ptr(), aux.data_ptr()]
        assert table["strides"].tolist() == [17, 33]
        assert table["widths"].tolist() == [16, 33]
        assert table["max_row"] == 33
        assert committer._query_tables is None
    fallback.assert_not_called()


@pytest.mark.parametrize("layout", ["odd", "unaligned", "transposed", "short", "fp32"])
def test_unpacked_eager_or_non_word_view_uses_reference_once(commit_env, layout):
    batch = batch_info()
    a = torch.randn((32, 34), dtype=torch.bfloat16)
    hidden = {
        "odd": a[:, :33],
        "unaligned": a[:, 1:33],
        "transposed": a.T,
        "short": a[:-1],
        "fp32": a.float(),
    }[layout]
    # The shared compactor reads positions from accepted nodes, including
    # the root. Give siblings the same logical position as in real inputs.
    batch.positions[:6] = torch.tensor([7, 8, 8, 9, 9, 9])
    if layout == "short":
        # The last source row is absent. Neither hidden states nor positions
        # should move for that request.
        batch.spec_tree_path[1, :2] = torch.tensor([0, 15])
    expected = hidden.clone()
    expected[1:3] = hidden[[2, 5]]
    committer, launch = commit_env
    with committer.sampling(NS(input_batch=batch, hidden_states=hidden, aux_hidden_states=None)):
        committer.commit(batch)
    assert launch.call_count == 1
    assert launch.call_args.kwargs["query"] is None
    assert torch.equal(expected, hidden)
    assert batch.positions[:3].tolist() == [7, 8, 9]
    assert batch.positions[16:].tolist() == list(range(16, 32))


def test_commit_releases_step_on_failure_and_ignores_root_only(commit_env):
    committer, launch = commit_env
    batch = batch_info()
    launch.side_effect = RuntimeError("commit failed")
    step = NS(input_batch=batch, hidden_states=torch.zeros(32, 4), aux_hidden_states=None)
    with pytest.raises(RuntimeError, match="commit failed"), committer.sampling(step):
        committer.commit(batch)
    batch.spec_tree_path = None
    with committer.sampling(step):
        committer.commit(batch)
    assert launch.call_count == 1


def test_commit_wrapper_validates_metadata_before_launch():
    from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import fused_tree_commit

    rows = torch.arange(2)
    path = torch.zeros((2, 15), dtype=torch.int32)
    active = torch.ones(2, dtype=torch.bool)
    kv = {"layers": 1, "max_row": 128}
    # A padded capture bucket may legitimately have zero live requests.
    fused_tree_commit(rows, path[:0], active, rows, kv, max_model_len=128)
    with pytest.raises(ValueError, match="request slots"):
        fused_tree_commit(rows[:1], path, active, rows, kv, max_model_len=128)
    with pytest.raises(ValueError, match="offsets"):
        fused_tree_commit(
            rows,
            path,
            active,
            rows,
            kv,
            max_model_len=128,
            query={},
            query_start_loc=rows,
            positions=rows,
            num_tokens=2,
        )

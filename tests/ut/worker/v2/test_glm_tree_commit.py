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
        num_tokens=32,
        positions=torch.arange(32),
        query_start_loc=torch.tensor([0, 16, 32]),
        tree_target_graph_desc=None,
    )


def test_eager_commit_refreshes_addresses(monkeypatch):
    batch = batch_info()
    mv = Mock(side_effect=lambda data, **kw: torch.tensor(data, **kw))
    monkeypatch.setattr(tree, "async_copy_to_gpu", mv)
    committer = tree.TreeCommitCoordinator(NS(cudagraph_manager=None))
    launch = Mock()
    fallback = Mock(side_effect=AssertionError("no mask-based compaction"))
    monkeypatch.setattr(committer, "_launch", launch)
    monkeypatch.setattr(committer, "_compact_queries_eager", fallback)
    steps = [
        [torch.randn((32, 34), dtype=torch.bfloat16)[:, :32], torch.randn((32, 66), dtype=torch.bfloat16)]
        for _ in range(2)
    ]
    for i, (hidden, aux) in enumerate(steps, 1):
        committer.commit(None, None, input_batch=batch, hidden_states=hidden, aux_hidden_states=[aux])
        assert launch.call_count == mv.call_count == i
        table = launch.call_args.args[-1]
        assert table["bases"].tolist() == [hidden.data_ptr(), aux.data_ptr()]
        assert table["strides"].tolist() == [17, 33]
        assert table["widths"].tolist() == [16, 33]
        assert table["max_row"] == 33
        assert committer._query_tables is None
    fallback.assert_not_called()


@pytest.mark.parametrize("layout", ["odd", "unaligned", "transposed", "short", "fp32"])
def test_unpacked_eager_or_non_word_view_uses_reference_once(monkeypatch, layout):
    batch = batch_info()
    a = torch.randn((32, 34), dtype=torch.bfloat16)
    hidden = {
        "odd": a[:, :33],
        "unaligned": a[:, 1:33],
        "transposed": a.T,
        "short": a[:-1],
        "fp32": a.float(),
    }[layout]
    before = hidden.clone()
    committer = tree.TreeCommitCoordinator(NS(cudagraph_manager=None))
    old = Mock()
    send = Mock()
    monkeypatch.setattr(committer, "_compact_queries_eager", old)
    monkeypatch.setattr(committer, "_launch", send)
    committer.commit(None, None, input_batch=batch, hidden_states=hidden)
    assert old.call_count == send.call_count == 1
    assert send.call_args.args[-1] is None
    assert torch.equal(before, hidden)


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

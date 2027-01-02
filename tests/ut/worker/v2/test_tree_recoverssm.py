# SPDX-License-Identifier: Apache-2.0
"""MRV2 tree RecoverSSM regression tests, independent of model weights."""

from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.tree_utils import recover
from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import AscendMambaCommit
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendTreeState, packed_rows
from vllm_ascend.worker.v2.spec_decode.tree_utils.verify_state import (
    AscendTreeVerifyMixin,
)


def test_mixed_rows_keep_root_and_previous_checkpoint():
    columns = torch.tensor([[4, 0, 0, 1, 2], [2, 0, 1, 2, 3]], dtype=torch.int32)
    work = recover.RecoverSSM(columns)
    work.bind([torch.zeros(12, 2, 4, 4)])
    counts = np.array([-1, 4, -1, 0], dtype=np.int32)
    with patch.object(recover, "build_dual_tree_visit_order") as build:
        work.prepare(columns, counts, packed_rows(counts))
        parents, offsets = build.call_args.args[:2]
        assert parents.tolist() == [[-1, 0, 0, 1, 2], [-1, 0, 1, 2, 3]]
        assert offsets.tolist() == [0, 5, 6]
        assert columns[:, 0].tolist() == [4, 2]
    paths = torch.tensor([[-1, -1, -1], [0, 2, 4], [-1, -1, -1], [0, -1, -1]], dtype=torch.int32)
    sizes = torch.tensor([0, 3, 0, 1])
    with patch.object(recover, "tree_recoverssm_commit") as launch:
        work.commit(paths, sizes)
        work.commit(paths, sizes)
        launch.assert_called_once()
        assert launch.call_args.args[4].tolist() == [[0, 2, 4], [0, -1, -1]]
        assert launch.call_args.args[5].tolist() == [3, 1]
    work.live.fill_(1)
    work.reset()
    assert not work.live.any() and work.batch_indices is None


def test_no_draft_bypasses_kv_and_resets_history():
    w = recover.RecoverSSM(torch.zeros(2, 5, dtype=torch.int32))
    w.bind([torch.zeros(6, 2, 4, 4)])
    w.rows = 1
    tree = cast(AscendTreeState, NS(recover=w, history=torch.full((2, 3), 7), initial=torch.arange(3), path=None))
    state = cast(AscendTreeVerifyMixin, NS(tree=tree, _tree_commits=[(AscendMambaCommit(tree), ["gdn"])]))
    batch = NS(idx_mapping=torch.tensor([1]), spec_tree_path=None, num_draft_tokens=0)
    with patch.object(recover, "tree_recoverssm_commit") as launch:
        AscendTreeVerifyMixin.commit_tree_step(state, batch, torch.tensor([1]))
        launch.assert_called_once()
        assert launch.call_args.args[4].tolist() == [[0]]
        assert launch.call_args.args[5].tolist() == [1]
    assert tree.history.tolist() == [[7, 7, 7], [0, 1, 2]] and tree.path is None


def test_reject_oversized_tree():
    with pytest.raises(ValueError, match="33"):
        recover.RecoverSSM(torch.zeros(2, 34, dtype=torch.int32))


def test_cache_groups_can_share_storage():
    shared = torch.zeros(12, 2, 4, 4)
    w = recover.RecoverSSM(torch.zeros(1, 5, dtype=torch.int32))
    w.bind([shared, shared])
    assert w.tables[0][0] == w.tables[0][1]
    assert w.records[0].data_ptr() != w.records[1].data_ptr()
    assert w.pages[0].data_ptr() != w.pages[1].data_ptr()


def test_grouped_layout_fallback():
    tree = recover.RecoverSSM(torch.zeros(2, 5, dtype=torch.int32), single_page=True)
    tree.bind([torch.zeros(2, 2, 128, 128)], grouped=True)
    assert tree.records[0].shape == (2, 2, 5, 257)
    tree.bind([torch.zeros(2, 3, 128, 128)], grouped=True)
    assert tree.records[0].shape == (2, 1, 5, 520)


@pytest.mark.parametrize("shape", [(1, 2, 4), (1, 1, 2, 4)])
def test_root_only_verify_preserves_token_axis(shape):
    work = recover.RecoverSSM(torch.zeros(1, 5, dtype=torch.int32), single_page=True)
    state = torch.zeros(1, 2, 4, 4)
    work.bind([state])
    x = torch.zeros(shape)
    offsets = torch.tensor([0, 1], dtype=torch.int32)
    pages = torch.zeros(1, 1, dtype=torch.int32)
    args = (x, x, x, torch.zeros(1, 2), torch.zeros(1, 2), state, offsets, pages)
    with patch.object(recover, "tree_recoverssm_verify", return_value=torch.zeros(1, 2, 4)) as verify:
        with pytest.raises(RuntimeError, match="layer index"):
            work.verify(*args, layer_index=None)
        verify.assert_not_called()
        assert work.verify(*args, layer_index=0).shape == shape
        verify.assert_called_once()
        assert all(t.shape == (1, 2, 4) for t in verify.call_args.args[2:5])

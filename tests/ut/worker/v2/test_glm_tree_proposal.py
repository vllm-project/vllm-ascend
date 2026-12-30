# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression checks for the uncalibrated GLM proposal and chain control."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ascend_config import validate_dflash2_draft_head
from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.tree.glm_speculator import AscendGlmDFlash2TreeSpeculator
from vllm_ascend.worker.v2.spec_decode.tree.head import MegaTreeHead


def test_glm_graph_stages_only_live_context_before_replay():
    draft = object.__new__(AscendGlmDFlash2TreeSpeculator)
    draft._configure_decode_metadata_update()
    assert not draft.supports_decode_metadata_update
    draft._num_rejected = None
    draft._layer_group_idx = None
    draft._context_slot_mappings = torch.arange(32).view(1, 32)
    draft.context_positions = torch.arange(32)
    draft.hidden_states = torch.zeros(32, 2)
    draft.model = Mock()
    draft._update_draft_decode_metadata = Mock()
    batch = NS(num_reqs=1, num_tokens=16)
    hidden = torch.randn(16, 2)
    for dummy in (True, False):
        draft._prepare_graph_replay(batch, 2, hidden, None, torch.tensor([9]), dummy)
        draft._prepare_graph_forward(2, {})
    store = draft.model.precompute_and_store_context_kv
    store.assert_called_once()
    states, positions, slots = store.call_args.args
    assert torch.equal(states, hidden)
    assert torch.equal(positions, torch.arange(16))
    assert torch.equal(slots, torch.arange(16))
    draft._update_draft_decode_metadata.assert_not_called()


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_raw_lattice_uses_only_candidate_scores(batch, monkeypatch):
    depth, k = 15, 16
    hidden = torch.randn(batch * (depth + 1), 4)
    sample_indices = torch.arange(batch * (depth + 1)).view(batch, depth + 1)[:, 1:].reshape(-1)
    sampled_hidden = hidden[sample_indices]
    ids = torch.arange(k).expand(batch * depth, k)
    scores = torch.randn(batch * depth, k)
    head = object.__new__(MegaTreeHead)
    head.candidate_size = k
    head.compute_candidates = Mock(return_value=(ids, scores))
    head.hidden_projection = Mock(side_effect=lambda values: values + 1)
    head.predecessor_codebook = torch.empty(1, 4)
    head.successor_codebook = torch.empty(1, 4)
    draft = object.__new__(AscendGlmDFlash2TreeSpeculator)
    draft._run_model = Mock(return_value=hidden)
    draft.num_speculative_steps = depth
    draft.sample_indices = sample_indices
    draft.input_buffers = NS(input_ids=torch.arange(batch * 16))
    draft.num_query_per_req = 16
    draft.tree_head = head
    draft.draft_tokens = torch.full((8, depth), -1, dtype=torch.int64)
    draft._parents = torch.full((8, depth + 1), -1, dtype=torch.int32)
    # MegaTree's tree head ignores DFlash2's sampling inputs.
    draft.seeds = draft.temperature = None
    draft.sample_pos = draft.sample_idx_mapping = torch.full((batch * depth,), -1)
    draft.use_fp64_gumbel = False

    def build_tree(candidate_ids, unary, features, root, predecessor, successor, tokens, parents):
        tokens.copy_(candidate_ids[..., 0])
        parents[:, 1:].zero_()

    # The device-only module resolves its Triton intrinsics during import.
    build = Mock(side_effect=build_tree)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.spec_decode.tree.mega_tree", NS(build_dflash2_tree=build))
    draft._generate_draft(batch, batch * 16, None, None, None)
    call = head.compute_candidates.call_args
    assert call.kwargs == {"top_k": k}
    assert len(call.args) == 1 and torch.equal(call.args[0], sampled_hidden)
    candidates, unary, features, root, predecessor, successor, _, _ = build.call_args.args
    assert torch.equal(candidates, ids.reshape(batch, depth, k))
    assert torch.equal(unary, scores.view(batch, depth, k))
    assert torch.equal(features, (sampled_hidden + 1).view(batch, depth, -1))
    assert root.tolist() == list(range(0, batch * 16, 16))
    assert predecessor is head.predecessor_codebook and successor is head.successor_codebook
    assert draft.draft_tokens[:batch].eq(0).all() and draft.draft_tokens[batch:].eq(-1).all()
    assert draft._parents[:batch, 1:].eq(0).all() and draft._parents[batch:].eq(-1).all()


def _linear_config(path):
    return NS(
        speculative_config=NS(method="dflash", draft_model_config=NS(architectures=["DFlash2DraftModel"])),
        model_config=NS(architectures=["GlmMoeDsaForCausalLM"]),
        parallel_config=NS(pipeline_parallel_size=1),
        additional_config={"dflash2_draft_lm_head": str(path)},
    )


def test_chain_uses_original_head_without_tree(tmp_path):
    head = tmp_path / "head.safetensors"
    head.touch()
    config = _linear_config(head)
    assert get_tree_spec_config(config) is None
    validate_dflash2_draft_head(config, None)
    draft = NS(model=NS(fc=object()))
    with (
        patch("vllm_ascend.models.qwen3_dflash2.get_rotation_path", return_value="rotation"),
        patch("vllm_ascend.models.qwen3_dflash2.align_draft_weights") as align,
    ):
        DFlash2Qwen3ForCausalLM.post_process(draft, config)
        align.assert_called_once_with(draft, draft.model.fc, config, draft_lm_head=str(head))
        head.unlink()
        with pytest.raises(ValueError, match="original BF16"):
            DFlash2Qwen3ForCausalLM.post_process(draft, config)
        align.assert_called_once()


def test_chain_key_rejects_other_proposers_and_ambiguous_tree():
    config = _linear_config("head")
    with pytest.raises(ValueError, match="tree_spec_config"):
        validate_dflash2_draft_head(config, NS(budget=15))
    config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline"):
        validate_dflash2_draft_head(config, None)
    config.parallel_config.pipeline_parallel_size = 1
    config.speculative_config.method = "mtp"
    with pytest.raises(ValueError, match="DFlash2"):
        validate_dflash2_draft_head(config, None)
    config.speculative_config = None
    with pytest.raises(ValueError, match="DFlash2"):
        validate_dflash2_draft_head(config, None)


@pytest.mark.parametrize(("budget", "depth"), [(3, 3), (7, 7), (15, 15), (31, 15), (63, 15)])
@pytest.mark.parametrize(("skip_drafts", "dummy_run"), [(False, False), (True, False), (False, True)])
def test_glm_proposal_publishes_only_live_draft_parents(budget, depth, skip_drafts, dummy_run):
    draft = object.__new__(AscendGlmDFlash2TreeSpeculator)
    draft.num_speculative_steps = depth
    num_drafts = 0 if skip_drafts else budget
    draft._parents = torch.full((8, budget + 1), -1, dtype=torch.int32)
    draft._parents[:2, 1:] = torch.arange(2, dtype=torch.int32)[:, None]
    draft.spec_tree_parents = torch.full_like(draft._parents, -1)
    batch = NS(num_reqs=2, idx_mapping=torch.tensor([5, 1]))
    tokens = torch.full((2, budget), 31, dtype=torch.int64)
    state = torch.zeros(2)
    with patch.object(AscendDFlashSpeculator, "propose", return_value=tokens):
        result = draft.propose(
            batch, {}, {}, state, None, *([state] * 6), num_speculative_tokens=num_drafts, dummy_run=dummy_run
        )
    assert result is tokens
    expected = torch.full_like(draft.spec_tree_parents, -1)
    if num_drafts and not dummy_run:
        expected[batch.idx_mapping] = draft._parents[:2]
    assert torch.equal(draft.spec_tree_parents, expected)


@pytest.mark.parametrize(("requested", "dummy"), [(7, False), (15, True), (63, False)])
def test_glm_proposal_rejects_changes_to_the_commit_budget(requested, dummy):
    draft = object.__new__(AscendGlmDFlash2TreeSpeculator)
    draft.num_speculative_steps = 15
    draft._parents = torch.empty((1, 32), dtype=torch.int32)
    state = torch.zeros(1)
    with pytest.raises(ValueError, match="fixed target node budget"):
        draft.propose(NS(), {}, {}, state, None, *([state] * 6), num_speculative_tokens=requested, dummy_run=dummy)

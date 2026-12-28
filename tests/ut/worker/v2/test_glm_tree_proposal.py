# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression checks for the uncalibrated GLM proposal and chain control."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ascend_config import validate_dflash2_draft_head
from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_raw_lattice_without_sampling_state(batch):
    # No temperature, seed or logical position is available to the proposal.
    depth, k = 15, 16
    hidden = torch.randn(batch * depth, 4)
    ids = torch.arange(k).expand(batch * depth, k)
    scores = torch.randn(batch * depth, k)
    output = object()
    draft = NS(
        tree_shape=NS(draft_depth=depth),
        _draft_hidden_buf=hidden,
        sample_indices=torch.arange(batch * depth),
        model=NS(compute_candidates=Mock(return_value=(ids, scores))),
        candidate_size=k,
        input_buffers=NS(input_ids=torch.arange(batch * 16)),
        num_query_per_req=16,
        tree_builder=NS(build=Mock(return_value=output)),
        _view_tree_layout=Mock(return_value=output),
    )
    AscendDFlash2TreeSpeculator._build_tree_from_draft_hidden_states(draft, batch)
    call = draft.model.compute_candidates.call_args
    assert call.kwargs == {"top_k": k}
    assert len(call.args) == 1 and torch.equal(call.args[0], hidden)
    tokens, unary, features, root, layout = draft.tree_builder.build.call_args.args
    assert torch.equal(tokens, ids.reshape(batch, depth, k))
    assert torch.equal(unary, scores.view(batch, depth, k))
    assert torch.equal(features, hidden.view(batch, depth, -1))
    assert root.tolist() == list(range(0, batch * 16, 16))
    assert layout is output and draft.tree is output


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


def test_proposal_graph_view_shares_storage_and_hides_padding():
    from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout

    tokens = torch.zeros((8, 15), dtype=torch.int64)
    layout = TreeLayout.for_requests(tokens)
    proposal = NS(_proposal_layout=layout)
    live = AscendDFlash2TreeSpeculator._view_tree_layout(proposal, 2)
    for name, buf in vars(live).items():
        assert buf.shape[0] == 2 and buf.data_ptr() == getattr(layout, name).data_ptr()
    live.tokens.fill_(31)
    live.num_nodes.fill_(15)
    live.visibility.fill_(True)
    assert tokens[:2].eq(31).all() and tokens[2:].eq(0).all()
    slots = TreeLayout.for_requests(torch.zeros((8, 15), dtype=torch.int64))
    slots.publish(torch.tensor([5, 1]), live)
    assert slots.num_nodes.tolist() == [0, 15, 0, 0, 0, 15, 0, 0]
    assert slots.visibility[1].all() and slots.visibility[5].all() and not slots.visibility[2].any()
    assert not slots.tokens.any()  # vLLM publishes token IDs separately.


def test_decode_prep_warms_request_state_token_types():
    from vllm.v1.worker.gpu import states

    from vllm_ascend.ops.triton.spec_decode.tree.input_prep import fused_tree_spec_prep

    # Only UVA buffers require a device. Keep the two real token allocations.
    with patch.object(states, "StagedWriteTensor"), patch.object(states, "UvaBackedTensor"):
        state = states.RequestState(8, 16384, 128, 15, 32, torch.device("cpu"))
    [key] = fused_tree_spec_prep.get_warmup_keys(state.draft_tokens.stride(0), 15, 8, 1, 16)
    args = fused_tree_spec_prep.warmup_inputs(key)
    assert args["last_sampled_tokens_ptr"].dtype == state.last_sampled_tokens.dtype
    assert args["draft_tokens_ptr"].dtype == state.draft_tokens.dtype

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


def _hybrid_state(architecture, use_mla, rope_state):
    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.model_config = SimpleNamespace(architecture=architecture, use_mla=use_mla, max_model_len=128)
    state.vllm_config = SimpleNamespace(num_speculative_tokens=0, parallel_config=SimpleNamespace())
    state.rope_state = rope_state
    state.prepare_engram_inputs = lambda *_: {}
    with patch.object(MambaHybridModelState, "__init__", return_value=None):
        AscendMambaHybridModelState.__init__(state)
    return state


def test_mla_mrope_prepares_current_batch_before_metadata_and_keeps_absolute_positions():
    positions = torch.full((3, 7), 99, dtype=torch.long)
    rope = SimpleNamespace(positions=positions, get_positions=lambda n: positions[:, :n])
    state = _hybrid_state("BailingMoeV3VLForConditionalGeneration", True, rope)
    absolute = torch.tensor([10, 11, 20, 21, 0, 0])
    batch = SimpleNamespace(
        positions=absolute,
        idx_mapping=torch.tensor([2, 0]),
        query_start_loc=torch.tensor([0, 2, 4]),
        query_start_loc_np=np.array([0, 2, 4]),
        num_reqs=2,
        num_reqs_after_padding=2,
        num_scheduled_tokens=np.array([2, 2]),
        is_prefilling_np=np.array([True, True]),
        prefill_runs_as_decode_np=None,
        seq_lens=None,
        seq_lens_np=np.array([12, 22]),
        dcp_local_seq_lens=None,
        attn_state=None,
        num_tokens=4,
        num_tokens_after_padding=6,
    )
    requests = SimpleNamespace(
        prefill_len=SimpleNamespace(gpu=torch.tensor([16, 8, 24])),
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([20, 0, 10])),
    )
    original_absolute = absolute.clone()
    address = positions.data_ptr()
    for coordinates in (
        torch.tensor([[10, 11, 20, 21], [-2, 0, 1, 2], [2, 1, 0, -2]]),
        torch.tensor([[30, 31, 40, 41], [1, -2, 3, 0], [-3, 2, 0, 1]]),
    ):
        state.rope_state.prepare_positions = Mock(
            side_effect=lambda *_, current=coordinates: positions[:, :4].copy_(current)
        )
        state.prepare_attn_rotary_positions(batch, requests)
        with patch("vllm_ascend.worker.v2.model_states.mamba_hybrid.build_attn_metadata") as build:
            state._build_attn_metadata_for_batch(
                batch, CUDAGraphMode.FULL, (), torch.empty(0), [], Mock(), False, use_pcp_padding=False
            )
        metadata_positions = build.call_args.kwargs["rotary_positions"]
        assert build.call_args.kwargs["positions"] is absolute
        model_positions = state.prepare_inputs(batch, requests)["positions"]
        torch.testing.assert_close(metadata_positions[:, :4], coordinates, rtol=0, atol=0)
        assert torch.count_nonzero(metadata_positions[:, 4:]) == 0
        assert model_positions.data_ptr() == metadata_positions.data_ptr() == address
        state.rope_state.prepare_positions.assert_called_once_with(
            batch.idx_mapping, batch.query_start_loc, requests.prefill_len.gpu, requests.num_computed_tokens.gpu
        )
        torch.testing.assert_close(absolute, original_absolute, rtol=0, atol=0)


@pytest.mark.parametrize(
    "architecture,use_mla,has_rope",
    [
        ("BailingMoeV3VLForConditionalGeneration", False, True),
        ("BailingMoeV3VLForConditionalGeneration", True, False),
        ("DeepseekV41ForCausalLM", True, True),
        ("Qwen4ExpForConditionalGeneration", True, True),
        ("Qwen4ExpForCausalLM", True, True),
    ],
)
def test_other_models_keep_upstream_position_preparation(architecture, use_mla, has_rope):
    rope = SimpleNamespace(prepare_positions=Mock()) if has_rope else None
    state = _hybrid_state(architecture, use_mla, rope)
    batch, requests = object(), object()
    state.prepare_attn_rotary_positions(batch, requests)
    assert state._bailing_mrope is None
    if has_rope:
        state.rope_state.prepare_positions.assert_not_called()
    with patch.object(DefaultModelState, "prepare_inputs", return_value={"upstream": True}) as upstream:
        assert state.prepare_inputs(batch, requests) == {"upstream": True}
        upstream.assert_called_once_with(batch, requests)


@pytest.mark.parametrize("capture", [False, True])
def test_only_bailing_sfa_groups_receive_three_axis_positions(capture):
    bailing = AscendSFAMetadataBuilder.__new__(AscendSFAMetadataBuilder)
    bailing.bailing_rotary_emb = object()
    ordinary = AscendSFAMetadataBuilder.__new__(AscendSFAMetadataBuilder)
    other = SimpleNamespace()
    groups = []
    for name, builder in (("target", bailing), ("ordinary", ordinary), ("gdn", other), ("indexer.k_cache", other)):
        builder.build = lambda common_prefix_len, common_attn_metadata, **_: common_attn_metadata
        builder.build_for_cudagraph_capture = lambda common, **_: common
        # The draft shares the same actual Bailing RoPE, so step zero must
        # retain the complete target coordinates including image tokens.
        names = [name, "draft"] if name == "target" else [name]
        groups.append(SimpleNamespace(layer_names=names, get_metadata_builder=lambda _, b=builder: b))
    absolute = torch.tensor([40, 41, 60, 61])
    rotary = torch.tensor([[4, 5, 8, 9], [-2, 0, 3, -1], [2, -3, 0, 1]])
    slots = torch.arange(4).reshape(1, 4)
    with patch.object(attn_utils, "uses_turboquant_groups", return_value=False):
        metadata = attn_utils.build_attn_metadata(
            attn_groups=[groups],
            num_reqs=2,
            num_tokens=4,
            query_start_loc_gpu=torch.tensor([0, 2, 4], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 2, 4], dtype=torch.int32),
            max_query_len=2,
            seq_lens=torch.tensor([42, 62], dtype=torch.int32),
            max_seq_len=128,
            block_tables=[torch.zeros((2, 2), dtype=torch.int32)],
            slot_mappings=slots,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace()]),
            seq_lens_np=np.array([42, 62], dtype=np.int32),
            positions=absolute,
            rotary_positions=rotary,
            draft_layer_names={"draft"},
            for_cudagraph_capture=capture,
            skip_ring_state_update=False,
        )
    assert metadata["target"].copy_sfa_draft_index is None
    assert metadata["draft"].copy_sfa_draft_index == 0
    assert metadata["target"].positions is metadata["draft"].positions is rotary
    assert metadata["ordinary"].positions is metadata["gdn"].positions is absolute
    assert metadata["indexer.k_cache"].positions is absolute
    for common in metadata.values():
        torch.testing.assert_close(common.slot_mapping, slots[0])

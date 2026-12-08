# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tensor storage and runtime-width tests for hardware-aware decoding."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.worker.v2.spec_decode.adaptive_verification import adaptive_verification_gate_wrapper
from vllm_ascend.worker.v2.spec_decode.hardware_aware import (
    IndexedConfidenceBuffer,
    IndexedDraftTokenBuffer,
    PhysicalKDFlashMixin,
    PhysicalKDSparkMixin,
    PhysicalKProposerMixin,
    configured_capture_k,
    physical_k_scope,
)


def make_speculator():
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=5),
            additional_config={
                "dynamic_spec_config": {
                    "method": "dspark",
                    "physical_k": {"min_k": 2},
                }
            },
        ),
        num_speculative_steps=5,
        num_query_per_req=5,
        max_num_reqs=2,
        sample_from_anchor=True,
        sample_col=torch.arange(5).repeat(2),
        draft_token_confidence_probs=torch.zeros((2, 5)),
        _anchor_idx=torch.arange(2) * 5,
    )


def test_capture_widths_use_compact_config():
    assert configured_capture_k(make_speculator().vllm_config, 5) == (2, 3, 4, 5)


def test_capture_widths_clamp_minimum_to_maximum():
    config = make_speculator().vllm_config
    config.additional_config["dynamic_spec_config"]["physical_k"] = {"min_k": 8}
    assert configured_capture_k(config, 5) == (5,)


@pytest.mark.parametrize("legacy_api", [False, True])
def test_full_mode_forwards_av_factory_arguments(legacy_api):
    config = make_speculator().vllm_config
    calls = []

    def original_factory(**kwargs):
        calls.append(kwargs)
        return None

    kwargs = dict(
        enable_adaptive_verification=True,
        attn_groups=[],
        req_states=object(),
        query_start_loc=object(),
        num_bonus_tokens=1,
        max_total_logits=16,
    )
    if legacy_api:
        kwargs["attn_cg_support"] = object()
    else:
        kwargs.update(vllm_config=config, target_layer_names={"layer"}, copy_admitted_drafts_to_host=False)
    runner_module = SimpleNamespace(maybe_create_adaptive_verification_manager=original_factory)
    with adaptive_verification_gate_wrapper(runner_module, CUDAGraphMode.FULL, config):
        assert runner_module.maybe_create_adaptive_verification_manager(**kwargs) is None
    assert calls == [kwargs]
    assert runner_module.maybe_create_adaptive_verification_manager is original_factory


def test_native_propose_sees_active_layout_and_restores_it_on_error():
    class NativeProposer:
        def __init__(self, config, device):
            self.__dict__.update(vars(make_speculator()))
            self.vllm_config = config

        def propose(self, input_batch, *, marker):
            assert marker is input_batch
            assert self.num_speculative_steps == self.num_query_per_req == 2
            assert self.sample_col.tolist() == [0, 1, 0, 1]
            assert tuple(self.draft_token_confidence_probs.shape) == (2, 2)
            assert self._anchor_idx.tolist() == [0, 2]
            raise RuntimeError("proposal failed")

    class VariableWidth(PhysicalKProposerMixin, NativeProposer):
        pass

    speculator = VariableWidth(make_speculator().vllm_config, torch.device("cpu"))
    batch = SimpleNamespace(_vllm_ascend_physical_draft_k=2)
    with pytest.raises(RuntimeError, match="proposal failed"):
        speculator.propose(input_batch=batch, marker=batch)
    assert speculator.num_speculative_steps == speculator.num_query_per_req == 5
    assert tuple(speculator.draft_token_confidence_probs.shape) == (2, 5)


def test_noop_minimum_uses_ordinary_full_width_path():
    speculator = make_speculator()
    speculator.vllm_config.additional_config["dynamic_spec_config"]["physical_k"] = {"min_k": 5}
    batch = SimpleNamespace(_vllm_ascend_physical_draft_k=2)
    with physical_k_scope(speculator, batch) as active_k:
        assert active_k == 5
        assert speculator.num_speculative_steps == 5
        assert not hasattr(speculator, "_vllm_ascend_physical_k_buffers_initialized")


def test_preallocated_indices_are_reused():
    speculator = make_speculator()
    batch = SimpleNamespace(_vllm_ascend_physical_draft_k=2)
    with physical_k_scope(speculator, batch):
        pointers = (speculator.sample_col.data_ptr(), speculator._anchor_idx.data_ptr())
    with physical_k_scope(speculator, batch):
        assert (speculator.sample_col.data_ptr(), speculator._anchor_idx.data_ptr()) == pointers


def test_dflash_writes_only_active_prefix():
    class VariableWidthDFlash(PhysicalKDFlashMixin, DFlashSpeculator):
        pass

    speculator = VariableWidthDFlash.__new__(VariableWidthDFlash)
    speculator.__dict__.update(
        num_speculative_steps=4,
        sample_indices=torch.arange(8, dtype=torch.int64),
        sample_pos=torch.zeros(8, dtype=torch.int64),
        sample_idx_mapping=torch.zeros(8, dtype=torch.int32),
        temperature=torch.zeros(2),
        seeds=torch.zeros(2, dtype=torch.int64),
        sample_col=torch.arange(4, dtype=torch.int32).repeat(2),
        draft_logits=None,
        draft_tokens=torch.full((2, 5), -1, dtype=torch.int64),
        _run_model=lambda *args: torch.zeros((8, 1)),
        sample_draft=lambda *args, **kwargs: torch.arange(8, dtype=torch.int64),
    )
    speculator._generate_draft(
        num_reqs=2,
        num_tokens_padded=8,
        attn_metadata=None,
        slot_mappings=None,
        num_tokens_across_dp=None,
    )
    assert speculator.draft_tokens.tolist() == [[0, 1, 2, 3, -1], [4, 5, 6, 7, -1]]


def test_dspark_dense_sampler_sees_active_tensor_rows():
    class Native:
        def _sample_sequential(self, num_reqs, head_hidden):
            rows = self.draft_tokens[:num_reqs]
            assert rows.shape == (2, 3)
            rows[:, 1] = head_hidden

    class Speculator(PhysicalKDSparkMixin, Native):
        pass

    tokens = torch.full((3, 5), -1)
    proposer = Speculator.__new__(Speculator)
    proposer.num_speculative_steps = 3
    proposer._vllm_ascend_max_speculative_steps = 5
    proposer.draft_tokens = tokens
    proposer._physical_token_buffer = IndexedDraftTokenBuffer(tokens)
    proposer._draft_topk = None
    proposer._sample_sequential(2, torch.tensor([10, 20]))
    assert proposer.draft_tokens is tokens
    assert tokens.tolist() == [[-1, 10, -1, -1, -1], [-1, 20, -1, -1, -1], [-1] * 5]


@pytest.mark.parametrize("batch,active_k", [(0, 2), (1, 1), (4, 3), (16, 4)])
def test_indexed_writes_preserve_backing(batch, active_k):
    tokens = torch.full((16, 5), -1, dtype=torch.int64)
    confidence = torch.full((16, 5), -1.0)
    token_writer = IndexedDraftTokenBuffer(tokens)
    confidence_writer = IndexedConfidenceBuffer(confidence, active_k)
    values = torch.arange(batch * active_k).reshape(batch, active_k)
    for col in range(active_k):
        token_writer[:batch, col] = values[:, col]
    confidence_writer[:batch] = values.float()
    torch.testing.assert_close(tokens[:batch, :active_k], values)
    torch.testing.assert_close(confidence[:batch, :active_k], values.float())
    assert torch.all(tokens[:, active_k:] == -1)
    assert torch.all(confidence[:, active_k:] == -1)


def test_indexed_writers_reject_invalid_storage_and_indices():
    backing = torch.zeros(16, 5)
    with pytest.raises(ValueError, match="contiguous"):
        IndexedConfidenceBuffer(backing[:, :4], 4)
    with pytest.raises(ValueError, match="contiguous"):
        IndexedDraftTokenBuffer(backing[:, :4])
    writer = IndexedDraftTokenBuffer(backing)
    with pytest.raises(TypeError):
        writer[1:2, 0] = torch.zeros(1)
    with pytest.raises(IndexError):
        writer[:17, 0] = torch.zeros(17)

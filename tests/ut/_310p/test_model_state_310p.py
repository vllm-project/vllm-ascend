# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for 310P model-state classes."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType

from vllm_ascend._310p.worker.v2.model_state import (
    Ascend310PMambaHybridModelState,
    Ascend310PModelState,
)
from vllm_ascend._310p.worker.v2.sampler import Ascend310PSampler
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.worker.v2 import model_states
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


def test_310p_hybrid_postprocess_filters_padding_indices() -> None:
    state = object.__new__(Ascend310PMambaHybridModelState)
    state.num_accepted_tokens_gpu = torch.zeros(4, dtype=torch.int32)
    state._num_accepted_tokens_cpu = np.zeros(4, dtype=np.int32)
    state._align_mode = False
    state.prefix_caching = False
    state.recoverssm = None
    idx_mapping = torch.tensor([0, -1, 2], dtype=torch.int32)

    state.postprocess_state(idx_mapping, num_sampled=3)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, np.array([3, 0, 3, 0], dtype=np.int32))

    num_sampled = torch.tensor([2, 9, 4], dtype=torch.int32)
    state.postprocess_state(idx_mapping, num_sampled=num_sampled)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, np.array([2, 0, 4, 0], dtype=np.int32))


def test_310p_hybrid_model_state_initializes_full_upstream_contract() -> None:
    assert issubclass(Ascend310PMambaHybridModelState, AscendMambaHybridModelState)
    state = object.__new__(Ascend310PMambaHybridModelState)
    state.max_num_reqs = 4
    state._align_mode = False
    state.prefix_caching = False
    recover_state = object()
    config = object()
    model = object()
    encoder_cache = object()
    device = torch.device("cpu")

    def init_parent(self, *_args):
        self.recoverssm = recover_state

    with (
        patch.object(AscendMambaHybridModelState, "__init__", side_effect=init_parent, autospec=True) as parent_init,
        patch.object(Ascend310PMambaHybridModelState, "_replace_310p_rope_state") as replace_rope,
        # CPU-only UT never registers PrivateUse1 hooks, so the pinned
        # staging allocation must be disabled here.
        patch(
            "vllm_ascend._310p.worker.v2.model_state.is_pin_memory_available",
            return_value=False,
        ),
    ):
        Ascend310PMambaHybridModelState.__init__(state, config, model, encoder_cache, device)
    parent_init.assert_called_once_with(state, config, model, encoder_cache, device)
    replace_rope.assert_called_once_with(encoder_cache)
    assert state.recoverssm is recover_state
    assert isinstance(state._capture_seq_lens_by_ptr, dict)


def test_310p_hybrid_encoder_prepares_both_attention_groups() -> None:
    gdn_name = "language_model.model.layers.2.linear_attn"
    encoder_name = "language_model.model.layers.3.self_attn.attn"
    encoder = Mock(spec=Attention, attn_type=AttentionType.ENCODER_ONLY)
    config = SimpleNamespace(
        model_config=SimpleNamespace(is_hybrid=True, max_model_len=32),
        compilation_config=SimpleNamespace(static_forward_context={encoder_name: encoder}),
        num_speculative_tokens=0,
    )
    profile = get_hardware_profile(AscendDeviceType._310P)
    with patch.object(model_states, "get_current_hardware_profile", return_value=profile):
        cls = model_states._resolve_ascend_model_state_cls(config, torch.nn.Module())

    state = object.__new__(cls)
    state.vllm_config = config
    state.model_config = config.model_config
    state._dummy_block_table = torch.zeros((2, 1), dtype=torch.int32)
    state._dummy_slot_mapping = torch.zeros(5, dtype=torch.int64)
    builder = Mock()
    state.encoder_attn_groups = [SimpleNamespace(layer_names=[encoder_name], get_metadata_builder=lambda _: builder)]
    lengths = torch.tensor([2, 3], dtype=torch.int32)
    starts = torch.tensor([0, 2, 5], dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=5,
        is_prefilling_np=np.array([True, True]),
        num_scheduled_tokens=lengths.numpy(),
        query_start_loc=starts,
        query_start_loc_np=starts.numpy(),
        seq_lens=lengths,
        seq_lens_np=lengths.numpy(),
        seq_lens_cpu_upper_bound=lengths,
        positions=torch.tensor([0, 1, 0, 1, 2]),
        dcp_local_seq_lens=None,
        attn_state=None,
        mamba_prefill_checkpoints=None,
    )
    gdn = object()
    with patch("vllm_ascend._310p.worker.v2.model_state.build_attn_metadata", return_value={gdn_name: gdn}):
        metadata = state.prepare_attn(batch, CUDAGraphMode.NONE, (), torch.empty(0), [], Mock())

    assert metadata[encoder_name] is builder.build.return_value
    assert metadata[gdn_name] is gdn
    assert metadata is state.attn_metadata
    common = builder.build.call_args.kwargs["common_attn_metadata"]
    assert common.causal is False
    torch.testing.assert_close(common.query_start_loc_cpu, starts)


def test_model_state_uses_greedy_sampler() -> None:
    model_state = object.__new__(Ascend310PModelState)
    model_state.rope_state = None
    # AscendModelState.prepare_inputs probes the engram hook via self.model.
    model_state.model = SimpleNamespace()

    model_inputs = model_state.prepare_inputs(SimpleNamespace(), req_states=None)
    sampler, speculator = model_state.custom_sampler(object())

    assert model_inputs == {}
    assert isinstance(sampler, Ascend310PSampler)
    assert speculator is None


def test_model_state_refreshes_full_graph_seq_lens_buffers() -> None:
    model_state = object.__new__(Ascend310PModelState)
    model_state._capture_seq_lens_by_ptr = {}
    shared_capture_buffer = torch.full((4,), -1, dtype=torch.int32)
    second_capture_buffer = torch.full((3,), -1, dtype=torch.int32)

    model_state._record_capture_seq_lens(shared_capture_buffer[:2])
    model_state._record_capture_seq_lens(shared_capture_buffer)
    model_state._record_capture_seq_lens(second_capture_buffer)
    model_state._refresh_capture_seq_lens(torch.tensor([17, 9], dtype=torch.int32))

    torch.testing.assert_close(shared_capture_buffer, torch.tensor([17, 9, 0, 0], dtype=torch.int32))
    torch.testing.assert_close(second_capture_buffer, torch.tensor([17, 9, 0], dtype=torch.int32))


def test_model_state_only_refreshes_seq_lens_for_full_runtime() -> None:
    model_state = object.__new__(Ascend310PModelState)
    capture_seq_lens = torch.full((2,), -1, dtype=torch.int32)
    model_state._capture_seq_lens_by_ptr = {}
    capture_batch = SimpleNamespace(seq_lens=capture_seq_lens)
    input_batch = SimpleNamespace(seq_lens=torch.tensor([11, 12], dtype=torch.int32))

    with patch.object(AscendModelState, "prepare_attn", return_value={}):
        model_state.prepare_attn(
            capture_batch,
            CUDAGraphMode.NONE,
            (),
            object(),
            [],
            object(),
            for_capture=True,
        )
        model_state.prepare_attn(input_batch, CUDAGraphMode.PIECEWISE, (), object(), [], object())
        torch.testing.assert_close(capture_seq_lens, torch.full((2,), -1, dtype=torch.int32))

        model_state.prepare_attn(input_batch, CUDAGraphMode.FULL, (), object(), [], object())
        torch.testing.assert_close(capture_seq_lens, input_batch.seq_lens)

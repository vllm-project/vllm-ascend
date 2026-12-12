# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for 310P model-state classes."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.models.qwen4_exp.model_state import AscendQwen4Exp310ModelState
from vllm_ascend._310p.worker.v2.model_state import (
    Ascend310PMambaHybridModelState,
    Ascend310PModelState,
)
from vllm_ascend._310p.worker.v2.sampler import Ascend310PSampler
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


def test_qwen4_long_graph_uses_context_resolved_after_model_load():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32768))
    state._graph_arange = torch.arange(2048)
    state._graph_qsa = (torch.zeros(1, dtype=torch.long),)
    state._graph_long_qsa = None
    state._qsa_compress_ratio = 4

    # KV cache sizing can reduce the configured context before graph capture.
    state.vllm_config.model_config.max_model_len = 9473
    state._init_long_qsa_graph_inputs()

    assert state._graph_long_qsa is not None
    assert state._graph_long_qsa[3].shape == (9473,)
    assert state._graph_long_qsa[4].shape == (2368,)
    assert state._graph_group_columns[-1].item() == 2367


def test_qwen4_commits_only_gdn_state_when_a_verified_request_returns_to_plain_decode(monkeypatch):
    monkeypatch.setattr(Ascend310PMambaHybridModelState, "preprocess_state", lambda *args: None)
    monkeypatch.setattr(Ascend310PMambaHybridModelState, "mamba_prefix_caching", property(lambda _: False))
    state = object.__new__(AscendQwen4Exp310ModelState)
    gdn = Mock(spec=AscendGatedDeltaNetAttention310)
    gdn.conv_kernel_size = 4
    conv = torch.arange(88).reshape(11, 4, 2)
    ssm = torch.arange(11).reshape(11, 1)
    gdn.kv_cache = (conv, ssm)
    state.vllm_config = SimpleNamespace(
        num_speculative_tokens=1,
        compilation_config=SimpleNamespace(static_forward_context={"gdn": gdn, "ple": object()}),
    )
    state._num_accepted_tokens_cpu = np.array([2, 1, 2, 2, 2])
    blocks = np.array([[4, 2], [5, 8], [6, 1], [3, 7], [9, 10]])
    batch = SimpleNamespace(
        idx_mapping_np=np.array([2, 0, 3, 1, 4]),
        num_scheduled_tokens=np.array([1, 2, 1, 1, 1]),
        is_prefilling_np=np.array([False, False, True, False, False]),
        block_tables_np=(blocks,),
    )
    config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["gdn", "ple"])])
    expected_conv = conv.clone()
    expected_conv[4, :3] = conv[4, 1:]
    expected_conv[9, :3] = conv[9, 1:]
    expected_ssm = ssm.clone()
    expected_ssm[4] = ssm[2]
    expected_ssm[9] = ssm[10]
    state.preprocess_state(batch, (), config, torch.empty(0))
    torch.testing.assert_close(conv, expected_conv)
    torch.testing.assert_close(ssm, expected_ssm)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, [2, 1, 2, 2, 2])


def test_qwen4_ple_ngram_context_uses_accepted_host_tokens():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.ngram_context_len = 2
    state.ngram_eos_token_id = 99
    state.ngram_context = torch.full((4, 2), -1, dtype=torch.int32)
    batch = SimpleNamespace(
        pcp=None,
        num_reqs=3,
        idx_mapping_np=np.array([2, 0, 1], dtype=np.int32),
        num_computed_tokens_np=np.array([3, 1, 0], dtype=np.int32),
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(
            cpu=torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]], dtype=torch.int32)
        )
    )

    context = state._prepare_ngram_context(batch, req_states)

    assert context is state.ngram_context
    assert context.tolist() == [[31, 32], [99, 10], [99, 99], [99, 99]]

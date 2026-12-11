# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.states import RequestState

from vllm_ascend.worker.v2.states import AscendFusedRequestState, AscendRequestState


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("is_release", [False, True])
def test_request_state_preserves_dense_history_option(dense, is_release):
    """Forward dense history only on the main compatibility lane."""
    counts = np.zeros(2, dtype=np.int32)

    # Use strict signatures so passing the new option to the old API fails.
    def legacy_parent_init(
        self, max_num_reqs, max_model_len, max_num_batched_tokens, num_speculative_steps, vocab_size, device
    ):
        self.num_computed_tokens_np = counts

    dense_options = []

    def current_parent_init(
        self,
        max_num_reqs,
        max_model_len,
        max_num_batched_tokens,
        num_speculative_steps,
        vocab_size,
        device,
        use_dense_all_token_ids=False,
    ):
        self.num_computed_tokens_np = counts
        dense_options.append(use_dense_all_token_ids)

    parent_init = legacy_parent_init if is_release else current_parent_init
    with (
        patch.object(RequestState, "__init__", parent_init),
        patch("vllm_ascend.worker.v2.states.vllm_version_is", return_value=is_release) as version_is,
    ):
        state = AscendRequestState(2, 32, 8, 3, 16, torch.device("cpu"), use_dense_all_token_ids=dense)
    version_is.assert_called_once_with("0.31.0")
    if not is_release:
        assert dense_options == [dense]
    state.num_computed_tokens_cpu[0] = 7
    assert counts[0] == 7


def test_request_state_commits_lengths_and_token_history():
    def parent_init(self, max_num_reqs, max_model_len, *args, **kwargs):
        self.device = torch.device("cpu")
        self.max_num_reqs = max_num_reqs
        self.num_computed_tokens_np = np.zeros(max_num_reqs, dtype=np.int32)
        self.prompt_len = Mock()
        self.prefill_len = Mock()
        self.total_len = SimpleNamespace(gpu=torch.zeros(max_num_reqs, dtype=torch.int32), apply_write=Mock())
        self.all_token_ids = SimpleNamespace(
            gpu=torch.zeros((max_num_reqs, max_model_len), dtype=torch.int32), apply_write=Mock()
        )
        self.num_computed_tokens = SimpleNamespace(gpu=torch.zeros(max_num_reqs, dtype=torch.int32), apply_write=Mock())

    with (
        patch.object(RequestState, "__init__", parent_init),
        patch("vllm_ascend.worker.v2.states.vllm_version_is", return_value=False),
    ):
        state = AscendRequestState(2, 32, 8, 0, 16, torch.device("cpu"))
        state.apply_staged_writes()

    state.prompt_len.copy_to_uva.assert_called_once_with()
    state.prefill_len.copy_to_uva.assert_called_once_with()
    tables = (state.total_len, state.all_token_ids, state.num_computed_tokens)
    for table in tables:
        table.apply_write.assert_called_once_with()


def test_fused_request_state_uploads_one_buffer_with_resumed_tokens(monkeypatch):
    from vllm.v1.worker.gpu import buffer_utils

    class HostBuffer:
        def __init__(self, size, dtype):
            self.cpu = torch.zeros(size, dtype=dtype)
            self.np = self.cpu.numpy()

        def uva(self, n=None):
            return self.cpu[:n]

    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(buffer_utils, "NonUvaBuffer", HostBuffer)
    monkeypatch.setattr("vllm_ascend.worker.v2.states.vllm_version_is", lambda _: False)
    copies = Mock(side_effect=lambda data, **kwargs: torch.from_numpy(data).clone())
    monkeypatch.setattr("vllm_ascend.worker.v2.states.async_tensor_h2d", copies)
    buffers = {}

    class ApplyWrites:
        def __getitem__(self, grid):
            def execute(ptrs, strides, indices, starts, contents, ends, groups, **kwargs):
                assert kwargs["MULTI_GROUP"]
                assert all(view.data_ptr() % 16 == 0 for view in (indices, starts, contents, ends, groups))
                previous = 0
                for i in range(grid[0]):
                    group = int(groups[i])
                    target = buffers[int(ptrs[group])].view(-1)
                    offset = int(indices[i]) * int(strides[group]) + int(starts[i])
                    end = int(ends[i])
                    target[offset : offset + end - previous].copy_(contents[previous:end])
                    previous = end

            return execute

    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", ApplyWrites())
    state = AscendFusedRequestState(4, 8192, 64, 0, 128, torch.device("cpu"))
    targets = (state.total_len, state.all_token_ids, state.num_computed_tokens, state.prompt_len, state.prefill_len)
    buffers.update((item.gpu.data_ptr(), item.gpu) for item in targets)
    state.apply_staged_writes()
    copies.assert_not_called()
    state.add_request("new", 3, [7, 8, 9], 0, 4)
    state.add_request("resumed", 8000, [6] * 8192, 8010, 8)
    state.apply_staged_writes()
    assert copies.call_count == 1
    for key, prompt, tokens, computed in (("new", 3, [7, 8, 9], 0), ("resumed", 8000, [6] * 8192, 8010)):
        idx = state.req_id_to_index[key]
        assert state.prompt_len.gpu[idx] == state.prompt_len.np[idx] == prompt
        assert state.prefill_len.gpu[idx] == state.prefill_len.np[idx] == len(tokens)
        assert state.total_len.gpu[idx] == len(tokens)
        assert state.num_computed_tokens.gpu[idx] == computed
        assert state.all_token_ids.gpu[idx, : len(tokens)].tolist() == tokens
    slot = state.remove_request("resumed")
    state.add_request("reused", 2, [2, 4, 6], 2, 1)
    assert state.req_id_to_index["reused"] == slot
    state.apply_staged_writes()
    state.apply_staged_writes()
    assert copies.call_count == 2
    assert state.prompt_len.gpu[slot] == 2
    assert state.prefill_len.gpu[slot] == state.total_len.gpu[slot] == 3
    assert state.num_computed_tokens.gpu[slot] == 2
    assert state.all_token_ids.gpu[slot, :3].tolist() == [2, 4, 6]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import array
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.states import RequestState

from vllm_ascend.worker.v2.states import AscendFusedRequestState, AscendRequestState


@pytest.mark.parametrize("dense", [False, True])
def test_request_state_preserves_dense_history_option(dense):
    """Forward the dense history option to the upstream request state."""
    counts = np.zeros(2, dtype=np.int32)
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

    with patch.object(RequestState, "__init__", current_parent_init):
        state = AscendRequestState(2, 32, 8, 3, 16, torch.device("cpu"), use_dense_all_token_ids=dense)
    assert dense_options == [dense]
    state.num_computed_tokens_cpu[0] = 7
    assert counts[0] == 7


@pytest.fixture
def fused_state_factory(monkeypatch):
    from vllm.v1.worker.gpu import buffer_utils

    class HostBuffer:
        def __init__(self, size, dtype):
            self.cpu = torch.zeros(size, dtype=dtype)
            self.np = self.cpu.numpy()

        def uva(self, n=None):
            return self.cpu[:n]

    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(buffer_utils, "NonUvaBuffer", HostBuffer)
    copies = Mock(side_effect=lambda data, **kwargs: torch.from_numpy(data).clone())
    monkeypatch.setattr("vllm_ascend.worker.v2.states.async_tensor_h2d", copies)
    buffers: dict[int, torch.Tensor] = {}

    class ApplyWrites:
        def __getitem__(self, grid):
            assert grid[0] * grid[1] <= 65535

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

    def make_state(max_reqs, max_length, budget):
        state = AscendFusedRequestState(max_reqs, max_length, budget, 0, 128, torch.device("cpu"))
        targets = (state.total_len, state.all_token_ids, state.num_computed_tokens, state.prompt_len, state.prefill_len)
        buffers.update((item.gpu.data_ptr(), item.gpu) for item in targets)
        return state, copies

    return make_state


def test_fused_request_state_uploads_one_buffer_with_resumed_tokens(fused_state_factory):
    state, copies = fused_state_factory(4, 8192, 64)
    state.apply_staged_writes()
    copies.assert_not_called()
    state.add_request("new", 3, [7, 8, 9], 0, 4)
    state.add_request("resumed", 8000, [6] * 8192, 8010, 8)
    # Custom logits processors read the CPU views before the packed upload.
    resumed = state.req_id_to_index["resumed"]
    assert state.prompt_len.cpu[resumed] == 8000
    assert state.prefill_len.cpu[resumed] == 8192
    assert state.prompt_len.dtype == state.prefill_len.dtype == torch.int32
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

    # Upstream now retains array/NumPy chunks alongside ordinary list writes.
    state.all_token_ids.stage_write(slot, 3, np.array([8, 10], dtype=np.int64))
    state.all_token_ids.stage_write(slot, 5, [12])
    state.all_token_ids.stage_write(slot, 6, array.array("i", [14, 16]))
    state.apply_staged_writes()
    assert state.all_token_ids.gpu[slot, :8].tolist() == [2, 4, 6, 8, 10, 12, 14, 16]
    assert copies.call_count == 3
    assert all(not table._staged_chunks() for table in state._fused_tables)


def test_fused_upload_splits_oversized_grids_and_rebases_payload(fused_state_factory):
    # 5 x 256 descriptors and one 64-block prompt exceed a flat 65535 grid.
    # Force an unaligned payload boundary between the two launches.
    state, copies = fused_state_factory(256, 65537, 8192)
    for i in range(255):
        state.add_request(str(i), 1, [i % 128], 0, 1)
    state.add_request("long", 65536, [37] * 65536, 0, 1)
    state.apply_staged_writes()
    assert copies.call_count == 2
    idx = state.req_id_to_index["long"]
    assert state.prompt_len.gpu[idx] == state.prefill_len.gpu[idx] == 65536
    assert state.all_token_ids.gpu[idx, 65535] == 37
    assert torch.equal(state.prompt_len.gpu, state.prompt_len.cpu)
    assert torch.equal(state.prefill_len.gpu, state.prefill_len.cpu)

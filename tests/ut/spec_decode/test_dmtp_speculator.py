# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

if find_spec("vllm.v1.worker.gpu.spec_decode.dmtp") is None:
    pytest.skip("Requires upstream DMTP support from vLLM #71185", allow_module_level=True)

from vllm.v1.worker.gpu.spec_decode.dmtp import speculator as upstream  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NativeMTP  # noqa: E402

from vllm_ascend.worker.v2.spec_decode.dmtp import speculator as dmtp  # noqa: E402


def _spec_and_batch():
    spec = dmtp.AscendDMTPSpeculator.__new__(dmtp.AscendDMTPSpeculator)
    spec.num_query_per_req = 8
    model = torch.nn.Linear(1, 1, bias=False)
    model.config = SimpleNamespace(hidden_size=1)
    spec.native_mtp = NativeMTP(model, {"native.attn"}, 4, 32)
    spec.native_cudagraph_manager = Mock()
    spec.native_cudagraph_manager.dispatch.return_value = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, num_reqs=2, num_tokens=16
    )
    offsets = np.array([0, 8], dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=2,
        num_tokens=8,
        num_tokens_after_padding=16,
        idx_mapping=torch.tensor([1]),
        input_ids=torch.arange(40, 48),
        positions=torch.arange(3, 11),
        query_start_loc_np=offsets,
        query_start_loc=torch.from_numpy(offsets),
    )
    return spec, batch


@pytest.mark.parametrize("rejected", range(8))
def test_native_replay_selects_verified_rows_and_clears_padding(rejected):
    spec, batch = _spec_and_batch()
    native = spec.native_mtp
    # Simulate a request slot retained from a larger graph bucket.
    native.last_indices[1] = 31
    width = 8 - rejected
    spec._advance_native(
        batch,
        torch.arange(8)[:, None].float(),
        torch.tensor([width]),
        torch.tensor([rejected]),
        torch.tensor([[22], [77]]),
        torch.tensor([[0, 0]]),
    )
    manager = spec.native_cudagraph_manager
    manager.dispatch.assert_called_once_with(1, 8, uniform_token_count=8, num_active_loras=0)
    manager.run_fullgraph.assert_called_once_with(manager.dispatch.return_value)
    assert native.input_ids[:width].tolist() == list(range(41, 40 + width)) + [77]
    assert native.positions[:width].tolist() == list(range(4, 4 + width))
    assert native.last_indices[:2].tolist() == [width - 1, 0]


@pytest.mark.parametrize(
    "mode, padded_reqs, padded_tokens",
    [
        (CUDAGraphMode.NONE, 2, 16),
        (CUDAGraphMode.FULL, 1, 16),
        (CUDAGraphMode.FULL, 2, 8),
    ],
)
def test_native_uses_managed_eager_path_for_unmatched_layout(monkeypatch, mode, padded_reqs, padded_tokens):
    spec, batch = _spec_and_batch()
    batch.num_reqs_after_padding = padded_reqs
    batch.num_tokens_after_padding = padded_tokens
    spec.native_cudagraph_manager.dispatch.return_value.cg_mode = mode
    eager = Mock()
    monkeypatch.setattr(upstream.DMTPSpeculator, "_advance_native", eager)
    args = (batch, torch.zeros(8, 1), torch.ones(1), torch.zeros(1), torch.ones(2, 1), torch.zeros(1, 2))
    spec._advance_native(*args)
    eager.assert_called_once_with(*args)
    spec.native_cudagraph_manager.run_fullgraph.assert_not_called()


def test_generation_conditions_second_row_and_follows_only_six_edges(monkeypatch):
    spec = dmtp.AscendDMTPSpeculator.__new__(dmtp.AscendDMTPSpeculator)
    spec.num_query_per_req = 8
    spec.hidden_size = 1
    spec.top_k = 2
    spec._t1 = torch.tensor([55, 66])
    spec._t1_hidden = torch.tensor([[10.0], [20.0]])
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.tensor([12] + [999] * 7 + [34] + [999] * 7),
        positions=torch.arange(16),
        is_padding=torch.zeros(16, dtype=torch.bool),
    )
    spec.draft_tokens = torch.empty(2, 7, dtype=torch.long)
    spec.vllm_config = None
    monkeypatch.setattr(upstream, "set_forward_context", lambda *args, **kwargs: nullcontext())

    class Draft:
        def embed_dmtp_inputs(self, ids, mtp_hidden):
            assert ids.tolist() == [12, 55] + [999] * 6 + [34, 66] + [999] * 6
            assert torch.equal(mtp_hidden, spec._t1_hidden)
            return torch.arange(16).reshape(16, 1).float()

        def __call__(self, input_ids, positions, inputs_embeds):
            return inputs_embeds

        def compute_candidates(self, hidden):
            assert hidden[:, 0].tolist() == [2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15]
            ids = hidden.long() * 10 + torch.tensor([0, 1])
            return ids, torch.zeros_like(ids).float()

        def candidate_selector(self, ids, unary, hidden, anchors):
            assert anchors.tolist() == [55, 66]
            # After predecessor rank 0 choose rank 1, and vice versa.
            return torch.tensor([[1.0, 2.0], [2.0, 1.0]]).expand(2, 6, 2, 2)

    spec.model = Draft()
    spec.model.model = spec.model
    spec._generate_draft(2, 16, {}, {}, None, None)
    assert spec.draft_tokens.tolist() == [[55, 21, 30, 41, 50, 61, 70], [66, 101, 110, 121, 130, 141, 150]]

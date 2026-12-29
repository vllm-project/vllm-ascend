# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker.v2.spec_decode.standalone_ar import speculator as module


@pytest.mark.parametrize("step", [0, 1, 2])
@pytest.mark.parametrize("target_bounds", [[7, 31], [63, 64]])
def test_correction_token_is_counted_once_in_standalone_attention(step, target_bounds):
    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    speculator.expanded_positions = torch.arange(8)
    speculator.input_buffers = SimpleNamespace(positions=torch.arange(2))
    speculator.draft_is_prefilling = torch.tensor([True, False])
    speculator.vllm_config = SimpleNamespace(parallel_config=object(), model_config=SimpleNamespace(max_model_len=64))
    target = torch.tensor(target_bounds, dtype=torch.int32)
    # #60989's main propose includes the correction before builder dispatch.
    incoming = target + 1
    original = incoming.clone()
    qsl = np.array([0, 3, 8], dtype=np.int32)
    desc, slots, metadata = object(), torch.arange(8), {"draft": object()}

    with (
        patch.object(module, "build_attn_metadata_wrapper", return_value=nullcontext()),
        patch.object(module, "build_attn_metadata_factory", return_value=nullcontext()) as factory,
        patch.object(module.StandaloneARSpeculator, "_build_attn_metadata", return_value=metadata) as parent,
    ):
        actual = speculator._build_attn_metadata(2, desc, qsl, incoming, step, slot_mappings=slots)

    expected = incoming
    assert actual is metadata
    torch.testing.assert_close(parent.call_args.args[3], expected)
    torch.testing.assert_close(incoming, original)
    torch.testing.assert_close(target, torch.tensor(target_bounds, dtype=torch.int32))
    assert parent.call_args.args[0] == 2
    assert parent.call_args.args[1] is desc
    assert parent.call_args.args[2] is qsl
    assert parent.call_args.args[4] == step
    assert parent.call_args.args[7] is slots
    expected_positions = speculator.expanded_positions if step == 0 else speculator.input_buffers.positions
    assert factory.call_args.args[0] is expected_positions
    assert factory.call_args.args[1] == 8


def test_init_replaces_input_buffers_with_ascend_buffers():
    from vllm.v1.worker.gpu.input_batch import InputBuffers

    from vllm_ascend.worker.v2.input_batch import AscendInputBuffers

    def fake_parent_init(self, vllm_config, device):
        self.max_num_reqs = 4
        self.max_num_tokens = 16
        self.input_buffers = InputBuffers(4, 16, device)

    device = torch.device("cpu")
    with patch.object(module.StandaloneARSpeculator, "__init__", fake_parent_init):
        speculator = module.AscendStandaloneARSpeculator(vllm_config=SimpleNamespace(), device=device)

    assert isinstance(speculator.input_buffers, AscendInputBuffers)
    assert speculator.input_buffers.max_num_reqs == 4
    assert speculator.input_buffers.max_num_tokens == 16
    assert speculator.input_buffers.device == device
    # AscendInputBuffers reserves one extra padding slot and exposes CPU mirrors.
    assert speculator.input_buffers.query_start_loc.shape == (6,)
    assert speculator.input_buffers.seq_lens_np.shape == (4,)
    assert speculator.input_buffers.dummy_num_tokens is None


@pytest.mark.parametrize(
    ("mode", "enforce_eager", "expected_prefill_mode", "expected_decode_mode"),
    [
        (CUDAGraphMode.FULL, False, CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY),
        (
            CUDAGraphMode.FULL_DECODE_ONLY,
            False,
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ),
        (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            False,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ),
        (CUDAGraphMode.NONE, False, CUDAGraphMode.NONE, CUDAGraphMode.NONE),
        (CUDAGraphMode.FULL, True, CUDAGraphMode.NONE, CUDAGraphMode.NONE),
    ],
)
def test_init_cudagraph_manager_uses_upstream_speculator_manager(
    mode, enforce_eager, expected_prefill_mode, expected_decode_mode
):
    created = []

    class FakeManager:
        def __init__(
            self,
            vllm_config,
            device,
            cudagraph_mode,
            query_lens=None,
            varlen_decode=False,
            decode_query_lens=None,
            decode_request_sizes=None,
        ):
            self.vllm_config = vllm_config
            self.device = device
            self.cudagraph_mode = cudagraph_mode
            self.query_lens = query_lens
            self.varlen_decode = varlen_decode
            self.decode_query_lens = decode_query_lens
            self.decode_request_sizes = decode_request_sizes
            created.append(self)

    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    speculator.vllm_config = SimpleNamespace(
        get_decode_cudagraph_query_lens=lambda n: [1, 2],
        get_draft_decode_cudagraph_request_sizes=lambda: [1, 2],
    )
    speculator.device = torch.device("cpu")
    speculator.num_speculative_steps = 4
    speculator.enable_adaptive_verification = False
    speculator.max_num_reqs = 4
    speculator.speculative_config = SimpleNamespace(enforce_eager=enforce_eager)

    with (
        patch.object(module, "SpeculatorCudaGraphManager", FakeManager),
        patch(
            "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator.SpeculatorCudaGraphManager",
            side_effect=AssertionError("Ascend target-dependent AR manager must not be used"),
        ),
    ):
        speculator.init_cudagraph_manager(mode)

    assert len(created) == 2
    prefill_manager, decode_manager = created
    assert prefill_manager.cudagraph_mode == expected_prefill_mode
    assert prefill_manager.varlen_decode is False
    assert decode_manager.cudagraph_mode == expected_decode_mode
    assert decode_manager.decode_query_lens == {1: 4}
    assert speculator.prefill_cudagraph_manager is prefill_manager
    assert speculator.decode_cudagraph_manager is decode_manager

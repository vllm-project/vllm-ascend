# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    MultiModuleMTPSpeculator,
)

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp import speculator as speculator_module
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator import (
    AscendMultiModuleMTPSpeculator,
)


def _make_speculator(**attrs):
    """Build a speculator without running the heavy upstream __init__."""
    speculator = AscendMultiModuleMTPSpeculator.__new__(AscendMultiModuleMTPSpeculator)
    for name, value in attrs.items():
        setattr(speculator, name, value)
    return speculator


@pytest.mark.parametrize(
    "mode,expected_mode",
    [
        (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_DECODE_ONLY),
        (CUDAGraphMode.NONE, CUDAGraphMode.NONE),
        (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY),
    ],
)
@pytest.mark.parametrize("query_len", [4, 1])
def test_init_cudagraph_manager_uses_target_query_shapes(mode, expected_mode, query_len):
    query_shapes = {query_len: 8}
    config = SimpleNamespace(
        uniform_decode_query_len=query_len,
        get_decode_cudagraph_query_lens=MagicMock(return_value=query_shapes),
    )
    speculator = _make_speculator(
        vllm_config=config,
        device="cpu",
        num_speculative_steps=3,
        speculative_config=SimpleNamespace(enforce_eager=False),
        update_stream=object(),
        attn_groups=[],
    )

    with (
        patch.object(speculator_module, "AutoRegressiveAclGraphManager") as mock_manager,
        patch.object(speculator_module, "_get_graph_update_backend") as mock_backend,
    ):
        speculator.init_cudagraph_manager(mode)

    mock_manager.assert_called_once_with(config, "cpu", expected_mode, query_shapes, is_draft_model_prefill=True)
    config.get_decode_cudagraph_query_lens.assert_called_once_with(query_len)
    assert mock_manager.call_args.args[3] is query_shapes
    assert speculator.cudagraph_manager is mock_manager.return_value
    assert speculator.cudagraph_manager.speculator is speculator
    assert speculator.cudagraph_manager.update_stream is speculator.update_stream
    mock_backend.assert_called_once_with(speculator.attn_groups)
    assert speculator.attn_backend is mock_backend.return_value


@pytest.mark.parametrize(
    "any_prefilling,expected_state",
    [
        (True, AscendAttentionState.ChunkedPrefill),
        (False, AscendAttentionState.DecodeOnly),
    ],
)
def test_build_attn_metadata_selects_state_by_prefill(any_prefilling, expected_state):
    """Prefill-shaped windows build as ChunkedPrefill, decode as DecodeOnly."""
    is_prefilling_np: np.ndarray = np.zeros(4, dtype=bool)
    is_prefilling_np[0] = any_prefilling
    input_batch = MagicMock(spec=AscendInputBatch)
    input_batch.is_prefilling_np = is_prefilling_np
    positions = torch.zeros(4)
    speculator = _make_speculator(
        input_batch=input_batch,
        input_buffers=SimpleNamespace(positions=positions),
        vllm_config=SimpleNamespace(parallel_config=object()),
    )
    speculator.draft_attn_layer_names = {"layer"}
    batch_desc = SimpleNamespace(num_tokens=16, cg_mode=CUDAGraphMode.FULL)
    query_start_loc_np = np.array([0, 4, 8], dtype=np.int32)
    seq_lens_cpu_upper_bound = torch.arange(8, dtype=torch.int32)

    with (
        patch.object(speculator_module, "build_attn_metadata_factory", return_value=nullcontext()) as mock_factory,
        patch.object(
            MultiModuleMTPSpeculator, "_build_attn_metadata", return_value={"layer": "metadata"}
        ) as mock_parent,
    ):
        result = speculator._build_attn_metadata(2, batch_desc, query_start_loc_np, seq_lens_cpu_upper_bound, 0)

    assert result is mock_parent.return_value
    assert speculator.draft_graph_replay_metadata == {"layer": result["layer"]}
    # The Ascend factory receives the prefill flags, the exact per-request
    # CPU lengths and the selected attention state.
    factory_args, factory_kwargs = mock_factory.call_args
    assert factory_args[0] is positions
    assert factory_args[1] == 16
    torch.testing.assert_close(factory_args[2], torch.from_numpy(is_prefilling_np))
    torch.testing.assert_close(factory_kwargs["seq_lens_cpu"], seq_lens_cpu_upper_bound[:2])
    assert factory_kwargs["attn_state"] == expected_state
    # All builder arguments pass through to the upstream implementation.
    mock_parent.assert_called_once_with(
        2, batch_desc, query_start_loc_np, seq_lens_cpu_upper_bound, 0, True, None, None
    )


def test_propose_clears_and_refreshes_replay_metadata():
    """Each proposal publishes its own first build, without a replay rebuild."""
    speculator = _make_speculator(
        draft_attn_layer_names={"draft"},
        input_buffers=SimpleNamespace(positions=torch.zeros(4)),
        vllm_config=SimpleNamespace(parallel_config=object()),
    )
    speculator.draft_graph_replay_metadata = {"draft": object()}
    batches = [MagicMock(spec=AscendInputBatch) for _ in range(2)]
    for batch in batches:
        batch.is_prefilling_np = np.array([False, False])
    metadata = [{"draft": object(), "target": object()} for _ in batches]
    parent_module = "vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator"

    def upstream_propose(batch):
        assert speculator.input_batch is batch
        assert speculator.draft_graph_replay_metadata is None
        speculator._build_attn_metadata(
            2,
            SimpleNamespace(num_tokens=4, cg_mode=CUDAGraphMode.FULL),
            np.array([0, 2, 4], dtype=np.int32),
            torch.tensor([10, 20]),
            0,
        )
        return batch

    with (
        patch(parent_module + ".build_attn_metadata_wrapper", return_value=nullcontext()),
        patch(parent_module + ".torch_gather_wrapper", return_value=nullcontext()),
        patch(parent_module + ".build_attn_metadata_factory", return_value=nullcontext()),
        patch.object(MultiModuleMTPSpeculator, "_build_attn_metadata", side_effect=metadata) as build,
        patch.object(MultiModuleMTPSpeculator, "propose", side_effect=upstream_propose),
    ):
        for batch, built in zip(batches, metadata):
            assert speculator.propose(batch) is batch
            assert speculator.draft_graph_replay_metadata == {"draft": built["draft"]}
    assert build.call_count == 2

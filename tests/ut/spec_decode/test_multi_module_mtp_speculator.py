# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import speculator as upstream
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    MultiModuleMTPSpeculator,
)
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.worker.draft_metadata_utils import draft_config
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp import speculator as speculator_module
from vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator import (
    AscendMultiModuleMTPSpeculator,
)


@pytest.fixture
def speculator(monkeypatch):
    return AscendMultiModuleMTPSpeculator(draft_config(monkeypatch), torch.device("cpu"))


@pytest.mark.parametrize(
    "mode,expected_mode",
    [
        (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_DECODE_ONLY),
        (CUDAGraphMode.NONE, CUDAGraphMode.NONE),
        (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY),
    ],
)
@pytest.mark.parametrize("query_len", [4, 1])
def test_init_cudagraph_manager_uses_target_query_shapes(speculator, mode, expected_mode, query_len):
    query_shapes = {query_len: 8}
    config = speculator.vllm_config
    config.uniform_decode_query_len = query_len
    config.get_decode_cudagraph_query_lens = MagicMock(return_value=query_shapes)
    speculator.update_stream = object()
    speculator.attn_groups = []

    with (
        patch.object(speculator_module, "AutoRegressiveAclGraphManager") as mock_manager,
        patch.object(speculator_module, "_get_graph_update_backend") as mock_backend,
    ):
        speculator.init_cudagraph_manager(mode)

    mock_manager.assert_called_once_with(
        config, speculator.device, expected_mode, query_shapes, is_draft_model_prefill=True
    )
    config.get_decode_cudagraph_query_lens.assert_called_once_with(query_len)
    assert mock_manager.call_args.args[3] is query_shapes
    assert speculator.cudagraph_manager is mock_manager.return_value
    assert speculator.cudagraph_manager.speculator is speculator
    assert speculator.cudagraph_manager.update_stream is speculator.update_stream
    mock_backend.assert_called_once_with(speculator.attn_groups)
    assert speculator.attn_backend is mock_backend.return_value


@pytest.mark.parametrize(
    "any_prefilling,expected_state,graph_reqs,graph_tokens",
    [
        (True, AscendAttentionState.ChunkedPrefill, 2, 8),
        (False, AscendAttentionState.DecodeOnly, 4, 16),
    ],
)
def test_build_attn_metadata_selects_state_by_prefill(
    speculator, monkeypatch, any_prefilling, expected_state, graph_reqs, graph_tokens
):
    """The build hook must work even without a proposal-wide override."""

    class RecordingBuilder:
        def build(self, common_prefix_len, common_attn_metadata):
            return common_attn_metadata

    monkeypatch.setattr("vllm_ascend.worker.v2.input_batch.update_cos_sin", lambda _: None)
    batch = AscendInputBatch.make_dummy(2, 8, speculator.input_buffers)
    batch.is_prefilling_np[:] = [any_prefilling, False]
    speculator.input_batch = batch
    speculator.draft_attn_layer_names = {"draft"}
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros((4, 1), dtype=torch.int32)],
        slot_mappings=torch.zeros((1, 16), dtype=torch.int64),
    )
    speculator.kv_cache_config = KVCacheConfig(1, [], [KVCacheGroup({}, FullAttentionManager.config(), 16)])
    group = AttentionGroup(
        backend=AscendAttentionBackend,
        layer_names=["draft", "target"],
        kv_cache_spec=cast(Any, object()),
        kv_cache_group_id=0,
        metadata_builders=[cast(Any, RecordingBuilder())],
    )
    speculator.attn_groups = [[group]]
    # FULL replay pads positions to the graph size, while CPU lengths cover only the two real requests.
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=graph_tokens, num_reqs=graph_reqs)
    bounds = torch.tensor([9, 13, 0, 0], dtype=torch.int32)
    original = upstream.build_attn_metadata
    result = speculator._build_attn_metadata(2, desc, batch.query_start_loc_np, bounds, 0)

    assert upstream.build_attn_metadata is original
    assert set(result) == {"draft", "target"}
    assert speculator.draft_graph_replay_metadata == {"draft": result["draft"]}
    common = result["draft"]
    assert common.attn_state == expected_state
    assert common.is_prefilling.tolist() == [any_prefilling, False]
    torch.testing.assert_close(common.seq_lens_cpu, bounds[:2])
    assert common.positions.shape == (graph_tokens,)
    assert common.positions.data_ptr() == speculator.input_buffers.positions.data_ptr()


def test_propose_clears_stale_metadata_before_parent(speculator):
    """A new proposal clears the previous batch's cache without rebinding the builder."""
    speculator.draft_graph_replay_metadata = {"previous": object()}
    batch, result = object(), object()
    original = upstream.build_attn_metadata

    def parent_propose(input_batch):
        assert upstream.build_attn_metadata is original
        assert speculator.input_batch is input_batch is batch
        assert speculator.draft_graph_replay_metadata is None
        return result

    with patch.object(MultiModuleMTPSpeculator, "propose", side_effect=parent_propose):
        assert speculator.propose(batch) is result

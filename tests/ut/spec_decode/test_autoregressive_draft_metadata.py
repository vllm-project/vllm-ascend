# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""The ordinary draft builder must retain the padded graph's block tables."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


def test_gqa_draft_block_table_matches_padded_batch():
    """Connect the real upstream uniform layout to Ascend's update and cache."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.attn_architecture = "GQA"
    speculator.use_dcp = False
    speculator.dcp_size = 1
    speculator.supports_decode_metadata_update = False
    speculator.input_batch = object()
    speculator.model_state = object()
    speculator._sparse_kv_offload_metadata = SimpleNamespace(build_kwargs=MagicMock(return_value=None))
    speculator.draft_vllm_config = SimpleNamespace(parallel_config=object())
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=100))
    speculator.draft_max_seq_len = 100
    speculator.arange_np = np.arange(5, dtype=np.int32)
    speculator.draft_is_prefilling = torch.zeros(4, dtype=torch.bool)
    speculator.attn_groups = []
    speculator.kv_cache_config = object()
    block_table = torch.arange(20, dtype=torch.int32).reshape(4, 5)
    slots = torch.zeros(1, 4, dtype=torch.int64)
    speculator.block_tables = SimpleNamespace(input_block_tables=[block_table], slot_mappings=slots)
    speculator.input_buffers = SimpleNamespace(
        query_start_loc=torch.arange(5, dtype=torch.int32),
        seq_lens=torch.tensor([15, 0, 0, 0], dtype=torch.int32),
        positions=torch.zeros(4, dtype=torch.int64),
    )
    lengths = torch.tensor([14, 77, 88, 99], dtype=torch.int32)
    speculator._get_seq_lens_cpu = MagicMock(return_value=lengths)
    built = []

    def backend_builder(**kwargs):
        assert kwargs["num_reqs"] == 4
        assert kwargs["num_tokens"] == 4
        assert kwargs["block_tables"][0].shape == (4, 5)
        assert kwargs["query_start_loc_cpu"].tolist() == [0, 1, 1, 1, 1]
        metadata = SimpleNamespace(
            block_tables=kwargs["block_tables"][0], seq_lens_cpu=kwargs["seq_lens_cpu_upper_bound"]
        )
        built.append(metadata)
        return {"draft": metadata}

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_wrapper",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_factory",
            return_value=nullcontext(),
        ),
        patch("vllm.v1.worker.gpu.spec_decode.speculator.build_attn_metadata", side_effect=backend_builder),
    ):
        desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_reqs=4, num_tokens=4)
        for next_length in (14, 23):
            lengths[0] = next_length
            metadata = speculator._build_uniform_attn_metadata(desc, 1, 1, lengths[:1], 1)
            assert metadata is speculator.draft_graph_replay_metadata
            assert metadata["draft"].seq_lens_cpu.tolist() == [next_length + 1, 0, 0, 0]
            assert metadata["draft"].block_tables.data_ptr() == block_table.data_ptr()
    assert len(built) == 2
    assert built[0].seq_lens_cpu.tolist() == [15, 0, 0, 0]

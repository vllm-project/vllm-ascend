# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for PCP-replicated GDN output projection reductions."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import gdn_attn_builder as builders
from vllm_ascend.ops.head_parallel import HeadParallelRowLinear


@pytest.mark.parametrize(
    ("shard_pcp", "expected_calls", "expected_value"),
    [
        (True, ["pcp", "tp"], 6.0),
        (False, ["tp"], 3.0),
    ],
)
def test_head_parallel_row_linear_reduction_scope(shard_pcp, expected_calls, expected_value):
    calls = []

    def pcp_all_reduce(value):
        calls.append("pcp")
        return value * 2

    def tp_all_reduce(value):
        calls.append("tp")
        return value * 3

    # Exercise the production forward without distributed initialization or NPU weights.
    layer = HeadParallelRowLinear.__new__(HeadParallelRowLinear)
    torch.nn.Module.__init__(layer)
    layer.shard_pcp = shard_pcp
    layer.pcp_group = SimpleNamespace(world_size=2, all_reduce=pcp_all_reduce)
    layer.tp_group = SimpleNamespace(world_size=2, all_reduce=tp_all_reduce)
    layer.tp_rank = 0
    layer.tp_size = 4 if shard_pcp else 2
    layer.input_is_parallel = True
    layer.skip_bias_add = False
    layer.bias = None
    layer.quant_method = SimpleNamespace(apply=lambda _layer, value, _bias: value)
    layer.reduce_results = True
    layer.return_bias = False

    output = layer(torch.ones(2, 4))

    assert calls == expected_calls
    torch.testing.assert_close(output, torch.full((2, 4), expected_value), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("replicate_pcp", "expected_head_shards", "expected_cumsum_chunk"),
    [
        (False, 8, 8),
        (True, 2, 2),
    ],
)
def test_pcp_gdn_chunk_metadata_uses_local_head_count(
    replicate_pcp,
    expected_head_shards,
    expected_cumsum_chunk,
    monkeypatch,
):
    config = SimpleNamespace(
        additional_config={"recurrent_config": {"enable_gdn_pcp_replication": replicate_pcp}},
        parallel_config=SimpleNamespace(tensor_parallel_size=2, prefill_context_parallel_size=4),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_value_heads=32)),
    )
    builder = builders.AscendGDNPCPMetadataBuilder.__new__(builders.AscendGDNPCPMetadataBuilder)
    builder.vllm_config = config

    prepared_blocks = []
    index_tensor = torch.tensor([0], dtype=torch.int64)

    def prepare_indices(_cu_seqlens, block_size):
        prepared_blocks.append(block_size)
        return index_tensor

    monkeypatch.setattr(builders, "prepare_chunk_indices", prepare_indices)
    monkeypatch.setattr(builders, "prepare_chunk_offsets", lambda *_args: index_tensor)
    monkeypatch.setattr(builders, "prepare_update_chunk_offsets", lambda *_args: index_tensor)
    monkeypatch.setattr(builders, "prepare_final_chunk_indices", lambda *_args: index_tensor)
    monkeypatch.setattr(builders, "_compact_empty_segments", lambda *_args, **_kwargs: (None, None, None))
    monkeypatch.setattr(builders, "_GDN_CUMSUM_WORKING_SET", 2048)
    monkeypatch.setattr(
        builders,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _: False),
    )
    monkeypatch.setattr(
        builders,
        "GDNChunkedPrefillMetadata",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )

    metadata = builders._build_non_spec_chunked_prefill_metadata(
        builder,
        torch.tensor([0, 64], dtype=torch.int32),
        torch.device("cpu"),
    )

    assert prepared_blocks[-1] == expected_cumsum_chunk
    assert metadata.pcp_full_sequence is True
    assert expected_head_shards == config.parallel_config.tensor_parallel_size * (
        1 if replicate_pcp else config.parallel_config.prefill_context_parallel_size
    )

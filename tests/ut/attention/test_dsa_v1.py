#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport

from vllm_ascend.attention.context_parallel.dsa_cp import (
    AscendDSAPCPImpl,
    AscendDSAPCPMetadata,
    AscendDSAPCPMetadataBuilder,
)
from vllm_ascend.attention.dsa_v1 import (
    QLI_METADATA_BUFFER_SIZE,
    SAS_METADATA_BUFFER_SIZE,
    AscendDSABackend,
    AscendDSAImpl,
    AscendDSAIndexerMetadataBuilder,
    AscendDSALayerMetadata,
    AscendDSAMetadata,
    AscendDSAMetadataBuilder,
    AscendDSAReqMetadata,
    OProjBufferPool,
    balanced_prefill_row_shard,
    build_compressor_metadata_out,
    build_dspark_swa_indices,
    build_vision_bidirectional_swa_indices,
)
from vllm_ascend.attention.mixed_quant_sparse_flash_mla import (
    mixed_quant_sparse_flash_mla_metadata_fp8,
    mixed_quant_sparse_flash_mla_metadata_turboquant,
)
from vllm_ascend.attention.sparse_flash_mla import sparse_flash_mla_metadata
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    get_sparse_flash_mla_plan_buffer_size,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_v4.compressor import AscendCompressorMetadata
from vllm_ascend.models.deepseek_v4.grouped_wo_a import WO_A_SMALL_M_LIMIT, AscendDeepseekV4GroupedWoA
from vllm_ascend.models.deepseek_v4.indexer import (
    MIN_DSV4_INDEXER_TP_SHARD_COST,
    MIN_DSV4_INDEXER_TP_SHARD_ROWS_PER_RANK,
    AscendIndexerMetadata,
    IndexerOverlapPlan,
)
from vllm_ascend.ops.linear import AscendRowParallelLinear, AscendUnquantizedLinearMethod
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_static import AscendW8A8LinearMethod
from vllm_ascend.weight_switch import ParallelOProjection, WeightSwitchConfig
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataStage,
    DeviceMetadataTask,
)
from vllm_ascend.worker.v2.pcp_manager import (
    AscendPCPAttentionContext,
    AscendPCPManager,
)


@pytest.fixture(autouse=True)
def _default_indexer_dtype():
    with patch("vllm_ascend.attention.dsa_v1.get_indexer_kv_format", return_value="fp8"):
        yield


_DSA_C_ASCEND_OPS = (
    "npu_sparse_attn_sharedkv",
    "npu_sparse_attn_sharedkv_metadata",
    "npu_kv_quant_sparse_attn_sharedkv",
    "npu_kv_quant_sparse_attn_sharedkv_metadata",
    "npu_scatter_nd_update_sk",
)


@pytest.fixture(autouse=True)
def _stub_dsa_c_ascend_ops():
    # CPU images do not register these custom ops on torch.ops._C_ascend.
    with ExitStack() as stack:
        for name in _DSA_C_ASCEND_OPS:
            stack.enter_context(patch.object(torch.ops._C_ascend, name, create=True, new=MagicMock()))
        yield


def test_build_vision_bidirectional_swa_indices():
    indices, lengths = build_vision_bidirectional_swa_indices(
        block_table=torch.tensor([[10, 11]], dtype=torch.int32),
        window_size=2,
        max_image_tokens=4,
        block_size=4,
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        mm_prefix_ranges={0: [(2, 5)]},
        num_tokens=8,
    )

    assert indices.shape == (8, 1, 6)
    assert lengths.tolist() == [1, 2, 5, 4, 4, 4, 2, 2]
    assert indices[:, 0].tolist() == [
        [40, -1, -1, -1, -1, -1],
        [40, 41, -1, -1, -1, -1],
        [41, 42, 43, 44, 45, -1],
        [42, 43, 44, 45, -1, -1],
        [42, 43, 44, 45, -1, -1],
        [42, 43, 44, 45, -1, -1],
        [45, 46, -1, -1, -1, -1],
        [46, 47, -1, -1, -1, -1],
    ]


def test_build_vision_bidirectional_swa_indices_rejects_oversized_span():
    with pytest.raises(ValueError, match="exceeds vision_max_n_token"):
        build_vision_bidirectional_swa_indices(
            block_table=torch.tensor([[0, 1]], dtype=torch.int32),
            window_size=2,
            max_image_tokens=3,
            block_size=4,
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            mm_prefix_ranges={0: [(0, 3)]},
            num_tokens=4,
        )


@pytest.mark.parametrize(
    ("query_start_loc", "seq_lens", "mm_prefix_ranges", "expected_lengths", "expected_first_row"),
    [
        # The chunk writes positions 0..3 while the image span continues to 6.
        ([0, 4], [4], {0: [(2, 6)]}, [1, 2, 4, 4], [40, 41, 42, 43]),
        # The chunk writes positions 8..11 while the image span continues to
        # 15; positions 2..7 are already in the KV cache.
        ([0, 4], [12], {0: [(2, 15)]}, [10, 10, 10, 10], list(range(42, 52))),
    ],
)
def test_build_vision_bidirectional_swa_indices_clamps_span_to_chunk(
    query_start_loc, seq_lens, mm_prefix_ranges, expected_lengths, expected_first_row
):
    indices, lengths = build_vision_bidirectional_swa_indices(
        block_table=torch.tensor([[10, 11, 12, 13]], dtype=torch.int32),
        window_size=4,
        max_image_tokens=16,
        block_size=4,
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        mm_prefix_ranges=mm_prefix_ranges,
        num_tokens=4,
    )

    assert lengths.tolist() == expected_lengths
    # The third query token lies inside the span in both cases.
    assert indices[2, 0, : len(expected_first_row)].tolist() == expected_first_row
    # The block table maps position p to slot 40 + p, so no returned slot may
    # point past the last position written by this chunk.
    assert indices[:, 0].max() <= 40 + seq_lens[0] - 1


@pytest.mark.parametrize(("anchor_first", "width"), [(True, 128), (False, 256)])
@pytest.mark.parametrize("logical", [False, True])
def test_dspark_swa_keeps_last_query_at_alignment_boundary(anchor_first, width, logical):
    config = _make_vllm_config(num_speculative_tokens=4)
    config.model_config.hf_config.sliding_window = 124
    config.speculative_config.method = "dspark"
    config.speculative_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(sample_from_anchor=anchor_first)
    )
    builder = _make_builder(1, vllm_config=config)
    queries = builder.dspark_num_query_per_req()
    buffer = builder.dspark_swa_indices_buffer
    assert buffer is not None
    block_size = 16
    # Non-identity physical mapping distinguishes slots from logical positions.
    table = torch.arange(1, 18, dtype=torch.int32).unsqueeze(0)
    indices, lengths = build_dspark_swa_indices(
        table,
        4,
        124,
        block_size,
        torch.tensor([0, queries]),
        torch.tensor([248 + queries]),
        queries,
        buffer=buffer,
        use_logical_indices=logical,
        num_query_per_req=queries,
    )
    positions = torch.arange(124, 248 + queries, dtype=torch.int32)
    expected = positions if logical else positions + block_size
    assert indices.data_ptr() == buffer.data_ptr()
    assert indices.shape == (queries, 1, width)
    assert lengths.tolist() == [len(expected)] * queries
    torch.testing.assert_close(indices[:, 0, : len(expected)], expected.expand(queries, -1))
    assert torch.all(indices[:, 0, len(expected) :] == -1)


@pytest.mark.parametrize("output_arg", ["buffer", "indices_output"])
@pytest.mark.parametrize(
    ("query_start_loc", "num_decode_tokens"),
    [([0, 2, 3], 3), ([0, 2, 3], 8), ([0, 0, 0], 8)],
    ids=["full", "padded", "all-padding"],
)
def test_build_dspark_swa_indices_preserves_graph_padding(output_arg, query_start_loc, num_decode_tokens):
    output_rows = num_decode_tokens + 2 if output_arg == "buffer" else num_decode_tokens
    output = torch.full((output_rows, 1, 5), 99, dtype=torch.int32)
    indices, lengths = build_dspark_swa_indices(
        block_table=torch.tensor([[3, 5], [7, 8]], dtype=torch.int32),
        num_speculative_tokens=3,
        window_size=2,
        block_size=4,
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32),
        seq_lens=torch.tensor([6, 3], dtype=torch.int32),
        num_decode_tokens=num_decode_tokens,
        index_width=5,
        **{output_arg: output},
    )

    active_rows = query_start_loc[-1]
    expected_indices = torch.full((num_decode_tokens, 1, 5), -1, dtype=torch.int32)
    expected_lengths = torch.zeros(num_decode_tokens, dtype=torch.int32)
    if active_rows:
        expected_indices[:3, 0] = torch.tensor(
            [[14, 15, 20, 21, -1], [14, 15, 20, 21, -1], [28, 29, 30, -1, -1]], dtype=torch.int32
        )
        expected_lengths[:3] = torch.tensor([4, 4, 3], dtype=torch.int32)

    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(lengths, expected_lengths)
    assert indices.data_ptr() == output.data_ptr()
    if output_arg == "buffer":
        assert torch.all(output[num_decode_tokens:] == 99)


def _mock_dsa_kv_plan(**method_returns) -> MagicMock:
    plan = MagicMock()
    plan.layout_kv = "PA_ND"
    for name, value in method_returns.items():
        getattr(plan, name).return_value = value
    return plan


def _make_vllm_config(num_speculative_tokens: int | None = None) -> SimpleNamespace:
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="test",
            num_attention_heads=64,
            index_topk=512,
            index_n_heads=64,
            index_head_dim=128,
            qk_rope_head_dim=4,
            sliding_window=4096,
        ),
        enable_sleep_mode=False,
        get_head_size=lambda: 512,
    )
    return SimpleNamespace(
        model_config=model_config,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=16,
            max_num_seqs=4,
        ),
        speculative_config=(
            None
            if num_speculative_tokens is None
            else SimpleNamespace(
                num_speculative_tokens=num_speculative_tokens,
                speculator_config=SimpleNamespace(num_scheduled_spec_tokens=num_speculative_tokens),
            )
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )


def _make_kv_cache_spec(compressor_ratio: int) -> SimpleNamespace:
    physical_block_size = 128
    logical_compress_ratio = 128 if compressor_ratio > 4 else compressor_ratio
    return SimpleNamespace(
        block_size=physical_block_size * logical_compress_ratio,
        num_states=physical_block_size,
        tokens_per_state=compressor_ratio,
        # Indexer cache geometry the QLI metadata builder resolves its
        # quantization mode from (fp8 on A5 here).
        dtype=torch.float8_e4m3fn,
        scale_dtype=torch.float32,
        scale_dim=1,
        head_size=128,
    )


def _make_builder(
    compressor_ratio: int = 4,
    num_speculative_tokens: int | None = None,
    *,
    vllm_config: SimpleNamespace | None = None,
) -> AscendDSAMetadataBuilder:
    if vllm_config is None:
        vllm_config = _make_vllm_config(num_speculative_tokens)
    properties = SimpleNamespace(cube_core_num=48, vector_core_num=96)
    with patch.object(torch.npu, "get_device_properties", return_value=properties):
        builder = AscendDSAMetadataBuilder(
            kv_cache_spec=_make_kv_cache_spec(compressor_ratio),
            layer_names=["model.layers.0.self_attn.attn"],
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )

    # These caches are supplied by model_runner through build() in production.
    builder.common_ratio_to_sas_metadata = {}
    builder.seq_lens = torch.tensor([8, 6], dtype=torch.int32)
    builder.num_decodes = 2
    return builder


@pytest.mark.parametrize(
    ("metadata_op", "expected_sas_size"),
    [
        (None, 1024),
        (sparse_flash_mla_metadata, 2048),
        (mixed_quant_sparse_flash_mla_metadata_fp8, 2048),
        (mixed_quant_sparse_flash_mla_metadata_turboquant, 2048),
    ],
)
def test_sas_metadata_buffers_match_selected_operator(
    metadata_op,
    expected_sas_size: int,
):
    plan = _mock_dsa_kv_plan(get_dsa_sparse_attn_metadata_op=metadata_op)
    plan.requires_block_offset_slots = False
    plan.uses_sparse_flash_mla = False
    with patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan):
        builder = _make_builder(4, num_speculative_tokens=3)

    assert builder.compressor_ratio == 4
    assert builder.sas_metadata_buffer.numel() == expected_sas_size
    assert len(builder.spec_sas_metadata) == 3
    assert all(buffer.numel() == expected_sas_size for buffer in builder.spec_sas_metadata)
    with patch.object(
        torch.npu,
        "get_device_properties",
        return_value=SimpleNamespace(cube_core_num=48, vector_core_num=96),
    ):
        expected_qli_size = DeviceOperator.get_dsa_lightning_indexer_metadata_buffer_size(torch.device("cpu"))
    assert builder.qli_metadata_buffer.numel() == expected_qli_size


@pytest.mark.parametrize(("configured_tokens", "draft_steps"), [(16, 0), (5, 5)])
def test_prefill_dsa_buffers_follow_drafter_when_target_skips_verification(configured_tokens, draft_steps):
    config = _make_vllm_config(num_speculative_tokens=configured_tokens)
    config.num_scheduled_spec_tokens = 0
    config.speculative_config.speculator_config.num_scheduled_spec_tokens = draft_steps
    builder = _make_builder(1, vllm_config=config)
    assert builder.decode_threshold == builder.reorder_batch_threshold == 1 + draft_steps
    assert len(builder.spec_slot_mapping or []) == draft_steps
    assert (builder.dspark_swa_indices_buffer is not None) == bool(draft_steps)
    assert builder.slot_mapping.shape[0] == config.scheduler_config.max_num_batched_tokens


@pytest.mark.parametrize(
    ("cube_cores", "vector_cores", "expected_capacity"),
    [(32, 64, 1024), (96, 192, 3072)],
)
def test_sparse_flash_mla_metadata_capacity(cube_cores, vector_cores, expected_capacity):
    device = cast(torch.device, SimpleNamespace(type="npu"))
    properties = SimpleNamespace(cube_core_num=cube_cores, vector_core_num=vector_cores)
    with patch(
        "vllm_ascend.attention.utils.torch.npu.get_device_properties",
        return_value=properties,
    ) as get_device_properties:
        capacity = get_sparse_flash_mla_plan_buffer_size(device)

    get_device_properties.assert_called_once_with(device)
    assert capacity == expected_capacity


def _build_draft_req_metadata(
    builder: AscendDSAMetadataBuilder,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> AscendDSAReqMetadata:
    num_tokens = int(query_start_loc[-1])
    builder.num_actual_tokens = num_tokens
    builder.num_prefills = 0
    builder.seq_lens = seq_lens
    builder.block_table = block_table
    common_attn_metadata = SimpleNamespace(
        num_reqs=seq_lens.shape[0],
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens_cpu=seq_lens,
        _seq_lens_cpu=seq_lens,
        causal=False,
    )
    return builder.build_req_metadata_for_drafting(
        1,
        common_attn_metadata,
        torch.ones(num_tokens),
        torch.zeros(num_tokens),
    )


def test_metadata_builder_reads_tokens_per_state_and_num_states():
    builder = _make_builder(4)

    assert builder.compressor_ratio == 4
    assert builder.storage_block_size == 128


@pytest.mark.parametrize(
    ("compressor_ratio", "num_tokens", "num_reqs", "expected_rows"),
    [
        (1, 13, 3, 13),
        (4, 13, 3, 6),
        (128, 13, 3, 3),
    ],
)
def test_num_compressor_metadata_rows(
    compressor_ratio: int,
    num_tokens: int,
    num_reqs: int,
    expected_rows: int,
):
    builder = _make_builder(compressor_ratio)
    builder.num_actual_tokens = num_tokens

    assert builder._num_compressor_metadata_rows(num_reqs) == expected_rows


def test_draft_swa_and_sas_share_attention_task():
    builder = _make_builder(1, num_speculative_tokens=3)
    builder.enable_dspark_device_metadata(max_num_tokens=16)
    assert builder.dspark_swa_indices_buffer is not None
    sas_result = torch.arange(SAS_METADATA_BUFFER_SIZE, dtype=torch.int32)
    metadata_op = MagicMock(return_value=sas_result)
    plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_metadata_kwargs={},
        get_dsa_sparse_attn_metadata_op=metadata_op,
    )
    plan.layout_kv = "PA_BBND"

    with (
        patch.object(
            DeviceOperator,
            "get_dsa_decode_cu_seqlens_ori_kv",
            return_value=torch.tensor([0, 10, 24], dtype=torch.int32),
        ),
        patch.object(DeviceOperator, "get_dsa_decode_cu_seqlens_cmp_kv", return_value=None),
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
    ):
        metadata = _build_draft_req_metadata(
            builder,
            torch.tensor([10, 14], dtype=torch.int32),
            torch.tensor([[2, 3], [5, 6]], dtype=torch.int32),
            torch.tensor([0, 3, 6], dtype=torch.int32),
        )
        task = builder.take_device_metadata_tasks()
        metadata_op.assert_not_called()
        assert metadata.dspark_swa_indices.data_ptr() == builder.dspark_swa_indices_buffer.data_ptr()
        assert task[0].stage == DeviceMetadataStage.ATTENTION
        assert task[0].group_id == id(metadata.sas_metadata)

        task[0].run()

        first_indices = metadata.dspark_swa_indices.clone()
        next_metadata = _build_draft_req_metadata(
            builder,
            torch.tensor([12], dtype=torch.int32),
            torch.tensor([[9, 10]], dtype=torch.int32),
            torch.tensor([0, 3], dtype=torch.int32),
        )
        next_task = builder.take_device_metadata_tasks()
        assert next_metadata.dspark_swa_indices.data_ptr() == metadata.dspark_swa_indices.data_ptr()
        next_task[0].run()

    assert metadata_op.call_count == 2
    assert not torch.equal(next_metadata.dspark_swa_indices, first_indices[:3])
    assert torch.equal(metadata.sas_metadata, sas_result)


def test_draft_swa_metadata_rejects_rows_above_buffer_capacity():
    builder = _make_builder(1, num_speculative_tokens=3)
    builder.enable_dspark_device_metadata(max_num_tokens=16)

    with pytest.raises(ValueError, match=r"active=17, capacity=16"):
        _build_draft_req_metadata(
            builder,
            torch.tensor([17], dtype=torch.int32),
            torch.ones((1, 2), dtype=torch.int32),
            torch.tensor([0, 17], dtype=torch.int32),
        )


@pytest.mark.parametrize(
    ("compressor_ratio", "expected_stages"),
    [
        (4, [DeviceMetadataStage.COMPRESSOR, DeviceMetadataStage.INDEXER, DeviceMetadataStage.ATTENTION]),
        (128, [DeviceMetadataStage.COMPRESSOR, DeviceMetadataStage.ATTENTION]),
    ],
)
def test_build_req_metadata_defers_device_work_to_fixed_buffers(
    compressor_ratio: int,
    expected_stages: list[DeviceMetadataStage],
):
    builder = _make_builder(compressor_ratio)
    assert builder.compressor_metadata_buffers is None
    builder.enable_device_metadata()
    builder.num_actual_tokens = 3
    builder.num_prefills = 1
    builder.seq_lens = torch.tensor([8, 6], dtype=torch.int32)
    builder.block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    builder.common_ratio_to_sas_metadata = {}
    query_start_loc = torch.tensor([0, 2, 3], dtype=torch.int32)
    common_attn_metadata = SimpleNamespace(
        num_reqs=2,
        num_input_tokens=3,
        slot_mapping=torch.arange(3, dtype=torch.int32),
        positions=torch.arange(3),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        causal=True,
    )
    builder._build_sas_metadata = MagicMock()
    builder._build_qli_metadata = MagicMock()

    with patch(
        "vllm_ascend.attention.dsa_v1.get_full_cos_and_sin_dsa",
        return_value=(torch.ones(1), torch.zeros(1)),
    ):
        req_metadata = builder.build_req_metadata(
            common_attn_metadata=common_attn_metadata,
            seq_lens_cpu=builder.seq_lens,
            num_actual_reqs=None,
            cos=torch.ones(3),
            sin=torch.zeros(3),
        )

    assert req_metadata.sas_metadata is builder.sas_metadata_buffer
    assert (req_metadata.qli_metadata is builder.qli_metadata_buffer) is (compressor_ratio == 4)
    builder._build_sas_metadata.assert_not_called()
    builder._build_qli_metadata.assert_not_called()

    tasks = builder.take_device_metadata_tasks()
    assert builder.take_device_metadata_tasks() == ()
    assert [task.stage for task in tasks] == expected_stages
    assert builder.compressor_metadata_buffers is not None
    assert req_metadata.compressor_metadata is not None
    assert req_metadata.compressor_metadata_group_id == id(builder.compressor_metadata_buffers[0])
    group_ids = (
        id(builder.compressor_metadata_buffers[0]),
        id(builder.qli_metadata_buffer),
        id(builder.sas_metadata_buffer),
    )
    assert all(task.group_id in group_ids for task in tasks)
    with patch("vllm_ascend.attention.dsa_v1.build_compressor_metadata_out") as build_compressor:
        for task in tasks:
            task.run()
    build_compressor.assert_called_once()
    builder._build_sas_metadata.assert_called_once()
    if compressor_ratio == 4:
        builder._build_qli_metadata.assert_called_once()
    else:
        builder._build_qli_metadata.assert_not_called()


def test_full_graph_compressor_metadata_uses_capture_bucket_extent():
    builder = _make_builder(4)
    builder.enable_device_metadata()
    builder.num_actual_tokens = 4
    builder.num_prefills = 0
    builder.seq_lens = torch.tensor([8, 8, 8, 0], dtype=torch.int32)
    builder.block_table = torch.ones((4, 2), dtype=torch.int32)
    builder.common_ratio_to_sas_metadata = {}
    query_start_loc = torch.arange(5, dtype=torch.int32)
    common_attn_metadata = SimpleNamespace(
        num_reqs=4,
        num_input_tokens=4,
        slot_mapping=torch.arange(4, dtype=torch.int32),
        positions=torch.arange(4),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        causal=True,
    )
    builder._build_sas_metadata = MagicMock()
    builder._build_qli_metadata = MagicMock()

    with patch(
        "vllm_ascend.attention.dsa_v1.get_full_cos_and_sin_dsa",
        return_value=(torch.ones(1), torch.zeros(1)),
    ):
        capture_metadata = builder.build_req_metadata(
            common_attn_metadata,
            builder.seq_lens,
            num_actual_reqs=4,
            cos=torch.ones(4),
            sin=torch.zeros(4),
            full_graph_mode=True,
        )
        builder.num_actual_tokens = 3
        metadata = builder.build_req_metadata(
            common_attn_metadata,
            builder.seq_lens,
            num_actual_reqs=3,
            cos=torch.ones(4),
            sin=torch.zeros(4),
            full_graph_mode=True,
        )

    assert metadata.num_compressed_tokens == 4
    assert metadata.num_actual_reqs == 4
    assert metadata.compressor_metadata is not None
    assert metadata.compressor_metadata[0].shape[0] == 4
    assert capture_metadata.compressor_metadata is not None
    assert capture_metadata.compressor_metadata[0].shape == metadata.compressor_metadata[0].shape
    assert capture_metadata.compressor_metadata[0].data_ptr() == metadata.compressor_metadata[0].data_ptr()
    for full_graph_builder in (_make_builder(128),):
        full_graph_builder.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
        full_graph_builder.enable_device_metadata()
        assert full_graph_builder.compressor_metadata_buffers is None


def test_qli_lengths_refresh_for_each_builder_when_metadata_is_reused():
    """Packed cache groups share tiling metadata, but own their length buffers."""
    builders = [_make_builder(), _make_builder()]
    addresses = [(b.qli_seqused_k.data_ptr(), b.qli_cmp_residual_k.data_ptr()) for b in builders]
    generated_metadata = torch.arange(builders[0].qli_metadata_buffer.numel(), dtype=torch.int32)

    with patch.object(
        torch.ops._C_ascend,
        "npu_quant_lightning_indexer_v2_metadata",
        create=True,
        return_value=generated_metadata,
    ) as metadata_op:
        for lengths in ([1965, 130], [1968, 133]):
            cache: dict[str, Any] = {}
            seq_lens = torch.tensor(lengths, dtype=torch.int32)
            for builder in builders:
                metadata = builder._build_qli_metadata(
                    metadata_cache=cache,
                    query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
                    seq_lens=seq_lens,
                    max_seqlen_q=1,
                    max_seqlen_kv=max(lengths),
                )
                torch.testing.assert_close(builder.qli_seqused_k[:2], seq_lens // 4)
                torch.testing.assert_close(builder.qli_cmp_residual_k[:2], seq_lens % 4)
                torch.testing.assert_close(metadata, generated_metadata)
        assert metadata_op.call_count == 2

    assert addresses == [(b.qli_seqused_k.data_ptr(), b.qli_cmp_residual_k.data_ptr()) for b in builders]


def test_build_compressor_metadata_out_uses_fixed_outputs():
    metadata = SimpleNamespace(
        full_compress_cos=torch.ones((8, 1, 1, 4)),
        full_compress_sin=torch.zeros((8, 1, 1, 4)),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        start_pos=torch.tensor([1], dtype=torch.int32),
        block_table=torch.tensor([[3]], dtype=torch.int32),
        storage_block_size=128,
        num_actual_reqs=1,
    )
    outputs = (
        torch.empty((2, 1, 1, 4)),
        torch.empty((2, 1, 1, 4)),
        torch.empty((2, 2), dtype=torch.int32),
    )
    vllm_config = MagicMock()
    plan = _mock_dsa_kv_plan(get_dsa_compressor_slot_mapping_format=2)

    with (
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
        patch.object(torch.ops._C_ascend, "compressor_metadata_out", create=True) as metadata_out,
    ):
        build_compressor_metadata_out(metadata, 4, outputs, vllm_config)

    assert metadata_out.call_args.args[-3:] == outputs
    assert metadata_out.call_args.args[6] == 2


@pytest.mark.parametrize(
    ("for_drafting", "can_use_rope_cache"),
    [(False, None), (False, False), (True, None)],
    ids=["default-cache", "isolated-rope", "draft"],
)
def test_build_classifies_short_speculative_extends_as_decodes(
    for_drafting: bool,
    can_use_rope_cache: bool | None,
):
    builder = _make_builder(compressor_ratio=1)
    builder.decode_threshold = 8
    query_start_loc = torch.tensor([0, 7, 14], dtype=torch.int32)
    seq_lens = torch.tensor([20, 14], dtype=torch.int32)
    common_attn_metadata = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=14,
        num_input_tokens=14,
        max_query_len=7,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        positions=torch.arange(14, dtype=torch.int64),
        seq_lens=seq_lens,
        _seq_lens_cpu=seq_lens,
        seq_lens_cpu=None,
        is_prefilling=torch.tensor([False, True]),
        slot_mapping=torch.arange(14, dtype=torch.int32),
        block_table_tensor=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        attn_state=MagicMock(),
    )
    req_metadata = MagicMock()
    builder._build_sas_metadata = MagicMock()
    common_attn_metadata.causal = True
    builder.build_req_metadata_for_drafting = MagicMock(return_value=req_metadata)
    builder.spec_slot_mapping = [torch.zeros((16, 2), dtype=torch.int32)]
    rope_buffer = torch.ones(14)
    shared_metadata: dict[str, Any] = {}

    def get_rope(positions, use_cache=False, **kwargs):
        cos = rope_buffer if use_cache else rope_buffer.clone()
        return cos, torch.zeros_like(cos)

    with (
        patch(
            "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
            return_value=False,
        ),
        patch(
            "vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan",
            return_value=_mock_dsa_kv_plan(
                format_dsa_slot_mapping=torch.zeros((14, 2), dtype=torch.int32),
            ),
        ),
        patch(
            "vllm_ascend.attention.dsa_v1.get_cos_and_sin_dsa",
            side_effect=get_rope,
        ),
    ):
        if for_drafting:
            metadata = builder.build_for_drafting(
                common_attn_metadata=common_attn_metadata,
                draft_index=1,
            )
        else:
            cache_kwargs: dict[str, Any] = (
                {} if can_use_rope_cache is None else {"can_use_rope_cache": can_use_rope_cache}
            )
            metadata = builder.build(
                common_prefix_len=0,
                common_attn_metadata=common_attn_metadata,
                common_ratio_to_sas_metadata=shared_metadata,
                **cache_kwargs,
            )

    assert metadata.num_decodes == 2
    assert metadata.num_decode_tokens == 14
    assert metadata.num_prefills == 0
    if not for_drafting:
        # A subsequent local RoPE build must not overwrite an isolated global result.
        rope_buffer.zero_()
        expected = torch.ones(14) if can_use_rope_cache is False else torch.zeros(14)
        assert torch.equal(shared_metadata["cos"], expected)


@pytest.mark.parametrize("full_graph_mode,expected_num_positions", [(False, 14), (True, 16)])
def test_build_matches_rope_positions_to_graph_mode(full_graph_mode: bool, expected_num_positions: int):
    """FULL graphs replay fixed shapes, so cos/sin span the padded token
    count; other modes build them at the actual token count."""
    builder = _make_builder(compressor_ratio=1)
    query_start_loc = torch.tensor([0, 7, 14], dtype=torch.int32)
    seq_lens = torch.tensor([20, 14], dtype=torch.int32)
    common_attn_metadata = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=14,
        num_input_tokens=16,
        max_query_len=7,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        positions=torch.arange(16, dtype=torch.int64),
        seq_lens=seq_lens,
        _seq_lens_cpu=seq_lens,
        seq_lens_cpu=None,
        is_prefilling=torch.tensor([False, True]),
        slot_mapping=torch.arange(16, dtype=torch.int32),
        block_table_tensor=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        attn_state=MagicMock(),
    )
    builder._build_sas_metadata = MagicMock()
    common_attn_metadata.causal = True
    captured: dict[str, int] = {}

    def get_rope(positions, use_cache=False, **kwargs):
        captured["num_positions"] = positions.shape[0]
        return torch.zeros(positions.shape[0]), torch.zeros(positions.shape[0])

    with (
        patch(
            "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
            return_value=False,
        ),
        patch(
            "vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan",
            return_value=_mock_dsa_kv_plan(
                format_dsa_slot_mapping=torch.zeros((16, 2), dtype=torch.int32),
            ),
        ),
        patch(
            "vllm_ascend.attention.dsa_v1.get_cos_and_sin_dsa",
            side_effect=get_rope,
        ),
    ):
        builder.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
            common_ratio_to_sas_metadata={},
            full_graph_mode=full_graph_mode,
        )

    assert captured["num_positions"] == expected_num_positions


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seq_len", [127, 128, 129, 133, 261])
def test_build_req_metadata_uses_execution_window_for_sas(deferred: bool, causal: bool, seq_len: int):
    config = _make_vllm_config(num_speculative_tokens=5)
    config.model_config.hf_config.sliding_window = 128
    config.speculative_config.method = "dspark"
    with patch(f"{__name__}._make_vllm_config", return_value=config):
        builder = _make_builder(compressor_ratio=1, num_speculative_tokens=5)
    if deferred:
        builder.enable_device_metadata()
    builder._build_qli_metadata = MagicMock(return_value=None)
    builder.num_actual_tokens = 5
    builder.num_decodes = 1
    builder.num_decode_tokens = 5
    builder.num_prefills = 0
    builder.seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    builder.block_table = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 5], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=1,
        num_input_tokens=5,
        slot_mapping=torch.arange(5, dtype=torch.int32),
        positions=torch.arange(seq_len - 5, seq_len),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        causal=causal,
    )
    metadata_op = MagicMock(return_value=torch.zeros(SAS_METADATA_BUFFER_SIZE, dtype=torch.int32))
    plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_metadata_op=metadata_op,
        get_dsa_sparse_attn_metadata_kwargs={},
    )
    with (
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
        patch("vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size", return_value=1),
    ):
        metadata = builder.build_req_metadata(
            common_attn_metadata=common,
            seq_lens_cpu=builder.seq_lens,
            num_actual_reqs=None,
            cos=torch.ones(5),
            sin=torch.zeros(5),
            formatted_slot_mapping=builder.slot_mapping[:5],
        )
        if deferred:
            metadata_op.assert_not_called()
            for task in builder.take_device_metadata_tasks():
                task.run()
    expected_left = 127 if causal else 132
    metadata_op.assert_called_once()
    assert metadata_op.call_args.kwargs["ori_win_left"] == metadata.ori_win_left == expected_left
    assert metadata_op.call_args.kwargs["ori_win_right"] == metadata.ori_win_right == 0
    assert metadata_op.call_args.kwargs["ori_mask_mode"] == (4 if causal else 0)
    expected_visible = seq_len if causal else min(seq_len, 133)
    assert metadata_op.call_args.kwargs["seqused_kv"].tolist() == [expected_visible]
    if not causal:
        assert (metadata.dspark_swa_indices >= 0).sum(-1).tolist() == [[expected_visible]] * 5


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("seq_len", [127, 128, 129, 133, 261])
def test_build_draft_req_metadata_plans_shared_visible_kv(deferred: bool, seq_len: int):
    config = _make_vllm_config(num_speculative_tokens=5)
    config.model_config.hf_config.sliding_window = 128
    with patch(f"{__name__}._make_vllm_config", return_value=config):
        builder = _make_builder(compressor_ratio=1, num_speculative_tokens=5)
    if deferred:
        builder.enable_dspark_device_metadata(max_num_tokens=16)
    metadata_op = MagicMock(return_value=torch.zeros(SAS_METADATA_BUFFER_SIZE, dtype=torch.int32))
    plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_metadata_op=metadata_op,
        get_dsa_sparse_attn_metadata_kwargs={},
    )
    with patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan):
        metadata = _build_draft_req_metadata(
            builder,
            torch.tensor([seq_len], dtype=torch.int32),
            torch.tensor([[0, 1, 2]], dtype=torch.int32),
            torch.tensor([0, 5], dtype=torch.int32),
        )
        if deferred:
            metadata_op.assert_not_called()
            for task in builder.take_device_metadata_tasks():
                task.run()
    metadata_op.assert_called_once()
    expected_visible = min(seq_len, 133)
    assert metadata_op.call_args.kwargs["ori_mask_mode"] == 0
    assert metadata_op.call_args.kwargs["seqused_kv"].tolist() == [expected_visible]
    assert metadata.seq_lens.tolist() == [seq_len]
    assert (metadata.dspark_swa_indices >= 0).sum(-1).tolist() == [[expected_visible]] * 5


def test_build_reuses_batched_slot_values_in_persistent_buffer():
    builder = _make_builder(compressor_ratio=1)
    count = 3
    expected = torch.tensor([[4, 7], [-1, -1], [8, 0]], dtype=torch.int32)
    pointer = builder.slot_mapping.data_ptr()
    lengths = torch.tensor([10], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=count,
        num_input_tokens=count,
        slot_mapping=torch.tensor(
            [4 * builder.storage_block_size + 7, -1, 8 * builder.storage_block_size], dtype=torch.int32
        ),
        seq_lens=lengths,
        block_table_tensor=torch.tensor([[4, 8]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, count], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, count], dtype=torch.int32),
        causal=True,
        attn_state=MagicMock(),
    )
    shared = dict(
        num_decodes=1,
        num_prefills=0,
        num_decode_tokens=count,
        num_prefill_tokens=0,
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        cos=torch.ones(count),
        sin=torch.zeros(count),
    )
    builder._build_sas_metadata = MagicMock()
    with patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan") as plan:
        metadata = builder.build(0, common, common_ratio_to_sas_metadata=shared, formatted_slot_mapping=expected)
    plan.assert_not_called()
    assert metadata.req_metadata.raw_slot_mapping.data_ptr() == common.slot_mapping.data_ptr()
    assert builder.slot_mapping.data_ptr() == pointer
    torch.testing.assert_close(builder.slot_mapping[:count], expected, rtol=0, atol=0)
    expected.zero_()
    assert builder.slot_mapping[0, 0] == 4


def test_build_req_metadata_preserves_zero_max_sequence_lengths():
    builder = _make_builder(compressor_ratio=1)
    builder.common_ratio_to_sas_metadata = {}
    builder.num_actual_tokens = 0
    builder.num_prefills = 1
    builder.seq_lens = torch.zeros(2, dtype=torch.int32)
    builder.block_table = torch.zeros((2, 2), dtype=torch.int32)
    query_start_loc = torch.zeros(3, dtype=torch.int32)
    common_attn_metadata = SimpleNamespace(
        num_reqs=2,
        num_input_tokens=0,
        slot_mapping=torch.empty(0, dtype=torch.int32),
        positions=torch.empty(0, dtype=torch.int64),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
    )
    builder._build_sas_metadata = MagicMock(return_value=torch.zeros(SAS_METADATA_BUFFER_SIZE, dtype=torch.int32))
    builder._build_qli_metadata = MagicMock(return_value=torch.zeros(QLI_METADATA_BUFFER_SIZE, dtype=torch.int32))

    metadata = builder.build_req_metadata(
        common_attn_metadata=common_attn_metadata,
        seq_lens_cpu=torch.zeros(2, dtype=torch.int32),
        num_actual_reqs=None,
        cos=torch.empty(0),
        sin=torch.empty(0),
        formatted_slot_mapping=builder.slot_mapping[:0],
    )

    sas_kwargs = builder._build_sas_metadata.call_args.kwargs
    assert sas_kwargs["max_seqlen_q"] == 0
    assert sas_kwargs["max_seqlen_kv"] == 0
    builder._build_qli_metadata.assert_not_called()
    assert metadata.qli_metadata is None
    assert metadata.num_compressed_tokens == 0


def test_build_req_metadata_clears_graph_padding_rows():
    builder = _make_builder(compressor_ratio=1)
    builder.common_ratio_to_sas_metadata = {}
    builder.num_actual_tokens = 2
    builder.num_prefills = 1
    builder.seq_lens = torch.tensor([8, 6, 7], dtype=torch.int32)
    builder.block_table = torch.tensor(
        [[1, 2], [3, 4], [5, 6]],
        dtype=torch.int32,
    )
    query_start_loc = torch.tensor([0, 2, 2, 2], dtype=torch.int32)
    common_attn_metadata = SimpleNamespace(
        num_reqs=3,
        num_input_tokens=2,
        slot_mapping=torch.arange(2, dtype=torch.int32),
        positions=torch.tensor([0, 1], dtype=torch.int64),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
    )
    builder._build_sas_metadata = MagicMock(return_value=torch.zeros(SAS_METADATA_BUFFER_SIZE, dtype=torch.int32))
    builder._build_qli_metadata = MagicMock(return_value=torch.zeros(QLI_METADATA_BUFFER_SIZE, dtype=torch.int32))

    metadata = builder.build_req_metadata(
        common_attn_metadata=common_attn_metadata,
        seq_lens_cpu=torch.tensor([8, 6, 7], dtype=torch.int32),
        num_actual_reqs=1,
        cos=torch.ones(2),
        sin=torch.zeros(2),
        formatted_slot_mapping=builder.slot_mapping[:2],
    )

    assert metadata.num_actual_reqs == 1
    assert torch.equal(
        metadata.start_pos,
        torch.tensor([6, 0, 0], dtype=torch.int32),
    )
    assert torch.equal(metadata.block_table[0], torch.tensor([1, 2]))
    assert torch.count_nonzero(metadata.block_table[1:]).item() == 0


@pytest.mark.parametrize("use_sparse_flash_mla", [False, True])
def test_build_req_metadata_for_drafting_uses_decode_buffer_and_cpu_lengths(use_sparse_flash_mla):
    initial_plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_metadata_op=sparse_flash_mla_metadata if use_sparse_flash_mla else None,
    )
    initial_plan.requires_block_offset_slots = False
    initial_plan.uses_sparse_flash_mla = use_sparse_flash_mla
    with patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=initial_plan):
        builder = _make_builder(compressor_ratio=1, num_speculative_tokens=1)
    builder.num_actual_tokens = 3
    builder.num_prefills = 0
    builder.seq_lens = torch.tensor([8, 6], dtype=torch.int32)
    builder.block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    spec_slot_mapping = [torch.arange(16, dtype=torch.int32).reshape(8, 2)]
    spec_sas_metadata = builder.spec_sas_metadata
    builder.spec_slot_mapping = spec_slot_mapping
    query_start_loc = torch.tensor([0, 2, 3], dtype=torch.int32)
    common_attn_metadata = SimpleNamespace(
        num_reqs=2,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        _seq_lens_cpu=torch.tensor([9, 7], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([99, 99], dtype=torch.int32),
        seq_lens=torch.tensor([8, 6], dtype=torch.int32),
        causal=True,
    )
    decode_cu_seqlens_ori_kv = torch.tensor([0, 9, 16], dtype=torch.int32)
    decode_cu_seqlens_cmp_kv = torch.tensor([0, 2, 4], dtype=torch.int32)
    generated_metadata = torch.arange(builder.sas_metadata_buffer_size, dtype=torch.int32)
    metadata_op = MagicMock(return_value=generated_metadata)
    plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_metadata_op=metadata_op,
        get_dsa_sparse_attn_metadata_kwargs={"device": "cpu"},
    )
    cos = torch.ones((3, 1, 1, 2))
    sin = torch.zeros((3, 1, 1, 2))

    with (
        patch.object(
            DeviceOperator,
            "get_dsa_decode_cu_seqlens_ori_kv",
            return_value=decode_cu_seqlens_ori_kv,
        ),
        patch.object(
            DeviceOperator,
            "get_dsa_decode_cu_seqlens_cmp_kv",
            return_value=decode_cu_seqlens_cmp_kv,
        ),
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
    ):
        metadata = builder.build_req_metadata_for_drafting(
            draft_index=1,
            common_attn_metadata=common_attn_metadata,
            cos=cos,
            sin=sin,
        )

    call_kwargs = metadata_op.call_args.kwargs
    assert call_kwargs["max_seqlen_q"] == 2
    assert call_kwargs["max_seqlen_kv"] == 9
    assert call_kwargs["cu_seqlens_ori_kv"] is decode_cu_seqlens_ori_kv
    assert call_kwargs["cu_seqlens_cmp_kv"] is decode_cu_seqlens_cmp_kv
    assert metadata.sas_metadata is spec_sas_metadata[0]
    assert metadata.sas_metadata is not None
    assert torch.equal(metadata.sas_metadata, generated_metadata)
    assert torch.equal(
        metadata.slot_mapping,
        spec_slot_mapping[0][: builder.num_actual_tokens],
    )
    assert torch.equal(
        metadata.start_pos,
        torch.tensor([6, 5], dtype=torch.int32),
    )
    assert metadata.qli_metadata is None
    assert metadata.cos is cos
    assert metadata.sin is sin


def _make_req_metadata(layer_name: str = "layer") -> AscendDSAReqMetadata:
    return AscendDSAReqMetadata(
        block_table=torch.zeros((2, 1), dtype=torch.int32),
        seq_lens=torch.ones(2, dtype=torch.int32),
        slot_mapping=None,
        storage_block_size=128,
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        sin=cast(Any, {layer_name: torch.zeros(1)}),
        cos=cast(Any, {layer_name: torch.ones(1)}),
    )


def _make_impl(
    impl_cls: type[AscendDSAImpl] = AscendDSAImpl,
    overlap_enabled: bool = False,
    **extra_kwargs,
) -> AscendDSAImpl:
    linear = MagicMock()
    with (
        patch(
            "vllm_ascend.attention.dsa_v1.CVLinearWrapper",
            side_effect=lambda layer: layer,
        ),
        patch(
            "vllm_ascend.attention.dsa_v1.get_ascend_config",
            return_value=SimpleNamespace(multistream_dsv4_dsa_overlap=overlap_enabled),
        ),
        patch(
            "vllm_ascend.attention.context_parallel.dsa_cp.enable_pcp_o_proj_weight_sharding",
            return_value=False,
        ),
        patch(
            "vllm_ascend.attention.context_parallel.dsa_cp.get_pcp_group",
            return_value=SimpleNamespace(world_size=2, rank_in_group=0),
        ),
        patch(
            "vllm_ascend.attention.context_parallel.dsa_cp.get_tp_group",
            return_value=SimpleNamespace(world_size=1, rank_in_group=0),
        ),
    ):
        return impl_cls(
            n_heads=1,
            scale=1.0,
            n_local_heads=1,
            q_lora_rank=2,
            o_lora_rank=2,
            head_dim=2,
            rope_head_dim=1,
            nope_head_dim=1,
            n_groups=1,
            n_local_groups=1,
            window_size=16,
            compress_ratio=1,
            vllm_config=SimpleNamespace(
                lora_config=None,
                cache_config=SimpleNamespace(cache_dtype="auto"),
                parallel_config=SimpleNamespace(
                    prefill_context_parallel_size=2,
                    decode_context_parallel_size=1,
                    pcp_shard_decode_requests=True,
                ),
            ),
            wq_a=linear,
            wq_b=linear,
            wkv=linear,
            q_norm=linear,
            q_norm_without_weight=linear,
            kv_norm=linear,
            indexer=None,
            compressor=None,
            wo_a=linear,
            wo_b=linear,
            eps=1e-6,
            attn_sink=None,
            swa_cache_layer=SimpleNamespace(prefix="swa_cache"),
            **extra_kwargs,
        )


def test_forward_runs_mixed_prefill_and_decode_in_one_attention_call():
    impl = _make_impl()
    layer_name = "model.layers.0.self_attn.attn"
    swa_name = "model.layers.0.self_attn.swa_cache"
    impl.swa_cache_layer = SimpleNamespace(prefix=swa_name)
    hidden_states = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    unified_output = torch.arange(10, dtype=torch.float32).reshape(5, 1, 2)
    output = torch.empty((5, 2), dtype=torch.float32)
    metadata = AscendDSAMetadata(
        num_actual_tokens=5,
        num_decodes=1,
        num_decode_tokens=2,
        num_prefills=1,
        req_metadata=_make_req_metadata(layer_name),
    )
    captured_o_proj_input: list[torch.Tensor] = []

    def fake_o_proj(
        o_proj_input: torch.Tensor,
        output_tensor: torch.Tensor,
    ) -> torch.Tensor:
        captured_o_proj_input.append(o_proj_input.clone())
        output_tensor.copy_(o_proj_input.view(5, 2))
        return output_tensor

    with (
        patch(
            "vllm_ascend.ascend_forward_context.get_forward_context",
            return_value=SimpleNamespace(num_tokens=5, additional_kwargs={"num_tokens": 5}),
        ),
        patch("vllm_ascend.attention.dsa_v1.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.dsa_v1.get_swa_save_layer_name", return_value=swa_name) as save_name,
        patch("vllm_ascend.attention.dsa_v1.maybe_save_kv_layer_to_connector") as save,
        patch.object(
            torch.ops.vllm,
            "maybe_all_gather_and_maybe_unpad",
            create=True,
            side_effect=lambda tensor, _: tensor,
        ),
        patch.object(
            torch.ops._C_ascend,
            "inplace_partial_rotary_mul",
            create=True,
        ),
        patch.object(
            impl,
            "_forward_attention",
            return_value=unified_output,
        ) as forward_attention,
        patch.object(impl, "_forward_o_proj", side_effect=fake_o_proj),
    ):
        actual = impl.forward(
            layer_name=layer_name,
            hidden_states=hidden_states,
            kv_cache=(torch.empty(0),),
            attn_metadata={swa_name: metadata},
            output=output,
        )

    assert actual is output
    save_name.assert_called_once_with(layer_name, swa_name)
    save.assert_called_once()
    assert save.call_args.args[0] == swa_name
    assert len(captured_o_proj_input) == 1
    assert torch.equal(captured_o_proj_input[0], unified_output)
    forward_attention.assert_called_once()
    call = forward_attention.call_args
    assert torch.equal(call.args[1], hidden_states)
    assert call.args[3].attention is None
    assert call.args[3].swa is metadata
    assert call.args[4] is False
    assert call.kwargs == {"prepared_query": None}


@pytest.mark.parametrize(
    ("num_prefills", "num_decodes", "num_decode_tokens"),
    [
        (0, 2, 3),
        (2, 0, 0),
        (1, 1, 1),
    ],
    ids=["decode_only", "prefill_only", "mixed"],
)
def test_forward_attention_routes_unified_req_metadata(
    num_prefills: int,
    num_decodes: int,
    num_decode_tokens: int,
):
    impl = _make_impl()
    impl.multistream_dsv4_dsa_overlap = True
    hidden_states = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    q = torch.arange(6, dtype=torch.float32).reshape(3, 1, 2)
    attention_output = torch.full((3, 1, 2), 7.0)
    cos = torch.ones((5, 1, 1, 2))
    sin = torch.zeros((5, 1, 1, 2))
    slot_mapping = torch.arange(6, dtype=torch.int32).reshape(3, 2)
    sas_metadata = torch.arange(SAS_METADATA_BUFFER_SIZE, dtype=torch.int32)
    req_metadata = AscendDSAReqMetadata(
        block_table=torch.tensor([[1], [2]], dtype=torch.int32),
        seq_lens=torch.tensor([8, 6], dtype=torch.int32),
        slot_mapping=slot_mapping,
        storage_block_size=128,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        sin=cast(Any, {"layer": sin}),
        cos=cast(Any, {"layer": cos}),
        sas_metadata=sas_metadata,
        ori_win_left=7,
        ori_win_right=0,
    )
    metadata = AscendDSAMetadata(
        num_actual_tokens=3,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        req_metadata=req_metadata,
    )
    swa_kv_cache = torch.empty(0)
    events: list[str] = []

    def run_attention(*args, **kwargs):
        events.append("attention")
        return (attention_output,)

    sparse_attn_op = MagicMock(side_effect=run_attention)

    def add_extra_kwargs(extra_kwargs: dict[str, Any], **kwargs) -> None:
        extra_kwargs.update(kwargs)

    plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_op=sparse_attn_op,
        get_dsa_sparse_attn_base_kwargs={},
    )
    plan.add_dsa_sparse_attn_extra_kwargs.side_effect = add_extra_kwargs

    transfer_window = MagicMock()
    transfer_window.return_value.__enter__.side_effect = lambda: events.append("record")
    with (
        patch.object(
            DeviceOperator,
            "unpack_dsa_forward_kv_cache",
            return_value=(
                torch.empty(0),
                swa_kv_cache,
                torch.empty(0),
                torch.empty(0),
                torch.empty(0),
                None,
            ),
        ),
        patch.object(
            impl,
            "_mla_prolog_multistream",
            return_value=(q, torch.empty(0), None, None),
        ) as mla_prolog,
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
        patch("vllm_ascend.attention.dsa_v1.notify_kv_cache_written"),
        patch(
            "vllm_ascend.attention.dsa_v1.wait_for_device_metadata",
            side_effect=lambda *_: events.append("wait"),
        ),
        patch("vllm_ascend.attention.dsa_v1.attention_transfer_window", transfer_window),
    ):
        layer_metadata = impl._get_layer_metadata(
            "layer",
            {"swa_cache": metadata},
        )
        actual = impl._forward_attention(
            layer_name="layer",
            hidden_states=hidden_states,
            kv_cache=(torch.empty(0),),
            layer_metadata=layer_metadata,
        )

    assert actual is attention_output
    assert events == ["wait", "record", "attention"]
    mla_call = mla_prolog.call_args
    assert torch.equal(mla_call.args[0], hidden_states)
    assert torch.equal(mla_call.args[1], cos[:3])
    assert torch.equal(mla_call.args[2], sin[:3])
    assert mla_call.args[3] is swa_kv_cache
    assert mla_call.args[4] is slot_mapping
    assert mla_call.kwargs["is_prefill"] is bool(num_prefills)
    sparse_call = sparse_attn_op.call_args
    assert sparse_call.args[0] is q
    assert sparse_call.kwargs["ori_kv"] is swa_kv_cache
    assert sparse_call.kwargs["ori_block_table"] is req_metadata.block_table
    assert sparse_call.kwargs["cu_seqlens_q"] is req_metadata.query_start_loc
    assert sparse_call.kwargs["seqused_kv"] is req_metadata.seq_lens
    assert sparse_call.kwargs["metadata"] is sas_metadata
    if num_prefills:
        assert sparse_call.kwargs["cu_seqlens_ori_kv"] is req_metadata.query_start_loc
    else:
        assert "cu_seqlens_ori_kv" not in sparse_call.kwargs


class TestAscendDSAComponentMetadata:
    def test_routes_c4_metadata_by_cache_prefix(self):
        impl = _make_impl()
        impl.compress_ratio = 4
        impl.compressor = SimpleNamespace(state_cache=SimpleNamespace(prefix="compressor.state_cache"))
        impl.indexer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="indexer.k_cache"),
            compressor=SimpleNamespace(state_cache=SimpleNamespace(prefix="indexer.compressor.state_cache")),
        )
        attention_metadata = cast(Any, object())
        compressor_state_metadata = cast(Any, object())
        indexer_cache_metadata = cast(Any, object())
        indexer_state_metadata = cast(Any, object())
        swa_metadata = cast(Any, object())

        actual = impl._get_layer_metadata(
            "layer",
            {
                "layer": attention_metadata,
                "compressor.state_cache": compressor_state_metadata,
                "indexer.k_cache": indexer_cache_metadata,
                "indexer.compressor.state_cache": indexer_state_metadata,
                "swa_cache": swa_metadata,
            },
        )

        assert actual.attention is attention_metadata
        assert actual.swa is swa_metadata
        assert actual.compressor is not None
        assert actual.compressor.cache is attention_metadata
        assert actual.compressor.state is compressor_state_metadata
        assert actual.indexer is not None
        assert actual.indexer.compressor.cache is indexer_cache_metadata
        assert actual.indexer.compressor.state is indexer_state_metadata


class TestAscendDSACompressedCacheRouting:
    def test_c4_delegates_through_indexer_overlap_plan(self):
        impl = _make_impl()
        impl.compress_ratio = 4
        impl.multistream_dsv4_dsa_overlap = False
        compressed_kv = torch.ones((1, 1, 4))
        compress_slot_mapping = torch.zeros((1, 2), dtype=torch.int32)
        impl.compressor = MagicMock(return_value=(compressed_kv, compress_slot_mapping))
        topk_indices = torch.tensor([[[1, 2, 3]]], dtype=torch.int32)
        impl.indexer = MagicMock(return_value=topk_indices)
        compressor_metadata = AscendCompressorMetadata(
            cache=cast(Any, object()),
            state=cast(Any, object()),
        )
        indexer_metadata = AscendIndexerMetadata(compressor=compressor_metadata)
        layer_metadata = AscendDSALayerMetadata(
            attention=cast(Any, object()),
            swa=cast(Any, object()),
            compressor=compressor_metadata,
            indexer=indexer_metadata,
        )
        hidden_states = torch.ones((1, 4))
        qr = torch.ones((1, 4))
        kv_cache = (torch.empty(0),)
        compress_kv_cache = torch.empty(0)
        state_cache = torch.empty(0)
        plan = _mock_dsa_kv_plan()

        with patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan):
            actual = impl._maybe_update_compressed_caches_and_select_topk(
                layer_name="model.layers.0.self_attn.attn",
                hidden_states=hidden_states,
                qr=qr,
                kv_cache=kv_cache,
                layer_metadata=layer_metadata,
                qr_pertoken_scale=None,
                compress_kv_cache=compress_kv_cache,
                state_cache=state_cache,
            )
            indexer_call = impl.indexer.call_args
            overlap_plan = indexer_call.kwargs["overlap_plan"]
            actual_kv, actual_mapping = overlap_plan.compute_attention_compressed_kv()
            overlap_plan.scatter_attention_compressed_kv(actual_kv, actual_mapping)

        assert actual is topk_indices
        assert indexer_call.kwargs["layer_name"] == "model.layers.0.self_attn.attn"
        assert indexer_call.kwargs["hidden_states"] is hidden_states
        assert indexer_call.kwargs["qr"] is qr
        assert indexer_call.kwargs["kv_cache"] is kv_cache
        assert indexer_call.kwargs["metadata"] is indexer_metadata
        assert indexer_call.kwargs["write_cache"] is True
        assert isinstance(overlap_plan, IndexerOverlapPlan)
        assert overlap_plan.aux_stream is None
        impl.compressor.assert_called_once_with(
            hidden_states=hidden_states,
            state_cache=state_cache,
            metadata=compressor_metadata,
        )
        plan.dsa_kv_compress_scatter.assert_called_once_with(
            compress_kv_cache,
            compressed_kv,
            compress_slot_mapping,
        )

    @pytest.mark.parametrize("write_cache", [True, False], ids=["normal", "prepared"])
    def test_c128_delegates_directly_to_compressor(self, write_cache: bool):
        impl = _make_impl()
        impl.compress_ratio = 128
        compressed_kv = torch.ones((1, 1, 4))
        compress_slot_mapping = torch.zeros((1, 2), dtype=torch.int32)
        impl.compressor = MagicMock(return_value=(compressed_kv, compress_slot_mapping))
        compressor_metadata = AscendCompressorMetadata(
            cache=cast(Any, object()),
            state=cast(Any, object()),
        )
        layer_metadata = AscendDSALayerMetadata(
            attention=cast(Any, object()),
            swa=cast(Any, object()),
            compressor=compressor_metadata,
        )
        hidden_states = torch.ones((1, 4))
        state_cache = torch.empty(0)
        compress_kv_cache = torch.empty(0)
        plan = _mock_dsa_kv_plan()

        with patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan):
            actual = impl._maybe_update_compressed_caches_and_select_topk(
                layer_name="layer",
                hidden_states=hidden_states,
                qr=torch.ones((1, 4)),
                kv_cache=(torch.empty(0),),
                layer_metadata=layer_metadata,
                qr_pertoken_scale=None,
                compress_kv_cache=compress_kv_cache,
                state_cache=state_cache,
                write_cache=write_cache,
            )

        assert actual is None
        if write_cache:
            impl.compressor.assert_called_once_with(
                hidden_states=hidden_states,
                state_cache=state_cache,
                metadata=compressor_metadata,
            )
            plan.dsa_kv_compress_scatter.assert_called_once_with(
                compress_kv_cache,
                compressed_kv,
                compress_slot_mapping,
            )
        else:
            impl.compressor.assert_not_called()
            plan.dsa_kv_compress_scatter.assert_not_called()


@pytest.mark.parametrize(
    ("compress_ratio", "cache_is_prepared"),
    [(4, False), (128, False), (4, True)],
    ids=["c4_normal", "c128_normal", "c4_prepared"],
)
def test_forward_attention_sets_compressed_kv_args(
    compress_ratio: int,
    cache_is_prepared: bool,
):
    impl = _make_impl()
    impl.compress_ratio = compress_ratio
    impl.multistream_dsv4_dsa_overlap = False
    hidden_states = torch.ones((2, 4))
    q = torch.ones((2, 1, 2))
    qr = torch.ones((2, 2))
    attention_output = torch.full((2, 1, 2), 9.0)
    cos = torch.ones((2, 1, 1, 2))
    sin = torch.zeros((2, 1, 1, 2))
    query_start_loc = torch.tensor([0, 2], dtype=torch.int32)
    seq_lens = torch.tensor([4], dtype=torch.int32)
    common_req = AscendDSAReqMetadata(
        block_table=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=seq_lens,
        slot_mapping=None,
        storage_block_size=128,
        query_start_loc=query_start_loc,
        sin=cast(Any, {"layer": sin}),
        cos=cast(Any, {"layer": cos}),
        sas_metadata=torch.zeros(SAS_METADATA_BUFFER_SIZE, dtype=torch.int32),
        cu_cmp_seqlen_list=torch.tensor([0, 1], dtype=torch.int32),
    )
    swa_req = AscendDSAReqMetadata(
        block_table=torch.tensor([[5]], dtype=torch.int32),
        seq_lens=seq_lens,
        slot_mapping=torch.tensor([[0, 0], [0, 1]], dtype=torch.int32),
        storage_block_size=128,
        query_start_loc=query_start_loc,
    )
    attention_metadata = AscendDSAMetadata(2, 0, 0, 1, req_metadata=common_req)
    compressor_metadata = AscendCompressorMetadata(
        cache=attention_metadata,
        state=cast(Any, object()),
    )
    layer_metadata = AscendDSALayerMetadata(
        attention=attention_metadata,
        swa=AscendDSAMetadata(2, 0, 0, 1, req_metadata=swa_req),
        compressor=compressor_metadata,
    )
    compress_kv_cache = torch.empty(0)
    swa_kv_cache = torch.empty(0)
    state_cache = torch.empty(0)
    topk_indices = torch.tensor([[[1, 2, 3]]], dtype=torch.int32) if compress_ratio == 4 else None
    sparse_attn_op = MagicMock(return_value=(attention_output,))

    def add_extra_kwargs(extra_kwargs: dict[str, Any], **kwargs) -> None:
        extra_kwargs.update(kwargs)

    plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_op=sparse_attn_op,
        get_dsa_sparse_attn_base_kwargs={},
    )
    plan.add_dsa_sparse_attn_extra_kwargs.side_effect = add_extra_kwargs

    with (
        patch.object(
            DeviceOperator,
            "unpack_dsa_forward_kv_cache",
            return_value=(
                compress_kv_cache,
                swa_kv_cache,
                state_cache,
                None,
                None,
                None,
            ),
        ),
        patch.object(
            impl,
            "_mla_prolog_single_stream",
            return_value=(q, qr, None),
        ) as single_stream_prolog,
        patch.object(
            impl,
            "_maybe_update_compressed_caches_and_select_topk",
            return_value=topk_indices,
        ) as update_compressed_caches,
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
        patch("vllm_ascend.attention.dsa_v1.notify_kv_cache_written"),
        patch("vllm_ascend.attention.dsa_v1.attention_transfer_window"),
    ):
        actual = impl._forward_attention(
            "layer",
            hidden_states,
            (torch.empty(0),),
            layer_metadata,
            cache_is_prepared,
        )

    assert actual is attention_output
    assert single_stream_prolog.call_args.kwargs["write_swa_cache"] is not cache_is_prepared
    update_call = update_compressed_caches.call_args
    assert update_call.kwargs["layer_name"] == "layer"
    assert update_call.kwargs["hidden_states"] is hidden_states
    assert update_call.kwargs["layer_metadata"] is layer_metadata
    assert update_call.kwargs["compress_kv_cache"] is compress_kv_cache
    assert update_call.kwargs["state_cache"] is state_cache
    assert update_call.kwargs["write_cache"] is not cache_is_prepared
    sparse_kwargs = sparse_attn_op.call_args.kwargs
    assert sparse_kwargs["cmp_kv"] is compress_kv_cache
    assert sparse_kwargs["cmp_block_table"] is common_req.block_table
    assert sparse_kwargs["cmp_mask_mode"] == 3
    assert sparse_kwargs["cmp_ratio"] == compress_ratio
    assert sparse_kwargs["cu_seqlens_cmp_kv"] is common_req.cu_cmp_seqlen_list
    if compress_ratio == 4:
        assert sparse_kwargs["cmp_sparse_indices"] is topk_indices
    else:
        assert "cmp_sparse_indices" not in sparse_kwargs


@pytest.mark.parametrize("use_fp8", [False, True])
def test_a5_o_proj_without_otp_preserves_group_order(use_fp8):
    impl = _make_impl()
    impl.n_local_groups = 2
    impl.support_fp8_attention = True
    impl.wo_a = SimpleNamespace(
        weight=torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [0.0, 3.0]]]),
        weight_scale=torch.zeros(1, dtype=torch.uint8) if use_fp8 else None,
    )
    impl.wo_b = lambda x: x
    o_proj_input = torch.arange(12, dtype=torch.float32).view(3, 2, 2)
    output = torch.empty(3, 4)
    expected = torch.cat((o_proj_input[:, 0], o_proj_input[:, 1] * torch.tensor([2.0, 3.0])), dim=1)

    def grouped_projection(x, weight, **_kwargs):
        return torch.bmm(x.transpose(0, 1), weight).transpose(0, 1)

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=False),
        patch("vllm_ascend.attention.dsa_v1.get_otp_group") as otp_group,
        patch("vllm_ascend.attention.dsa_v1.dist.all_to_all_single") as all_to_all,
        patch("vllm_ascend.attention.dsa_v1.dist.reduce_scatter_tensor") as reduce_scatter,
        patch(
            "vllm_ascend.attention.dsa_v1.torch_npu.npu_dynamic_mx_quant",
            side_effect=lambda x, **_kwargs: (x, torch.zeros(1, dtype=torch.uint8)),
        ) as quant,
        patch(
            "vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_quant_batchmatmul",
            side_effect=grouped_projection,
            create=True,
        ) as fp8_batched,
        patch(
            "vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul",
            side_effect=grouped_projection,
        ) as bf16_batched,
    ):
        impl._forward_o_proj(o_proj_input, output)

    torch.testing.assert_close(output, expected)
    assert quant.call_count == fp8_batched.call_count == int(use_fp8)
    assert bf16_batched.call_count == int(not use_fp8)
    otp_group.assert_not_called()
    all_to_all.assert_not_called()
    reduce_scatter.assert_not_called()


def test_grouped_bf16_o_proj_uses_transpose_batchmatmul():
    """With several local groups the bf16 o_proj keeps the transpose kernel;
    the single-group small-batch case is covered by the plain-matmul tests."""
    impl = _make_impl()
    impl.n_local_groups = 2
    impl.support_fp8_attention = True
    impl.wo_a = SimpleNamespace(weight=torch.randn(2, 2, 2), weight_scale=None)
    impl.wo_b = lambda x: x
    o_proj_input = torch.randn(4, 2, 2)
    output = torch.empty(4, 4)
    projected = torch.randn(4, 2, 2)

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=False),
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul", return_value=projected) as batched,
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_dynamic_mx_quant") as quant,
    ):
        impl._forward_o_proj(o_proj_input, output)

    batched.assert_called_once()
    quant.assert_not_called()
    torch.testing.assert_close(output, projected.reshape(4, -1))


def test_single_group_small_batch_wo_a_uses_plain_matmul():
    """TP >= o_groups with an unquantized bf16 wo_a and a decode-sized batch:
    the o_proj low-rank projection runs the plain 2D matmul on the same 3D ND
    weight instead of npu_transpose_batchmatmul."""
    impl = _make_impl()
    impl.n_local_groups = 1
    impl.support_fp8_attention = False
    weight = torch.randn(1, 4, 2)  # [1, group_hidden, o_lora_local], ND
    impl.wo_a = SimpleNamespace(weight=weight, weight_scale=None)
    impl.wo_b = lambda x: x
    o_proj_input = torch.randn(5, 1, 4)
    output = torch.empty(5, 2)

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=False),
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul") as batched,
    ):
        impl._forward_o_proj(o_proj_input, output)

    batched.assert_not_called()
    expected = torch.matmul(o_proj_input.view(5, 4), weight.view(4, 2))
    torch.testing.assert_close(output, expected)


def test_single_group_wo_a_matmul_at_small_m_limit_boundary():
    """num_tokens == WO_A_SMALL_M_LIMIT still dispatches to the plain matmul;
    one token above it falls back to npu_transpose_batchmatmul."""
    impl = _make_impl()
    impl.n_local_groups = 1
    impl.support_fp8_attention = False
    weight = torch.randn(1, 4, 2)
    base = AscendDeepseekV4GroupedWoA.__new__(AscendDeepseekV4GroupedWoA)
    torch.nn.Module.__init__(base)
    base.n_local_groups = 1
    base.support_fp8_attention = False
    base.weight = torch.nn.Parameter(weight, requires_grad=False)
    impl.wo_a = base
    impl.wo_b = lambda x: x
    projected = torch.randn(WO_A_SMALL_M_LIMIT + 1, 1, 2)

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=False),
        patch(
            "vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul",
            return_value=projected,
        ) as batched,
    ):
        o_proj_input = torch.randn(WO_A_SMALL_M_LIMIT, 1, 4)
        output = torch.empty(WO_A_SMALL_M_LIMIT, 2)
        impl._forward_o_proj(o_proj_input, output)
        batched.assert_not_called()

        o_proj_input = torch.randn(WO_A_SMALL_M_LIMIT + 1, 1, 4)
        output = torch.empty(WO_A_SMALL_M_LIMIT + 1, 2)
        impl._forward_o_proj(o_proj_input, output)
        batched.assert_called_once()

    expected = projected.reshape(WO_A_SMALL_M_LIMIT + 1, -1)
    torch.testing.assert_close(output, expected)


def test_single_group_after_otp_keeps_transpose_batchmatmul():
    impl = _make_impl()
    impl.n_local_groups = 2
    impl.support_fp8_attention = False
    base = AscendDeepseekV4GroupedWoA.__new__(AscendDeepseekV4GroupedWoA)
    torch.nn.Module.__init__(base)
    base.n_local_groups = 1
    base.support_fp8_attention = False
    base.weight = torch.nn.Parameter(torch.randn(1, 4, 2), requires_grad=False)
    impl.wo_a = base
    exchanged_input = torch.randn(5, 1, 4)
    expected = torch.randn(5, 1, 2)

    with patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul", return_value=expected) as batched:
        actual = impl._wo_a_bmm(exchanged_input)

    batched.assert_called_once()
    assert actual is expected


@pytest.mark.parametrize("internal_layout", [False, True])
def test_non_nd_wo_a_single_group_keeps_transpose_batchmatmul(internal_layout):
    """Quantized and private-layout weights use the transpose path."""
    impl = _make_impl()
    impl.n_local_groups = 1
    impl.support_fp8_attention = False
    impl.wo_a = SimpleNamespace(weight=torch.randn(1, 4, 2), weight_scale=None if internal_layout else torch.zeros(1))
    impl.wo_b = lambda x: x
    o_proj_input = torch.randn(5, 1, 4)
    output = torch.empty(5, 2)
    projected = torch.randn(5, 1, 2)

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=False),
        patch("vllm_ascend.models.deepseek_v4.grouped_wo_a.is_internal_npu_format", return_value=internal_layout),
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul", return_value=projected) as batched,
    ):
        impl._forward_o_proj(o_proj_input, output)

    batched.assert_called_once()
    torch.testing.assert_close(output, projected.reshape(5, -1))


@pytest.mark.parametrize("allow_overlap", [False, True])
@pytest.mark.parametrize("enable_lora", [False, True])
def test_a5_bf16_multistream_overlap_follows_lora_config(allow_overlap, enable_lora):
    linear = MagicMock()
    ascend_config = SimpleNamespace(multistream_dsv4_dsa_overlap=allow_overlap)
    with (
        patch(
            "vllm_ascend.attention.dsa_v1.CVLinearWrapper",
            side_effect=lambda layer: layer,
        ),
        patch(
            "vllm_ascend.attention.dsa_v1.get_ascend_config",
            return_value=ascend_config,
        ),
        patch(
            "vllm_ascend.attention.dsa_v1.is_a5_bf16_kv_enabled",
            return_value=True,
        ),
    ):
        impl = AscendDSAImpl(
            n_heads=1,
            scale=1.0,
            n_local_heads=1,
            q_lora_rank=2,
            o_lora_rank=2,
            head_dim=2,
            rope_head_dim=1,
            nope_head_dim=1,
            n_groups=1,
            n_local_groups=1,
            window_size=16,
            compress_ratio=4,
            vllm_config=SimpleNamespace(
                lora_config=object() if enable_lora else None,
                cache_config=SimpleNamespace(cache_dtype="bfloat16"),
            ),
            wq_a=linear,
            wq_b=linear,
            wkv=linear,
            q_norm=linear,
            q_norm_without_weight=linear,
            kv_norm=linear,
            indexer=None,
            compressor=None,
            wo_a=linear,
            wo_b=linear,
            eps=1e-6,
            attn_sink=None,
            swa_cache_layer=SimpleNamespace(prefix="swa_cache"),
        )
    assert impl.multistream_dsv4_dsa_overlap is (allow_overlap and not enable_lora)
    assert ascend_config.multistream_dsv4_dsa_overlap is allow_overlap


def test_multistream_prolog_scatters_flat_swa_kv_on_aux_stream():
    impl = _make_impl()
    hidden_states = torch.randn(2, 4)
    cos = torch.ones(2, 1, 1, 1)
    sin = torch.zeros(2, 1, 1, 1)
    swa_kv_cache = torch.zeros(2, 2, 1, 2)
    slot_mapping = torch.tensor([0, 1], dtype=torch.int32)
    q_out = torch.randn(2, 2)

    aux_depth = {"n": 0}
    scatter_inside_aux: list[bool] = []

    class _StreamSwitch:
        def __enter__(self):
            aux_depth["n"] += 1
            return self

        def __exit__(self, *args):
            aux_depth["n"] -= 1
            return False

    def fake_switch(stream, enabled=True):
        assert enabled
        stream.wait_event.assert_called_once_with(main_stream.record_event.return_value)
        stream.wait_event.reset_mock()
        return _StreamSwitch()

    def fake_scatter(*_args, **_kwargs):
        scatter_inside_aux.append(aux_depth["n"] > 0)

    # Use a separate KV quantizer so the first fork is exercised too.
    impl.cv_wkv = MagicMock(_quant_method=None)
    impl.cv_wq_a.quantize = MagicMock(return_value=(hidden_states, None))
    impl.cv_wq_a.matmul = MagicMock(return_value=hidden_states)
    impl.cv_wkv.quantize = MagicMock(return_value=(hidden_states, None))
    impl.cv_wkv.matmul = MagicMock(return_value=hidden_states)
    impl.kv_norm = MagicMock(side_effect=lambda tensor: tensor)
    impl.q_norm = MagicMock(side_effect=lambda tensor: tensor)
    impl.cv_wq_b.matmul = MagicMock(return_value=q_out)
    plan = _mock_dsa_kv_plan()
    plan.dsa_kv_compress_scatter.side_effect = fake_scatter
    main_stream = MagicMock()
    aux_stream = MagicMock()

    with (
        patch.object(torch.npu, "current_stream", side_effect=lambda: aux_stream if aux_depth["n"] else main_stream),
        patch("vllm_ascend.attention.dsa_v1.dsv4_dsa_overlap_stream", return_value=aux_stream),
        patch("vllm_ascend.attention.dsa_v1.npu_stream_switch", side_effect=fake_switch),
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
        patch.object(torch.ops._C_ascend, "inplace_partial_rotary_mul", create=True),
        patch.object(DeviceOperator, "apply_dsa_q_rms", side_effect=lambda query, *_args, **_kwargs: query),
    ):
        impl._mla_prolog_multistream(hidden_states, cos, sin, swa_kv_cache, slot_mapping)

    impl.cv_wkv.quantize.assert_called_once_with(hidden_states)
    assert scatter_inside_aux == [True]
    plan.dsa_kv_compress_scatter.assert_called_once()
    main_stream.wait_stream.assert_called_once_with(aux_stream)


def test_indexer_overlap_keeps_aux_stream_for_flat_bf16_slots():
    impl = _make_impl()
    impl.compress_ratio = 4
    impl.multistream_dsv4_dsa_overlap = True
    impl.compressor = MagicMock(return_value=(torch.ones((1, 1, 4)), torch.zeros((1,), dtype=torch.int32)))
    impl.indexer = MagicMock(return_value=torch.tensor([[[1, 2, 3]]], dtype=torch.int32))
    compressor_metadata = AscendCompressorMetadata(
        cache=cast(Any, object()),
        state=cast(Any, object()),
    )
    layer_metadata = AscendDSALayerMetadata(
        attention=cast(Any, object()),
        swa=cast(Any, object()),
        compressor=compressor_metadata,
        indexer=AscendIndexerMetadata(compressor=compressor_metadata),
    )
    overlap_stream = object()

    with (
        patch("vllm_ascend.attention.dsa_v1.dsv4_dsa_overlap_stream", return_value=overlap_stream),
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=_mock_dsa_kv_plan()),
    ):
        impl._maybe_update_compressed_caches_and_select_topk(
            layer_name="model.layers.0.self_attn.attn",
            hidden_states=torch.ones((1, 4)),
            qr=torch.ones((1, 4)),
            kv_cache=(torch.empty(0),),
            layer_metadata=layer_metadata,
            qr_pertoken_scale=None,
            compress_kv_cache=torch.empty(0),
            state_cache=torch.empty(0),
        )

    overlap_plan = impl.indexer.call_args.kwargs["overlap_plan"]
    assert overlap_plan.aux_stream is overlap_stream


def test_prepared_cache_rejects_multistream_before_cache_access():
    impl = _make_impl()
    impl.multistream_dsv4_dsa_overlap = True

    with (
        patch.object(DeviceOperator, "unpack_dsa_forward_kv_cache") as unpack_cache,
        pytest.raises(
            RuntimeError,
            match="Prepared DSA caches require single-stream attention",
        ),
    ):
        impl._forward_attention(
            "layer",
            torch.empty((1, 4)),
            (torch.empty(0),),
            cast(Any, None),
            True,
        )

    unpack_cache.assert_not_called()


def test_dsa_backend_selects_pcp():
    from vllm.compilation.backends import set_model_tag

    config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=8))
    with patch("vllm_ascend.attention.utils.get_current_vllm_config", return_value=config):
        with set_model_tag("dspark_head"):
            assert AscendDSABackend.get_builder_cls() is AscendDSAMetadataBuilder
            assert AscendDSABackend.get_impl_cls() is AscendDSAImpl
        assert AscendDSABackend.get_builder_cls() is AscendDSAPCPMetadataBuilder
        assert AscendDSABackend.get_impl_cls() is AscendDSAPCPImpl
        assert (
            AscendDSAPCPMetadataBuilder.get_cudagraph_support(
                cast(Any, None),
                cast(Any, None),
            )
            is AttentionCGSupport.UNIFORM_BATCH
        )


def test_pcp_metadata_builds_global_view_when_batch_has_prefill():
    """Keep the PCP global path for mixed prefill/decode batches."""
    builder = AscendDSAPCPMetadataBuilder.__new__(AscendDSAPCPMetadataBuilder)
    builder._is_decode_sharded = False
    builder._pcp_world_size = 2
    builder._pcp_rank = 1
    builder._hidden_restore_idx_buffer = torch.empty(8, dtype=torch.int64)
    builder.model_config = SimpleNamespace(get_head_size=lambda: 512)

    raw_slot_mapping = torch.arange(6, dtype=torch.int64)
    hidden_restore_idx = torch.arange(5, dtype=torch.int64)
    global_batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=5,
        num_tokens_after_padding=5,
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        seq_lens=torch.tensor([4, 7], dtype=torch.int32),
        seq_lens_np=np.array([4, 7], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor([8, 8], dtype=torch.int32),
        num_computed_tokens_np=np.array([2, 4], dtype=np.int32),
        num_scheduled_tokens=np.array([2, 3], dtype=np.int32),
        dcp_local_seq_lens=None,
        positions=torch.arange(5, dtype=torch.int64),
        attn_state=object(),
        is_dummy=False,
        is_prefilling_np=np.array([False, True]),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        num_reqs_after_padding=2,
    )
    global_block_table = torch.tensor([[1], [2]], dtype=torch.int32)
    global_block_tables = (torch.empty(0), global_block_table)
    global_slot_mappings = torch.arange(14, dtype=torch.int64).view(2, 7)
    global_slot_mapping = global_slot_mappings[1, : global_batch.num_tokens]
    local_query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    local_common = SimpleNamespace(
        attn_state="local",
        query_start_loc=local_query_start_loc,
        query_start_loc_cpu=local_query_start_loc.clone(),
        num_actual_tokens=2,
        num_input_tokens=3,
        num_reqs=2,
    )
    common_attn_metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_input_tokens=3,
        slot_mapping=raw_slot_mapping,
        block_table_tensor=torch.tensor([[3]], dtype=torch.int32),
        max_seq_len=8,
        causal=True,
        replace=MagicMock(return_value=local_common),
    )
    gather_block_tables = MagicMock(return_value=global_block_tables)
    pcp_manager = AscendPCPManager(2, 1, torch.device("cpu"))
    pcp_manager._global_batch = global_batch
    pcp_manager._local_batch = SimpleNamespace(
        num_tokens=local_common.num_actual_tokens,
        num_tokens_after_padding=local_common.num_input_tokens,
        idx_mapping=global_batch.idx_mapping,
    )
    pcp_manager._local_gather_idx = torch.tensor([0, 4, -1], dtype=torch.int64)
    pcp_manager._block_tables = SimpleNamespace(
        gather_block_tables=gather_block_tables,
    )
    pcp_manager._global_batch_slot_mappings = global_slot_mappings
    pcp_manager._hidden_restore_idx = hidden_restore_idx
    pcp_context = pcp_manager.build_attention_context()
    assert pcp_context.segments_by_rank is None
    assert torch.equal(pcp_context.local_token_indices, torch.tensor([0, 4], dtype=torch.int64))
    global_metadata = AscendDSAMetadata(
        num_actual_tokens=5,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=2,
    )
    local_metadata = AscendDSAMetadata(
        num_actual_tokens=2,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
    )
    builder._global_metadata_builder = SimpleNamespace(
        build=MagicMock(return_value=global_metadata),
    )

    with patch.object(
        AscendDSAMetadataBuilder,
        "build",
        autospec=True,
        return_value=local_metadata,
    ) as build_local:
        common_attn_metadata.pcp_partitioned = True
        common_attn_metadata.pcp_context = pcp_context
        common_attn_metadata.pcp_cache_group_idx = 1
        actual = builder.build(
            0,
            common_attn_metadata,
            common_ratio_to_sas_metadata={"local": True},
            num_actual_reqs=2,
        )

    assert isinstance(actual, AscendDSAPCPMetadata)
    assert actual.num_actual_tokens == local_metadata.num_actual_tokens
    assert actual.global_dsa_metadata is global_metadata
    assert torch.equal(actual.hidden_restore_idx, hidden_restore_idx)
    assert actual.local_num_tokens_after_padding == 3
    gather_block_tables.assert_called_once_with(
        global_batch.idx_mapping,
        global_batch.num_reqs_after_padding,
    )
    common_attn_metadata.replace.assert_called_once()
    replace_kwargs = common_attn_metadata.replace.call_args.kwargs
    assert torch.equal(replace_kwargs["slot_mapping"], raw_slot_mapping.view(2, 3)[1])
    assert "block_table_tensor" not in replace_kwargs
    global_call = builder._global_metadata_builder.build.call_args
    global_common = global_call.args[1]
    assert global_common.num_actual_tokens == global_batch.num_tokens
    assert global_common.block_table_tensor is global_block_table
    assert torch.equal(global_common.slot_mapping, global_slot_mapping)
    assert global_common.attn_state is global_batch.attn_state
    assert global_call.kwargs["num_actual_reqs"] == global_batch.num_reqs
    assert global_call.kwargs["can_use_rope_cache"] is False
    assert global_call.kwargs["common_ratio_to_sas_metadata"] == {}
    assert build_local.call_args.args[2] is local_common
    assert build_local.call_args.kwargs["num_actual_reqs"] == 2


@pytest.mark.parametrize("is_dummy", [True, False], ids=["capture", "replay"])
def test_pcp_graph_decode_builds_only_local_metadata(is_dummy: bool):
    """Keep fixed graph shapes without building PCP-global decode metadata."""
    graph_size = 4
    num_actual_reqs = graph_size if is_dummy else 2
    num_actual_tokens = num_actual_reqs
    query_start_loc = (
        torch.arange(graph_size + 1, dtype=torch.int32)
        if is_dummy
        else torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    )
    expected_query_start_loc = torch.arange(graph_size + 1, dtype=torch.int32)
    seq_lens = torch.ones(graph_size, dtype=torch.int32) if is_dummy else torch.tensor([8, 9, 0, 0], dtype=torch.int32)

    builder = AscendDSAPCPMetadataBuilder.__new__(AscendDSAPCPMetadataBuilder)
    builder._is_decode_sharded = False
    builder._pcp_world_size = 2
    builder._pcp_rank = 1
    builder._hidden_restore_idx_buffer = torch.empty(8, dtype=torch.int64)
    builder.model_config = SimpleNamespace(get_head_size=lambda: 512)

    global_slot_mappings = (
        torch.tensor([[10, 11, 12, 13]], dtype=torch.int64)
        if is_dummy
        else torch.tensor([[10, 11, -1, -1]], dtype=torch.int64)
    )
    global_batch = SimpleNamespace(
        num_reqs=num_actual_reqs,
        num_reqs_after_padding=graph_size,
        num_tokens=num_actual_tokens,
        num_tokens_after_padding=graph_size,
        query_start_loc=query_start_loc.clone(),
        query_start_loc_np=query_start_loc.numpy().copy(),
        seq_lens=seq_lens.clone(),
        seq_lens_np=seq_lens.numpy().copy(),
        seq_lens_cpu_upper_bound=seq_lens.clone(),
        num_computed_tokens_np=np.arange(num_actual_reqs, dtype=np.int32),
        num_scheduled_tokens=np.ones(num_actual_reqs, dtype=np.int32),
        dcp_local_seq_lens=None,
        positions=torch.arange(graph_size, dtype=torch.int64),
        attn_state="global",
        is_dummy=is_dummy,
        is_prefilling_np=np.zeros(num_actual_reqs, dtype=np.bool_),
    )
    original_hidden_restore_idx = (
        torch.tensor([3, 1, 2, 0], dtype=torch.int64) if is_dummy else torch.tensor([1, 0, 7, 6], dtype=torch.int64)
    )
    pcp_context = AscendPCPAttentionContext(
        global_batch=global_batch,
        global_block_tables=(torch.arange(graph_size, dtype=torch.int32).view(-1, 1),),
        global_slot_mappings=global_slot_mappings,
        hidden_restore_idx=original_hidden_restore_idx,
    )

    local_slot_mapping = (
        torch.arange(20, 20 + 2 * graph_size, dtype=torch.int64)
        if is_dummy
        else torch.tensor([20, 21, -1, -1, -1, -1, -1, -1], dtype=torch.int64)
    )
    local_common = AscendCommonAttentionMetadata(
        query_start_loc=query_start_loc.clone(),
        query_start_loc_cpu=query_start_loc.clone(),
        seq_lens=seq_lens.clone(),
        seq_lens_cpu=seq_lens.clone(),
        seq_lens_cpu_upper_bound=seq_lens.clone(),
        num_reqs=graph_size,
        num_actual_tokens=num_actual_tokens,
        max_query_len=1,
        max_seq_len=16,
        block_table_tensor=torch.zeros((graph_size, 1), dtype=torch.int32),
        slot_mapping=local_slot_mapping,
        positions=torch.arange(graph_size, dtype=torch.int64),
        attn_state="local",
        num_input_tokens=graph_size,
        is_prefilling=torch.zeros(graph_size, dtype=torch.bool),
    )
    local_metadata = AscendDSAMetadata(
        num_actual_tokens=num_actual_tokens,
        num_decodes=graph_size,
        num_decode_tokens=num_actual_tokens,
        num_prefills=0,
    )
    builder._global_metadata_builder = SimpleNamespace(
        build=MagicMock(),
    )
    shared_local_metadata = {"local": True}

    with (
        patch.object(
            builder,
            "_prepare_graph_pcp_context",
            wraps=builder._prepare_graph_pcp_context,
        ) as prepare_pcp_context,
        patch.object(
            AscendDSAMetadataBuilder,
            "build",
            autospec=True,
            return_value=local_metadata,
        ) as build_local,
    ):
        local_common.pcp_context = pcp_context
        local_common.pcp_cache_group_idx = 0
        actual = builder.build(
            0,
            local_common,
            num_actual_reqs=num_actual_reqs,
            common_ratio_to_sas_metadata=shared_local_metadata,
        )

    expected_local_slots = (
        torch.full((graph_size,), -1, dtype=torch.int64)
        if is_dummy
        else torch.tensor([10, 11, -1, -1], dtype=torch.int64)
    )

    assert actual is local_metadata
    prepare_pcp_context.assert_not_called()
    builder._global_metadata_builder.build.assert_not_called()

    local_call = build_local.call_args
    built_local_common = local_call.args[2]
    assert built_local_common.num_reqs == graph_size
    assert built_local_common.num_actual_tokens == num_actual_tokens
    assert built_local_common.num_input_tokens == graph_size
    assert torch.equal(built_local_common.query_start_loc, expected_query_start_loc)
    assert torch.equal(built_local_common.query_start_loc_cpu, expected_query_start_loc)
    assert torch.equal(built_local_common.seq_lens, seq_lens)
    assert torch.equal(built_local_common.slot_mapping, expected_local_slots)
    assert local_call.kwargs["num_actual_reqs"] == num_actual_reqs
    assert local_call.kwargs["common_ratio_to_sas_metadata"] is shared_local_metadata["pcp_local"]
    assert builder.common_ratio_to_sas_metadata is shared_local_metadata


def test_pcp_metadata_provider_discards_unused_global_tasks():
    builder = AscendDSAPCPMetadataBuilder.__new__(AscendDSAPCPMetadataBuilder)
    local_task = DeviceMetadataTask(DeviceMetadataStage.INDEXER, MagicMock(), 1)
    global_compressor_task = DeviceMetadataTask(DeviceMetadataStage.COMPRESSOR, MagicMock(), 2)
    global_attention_task = DeviceMetadataTask(DeviceMetadataStage.ATTENTION, MagicMock(), 3)
    builder._device_metadata_tasks = (local_task,)
    builder._global_metadata_builder = SimpleNamespace(
        take_device_metadata_tasks=MagicMock(return_value=(global_compressor_task, global_attention_task)),
    )

    assert builder.take_device_metadata_tasks() == (global_compressor_task, local_task)
    assert builder._device_metadata_tasks == ()
    builder._global_metadata_builder.take_device_metadata_tasks.assert_called_once_with()


def test_pcp_graph_metadata_restores_mtp_query_offsets():
    common_metadata = MagicMock(spec=AscendCommonAttentionMetadata)
    common_metadata.num_reqs = 4
    common_metadata.num_input_tokens = 8
    common_metadata.is_prefilling = torch.zeros(2, dtype=torch.bool)
    common_metadata.query_start_loc = torch.tensor(
        [0, 2, 4, 4, 4],
        dtype=torch.int32,
    )
    common_metadata.query_start_loc_cpu = common_metadata.query_start_loc.clone()
    common_metadata.replace.return_value = common_metadata

    actual = AscendDSAPCPMetadataBuilder._build_graph_common_attn_metadata(
        common_metadata,
        num_actual_reqs=2,
    )

    assert actual is common_metadata
    expected_query_start_loc = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    replace_kwargs = common_metadata.replace.call_args.kwargs
    assert torch.equal(replace_kwargs["query_start_loc"], expected_query_start_loc)
    assert torch.equal(replace_kwargs["query_start_loc_cpu"], expected_query_start_loc)


def _attach_parallel_o_proj(impl, pcp_group, *, tp_group=None, decode_sharded=False):
    impl._parallel_o_proj = ParallelOProjection(
        impl.n_local_heads * impl.head_dim,
        impl.wo_b,
        config=WeightSwitchConfig.from_group(pcp_group, shard_axis="input"),
        tp_group=tp_group or SimpleNamespace(world_size=1, rank_in_group=0),
        pool=impl.o_proj_full_pools,
        pool_key="dsa_pcp_o_proj",
        project_full=AscendDSAImpl._forward_o_proj.__get__(impl),
        decode_sharded=decode_sharded,
        input_layer=impl.wo_a,
        input_projection=impl._wo_a_bmm,
        num_input_groups=impl.n_local_groups,
    )


@pytest.mark.parametrize("local_num_actual_tokens", [2, 0], ids=["local_tokens", "empty_rank"])
@pytest.mark.parametrize("shard_o_proj", [False, True])
@pytest.mark.parametrize("global_prefill,decode_sharded", [(True, False), (True, True), (False, True)])
@pytest.mark.parametrize("overlap_enabled", [False, True])
def test_pcp_forward_updates_global_caches_before_local_attention(
    local_num_actual_tokens: int,
    shard_o_proj: bool,
    global_prefill: bool,
    decode_sharded: bool,
    overlap_enabled: bool,
):
    """Exercise batched cache preparation, local attention, and empty ranks."""
    impl = _make_impl(AscendDSAPCPImpl, overlap_enabled=overlap_enabled)
    impl.enable_pcp_o_proj_weight_sharding = shard_o_proj
    impl._parallel_o_proj.enabled = shard_o_proj
    impl._parallel_o_proj._weight_switch_enabled = shard_o_proj
    impl._parallel_o_proj.decode_sharded = decode_sharded
    impl._parallel_o_proj.config = MagicMock()
    events = []
    weight_switches = []
    for _ in range(2):
        state = SimpleNamespace(handles=[])
        method = MagicMock()

        def gather(state, config):
            assert not state.handles
            events.append("weights")
            state.handles.append(MagicMock())

        def wait(state):
            assert state.handles
            events.append("wait")
            state.handles.clear()

        method.all_gather_weight.side_effect = gather
        method.wait_weight_all_gather.side_effect = wait
        weight_switches.append((MagicMock(), method, state))
    impl._parallel_o_proj._weight_switch_states = tuple(weight_switches)
    impl.compress_ratio = 4
    impl.compressor = SimpleNamespace(
        state_cache=SimpleNamespace(prefix="compressor.state_cache"),
    )
    impl.indexer = SimpleNamespace(
        skip_topk=False,
        k_cache=SimpleNamespace(prefix="indexer.k_cache"),
        compressor=SimpleNamespace(
            state_cache=SimpleNamespace(prefix="indexer.compressor.state_cache"),
        ),
        update_cache=MagicMock(),
    )

    global_num_tokens = 2
    restore_idx = torch.tensor([0, 5], dtype=torch.int64)
    cache_prefixes = [
        "layer",
        "compressor.state_cache",
        "indexer.compressor.state_cache",
        "indexer.k_cache",
        "swa_cache",
    ]
    global_dsa_metadata_by_prefix = {
        cache_prefix: AscendDSAMetadata(
            num_actual_tokens=global_num_tokens,
            num_decodes=0,
            num_decode_tokens=0,
            # A short prefill may be classified as decode by token-count
            # metadata; the global request-state flag must still select weights.
            num_prefills=0,
        )
        for cache_prefix in cache_prefixes
    }
    req_metadata = AscendDSAReqMetadata(
        block_table=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        slot_mapping=None,
        storage_block_size=32,
        query_start_loc=torch.tensor([0, local_num_actual_tokens], dtype=torch.int32),
        sin=cast(Any, {"layer": torch.zeros((4, 1, 1, 2))}),
        cos=cast(Any, {"layer": torch.ones((4, 1, 1, 2))}),
    )
    attn_metadata = {
        cache_prefix: AscendDSAPCPMetadata(
            num_actual_tokens=local_num_actual_tokens,
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=0,
            req_metadata=req_metadata if local_num_actual_tokens else None,
            local_num_tokens_after_padding=4,
            hidden_restore_idx=restore_idx,
            global_dsa_metadata=global_dsa_metadata_by_prefix[cache_prefix],
            pcp_has_global_prefill=global_prefill,
        )
        for cache_prefix in cache_prefixes
    }
    hidden_states = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    gathered_hidden_states = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    attention_output = torch.arange(
        local_num_actual_tokens * 2,
        dtype=torch.float32,
    ).reshape(local_num_actual_tokens, 1, 2)
    output = torch.full((4, 2), -1.0)
    captured_o_proj_inputs: list[torch.Tensor] = []

    def gather_hidden(*args, **kwargs):
        events.append("hidden")
        return gathered_hidden_states

    pcp_group = SimpleNamespace(all_gather=MagicMock(side_effect=gather_hidden))

    def fake_o_proj(o_proj_input: torch.Tensor, output_tensor: torch.Tensor) -> torch.Tensor:
        if shard_o_proj and global_prefill:
            for _, method, state in weight_switches:
                method.wait_weight_all_gather(state)
        events.append("projection")
        captured_o_proj_inputs.append(o_proj_input.clone())
        output_tensor.zero_()
        output_tensor[:local_num_actual_tokens].copy_(
            o_proj_input[:local_num_actual_tokens].reshape(local_num_actual_tokens, 2)
        )
        return output_tensor

    prepared_query = (object(), object(), object())
    caches = tuple(torch.empty(0) for _ in range(6))
    with (
        patch.object(
            torch.ops.vllm,
            "maybe_all_gather_and_maybe_unpad",
            create=True,
            side_effect=lambda tensor, _: tensor,
        ),
        patch.object(
            torch.ops._C_ascend,
            "inplace_partial_rotary_mul",
            create=True,
        ),
        patch.object(
            DeviceOperator,
            "unpack_dsa_forward_kv_cache",
            return_value=caches,
        ),
        patch("vllm_ascend.attention.context_parallel.dsa_cp.get_pcp_group", return_value=pcp_group),
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=False),
        patch.object(impl, "_update_global_swa_cache", side_effect=lambda *args: events.append("cache")) as update_swa,
        patch.object(impl, "_update_global_compressor_cache") as update_compressor,
        patch.object(
            impl,
            "_forward_attention",
            return_value=attention_output,
        ) as forward_attention,
        patch.object(impl, "_mla_prolog_single_stream", return_value=prepared_query) as query_prolog,
        patch("vllm_ascend.attention.dsa_v1.dsv4_dsa_overlap_stream"),
        patch("torch.npu.current_stream"),
        patch("torch.npu.stream"),
        patch.object(impl, "_forward_o_proj", side_effect=fake_o_proj),
        patch("vllm_ascend.attention.dsa_v1.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.dsa_v1.notify_kv_cache_written"),
        patch("vllm_ascend.attention.dsa_v1.maybe_save_kv_layer_to_connector"),
    ):
        # Repeated batches must not leave pending gathers for the next layer.
        num_calls = 2
        for _ in range(num_calls):
            events.clear()
            actual = impl.forward(
                layer_name="layer",
                hidden_states=hidden_states,
                kv_cache=caches,
                attn_metadata=attn_metadata,
                output=output,
            )
            assert events[0] == "hidden"
            if shard_o_proj and global_prefill:
                assert events.index("cache") < events.index("weights")
            if "projection" in events:
                assert events.index("cache") < events.index("projection")

    overlap = overlap_enabled and global_prefill and local_num_actual_tokens > 0
    assert query_prolog.call_count == (num_calls if overlap else 0)
    assert actual is output
    assert torch.equal(pcp_group.all_gather.call_args.args[0], hidden_states)
    assert pcp_group.all_gather.call_args.kwargs == {"dim": 0}
    assert update_swa.call_count == num_calls
    assert update_compressor.call_count == num_calls
    assert impl.indexer.update_cache.call_count == num_calls
    for _, method, state in weight_switches:
        assert method.all_gather_weight.call_count == (num_calls if shard_o_proj and global_prefill else 0)
        assert method.wait_weight_all_gather.call_count == (num_calls if shard_o_proj and global_prefill else 0)
        assert not state.handles
    expected_global_hidden = gathered_hidden_states.index_select(0, restore_idx)
    assert torch.equal(update_swa.call_args.args[1], expected_global_hidden)
    assert torch.equal(update_compressor.call_args.args[0], expected_global_hidden)
    update_indexer_call = impl.indexer.update_cache.call_args
    assert torch.equal(
        update_indexer_call.kwargs["hidden_states"],
        expected_global_hidden,
    )
    assert update_indexer_call.kwargs["kv_cache"] is caches
    if local_num_actual_tokens == 0:
        forward_attention.assert_not_called()
        assert len(captured_o_proj_inputs) == num_calls * int(shard_o_proj and not global_prefill)
        assert all(torch.count_nonzero(inputs) == 0 for inputs in captured_o_proj_inputs)
        assert torch.count_nonzero(output) == 0
    else:
        assert torch.equal(
            forward_attention.call_args.args[1],
            hidden_states[:local_num_actual_tokens],
        )
        assert forward_attention.call_args.args[4] is True
        assert forward_attention.call_args.kwargs == {"prepared_query": prepared_query if overlap else None}
        assert len(captured_o_proj_inputs) == num_calls
        assert torch.count_nonzero(captured_o_proj_inputs[0][local_num_actual_tokens:]) == 0
        assert torch.equal(
            output[:local_num_actual_tokens],
            attention_output.view(local_num_actual_tokens, 2),
        )


def test_pcp_decode_delegates_to_standard_cache_preparation():
    impl = _make_impl(AscendDSAPCPImpl)
    metadata = AscendDSAMetadata(
        num_actual_tokens=4,
        num_decodes=4,
        num_decode_tokens=4,
        num_prefills=0,
    )
    attn_metadata = {"swa_cache": metadata}
    impl.enable_pcp_o_proj_weight_sharding = True
    impl._parallel_o_proj.enabled = True
    impl._parallel_o_proj.set_mode(use_full_weight=True, exchange_tokens=False)
    impl._parallel_o_proj.decode_sharded = False
    impl._parallel_o_proj._weight_switch_states = None
    impl._parallel_o_proj.enable = MagicMock()

    with (
        patch.object(
            AscendDSAImpl,
            "_prepare_caches_and_query",
            autospec=True,
            return_value=(False, None),
        ) as prepare_standard_caches,
        impl._parallel_o_proj.batch(needs_global_metadata=False, has_prefill=False),
    ):
        assert not impl._parallel_o_proj.uses_full_weight
        assert impl._prepare_caches_and_query(
            "layer",
            torch.empty((4, 4)),
            (torch.empty(0),),
            attn_metadata,
            SimpleNamespace(attention=metadata, swa=metadata),
        ) == (False, None)

    prepare_standard_caches.assert_called_once()
    impl._parallel_o_proj.enable.assert_called_once()


@pytest.mark.parametrize("global_prefill", [False, True])
def test_disabled_pcp_o_projection_context_needs_no_shard_state(global_prefill):
    impl = _make_impl(AscendDSAPCPImpl)
    assert impl._parallel_o_proj._weight_switch_states is None
    assert not hasattr(impl, "_pcp_decode_sharded")
    with (
        pytest.raises(RuntimeError, match="injected failure"),
        impl._parallel_o_proj.batch(needs_global_metadata=True, has_prefill=global_prefill),
    ):
        assert not impl._parallel_o_proj.uses_full_weight
        assert not impl._parallel_o_proj.exchanges_tokens
        raise RuntimeError("injected failure")


def test_dsa_pcp_exchange_buffer_uses_attention_output_width():
    impl = AscendDSAPCPImpl.__new__(AscendDSAPCPImpl)
    impl.n_local_heads = 32
    impl.n_local_groups = 2
    impl.head_dim = 512
    impl.o_proj_full_pools = {}
    impl.wo_a = SimpleNamespace(
        input_size=32 * 512,
        input_size_per_partition=32 * 512,
        output_size_per_partition=1234,
        weight=torch.empty(1),
    )
    impl.wo_b = SimpleNamespace(
        input_size=4096,
        input_size_per_partition=4096,
        output_size_per_partition=4096,
        weight=torch.empty(1),
    )
    group = SimpleNamespace(world_size=2, rank_in_group=0, device_group=object())
    impl.vllm_config = SimpleNamespace(
        num_speculative_tokens=0,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=16, cudagraph_capture_sizes=None),
        model_config=SimpleNamespace(dtype=torch.float32),
    )
    _attach_parallel_o_proj(impl, group)

    impl._parallel_o_proj._prepare_exchange_buffers(impl.vllm_config)

    assert impl._parallel_o_proj.input_layer is impl.wo_a
    assert impl._parallel_o_proj.o_proj is impl.wo_b
    assert impl._parallel_o_proj.input_size == 32 * 512
    assert impl._parallel_o_proj.output_size == 4096
    assert impl._parallel_o_proj.all_gather_input.shape == (16, 32 * 512)
    assert impl._parallel_o_proj.all_gather_output.shape == (32, 32 * 512)
    assert impl._parallel_o_proj.reduce_scatter_input.shape == (32, 4096)


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("reduce_results", [False, True])
@pytest.mark.parametrize("quant_bias_value", [0, 64])
@pytest.mark.parametrize("decode_sharded", [False, True])
def test_pcp_local_o_projection_adds_static_quant_bias_once(tp_size, reduce_results, quant_bias_value, decode_sharded):
    """The complete wo_b bias must survive TP/PCP summation exactly once."""
    scheme = object.__new__(AscendW8A8LinearMethod)
    scheme.quant_method = "modelslim"
    partial_outputs = []
    for pcp_rank in range(2):
        for tp_rank in range(tp_size):
            impl = _make_impl(AscendDSAPCPImpl)
            impl.n_local_groups = 2
            impl.n_local_heads = 2
            impl.support_fp8_attention = False
            layer = object.__new__(AscendRowParallelLinear)
            torch.nn.Module.__init__(layer)
            layer.quant_method = AscendLinearMethod(scheme)
            layer.weight = torch.zeros((2, 2), dtype=torch.int8)
            layer.deq_scale = torch.ones(2)
            layer.quant_bias = torch.full((2,), quant_bias_value, dtype=torch.int32)
            layer.params_dtype = torch.bfloat16
            layer.aclnn_input_scale = torch.ones(2)
            layer.aclnn_input_scale_reciprocal = torch.ones(2)
            layer.aclnn_input_offset = torch.zeros(2)
            layer.bias = None
            layer.input_is_parallel = True
            layer.skip_bias_add = False
            layer.return_bias = False
            layer.reduce_results = reduce_results
            layer.tp_rank = tp_rank
            layer.tp_size = tp_size
            layer.prefix = "layer.wo_b"
            layer.custom_op = None
            layer.output_size_per_partition = 2
            impl.wo_b = layer
            tp_group = SimpleNamespace(
                rank_in_group=tp_rank, world_size=tp_size, all_reduce=MagicMock(side_effect=lambda x: x)
            )
            pcp_group = SimpleNamespace(
                rank_in_group=pcp_rank,
                world_size=2,
                device_group=object(),
                all_reduce=MagicMock(side_effect=lambda x: x),
            )
            impl.vllm_config = SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=1),
                compilation_config=SimpleNamespace(max_cudagraph_capture_size=2, cudagraph_capture_sizes=None),
                num_speculative_tokens=0,
                model_config=SimpleNamespace(dtype=torch.bfloat16),
            )
            layer.input_size_per_partition = 2
            _attach_parallel_o_proj(impl, pcp_group, tp_group=tp_group, decode_sharded=decode_sharded)
            impl._parallel_o_proj._weight_switch_enabled = True

            def exchange(destination, source, *, group):
                destination.copy_(source.repeat(2, 1))

            def scatter(destination, source, *, group, rank=pcp_rank):
                destination.copy_(source.chunk(2)[rank])

            def quant_matmul(x, weight, scale, *, bias, output_dtype):
                result = torch.zeros((x.shape[0], 2), dtype=output_dtype)
                return result if bias is None else result + bias.to(output_dtype)

            with (
                patch("vllm_ascend.attention.context_parallel.dsa_cp.get_pcp_group", return_value=pcp_group),
                patch("vllm_ascend.attention.context_parallel.dsa_cp.get_tp_group", return_value=tp_group),
                patch("vllm_ascend.quantization.method_adapters.get_tensor_model_parallel_rank", return_value=tp_rank),
                patch(
                    "vllm.model_executor.layers.linear.tensor_model_parallel_all_reduce",
                    side_effect=tp_group.all_reduce,
                ),
                patch.object(torch.ops.vllm, "quantize", create=True, side_effect=lambda x, *args: x.to(torch.int8)),
                patch("torch_npu.npu_transpose_batchmatmul", create=True, side_effect=lambda x, *args, **kwargs: x),
                patch("torch_npu.npu_quant_matmul", create=True, side_effect=quant_matmul),
                patch.object(torch.distributed, "all_gather_into_tensor", side_effect=exchange) as ag,
                patch.object(torch.distributed, "reduce_scatter_tensor", side_effect=scatter) as rs,
            ):
                result = torch.empty((1, 2), dtype=torch.bfloat16)
                inputs = torch.zeros((1, 2, 2), dtype=torch.bfloat16)
                if decode_sharded:
                    impl._parallel_o_proj._prepare_exchange_buffers(impl.vllm_config)
                    impl._parallel_o_proj.set_mode(use_full_weight=False, exchange_tokens=True)
                    impl._forward_o_proj(inputs, result)
                else:
                    impl._parallel_o_proj.set_mode(use_full_weight=False, exchange_tokens=False)
                    impl._forward_o_proj(inputs, result)
                partial_outputs.append(result)
            assert tp_group.all_reduce.call_count == int(reduce_results and tp_size > 1)
            assert pcp_group.all_reduce.call_count == int(not decode_sharded)
            assert ag.call_count == rs.call_count == int(decode_sharded)
    assert torch.equal(torch.stack(partial_outputs).sum(0), torch.full((1, 2), quant_bias_value, dtype=torch.bfloat16))


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("reduce_results", [False, True])
@pytest.mark.parametrize("skip_bias_add", [False, True])
@pytest.mark.parametrize("decode_sharded", [False, True])
def test_pcp_o_projection_preserves_ordinary_bias_and_collective_order(
    quantized, reduce_results, skip_bias_add, decode_sharded
):
    """Apply ordinary bias once with PCP before TP and deferred TP summation."""
    peers = torch.arange(1, 17, dtype=torch.float32).reshape(2, 2, 2, 2)
    all_rows = torch.cat(tuple(peers)) if decode_sharded else peers[0]
    bias = torch.tensor([13.0, 17.0])
    by_owner: dict[int, list[torch.Tensor]] = {0: [], 1: []}

    def contribution(tp_rank, pcp_rank):
        return all_rows[:, pcp_rank] * (1 + 2 * tp_rank + pcp_rank)

    full_sum = sum(contribution(tp_rank, pcp_rank) for tp_rank in range(2) for pcp_rank in range(2))
    for pcp_rank in range(2):
        for tp_rank in range(2):
            events: list[str] = []
            partial = contribution(tp_rank, pcp_rank)
            after_pcp = sum(contribution(tp_rank, rank) for rank in range(2))
            tp_input = after_pcp.chunk(2)[pcp_rank] if decode_sharded else after_pcp
            after_tp = (full_sum.chunk(2)[pcp_rank] if decode_sharded else full_sum) if reduce_results else tp_input

            def reduce_tp(value, *, events=events, tp_input=tp_input, after_tp=after_tp):
                events.append("tp")
                torch.testing.assert_close(value, tp_input)
                return after_tp

            def reduce_pcp(value, *, events=events, partial=partial, after_pcp=after_pcp):
                events.append("pcp")
                torch.testing.assert_close(value, partial)
                return after_pcp

            def gather(destination, source, *, group, events=events, pcp_rank=pcp_rank):
                events.append("gather")
                torch.testing.assert_close(source, peers[pcp_rank].flatten(1))
                destination.copy_(all_rows.flatten(1))

            def scatter(
                destination, source, *, group, events=events, partial=partial, after_pcp=after_pcp, pcp_rank=pcp_rank
            ):
                events.append("scatter")
                torch.testing.assert_close(source, partial)
                destination.copy_(after_pcp.chunk(2)[pcp_rank])

            def grouped_matmul(value, weight, *, events=events, **kwargs):
                events.append("wo_a")
                return torch.bmm(value.transpose(0, 1), weight).transpose(0, 1)

            def unquantized_gemm(value, weight, ordinary_bias, *, events=events):
                events.append("wo_b")
                assert ordinary_bias is None
                return torch.nn.functional.linear(value, weight)

            def quantized_gemm(value, weight, scale, *, bias, output_dtype, events=events):
                events.append("wo_b")
                # ModelSlim's quantization correction is independent of the
                # ordinary output bias tested here.
                assert bias is None or not torch.count_nonzero(bias)
                return torch.nn.functional.linear(value.to(output_dtype), weight.to(output_dtype))

            tp_group = SimpleNamespace(world_size=2, rank_in_group=tp_rank, all_reduce=reduce_tp)
            pcp_group = SimpleNamespace(
                world_size=2, rank_in_group=pcp_rank, device_group=object(), all_reduce=reduce_pcp
            )
            vllm_config = SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=2),
                compilation_config=SimpleNamespace(max_cudagraph_capture_size=2, cudagraph_capture_sizes=None),
                num_speculative_tokens=0,
                model_config=SimpleNamespace(dtype=torch.float32),
            )
            if quantized:
                method = object.__new__(AscendW8A8LinearMethod)
                method.quant_method = "modelslim"
                method = AscendLinearMethod(method)
            else:
                method = AscendUnquantizedLinearMethod()
            output_layer = SimpleNamespace(
                quant_method=method,
                weight=torch.eye(2, dtype=torch.int8 if quantized else torch.float32) * (1 + 2 * tp_rank + pcp_rank),
                bias=bias,
                reduce_results=reduce_results,
                skip_bias_add=skip_bias_add,
                input_size_per_partition=2,
                output_size_per_partition=2,
                params_dtype=torch.float32,
                quant_bias=torch.zeros(2, dtype=torch.int32),
                deq_scale=torch.ones(2),
                aclnn_input_scale=torch.ones(2),
                aclnn_input_scale_reciprocal=torch.ones(2),
                aclnn_input_offset=torch.zeros(2),
            )
            projection = ParallelOProjection(
                4,
                output_layer,
                config=WeightSwitchConfig.from_group(pcp_group, shard_axis="input"),
                tp_group=tp_group,
                pool={},
                pool_key="dsa_bias_regression",
                project_full=MagicMock(side_effect=AssertionError("local projection must use resident weights")),
                decode_sharded=decode_sharded,
                input_layer=SimpleNamespace(weight=torch.eye(2).unsqueeze(0)),
                input_projection=lambda value, kernel=grouped_matmul: kernel(value, torch.eye(2).unsqueeze(0)),
                num_input_groups=2,
            )
            projection._weight_switch_enabled = True
            projection.set_mode(use_full_weight=False, exchange_tokens=decode_sharded)
            if decode_sharded:
                projection._prepare_exchange_buffers(vllm_config)
            with (
                patch("torch_npu.npu_transpose_batchmatmul", create=True, side_effect=grouped_matmul),
                patch.object(torch.ops.vllm, "unquantized_gemm", create=True, side_effect=unquantized_gemm),
                patch.object(
                    torch.ops.vllm, "quantize", create=True, side_effect=lambda value, *args: value.to(torch.int8)
                ),
                patch("torch_npu.npu_quant_matmul", create=True, side_effect=quantized_gemm),
                patch("torch.distributed.all_gather_into_tensor", side_effect=gather),
                patch("torch.distributed.reduce_scatter_tensor", side_effect=scatter),
            ):
                inputs = peers[pcp_rank] if decode_sharded else peers[0]
                output = torch.empty(2, 2)
                assert projection.forward(inputs, output) is output
            expected = after_tp
            if not skip_bias_add and (reduce_results or tp_rank == 0):
                expected = expected + bias
            torch.testing.assert_close(output, expected)
            expected_events = (["gather"] if decode_sharded else []) + ["wo_a", "wo_b"]
            expected_events.append("scatter" if decode_sharded else "pcp")
            if reduce_results:
                expected_events.append("tp")
            assert events == expected_events
            by_owner[pcp_rank].append(output)
    for pcp_rank, outputs in by_owner.items():
        combined = outputs[0] if reduce_results else sum(outputs)
        expected = full_sum.chunk(2)[pcp_rank] if decode_sharded else full_sum
        torch.testing.assert_close(combined, expected if skip_bias_add else expected + bias)


@pytest.mark.parametrize("tp_size", [2, 8])
@pytest.mark.parametrize("decode_capacity,scheduler_capacity", [(4, 6), (6, 4), (6, 6)])
def test_o_proj_capacity_tracks_decode_graph_not_profile_budget(tp_size, decode_capacity, scheduler_capacity):
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.n_local_groups = tp_size
    impl.support_fp8_attention = False
    impl.wo_a = SimpleNamespace(weight=torch.ones(1, 2, 2))
    impl.wo_b = lambda x: x
    impl.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=scheduler_capacity, max_num_seqs=4)
    )
    group = SimpleNamespace(world_size=tp_size, device_group=object())
    capacity = decode_capacity

    def exchange(recv, send, *, group):
        recv.copy_(send)

    def matmul(x, weight, **kwargs):
        return torch.bmm(x.transpose(0, 1), weight).transpose(0, 1)

    def reduce_scatter(out, partial, *, group):
        out.copy_(partial.reshape(tp_size, decode_capacity, 2).sum(0))

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=True),
        patch("vllm_ascend.attention.dsa_v1.get_otp_group", return_value=group),
        patch("vllm_ascend.attention.dsa_v1.get_potential_max_tokens", return_value=decode_capacity),
        patch("vllm_ascend.attention.dsa_v1.dist.all_to_all_single", side_effect=exchange) as a2a,
        patch("vllm_ascend.attention.dsa_v1.dist.reduce_scatter_tensor", side_effect=reduce_scatter) as rs,
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul", side_effect=matmul),
    ):
        buffers = None
        # Decode steps and an idle rank reuse the decode-capacity buffers even
        # when the profiling scheduler budget is larger.
        for num_tokens in (capacity, 1, 0):
            x = torch.arange(num_tokens * tp_size * 2, dtype=torch.float32).reshape(num_tokens, tp_size, 2)
            output = torch.empty(num_tokens, 2)
            impl._forward_o_proj(x, output)
            torch.testing.assert_close(output, x.sum((1, 2)).unsqueeze(1).expand(-1, 2))
            assert torch.count_nonzero(impl._oproj_send_buf[:, num_tokens:]) == 0
            current_buffers = (impl._oproj_send_buf, impl._oproj_recv_buf, impl._oproj_rs_out_buf)
            if buffers is None:
                buffers = current_buffers
            else:
                assert all(current is original for current, original in zip(current_buffers, buffers))

        assert impl._oproj_send_buf.shape[1] == decode_capacity

        # A batch exceeding decode capacity must fail fast instead of inflating
        # the static exchange buffers to the scheduler budget.
        oversized_tokens = max(scheduler_capacity, decode_capacity + 1)
        with pytest.raises(
            ValueError,
            match=rf"capacity \({decode_capacity}\) must cover local tokens \({oversized_tokens}\)",
        ):
            impl._forward_o_proj(torch.zeros(oversized_tokens, tp_size, 2), torch.empty(oversized_tokens, 2))

    assert a2a.call_count == rs.call_count == 3


def test_forward_empty_rank_still_participates_in_otp_collectives():
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    layer_name = "model.layers.0.self_attn.attn"
    swa_name = "model.layers.0.self_attn.swa_cache"
    impl.swa_cache_layer = SimpleNamespace(prefix=swa_name)
    impl.turboquant = None
    impl._get_o_proj_input_shape = lambda metadata: (4, 1, 2)
    layer_metadata = SimpleNamespace(attention=None, swa=SimpleNamespace(num_actual_tokens=0))
    impl._get_layer_metadata = lambda layer_name, metadata: layer_metadata
    impl._prepare_caches_and_query = lambda *args: (False, None)
    impl._forward_o_proj = MagicMock()
    output = torch.ones((4, 2))

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=True),
        patch("vllm_ascend.attention.dsa_v1.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.dsa_v1.notify_kv_cache_written"),
        patch("vllm_ascend.attention.dsa_v1.get_swa_save_layer_name", return_value=swa_name) as save_name,
        patch("vllm_ascend.attention.dsa_v1.maybe_save_kv_layer_to_connector") as save,
        patch("vllm_ascend.attention.dsa_v1.attention_transfer_window", return_value=MagicMock()),
    ):
        result = impl.forward(layer_name, torch.zeros((4, 2)), (), {swa_name: layer_metadata.swa}, output)

    assert result is output
    assert torch.count_nonzero(output) == 0
    impl._forward_o_proj.assert_called_once()
    save_name.assert_called_once_with(layer_name, swa_name)
    save.assert_called_once_with(swa_name, [])


def test_reserve_oproj_buffers_initializes_missing_pool():
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.n_local_groups = 2
    impl.n_local_heads = 2
    impl.head_dim = 2
    impl.wo_b = SimpleNamespace(output_size=2)
    group = SimpleNamespace(world_size=2)

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=True),
        patch("vllm_ascend.attention.dsa_v1.get_otp_group", return_value=group),
        patch("vllm_ascend.attention.dsa_v1.get_potential_max_tokens", return_value=4),
    ):
        impl.reserve_oproj_buffers(torch.device("cpu"), torch.float32)

    assert isinstance(impl._oproj_buffer_pool, OProjBufferPool)
    assert impl._oproj_send_buf.shape == (2, 4, 1, 2)
    assert impl._oproj_recv_buf.shape == (2, 4, 1, 2)
    assert impl._oproj_rs_out_buf.shape == (4, 2)


def test_o_proj_buffers_shared_across_layers_in_one_model():
    capacity = 4
    shared_pool = OProjBufferPool()
    group = SimpleNamespace(world_size=2, device_group=object())

    def make_impl(pool):
        impl = AscendDSAImpl.__new__(AscendDSAImpl)
        impl.n_local_groups = 2
        impl.n_local_heads = 2
        impl.head_dim = 2
        impl.support_fp8_attention = False
        impl.wo_a = SimpleNamespace(weight=torch.ones(1, 2, 2))
        impl.wo_b = MagicMock(side_effect=lambda x: x)
        impl.wo_b.output_size = 2
        impl.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=capacity, max_num_seqs=4)
        )
        impl._oproj_buffer_pool = pool
        return impl

    first, second, other_model = (
        make_impl(shared_pool),
        make_impl(shared_pool),
        make_impl(OProjBufferPool()),
    )

    def exchange(recv, send, *, group):
        recv.copy_(send)

    def matmul(x, weight, **kwargs):
        return torch.bmm(x.transpose(0, 1), weight).transpose(0, 1)

    def reduce_scatter(out, partial, *, group):
        out.copy_(partial.reshape(2, capacity, 2).sum(0))

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=True),
        patch("vllm_ascend.attention.dsa_v1.get_otp_group", return_value=group),
        patch("vllm_ascend.attention.dsa_v1.get_potential_max_tokens", return_value=capacity),
        patch("vllm_ascend.attention.dsa_v1.dist.all_to_all_single", side_effect=exchange),
        patch("vllm_ascend.attention.dsa_v1.dist.reduce_scatter_tensor", side_effect=reduce_scatter),
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul", side_effect=matmul),
    ):
        for impl in (first, second, other_model):
            impl.reserve_oproj_buffers(torch.device("cpu"), torch.float32)
            reserved_buffers = (impl._oproj_send_buf, impl._oproj_recv_buf, impl._oproj_rs_out_buf)
            x = torch.ones(2, 2, 2)
            output = torch.empty(2, 2)
            impl._forward_o_proj(x, output)
            torch.testing.assert_close(output, torch.full_like(output, 4))
            assert all(
                current is reserved
                for current, reserved in zip(
                    (impl._oproj_send_buf, impl._oproj_recv_buf, impl._oproj_rs_out_buf), reserved_buffers
                )
            )

    for name in ("_oproj_send_buf", "_oproj_recv_buf", "_oproj_rs_out_buf"):
        assert getattr(first, name) is getattr(second, name)
        assert getattr(first, name) is not getattr(other_model, name)
    assert len(shared_pool.exchange) == len(shared_pool.reduce_scatter) == 1


def test_o_proj_pool_separates_incompatible_buffer_layouts():
    pool = OProjBufferPool()
    device = torch.device("cpu")
    first = pool.get_exchange((2, 4, 1, 2), torch.float16, device)
    assert pool.get_exchange((2, 4, 1, 2), torch.float16, device) is first
    assert pool.get_exchange((2, 5, 1, 2), torch.float16, device)[0] is not first[0]
    assert pool.get_exchange((2, 4, 1, 2), torch.float32, device)[0] is not first[0]
    rs = pool.get_reduce_scatter((4, 2), torch.float16, device)
    assert pool.get_reduce_scatter((4, 2), torch.float16, device) is rs
    assert pool.get_reduce_scatter((4, 3), torch.float16, device) is not rs


def test_o_proj_buffers_reserved_before_profile_and_shared_across_layers():
    pool = OProjBufferPool()
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=4))
    group = SimpleNamespace(world_size=2)
    device = torch.device("cpu")

    def make_impl():
        impl = AscendDSAImpl.__new__(AscendDSAImpl)
        impl._oproj_buffer_pool = pool
        impl.vllm_config = config
        impl.n_local_groups = 4
        impl.n_local_heads = 4
        impl.head_dim = 2
        impl.wo_b = SimpleNamespace(output_size=3)
        return impl

    first, second = make_impl(), make_impl()
    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=True),
        patch("vllm_ascend.attention.dsa_v1.get_otp_group", return_value=group),
        patch("vllm_ascend.attention.dsa_v1.get_potential_max_tokens", return_value=3),
    ):
        first.reserve_oproj_buffers(device, torch.float16)
        second.reserve_oproj_buffers(device, torch.float16)

    assert first._oproj_send_buf.shape == (2, 3, 2, 2)
    assert first._oproj_recv_buf.shape == (2, 3, 2, 2)
    assert first._oproj_rs_out_buf.shape == (3, 3)
    for name in ("_oproj_send_buf", "_oproj_recv_buf", "_oproj_rs_out_buf"):
        assert getattr(first, name) is getattr(second, name)
    assert len(pool.exchange) == len(pool.reduce_scatter) == 1


def test_o_proj_reservation_disabled_without_otp():
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl._oproj_buffer_pool = OProjBufferPool()
    with patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=False):
        impl.reserve_oproj_buffers(torch.device("cpu"), torch.float16)
    assert not impl._oproj_buffer_pool.exchange
    assert not impl._oproj_buffer_pool.reduce_scatter


@pytest.mark.parametrize("profile_tokens,capacity", [(6, 3), (2, 3)])
def test_o_proj_profile_runs_only_decode_capacity(profile_tokens, capacity):
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.turboquant = None
    impl.enable_pcp_o_proj_weight_sharding = False
    impl._oproj_send_buf = torch.empty((2, capacity, 1, 2))
    impl._get_o_proj_input_shape = lambda metadata: (profile_tokens, 2, 2)
    seen = []

    def project(inputs, outputs):
        seen.append((inputs.shape, outputs.shape, torch.count_nonzero(inputs).item()))
        outputs.fill_(1)

    impl._forward_o_proj = project
    output = torch.full((profile_tokens, 2), -1.0)
    with patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=True):
        result = impl.forward("layer", torch.empty(profile_tokens, 2), None, None, output)

    active = min(profile_tokens, capacity)
    assert result is output
    assert seen == [((active, 2, 2), (active, 2), 0)]
    torch.testing.assert_close(output[:active], torch.ones_like(output[:active]))
    torch.testing.assert_close(output[active:], torch.zeros_like(output[active:]))


@pytest.mark.parametrize("tp_size", [2, 8])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 6])
def test_a5_fp8_o_proj_keeps_otp_collectives(tp_size, num_tokens):
    impl = _make_impl()
    impl.n_local_groups = tp_size
    impl.support_fp8_attention = True
    impl.wo_a = SimpleNamespace(
        weight=torch.ones(1, 2, 2),
        weight_scale=torch.zeros(1, 1, 2, dtype=torch.uint8),
    )
    impl.wo_b = lambda x: x
    x = torch.arange(num_tokens * tp_size * 2, dtype=torch.float32).reshape(num_tokens, tp_size, 2)
    output = torch.empty(num_tokens, 2)
    capacity = 6
    impl.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=capacity))
    group = SimpleNamespace(world_size=tp_size, device_group=object())

    def exchange(recv, send, *, group):
        recv.copy_(send)

    def quantize(x, **kwargs):
        return x, torch.zeros((1,), dtype=torch.uint8)

    def matmul(x, weight, **kwargs):
        assert x.shape == (tp_size * capacity, 1, 2)
        assert weight.shape == (1, 2, 2)
        return torch.bmm(x.transpose(0, 1), weight).transpose(0, 1)

    def reduce_scatter(out, partial, *, group):
        out.copy_(partial.reshape(tp_size, capacity, 2).sum(0))

    with (
        patch("vllm_ascend.attention.dsa_v1.oproj_tp_enable", return_value=True),
        patch("vllm_ascend.attention.dsa_v1.get_otp_group", return_value=group),
        patch("vllm_ascend.attention.dsa_v1.get_potential_max_tokens", return_value=capacity),
        patch("vllm_ascend.attention.dsa_v1.dist.all_to_all_single", side_effect=exchange) as a2a,
        patch("vllm_ascend.attention.dsa_v1.dist.reduce_scatter_tensor", side_effect=reduce_scatter) as rs,
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_dynamic_mx_quant", side_effect=quantize),
        patch(
            "vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_quant_batchmatmul", side_effect=matmul, create=True
        ) as mm,
        patch("vllm_ascend.attention.dsa_v1.torch_npu.npu_transpose_batchmatmul") as bf16_mm,
    ):
        impl._forward_o_proj(x, output)
        send_buf = impl._oproj_send_buf
        impl._forward_o_proj(x, output)
        assert impl._oproj_send_buf is send_buf

    assert a2a.call_count == rs.call_count == mm.call_count == 2
    bf16_mm.assert_not_called()
    expected = x.sum((1, 2)).unsqueeze(1).expand(-1, 2)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("use_tq", [False, True])
def test_kv_plan_reuse_is_turboquant_only(use_tq):
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.vllm_config = _make_vllm_config()
    impl.compress_ratio = 4
    impl.turboquant = object() if use_tq else None
    with patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan") as planner:
        first = impl.get_kv_plan()
        second = impl.get_kv_plan()
    assert first is second
    assert planner.call_count == (1 if use_tq else 2)
    planner.assert_called_with(impl.vllm_config, 4)


@pytest.mark.parametrize("use_tq", [False, True])
@pytest.mark.parametrize("ratio", [1, 4, 128])
@pytest.mark.parametrize("deferred", [False, True])
def test_dspark_compressed_tq_metadata_keeps_full_context(use_tq, ratio, deferred):
    config = _make_vllm_config(num_speculative_tokens=5)
    config.model_config.hf_config.sliding_window = 128
    config.speculative_config.method = "dspark"
    config.cache_config = SimpleNamespace(cache_dtype="turboquant_4bit_nc" if use_tq else "auto")
    with patch(f"{__name__}._make_vllm_config", return_value=config):
        builder = _make_builder(compressor_ratio=ratio, num_speculative_tokens=5)
    if deferred:
        builder.enable_device_metadata()
    builder._build_qli_metadata = MagicMock(return_value=None)
    builder.num_actual_tokens = builder.num_decode_tokens = 5
    builder.num_decodes = 1
    builder.num_prefills = 0
    builder.seq_lens = torch.tensor([261], dtype=torch.int32)
    builder.block_table = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 5], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=1,
        num_input_tokens=5,
        slot_mapping=torch.arange(5, dtype=torch.int32),
        positions=torch.arange(256, 261),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        causal=False,
    )
    generated_metadata = torch.arange(builder.sas_metadata_buffer_size, dtype=torch.int32)
    metadata_op = MagicMock(return_value=generated_metadata)
    plan = _mock_dsa_kv_plan(
        get_dsa_sparse_attn_metadata_op=metadata_op,
        get_dsa_sparse_attn_metadata_kwargs={},
    )
    with (
        patch("vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan", return_value=plan),
        patch("vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm_ascend.attention.dsa_v1.get_full_cos_and_sin_dsa", return_value=(None, None)),
        patch("vllm_ascend.attention.dsa_v1.build_compressor_metadata_out"),
    ):
        metadata = builder.build_req_metadata(
            common_attn_metadata=common,
            seq_lens_cpu=builder.seq_lens,
            num_actual_reqs=None,
            cos=torch.ones(5),
            sin=torch.zeros(5),
            formatted_slot_mapping=builder.slot_mapping[:5],
        )
        if deferred:
            for task in builder.take_device_metadata_tasks():
                task.run()
    compressed_tq = use_tq and ratio > 1
    assert metadata_op.call_args.kwargs["seqused_kv"].tolist() == [261 if compressed_tq else 133]
    assert (metadata.dspark_swa_indices is None) == compressed_tq
    assert metadata.ori_win_left == (127 if compressed_tq else 132)
    torch.testing.assert_close(metadata.sas_metadata, generated_metadata)


@pytest.mark.parametrize("otp_size", [0, 1])
def test_o_proj_without_sharding_skips_buffers_and_collectives(otp_size):
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.n_local_groups = 2
    impl._oproj_buffer_pool = OProjBufferPool()
    impl._wo_a_bmm = lambda x: x + 1
    impl.wo_b = lambda x: x * 2
    config = SimpleNamespace(finegrained_tp_config=SimpleNamespace(oproj_tensor_parallel_size=otp_size))
    inputs = torch.arange(24, dtype=torch.float32).reshape(6, 2, 2)
    output = torch.empty(6, 4)
    with (
        patch("vllm_ascend.utils.get_ascend_config", return_value=config),
        patch("vllm_ascend.attention.dsa_v1.get_otp_group") as get_group,
        patch("vllm_ascend.attention.dsa_v1.get_potential_max_tokens", return_value=3) as get_capacity,
        patch("vllm_ascend.attention.dsa_v1.dist.all_to_all_single") as all_to_all,
        patch("vllm_ascend.attention.dsa_v1.dist.reduce_scatter_tensor") as reduce_scatter,
    ):
        impl.reserve_oproj_buffers(inputs.device, inputs.dtype)
        impl._forward_o_proj(inputs, output)
    torch.testing.assert_close(output, (inputs.reshape(6, 4) + 1) * 2)
    assert not impl._oproj_buffer_pool.exchange
    assert not impl._oproj_buffer_pool.reduce_scatter
    get_group.assert_not_called()
    get_capacity.assert_not_called()
    all_to_all.assert_not_called()
    reduce_scatter.assert_not_called()


@pytest.mark.parametrize(
    "adaptive,prefill_tokens,expected",
    [(True, 0, 4), (False, 0, 3), (True, 1, 4), (True, 8, 8)],
)
def test_adaptive_query_bound_reaches_metadata(adaptive, prefill_tokens, expected):
    builder = _make_builder(compressor_ratio=4, num_speculative_tokens=3)
    builder.speculative_config.method = "mtp"
    builder.speculative_config.enable_adaptive_verification = adaptive
    builder.num_actual_tokens = 6 + prefill_tokens
    builder.num_decode_tokens = 6
    builder.num_prefills = int(prefill_tokens > 0)
    builder.block_table = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
    builder.seq_lens = torch.tensor([12, 10, 16], dtype=torch.int32)
    cpu_lengths = [3, 3] + ([prefill_tokens] if prefill_tokens else [])
    device_lengths = ([4, 2] if adaptive else [3, 3]) + ([prefill_tokens] if prefill_tokens else [])
    common = SimpleNamespace(
        num_reqs=len(cpu_lengths),
        num_input_tokens=builder.num_actual_tokens,
        slot_mapping=torch.arange(builder.num_actual_tokens, dtype=torch.int32),
        positions=torch.arange(builder.num_actual_tokens),
        query_start_loc_cpu=torch.tensor([0] + cpu_lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32),
        query_start_loc=torch.tensor([0] + device_lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32),
        causal=True,
    )
    builder._build_sas_metadata = MagicMock()
    builder._build_qli_metadata = MagicMock()
    with (
        patch("vllm_ascend.attention.dsa_v1.get_full_cos_and_sin_dsa", return_value=(None, None)),
        patch("vllm_ascend.attention.dsa_v1.build_compressor_metadata_out"),
    ):
        builder.build_req_metadata(
            common, builder.seq_lens, None, torch.ones(common.num_input_tokens), torch.zeros(common.num_input_tokens)
        )
    assert builder._build_sas_metadata.call_args.kwargs["max_seqlen_q"] == expected
    assert builder._build_qli_metadata.call_args.kwargs["max_seqlen_q"] == expected


# ---------------------------------------------------------------------------
# Prefill indexer row sharding
# ---------------------------------------------------------------------------


def _prefill_row_costs(seq_lens: list[int], query_lens: list[int], compress_ratio: int = 4):
    return [
        (seq_len - query_len + 1 + row) // compress_ratio
        for seq_len, query_len in zip(seq_lens, query_lens)
        for row in range(query_len)
    ]


class TestBalancedPrefillRowShard:
    @pytest.mark.parametrize("tp_size", [2, 4, 8])
    @pytest.mark.parametrize(
        ("seq_lens", "query_lens", "must_shard"),
        [
            # A fresh prompt's row cost grows with its offset ((1+r)//4), so
            # a cost-balanced split is front-loaded and the skew cap declines
            # it at TP8 while smaller TP still shards: both outcomes valid.
            ([16384], [16384], False),
            # Deep histories dominate the row cost, giving near-uniform work
            # that shards evenly at every TP.
            ([216384], [16384], True),
            # Ragged requests of similar depth still balance cleanly.
            ([40000, 38000, 36000], [8192, 4096, 8192], True),
            # Deployment shapes under chunked prefill (mnbt 8192 with a
            # 7-token speculative reserve -> 8186-row chunks): a full-size
            # chunk over a same-size prefix, and the ragged tail chunk of a
            # 21k prompt. Both must shard at every TP; a 1024/rank row floor
            # would decline the 8186-row chunk outright, so these lock the
            # floor below the real chunk size.
            ([16372], [8186], True),
            ([21006], [4634], True),
            # Fresh-vs-deep mixtures can only balance by handing one rank
            # most of the cheap rows, past the skew cap; declining (None)
            # is the designed answer for these.
            ([8192, 9007, 69536], [8192, 7, 4096], False),
            ([500000 + 4096, 12288], [4096, 12288], False),
        ],
    )
    def test_balances_scored_key_work(self, tp_size, seq_lens, query_lens, must_shard):
        sizes = balanced_prefill_row_shard(
            torch.tensor(seq_lens),
            torch.tensor(query_lens),
            4,
            tp_size,
            MIN_DSV4_INDEXER_TP_SHARD_ROWS_PER_RANK,
        )
        rows = sum(query_lens)
        if sizes is None:
            assert not must_shard, f"expected a shard for tp={tp_size}"
            return

        assert len(sizes) == tp_size
        assert min(sizes) > 0
        assert sum(sizes) == rows

        costs = _prefill_row_costs(seq_lens, query_lens)

        def imbalance(parts):
            rank_costs, offset = [], 0
            for size in parts:
                rank_costs.append(sum(costs[offset : offset + size]))
                offset += size
            return max(rank_costs) / (sum(rank_costs) / len(rank_costs))

        base, remainder = divmod(rows, tp_size)
        even_sizes = [base + (rank < remainder) for rank in range(tp_size)]
        assert imbalance(sizes) <= imbalance(even_sizes) + 1e-9
        # Skew cap in product form: tp x largest slice <= 2 x rows.
        assert max(sizes) * tp_size <= 2 * rows

    def test_declines_below_row_floor(self):
        rows = 4095  # < 1024 * 4 scheduled rows
        assert balanced_prefill_row_shard(torch.tensor([rows]), torch.tensor([rows]), 4, 4, 1024) is None

    def test_declines_below_cost_floor(self):
        rows = 8192  # a fresh 8k prompt scores ~8.4Mi pairs < 16Mi floor
        sizes = balanced_prefill_row_shard(torch.tensor([rows]), torch.tensor([rows]), 4, 8, 1024)
        assert sizes is None
        assert sum(_prefill_row_costs([rows], [rows])) < MIN_DSV4_INDEXER_TP_SHARD_COST

    def test_fresh_mnbt_chunk_declines_on_cost_not_rows(self):
        # The real first chunk (8186 rows = mnbt 8192 minus the 7-token
        # speculative reserve) sits above the 512/rank row floor yet still
        # under the cost floor: it declines via cost, keeping the replicated
        # path for a prompt's cheapest chunk while continuation chunks shard.
        rows = 8186
        sizes = balanced_prefill_row_shard(
            torch.tensor([rows]),
            torch.tensor([rows]),
            4,
            8,
            MIN_DSV4_INDEXER_TP_SHARD_ROWS_PER_RANK,
        )
        assert sizes is None
        assert rows >= MIN_DSV4_INDEXER_TP_SHARD_ROWS_PER_RANK * 8
        assert sum(_prefill_row_costs([rows], [rows])) < MIN_DSV4_INDEXER_TP_SHARD_COST

    def test_declines_skewed_splits(self):
        # 7000 fresh rows are nearly free while 1200 rows of a 5M-token
        # history carry almost all the cost: the balanced planner would hand
        # one rank almost every cheap row, past the skew cap.
        assert (
            balanced_prefill_row_shard(
                torch.tensor([7000, 5_000_000]),
                torch.tensor([7000, 1200]),
                4,
                8,
                1024,
            )
            is None
        )


def _gate_builder() -> AscendDSAIndexerMetadataBuilder:
    builder = AscendDSAIndexerMetadataBuilder.__new__(AscendDSAIndexerMetadataBuilder)
    builder.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4"))
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
    )
    builder.compressor_ratio = 4
    builder.num_prefills = 1
    return builder


class TestPrefillRowShardGate:
    def test_supports_pure_tp_prefill(self):
        builder = _gate_builder()
        with patch(
            "vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size",
            return_value=4,
        ):
            assert builder._prefill_row_sharding_supported(full_graph_mode=False)

    @pytest.mark.parametrize(
        ("override", "value"),
        [
            ("world_size", 1),
            ("prefill_context_parallel_size", 2),
            ("decode_context_parallel_size", 2),
            ("num_prefills", 0),
            ("full_graph_mode", True),
            ("model_type", "deepseek_v3"),
            ("compressor_ratio", 128),
        ],
    )
    def test_declines_unsupported_shapes(self, override, value):
        builder = _gate_builder()
        if override == "world_size":
            world_size = value
        else:
            world_size = 4
        if override == "prefill_context_parallel_size":
            builder.vllm_config.parallel_config.prefill_context_parallel_size = value
        if override == "decode_context_parallel_size":
            builder.vllm_config.parallel_config.decode_context_parallel_size = value
        if override == "num_prefills":
            builder.num_prefills = value
        if override == "model_type":
            builder.model_config.hf_config.model_type = value
        if override == "compressor_ratio":
            builder.compressor_ratio = value
        full_graph_mode = value if override == "full_graph_mode" else False
        with patch(
            "vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size",
            return_value=world_size,
        ):
            assert not builder._prefill_row_sharding_supported(full_graph_mode)


def _shard_builder(num_decodes: int, num_decode_tokens: int) -> AscendDSAIndexerMetadataBuilder:
    builder = _gate_builder()
    builder.device = "cpu"
    builder.num_decodes = num_decodes
    builder.num_decode_tokens = num_decode_tokens
    builder.block_table = torch.tensor([[10, 11], [20, 21], [30, 31], [40, 41]], dtype=torch.int32)
    builder.prefill_shard_qli_metadata_buffer = torch.zeros(QLI_METADATA_BUFFER_SIZE, dtype=torch.int32)
    builder.prefill_shard_qli_seqused_k = torch.zeros(8, dtype=torch.int32)
    builder.prefill_shard_qli_cmp_residual_k = torch.zeros(8, dtype=torch.int32)
    builder.prefill_shard_cu_seqlens_q = torch.zeros(8, dtype=torch.int32)
    builder.common_ratio_to_sas_metadata = {}
    return builder


class TestPreparePrefillRowShard:
    @pytest.mark.skipif(
        not getattr(torch, "npu", None) or not torch.npu.is_available(),
        reason="cross-device rebase needs an NPU device",
    )
    def test_rebase_writes_npu_buffers_from_cpu_metadata(self):
        # The crash shape from the first 910B E2E run: CPU rebase math written
        # into NPU persistent buffers must go through copy_, not out=.
        builder = _shard_builder(num_decodes=0, num_decode_tokens=0)
        builder.prefill_shard_qli_metadata_buffer = builder.prefill_shard_qli_metadata_buffer.npu()
        builder.prefill_shard_qli_seqused_k = builder.prefill_shard_qli_seqused_k.npu()
        builder.prefill_shard_qli_cmp_residual_k = builder.prefill_shard_qli_cmp_residual_k.npu()
        builder.prefill_shard_cu_seqlens_q = builder.prefill_shard_cu_seqlens_q.npu()
        builder.block_table = builder.block_table.npu()
        common = SimpleNamespace(
            num_reqs=2,
            query_start_loc_cpu=torch.tensor([0, 4, 10], dtype=torch.int32),
            _seq_lens_cpu=None,
            seq_lens_cpu=torch.tensor([8, 10]),
            seq_lens=torch.tensor([8, 10]),
        )
        with (
            patch(
                "vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch("vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_rank", return_value=1),
            patch(
                "vllm_ascend.attention.dsa_v1.balanced_prefill_row_shard",
                return_value=(3, 7),
            ),
        ):
            shard = builder._prepare_prefill_row_shard(common, num_actual_reqs=2, full_graph_mode=False)

        assert shard is not None
        assert shard.qli_seqused_k.device.type == "npu"
        assert shard.qli_cu_seqlens_q.device.type == "npu"
        assert torch.equal(shard.qli_seqused_k.cpu(), torch.tensor([2, 2], dtype=torch.int32))
        assert torch.equal(shard.qli_cmp_residual_k.cpu(), torch.tensor([0, 2], dtype=torch.int32))
        assert torch.equal(shard.qli_cu_seqlens_q.cpu(), torch.tensor([0, 1, 7], dtype=torch.int32))

    def test_rebases_pure_prefill_batch(self):
        builder = _shard_builder(num_decodes=0, num_decode_tokens=0)
        common = SimpleNamespace(
            num_reqs=2,
            query_start_loc_cpu=torch.tensor([0, 4, 10], dtype=torch.int32),
            _seq_lens_cpu=None,
            seq_lens_cpu=torch.tensor([8, 10]),
            seq_lens=torch.tensor([8, 10]),
        )
        with (
            patch(
                "vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch("vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_rank", return_value=1),
            patch(
                "vllm_ascend.attention.dsa_v1.balanced_prefill_row_shard",
                return_value=(3, 7),
            ),
        ):
            shard = builder._prepare_prefill_row_shard(common, num_actual_reqs=2, full_graph_mode=False)

        assert shard is not None
        assert (shard.start, shard.stop, shard.sizes) == (3, 10, (3, 7))
        assert shard.num_decode_tokens == 0
        assert torch.equal(shard.qli_cu_seqlens_q, torch.tensor([0, 1, 7], dtype=torch.int32))
        assert torch.equal(shard.qli_seqused_k, torch.tensor([2, 2], dtype=torch.int32))
        assert torch.equal(shard.qli_cmp_residual_k, torch.tensor([0, 2], dtype=torch.int32))
        assert shard.max_seqlen_q == 6
        assert shard.max_seqlen_kv == 10
        assert torch.equal(shard.block_table, builder.block_table[:2])

    def test_preserves_decode_rows_in_mixed_batch(self):
        builder = _shard_builder(num_decodes=2, num_decode_tokens=3)
        common = SimpleNamespace(
            num_reqs=4,
            query_start_loc_cpu=torch.tensor([0, 1, 3, 7, 13], dtype=torch.int32),
            _seq_lens_cpu=None,
            seq_lens_cpu=torch.tensor([9, 14, 8, 10]),
            seq_lens=torch.tensor([9, 14, 8, 10]),
        )
        with (
            patch(
                "vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch("vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_rank", return_value=1),
            patch(
                "vllm_ascend.attention.dsa_v1.balanced_prefill_row_shard",
                return_value=(3, 7),
            ) as balance,
        ):
            shard = builder._prepare_prefill_row_shard(common, num_actual_reqs=4, full_graph_mode=False)

        assert shard is not None
        assert (shard.start, shard.stop) == (6, 13)
        assert shard.num_decode_tokens == 3
        assert torch.equal(shard.qli_cu_seqlens_q, torch.tensor([0, 1, 3, 4, 10], dtype=torch.int32))
        assert torch.equal(shard.qli_seqused_k, torch.tensor([2, 3, 2, 2], dtype=torch.int32))
        assert torch.equal(shard.qli_cmp_residual_k, torch.tensor([1, 2, 0, 2], dtype=torch.int32))
        assert shard.max_seqlen_q == 6
        assert shard.max_seqlen_kv == 14
        assert torch.equal(shard.block_table, builder.block_table)
        balance_args = balance.call_args.args
        assert torch.equal(balance_args[0], torch.tensor([8, 10]))
        assert torch.equal(balance_args[1], torch.tensor([4, 6]))

    def test_seq_lens_fallback_prefers_cached_then_private_field(self):
        builder = _shard_builder(num_decodes=0, num_decode_tokens=0)
        common = SimpleNamespace(
            num_reqs=2,
            query_start_loc_cpu=torch.tensor([0, 4, 10], dtype=torch.int32),
            _seq_lens_cpu=torch.tensor([8, 10]),
            seq_lens_cpu=None,
            seq_lens=torch.tensor([99, 99]),
        )
        with (
            patch(
                "vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch("vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_rank", return_value=1),
            patch(
                "vllm_ascend.attention.dsa_v1.balanced_prefill_row_shard",
                return_value=(3, 7),
            ),
        ):
            shard = builder._prepare_prefill_row_shard(common, num_actual_reqs=2, full_graph_mode=False)
        # The _seq_lens_cpu field won over the device tensor's .cpu() copy.
        assert shard is not None
        assert torch.equal(shard.qli_seqused_k, torch.tensor([2, 2], dtype=torch.int32))

    def test_declines_when_decode_token_count_mismatches(self):
        builder = _shard_builder(num_decodes=2, num_decode_tokens=5)
        common = SimpleNamespace(
            num_reqs=4,
            query_start_loc_cpu=torch.tensor([0, 1, 3, 7, 13], dtype=torch.int32),
            _seq_lens_cpu=torch.tensor([9, 14, 8, 10]),
            seq_lens_cpu=None,
            seq_lens=torch.tensor([9, 14, 8, 10]),
        )
        with patch(
            "vllm_ascend.attention.dsa_v1.get_tensor_model_parallel_world_size",
            return_value=2,
        ):
            assert builder._prepare_prefill_row_shard(common, num_actual_reqs=4, full_graph_mode=False) is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import torch_npu
from vllm.config import ParallelConfig
from vllm.v1.attention.backend import AttentionCGSupport, MultipleOf
from vllm.v1.attention.ops import pcp
from vllm.v1.kv_cache_interface import SparseCacheRole

from vllm_ascend.attention import indexer as indexer_module
from vllm_ascend.attention.indexer import (
    AscendSFAIndexerBackend,
    AscendSFAIndexerCache,
    AscendSFAIndexerMetadata,
    AscendSFAIndexerMetadataBuilder,
    QLIMetadataBuffers,
    QLIMetadataConfig,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, LegacyMLAAttentionSpec
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.device.device_op import A5DeviceAdaptor
from vllm_ascend.ops import quant_lightning_indexer as qli

_KERNEL_BLOCK_SIZE = 128


def _make_builder(
    pcp_size: int = 1,
    dcp_size: int = 1,
    num_speculative_tokens: int | None = None,
    physical_block_size: int = 128,
    sharded_dcp: bool = False,
    max_model_len: int = 512,
    interleave: int = 128,
    hisparse_stride: int | None = None,
    capture_size: int = 0,
) -> AscendSFAIndexerMetadataBuilder:
    kv_cache_spec = FullAttentionSpec(
        block_size=physical_block_size,
        num_kv_heads=1,
        head_size=160,
        dtype=torch.uint8,
    )
    layer_names = ["model.layers.0.self_attn.indexer.k_cache"]
    vllm_config = MagicMock()
    vllm_config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(index_topk=2048),
        hf_config=SimpleNamespace(),
        # DCP fixtures below provide two 128-token columns per rank.
        max_model_len=max_model_len,
    )
    vllm_config.parallel_config = ParallelConfig(
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        tensor_parallel_size=max(4, dcp_size // pcp_size),
        cp_kv_cache_interleave_size=interleave,
    )
    vllm_config.scheduler_config = SimpleNamespace(
        max_num_seqs=4,
        max_num_batched_tokens=16,
    )
    vllm_config.speculative_config = (
        None if num_speculative_tokens is None else SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
    )
    with (
        patch(
            "vllm_ascend.attention.indexer.select_common_block_size",
            return_value=_KERNEL_BLOCK_SIZE,
        ),
        patch("vllm_ascend.attention.indexer.enable_sfa_dcp_sharded_indexer", return_value=sharded_dcp),
    ):
        builder_cls = AscendSFAIndexerMetadataBuilder
        if hisparse_stride is not None:
            vllm_config.compilation_config.max_cudagraph_capture_size = capture_size
            vllm_config.compilation_config.static_forward_context = {
                layer_names[0]: SimpleNamespace(hisparse_block_stride=hisparse_stride)
            }
            builder_cls = indexer_module.AscendHiSparseIndexerMetadataBuilder
        return builder_cls(
            kv_cache_spec,
            layer_names,
            vllm_config,
            torch.device("cpu"),
        )


def _make_common_metadata() -> AscendCommonAttentionMetadata:
    return AscendCommonAttentionMetadata(
        max_seq_len=7,
        pcp_context=None,
        pcp_cache_group_idx=None,
        num_reqs=2,
        num_actual_tokens=4,
        num_input_tokens=4,
        slot_mapping=torch.tensor([1, 2, 3, 4, 5]),
        positions=torch.tensor([0, 1, 0, 1, 9]),
        query_start_loc=torch.tensor([0, 2, 4]),
        query_start_loc_cpu=torch.tensor([0, 2, 4]),
        seq_lens=torch.tensor([5, 6, 7]),
        max_query_len=2,
        is_prefilling=torch.tensor([True, True]),
        block_table_tensor=torch.arange(6).view(3, 2),
    )


@pytest.mark.parametrize(
    ("mode", "soc"),
    [
        ("missing", "Ascend910C"),
        ("unavailable", "Ascend910C"),
        ("unexpected", "Ascend910C"),
        ("ready", "Ascend910B"),
        ("ready", "Ascend910C"),
    ],
)
def test_load_glm_prefill_qli(monkeypatch, mode, soc):
    op = Mock()
    prepare = Mock(side_effect=RuntimeError("missing AOT kernel") if mode == "unavailable" else None)
    package = None if mode == "missing" else SimpleNamespace(quant_lightning_indexer=op)
    monkeypatch.setitem(sys.modules, "flashinfer", package)
    hardware = SimpleNamespace(soc_model=soc)
    monkeypatch.setitem(sys.modules, "flashinfer.runtime", SimpleNamespace(current_hardware=lambda: hardware))
    monkeypatch.setitem(sys.modules, "flashinfer.runtime.runner", SimpleNamespace(selected_runner=prepare))

    load = qli._load_glm_prefill_qli
    load.cache_clear()
    try:
        if mode == "unexpected":
            prepare.side_effect = AssertionError("unexpected failure")
            with pytest.raises(AssertionError, match="unexpected failure"):
                load()
            return
        kernel = load()
        assert load() is kernel
        if mode == "missing":
            prepare.assert_not_called()
            assert kernel is None
            return
        kernel_id = f"ascendc/attention/quant_lightning_indexer/native/{soc}"
        prepare.assert_called_once_with(kernel_id, prepare=True)
        if mode == "unavailable":
            assert kernel is None
        else:
            assert kernel is not None
            kernel()
            op.assert_called_once_with(kernel_id=kernel_id)
    finally:
        load.cache_clear()


@pytest.mark.parametrize("case", ["ready", "missing", "other_model", "dcp", "bf16", "fp8", "heads", "a5"])
def test_flashinfer_qli_for_layer(monkeypatch, case):
    layer = SimpleNamespace(
        _parallel_config=SimpleNamespace(decode_context_parallel_size=2 if case == "dcp" else 1),
        enable_sparse_li_c8=case != "bf16",
        n_head=64 if case == "heads" else 32,
        head_dim=128,
        topk_tokens=2048,
    )
    if layer.enable_sparse_li_c8:
        layer.c8_k_cache_dtype = torch.float8_e4m3fn if case == "fp8" else torch.int8
    family = qli.DeviceAdaptorFamily.FP8_OPTIMIZED if case == "a5" else qli.DeviceAdaptorFamily.STANDARD
    monkeypatch.setattr(qli, "get_current_hardware_profile", lambda: SimpleNamespace(device_adaptor_family=family))
    load = Mock(return_value=None if case == "missing" else Mock())
    monkeypatch.setattr(qli, "_load_glm_prefill_qli", load)
    model = "kimi_k31" if case == "other_model" else "glm_moe_dsa"
    dispatch = qli.QuantLightningIndexerPrefill.for_layer(layer, model)
    if case == "ready":
        assert dispatch is not None and dispatch.prefill is load.return_value
    else:
        assert dispatch is None
    assert load.call_count == int(case in ("ready", "missing"))


@pytest.mark.parametrize(
    ("partitioned", "decode_tokens", "capturing", "page_size", "use_flashinfer"),
    [
        (True, 0, False, 128, True),
        (False, 0, False, 128, False),
        (True, 1, False, 128, False),
        (True, 3, False, 128, False),
        (True, 0, True, 128, False),
        (True, 0, False, 64, False),
    ],
)
def test_flashinfer_qli_pcp_dispatch(monkeypatch, partitioned, decode_tokens, capturing, page_size, use_flashinfer):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing)
    indices = torch.empty(3, 1, 2048, dtype=torch.int32)
    op = Mock(return_value=(indices, torch.empty(0)))
    native = Mock()
    dispatch = qli.QuantLightningIndexerPrefill(native, op)
    metadata = SimpleNamespace(
        pcp_partitioned=partitioned,
        num_decode_tokens=decode_tokens,
        num_actual_tokens=3,
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor([128, 192], dtype=torch.int32),
        block_table=torch.arange(8, dtype=torch.int32).view(2, 4)[:, :2],
    )
    # Aligned padding between pages is supported without copying the cache.
    key = torch.empty(4, page_size + 16, 1, 128, dtype=torch.int8)[:, :page_size]
    key_scale = torch.empty(4, page_size + 16, 1, 1, dtype=torch.float16)[:, :page_size]
    query = torch.empty(128, 96, dtype=torch.int8).t()
    weights = torch.randn(3, 64)[:, ::2]
    scales = torch.arange(96, dtype=torch.float16).view(12, 8).t()
    selected = dispatch.select(metadata, key, key_scale)
    if not use_flashinfer:
        assert selected is native
        op.assert_not_called()
        return

    result = selected(
        query,
        scales,
        (3, 32, 128),
        weights,
        (key, key_scale),
        0,
        1,
        metadata,
        metadata.query_start_loc[1:],
        metadata.actual_seq_lengths_key,
        True,
        False,
        True,
        topk=2048,
    )
    assert result is indices
    op.assert_called_once()
    q, k, w, qs, ks, offsets, lengths, table = op.call_args.args
    assert q.shape == (3, 32, 128) and qs.shape == (3, 32)
    assert k is key and ks.data_ptr() == key_scale.data_ptr()
    assert ks.shape == (4, 128, 1)
    assert q.is_contiguous() and qs.is_contiguous()
    torch.testing.assert_close(qs, scales.reshape(3, 32))
    assert w.is_contiguous() and table.is_contiguous()
    torch.testing.assert_close(w, weights.half())
    torch.testing.assert_close(offsets, metadata.query_start_loc)
    torch.testing.assert_close(lengths, metadata.actual_seq_lengths_key)
    torch.testing.assert_close(table, metadata.block_table)
    assert op.call_args.kwargs == {"topk": 2048, "mask_mode": 3}


@pytest.mark.parametrize("layout", ["key_inner", "key_page", "scale_inner", "scale_page"])
def test_flashinfer_qli_rejects_unsupported_cache_strides(layout):
    op = Mock()
    native = Mock()
    dispatch = qli.QuantLightningIndexerPrefill(native, op)
    metadata = SimpleNamespace(pcp_partitioned=True, num_decode_tokens=0, query_start_loc=torch.tensor([0, 1]))
    key = torch.empty(2, 128, 1, 128, dtype=torch.int8)
    scale = torch.empty(2, 128, 1, 1, dtype=torch.float16)
    if layout == "key_inner":
        key = key.transpose(1, 3)
    elif layout == "key_page":
        key = torch.empty_strided(key.shape, (16385, 128, 128, 1), dtype=key.dtype)
    elif layout == "scale_inner":
        scale = torch.empty(2, 256, 1, 1, dtype=scale.dtype)[:, ::2]
    else:
        scale = torch.empty(2, 129, 1, 1, dtype=scale.dtype)[:, :128]
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        assert dispatch.select(metadata, key, scale) is native
    op.assert_not_called()


def test_sfa_indexer_backend_contract():
    assert AscendSFAIndexerBackend.accept_output_buffer
    assert AscendSFAIndexerBackend.get_name() == "ASCEND_SFA_INDEXER"
    assert AscendSFAIndexerBackend.get_builder_cls() is AscendSFAIndexerMetadataBuilder
    assert AscendSFAIndexerBackend.get_kv_cache_shape(8, 128, 1, 160) == (
        8,
        128,
        1,
        160,
    )
    assert AscendSFAIndexerBackend.get_supported_kernel_block_sizes() == [128]


@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_metadata_builder_builds_kernel_metadata(mock_cos_sin, mock_get_ascend_config):
    cos = torch.zeros(5, 1, 1, 8)
    sin = torch.zeros(5, 1, 1, 8)
    mock_cos_sin.return_value = (cos, sin)

    builder = _make_builder()
    assert builder.reorder_batch_threshold is None
    assert builder.get_cudagraph_support(MagicMock(), MagicMock()) is AttentionCGSupport.UNIFORM_BATCH

    common = _make_common_metadata()
    metadata = builder.build(0, common)

    assert isinstance(metadata, AscendSFAIndexerMetadata)
    assert metadata.num_actual_tokens == 4
    assert not metadata.pcp_partitioned
    assert torch.equal(metadata.slot_mapping, common.slot_mapping[:4])
    assert torch.equal(metadata.seq_lens, common.seq_lens[:2])
    assert torch.equal(metadata.cum_query_lens, common.query_start_loc[1:3])
    assert torch.equal(metadata.block_table, common.block_table_tensor[:2])
    assert metadata.block_size == _KERNEL_BLOCK_SIZE
    assert torch.equal(metadata.actual_seq_lengths_query, common.query_start_loc[1:3])
    assert torch.equal(metadata.query_start_loc, common.query_start_loc[:3])
    assert metadata.query_start_loc.data_ptr() == common.query_start_loc.data_ptr()
    assert torch.equal(metadata.actual_seq_lengths_key, common.seq_lens[:2])
    assert metadata.num_decode_tokens == 0

    positions = mock_cos_sin.call_args.args[0]
    assert torch.equal(positions, common.positions[:4])
    assert mock_cos_sin.call_args.kwargs["use_cache"] is True
    assert torch.equal(metadata.cos, cos[:4])
    assert torch.equal(metadata.sin, sin[:4])
    # Ordinary target execution reuses the framework's graph-stable RoPE
    # tables instead of introducing another asynchronously copied buffer.
    assert metadata.cos.data_ptr() == cos.data_ptr()
    assert metadata.sin.data_ptr() == sin.data_ptr()


def _make_decode_pcp_context() -> SimpleNamespace:
    # Only the global-prefill flag is read when no request is prefilling.
    return SimpleNamespace(global_batch=SimpleNamespace(is_prefilling_np=torch.tensor([False])))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("rows", [8, 9, 10])
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sharded_indexer_pcp_request_capacity(mock_cos_sin, native, rows):
    # Four PCP prefills become eight segments, plus one possible graph dummy.
    builder = _make_builder(pcp_size=2)
    builder.use_sharded_dcp = True
    builder.use_native_dcp_qli = native
    builder.vllm_config.parallel_config.cp_kv_cache_interleave_size = 2
    mock_cos_sin.return_value = (torch.zeros(rows * 2, 1, 1, 8), torch.zeros(rows * 2, 1, 1, 8))
    common = _make_common_metadata()
    common.num_reqs = rows
    common.num_actual_tokens = common.num_input_tokens = rows * 2
    common.slot_mapping = torch.arange(rows * 2)
    common.positions = torch.arange(rows * 2)
    common.query_start_loc = torch.arange(0, rows * 2 + 1, 2, dtype=torch.int32)
    common.query_start_loc_cpu = common.query_start_loc.clone()
    common.seq_lens = torch.arange(2, rows * 2 + 1, 2, dtype=torch.int32)
    common.block_table_tensor = torch.zeros(rows, 2, dtype=torch.int32)
    common.is_prefilling = torch.ones(rows, dtype=torch.bool)
    expected_lengths = torch.tensor(
        [sum(p // 2 % 2 == 1 for p in range(int(n))) for n in common.seq_lens], dtype=torch.int32
    )

    def lengths(seq_lens, out, *args):
        assert out.numel() == seq_lens.numel(), "request output is smaller than the kernel write range"
        out.copy_(expected_lengths)

    ops: Any = ModuleType("vllm_ascend.ops.triton.sharded_indexer")
    ops.build_local_key_lengths = Mock(side_effect=lengths)
    ops.build_local_lengths = Mock(side_effect=lambda seq, query, out, visible, *args: lengths(seq, out))
    with (
        patch.dict("sys.modules", {ops.__name__: ops}),
        patch(
            "vllm_ascend.attention.indexer.get_dcp_group", return_value=SimpleNamespace(world_size=2, rank_in_group=1)
        ),
        patch(
            "vllm_ascend.attention.indexer.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda capability: False),
        ),
    ):
        if rows > 9:
            with pytest.raises(ValueError, match="request.*capacity"):
                builder.build(0, common)
            ops.build_local_key_lengths.assert_not_called()
            ops.build_local_lengths.assert_not_called()
        else:
            metadata = builder.build(0, common)
            torch.testing.assert_close(metadata.actual_seq_lengths_key, expected_lengths)


@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_metadata_builder_emits_full_slot_mapping_under_pcp(mock_cos_sin, mock_get_ascend_config):
    mock_cos_sin.return_value = (torch.zeros(5, 1, 1, 8), torch.zeros(5, 1, 1, 8))

    builder = _make_builder(pcp_size=2)
    common = _make_common_metadata()
    common.pcp_context = _make_decode_pcp_context()
    metadata = builder.build(0, common)

    # Under PCP the commit writes the gathered prefill region too, so the
    # builder emits the full slot mapping instead of the input-token slice.
    assert metadata.pcp_partitioned
    assert metadata.slot_mapping is common.slot_mapping


@pytest.mark.parametrize("capture", [False, True])
@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_native_dcp_decode_boundary(mock_cos_sin, mock_get_ascend_config, capture):
    mock_get_ascend_config.return_value.c8_reshape_optim_enabled = False
    mock_cos_sin.return_value = (torch.zeros(2, 1, 1, 8), torch.zeros(2, 1, 1, 8))
    common = _make_common_metadata()
    common.num_actual_tokens = common.num_input_tokens = 2
    common.query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    common.query_start_loc_cpu = common.query_start_loc.clone()
    common.max_query_len = 1
    common.is_prefilling = torch.tensor([False, False])
    builder = _make_builder(pcp_size=1, dcp_size=8)
    metadata = builder.build_for_cudagraph_capture(common) if capture else builder.build(0, common)
    assert metadata.num_decode_tokens == metadata.num_actual_tokens == 2


@pytest.mark.parametrize("pcp_size,dcp_size,expected_decode_tokens", [(2, 1, 1), (2, 2, 1), (1, 8, 1)])
@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_metadata_builder_preserves_pcp_decode_boundary(
    mock_cos_sin, mock_get_ascend_config, pcp_size, dcp_size, expected_decode_tokens
):
    mock_cos_sin.return_value = (torch.zeros(4, 1, 1, 8), torch.zeros(4, 1, 1, 8))
    common = _make_common_metadata()
    common.query_start_loc = torch.tensor([0, 1, 4], dtype=torch.int32)
    common.query_start_loc_cpu = common.query_start_loc.clone()
    common.max_query_len = 3
    common.is_prefilling = torch.tensor([False, True])

    common.pcp_context = _make_decode_pcp_context()

    metadata = _make_builder(pcp_size=pcp_size, dcp_size=dcp_size).build(0, common)

    # Preserve the boundary for PCP gathering and native DCP fused stores.
    assert metadata.num_decode_tokens == expected_decode_tokens


@pytest.mark.parametrize(
    "pcp_size,dcp_size,pd_decode_recompute,expected_decode_tokens",
    [(2, 2, False, 0), (2, 2, True, 0), (1, 8, False, 0), (1, 8, True, 2)],
)
@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_metadata_builder_preserves_rescheduled_prefill_boundary(
    mock_cos_sin,
    mock_get_ascend_config,
    pcp_size,
    dcp_size,
    pd_decode_recompute,
    expected_decode_tokens,
):
    mock_cos_sin.return_value = (torch.zeros(2, 1, 1, 8), torch.zeros(2, 1, 1, 8))
    common = _make_common_metadata()
    common.num_actual_tokens = 2
    common.num_input_tokens = 2
    common.query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    common.query_start_loc_cpu = common.query_start_loc.clone()
    common.max_query_len = 1
    common.is_prefilling = torch.tensor([True, True])

    with patch(
        "vllm_ascend.attention.indexer.is_pd_decode_recompute_scheduler_enabled",
        return_value=pd_decode_recompute,
    ):
        common.pcp_context = _make_decode_pcp_context() if pcp_size > 1 else None
        metadata = _make_builder(pcp_size=pcp_size, dcp_size=dcp_size).build(0, common)

    # PCP marks last-token recomputes before partitioning. A local one-token
    # fragment still marked as prefill must participate in the KV gather.
    assert metadata.num_decode_tokens == expected_decode_tokens


@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_metadata_builder_owns_replicated_dcp_addresses(
    mock_cos_sin,
    mock_get_ascend_config,
):
    mock_cos_sin.return_value = (torch.zeros(5, 1, 1, 8), torch.zeros(5, 1, 1, 8))
    common = _make_common_metadata()

    metadata = _make_builder(dcp_size=2).build(0, common)

    torch.testing.assert_close(
        metadata.block_table,
        torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        metadata.slot_mapping,
        torch.tensor([0, 1, 512, 513], dtype=torch.int32),
    )
    torch.testing.assert_close(
        metadata.cache_scatter_indices,
        torch.tensor([[0, 0], [0, 1], [4, 0], [4, 1]], dtype=torch.int32),
    )
    # The builder derives the replicated view without changing the local view
    # consumed by the SFA cache backend.
    torch.testing.assert_close(common.slot_mapping, torch.tensor([1, 2, 3, 4, 5]))
    torch.testing.assert_close(common.block_table_tensor, torch.arange(6).view(3, 2))


@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_draft_metadata_owns_per_step_dcp_buffers(
    mock_cos_sin,
    mock_get_ascend_config,
):
    mock_cos_sin.return_value = (
        torch.zeros(5, 1, 1, 8),
        torch.zeros(5, 1, 1, 8),
    )
    builder = _make_builder(dcp_size=2, num_speculative_tokens=3)
    common = _make_common_metadata()

    step_one = builder.build_for_drafting(common, 1)
    step_one_slots = step_one.slot_mapping.clone()
    step_one_blocks = step_one.block_table.clone()
    step_one_indices = step_one.cache_scatter_indices.clone()
    # The proposer owns one persistent slot tensor per logical draft step;
    # its address is also the key for every derived metadata buffer.
    common.slot_mapping = common.slot_mapping.clone()
    common.positions = torch.tensor([2, 3, 2, 3, 9])
    step_two = builder.build_for_drafting(common, 2)

    assert step_one.slot_mapping.data_ptr() != step_two.slot_mapping.data_ptr()
    assert step_one.block_table.data_ptr() != step_two.block_table.data_ptr()
    assert step_one.cache_scatter_indices.data_ptr() != step_two.cache_scatter_indices.data_ptr()
    torch.testing.assert_close(step_one.slot_mapping, step_one_slots)
    torch.testing.assert_close(step_one.block_table, step_one_blocks)
    torch.testing.assert_close(step_one.cache_scatter_indices, step_one_indices)


@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_graph_capture_owns_stable_per_step_buffers(mock_cos_sin, mock_get_ascend_config):
    mock_cos_sin.side_effect = [
        (torch.full((4, 1, 1, 8), value), torch.full((4, 1, 1, 8), -value)) for value in range(4)
    ]
    builder = _make_builder(num_speculative_tokens=3)
    common = _make_common_metadata()

    first = builder.build_for_graph_capture(common)
    first_runtime = builder.build(common_prefix_len=0, common_attn_metadata=common)
    common.slot_mapping = common.slot_mapping.clone()
    second = builder.build_for_graph_capture(common)
    second_runtime = builder.build_for_drafting(common, draft_index=1)

    for field in ("slot_mapping", "cos", "sin", "cache_scatter_indices"):
        assert getattr(first, field).data_ptr() != getattr(second, field).data_ptr()
        assert getattr(first, field).data_ptr() == getattr(first_runtime, field).data_ptr()
        assert getattr(second, field).data_ptr() == getattr(second_runtime, field).data_ptr()
    torch.testing.assert_close(first.cos, torch.ones_like(first.cos))
    torch.testing.assert_close(first.sin, -torch.ones_like(first.sin))
    torch.testing.assert_close(second.cos, torch.full_like(second.cos, 3))
    torch.testing.assert_close(second.sin, torch.full_like(second.sin, -3))


@pytest.mark.parametrize("for_cudagraph_capture", [False, True])
@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sfa_indexer_metadata_builder_builds_pcp_dcp_slots(
    mock_cos_sin,
    mock_get_ascend_config,
    for_cudagraph_capture,
):
    mock_cos_sin.return_value = (torch.zeros(5, 1, 1, 8), torch.zeros(5, 1, 1, 8))
    common = _make_common_metadata()
    global_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=3,
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        query_start_loc_np=torch.tensor([0, 3], dtype=torch.int32).numpy(),
        seq_lens=torch.tensor([384], dtype=torch.int32),
        positions=torch.tensor([0, 128, 256], dtype=torch.int64),
        is_prefilling_np=torch.tensor([True]),
    )
    pcp_context = SimpleNamespace(
        global_batch=global_batch,
        global_block_tables=(torch.tensor([[10, 11]], dtype=torch.int32),),
        padded_gather_idx=torch.tensor([2, 0, 1, 0], dtype=torch.int64),
        gathered_kv_write_mask=torch.tensor([True, True, True, False]),
    )

    builder = _make_builder(pcp_size=2, dcp_size=2)
    common.pcp_context = pcp_context
    common.pcp_cache_group_idx = 0
    if for_cudagraph_capture:
        metadata = builder.build_for_cudagraph_capture(common)
    else:
        metadata = builder.build(0, common)

    torch.testing.assert_close(
        metadata.block_table,
        torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        metadata.slot_mapping,
        torch.tensor([2816, 2560, 2688, -1], dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "decode_tokens,actual_tokens,sharded_layout,shard_decode",
    [(0, 4, True, False), (1, 4, True, False), (4, 4, True, True), (4, 4, True, False), (4, 3, False, False)],
    ids=["prefill", "mixed", "sharded-decode", "replicated-decode", "replicated-draft-padding"],
)
def test_c4_pcp_gather_preserves_packed_bytes(monkeypatch, decode_tokens, actual_tokens, sharded_layout, shard_decode):
    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    indexer.pcp_size = 2
    indexer.enable_sparse_li_c4 = True
    indexer._is_pcp_decode_sharded = shard_decode
    # The CPU surrogate retains packed FP4's one-byte storage; the NPU test
    # additionally checks the real dynamic MX quantization output.
    key = torch.arange(256, dtype=torch.uint8).reshape(4, 64)
    scale_bytes = torch.tensor([0, 1, 127, 255] * 4, dtype=torch.uint8).reshape(4, 2, 2)
    scale = scale_bytes.view(torch.float8_e8m0fnu)
    slots = torch.arange(8 if sharded_layout else 4)
    metadata = SimpleNamespace(
        slot_mapping=slots,
        num_decode_tokens=decode_tokens,
        num_actual_tokens=actual_tokens,
        pcp_partitioned=sharded_layout,
        kv_gather_block_ids=None,
    )

    def all_gather_sync(tensor, dim):
        assert tensor.dtype == torch.uint8
        assert dim == 0
        return torch.cat((tensor, tensor.bitwise_xor(128)), dim=0)

    def all_gather_async(tensor, group):
        assert tensor.dtype == torch.uint8
        return torch.cat((tensor, tensor.bitwise_xor(128)), dim=0), None

    sync_gather = Mock(side_effect=all_gather_sync)
    async_gather = Mock(side_effect=all_gather_async)
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: SimpleNamespace(world_size=2, all_gather=sync_gather))
    monkeypatch.setattr(indexer_module, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(indexer_module, "all_gather_async", async_gather)
    gathered = indexer._gather_cache_inputs(key, scale, metadata)
    replicated = (0 if shard_decode else decode_tokens) if sharded_layout else actual_tokens
    assert callable(gathered) == (sharded_layout and replicated == 0)
    actual_key, actual_scale, actual_slots = gathered() if callable(gathered) else gathered
    if sharded_layout and replicated == 0:
        expected_key = torch.cat((key, key.bitwise_xor(128)))
        expected_scale = torch.cat((scale_bytes, scale_bytes.bitwise_xor(128)))
        expected_slots = slots
        assert async_gather.call_count == 2
        sync_gather.assert_not_called()
    elif sharded_layout and replicated < key.shape[0]:
        expected_key = torch.cat((key, key[replicated:].bitwise_xor(128)))
        expected_scale = torch.cat((scale_bytes, scale_bytes[replicated:].bitwise_xor(128)))
        expected_slots = torch.cat((slots[:4], slots[4 + replicated :]))
        assert sync_gather.call_count == 2
        async_gather.assert_not_called()
    else:
        expected_key, expected_scale, expected_slots = (
            key[:replicated],
            scale_bytes[:replicated],
            slots[:replicated],
        )
        sync_gather.assert_not_called()
        async_gather.assert_not_called()
    assert actual_key.dtype == key.dtype
    assert actual_scale is not None
    assert actual_scale.dtype == scale.dtype
    assert torch.equal(actual_key.view(torch.uint8), expected_key)
    assert torch.equal(actual_scale.view(torch.uint8), expected_scale)
    assert torch.equal(actual_slots, expected_slots)


@pytest.mark.parametrize("rows", [2, 4])
def test_pcp_dcp_decode_writes_only_the_replicated_prefix(monkeypatch, rows):
    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    indexer.pcp_size = 2
    indexer.enable_sparse_li_c4 = False
    indexer._is_pcp_decode_sharded = False
    key = torch.arange(rows * 4).reshape(rows, 4)
    scale = torch.arange(rows)
    slots = torch.arange(rows) + 10
    metadata = SimpleNamespace(pcp_partitioned=True, slot_mapping=slots, num_decode_tokens=2, num_actual_tokens=2)
    gather = Mock(side_effect=AssertionError("Replicated decode must not gather"))
    monkeypatch.setattr(indexer_module, "all_gather_async", gather)

    keys, scales, indices = indexer._gather_cache_inputs(key, scale, metadata)
    torch.testing.assert_close(keys, key[:2])
    torch.testing.assert_close(scales, scale[:2])
    torch.testing.assert_close(indices, slots[:2])
    gather.assert_not_called()


def test_c4_without_pcp_preserves_inputs(monkeypatch):
    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    indexer.pcp_size = 1
    indexer.enable_sparse_li_c4 = True
    key = torch.zeros(2, 64, dtype=torch.uint8)
    scale = torch.zeros(2, 2, 2, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    slots = torch.arange(2)
    gather = Mock(side_effect=AssertionError("Non-PCP input must not enter the gather path"))
    monkeypatch.setattr(indexer_module, "_gather_prefill_cache_inputs", gather)
    monkeypatch.setattr(indexer_module, "all_gather_async", gather)
    result = indexer._gather_cache_inputs(key, scale, SimpleNamespace(slot_mapping=slots, pcp_partitioned=False))
    assert not callable(result)
    assert all(actual is original for actual, original in zip(result, (key, scale, slots)))
    gather.assert_not_called()


@pytest.mark.parametrize(
    "key_dtype,scale_dtype,local_tokens,compute_topk,decode_tokens,shard_decode",
    [
        pytest.param(torch.float8_e4m3fn, torch.float32, 4, True, 0, False, id="fp8"),
        pytest.param(torch.int8, torch.float16, 4, True, 0, False, id="int8"),
        pytest.param(torch.uint8, torch.float8_e8m0fnu, 4, True, 0, False, id="packed-fp4"),
        pytest.param(torch.float8_e4m3fn, torch.float32, 0, False, 0, False, id="empty-receiver"),
        pytest.param(torch.float8_e4m3fn, torch.float32, 4, False, 0, False, id="cache-write-only"),
        pytest.param(torch.float8_e4m3fn, torch.float32, 4, True, 1, True, id="sharded-mixed"),
        pytest.param(torch.bfloat16, None, 4, True, 4, True, id="sharded-unquantized-decode"),
    ],
)
def test_pcp_indexer_gather_overlaps_q_before_cache_write(
    monkeypatch, key_dtype, scale_dtype, local_tokens, compute_topk, decode_tokens, shard_decode
):
    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(indexer)
    indexer.pcp_size = 2
    indexer._is_pcp_decode_sharded = shard_decode
    indexer.enable_sparse_li_c4 = key_dtype == torch.uint8
    indexer._can_fuse_k_cache = Mock(return_value=False)
    indexer.k_cache = SimpleNamespace(kv_cache=())
    indexer.wk_weights_proj = Mock()
    indexer.wq_b = Mock()

    hidden = torch.ones(4, 2)
    raw_key = torch.arange(8, dtype=torch.uint8).reshape(4, 2)
    if key_dtype == torch.bfloat16:
        key = raw_key.to(key_dtype)
    else:
        key = raw_key.view(key_dtype)
    if scale_dtype is None:
        scale = None
    elif scale_dtype == torch.float8_e8m0fnu:
        scale = torch.tensor([0, 1, 127, 255], dtype=torch.uint8).reshape(4, 1).view(scale_dtype)
    else:
        scale = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=scale_dtype).reshape(4, 1)
    weights = torch.ones(4, 1)
    slots = torch.arange(8)
    indexer.forward_k = Mock(return_value=(key, scale, weights))
    query = torch.ones(4, 1, 2)
    topk = torch.zeros(4, 1, 1, dtype=torch.int32)
    events = []

    def project_q(*args):
        events.append("q")
        return query, None, query.shape, args[-1]

    def wire_dtype_for(dtype):
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e8m0fnu):
            return torch.uint8
        return dtype

    def remote_rows(send):
        if send.dtype == torch.uint8:
            return send.bitwise_xor(128)
        return send + 8

    expected_wire_dtypes = [wire_dtype_for(key_dtype)]
    if scale_dtype is not None:
        expected_wire_dtypes.append(wire_dtype_for(scale_dtype))
    launch_idx = 0

    def gather_async(send, group):
        nonlocal launch_idx
        assert send.dtype == expected_wire_dtypes[launch_idx]
        launch_idx += 1
        assert send.shape[0] == key.shape[0]
        events.append("launch")
        received = torch.cat((send, remote_rows(send)), dim=0)
        output = torch.empty_like(received)

        def wait():
            events.append("wait")
            output.copy_(received)

        return output, SimpleNamespace(wait=wait)

    def write_cache(key_gathered, scale_gathered, write_slots, scatter_indices):
        events.append("write")
        assert (scale_gathered is None) == (scale is None)
        for local, gathered in ((key, key_gathered), (scale, scale_gathered)):
            if local is None:
                continue
            assert gathered.dtype == local.dtype
            wire_dtype = wire_dtype_for(local.dtype)
            sent = local.view(wire_dtype)
            expected = torch.cat((sent, remote_rows(sent)))
            torch.testing.assert_close(gathered.view(wire_dtype), expected)
        torch.testing.assert_close(write_slots, slots)

    def select_topk(q, topk_weights, backend, metadata, q_scale):
        events.append("select")
        assert q is query and topk_weights is weights and q_scale is None
        return topk

    indexer._forward_q = Mock(side_effect=project_q)
    indexer.write_cache = Mock(side_effect=write_cache)
    metadata = AscendSFAIndexerMetadata(
        num_actual_tokens=local_tokens,
        slot_mapping=slots,
        seq_lens=torch.tensor([4]),
        cum_query_lens=torch.tensor([4]),
        block_table=torch.tensor([[0]]),
        sin=torch.empty(4, 0),
        cos=torch.empty(4, 0),
        actual_seq_lengths_query=torch.tensor([4]),
        actual_seq_lengths_key=torch.tensor([4]),
        num_decode_tokens=decode_tokens,
        pcp_partitioned=True,
        topk_selector=select_topk,
    )
    group = SimpleNamespace(world_size=2)
    monkeypatch.setattr(indexer_module, "get_pcp_group", lambda: group)
    monkeypatch.setattr(indexer_module, "all_gather_async", gather_async)
    result = indexer(hidden, hidden, hidden, metadata, compute_topk=compute_topk)

    collectives = 1 if scale is None else 2
    has_query = compute_topk and local_tokens > 0
    expected_events = ["launch"] * collectives + (["q"] if has_query else [])
    expected_events += ["wait"] * collectives + ["write"] + (["select"] if has_query else [])
    assert events == expected_events
    assert result is (topk if has_query else None)


def test_c4_cache_write_preserves_packed_bytes(monkeypatch):
    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    indexer.enable_sparse_li_c4 = True
    indexer.enable_sparse_li_c8 = False
    key_cache = torch.full((2, 128, 1, 64), 23, dtype=torch.uint8)
    scale_bytes = torch.full((2, 128, 1, 2, 2), 23, dtype=torch.uint8)
    indexer.k_cache = SimpleNamespace(kv_cache=(key_cache, scale_bytes.view(torch.float8_e8m0fnu)))
    packed_key = torch.arange(3 * 64, dtype=torch.uint8).view(3, 64)
    scale = torch.arange(12, dtype=torch.uint8).view(3, 2, 2)
    slots = torch.tensor([1, 129, 255])
    # A CPU tensor cannot use the NPU-only FP4 dtype. Its one-byte storage
    # surrogate exercises the packed-dtype branch without an NPU allocation.
    monkeypatch.setattr(torch_npu, "float4_e2m1fn_x2", torch.uint8, raising=False)

    def scatter(cache, indices, updates):
        assert cache.dtype == updates.dtype == torch.uint8
        cache[indices.flatten()] = updates

    scatter_op = Mock(side_effect=scatter)
    monkeypatch.setattr("vllm_ascend.attention.indexer.DeviceOperator.scatter_cache", scatter_op)

    indexer.write_cache(packed_key, scale.view(torch.float8_e8m0fnu), slots)

    expected_key = torch.full_like(key_cache, 23).view(-1, 64)
    expected_scale = torch.full_like(scale_bytes, 23).view(-1, 2, 2)
    expected_key[slots] = packed_key
    expected_scale[slots] = scale
    assert torch.equal(key_cache.view(-1, 64), expected_key)
    assert torch.equal(scale_bytes.view(-1, 2, 2), expected_scale)
    assert scatter_op.call_count == 2


@pytest.mark.parametrize("contiguous_cache,scale_tail_stride", [(False, 1), (False, 7), (True, 1)])
def test_c8_fp8_cache_write_uses_strided_store(monkeypatch, contiguous_cache, scale_tail_stride):
    block_size, width = _KERNEL_BLOCK_SIZE, 128
    page_stride = block_size * (width + 4)
    raw = torch.zeros(2 * page_stride, dtype=torch.uint8)
    key_cache = raw.view(torch.float8_e4m3fn).as_strided((2, block_size, 1, width), (page_stride, width, width, 1))
    scale_cache = raw.view(torch.float32).as_strided(
        (2, block_size, 1, 1), (page_stride // 4, 1, 1, scale_tail_stride), block_size * width // 4
    )
    if contiguous_cache:
        key_cache, scale_cache = key_cache.contiguous(), scale_cache.contiguous()
    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    indexer.enable_sparse_li_c8, indexer.enable_sparse_li_c4 = True, False
    indexer.k_cache = SimpleNamespace(kv_cache=(key_cache, scale_cache))
    key_bytes = torch.arange(3 * width).to(torch.uint8).view(3, width)
    scales = torch.ones(3, 1, dtype=torch.float32)
    slots = torch.tensor([0, block_size + 1, -1], dtype=torch.int32)
    store, scatter = Mock(), Mock()
    monkeypatch.setattr(indexer_module, "HAS_TRITON", True)
    monkeypatch.setattr(indexer_module, "store_indexer_key_scale", store)
    monkeypatch.setattr(indexer_module.DeviceOperator, "scatter_cache", scatter)

    indexer.write_cache(key_bytes.view(torch.float8_e4m3fn), scales, slots)

    if contiguous_cache:
        store.assert_not_called()
        assert scatter.call_count == 2
        return
    store.assert_called_once()
    key_arg, scale_arg, slots_arg, cache_arg, scale_cache_arg = store.call_args.args
    assert key_arg.dtype == cache_arg.dtype == torch.uint8
    assert key_arg.data_ptr() == key_bytes.data_ptr()
    assert cache_arg.data_ptr() == key_cache.data_ptr()
    assert torch.equal(key_arg, key_bytes)
    assert scale_arg is scales and slots_arg is slots and scale_cache_arg is scale_cache
    assert store.call_args.kwargs == {
        "block_size": block_size,
        "key_block_stride": key_cache.stride(0),
        "scale_block_stride": scale_cache.stride(0),
    }
    scatter.assert_not_called()


@pytest.mark.parametrize("query_lengths,key_lengths", [([2, 3], [2, 3]), ([1, 1], [31, 65])])
def test_c4_a5_selector_operator_contract(monkeypatch, query_lengths, key_lengths):
    tokens, heads, head_dim = sum(query_lengths), 64, 128
    topk = 1024
    query = torch.zeros(tokens * heads, head_dim // 2, dtype=torch.uint8)
    query_scale = torch.zeros(tokens, heads, 2, 2, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    key = torch.zeros(4, 128, 1, head_dim // 2, dtype=torch.uint8)
    key_scale = torch.zeros(4, 128, 1, 2, 2, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    weights = torch.arange(tokens * heads, dtype=torch.float32).view(tokens, heads).to(torch.bfloat16)
    query_ends = torch.tensor(query_lengths, dtype=torch.int32).cumsum(0).to(torch.int32)
    key_lengths = torch.tensor(key_lengths, dtype=torch.int32)
    metadata = SimpleNamespace(block_table=torch.tensor([[1], [3]], dtype=torch.int32))
    kernel_metadata = object()
    expected = torch.zeros(tokens, 1, topk, dtype=torch.int32)
    metadata_op = Mock(return_value=kernel_metadata)
    select_op = Mock(return_value=(expected, torch.empty(0)))
    monkeypatch.setattr(A5DeviceAdaptor, "_load_cann_quant_lightning_indexer_ops", lambda: (metadata_op, select_op))

    result = A5DeviceAdaptor.indexer_select_post_process(
        query,
        query_scale,
        (tokens, heads, head_dim),
        weights,
        (key, key_scale),
        0,
        1,
        metadata,
        query_ends,
        key_lengths,
        False,
        True,
        False,
        topk=topk,
    )

    assert result is expected
    q_arg, k_arg, w_arg, qs_arg, ks_arg = select_op.call_args.args
    assert q_arg.shape == (tokens, heads, head_dim // 2)
    assert q_arg.data_ptr() == query.data_ptr()
    assert k_arg is key and qs_arg is query_scale and ks_arg is key_scale
    assert w_arg.dtype == torch.float32
    torch.testing.assert_close(w_arg, weights.float())
    for call in (metadata_op.call_args, select_op.call_args):
        args = call.kwargs
        assert args["quant_mode"] == 5 and args["topk"] == topk
        assert args["layout_q"] == "TND" and args["layout_k"] == "PA_BBND"
        assert args["mask_mode"] == 3 and args["cmp_ratio"] == 1
        assert torch.equal(args["cu_seqlens_q"], torch.cat((torch.zeros(1, dtype=torch.int32), query_ends)))
        assert args["seqused_k"] is key_lengths
    assert metadata_op.call_args.kwargs["head_dim"] == head_dim
    assert metadata_op.call_args.kwargs["num_heads_q"] == heads
    assert select_op.call_args.kwargs["metadata"] is kernel_metadata
    assert select_op.call_args.kwargs["block_table"] is metadata.block_table


def test_c4_cache_spec_accounts_for_packed_key_and_mx_scales():
    spec = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
        scale_dim=4,
        scale_dtype=torch.float8_e8m0fnu,
        cache_sparse_li_c4=True,
    )
    assert spec.real_page_size_bytes == 128 * (64 + 4)
    assert spec.page_size_bytes == spec.real_page_size_bytes


@pytest.mark.parametrize("padded_tokens,actual_tokens", [(1, 1), (4, 1), (4, 0)])
@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_pcp_builder_resolves_replicated_draft_layout_with_padding(
    mock_cos_sin, mock_config, padded_tokens, actual_tokens
):
    common = _make_common_metadata()
    common.num_input_tokens = padded_tokens
    common.num_actual_tokens = actual_tokens
    common.slot_mapping = torch.full((padded_tokens,), -1, dtype=torch.int64)
    common.positions = torch.arange(padded_tokens)
    common.pcp_context = None
    mock_cos_sin.return_value = (torch.zeros(padded_tokens, 1, 1, 8), torch.zeros(padded_tokens, 1, 1, 8))
    builder = _make_builder(pcp_size=2)
    metadata = builder.build(0, common)
    assert not metadata.pcp_partitioned
    assert metadata.slot_mapping.numel() == padded_tokens
    assert metadata.cache_scatter_indices.shape == (actual_tokens, 2)

    # The draft layer is constructed under a model tag. Its builder runs
    # outside that scope, but their cache-write extents must still match.
    mock_config.return_value.is_sparse_li_c8_layer.return_value = False
    mock_config.return_value.is_sparse_li_c4_layer.return_value = False
    builder.vllm_config.model_config.hf_config.model_type = "deepseek_v32"
    with (
        patch("vllm.compilation.backends.model_tag", "dspark_head"),
        patch.object(indexer_module, "get_current_vllm_config", return_value=builder.vllm_config),
        patch.object(indexer_module, "enable_sfa_dcp_sharded_indexer", return_value=False),
        patch.object(AscendSFAIndexerBackend, "_build_cache_spec"),
        patch.object(indexer_module, "AscendSFAIndexerCache"),
    ):
        indexer = AscendSFAIndexerBackend(MagicMock(), qk_rope_head_dim=64)
    key = torch.arange(padded_tokens * 8).reshape(padded_tokens, 8)
    scale = torch.ones(padded_tokens, 1)
    with patch.object(indexer_module, "_gather_prefill_cache_inputs") as gather:
        rows, scales, slots = indexer._gather_cache_inputs(key, scale, metadata)
    gather.assert_not_called()
    torch.testing.assert_close(rows, key[:actual_tokens])
    torch.testing.assert_close(scales, scale[:actual_tokens])
    torch.testing.assert_close(slots, common.slot_mapping[:actual_tokens])


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "pcp_size,dcp_size,sharded,local_tokens,actual_tokens,decode_tokens,slots,write_slots",
    [
        (1, 1, False, 4, 3, 0, [127, 128, -1, 511], [127, 128, -1, 511]),
        (1, 1, False, 0, 0, 0, [], []),
        (2, 1, True, 2, 2, 2, [127, -1, 256, 511], [127, -1, 256, 511]),
        (2, 2, True, 2, 2, 0, [127, -1, 256, 511], [127, -1, 256, 511]),
        (2, 2, True, 3, 3, 1, [127, 128, -1, 127, 256, 511], [127, 128, -1, 256, 511]),
        (2, 2, True, 2, 2, 2, [127, 128, 127, 128], [127, 128]),
        (2, 1, False, 4, 1, 0, [127, -1, -1, -1], [127]),
        (2, 1, False, 4, 0, 0, [-1, -1, -1, -1], []),
    ],
)
def test_cache_scatter_indices_follow_final_pcp_write_order(
    slot_dtype, pcp_size, dcp_size, sharded, local_tokens, actual_tokens, decode_tokens, slots, write_slots
):
    # Physical manager pages can span several kernel pages. Scatter addresses
    # still use the cache view's 128-token axis, including negative pad slots.
    builder = _make_builder(pcp_size=pcp_size, dcp_size=dcp_size, physical_block_size=256)
    indices = builder._build_cache_scatter_indices(
        torch.tensor(slots, dtype=slot_dtype), local_tokens, actual_tokens, decode_tokens, sharded, "step"
    )
    expected_slots = torch.tensor(write_slots, dtype=slot_dtype)
    expected = torch.stack((expected_slots // 128, expected_slots % 128), dim=-1)
    torch.testing.assert_close(indices, expected)


@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_cache_scatter_indices_refresh_capture_storage_and_isolate_draft_steps(mock_cos_sin, mock_config):
    mock_cos_sin.return_value = (torch.zeros(5, 1, 1, 8), torch.zeros(5, 1, 1, 8))
    builder = _make_builder(num_speculative_tokens=3, physical_block_size=256)
    common = _make_common_metadata()
    captured = builder.build_for_graph_capture(common)
    common.slot_mapping[:4] = torch.tensor([127, 128, -1, 511])
    runtime = builder.build(0, common)
    assert captured.cache_scatter_indices.data_ptr() == runtime.cache_scatter_indices.data_ptr()
    expected_capture = torch.tensor([[0, 127], [1, 0], [-1, 127], [3, 127]])
    torch.testing.assert_close(captured.cache_scatter_indices, expected_capture)

    # A different persistent draft-step slot tensor must not overwrite the
    # addresses retained by the target or another captured draft graph.
    common.slot_mapping = torch.tensor([256, 257, 258, -1, -1])
    draft = builder.build_for_drafting(common, 1)
    assert draft.cache_scatter_indices.data_ptr() != captured.cache_scatter_indices.data_ptr()
    torch.testing.assert_close(captured.cache_scatter_indices, expected_capture)
    common.slot_mapping[:4] = torch.tensor([383, 384, -1, -1])
    rebuilt = builder.build_for_drafting(common, 1)
    assert rebuilt.cache_scatter_indices.data_ptr() == draft.cache_scatter_indices.data_ptr()
    torch.testing.assert_close(draft.cache_scatter_indices, torch.tensor([[2, 127], [3, 0], [-1, 127], [-1, 127]]))


def test_replicated_pcp_draft_invalidates_captured_padding_when_live_prefix_shrinks():
    builder = _make_builder(pcp_size=2)
    slots = torch.tensor([127, 128, 255, 256], dtype=torch.int64)
    captured = builder._build_cache_scatter_indices(slots, 4, 4, 0, False, "draft")
    slots.copy_(torch.tensor([511, -1, -1, -1]))
    runtime = builder._build_cache_scatter_indices(slots, 4, 1, 0, False, "draft")
    assert captured.data_ptr() == runtime.data_ptr()
    assert runtime.shape == (1, 2)
    torch.testing.assert_close(captured, torch.tensor([[3, 127], [-1, 127], [-1, 127], [-1, 127]]))


@pytest.mark.parametrize("c4", [False, True])
@pytest.mark.parametrize("c8", [False, True])
@pytest.mark.parametrize("replicas", [1, 4])
def test_indexer_owner_reports_data_scale_and_replication(monkeypatch, c4, c8, replicas):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=replicas),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(indexer_module, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(indexer_module, "enable_sfa_dcp_replicated_indexer", lambda _: replicas > 1)
    monkeypatch.setattr(indexer_module, "enable_sfa_dcp_sharded_indexer", lambda _: False)
    backend = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.head_dim = 128
    backend.enable_sparse_li_c4, backend.enable_sparse_li_c8 = c4, c8
    backend.c4_k_cache_dtype, backend.c4_k_scale_cache_dtype = torch.uint8, torch.float8_e8m0fnu
    backend.c8_k_cache_dtype, backend.c8_k_scale_cache_dtype = torch.int8, torch.float16
    source = LegacyMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
        is_draft=True,
    )
    spec = backend._build_cache_spec(source, config)
    assert backend.customize_spec(spec) is spec
    assert isinstance(spec, AscendSFAIndexerCacheSpec)
    assert spec.cache_role is source.cache_role and spec.is_draft
    assert spec.sfa_dcp_replicated_indexer_size == replicas
    assert spec.scale_dim == (4 if c4 else 1 if c8 else 0)
    assert spec.head_size == (64 if c4 else 128)
    assert spec.page_size_bytes == replicas * 128 * (68 if c4 else 130 if c8 else 256)

    prefix = "model.layers.0.self_attn.indexer.k_cache"
    old_owner = SimpleNamespace(head_dim=132, prefix=prefix, kv_cache=torch.empty(0), cache_config=config.cache_config)
    config.compilation_config.static_forward_context[prefix] = old_owner
    owner = AscendSFAIndexerCache(old_owner, spec, backend_cls=AscendSFAIndexerBackend)
    assert config.compilation_config.static_forward_context[prefix] is owner
    assert owner.get_kv_cache_spec(config) == spec
    owner.cache_enabled = False
    assert owner.get_kv_cache_spec(config) is None
    owner.cache_enabled = True
    assert owner.get_kv_cache_spec(config) == spec
    assert owner.get_attn_backend() is AscendSFAIndexerBackend


@pytest.mark.parametrize("mtp", [False, True])
def test_indexer_owner_tracks_runtime_cache_requirement(monkeypatch, mtp):
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.worker.v2 import attn_utils

    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(block_size=128),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(indexer_module, "get_current_vllm_config", lambda: config)
    spec = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    # Deliberately use a name that cannot be mapped to an attention layer.
    source = SimpleNamespace(
        prefix="cache_owner", head_dim=128, kv_cache=torch.empty(0), cache_config=config.cache_config
    )
    owner = AscendSFAIndexerCache(source, spec, backend_cls=AscendSFAIndexerBackend)
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.indexer = SimpleNamespace(k_cache=owner)
    impl.has_indexer = True
    impl._is_mtp_layer = mtp
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: {"cache_owner": owner})
    for skip_topk in (False, True, False):
        impl.skip_topk = skip_topk
        enabled = not skip_topk or mtp
        assert owner.cache_enabled is enabled
        specs = attn_utils.get_kv_cache_spec(config)
        assert ("cache_owner" in specs) is enabled
        if enabled:
            assert specs["cache_owner"] == replace(spec, block_stride_alignment=MultipleOf(_KERNEL_BLOCK_SIZE))
            assert owner.cache_spec == spec


@pytest.mark.parametrize("quant_mode", [1, 5])
def test_builder_prepares_qli_after_lengths_and_refreshes_each_step(monkeypatch, quant_mode):
    builder = _make_builder()
    config = QLIMetadataConfig(32, 128, quant_mode)
    builder._qli_metadata_buffers = QLIMetadataBuffers(config, 4)
    op = Mock(side_effect=lambda **kw: kw["seqused_k"].clone())
    monkeypatch.setattr(indexer_module.DeviceOperator, "get_indexer_metadata_op", lambda: op)
    monkeypatch.setattr(indexer_module, "get_cos_and_sin_mla", lambda *a, **kw: (torch.zeros(5, 1, 1, 8),) * 2)
    common = _make_common_metadata()
    first = builder.build(0, common)
    assert first.qli_inputs is not None
    assert first.qli_inputs.config.quant_mode == quant_mode
    torch.testing.assert_close(first.qli_inputs.query_start_loc, common.query_start_loc.to(torch.int32))
    common.seq_lens.add_(1)
    second = builder.build(0, common)
    assert second.qli_inputs.metadata.data_ptr() == first.qli_inputs.metadata.data_ptr()
    torch.testing.assert_close(first.qli_inputs.metadata, common.seq_lens[:2].to(torch.int32))
    assert op.call_count == 2


@pytest.mark.parametrize("topk", [1024, 2048])
def test_a5_builder_metadata_contract_from_cache_spec(topk):
    spec = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        cache_sparse_li_c8=True,
    )
    config = A5DeviceAdaptor.get_indexer_metadata_config(
        spec, SimpleNamespace(index_n_heads=32, index_head_dim=128, index_topk=topk)
    )
    assert config == QLIMetadataConfig(32, 128, 1, topk=topk)
    assert (
        A5DeviceAdaptor.get_indexer_metadata_config(replace(spec, cache_sparse_li_c8=False), SimpleNamespace()) is None
    )
    assert A5DeviceAdaptor.get_indexer_metadata_config(replace(spec, dtype=torch.bfloat16), SimpleNamespace()) is None


@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("local_tokens", [0, 8])
@pytest.mark.parametrize("entry", ["build", "draft", "capture"])
@patch("vllm_ascend.attention.indexer.get_ascend_config")
@patch("vllm_ascend.attention.indexer.get_cos_and_sin_mla")
def test_sharded_pcp_prefill_uses_global_history_and_local_query_rows(
    mock_cos_sin, mock_get_ascend_config, world, local_tokens, entry
):
    mock_cos_sin.return_value = (torch.zeros(8, 1, 1, 8), torch.zeros(8, 1, 1, 8))
    builder = _make_builder(
        pcp_size=2,
        dcp_size=world,
        sharded_dcp=True,
        physical_block_size=768,
        max_model_len=1536 * world,
        interleave=768,
    )
    global_table = torch.tensor(
        [
            list(range(6)) + [999] * 6,
            list(range(6)) + list(range(6, 12)),
            list(range(6)) + [998] * 6,
            list(range(6)) + list(range(18, 24)),
        ],
        dtype=torch.int32,
    )
    context = SimpleNamespace(
        global_batch=SimpleNamespace(num_reqs=4, is_prefilling_np=torch.ones(4, dtype=torch.bool)),
        global_block_tables=(global_table,),
        global_block_table_num_blocks=torch.tensor([[6, 12, 6, 12]], dtype=torch.int32),
    )
    common = _make_common_metadata()
    common.num_reqs = 8  # Two PCP segments per request, exceeding decode capacity.
    common.num_actual_tokens, common.num_input_tokens = local_tokens, 8
    common.block_table_tensor = global_table[[3, 1, 0, 2, 2, 0, 1, 3]]
    common.query_start_loc = common.query_start_loc_cpu = torch.arange(9, dtype=torch.int32)
    common.seq_lens = torch.arange(101, 109, dtype=torch.int32)
    common.positions = common.seq_lens - 1
    common.slot_mapping = torch.full((16,), -1, dtype=torch.int64)
    common.is_prefilling = torch.ones(8, dtype=torch.bool)
    common.max_query_len = 1
    common.pcp_context = context
    common.pcp_cache_group_idx = 0
    with builder.defer_device_metadata():
        if entry == "draft":
            metadata = builder.build_for_drafting(common, draft_index=0)
        elif entry == "capture":
            metadata = builder.build_for_graph_capture(common)
        else:
            metadata = builder.build(0, common)
    assert metadata.kv_gather_block_ids.tolist() == list(range(12)) + list(range(18, 24))
    assert metadata.slot_mapping is common.slot_mapping
    assert metadata.actual_seq_lengths_key is metadata.seq_lens
    assert metadata.block_table.shape == (8, 12 * world)
    assert metadata.local_visible_lengths is None
    assert metadata.qli_metadata is None and metadata.qli_metadata_group_id is None
    assert builder.take_device_metadata_tasks() == ()
    assert builder._sharded_seq_buffers == {}


@pytest.mark.parametrize("capture_size, expected_rows", [(0, 9), (16, 17)], ids=["split-prefill", "padded-graph"])
def test_hisparse_indexer_remap_capacity(capture_size, expected_rows):
    builder = _make_builder(pcp_size=2, hisparse_stride=3, capture_size=capture_size)
    assert builder._table_capacity[0] == expected_rows

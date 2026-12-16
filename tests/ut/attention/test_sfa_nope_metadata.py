# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadataBuilder

import vllm_ascend.attention.sfa_v1 as sfa
import vllm_ascend.attention.sfa_v1 as sparse_mla
from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention.utils import get_sfa_fp4_packed_head_dim
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily


def _builder(
    block_size, a5, monkeypatch, rope_dim=0, builder_cls=sfa.AscendSFAMetadataBuilder, tp_size=1, speculative=False
):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(
            max_model_len=max(4096, block_size + 2),
            get_head_size=lambda: 512,
            hf_text_config=SimpleNamespace(num_attention_heads=4, kv_lora_rank=512),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pcp_shard_decode_requests=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=32 if speculative else 4),
        speculative_config=SimpleNamespace(num_speculative_tokens=5) if speculative else None,
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[32] if speculative else [],
            static_forward_context={"layer": SimpleNamespace(qk_rope_head_dim=rope_dim)},
        ),
    )
    monkeypatch.setattr(
        sparse_mla,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.FP8_OPTIMIZED if a5 else None),
    )
    config_flags = SimpleNamespace(
        ascend_fusion_config=AscendFusionConfig(), enable_sparse_sfa_c8=False, enable_sparse_sfa_turboquant=False
    )
    monkeypatch.setattr(sfa, "get_ascend_config", lambda: config_flags)
    monkeypatch.setattr(
        sfa, "AttentionMaskBuilder", lambda device: SimpleNamespace(get_attention_mask=lambda *args: None)
    )
    monkeypatch.setattr(
        sfa, "get_cos_and_sin_mla", lambda *args, **kwargs: pytest.fail("NoPE must not build rotary tables")
    )

    def base_init(self, spec, names, cfg, device, metadata_cls, supports_dcp):
        self.kv_cache_spec, self.vllm_config, self.device = spec, cfg, device
        self.model_config, self.metadata_cls = cfg.model_config, metadata_cls

    with patch.object(MLACommonMetadataBuilder, "__init__", base_init):
        # AttentionGroup passes the selected kernel spec; config keeps the manager size.
        return builder_cls(SimpleNamespace(block_size=128), ["layer"], config, torch.device("cpu"))


def _common(block_size):
    split = block_size // 128
    pages = torch.tensor([[7, 2], [5, -1]], dtype=torch.int32)
    expanded = (pages.unsqueeze(-1) * split + torch.arange(split, dtype=torch.int32)).reshape(2, -1)
    expanded[1, split:] = -1
    return SimpleNamespace(
        pcp_context=None,
        pcp_partitioned=False,
        pcp_cache_group_idx=None,
        num_reqs=2,
        num_actual_tokens=3,
        num_input_tokens=4,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([block_size + 2, 1], dtype=torch.int32),
        _seq_lens_cpu=None,
        seq_lens_cpu=None,
        slot_mapping=torch.tensor([2 * block_size, 2 * block_size + 1, 5 * block_size, -1]),
        positions=torch.tensor([block_size, block_size + 1, 0, 0]),
        block_table_tensor=expanded,
        max_query_len=2,
        max_seq_len=block_size + 2,
        attn_state=sfa.AscendAttentionState.ChunkedPrefill,
        causal=True,
    )


@pytest.mark.parametrize("block_size", [128, 384, 640, 2304, 4352])
@pytest.mark.parametrize("a5", [False, True])
def test_shared_sfa_nope_metadata_pages_and_draft_buffers(monkeypatch, block_size, a5):
    builder = _builder(block_size, a5, monkeypatch)
    seen = []

    def plan(**kwargs):
        seen.append(kwargs["ori_topk_length"].clone())
        return torch.full((sparse_mla.SMLA_METADATA_SIZE,), len(seen), dtype=torch.int32)

    monkeypatch.setattr(sparse_mla, "sparse_flash_mla_metadata", plan)
    common = _common(block_size)
    # The split helper consumes a decode-first batch. Reorder request and
    # token metadata together; the original fixture is prefill-first.
    common.query_start_loc = torch.tensor([0, 1, 3], dtype=torch.int32)
    common.query_start_loc_cpu = common.query_start_loc.clone()
    common.seq_lens = common.seq_lens.flip(0)
    common.block_table_tensor = common.block_table_tensor.flip(0)
    token_order = torch.tensor([2, 0, 1, 3])
    common.slot_mapping = common.slot_mapping[token_order]
    common.positions = common.positions[token_order]
    first = builder.build(0, common)
    assert type(first) is sfa.AscendSFAMetadata
    assert first.cos is None and first.sin is None and first.seq_lens_cpu is None
    assert first.num_prefills == 1 and first.num_decode_tokens == 1
    torch.testing.assert_close(first.block_table, common.block_table_tensor)
    assert first.block_size == 128
    address = first.block_table.data_ptr()
    second = builder.build(0, common)
    assert second.block_table.data_ptr() == address
    draft = builder.build_for_drafting(common, 1)
    assert draft.block_table.data_ptr() != address
    if a5:
        assert not seen
        assert first.smla_metadata.numel() == 2048
        assert second.smla_topk_length.data_ptr() == first.smla_topk_length.data_ptr()
        assert second.smla_valid_mask.data_ptr() == first.smla_valid_mask.data_ptr()
        assert second.smla_metadata.data_ptr() == first.smla_metadata.data_ptr()
        assert draft.smla_metadata.data_ptr() != first.smla_metadata.data_ptr()
        assert draft.smla_topk_length.data_ptr() != first.smla_topk_length.data_ptr()
    else:
        assert first.smla_metadata is None and not seen
    page_multiplier = block_size // builder.kernel_block_size
    common.block_table_tensor[0, :page_multiplier] = 3 * page_multiplier + torch.arange(page_multiplier)
    builder.build(0, common)
    assert first.block_table[0, 0] == 3 * page_multiplier
    assert draft.block_table[0, 0] == 5 * page_multiplier
    if a5:
        common.num_actual_tokens = 1
        smaller = builder.build(0, common)
        assert smaller.smla_valid_mask.data_ptr() == first.smla_valid_mask.data_ptr()
        torch.testing.assert_close(smaller.smla_valid_mask[:, 0], torch.tensor([True, False, False, False]))
        torch.testing.assert_close(draft.smla_valid_mask[:, 0], torch.tensor([True, True, True, False]))


@pytest.mark.parametrize("pcp_size", [1, 8])
@pytest.mark.parametrize("a5", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_nope_metadata_preserves_all_pcp_request_chunks(monkeypatch, pcp_size, a5, graph):
    builder = _builder(128, a5, monkeypatch, speculative=graph)
    config = builder.vllm_config
    config.scheduler_config.max_num_seqs = 8
    config.scheduler_config.max_num_batched_tokens = 32
    config.parallel_config.prefill_context_parallel_size = pcp_size
    state = sparse_mla.SparseMLAMetadataState(
        SimpleNamespace(block_size=128), config, torch.device("cpu"), kernel_block_size=builder.kernel_block_size
    )
    address = state.block_table_buffer.data_ptr()
    rows = 17 if pcp_size > 1 else 9
    width = state.block_table_buffer.shape[1]
    for num_rows in ([10] if pcp_size > 1 else []) + [rows, 3, rows]:
        table = torch.arange(num_rows * width, dtype=torch.int32).reshape(num_rows, width)
        metadata = SimpleNamespace(
            block_table=table,
            positions=torch.zeros(num_rows, dtype=torch.int64),
            num_actual_tokens=num_rows - 1,
        )
        state.prepare(metadata)
        torch.testing.assert_close(metadata.block_table, table)
        assert metadata.block_table.data_ptr() == address


def test_a3_sparse_mla_preserves_storage_addresses(monkeypatch):
    block_size = 2304
    builder = _builder(block_size, False, monkeypatch)
    metadata = builder.build(0, _common(block_size))
    cache = torch.arange(8 * block_size * 8, dtype=torch.float32).reshape(8, block_size, 1, 8)
    query = torch.ones(3, 2, 8)
    indices = torch.tensor(
        [
            [[0, 127, 128, block_size - 1, block_size]],
            [[0, 128, block_size - 1, block_size, block_size + 1]],
            [[0, -1, -1, -1, -1]],
        ]
    )
    pages = torch.tensor([[7, 2], [5, -1]])

    def op(**kwargs):
        viewed = kwargs["key"]
        assert viewed is kwargs["value"]
        kernel_block_size = 128 if block_size > 1024 else block_size
        assert viewed.shape == (8 * (block_size // kernel_block_size), kernel_block_size, 1, 8)
        assert viewed.data_ptr() == cache.data_ptr()
        for token, request in enumerate([0, 0, 1]):
            positions = indices[token, 0]
            positions = positions[positions >= 0]
            kernel_pages = kwargs["block_table"][request, positions // kernel_block_size]
            storage_pages = pages[request, positions // block_size]
            actual = viewed[kernel_pages, positions % kernel_block_size]
            expected = cache[storage_pages, positions % block_size]
            torch.testing.assert_close(actual, expected)
        return (query,)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", op, raising=False)
    torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices.int(), metadata, 0.5), query)


def test_a5_sparse_mla_splits_oversized_storage_pages(monkeypatch):
    block_size = 4352
    monkeypatch.setattr(
        sparse_mla,
        "sparse_flash_mla_metadata",
        lambda **kwargs: torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
    )
    builder = _builder(block_size, True, monkeypatch)
    metadata = builder.build(0, _common(block_size))
    cache = torch.arange(8 * block_size * 8, dtype=torch.float32).reshape(8, block_size, 1, 8)
    query = torch.ones(3, 2, 8)
    indices = torch.tensor(
        [
            [[0, 127, 128, block_size - 1, block_size]],
            [[0, 128, block_size - 1, block_size, block_size + 1]],
            [[0, -1, -1, -1, -1]],
        ],
        dtype=torch.int32,
    )
    pages = torch.tensor([[7, 2], [5, -1]])

    def op(q, **kwargs):
        viewed = kwargs["ori_kv"]
        assert viewed.shape == (8 * (block_size // 128), 128, 1, 8)
        assert viewed.data_ptr() == cache.data_ptr()
        assert kwargs["ori_block_table"] is metadata.block_table
        for token, request in enumerate([0, 0, 1]):
            positions = indices[token, 0]
            positions = positions[positions >= 0]
            operator_pages = kwargs["ori_block_table"][request, positions // 128]
            storage_pages = pages[request, positions // block_size]
            actual = viewed[operator_pages, positions % 128]
            expected = cache[storage_pages, positions % block_size]
            torch.testing.assert_close(actual, expected)
        return (q,)

    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (op, None))
    assert metadata.block_size == 128
    torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices, metadata, 0.5), query)


def test_sparse_mla_rejects_incompatible_storage_page_size():
    cache = torch.empty(1, 384, 1, 8)
    with pytest.raises(ValueError, match="384 is not divisible by operator block size 256"):
        sparse_mla._view_cache_as_operator_pages(cache, 256)


def test_sparse_mla_rejects_noncontiguous_oversized_storage_pages():
    backing = torch.empty(2, 2304 * 8 + 1)
    cache = backing[:, : 2304 * 8].view(2, 2304, 1, 8)
    assert not cache.is_contiguous()
    with pytest.raises(ValueError, match="must support a zero-copy operator-page view"):
        sparse_mla._view_cache_as_operator_pages(cache, 128)


def test_rope_sfa_keeps_rotary_tables_and_kernel_pages(monkeypatch):
    builder = _builder(384, False, monkeypatch, rope_dim=64)
    common = _common(384)
    common.seq_lens_cpu = common.seq_lens.clone()
    cos, sin = torch.randn(4, 64), torch.randn(4, 64)
    with patch.object(sfa, "get_cos_and_sin_mla", return_value=(cos, sin)) as rotary:
        metadata = builder.build(0, common)
    rotary.assert_called_once()
    torch.testing.assert_close(rotary.call_args.args[0], common.positions)
    assert rotary.call_args.kwargs == {"use_cache": True, "use_rope": True}
    assert metadata.cos.data_ptr() == cos.data_ptr()
    assert metadata.sin.data_ptr() == sin.data_ptr()
    assert metadata.block_table.data_ptr() == common.block_table_tensor.data_ptr()
    assert not builder.nope_states and metadata.smla_metadata is None


@pytest.mark.parametrize("sfa_c8,li_c8", [(False, False), (True, False), (False, True), (True, True)])
def test_rope_sfa_preserves_cache_composition_and_device_dispatch(sfa_c8, li_c8):
    impl = object.__new__(sfa.AscendSFAImpl)
    impl.qk_rope_head_dim = 64
    impl.layer_name = "model.layers.0.self_attn"
    impl.has_indexer = True
    impl.enable_sparse_sfa_c8, impl.enable_sparse_li_c8 = sfa_c8, li_c8
    impl.enable_sparse_sfa_turboquant = False
    main = tuple(torch.empty(1) for _ in range(1 if sfa_c8 else 2))
    indexer = tuple(torch.empty(1) for _ in range(2 if li_c8 else 1))
    impl.indexer = SimpleNamespace(k_cache=SimpleNamespace(kv_cache=indexer), num_cache_tensors=len(indexer))
    composed = impl._compose_sfa_kv_cache(main)
    assert all(actual is expected for actual, expected in zip(composed, (*main, *indexer), strict=True))
    inputs = [object() for _ in range(6)]
    q, rope, indices, metadata, query_lens, seq_lens = inputs
    with patch.object(sfa.DeviceOperator, "execute_sparse_flash_attention_process") as dispatch:
        result = impl._execute_sparse_flash_attention_process(
            q, rope, composed, indices, metadata, query_lens, seq_lens
        )
    assert result is dispatch.return_value
    dispatch.assert_called_once_with(impl, q, rope, composed, indices, metadata, query_lens, seq_lens, block_table=None)


@pytest.mark.parametrize("a5", [False, True])
def test_nope_operator_returns_kernel_output_with_unwritten_graph_rows(monkeypatch, a5):
    query = torch.ones(3, 2, 128)
    cache = torch.zeros(2, 128, 1, 128)
    metadata = SimpleNamespace(
        smla_metadata=torch.empty(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32) if a5 else None,
        smla_topk_length=torch.tensor([[1], [1], [0]], dtype=torch.int32),
        smla_valid_mask=torch.tensor([[True], [True], [False]]),
        smla_sinks=torch.ones(2, dtype=torch.float32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([1, 1], dtype=torch.int32),
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        block_size=128,
        # Row 2 is graph padding. query_start_loc's terminator was extended to
        # cover it, so only num_actual_tokens tells it apart from a real row.
        num_actual_tokens=2,
        max_query_len=1,
        max_seq_len=1,
    )

    kernel_output = query * 2
    kernel_output[2] = float("nan")

    def op(*args, **kwargs):
        return (kernel_output,)

    if a5:
        _stub_metadata_op(monkeypatch)
        monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (op, None))
    else:
        monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", op, raising=False)
    output = sparse_mla.sparse_mla(query, cache, torch.tensor([[[0]], [[0]], [[-1]]], dtype=torch.int32), metadata, 0.5)
    # The helper returns the kernel buffer directly; padding rows are unspecified.
    assert output is kernel_output
    torch.testing.assert_close(output[:2], query[:2] * 2)


@pytest.mark.parametrize("plan_size", [1024, 2048])
def test_a5_smla_uses_original_cache_sorted_indices_and_stable_metadata(monkeypatch, plan_size):
    buffer = torch.empty(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32)
    # Persistent state buffers: every forward's fresh metadata object wraps
    # the same storage, as SparseMLAMetadataState hands out per build.
    persistent = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([8, 4], dtype=torch.int32),
        block_table=torch.tensor([[2], [1]], dtype=torch.int32),
        smla_topk_length=torch.full((2, 1), 3, dtype=torch.int32),
        smla_valid_mask=torch.ones(2, 1, dtype=torch.bool),
        smla_sinks=torch.ones(2, dtype=torch.float32),
    )

    def build(**kwargs):
        assert kwargs["cu_seqlens_q"] is metadata.query_start_loc
        assert isinstance(kwargs["max_seqlen_q"], int) and isinstance(kwargs["max_seqlen_ori_kv"], int)
        assert kwargs["has_ori_kv"] and not kwargs["has_cmp_kv"]
        # The sparse ori_kv scenario is mask mode 0; anything else makes the
        # kernel skip its softmax initialisation on ordinary decode steps.
        assert kwargs["ori_mask_mode"] == 0 and kwargs["cmp_mask_mode"] == 0
        assert kwargs["ori_win_left"] == -1 and kwargs["ori_win_right"] == -1
        assert kwargs["ori_topk_length"].data_ptr() == metadata.smla_topk_length.data_ptr()
        return torch.arange(plan_size, dtype=torch.int32) + metadata.max_seq_len

    query = torch.ones(2, 2, 128, dtype=torch.bfloat16)
    cache = torch.zeros(3, 8, 1, 128, dtype=torch.bfloat16)
    indices = torch.tensor([[[7, 6, -1, 0]], [[2, -1, 1, 0]]], dtype=torch.int32)

    def smla(q, **kwargs):
        assert kwargs["ori_kv"] is cache
        assert kwargs["cu_seqlens_q"] is metadata.query_start_loc
        assert kwargs["sinks"] is metadata.smla_sinks
        assert kwargs.get("cmp_kv") is None
        assert kwargs["metadata"].data_ptr() == buffer.data_ptr()
        torch.testing.assert_close(
            kwargs["metadata"], torch.arange(plan_size, dtype=torch.int32) + metadata.max_seq_len
        )
        assert kwargs["layout_kv"] == "PA_BBND" and kwargs["topk_value_mode"] == 1
        assert kwargs["ori_mask_mode"] == 0 and kwargs["cmp_mask_mode"] == 0
        assert kwargs["ori_win_left"] == -1 and kwargs["ori_win_right"] == -1
        torch.testing.assert_close(
            kwargs["ori_sparse_indices"], torch.tensor([[[0, 6, 7, -1]], [[0, 1, 2, -1]]], dtype=torch.int32)
        )
        torch.testing.assert_close(kwargs["ori_topk_length"], metadata.smla_topk_length)
        return q + 1, torch.empty(0)

    monkeypatch.setattr("vllm_ascend.attention.sparse_flash_mla._get_sparse_flash_mla_ops", lambda: (None, build))
    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (smla, None))
    for max_seq_len in (8, 12):
        # One iteration is one forward: a fresh metadata object over the same
        # persistent buffers, carrying this forward's scheduler scalars.
        metadata = SimpleNamespace(
            query_start_loc=persistent.query_start_loc,
            seq_lens=persistent.seq_lens,
            max_query_len=1,
            max_seq_len=max_seq_len,
            block_table=persistent.block_table,
            smla_metadata=buffer,
            smla_topk_length=persistent.smla_topk_length,
            smla_valid_mask=persistent.smla_valid_mask,
            block_size=8,
            smla_sinks=persistent.smla_sinks,
            num_actual_tokens=2,
        )
        torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices, metadata, 0.5), query + 1)
        assert metadata.smla_metadata is buffer


def test_a5_smla_rebuilds_plan_for_a_trimmed_query(monkeypatch):
    """Eager and piecewise steps hand the operator only the unpadded rows.

    The plan written during metadata construction still describes the padded
    batch, so the call has to regenerate it - and take the top-k lengths from
    the indices it is actually passing rather than from the earlier prediction.
    """
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 4], dtype=torch.int32),
        seq_lens=torch.tensor([8, 0], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=8,
        block_table=torch.tensor([[2], [0]], dtype=torch.int32),
        smla_metadata=torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
        # Predicted for the padded batch: four rows, three entries each.
        smla_topk_length=torch.full((4, 1), 3, dtype=torch.int32),
        smla_valid_mask=torch.tensor([[True], [False], [False], [False]]),
        smla_sinks=torch.ones(2, dtype=torch.float32),
        block_size=8,
        num_actual_tokens=1,
    )
    regenerated = torch.full((sparse_mla.SMLA_METADATA_SIZE,), 5, dtype=torch.int32)

    def plan(**kwargs):
        # Regenerated over the rows being passed, not the padded ones.
        torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor([0, 1, 1], dtype=torch.int32))
        torch.testing.assert_close(kwargs["ori_topk_length"], torch.tensor([[2]], dtype=torch.int32))
        assert kwargs["ori_mask_mode"] == 0
        return regenerated

    def smla(q, **kwargs):
        assert kwargs["metadata"] is metadata.smla_metadata
        torch.testing.assert_close(kwargs["metadata"], regenerated)
        torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor([0, 1, 1], dtype=torch.int32))
        # Two non-negative entries survive the sort; the prediction said three.
        torch.testing.assert_close(kwargs["ori_topk_length"], torch.tensor([[2]], dtype=torch.int32))
        return q + 1, torch.empty(0)

    monkeypatch.setattr(sparse_mla, "sparse_flash_mla_metadata", plan)
    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (smla, None))
    query = torch.ones(1, 2, 8, dtype=torch.bfloat16)
    cache = torch.zeros(3, 8, 1, 8, dtype=torch.bfloat16)
    indices = torch.tensor([[[5, -1, 1, -1]]], dtype=torch.int32)
    torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices, metadata, 0.5), query + 1)


def test_a5_smla_rebuilds_plan_for_the_draft_model(monkeypatch):
    """A replayed FULL draft graph passes the padded row count the plan was
    built for, so the shape check alone stays silent.

    The MTP draft replays one captured graph per step while the plan is built
    once per metadata build, so a plan left intact can describe another step's
    rows: its per-row top-k lengths then exceed what each row's index buffer
    holds and the operator reads the -1 padding as KV positions. Rebuild from
    the indices actually passed whenever the draft model is running.
    """
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([8, 0], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=8,
        block_table=torch.tensor([[2], [0]], dtype=torch.int32),
        smla_metadata=torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
        # Prediction for the padded batch: two rows, three entries each.
        smla_topk_length=torch.full((2, 1), 3, dtype=torch.int32),
        smla_valid_mask=torch.ones(2, 1, dtype=torch.bool),
        smla_sinks=torch.ones(2, dtype=torch.float32),
        block_size=8,
        num_actual_tokens=2,
    )
    regenerated = torch.full((sparse_mla.SMLA_METADATA_SIZE,), 5, dtype=torch.int32)

    def plan(**kwargs):
        # Row 1 is padding: its indices are all -1, so it claims no entries
        # even though the prediction said three.
        torch.testing.assert_close(kwargs["ori_topk_length"], torch.tensor([[2], [0]], dtype=torch.int32))
        torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor([0, 1, 2], dtype=torch.int32))
        return regenerated

    def smla(q, **kwargs):
        assert kwargs["metadata"] is metadata.smla_metadata
        torch.testing.assert_close(kwargs["metadata"], regenerated)
        return q + 1, torch.empty(0)

    monkeypatch.setattr(sparse_mla, "sparse_flash_mla_metadata", plan)
    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (smla, None))
    monkeypatch.setattr(sparse_mla, "get_forward_context", lambda: SimpleNamespace(is_draft_model=True))
    # query rows == topk_length rows: the shape check alone cannot detect the
    # stale plan.
    query = torch.ones(2, 2, 8, dtype=torch.bfloat16)
    cache = torch.zeros(3, 8, 1, 8, dtype=torch.bfloat16)
    indices = torch.tensor([[[5, 1, -1]], [[-1, -1, -1]]], dtype=torch.int32)
    torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices, metadata, 0.5), query + 1)


def test_a5_smla_plans_from_reused_indices_for_the_target(monkeypatch):
    # A FULL target call must not retain an equal-shaped, position-based plan:
    # the next forward rewrites the shared indices buffer and hands its fresh
    # metadata a new selection; the plan has to be derived from what is passed.
    # Persistent state buffers: every forward's fresh metadata object wraps
    # the same storage, as SparseMLAMetadataState hands out per build.
    persistent = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
        seq_lens=torch.tensor([4097, 4100], dtype=torch.int32),
        block_table=torch.zeros(2, 33, dtype=torch.int32),
        smla_metadata=torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
        smla_topk_length=torch.tensor([[2049], [2048], [2051]], dtype=torch.int32),
        smla_valid_mask=torch.tensor([[True], [True], [False]]),
        smla_sinks=torch.ones(2, dtype=torch.float32),
    )
    query = torch.ones(3, 2, 128, dtype=torch.bfloat16)
    indices = torch.full((3, 1, 2176), -1, dtype=torch.int32)
    indices[0, 0, :2048] = torch.arange(2048, dtype=torch.int32)
    indices[1, 0, :2051] = torch.arange(2051, dtype=torch.int32)
    indices[2] = 0  # Padding can contain stale non-negative indices.
    addresses = persistent.smla_metadata.data_ptr(), persistent.smla_topk_length.data_ptr()
    planned: list[torch.Tensor] = []

    def plan(**kwargs):
        assert kwargs["ori_topk"] == indices.shape[-1]
        assert kwargs["ori_topk_length"].data_ptr() == addresses[1]
        torch.testing.assert_close(kwargs["cu_seqlens_q"], metadata.query_start_loc)
        planned.append(kwargs["ori_topk_length"].clone())
        return torch.full_like(metadata.smla_metadata, len(planned))

    def attend(q, **kwargs):
        valid_counts = (kwargs["ori_sparse_indices"] >= 0).sum(dim=-1, dtype=torch.int32)
        valid_counts[-1] = 0
        torch.testing.assert_close(kwargs["ori_topk_length"], valid_counts)
        torch.testing.assert_close(kwargs["ori_topk_length"], planned[-1])
        assert (kwargs["metadata"] == len(planned)).all()
        assert kwargs["metadata"].data_ptr() == addresses[0]
        assert kwargs["ori_topk_length"].data_ptr() == addresses[1]
        return (q,)

    monkeypatch.setattr(sparse_mla, "sparse_flash_mla_metadata", plan)
    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (attend, None))
    monkeypatch.setattr(sparse_mla, "get_forward_context", lambda: pytest.fail("no forward context"))
    cache = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    for expected in ([[2048], [2051], [0]], [[2049], [2048], [0]]):
        # One iteration is one forward: a fresh metadata object over the same
        # persistent buffers. The second forward reuses the indices buffer
        # after the target step rewrote its selection.
        metadata = SimpleNamespace(
            query_start_loc=persistent.query_start_loc,
            seq_lens=persistent.seq_lens,
            max_query_len=1,
            max_seq_len=4100,
            block_table=persistent.block_table,
            smla_metadata=persistent.smla_metadata,
            smla_topk_length=persistent.smla_topk_length,
            smla_valid_mask=persistent.smla_valid_mask,
            block_size=128,
            smla_sinks=persistent.smla_sinks,
            num_actual_tokens=2,
        )
        torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices, metadata, 0.5), query)
        torch.testing.assert_close(planned[-1], torch.tensor(expected, dtype=torch.int32))
        indices[0, 0, 2048] = 4096
        indices[1, 0, 2048:] = -1


def test_a5_smla_builds_one_plan_per_forward_across_layers(monkeypatch):
    """Every sparse layer of one forward receives the same metadata object and
    the same selection, so the plan the first layer builds serves the rest.
    The next forward rewrites the shared indices buffer and gets a fresh
    metadata object, and the plan is derived from its own selection."""
    persistent = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([8, 4], dtype=torch.int32),
        block_table=torch.tensor([[2], [1]], dtype=torch.int32),
        smla_metadata=torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
        smla_topk_length=torch.zeros(2, 1, dtype=torch.int32),
        smla_valid_mask=torch.ones(2, 1, dtype=torch.bool),
        smla_sinks=torch.ones(2, dtype=torch.float32),
    )
    query = torch.ones(2, 2, 8, dtype=torch.bfloat16)
    cache = torch.zeros(2, 8, 1, 8, dtype=torch.bfloat16)
    indices = torch.tensor([[[5, 1, -1]], [[2, -1, 3]]], dtype=torch.int32)
    planned = []
    attended = []

    def plan(**kwargs):
        planned.append(kwargs["ori_topk_length"].clone())
        return torch.full_like(persistent.smla_metadata, len(planned))

    def attend(q, **kwargs):
        attended.append(kwargs)
        return (q,)

    monkeypatch.setattr(sparse_mla, "sparse_flash_mla_metadata", plan)
    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (attend, None))

    def build_metadata():
        return SimpleNamespace(
            query_start_loc=persistent.query_start_loc,
            seq_lens=persistent.seq_lens,
            max_query_len=1,
            max_seq_len=8,
            block_table=persistent.block_table,
            smla_metadata=persistent.smla_metadata,
            smla_topk_length=persistent.smla_topk_length,
            smla_valid_mask=persistent.smla_valid_mask,
            block_size=8,
            smla_sinks=persistent.smla_sinks,
            num_actual_tokens=2,
        )

    # One forward, two sparse layers: one shared metadata object, one plan.
    metadata = build_metadata()
    for _ in range(2):
        torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices, metadata, 0.5), query)
    assert len(planned) == 1
    for call in attended:
        assert (call["metadata"] == 1).all()
        assert call["ori_topk_length"].data_ptr() == persistent.smla_topk_length.data_ptr()
    torch.testing.assert_close(attended[0]["ori_topk_length"], torch.tensor([[2], [2]], dtype=torch.int32))

    # The next forward rewrites the shared indices buffer with a longer row-0
    # selection; its fresh metadata object must rebuild from the new content.
    indices[0, 0, 2] = 4
    metadata = build_metadata()
    torch.testing.assert_close(sparse_mla.sparse_mla(query, cache, indices, metadata, 0.5), query)
    assert len(planned) == 2
    torch.testing.assert_close(planned[-1], torch.tensor([[3], [2]], dtype=torch.int32))


def test_build_smla_metadata_rejects_a_plan_of_the_wrong_size(monkeypatch):
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=4,
        smla_topk_length=torch.ones(1, 1, dtype=torch.int32),
    )
    monkeypatch.setattr(sparse_mla, "sparse_flash_mla_metadata", lambda **_: torch.zeros(8, dtype=torch.int32))
    buffer = torch.empty(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32)
    with pytest.raises(ValueError, match="int32 values"):
        sparse_mla.build_smla_metadata(metadata, buffer, 2, 128, 7, metadata.query_start_loc, metadata.smla_topk_length)


def _sinks_owner(builder):
    """The SparseMLAMetadataState that owns the persistent sinks."""
    return builder.nope_states[None]


def _stub_metadata_op(monkeypatch):
    monkeypatch.setattr(
        sparse_mla,
        "sparse_flash_mla_metadata",
        lambda **kwargs: torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
    )


@pytest.mark.parametrize("block_size", [128, 2304])
def test_a5_smla_sinks_are_builder_owned_and_stable(monkeypatch, block_size):
    """The sinks tensor is allocated once by the builder state and reused
    verbatim by every metadata build, so ACL Graph replay always finds it at
    the address captured on the first run."""
    _stub_metadata_op(monkeypatch)
    builder = _builder(block_size, True, monkeypatch)

    first = builder.build(0, _common(block_size))
    second = builder.build(0, _common(block_size))
    state = _sinks_owner(builder)

    assert first.smla_sinks is state.sinks
    assert second.smla_sinks is state.sinks
    assert first.smla_sinks.data_ptr() == second.smla_sinks.data_ptr()
    assert first.smla_sinks.shape == (state.num_heads,)
    assert first.smla_sinks.dtype == torch.float32
    torch.testing.assert_close(
        first.smla_sinks,
        torch.full((state.num_heads,), sparse_mla.SMLA_DEFAULT_SINK_VALUE, dtype=torch.float32),
    )


def test_a5_smla_passes_persistent_sinks_to_operator(monkeypatch):
    """sparse_mla() forwards the builder-owned tensor itself, not a copy."""
    _stub_metadata_op(monkeypatch)
    builder = _builder(128, True, monkeypatch)
    metadata = builder.build(0, _common(128))
    state = _sinks_owner(builder)
    seen = {}

    def op(q, **kwargs):
        seen["sinks"] = kwargs["sinks"]
        return (q,)

    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (op, None))
    query = torch.ones(3, state.num_heads, 8)
    sparse_mla.sparse_mla(query, torch.zeros(8, 128, 1, 8), torch.zeros(3, 1, 4, dtype=torch.int32), metadata, 0.5)

    assert seen["sinks"] is metadata.smla_sinks
    assert seen["sinks"] is state.sinks


def test_a5_smla_sinks_outlive_the_operator_call(monkeypatch):
    """Regression for the 507011 kernel trap: a sinks tensor referenced only by
    the operator call's kwargs is freed as soon as the call returns, while the
    captured graph still holds its address."""
    _stub_metadata_op(monkeypatch)
    builder = _builder(128, True, monkeypatch)
    metadata = builder.build(0, _common(128))
    state = _sinks_owner(builder)
    monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (lambda q, **kwargs: (q,), None))
    query = torch.ones(3, state.num_heads, 8)
    sparse_mla.sparse_mla(query, torch.zeros(8, 128, 1, 8), torch.zeros(3, 1, 4, dtype=torch.int32), metadata, 0.5)

    ref = weakref.ref(metadata.smla_sinks)
    del metadata
    gc.collect()
    assert ref() is not None, "sinks must outlive the metadata that exposes it"
    assert ref() is state.sinks


def _smla_metadata_stub(sinks):
    return SimpleNamespace(
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        smla_metadata=torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
        smla_topk_length=torch.ones(1, 1, dtype=torch.int32),
        smla_sinks=sinks,
        block_size=8,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
    )


def test_sparse_mla_rejects_missing_sinks():
    with pytest.raises(RuntimeError, match="persistent sinks"):
        sparse_mla.sparse_mla(
            torch.ones(1, 2, 8),
            torch.zeros(1, 8, 1, 8),
            torch.zeros(1, 1, 2, dtype=torch.int32),
            _smla_metadata_stub(None),
            0.5,
        )


def test_nope_c8_output_returns_kernel_buffer_without_python_mask(monkeypatch):
    """NoPE c8 returns the operator output unmodified: the fork kernel defines its
    own padding rows (TND tail zero-init), so no Python masked_fill remains."""
    impl = object.__new__(sfa.AscendSFAImpl)
    impl.qk_rope_head_dim = 0
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    cache = torch.empty(8, 2, 1, 12, dtype=torch.int8)
    metadata = SimpleNamespace(block_size=2)
    with patch.object(sfa.DeviceOperator, "execute_sparse_flash_attention_process") as dispatch:
        result = impl._execute_sparse_flash_attention_process(
            torch.empty(4, 2, 8), None, (cache,), None, metadata, None, None
        )
    assert result is dispatch.return_value


def _fp4_plan_metadata(query_num_tokens=2, capacity=4):
    """Metadata for one FP4 request: ``capacity`` sizes the persistent buffers,
    ``query_num_tokens`` the rows that reach the kernel."""
    return SimpleNamespace(
        block_size=128,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        smla_sinks=torch.zeros(2, dtype=torch.float32),
        smla_metadata=torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
        smla_topk_length=torch.zeros(capacity, dtype=torch.int32),
        smla_valid_mask=torch.ones(capacity, dtype=torch.bool),
        query_start_loc=torch.tensor([0, query_num_tokens], dtype=torch.int32),
        max_query_len=query_num_tokens,
        max_seq_len=4,
    )


def _fp4_plan_namespace(plan=None):
    """Stand-in for the cann_ops_transformer namespace holding the FP4 ops."""
    return SimpleNamespace(mixed_quant_sparse_flash_mla_metadata=plan)


def test_sparse_mla_fp4_dispatches_quant_mode_4(monkeypatch):
    # The compute op runs mode 4, while the metadata plan uses mode 1.
    seen = {}

    def op(query, quant_mode, **kwargs):
        seen["query"], seen["quant_mode"], seen["kwargs"] = query, quant_mode, kwargs
        return (torch.zeros(query.shape[0], query.shape[1], 512, dtype=query.dtype),)

    monkeypatch.setattr(sparse_mla, "build_smla_metadata", lambda *args, **kwargs: args[1])
    monkeypatch.setattr(
        sparse_mla,
        "_cann_ops_transformer",
        lambda: SimpleNamespace(mixed_quant_sparse_flash_mla=op),
    )
    cache = torch.zeros(2, 128, 1, get_sfa_fp4_packed_head_dim(512), dtype=torch.uint8)
    indices = torch.tensor([[[7, 6, -1]], [[2, -1, -1]]], dtype=torch.int32)
    metadata = SimpleNamespace(
        block_size=128,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        smla_sinks=torch.zeros(2, dtype=torch.float32),
        smla_metadata=torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32),
        smla_topk_length=torch.zeros(2, 1, dtype=torch.int32),
        smla_valid_mask=torch.ones(2, 1, dtype=torch.bool),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=4,
        num_actual_tokens=2,
    )

    out = sparse_mla.sparse_mla(torch.ones(2, 2, 512), cache, indices, metadata, 0.5, fp4=True)

    assert seen["quant_mode"] == sparse_mla.FP4_MQSMLA_QUANT_MODE == 4
    assert out.shape == (2, 2, 512)
    kwargs = seen["kwargs"]
    assert kwargs["cmp_kv"] is cache
    # The slice shares the builder-owned storage, so graph replay sees the same buffer.
    assert kwargs["cmp_topk_length"].data_ptr() == metadata.smla_topk_length.data_ptr()
    assert kwargs["cmp_sparse_indices"].dtype is torch.int32
    assert kwargs["rope_head_dim"] == sparse_mla.FP4_MQSMLA_ROPE_HEAD_DIM
    assert kwargs["cmp_ratio"] == 1
    assert kwargs["layout_kv"] == "PA_BBND"
    assert kwargs["topk_value_mode"] == 1
    # CMP-only: the original-KV branch is never populated.
    assert "ori_kv" not in kwargs and "ori_sparse_indices" not in kwargs


def test_fp4_plan_pins_the_cmp_only_operator_arguments(monkeypatch):
    """``quant_mode`` is named and stays 1 here.

    The metadata op only derives tiling: mode 1 and mode 4 build the same
    buffer, so the plan is kept on the mode-1 form while the compute operator
    runs mode 4. CMP-only also means the ori branch is never populated.
    """
    seen = {}

    def plan(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32)

    monkeypatch.setattr(sparse_mla, "_cann_ops_transformer", lambda: _fp4_plan_namespace(plan=plan))
    metadata = _fp4_plan_metadata()
    topk_length = torch.zeros(2, dtype=torch.int32)

    sparse_mla.generate_fp4_cmp_plan(metadata, 2, 512, 7, metadata.query_start_loc, topk_length)

    assert seen["args"] == ()
    kwargs = seen["kwargs"]
    assert kwargs["num_heads_q"] == 2
    assert kwargs["num_heads_kv"] == 1
    assert kwargs["head_dim"] == 512
    assert kwargs["quant_mode"] == 1
    assert kwargs["has_ori_kv"] is False
    assert kwargs["has_cmp_kv"] is True
    assert kwargs["cmp_ratio"] == 1
    assert kwargs["cmp_topk"] == 7
    assert kwargs["layout_kv"] == "PA_BBND"
    assert (kwargs["ori_win_left"], kwargs["ori_win_right"]) == (-1, -1)
    # Both tensors must be the builder-owned objects, not copies of them.
    assert kwargs["seqused_cmp_kv"] is metadata.seq_lens
    assert kwargs["cmp_topk_length"] is topk_length
    # CMP-only: no original-KV branch, so no ori sizing keys are ever passed.
    assert "ori_topk_length" not in kwargs
    assert "ori_ratio" not in kwargs


def test_build_smla_metadata_routes_fp4_to_the_cmp_plan(monkeypatch):
    """The fp4 flag must select the CMP-only plan and keep the buffer address."""
    calls = []

    def fp4_plan(*args, **kwargs):
        calls.append("fp4")
        return torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32)

    def dense_plan(*args, **kwargs):
        calls.append("dense")
        return torch.zeros(sparse_mla.SMLA_METADATA_SIZE, dtype=torch.int32)

    monkeypatch.setattr(sparse_mla, "generate_fp4_cmp_plan", fp4_plan)
    monkeypatch.setattr(sparse_mla, "generate_smla_plan", dense_plan)
    metadata = _fp4_plan_metadata()
    buffer = torch.full((sparse_mla.SMLA_METADATA_SIZE,), -1, dtype=torch.int32)

    plan = sparse_mla.build_smla_metadata(
        metadata, buffer, 2, 512, 7, metadata.query_start_loc, torch.zeros(2, dtype=torch.int32), fp4=True
    )

    assert calls == ["fp4"]
    # The plan has to stay at the builder-owned address for ACL Graph replay.
    assert plan.data_ptr() == buffer.data_ptr()
    assert (plan == 0).all()

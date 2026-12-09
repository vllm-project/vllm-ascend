# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for V4.1 index selection and compressor scheduling."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.context_parallel import dsa_v41_cp
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl, DeepseekV41PreparedIndexer
from vllm_ascend.attention.dsa_v41_indexer_shard import IndexerRowPartition, v41_full_indexer_sharding
from vllm_ascend.models.deepseek_v41 import mixed_quant_attention as a5_indexer

TOKENS, TOPK = 4, 512


@pytest.mark.parametrize("otp_enabled,pcp_sharding", [(False, None), (False, False), (True, False), (False, True)])
@pytest.mark.parametrize("num_tokens", [0, 1, 7])
@pytest.mark.parametrize("provide_output", [False, True])
def test_profile_initializes_sharded_o_proj(monkeypatch, otp_enabled, pcp_sharding, num_tokens, provide_output):
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    hidden_states = torch.ones(num_tokens, 8, dtype=torch.bfloat16)
    output = torch.full_like(hidden_states, float("nan")) if provide_output else None
    calls = []

    def project_o_proj(inputs, projected):
        assert inputs.shape == (num_tokens, 4, 2)
        assert inputs.dtype == hidden_states.dtype
        assert inputs.device == hidden_states.device
        assert torch.count_nonzero(inputs) == 0
        assert projected.shape == hidden_states.shape
        calls.append(projected)
        projected.zero_()
        return projected

    projector = SimpleNamespace(_forward_o_proj=project_o_proj)
    if pcp_sharding is not None:
        projector.enable_pcp_o_proj_weight_sharding = pcp_sharding
    attn = SimpleNamespace(
        n_local_heads=4,
        head_dim=2,
        dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)),
    )
    monkeypatch.setattr(dsa_v41, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    monkeypatch.setattr(dsa_v41, "oproj_tp_enable", lambda: otp_enabled)
    monkeypatch.setattr(dsa_v41, "get_potential_max_tokens", lambda: num_tokens)

    result = impl.forward(attn, None, hidden_states, output)

    should_project = otp_enabled or bool(pcp_sharding)
    assert len(calls) == int(should_project)
    if should_project:
        assert calls[0].untyped_storage().data_ptr() == result.untyped_storage().data_ptr()
        assert calls[0].storage_offset() == result.storage_offset()
    if provide_output:
        assert result is output
    assert result.shape == hidden_states.shape
    assert result.dtype == hidden_states.dtype
    assert torch.equal(result, torch.zeros_like(hidden_states))


def test_v41_otp_profile_exercises_only_decode_capacity(monkeypatch):
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    capacity = 3
    seen = []

    def project(inputs, outputs):
        seen.append((inputs.shape, outputs.shape, torch.count_nonzero(inputs).item()))
        outputs.fill_(1)

    projector = SimpleNamespace(
        _oproj_send_buf=torch.empty((2, capacity, 1, 2)),
        _forward_o_proj=project,
        enable_pcp_o_proj_weight_sharding=False,
    )
    attn = SimpleNamespace(
        n_local_heads=2,
        head_dim=2,
        dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)),
    )
    monkeypatch.setattr(dsa_v41, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    monkeypatch.setattr(dsa_v41, "oproj_tp_enable", lambda: True)
    output = torch.full((5, 2), -1.0)

    assert impl.forward(attn, None, torch.empty(5, 2), output) is output
    assert seen == [((capacity, 2, 2), (capacity, 2), 0)]
    torch.testing.assert_close(output[:capacity], torch.ones_like(output[:capacity]))
    torch.testing.assert_close(output[capacity:], torch.zeros_like(output[capacity:]))


@pytest.mark.parametrize("in_graph", [False, True])
def test_cp_defer_scope_forwards_graph_mode_and_restores_both_builders(monkeypatch, in_graph):
    base = dsa_v41.AscendDSAV41MetadataBuilder
    cp = dsa_v41_cp._ReplicatedCacheMetadataBuilder.__new__(dsa_v41_cp._ReplicatedCacheMetadataBuilder)
    cp._global_builder = base.__new__(base)
    for builder in (cp, cp._global_builder):
        builder._device_metadata_enabled = False
        builder._device_metadata_in_graph = False
        builder._uses_a5_packed_cache = True
    monkeypatch.setattr(base, "prepare_source_rope", lambda self: None)
    with cp.defer_device_metadata(in_graph=in_graph):
        for builder in (cp, cp._global_builder):
            assert builder._device_metadata_enabled
            assert builder._device_metadata_in_graph == in_graph
    for builder in (cp, cp._global_builder):
        assert not builder._device_metadata_enabled
        assert not builder._device_metadata_in_graph


@pytest.mark.parametrize("in_graph", [False, True])
@pytest.mark.parametrize("stage", list(dsa_v41.DeviceMetadataStage))
def test_deferred_metadata_keeps_compressor_state_outside_graph(in_graph, stage):
    builder = dsa_v41.AscendDSAV41MetadataBuilder.__new__(dsa_v41.AscendDSAV41MetadataBuilder)
    builder._device_metadata_enabled = True
    builder._device_metadata_in_graph = in_graph
    builder._device_metadata_tasks = ()
    shared: dict[str, torch.Tensor] = {}
    calls = []
    buffer = torch.zeros(1)
    assert builder._publish_task(shared, "shared", buffer, stage, lambda: calls.append(stage)) is buffer
    assert builder._publish_task(shared, "shared", torch.ones(1), stage, lambda: pytest.fail("duplicate")) is buffer
    tasks = builder.take_device_metadata_tasks()
    inline = in_graph and stage == dsa_v41.DeviceMetadataStage.COMPRESSOR
    assert len(tasks) == (0 if inline else 1)
    assert calls == ([stage] if inline else [])
    for task in tasks:
        assert task.group_id == id(buffer)
        task.run()
    assert calls == [stage]
    assert builder.take_device_metadata_tasks() == ()


@pytest.mark.parametrize("in_graph", [False, True])
@pytest.mark.parametrize("num_actual_tokens", [0, 2])
def test_a5_qli_preserves_graph_mode_after_defer_scope(monkeypatch, in_graph, num_actual_tokens):
    builder_cls = dsa_v41.AscendDSAV41IndexerMetadataBuilder
    builder = builder_cls.__new__(builder_cls)
    builder._device_metadata_enabled = False
    builder._device_metadata_in_graph = False
    builder._device_metadata_tasks = ()
    builder._supports_device_ops = True
    builder._uses_a5_packed_cache = True
    builder.common_v41_batch_metadata = {}
    buffer = torch.full((8,), -1, dtype=torch.int32)
    builder._qli_metadata = buffer
    output = torch.ones_like(buffer)
    metadata_op = Mock(return_value=output)
    builder._device_backend = SimpleNamespace(quant_lightning_indexer_metadata=metadata_op)
    builder.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=512, index_n_heads=64, index_head_dim=128)
        )
    )
    monkeypatch.setattr(builder, "prepare_source_rope", lambda: None)
    req = dsa_v41.AscendDSAV41Metadata(
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        slot_mapping=torch.full((2,), -1, dtype=torch.int64),
        compress_ratio=2,
        storage_block_size=16,
        is_compressor_state=False,
        cache_kind="index_k",
        num_actual_tokens=num_actual_tokens,
        num_input_tokens=2,
        num_reqs=1,
        cache_seq_lens=torch.tensor([1], dtype=torch.int32),
    )
    with builder.defer_device_metadata(in_graph=in_graph):
        builder._build_qli_metadata(SimpleNamespace(query_start_loc=req.query_start_loc), req)
        tasks = builder.take_device_metadata_tasks()
        metadata_op.assert_not_called()

    # Match TargetDeviceMetadata: run collected tasks only after leaving the scope.
    assert not builder._device_metadata_in_graph
    assert not builder._device_metadata_enabled
    assert len(tasks) == 1
    assert tasks[0].stage == dsa_v41.DeviceMetadataStage.INDEXER
    assert tasks[0].group_id == id(builder._qli_metadata)
    assert req.qli_metadata is builder._qli_metadata
    tasks[0].run()
    if in_graph or num_actual_tokens:
        metadata_op.assert_called_once()
        torch.testing.assert_close(req.qli_metadata, output)
    else:
        metadata_op.assert_not_called()
        torch.testing.assert_close(req.qli_metadata, torch.zeros_like(output))
    assert builder._qli_metadata is buffer


def _impl(role):
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.role = role
    impl.index_k_source_prefix = "model.layers.2.attn"
    impl.topology = SimpleNamespace(candidate_topk_blocks=8, candidate_block_size=8)
    return impl


def test_fused_indexer_prologue_slices_query_and_scale_together():
    partition = IndexerRowPartition((2, 2), 1)
    metadata = SimpleNamespace(indexer=SimpleNamespace(cache=SimpleNamespace(indexer_partition=partition)))
    inputs = [torch.arange(4).view(4, 1) + offset for offset in (0, 10, 20, 30, 40)]
    query, scale, weights = (torch.empty(2, 1) for _ in range(3))

    def project_fused(*args):
        assert len(args) == len(inputs)
        for actual, full in zip(args, inputs):
            assert torch.equal(actual, full[partition.rows])
        return query, scale, weights

    indexer = SimpleNamespace(fused_prologue_qw=object(), project_fused=project_fused)
    attn = SimpleNamespace(indexer=indexer)
    impl = _impl(SimpleNamespace(has_long_context=True, is_index_source=True))
    hidden, quantized_qr, qr_scale, cos, sin = inputs
    prepared = impl._prepare_indexer_inputs(attn, hidden, (quantized_qr, qr_scale), cos, sin, metadata)
    assert prepared.query is prepared.quantized_query is query
    assert prepared.query_scale is scale
    assert prepared.weights is weights


def _attn(selected):
    shared = SimpleNamespace(
        topk_indices=torch.full((TOKENS, TOPK), 7, dtype=torch.int32),
        candidates=torch.full((TOKENS, 1, 8), 7, dtype=torch.int32),
        candidate_lengths=None,
        topk_lengths=None,
    )

    def select_projected(*args, indices_output, **kwargs):
        if selected.shape[1] != 0:
            indices_output.copy_(selected)
            return indices_output, None
        return selected, None

    indexer = SimpleNamespace(select_projected=select_projected)
    return SimpleNamespace(shared_state=shared, indexer=indexer), shared


@pytest.mark.parametrize("empty_cache", [True, False])
def test_index_selection_publishes_shared_output(monkeypatch, empty_cache):
    prefix = "model.layers.2.attn"
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={prefix: SimpleNamespace(kv_cache=None)}),
    )
    selected = torch.full((TOKENS, 0 if empty_cache else TOPK), 3, dtype=torch.int32)
    attn, shared = _attn(selected)
    impl = _impl(
        SimpleNamespace(
            has_long_context=True,
            is_index_source=True,
            is_candidate_source=False,
            uses_candidate_filter=False,
        )
    )

    out = impl._select_sparse_indices(
        attn,
        torch.arange(TOKENS),
        SimpleNamespace(
            swa=SimpleNamespace(num_actual_tokens=TOKENS),
            indexer=SimpleNamespace(cache=object()),
        ),
        prepared_indexer=DeepseekV41PreparedIndexer(
            query=torch.zeros(TOKENS, 1, 8),
            weights=torch.zeros(TOKENS, 1),
        ),
    )

    assert shared.topk_indices.shape == (TOKENS, TOPK)
    assert torch.all(shared.topk_indices == (-1 if empty_cache else 3))
    assert out is not None and out.shape == (TOKENS, TOPK)


@pytest.mark.parametrize("packed", [False, True])
def test_sharded_candidate_source_gathers_topk_and_keeps_only_local_candidates(monkeypatch, packed):
    prefix = "model.layers.20.attn"
    partition = IndexerRowPartition((2, 2), 1)
    local = SimpleNamespace(indexer_valid_rows=torch.tensor(1), compress_ratio=1)
    metadata = SimpleNamespace(
        swa=SimpleNamespace(num_actual_tokens=4),
        indexer=SimpleNamespace(cache=SimpleNamespace(indexer_partition=partition, local_indexer=local)),
    )
    shared = SimpleNamespace(
        topk_indices=torch.full((4, TOPK), -1, dtype=torch.int32),
        topk_lengths=torch.zeros((4, 1), dtype=torch.int32),
        candidates=torch.full((4, 1, 2), -1, dtype=torch.int32),
        candidate_lengths=torch.zeros((4, 1), dtype=torch.int32),
    )

    def select_projected(query, weights, positions, source_cache, metadata, **kwargs):
        assert query.shape[0] == 2
        assert positions.tolist() == [2, 3]
        assert metadata is local
        kwargs["indices_output"].fill_(7)
        if packed:
            kwargs["topk_lengths"].fill_(1)
        else:
            assert kwargs["topk_lengths"] is None
        kwargs["candidate_lengths"].fill_(2)
        return kwargs["indices_output"], torch.full((2, 1, 2), 5, dtype=torch.int32)

    def all_gather(payload, dim):
        assert dim == 0 and payload.shape == (2, TOPK + int(packed))
        return torch.cat((torch.ones_like(payload), payload))

    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={prefix: SimpleNamespace(kv_cache=[None])}),
    )
    monkeypatch.setattr(dsa_v41, "get_tp_group", lambda: SimpleNamespace(all_gather=all_gather))
    attn = SimpleNamespace(
        shared_state=shared,
        indexer=SimpleNamespace(select_projected=select_projected, packed_cache_ops=object() if packed else None),
    )
    impl = _impl(
        SimpleNamespace(
            has_long_context=True, is_index_source=True, is_candidate_source=True, uses_candidate_filter=False
        )
    )
    impl.index_k_source_prefix = prefix
    result = impl._select_sparse_indices(
        attn,
        torch.arange(4),
        metadata,
        prepared_indexer=DeepseekV41PreparedIndexer(query=torch.zeros(2, 1, 8), weights=torch.zeros(2, 1)),
    )

    assert result[:, 0].tolist() == [1, 1, 7, -1]
    assert shared.topk_lengths.flatten().tolist() == ([1, 1, 1, 0] if packed else [0, 0, 0, 0])
    assert shared.candidates[:, 0, 0].tolist() == [-1, -1, 5, -1]
    assert shared.candidate_lengths.flatten().tolist() == [0, 0, 2, 0]
    assert shared.candidate_partition is partition


def test_full_decode_indexer_updates_captured_metadata_storage(monkeypatch):
    builder = object.__new__(dsa_v41.AscendDSAV41IndexerMetadataBuilder)
    builder._supports_device_ops = True
    builder._seq_lens = torch.zeros(8, dtype=torch.int32)
    builder._indexer_shard_lengths = None
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=8, decode_context_parallel_size=1),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=TOPK)),
        lora_config=None,
    )
    monkeypatch.setattr(dsa_v41, "get_tp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=7))

    def build(seq_lens, actual_tokens):
        builder.common_v41_batch_metadata = {}
        metadata = dsa_v41.AscendDSAV41Metadata(
            block_table=torch.zeros((4, 1), dtype=torch.int32),
            query_start_loc=torch.tensor([0, 6, 12, 18, 24], dtype=torch.int32),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            slot_mapping=torch.empty(0),
            compress_ratio=2,
            storage_block_size=64,
            is_compressor_state=False,
            num_reqs=4,
            num_actual_tokens=actual_tokens,
            num_input_tokens=24,
            max_query_len=6,
        )
        with v41_full_indexer_sharding(True):
            builder._build_indexer_partition(metadata, full_graph=True)
        return metadata

    captured = build([6, 6, 6, 6], 24)
    replay = build([131, 259, 0, 0], 12)

    assert captured.indexer_partition == replay.indexer_partition
    for name in ("query_start_loc", "cache_seq_lens", "cmp_residual", "indexer_valid_rows"):
        assert getattr(captured.local_indexer, name).data_ptr() == getattr(replay.local_indexer, name).data_ptr()
    assert replay.local_indexer.query_start_loc.tolist() == [0, 0, 0, 0, 3]
    assert replay.local_indexer.cache_seq_lens.tolist() == [0, 0, 0, 0]
    assert replay.local_indexer.indexer_valid_rows.item() == 0


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("c2_group", [None, 0])
def test_compressor_input_ready_before_query_quantization(monkeypatch, ratio, c2_group):
    hidden_states = torch.zeros(TOKENS, 8, dtype=torch.bfloat16)
    latent = torch.zeros(TOKENS, 8, dtype=torch.bfloat16)
    positions = torch.arange(TOKENS)
    cos, sin = torch.ones(TOKENS, 4), torch.zeros(TOKENS, 4)
    calls = []
    original_float = torch.Tensor.float

    def cast(value, *args, **kwargs):
        result = original_float(value, *args, **kwargs)
        if value is hidden_states:
            calls.append("input_cast")
        return result

    def project_kv(value):
        calls.append("wkv")
        assert value.dtype == (torch.float32 if ratio == 2 else torch.bfloat16)
        return latent

    monkeypatch.setattr(torch.Tensor, "float", cast)
    monkeypatch.setattr(AscendDSAV41Impl, "_quantize_indexer_query", lambda *args: calls.append("query_quantization"))
    metadata_waits = []
    monkeypatch.setattr(dsa_v41, "wait_for_device_metadata", lambda *args: metadata_waits.append(args))
    monkeypatch.setattr(dsa_v41, "scatter_cache_sk", lambda *args: None)
    monkeypatch.setattr(AscendDSAV41Impl, "_apply_rotary", lambda *args, **kwargs: None)
    cache = SimpleNamespace(slot_mapping=positions)
    metadata = SimpleNamespace(
        indexer=SimpleNamespace(cache=cache),
        compressor=SimpleNamespace(
            cache=cache,
            state=SimpleNamespace(c2_metadata_group_id=c2_group, c2_source_cos=cos, c2_source_sin=sin),
        ),
    )

    class Compressor:
        def __call__(self, value):
            return project_kv(value)

        wkv = staticmethod(project_kv)
        wgate = staticmethod(lambda value: torch.zeros_like(value[:, :8]))
        pool_projected = staticmethod(lambda *args, **kwargs: latent)

    attn = SimpleNamespace(
        compressor=Compressor(),
        indexer=SimpleNamespace(update_keys=lambda *args: None),
        long_kv_cache=SimpleNamespace(kv_cache=None),
        head_dim=8,
        nope_head_dim=4,
    )
    impl = _impl(SimpleNamespace(compress_ratio=ratio))
    impl._compress_and_write_caches(attn, hidden_states, cos, sin, metadata, metadata, prepared_indexer=object())

    assert calls.count("query_quantization") == calls.count("wkv") == 1
    assert calls.index("query_quantization") < calls.index("wkv")
    if ratio == 2:
        assert calls.index("input_cast") < calls.index("query_quantization")
    assert metadata_waits == (
        [(dsa_v41.DeviceMetadataStage.COMPRESSOR, c2_group)] if ratio == 2 and c2_group is not None else []
    )


@pytest.mark.parametrize("num_tokens", [0, 3, 4])
@pytest.mark.parametrize("padding", [0, 2])
@pytest.mark.parametrize("packed", [False, True])
def test_compressed_cache_writes_align_rope_and_slots_to_latent(monkeypatch, num_tokens, padding, packed):
    input_tokens = num_tokens + padding
    latent = torch.zeros(num_tokens, 8, dtype=torch.bfloat16)
    cos = torch.arange(input_tokens * 4).reshape(input_tokens, 1, 1, 4).float()
    sin = -cos
    rows = torch.arange(input_tokens, dtype=torch.int32)
    slots = rows if packed else torch.stack((rows // 128, rows % 128), dim=-1)
    cache = SimpleNamespace(slot_mapping=slots, flat_slot_mapping=rows)
    metadata = SimpleNamespace(indexer=SimpleNamespace(cache=cache), compressor=SimpleNamespace(cache=cache))
    calls = []

    def check_rope(stage, value, actual_cos, actual_sin):
        calls.append(stage)
        assert value.shape[0] == actual_cos.shape[0] == actual_sin.shape[0] == num_tokens
        torch.testing.assert_close(actual_cos, cos[:num_tokens])
        torch.testing.assert_close(actual_sin, sin[:num_tokens])

    def index_keys(value, actual_slots, actual_cos, actual_sin):
        check_rope("index", value, actual_cos, actual_sin)
        torch.testing.assert_close(actual_slots, slots[:num_tokens])

    def store(cache, actual_slots, value, **kwargs):
        calls.append("store")
        assert value.shape[0] == actual_slots.shape[0] == num_tokens
        torch.testing.assert_close(actual_slots, (rows if packed else slots)[:num_tokens])

    attn = SimpleNamespace(
        indexer=SimpleNamespace(update_keys=index_keys),
        long_kv_cache=SimpleNamespace(kv_cache=object()),
        head_dim=8,
        packed_cache_ops=SimpleNamespace(write_attention_cache=store) if packed else None,
    )
    monkeypatch.setattr(dsa_v41, "scatter_cache_sk", store)
    monkeypatch.setattr(
        AscendDSAV41Impl,
        "_apply_rotary",
        lambda attn, value, actual_cos, actual_sin: check_rope("rotary", value, actual_cos, actual_sin),
    )
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl._write_compressed_caches(attn, latent, cos, sin, metadata)
    assert calls == ["index", "rotary", "store"]


def test_a5_indexer_uses_prequantized_query(monkeypatch):
    monkeypatch.setattr(a5_indexer, "wait_for_device_metadata", lambda *args: None)
    monkeypatch.setattr(
        a5_indexer,
        "quantize_mxfp4_indexer",
        lambda query: pytest.fail("query must not be quantized twice"),
    )
    query = torch.zeros(2, 1, 128)
    quantized = torch.zeros(2, 1, 64, dtype=torch.uint8)
    scale = torch.zeros(2, 1, 4, dtype=torch.uint8)
    source_metadata = SimpleNamespace(
        qli_metadata=torch.zeros(1),
        query_start_loc=torch.zeros(1),
        cache_seq_lens=torch.zeros(1),
        cmp_residual=None,
        block_table=torch.zeros(1),
    )
    result = a5_indexer._common(
        query,
        torch.ones(2, 1),
        (torch.zeros(1), torch.zeros(2, 1, 4)),
        source_metadata,
        1,
        quantized,
        scale,
    )
    assert result[0] is quantized
    assert result[1].shape == (2, 1, 2, 2)


@pytest.mark.parametrize("variant", [None, False])
def test_full_indexer_requires_explicit_sharding_selection(variant):
    builder = object.__new__(dsa_v41.AscendDSAV41IndexerMetadataBuilder)
    builder._supports_device_ops = True
    metadata = SimpleNamespace(indexer_partition=None, local_indexer=None)
    # No parallel config or tensors may be consulted before the FULL guard.
    with v41_full_indexer_sharding(variant):
        builder._build_indexer_partition(metadata, full_graph=True)
    assert metadata.indexer_partition is None
    assert metadata.local_indexer is None


@pytest.mark.parametrize(("packed", "uses_candidate_filter"), [(True, False), (False, False), (False, True)])
def test_indexer_uses_topk_and_candidate_lengths_by_backend(monkeypatch, packed, uses_candidate_filter):
    from vllm_ascend.models.deepseek_v41 import indexer as indexer_module

    indices = torch.full((2, TOPK), -1, dtype=torch.int32)
    topk_lengths = torch.zeros((2, 1), dtype=torch.int32)
    candidate_lengths = torch.ones_like(topk_lengths)
    native_lengths = torch.full_like(candidate_lengths, 2)
    candidates = torch.full((2, 1, 2), -1, dtype=torch.int32)
    packed_op = Mock(return_value=(indices, candidates))
    indexer = SimpleNamespace(
        index_topk=TOPK,
        compress_ratio=1,
        packed_cache_ops=SimpleNamespace(run_a5_indexer=packed_op) if packed else None,
    )
    native_op = Mock(return_value=(indices.unsqueeze(1), None, candidates, native_lengths))
    native_metadata = Mock(return_value=object())
    prepare = Mock(return_value=indices)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v3", native_op, raising=False)
    monkeypatch.setattr(
        torch.ops._C_ascend, "npu_quant_sparse_lightning_indexer_metadata", native_metadata, raising=False
    )
    monkeypatch.setattr(indexer_module, "prepare_indexer_indices", prepare)
    monkeypatch.setattr(indexer_module, "wait_for_device_metadata", lambda *args: None)
    metadata = SimpleNamespace(
        max_cache_seq_len=8192,
        query_start_loc=torch.tensor([0, 2]),
        cache_seq_lens=torch.tensor([8192]),
        cmp_residual=None,
        max_query_len=2,
        qli_metadata=object(),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    query = torch.zeros((2, 1, 8))
    result = indexer_module.DeepseekV41Indexer.select_projected(
        indexer,
        query,
        torch.zeros((2, 1)),
        torch.arange(2),
        (torch.zeros((1, 1, 8)), torch.ones((1, 1))),
        metadata,
        is_candidate_source=not uses_candidate_filter,
        uses_candidate_filter=uses_candidate_filter,
        candidate_topk_blocks=2,
        candidate_block_size=8,
        candidates=candidates,
        candidate_lengths=candidate_lengths,
        topk_lengths=topk_lengths,
        indices_output=indices,
        quantized_query=query,
        query_scale=torch.ones((2, 1)),
    )
    assert result[0] is indices
    if packed:
        assert packed_op.call_args.kwargs["topk_lengths"] is topk_lengths
        assert packed_op.call_args.kwargs["candidate_lengths"] is candidate_lengths
        prepare.assert_not_called()
        native_op.assert_not_called()
    else:
        assert prepare.call_args.kwargs["lengths_output"] is None
        native_op.assert_called_once()
        packed_op.assert_not_called()
        if uses_candidate_filter:
            assert native_metadata.call_args.kwargs["candidate_block_length"] is candidate_lengths
            assert native_op.call_args.kwargs["candidate_block_length"] is candidate_lengths
        else:
            native_metadata.assert_not_called()
            torch.testing.assert_close(candidate_lengths, native_lengths)

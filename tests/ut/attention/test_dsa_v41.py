# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for V4.1 index selection and compressor scheduling."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.context_parallel import dsa_v41_cp
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl, DeepseekV41PreparedIndexer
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


def test_should_use_aux_stream_overlap_gates_small_eager_and_keeps_capture(monkeypatch):
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.multistream_dsv4_dsa_overlap = True

    monkeypatch.setattr(dsa_v41, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(capturing=False, additional_kwargs={"capturing": False}),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)

    assert not impl._should_use_aux_stream_overlap(0)
    assert not impl._should_use_aux_stream_overlap(1)
    assert not impl._should_use_aux_stream_overlap(512)
    assert impl._should_use_aux_stream_overlap(513)

    # Disabled config always turns off overlap even above threshold.
    impl.multistream_dsv4_dsa_overlap = False
    assert not impl._should_use_aux_stream_overlap(1024)
    impl.multistream_dsv4_dsa_overlap = True

    # Piecewise capture (forward_context.capturing=True) enables small-batch overlap.
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(capturing=True, additional_kwargs={"capturing": False}),
    )
    assert impl._should_use_aux_stream_overlap(8)

    # V2 full-graph capture (_EXTRA_CTX.capturing via additional_kwargs) enables small-batch overlap.
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(capturing=False, additional_kwargs={"capturing": True}),
    )
    assert impl._should_use_aux_stream_overlap(8)

    # Active NPU stream capture enables small-batch overlap even when forward_context flags are False.
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(capturing=False, additional_kwargs={"capturing": False}),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), raising=False)
    assert impl._should_use_aux_stream_overlap(8)

    # CPU UT safety: mocked torch.npu (MagicMock), missing torch.npu, or raising query returns False.
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    assert not impl._should_use_aux_stream_overlap(8)

    monkeypatch.setattr(torch, "npu", None, raising=False)
    assert not impl._should_use_aux_stream_overlap(8)

    def _boom():
        raise RuntimeError("no npu")

    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=_boom), raising=False)
    assert not impl._should_use_aux_stream_overlap(8)


def test_small_eager_indexer_prepare_and_quantize_stay_on_main_stream(monkeypatch):
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.multistream_dsv4_dsa_overlap = True
    impl.role = SimpleNamespace(has_long_context=True, is_index_source=True)

    monkeypatch.setattr(dsa_v41, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setattr(
        dsa_v41,
        "dsv4_dsa_overlap_stream",
        lambda: pytest.fail("aux stream must not be acquired for small eager batches"),
    )

    events = []
    query = torch.ones(4, 2, 8)
    weights = torch.ones(4, 2)
    q_quant = torch.ones(4, 2, 8, dtype=torch.int8)
    q_scale = torch.ones(4, 2, 1)

    def _project_query(qr):
        events.append("query")
        return query

    def _project_weights(hs):
        events.append("weights")
        return weights

    def _apply_rope(q, cos, sin):
        events.append("rope")

    def _quantize_query(q):
        events.append("quant")
        return q_quant, q_scale

    indexer = SimpleNamespace(
        project_query=_project_query,
        project_weights=_project_weights,
        apply_query_rope=_apply_rope,
        quantize_query=_quantize_query,
    )
    attn = SimpleNamespace(indexer=indexer)
    prepared = impl._prepare_indexer_inputs(
        attn, torch.ones(4, 8), torch.ones(4, 8), torch.ones(4, 8), torch.ones(4, 8)
    )
    assert prepared is not None
    assert prepared.query is query
    assert prepared.weights is weights

    meta = SimpleNamespace(indexer=SimpleNamespace(cache=SimpleNamespace(max_cache_seq_len=16)))
    impl._quantize_indexer_query(attn, prepared, meta)
    assert prepared.quantized_query is q_quant
    assert prepared.query_scale is q_scale
    assert prepared.quantize_done is None
    assert events == ["query", "weights", "rope", "quant"]

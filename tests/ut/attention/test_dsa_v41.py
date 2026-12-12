# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for V4.1 index selection and compressor scheduling."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import utils as ascend_utils
from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.context_parallel import dsa_v41_cp
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl, DeepseekV41PreparedIndexer
from vllm_ascend.models.deepseek_v41 import indexer as v41_indexer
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


def _deepselect_model_config(max_model_len=16384, **overrides):
    text = dict(
        compress_ratios=(1, 1, 2),
        num_hidden_layers=3,
        index_source_layer_ids=(0, 1, 2),
        candidate_source_layer_id=0,
        index_n_heads=32,
        candidate_block_size=8,
        candidate_topk_blocks=2048,
        index_topk=512,
    )
    return SimpleNamespace(
        max_model_len=max_model_len,
        hf_text_config=SimpleNamespace(**(text | overrides)),
    )


@pytest.mark.parametrize(
    "deep_select,expected",
    [
        (None, False),
        (SimpleNamespace(topk=Mock()), False),
        (SimpleNamespace(topk=Mock(), get_stride_requirement=Mock(return_value=(1024, 32))), True),
    ],
)
def test_deepselect_backend_requires_external_wheel(monkeypatch, deep_select, expected):
    monkeypatch.setattr(ascend_utils, "_has_deepgemm_mqa", lambda: True)
    monkeypatch.setitem(sys.modules, "deep_select", deep_select)
    config = SimpleNamespace(
        model_config=_deepselect_model_config(),
        cache_config=SimpleNamespace(block_size=128),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend="deep_select"),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )
    ascend_utils._supports_deepselect_outputs.cache_clear()
    try:
        assert ascend_utils.use_deepselect_indexer(config) is expected
    finally:
        ascend_utils._supports_deepselect_outputs.cache_clear()


@pytest.mark.parametrize("topk,blocks,expected", [(512, 0, True), (512, 1028, False), (513, 2048, False)])
def test_deepselect_output_alignment(monkeypatch, topk, blocks, expected):
    wheel = SimpleNamespace(topk=Mock(), get_stride_requirement=lambda: (1024, 32))
    monkeypatch.setitem(sys.modules, "deep_select", wheel)
    assert ascend_utils._supports_deepselect_outputs.__wrapped__(topk, blocks) is expected


@pytest.mark.parametrize(
    "ratios,sources,heads,blocks,page_tokens,expected",
    [
        ((1, 1, 2), (0, 1, 2), 32, 2048, 128, True),
        ((1, 1, 2), (0, 1, 2), 36, 2048, 128, False),
        ((1, 1), (0, 1), 32, 2064, 128, False),
        ((1, 1), (0, 1), 32, 4096, 128, False),
        ((1, 1), (0,), 64, 4096, 64, True),  # Only the producer selects indices.
        ((1, 1), (0, 1), 32, 2048, 64, True),
        ((1, 1), (0, 1), 32, 2040, 64, True),
        ((1, 1), (0, 1), 32, 2040, 128, False),
        ((2,), (0,), 64, 2048, 256, True),
        ((2,), (0,), 68, 2048, 256, False),
        ((2,), (0,), 34, 2048, 256, False),
        ((1, 1, 2), (0, 1, 2), 32, 2048, 64, False),  # C2 would have 32 rows/page.
    ],
)
def test_mqa_backend_operator_limits(monkeypatch, ratios, sources, heads, blocks, page_tokens, expected):
    monkeypatch.setattr(ascend_utils, "_has_deepgemm_mqa", lambda: True)
    monkeypatch.setattr(ascend_utils, "_supports_deepselect_outputs", lambda topk, blocks: True)
    config = SimpleNamespace(
        model_config=_deepselect_model_config(
            65536,
            compress_ratios=ratios,
            num_hidden_layers=len(ratios),
            index_source_layer_ids=sources,
            index_n_heads=heads,
            candidate_topk_blocks=blocks,
        ),
        cache_config=SimpleNamespace(block_size=page_tokens),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend="deep_select"),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )
    assert ascend_utils.use_deepselect_indexer(config) is expected


@pytest.mark.parametrize("rows", [64, 128])
def test_mqa_page_view_uses_cache_geometry(rows):
    # Two padded physical pages laid out as [K bytes | E8M0 scales | padding].
    stride = rows * 68 + 16
    raw = torch.empty(2, stride, dtype=torch.uint8)
    key = raw[:, : rows * 64].view(2, rows, 1, 64)
    scales = raw[:, rows * 64 : rows * 68].view(2, rows, 1, 2, 2)
    view = v41_indexer.page_view((key, scales), rows)
    assert view.shape == (2, rows, 1, 68)
    assert view.stride() == (stride, 68, 68, 1)
    assert view[1].data_ptr() == raw[1].data_ptr()
    with pytest.raises(ValueError, match="physical rows"):
        v41_indexer.page_view((key, scales), 128 if rows == 64 else 64)


@pytest.mark.parametrize("heads,dense,expected", [(32, False, True), (36, False, False), (64, True, True)])
def test_mqa_paged_inputs_use_kernel_head_limit(heads, dense, expected):
    positions = torch.zeros(1, dtype=torch.int32)
    metadata = SimpleNamespace(
        num_reqs=1, block_table=positions.view(1, 1), query_start_loc=torch.tensor([0, 1]), cache_seq_lens=positions
    )
    assert (
        v41_indexer.supports_paged_inputs(
            torch.empty(1, heads, 64, dtype=torch.uint8),
            torch.empty(1, heads, 4, dtype=torch.uint8),
            torch.empty(1, heads),
            positions,
            positions,
            metadata,
            dense=dense,
        )
        is expected
    )


@pytest.mark.parametrize(
    "overrides,expected_qli",
    [
        ({}, False),
        ({"use_deepselect": False}, True),
        ({"in_graph": False}, True),
        ({"full_graph": False}, True),
        ({"num_prefills": 1}, True),
        ({"num_actual_reqs": 0}, True),
        ({"max_model_len": 8192}, True),
        ({"max_model_len": 16383}, True),
        ({"num_input_tokens": 0}, True),
        ({"pipeline_parallel_size": 2}, True),
        ({"prefill_context_parallel_size": 2}, True),
        ({"decode_context_parallel_size": 2}, True),
        ({"prefill_context_parallel_size": 2, "decode_context_parallel_size": 2}, True),
    ],
)
def test_qli_metadata_is_only_skipped_for_deepselect_decode_graph(monkeypatch, overrides, expected_qli):
    builder_cls = dsa_v41.AscendDSAV41IndexerMetadataBuilder
    builder = builder_cls.__new__(builder_cls)
    builder._device_metadata_in_graph = overrides.get("in_graph", True)
    backend = "deep_select" if overrides.get("use_deepselect", True) else "auto"
    builder.vllm_config = SimpleNamespace(
        model_config=_deepselect_model_config(overrides.get("max_model_len", 16384)),
        cache_config=SimpleNamespace(block_size=128),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend=backend),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=overrides.get("pipeline_parallel_size", 1),
            prefill_context_parallel_size=overrides.get("prefill_context_parallel_size", 1),
            decode_context_parallel_size=overrides.get("decode_context_parallel_size", 1),
        ),
    )
    monkeypatch.setattr(ascend_utils, "_has_deepgemm_mqa", lambda: True)
    monkeypatch.setattr(ascend_utils, "_supports_deepselect_outputs", lambda topk, blocks: True)
    assert ascend_utils.use_deepselect_indexer(builder.vllm_config) == (
        backend == "deep_select"
        and builder.vllm_config.parallel_config.pipeline_parallel_size == 1
        and builder.vllm_config.parallel_config.prefill_context_parallel_size == 1
        and builder.vllm_config.parallel_config.decode_context_parallel_size == 1
        and builder.vllm_config.model_config.max_model_len >= 16384
    )
    builder._prepare_query_inputs = Mock()
    builder._build_qli_metadata = Mock()
    common = SimpleNamespace()
    req = SimpleNamespace(
        num_prefills=overrides.get("num_prefills", 0),
        num_actual_reqs=overrides.get("num_actual_reqs", 8),
        num_input_tokens=overrides.get("num_input_tokens", 32),
    )
    full_graph_mode = overrides.get("full_graph", True)

    builder._build_indexer_query(common, req, full_graph_mode=full_graph_mode)

    builder._prepare_query_inputs.assert_called_once_with(common, req, full_graph_mode=full_graph_mode)
    if expected_qli:
        builder._build_qli_metadata.assert_called_once_with(common, req, full_graph_mode=full_graph_mode)
    else:
        builder._build_qli_metadata.assert_not_called()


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
    impl.use_deepselect_indexer = False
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


@pytest.mark.parametrize(("empty_cache", "use_deepselect"), [(True, False), (False, False), (True, True)])
def test_index_selection_publishes_shared_output(monkeypatch, empty_cache, use_deepselect):
    prefix = "model.layers.2.attn"
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={prefix: SimpleNamespace(kv_cache=None)},
            cudagraph_runtime_mode=dsa_v41.CUDAGraphMode.NONE,
        ),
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

    impl.use_deepselect_indexer = use_deepselect
    query = torch.zeros(TOKENS, 1, 8, dtype=torch.uint8 if use_deepselect else torch.bfloat16)
    out = impl._select_sparse_indices(
        attn,
        torch.arange(TOKENS),
        SimpleNamespace(
            swa=SimpleNamespace(num_actual_tokens=TOKENS, num_actual_reqs=1, num_decodes=1, num_prefills=0),
            indexer=SimpleNamespace(cache=SimpleNamespace(num_reqs=1, max_cache_seq_len=0 if empty_cache else TOKENS)),
        ),
        prepared_indexer=DeepseekV41PreparedIndexer(
            query=query,
            quantized_query=query if use_deepselect else None,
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


@pytest.mark.parametrize(
    ("full_graph", "actual_reqs", "prefills", "decodes", "expected"),
    [
        (False, 2, 0, 2, True),
        (False, 2, 0, 1, False),
        (False, 2, 1, 1, False),
        (False, 0, 0, 4, False),
        (True, 2, 0, 0, True),
        (True, 2, 1, 1, False),
        (True, 0, 0, 4, False),
    ],
)
def test_mqa_decode_batch_ignores_graph_padding(monkeypatch, full_graph, actual_reqs, prefills, decodes, expected):
    mode = dsa_v41.CUDAGraphMode.FULL if full_graph else dsa_v41.CUDAGraphMode.NONE
    monkeypatch.setattr(dsa_v41, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=mode))
    swa = SimpleNamespace(num_actual_reqs=actual_reqs, num_prefills=prefills, num_decodes=decodes, num_reqs=4)
    assert dsa_v41.AscendDSAV41Impl._mqa_decode_batch(swa) is expected


class _EventTraceStream:
    def __init__(self, name: str, trace: list[tuple]):
        self.name = name
        self._trace = trace
        self._counter = 0

    def record_event(self):
        self._counter += 1
        evt = f"{self.name}:evt{self._counter}"
        self._trace.append((self.name, "record_event", evt))
        return evt

    def wait_event(self, evt):
        self._trace.append((self.name, "wait_event", evt))


def _install_fake_streams(monkeypatch, trace: list[tuple]):
    main_stream = _EventTraceStream("main", trace)
    aux_stream = _EventTraceStream("aux", trace)
    current = {"stream": main_stream}

    class _StreamSwitch:
        def __init__(self, target, enabled=True):
            self._target = target
            self._enabled = enabled
            self._prev: _EventTraceStream = main_stream

        def __enter__(self):
            self._prev = current["stream"]
            if self._enabled:
                current["stream"] = self._target
                trace.append((self._target.name, "enter_stream"))
            return self

        def __exit__(self, exc_type, exc, tb):
            if self._enabled:
                trace.append((self._target.name, "exit_stream"))
                current["stream"] = self._prev
            return False

    fake_npu = SimpleNamespace(
        current_stream=lambda: current["stream"],
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(dsa_v41, "dsv4_dsa_overlap_stream", lambda: aux_stream)
    monkeypatch.setattr(dsa_v41, "npu_stream_switch", _StreamSwitch)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, stream: trace.append((stream.name, "record_stream")),
    )
    return main_stream, aux_stream, current


def _make_indexer_for_stream_test(trace: list[tuple], current: dict, *, packed_cache_ops=None):
    class _Indexer:
        weights_scale = 0.25

        def __init__(self):
            self.packed_cache_ops = packed_cache_ops

        def supports_fused_quant_and_weights(self, query, hidden_states):
            return self.packed_cache_ops is None

        def project_query(self, qr):
            trace.append((current["stream"].name, "project_query"))
            return torch.ones((TOKENS, 32, 128), dtype=torch.bfloat16)

        def project_raw_weights(self, hidden_states):
            trace.append((current["stream"].name, "project_raw_weights"))
            return torch.full((TOKENS, 32), 4.0, dtype=torch.bfloat16)

        def project_weights(self, hidden_states):
            trace.append((current["stream"].name, "project_weights"))
            return torch.ones((TOKENS, 32), dtype=torch.float32)

        def apply_query_rope(self, query, cos, sin):
            trace.append((current["stream"].name, "apply_query_rope"))

        def quantize_query(self, query):
            trace.append((current["stream"].name, "quantize_query"))
            return torch.zeros_like(query, dtype=torch.int8), torch.ones(query.shape[:-1], dtype=torch.float16)

    return _Indexer()


@pytest.mark.parametrize("is_kv_source", [True, False])
def test_eligible_a2_a3_indexer_fused_event_order_by_stream_role(monkeypatch, is_kv_source):
    trace: list[tuple] = []
    _, _, current = _install_fake_streams(monkeypatch, trace)
    monkeypatch.setattr(dsa_v41, "HAS_TRITON", True)

    def _fake_fused(query, raw_weights, weights_scale):
        trace.append((current["stream"].name, "fused_quant_and_weights"))
        return (
            torch.zeros_like(query, dtype=torch.int8),
            torch.ones(query.shape[:-1], dtype=torch.float16),
            (raw_weights.float() * weights_scale).to(torch.float16),
        )

    monkeypatch.setattr(dsa_v41, "launch_fused_indexer_quant_and_weights", _fake_fused)

    indexer = _make_indexer_for_stream_test(trace, current, packed_cache_ops=None)
    attn = SimpleNamespace(indexer=indexer)
    impl = _impl(
        SimpleNamespace(
            has_long_context=True,
            is_index_source=True,
            is_kv_source=is_kv_source,
        )
    )
    hidden = torch.zeros((TOKENS, 16), dtype=torch.bfloat16)
    qr = torch.zeros((TOKENS, 16), dtype=torch.bfloat16)
    cos = sin = torch.ones((TOKENS, 64))
    meta = SimpleNamespace(indexer=SimpleNamespace(cache=SimpleNamespace(max_cache_seq_len=8)))

    prepared = impl._prepare_indexer_inputs(attn, hidden, qr, cos, sin, is_pcp=False)
    assert prepared.use_fused_quant_weights is True
    assert prepared.weights_scale == 0.25
    assert prepared.ready_event == "aux:evt1"
    # Producer defers waiting on weights_done for eligible A2/A3 non-PCP layers.
    assert ("main", "wait_event", "aux:evt1") not in trace

    trace.clear()
    impl._quantize_indexer_query(attn, prepared, meta, use_aux_stream=is_kv_source)

    assert prepared.weights_scale is None
    assert prepared.weights.dtype == torch.float16
    if is_kv_source:
        # KV-source stays on aux stream to overlap main-stream compressor work.
        assert ("aux", "wait_event", "main:evt2") in trace
        assert ("aux", "fused_quant_and_weights") in trace
        assert ("main", "fused_quant_and_weights") not in trace
        assert prepared.ready_event == "aux:evt2"
    else:
        # Non-KV-source waits once on main stream and runs fused kernel directly on main stream.
        assert ("main", "wait_event", "aux:evt1") in trace
        assert ("main", "fused_quant_and_weights") in trace
        assert ("aux", "enter_stream") not in trace
        assert prepared.ready_event is None


@pytest.mark.parametrize("case", ["pcp", "a5_non_prologue"])
def test_pcp_and_a5_non_prologue_retain_producer_wait_and_unfused_path(monkeypatch, case):
    trace: list[tuple] = []
    _, _, current = _install_fake_streams(monkeypatch, trace)
    monkeypatch.setattr(dsa_v41, "HAS_TRITON", True)
    monkeypatch.setattr(
        dsa_v41,
        "launch_fused_indexer_quant_and_weights",
        lambda *args, **kwargs: pytest.fail("ineligible path must not invoke fused kernel"),
    )

    is_pcp = case == "pcp"
    packed_ops = None if is_pcp else object()
    indexer = _make_indexer_for_stream_test(trace, current, packed_cache_ops=packed_ops)
    attn = SimpleNamespace(indexer=indexer)
    impl = _impl(
        SimpleNamespace(
            has_long_context=True,
            is_index_source=True,
            is_kv_source=False,
        )
    )
    hidden = torch.zeros((TOKENS, 16), dtype=torch.bfloat16)
    qr = torch.zeros((TOKENS, 16), dtype=torch.bfloat16)
    cos = sin = torch.ones((TOKENS, 64))
    meta = SimpleNamespace(indexer=SimpleNamespace(cache=SimpleNamespace(max_cache_seq_len=8)))

    prepared = impl._prepare_indexer_inputs(attn, hidden, qr, cos, sin, is_pcp=is_pcp)
    assert prepared.use_fused_quant_weights is False
    assert prepared.weights_scale is None
    assert prepared.ready_event is None
    assert ("aux", "project_weights") in trace
    assert ("aux", "project_raw_weights") not in trace
    # Original wait after apply_query_rope is preserved in code for both PCP and A5 non-prologue.
    assert trace.index(("main", "apply_query_rope")) < trace.index(("main", "wait_event", "aux:evt1"))

    trace.clear()
    # Even when caller passes use_aux_stream=False, propagated use_fused_quant_weights=False
    # keeps quantization on the original aux-stream unfused path.
    impl._quantize_indexer_query(attn, prepared, meta, use_aux_stream=False)
    assert ("aux", "quantize_query") in trace
    assert prepared.ready_event == "aux:evt2"


def test_select_sparse_indices_defensive_wait_and_single_scale_fallback(monkeypatch):
    trace: list[tuple] = []
    _install_fake_streams(monkeypatch, trace)
    prefix = "model.layers.2.attn"
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={prefix: SimpleNamespace(kv_cache=None)}),
    )
    seen_weights = []

    def _select_projected(query, weights, *args, indices_output, **kwargs):
        trace.append(("main", "select_projected"))
        seen_weights.append(weights.clone())
        return torch.full((TOKENS, 0), -1, dtype=torch.int32), None

    shared = SimpleNamespace(
        topk_indices=torch.full((TOKENS, TOPK), 7, dtype=torch.int32),
        candidates=torch.full((TOKENS, 1, 8), 7, dtype=torch.int32),
        candidate_lengths=None,
        topk_lengths=None,
    )
    attn = SimpleNamespace(shared_state=shared, indexer=SimpleNamespace(select_projected=_select_projected))
    impl = _impl(
        SimpleNamespace(
            has_long_context=True,
            is_index_source=True,
            is_candidate_source=False,
            uses_candidate_filter=False,
        )
    )
    prepared = DeepseekV41PreparedIndexer(
        query=torch.zeros((TOKENS, 32, 128), dtype=torch.bfloat16),
        weights=torch.full((TOKENS, 32), 4.0, dtype=torch.bfloat16),
        weights_scale=0.25,
        ready_event="aux:evt1",
        use_fused_quant_weights=True,
    )
    meta = SimpleNamespace(
        swa=SimpleNamespace(num_actual_tokens=TOKENS),
        indexer=SimpleNamespace(cache=object()),
    )

    impl._select_sparse_indices(attn, torch.arange(TOKENS), meta, prepared_indexer=prepared)

    assert trace.index(("main", "wait_event", "aux:evt1")) < trace.index(("main", "select_projected"))
    assert prepared.ready_event is None
    assert prepared.weights_scale is None
    assert seen_weights[0].dtype == torch.float16
    assert torch.equal(seen_weights[0], torch.ones((TOKENS, 32), dtype=torch.float16))

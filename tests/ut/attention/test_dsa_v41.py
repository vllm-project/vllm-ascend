# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for V4.1 index selection and compressor scheduling."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import utils as ascend_utils
from vllm_ascend.attention import dsa_v1, dsa_v41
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
        long_kv_cache=SimpleNamespace(kv_cache=None, spec=SimpleNamespace(cache_dtype_str=None)),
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
        long_kv_cache=SimpleNamespace(kv_cache=object(), spec=SimpleNamespace(cache_dtype_str=None)),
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


def test_indexer_select_projected_forwards_max_model_len(monkeypatch):
    monkeypatch.setattr(v41_indexer, "wait_for_device_metadata", lambda *a, **k: None)
    sel = torch.zeros((2, 1, 4), dtype=torch.int32)
    monkeypatch.setattr(
        torch.ops._C_ascend, "npu_quant_lightning_indexer_v3", lambda *a, **k: (sel, None, None, None), raising=False
    )
    out, lens = torch.empty((2, 4), dtype=torch.int32), torch.empty((2, 1), dtype=torch.int32)
    prepare = Mock(return_value=out)
    monkeypatch.setattr(v41_indexer, "prepare_indexer_indices", prepare)
    idx = v41_indexer.DeepseekV41Indexer.__new__(v41_indexer.DeepseekV41Indexer)
    idx.index_topk, idx.compress_ratio, idx.packed_cache_ops, idx.mqa_context = 4, 2, None, 131072
    t = torch.zeros(1, dtype=torch.int32)
    meta = SimpleNamespace(
        **dict.fromkeys(("query_start_loc", "cache_seq_lens", "cmp_residual", "qli_metadata", "block_table"), t),
        max_cache_seq_len=8,
        max_query_len=2,
    )
    pos = torch.arange(2)
    res, _ = idx.select_projected(
        torch.zeros(2, 1, 64),
        torch.zeros(2, 1),
        pos,
        (t, t.unsqueeze(-1)),
        meta,
        is_candidate_source=False,
        uses_candidate_filter=False,
        candidate_topk_blocks=0,
        candidate_block_size=0,
        candidates=None,
        topk_lengths=lens,
        indices_output=out,
        quantized_query=t,
        query_scale=t,
    )
    args, kwargs = prepare.call_args
    assert res is out and args[0].shape == (2, 4) and args[1] is pos and args[2] == 2
    assert kwargs == {"indices_output": out, "lengths_output": lens, "max_model_len": 131072}


def _make_dspark_swa_builder(max_tokens: int = 16):
    builder = dsa_v41.AscendDSAV41MetadataBuilder.__new__(dsa_v41.AscendDSAV41MetadataBuilder)
    builder._window_size = 128
    builder._max_tokens = max_tokens
    builder._dspark_num_query_per_req = 4
    builder._dspark_swa_indices = None
    builder._dspark_swa_lengths = None
    builder._dspark_swa_replay_views = dsa_v41.DecodeReplayPrefixViews()
    builder._a5_causal_swa_indices = None
    builder._a5_causal_swa_lengths = None
    builder._uses_a5_packed_cache = False
    builder.common_v41_batch_metadata = {}
    builder.common_v41_smla_metadata = {}
    builder.vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=3))
    return builder


def _run_dspark_swa_step(
    builder,
    query_start_loc: list[int],
    seq_lens: list[int],
    num_actual_tokens: int | None = None,
):
    num_reqs = len(seq_lens)
    num_tokens = query_start_loc[-1] if num_actual_tokens is None else num_actual_tokens
    qsl_t = torch.tensor(query_start_loc, dtype=torch.int32)
    seq_t = torch.tensor(seq_lens, dtype=torch.int32)
    common = SimpleNamespace(
        causal=False,
        max_seq_len=max(seq_lens, default=0),
        replay_start=None,
        block_table_tensor=torch.zeros((max(num_reqs, 1), 4), dtype=torch.int32),
        query_start_loc=qsl_t,
    )
    req = dsa_v41.AscendDSAV41Metadata(
        block_table=torch.zeros((num_reqs, 4), dtype=torch.int32),
        query_start_loc=qsl_t,
        seq_lens=seq_t,
        slot_mapping=torch.full((num_tokens,), -1, dtype=torch.int64),
        compress_ratio=1,
        storage_block_size=128,
        is_compressor_state=False,
        cache_kind="swa",
        num_actual_tokens=num_tokens,
        num_input_tokens=num_tokens,
        num_reqs=num_reqs,
    )
    builder._prepare_query_inputs(common, req)
    return req


@pytest.mark.parametrize("use_triton", [False, True])
def test_noncausal_dspark_swa_writes_directly_into_persistent_buffers(monkeypatch, use_triton):
    builder = _make_dspark_swa_builder(max_tokens=16)
    monkeypatch.setattr(dsa_v41, "dspark_swa_indices_uses_triton", lambda _device: use_triton)
    expected_tail = (1,) if use_triton else ()

    copy_calls = []
    orig_copy = torch.Tensor.copy_

    def tracked_copy(self, src, *args, **kwargs):
        copy_calls.append((self, src))
        return orig_copy(self, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", tracked_copy)

    step = 0

    def fake_build(*args, indices_output=None, lengths_output=None, **kwargs):
        nonlocal step
        step += 1
        assert kwargs["use_logical_indices"] is True
        assert kwargs["num_query_per_req"] == 4
        assert indices_output is not None and lengths_output is not None
        assert lengths_output.shape == (args[6], *expected_tail)
        indices_output.fill_(step)
        lengths_output.fill_(step + 10)
        return indices_output, lengths_output

    monkeypatch.setattr(dsa_v41, "build_dspark_swa_indices", fake_build)

    first = _run_dspark_swa_step(builder, [0, 4], [16])
    assert builder._dspark_swa_indices is not None and builder._dspark_swa_lengths is not None
    assert builder._dspark_swa_indices.shape == (16, 1, 256)
    assert builder._dspark_swa_lengths.shape == (16, *expected_tail)
    assert first.ori_sparse_indices is not None and first.ori_topk_length is not None
    assert first.ori_sparse_indices.data_ptr() == builder._dspark_swa_indices.data_ptr()
    assert first.ori_topk_length.data_ptr() == builder._dspark_swa_lengths.data_ptr()
    assert torch.all(first.ori_sparse_indices == 1)
    assert torch.all(first.ori_topk_length == 11)

    # Same size replay reuses the exact cached prefix view objects without copy_.
    second = _run_dspark_swa_step(builder, [0, 4], [16])
    assert second.ori_sparse_indices is first.ori_sparse_indices
    assert second.ori_topk_length is first.ori_topk_length
    assert torch.all(second.ori_sparse_indices == 2)
    assert torch.all(second.ori_topk_length == 12)

    # Different active size and zero-token step keep the same backing storage.
    third = _run_dspark_swa_step(builder, [0, 2], [16])
    assert third.ori_sparse_indices is not None and third.ori_topk_length is not None
    assert third.ori_sparse_indices.shape == (2, 1, 256)
    assert third.ori_topk_length.shape == (2, *expected_tail)
    assert third.ori_sparse_indices.data_ptr() == builder._dspark_swa_indices.data_ptr()
    assert third.ori_topk_length.data_ptr() == builder._dspark_swa_lengths.data_ptr()

    empty = _run_dspark_swa_step(builder, [0, 0], [16], num_actual_tokens=0)
    assert empty.ori_sparse_indices is not None and empty.ori_topk_length is not None
    assert empty.ori_sparse_indices.shape == (0, 1, 256)
    assert empty.ori_topk_length.shape == (0, *expected_tail)
    assert copy_calls == []


def test_noncausal_dspark_swa_growth_preserves_rank_and_reuses_buffers_cpu_fallback(monkeypatch):
    builder = _make_dspark_swa_builder(max_tokens=4)
    seen_outputs: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
    real_build = dsa_v1.build_dspark_swa_indices

    def spy_build(*args, indices_output=None, lengths_output=None, **kwargs):
        seen_outputs.append((indices_output, lengths_output))
        return real_build(*args, indices_output=indices_output, lengths_output=lengths_output, **kwargs)

    monkeypatch.setattr(dsa_v41, "build_dspark_swa_indices", spy_build)

    # Step 1: fits in initial capacity on CPU eager fallback -> 1D lengths.
    first = _run_dspark_swa_step(builder, [0, 3, 4], [260, 5])
    assert builder._dspark_swa_indices is not None and builder._dspark_swa_lengths is not None
    assert builder._dspark_swa_indices.shape == (4, 1, 256)
    assert builder._dspark_swa_lengths.shape == (4,)
    assert first.ori_topk_length is not None
    assert first.ori_topk_length.shape == (4,)
    assert first.ori_topk_length.tolist() == [131, 131, 131, 5]
    assert seen_outputs[-1][0] is first.ori_sparse_indices
    assert seen_outputs[-1][1] is first.ori_topk_length

    # Step 2: exceeds initial capacity -> grows while keeping 1D rank and direct output views.
    grown = _run_dspark_swa_step(builder, [0, 4, 8], [260, 10])
    assert builder._dspark_swa_indices.shape == (8, 1, 256)
    assert builder._dspark_swa_lengths.shape == (8,)
    assert grown.ori_sparse_indices is not None and grown.ori_topk_length is not None
    assert grown.ori_topk_length.shape == (8,)
    assert grown.ori_topk_length.tolist() == [132, 132, 132, 132, 10, 10, 10, 10]
    assert grown.ori_sparse_indices.data_ptr() == builder._dspark_swa_indices.data_ptr()
    assert grown.ori_topk_length.data_ptr() == builder._dspark_swa_lengths.data_ptr()
    assert seen_outputs[-1][0] is grown.ori_sparse_indices
    assert seen_outputs[-1][1] is grown.ori_topk_length

    grown_indices_ptr = builder._dspark_swa_indices.data_ptr()
    grown_lengths_ptr = builder._dspark_swa_lengths.data_ptr()

    # Step 3 & 4: subsequent steps continue zero-copy reuse into the grown buffers.
    after = _run_dspark_swa_step(builder, [0, 3, 4], [260, 5])
    assert after.ori_sparse_indices is not None and after.ori_topk_length is not None
    assert after.ori_topk_length.shape == (4,)
    assert after.ori_topk_length.tolist() == [131, 131, 131, 5]
    assert after.ori_sparse_indices.data_ptr() == grown_indices_ptr
    assert after.ori_topk_length.data_ptr() == grown_lengths_ptr
    assert seen_outputs[-1][0] is after.ori_sparse_indices
    assert seen_outputs[-1][1] is after.ori_topk_length

    repeat = _run_dspark_swa_step(builder, [0, 3, 4], [260, 5])
    assert repeat.ori_sparse_indices is after.ori_sparse_indices
    assert repeat.ori_topk_length is after.ori_topk_length

    # Fallback recovery: if lengths_buf ever has a stale mismatched rank, fallback
    # normalizes it back to 1D and the following step resumes direct view reuse.
    builder._dspark_swa_lengths = torch.empty((8, 1), dtype=torch.int32)
    recovered = _run_dspark_swa_step(builder, [0, 3, 4], [260, 5])
    assert seen_outputs[-1] == (None, None)
    assert builder._dspark_swa_lengths.shape == (8,)
    assert recovered.ori_topk_length is not None
    assert recovered.ori_topk_length.shape == (4,)
    assert recovered.ori_topk_length.tolist() == [131, 131, 131, 5]

    resumed = _run_dspark_swa_step(builder, [0, 3, 4], [260, 5])
    assert seen_outputs[-1][0] is resumed.ori_sparse_indices
    assert seen_outputs[-1][1] is resumed.ori_topk_length
    assert resumed.ori_topk_length is recovered.ori_topk_length


def test_noncausal_dspark_swa_growth_preserves_2d_rank_on_triton_path(monkeypatch):
    builder = _make_dspark_swa_builder(max_tokens=4)
    monkeypatch.setattr(dsa_v41, "dspark_swa_indices_uses_triton", lambda _device: True)

    copy_calls = []
    orig_copy = torch.Tensor.copy_

    def tracked_copy(self, src, *args, **kwargs):
        copy_calls.append((self, src))
        return orig_copy(self, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", tracked_copy)

    step = 0

    def fake_triton_build(*args, indices_output=None, lengths_output=None, **kwargs):
        nonlocal step
        step += 1
        num_tokens = args[6]
        assert indices_output is not None and lengths_output is not None
        assert indices_output.shape == (num_tokens, 1, 256)
        assert lengths_output.shape == (num_tokens, 1)
        indices_output.fill_(step)
        lengths_output.fill_(step + 20)
        return indices_output, lengths_output

    monkeypatch.setattr(dsa_v41, "build_dspark_swa_indices", fake_triton_build)

    first = _run_dspark_swa_step(builder, [0, 4], [16])
    assert builder._dspark_swa_indices is not None and builder._dspark_swa_lengths is not None
    assert builder._dspark_swa_indices.shape == (4, 1, 256)
    assert builder._dspark_swa_lengths.shape == (4, 1)
    assert first.ori_topk_length is not None and first.ori_topk_length.shape == (4, 1)

    grown = _run_dspark_swa_step(builder, [0, 4, 10], [16, 20])
    assert builder._dspark_swa_indices.shape == (10, 1, 256)
    assert builder._dspark_swa_lengths.shape == (10, 1)
    assert grown.ori_sparse_indices is not None and grown.ori_topk_length is not None
    assert grown.ori_topk_length.shape == (10, 1)
    assert grown.ori_sparse_indices.data_ptr() == builder._dspark_swa_indices.data_ptr()
    assert grown.ori_topk_length.data_ptr() == builder._dspark_swa_lengths.data_ptr()
    assert torch.all(grown.ori_topk_length == 22)

    grown_indices_ptr = builder._dspark_swa_indices.data_ptr()
    grown_lengths_ptr = builder._dspark_swa_lengths.data_ptr()

    after = _run_dspark_swa_step(builder, [0, 4], [16])
    assert after.ori_sparse_indices is not None and after.ori_topk_length is not None
    assert after.ori_topk_length.shape == (4, 1)
    assert after.ori_sparse_indices.data_ptr() == grown_indices_ptr
    assert after.ori_topk_length.data_ptr() == grown_lengths_ptr
    assert torch.all(after.ori_topk_length == 23)
    assert copy_calls == []


def test_dspark_swa_indices_uses_triton_helper(monkeypatch):
    monkeypatch.setattr(dsa_v1, "build_dspark_swa_indices_triton", lambda *a, **kw: None)
    assert dsa_v1.dspark_swa_indices_uses_triton(SimpleNamespace(type="npu")) is True
    assert dsa_v1.dspark_swa_indices_uses_triton(torch.device("cpu")) is False
    monkeypatch.setattr(dsa_v1, "build_dspark_swa_indices_triton", None)
    assert dsa_v1.dspark_swa_indices_uses_triton(SimpleNamespace(type="npu")) is False


@pytest.mark.parametrize("use_buffer", [False, True])
def test_build_dspark_swa_indices_forwards_outputs_to_triton_and_eager(monkeypatch, use_buffer):
    # 1. NPU logical-index path forwards preallocated output buffers to Triton.
    captured: dict[str, object] = {}

    def fake_triton(qsl, seq_lens, num_tokens, index_width, window_size, *, indices_output=None, lengths_output=None):
        captured["args"] = (qsl, seq_lens, num_tokens, index_width, window_size)
        captured["indices_output"] = indices_output
        captured["lengths_output"] = lengths_output
        return indices_output, lengths_output

    monkeypatch.setattr(dsa_v1, "build_dspark_swa_indices_triton", fake_triton)
    fake_qsl = Mock(device=SimpleNamespace(type="npu"))
    fake_seq_lens = Mock(device=SimpleNamespace(type="npu"))
    indices_buf = torch.empty((8, 1, 128), dtype=torch.int32)
    lengths_out = torch.empty((4, 1), dtype=torch.int32)
    indices_output = None if use_buffer else indices_buf[:4]
    buffer = indices_buf if use_buffer else None

    ret_idx, ret_len = dsa_v1.build_dspark_swa_indices(
        torch.empty((1, 1), dtype=torch.int32),
        num_speculative_tokens=3,
        window_size=64,
        block_size=128,
        query_start_loc=fake_qsl,
        seq_lens=fake_seq_lens,
        num_decode_tokens=4,
        index_width=128,
        indices_output=indices_output,
        buffer=buffer,
        use_logical_indices=True,
        lengths_output=lengths_out,
    )
    assert ret_idx.data_ptr() == indices_buf.data_ptr()
    assert ret_idx.shape == (4, 1, 128)
    assert ret_len is lengths_out
    assert captured["indices_output"] is ret_idx
    assert captured["lengths_output"] is lengths_out

    # 2. CPU eager fallback writes indices_output and 2D lengths_output in place
    # including graph-padded rows and validates lengths_output shape.
    eager_idx = torch.full((5, 1, 5), 99, dtype=torch.int32)
    eager_len = torch.full((5, 1), 99, dtype=torch.int32)
    out_idx, out_len = dsa_v1.build_dspark_swa_indices(
        block_table=torch.zeros((2, 2), dtype=torch.int32),
        num_speculative_tokens=2,
        window_size=2,
        block_size=4,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([6, 3], dtype=torch.int32),
        num_decode_tokens=5,
        index_width=5,
        indices_output=eager_idx,
        use_logical_indices=True,
        lengths_output=eager_len,
    )
    assert out_idx is eager_idx
    assert out_len is eager_len
    expected_idx = torch.tensor(
        [
            [[2, 3, 4, 5, -1]],
            [[2, 3, 4, 5, -1]],
            [[0, 1, 2, -1, -1]],
            [[-1, -1, -1, -1, -1]],
            [[-1, -1, -1, -1, -1]],
        ],
        dtype=torch.int32,
    )
    expected_len = torch.tensor([[4], [4], [3], [0], [0]], dtype=torch.int32)
    torch.testing.assert_close(out_idx, expected_idx)
    torch.testing.assert_close(out_len, expected_len)

    with pytest.raises(ValueError, match="lengths output shape"):
        dsa_v1.build_dspark_swa_indices(
            block_table=torch.zeros((1, 2), dtype=torch.int32),
            num_speculative_tokens=2,
            window_size=2,
            block_size=4,
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            num_decode_tokens=2,
            index_width=5,
            use_logical_indices=True,
            lengths_output=torch.empty((2, 2), dtype=torch.int32),
        )

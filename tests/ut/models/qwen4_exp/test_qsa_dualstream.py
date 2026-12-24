# SPDX-License-Identifier: Apache-2.0
"""Current QSA transaction tests (historical dualstream test-file name).

PR24537 replaced the old explicit stream fork with widened projection/shared
quantization. Verify its real current interfaces instead of removed helpers.
Device kernels are boundary mocks; these are not NPU numerical tests.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor import parameter as parameter_module
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    ModelWeightParameter,
    PackedColumnParameter,
    PerTensorScaleParameter,
)

from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.ops.triton.qwen4_exp.broadcast_union_inputs import broadcast_union_inputs
from vllm_ascend.ops.triton.qwen4_exp.union_cache import uses_request_superset_pages


def make_indexer(*, skip_topk=False, pcp=False):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    raw = SimpleNamespace(num_actual_tokens=2, pcp_context=object() if pcp else None)
    layer._metadata = Mock(return_value=(raw, raw))
    layer.skip_topk = skip_topk
    layer.index_n_heads, layer.index_kv_heads, layer.index_head_dim = 4, 1, 128
    layer._update_and_compress = Mock()
    layer._select = Mock(side_effect=lambda query, metadata, out, **kw: out)
    return layer, raw


@pytest.mark.parametrize("skip_topk", [False, True])
@pytest.mark.parametrize("pcp", [False, True])
def test_precomputed_projection_preserves_cache_update_and_mtp_reuse(skip_topk, pcp):
    layer, raw = make_indexer(skip_topk=skip_topk, pcp=pcp)
    layer.project_qk = Mock(side_effect=AssertionError("projection was duplicated"))
    hidden, positions = torch.zeros(4, 8), torch.arange(4)
    query, key = torch.zeros(4, 4, 128), torch.ones(4, 1, 128)
    out = torch.full((2, 3), 7, dtype=torch.int32)
    payload = torch.empty(4, 67, dtype=torch.int32) if pcp else None
    actual, _ = layer(
        hidden,
        positions,
        out,
        attn=None,
        projected_index_query=query,
        projected_index_key=key,
        indexer_pcp_payload=payload,
    )
    assert actual is out
    layer.project_qk.assert_not_called()
    args = layer._update_and_compress.call_args.args
    rows = 4 if pcp else 2
    torch.testing.assert_close(args[0], key[:rows])
    torch.testing.assert_close(args[1], positions[:rows])
    assert args[2] is raw and args[3] is raw
    assert layer._update_and_compress.call_args.kwargs["pcp_payload"] is payload
    assert layer._select.call_count == int(not skip_topk)
    if not skip_topk:
        torch.testing.assert_close(layer._select.call_args.args[0], query[:2])


@pytest.mark.parametrize("missing", ["query", "key", "both"])
def test_incomplete_precomputed_pair_uses_single_normal_projection(missing):
    layer, _ = make_indexer()
    q, k = torch.zeros(2, 4, 128), torch.zeros(2, 1, 128)
    layer.project_qk = Mock(return_value=(q, k))
    hidden, positions = torch.zeros(4, 8), torch.arange(4)
    out = torch.zeros(2, 3, dtype=torch.int32)
    layer(
        hidden,
        positions,
        out,
        attn=None,
        projected_index_query=None if missing in ("query", "both") else q,
        projected_index_key=None if missing in ("key", "both") else k,
    )
    layer.project_qk.assert_called_once()
    torch.testing.assert_close(layer.project_qk.call_args.args[0], hidden[:2])
    layer._update_and_compress.assert_called_once()


@pytest.mark.parametrize(
    "fused,separate,mtp,capture",
    [
        (True, False, False, False),
        (True, True, True, True),
        (False, False, False, False),
        (False, True, False, True),
        (False, True, True, False),
        (False, True, True, True),
    ],
)
def test_shared_transaction_projects_once_and_preserves_mtp_capture_fallback(
    monkeypatch, fused, separate, mtp, capture
):
    hidden, positions = torch.zeros(2, 8), torch.arange(2)
    output, gate = torch.zeros(2, 2, 4), torch.ones(2, 2, 4)
    prepared = object()
    projection = torch.zeros(2, 24, dtype=torch.bfloat16)
    index_projection = torch.zeros(2, 8)
    layer = SimpleNamespace(
        fuse_indexer_projection=fused,
        use_fused_qsa_prepare=True,
        layer_name="mtp.layers.0" if mtp else "layers.0",
        qkv_proj=Mock(return_value=(projection, None)),
        indexer=SimpleNamespace(index_qk_proj=Mock(return_value=(index_projection, None))),
        _run_qsa=Mock(),
        _main_fused_norm_rope_eligible=Mock(return_value=True),
        _fused_prepare_rope_eligible=Mock(return_value=True),
    )
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={layer.layer_name: layer}),
    )
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(qsa, "prepare_qsa_dynamic_quant", prepare)
    monkeypatch.setattr(qsa, "can_share_qsa_quant_input", lambda *_: True)
    monkeypatch.setattr(qsa, "can_fuse_qsa_separate_projection_prepare", lambda *_: separate)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capture)
    qsa._qsa_shared_dynamic_quant_with_output(hidden, positions, output, gate, layer.layer_name)
    layer._run_qsa.assert_called_once()
    kwargs = layer._run_qsa.call_args.kwargs
    assert kwargs["gate"] is gate
    if fused:
        prepare.assert_not_called()
        layer.qkv_proj.assert_called_once_with(hidden)
        assert kwargs["fused_projection"] is projection
        layer.indexer.index_qk_proj.assert_not_called()
    else:
        prepare.assert_called_once_with(layer.qkv_proj, hidden)
        layer.qkv_proj.assert_called_once_with(prepared)
        if separate and not (mtp and capture):
            layer.indexer.index_qk_proj.assert_called_once_with(prepared)
            assert kwargs["index_projection"] is index_projection
            assert kwargs["fused_projection"] is projection
        else:
            layer.indexer.index_qk_proj.assert_not_called()
            assert kwargs["qkv"] is projection
            assert kwargs["prepared_input"] is prepared


@pytest.mark.parametrize(
    "dtype,strided,rotary_layout",
    [
        (torch.bfloat16, False, "text"),
        (torch.bfloat16, False, "noninterleaved"),
        (torch.bfloat16, False, "interleaved"),
        (torch.bfloat16, True, "interleaved"),
        (torch.float16, False, "interleaved"),
        (torch.float16, True, "interleaved"),
    ],
)
def test_constructed_merged_projection_fallback_matches_separate_weights(monkeypatch, dtype, strided, rotary_layout):
    # Construct through the production owner: the independent indexer projection
    # is deleted here, so an upstream-forward fallback cannot pass this test.
    class Projection(torch.nn.Linear):
        def __init__(self, width):
            super().__init__(8, width, bias=False, dtype=dtype)
            self.output_size = width

        def forward(self, x):
            return super().forward(x), None

    main = Projection(12)
    index = Projection(6)
    with torch.no_grad():
        main.weight.copy_(torch.arange(96).reshape(12, 8).to(dtype) / 128)
        index.weight.copy_(torch.arange(48).reshape(6, 8).to(dtype) / 128)

    def init_attention(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.qkv_proj = main
        self.indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
        torch.nn.Module.__init__(self.indexer)
        self.indexer.index_qk_proj = index
        self.indexer.index_n_heads, self.indexer.index_kv_heads, self.indexer.index_head_dim = 2, 1, 2
        self.indexer.indexer_dtype = dtype
        self.indexer.q_layernorm = object()
        self.indexer.rotary_emb = object()
        self.indexer._fused_norm_rope_eligible = lambda *_: False
        self.indexer.configure_cache_format = Mock()
        self.q_size, self.kv_size, self.num_heads, self.num_kv_heads, self.head_dim = 4, 2, 2, 1, 2
        self.attn_output_gate = True
        self.rotary_emb = SimpleNamespace(rotary_dim=64, is_neox_style=True)
        if rotary_layout != "text":
            self.rotary_emb.mrope_section = [11, 11, 10]
            self.rotary_emb.mrope_interleaved = rotary_layout == "interleaved"
        self.layer_name = "model.layers.0.self_attn"
        self.o_proj = lambda x: (x, None)

    def merged_projection(qkv, width):
        merged = Projection(12 + width)
        with torch.no_grad():
            merged.weight.copy_(torch.cat((qkv.weight, index.weight)))
        return merged

    def project_main(self, projection, positions):
        q_gate, key, value = projection.split((8, 2, 2), -1)
        query, gate = q_gate.view(-1, 2, 4).chunk(2, -1)
        return query.flatten(1), key, value, gate.flatten(1)

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "_project_qkv_gate", project_main)
    monkeypatch.setattr(qsa, "AscendQwen4ExpQSAQKVIndexerLinear", merged_projection)
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "share_topk_buffer", lambda _: None)
    monkeypatch.setattr(qsa, "can_fuse_qsa_qkv_indexer_projection", lambda *_: True)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", kv_cache_dtype_skip_layers=[]),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        lora_config=None,
    )
    layer = qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix="model.layers.0.self_attn")
    assert layer.fuse_indexer_projection
    assert not hasattr(layer.indexer, "index_qk_proj")
    layer._main_fused_norm_rope_eligible = lambda *_: False
    # Emulate an unsupported input after the permanent weight transformation.
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: False)
    monkeypatch.setattr(qsa, "can_share_qsa_quant_input", lambda _: rotary_layout != "interleaved")
    monkeypatch.setattr(qsa.current_platform, "opaque_attention_op", lambda: False)
    monkeypatch.setattr(qsa, "_encode_layer_name", lambda name: name)
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    monkeypatch.setattr(
        qsa, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={layer.layer_name: layer})
    )
    monkeypatch.setattr(qsa.upstream_indexer, "apply_qsa_rmsnorm", lambda norm, x: x * 0.5)
    monkeypatch.setattr(qsa.upstream_indexer, "apply_qsa_rope", lambda rotary, positions, x: x + 0.25)
    data = torch.arange(32, dtype=dtype).reshape(4, 8) / 32
    hidden = data[::2] if strided else data[:2].clone()
    positions = torch.arange(2)
    if rotary_layout == "noninterleaved":
        positions = positions.repeat(3, 1)
    reference_main = torch.nn.functional.linear(hidden, main.weight)
    ref_q, ref_k, ref_v, ref_gate = project_main(layer, reference_main, positions)
    reference_index = torch.nn.functional.linear(hidden, index.weight)
    expected_iq = reference_index[:, :4].reshape(2, 2, 2) * 0.5 + 0.25
    expected_ik = reference_index[:, 4:].reshape(2, 1, 2)

    side = SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=torch.zeros(2, dtype=torch.int32),
        logical_positions=positions,
        seq_lens=torch.tensor([2]),
    )
    main_meta = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.arange(2))
    layer.indexer.raw_key_cache = SimpleNamespace(prefix="raw")
    layer.indexer.token_topk, layer.indexer.compress_ratio = 3, 1
    layer.indexer.skip_topk = False
    layer.topk_indices_buffer = torch.zeros(2, 3, dtype=torch.int32)
    layer.kv_cache = (torch.zeros(1, 128, 1, 2, dtype=dtype), torch.zeros(1, 128, 1, 2, dtype=dtype))
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda _: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(
            no_compile_layers={layer.layer_name: layer}, attn_metadata={layer.layer_name: main_meta, "raw": side}
        ),
    )

    def index_forward(hidden, positions, out, **kwargs):
        torch.testing.assert_close(kwargs["projected_index_query"], expected_iq)
        torch.testing.assert_close(kwargs["projected_index_key"], expected_ik)
        return out, None

    def store(cache, slots, rows):
        cache[0, slots] = rows

    def attend(owner, query, cache, meta, output, **kwargs):
        torch.testing.assert_close(query.flatten(1), ref_q)
        torch.testing.assert_close(cache[0][0, :2].flatten(1), ref_k)
        torch.testing.assert_close(cache[1][0, :2].flatten(1), ref_v)
        output.copy_((query.flatten(1) + ref_k.repeat(1, 2) + ref_v.repeat(1, 2)).view_as(output))

    layer.indexer.forward = index_forward
    layer.impl = qsa.AscendQSAImpl(2, 2, 1, 1, "auto")
    layer.impl.forward = attend
    monkeypatch.setattr(qsa, "qsa_store_cache_rows_fused", store)
    expected = (ref_q + ref_k.repeat(1, 2) + ref_v.repeat(1, 2)) * torch.sigmoid(ref_gate)
    torch.testing.assert_close(layer(positions, hidden), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "loader_name,kind",
    [
        ("weight_loader", "transposed"),
        ("weight_loader_v2", "weight"),
        ("weight_loader", "packed"),
        ("weight_loader_v2", "block_scale"),
        ("weight_loader_v2", "tensor_scale"),
    ],
)
@pytest.mark.parametrize("tp_size,rank,replicas", [(1, 0, 1), (4, 3, 2)])
def test_prepacked_main_checkpoint_matches_separate_shards(monkeypatch, loader_name, kind, tp_size, rank, replicas):
    # Exercise the real inherited loaders, including K/V replication, packed
    # output rows and scale parameters; the Indexer must remain a separate shard.
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    sizes = [16, 4 * tp_size, 4 * tp_size, 6 * tp_size]
    checkpoint_sizes = [sizes[0], sizes[1] // replicas, sizes[2] // replicas, 6]
    output_dim = 1 if kind == "transposed" else 0
    row_factor = 2 if kind in ("packed", "block_scale") else 1
    weights = []
    for shard_id, width in enumerate(checkpoint_sizes):
        shape = [width // row_factor, 3]
        if output_dim == 1:
            shape.reverse()
        weight = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape) + 1000 * shard_id
        weights.append(torch.tensor(float(shard_id + 1)) if kind == "tensor_scale" else weight)

    def make_layer():
        layer = qsa.AscendQwen4ExpQSAQKVIndexerLinear.__new__(qsa.AscendQwen4ExpQSAQKVIndexerLinear)
        torch.nn.Module.__init__(layer)
        layer.output_sizes, layer.num_kv_head_replicas = sizes, replicas
        layer.tp_size, layer.tp_rank = tp_size, rank
        layer.shard_ids, layer.loaded_shard_ids = (0, 1, 2, 3), {}
        layer.padding_size = 0
        layer.weight_block_size = (2, 1)
        kwargs = dict(weight_loader=getattr(layer, loader_name))
        if kind == "tensor_scale":
            param = PerTensorScaleParameter(data=torch.full((4,), -999.0), **kwargs)
        else:
            shape = [sum(sizes) // tp_size // row_factor, 3]
            if output_dim == 1:
                shape.reverse()
            kwargs.update(data=torch.full(shape, -999.0), output_dim=output_dim)
            if kind == "packed":
                param = PackedColumnParameter(packed_dim=0, packed_factor=2, **kwargs)
            elif kind == "block_scale":
                param = BlockQuantScaleParameter(input_dim=1, **kwargs)
            else:
                param = ModelWeightParameter(input_dim=1 - output_dim, **kwargs)
        param.tp_rank, param.tp_size = rank, tp_size
        layer.register_parameter("weight", param)
        return layer

    separate, packed = make_layer(), make_layer()
    for shard_id, weight in enumerate(weights):
        getattr(separate, loader_name)(separate.weight, weight, shard_id)
    main = torch.tensor(2.0) if kind == "tensor_scale" else torch.cat(weights[:3], dim=output_dim)
    getattr(packed, loader_name)(packed.weight, main)
    index_slice = (
        packed.weight[3:]
        if kind == "tensor_scale"
        else packed.weight.narrow(
            output_dim, sum(sizes[:3]) // tp_size // row_factor, sizes[3] // tp_size // row_factor
        )
    )
    assert torch.all(index_slice == -999)
    getattr(packed, loader_name)(packed.weight, weights[3], 3)
    if kind == "tensor_scale":
        expected = torch.tensor([2.0, 2.0, 2.0, 4.0])
    else:
        expected = torch.cat(
            [
                weights[0].chunk(tp_size, dim=output_dim)[rank],
                *(w.chunk(tp_size // replicas, dim=output_dim)[rank // replicas] for w in weights[1:3]),
                weights[3],
            ],
            dim=output_dim,
        )
        torch.testing.assert_close(separate.weight, expected)
    torch.testing.assert_close(packed.weight, expected)
    assert packed.tp_rank == packed.weight.tp_rank == rank
    assert packed.loaded_shard_ids["weight"] == {0, 1, 2, 3}


@pytest.mark.parametrize(
    ("kv_format", "indexer_format", "expected"),
    [
        (qsa.QSAKVCacheFormat.BF16, qsa.QSAIndexerFormat.BF16, True),
        (qsa.QSAKVCacheFormat.INT8_C8, qsa.QSAIndexerFormat.INT8_DYNAMIC, True),
        (qsa.QSAKVCacheFormat.MXFP8_C8, qsa.QSAIndexerFormat.FP8_E4M3, False),
        (qsa.QSAKVCacheFormat.MXFP4_C4, qsa.QSAIndexerFormat.MXFP4, False),
    ],
)
def test_qsa_fused_prepare_format_gate_supports_bf16_and_int8_c8(kv_format, indexer_format, expected):
    assert qsa._supports_qsa_fused_prepare_formats(kv_format, indexer_format) is expected


@pytest.mark.parametrize("mode", ["fused_proj", "separate_proj", "fallback"])
def test_int8_c8_shared_transaction_forwards_gate_across_prepare_modes(monkeypatch, mode):
    hidden, positions = torch.zeros(2, 8), torch.arange(2)
    output, gate = torch.zeros(2, 2, 4), torch.zeros(2, 2, 4)
    prepared, projection = object(), torch.zeros(2, 24, dtype=torch.bfloat16)
    index_projection = torch.zeros(2, 8, dtype=torch.bfloat16)
    proj_gate = torch.full((2, 8), 2.0)
    layer = SimpleNamespace(
        fuse_indexer_projection=mode == "fused_proj",
        use_fused_qsa_prepare=False,
        use_fused_qk_norm_rope_gate=mode != "fallback",
        qsa_kv_format=qsa.QSAKVCacheFormat.INT8_C8,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        layer_name="layers.0",
        qkv_proj=Mock(return_value=(projection, None)),
        indexer=SimpleNamespace(index_qk_proj=Mock(return_value=(index_projection, None))),
        _project_qkv_gate=Mock(return_value=(torch.ones(2, 8), torch.ones(2, 4), torch.ones(2, 4), proj_gate)),
        _run_qsa=Mock(),
        _main_fused_norm_rope_eligible=Mock(return_value=True),
        _fused_prepare_rope_eligible=Mock(return_value=True),
    )
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={"layers.0": layer}))
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(qsa, "prepare_qsa_dynamic_quant", prepare)
    monkeypatch.setattr(qsa, "can_share_qsa_quant_input", lambda *_: True)
    monkeypatch.setattr(qsa, "can_fuse_qsa_separate_projection_prepare", lambda *_: mode == "separate_proj")
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)

    qsa._qsa_shared_dynamic_quant_with_output(hidden, positions, output, gate, layer.layer_name)
    kwargs = layer._run_qsa.call_args.kwargs
    assert kwargs["gate"] is gate
    if mode == "fused_proj":
        prepare.assert_not_called()
        assert kwargs["fused_projection"] is projection
    elif mode == "separate_proj":
        prepare.assert_called_once_with(layer.qkv_proj, hidden)
        assert kwargs["fused_projection"] is projection and kwargs["index_projection"] is index_projection
    else:
        torch.testing.assert_close(gate.view(2, 8), proj_gate)


@pytest.mark.parametrize("mode", ["normal", "exception", "untriggered_callback"])
def test_deferred_c8_union_kv_store_lifecycle_and_separate_gate_fusion(monkeypatch, mode):
    """Verify deferred C8 Union KV store stream ordering, cleanup, and direct output gating."""
    events: list[str] = []
    recorded: list[object] = []

    class DummyStreamCtx:
        def __enter__(self):
            events.append("enter_side")
            return side_stream

        def __exit__(self, *exc):
            events.append("exit_side")
            return False

    main_stream = SimpleNamespace(wait_stream=Mock(side_effect=lambda _: events.append("main_wait_side")))
    side_stream = SimpleNamespace(wait_stream=Mock(side_effect=lambda _: events.append("side_wait_main")))
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main_stream)
    monkeypatch.setattr(torch.npu, "stream", lambda _: DummyStreamCtx())
    monkeypatch.setattr(qsa, "attention_calculation_stream", lambda: side_stream)

    impl = qsa.AscendQSAImpl(2, 4, 0.5, 1, "int8")
    impl.do_kv_cache_update = Mock(side_effect=lambda *a, **kw: events.append("kv_store"))
    caches = (
        torch.zeros(2, 4, 1, 4, dtype=torch.int8),
        torch.zeros(2, 4, 1, 4, dtype=torch.int8),
        torch.zeros(2, 1, 4),
    )
    v_scale, slots = torch.ones(1, 4), torch.arange(3, dtype=torch.int64)
    cur_k, cur_v = torch.ones(3, 1, 4, dtype=torch.bfloat16), torch.ones(3, 1, 4, dtype=torch.bfloat16)
    for tensor in (*caches, v_scale, cur_k, cur_v, slots):
        monkeypatch.setattr(tensor, "record_stream", lambda s, t=tensor: recorded.append((t, s)))

    layer = SimpleNamespace(
        qsa_kv_format=qsa.QSAKVCacheFormat.INT8_C8,
        fa_v=SimpleNamespace(scale=v_scale),
        topk_indices_buffer=torch.zeros(4, 6, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=12, compress_ratio=4, skip_topk=False),
    )
    plan = qsa.QSARequestPlan(
        requests=(SimpleNamespace(request_index=0, query_start=0, query_end=3, is_prefill=True),),
        union_batches=(SimpleNamespace(query_start=0, query_end=3, query_starts=(0, 3), request_indices=(0,)),),
        decode_spans=(),
        prepared_union_batches=(object(),),
        covered_rows=3,
    )
    layout = SimpleNamespace(
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        request_plan=plan,
        pages=torch.tensor([0], dtype=torch.int64),
        current_destinations=torch.arange(3, dtype=torch.int64),
        restore_indices=None,
    )
    bf16_page = torch.zeros(1, 4, 1, 4, dtype=torch.bfloat16)
    monkeypatch.setattr(qsa, "_prepare_step_union_layout", lambda *a, **kw: layout)
    monkeypatch.setattr(
        qsa,
        "materialize_prepared_pages",
        lambda *a, **kw: (events.append("materialize") or bf16_page, bf16_page),
    )

    def fake_dispatch(*args, on_before_gbsa=None, allow_separate_result=False):
        events.append("union_sparse_gen")
        if mode != "untriggered_callback" and on_before_gbsa is not None:
            on_before_gbsa()
        events.append("gbsa")
        if mode == "exception":
            raise RuntimeError("boom")
        assert allow_separate_result is True
        return torch.full((3, 2, 4), 2.0, dtype=torch.bfloat16)

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", fake_dispatch)
    meta = SimpleNamespace(
        num_actual_tokens=3, qsa_request_plan=plan, block_table=layout.block_table, slot_mapping=slots
    )
    output = torch.full((4, 2, 4), 99.0, dtype=torch.bfloat16)
    run_forward = lambda: impl.forward(
        layer,
        torch.zeros(4, 2, 4, dtype=torch.bfloat16),
        caches,
        meta,
        output,
        token_to_req=torch.zeros(4, dtype=torch.int32),
        logical_positions=torch.arange(4, dtype=torch.int64),
        seq_lens=torch.tensor([3], dtype=torch.int32),
        current_kv=(cur_k, cur_v),
        defer_c8_kv_store=True,
        gate_out=torch.zeros(4, 2, 4, dtype=torch.bfloat16),
    )
    expected = [
        "materialize",
        "union_sparse_gen",
        "side_wait_main",
        "enter_side",
        "kv_store",
        "exit_side",
        "gbsa",
        "main_wait_side",
    ]
    if mode == "exception":
        with pytest.raises(RuntimeError, match="boom"):
            run_forward()
        assert events == expected
        return
    ret = run_forward()
    assert events == (expected if mode == "normal" else ["materialize", "union_sparse_gen", "gbsa", "kv_store"])
    if mode == "normal":
        assert len(recorded) == 7
    torch.testing.assert_close(ret, torch.ones(3, 2, 4, dtype=torch.bfloat16))
    torch.testing.assert_close(output[:3], torch.ones(3, 2, 4, dtype=torch.bfloat16))
    torch.testing.assert_close(output[3:], torch.zeros(1, 2, 4, dtype=torch.bfloat16))


def test_contiguous_union_blocks_and_broadcast_union_inputs():
    buf = torch.arange(4 * 515, dtype=torch.int32).reshape(4, 515)
    layer = SimpleNamespace(topk_indices_buffer=buf, indexer=SimpleNamespace(token_topk=2048, compress_ratio=4))
    contig_512 = qsa._compact_qsa_indices(layer, 3, contiguous_blocks=True)
    strided_515 = qsa._compact_qsa_indices(layer, 3, contiguous_blocks=False)
    assert contig_512.shape == (3, 512) and contig_512.is_contiguous() and contig_512.data_ptr() == buf.data_ptr()
    table = torch.zeros((1, 8), dtype=torch.int32)
    assert uses_request_superset_pages(contig_512, table, 8) == uses_request_superset_pages(strided_515, table, 8)

    inputs = (
        torch.arange(12, dtype=torch.int32).reshape(1, 3, 4),
        torch.arange(3, dtype=torch.int32).reshape(1, 3),
        torch.arange(24, dtype=torch.int32).reshape(1, 3, 8),
    )
    for out_t, in_t in zip(broadcast_union_inputs(inputs, 2), inputs):
        assert torch.equal(out_t, in_t.expand(2, *in_t.shape[1:]).contiguous())
    assert broadcast_union_inputs(inputs, 1) == inputs


@pytest.mark.parametrize("mode", ["decode", "skip_topk", "union_prefill"])
def test_c8_fused_prepare_and_post_qli_dispatch(monkeypatch, mode):
    events: list[str] = []
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.layers.0.self_attn"
    layer.qsa_kv_format = qsa.QSAKVCacheFormat.INT8_C8
    layer.hisparse_cache = None
    layer.num_heads, layer.num_kv_heads, layer.head_dim = 16, 2, 256
    layer.q_size, layer.kv_size = 4096, 512
    layer.q_norm = SimpleNamespace(weight=torch.zeros(256, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.k_norm = SimpleNamespace(weight=torch.zeros(256, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.rotary_emb = SimpleNamespace(
        mrope_section=[11, 11, 10],
        rotary_dim=64,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(16, 64, dtype=torch.bfloat16),
    )
    layer.fa_v = SimpleNamespace(scale=torch.ones(2, 256))
    layer.c8_p_scale = torch.tensor([127.0])
    layer.kv_cache = (
        torch.zeros(2, 128, 2, 256, dtype=torch.int8),
        torch.zeros(2, 128, 2, 256, dtype=torch.int8),
        torch.zeros(2, 2, 128, 1),
    )
    rows = 4
    layer.topk_indices_buffer = torch.full((rows, 515), -1, dtype=torch.int32)

    idx = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(idx)
    idx.qsa_indexer_format = qsa.QSAIndexerFormat.INT8_DYNAMIC
    idx.hisparse_enabled = False
    idx.index_n_heads, idx.index_kv_heads, idx.index_head_dim = 4, 1, 128
    idx.token_topk, idx.compress_ratio = 2048, 4
    idx.skip_topk = mode == "skip_topk"
    idx.q_layernorm = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    idx.k_layernorm = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    idx.raw_key_cache = SimpleNamespace(
        prefix="raw",
        key_cache=torch.zeros(2, 4, 1, 128, dtype=torch.bfloat16),
        rope_position_cache=torch.zeros(2, 4, 1, 3, dtype=torch.int64),
    )
    idx.compressed_key_cache = SimpleNamespace(
        prefix="comp",
        kv_cache=torch.zeros(2, 32, 1, 132, dtype=torch.int8),
    )
    layer.indexer = idx
    layer.impl = qsa.AscendQSAImpl(16, 256, 1.0 / 16.0, 2, "auto")

    plan = (
        qsa.QSARequestPlan(
            requests=(SimpleNamespace(request_index=0, query_start=0, query_end=rows, is_prefill=True),),
            union_batches=(SimpleNamespace(query_start=0, query_end=rows, query_starts=(0, rows), request_indices=(0,)),),
            decode_spans=(),
            prepared_union_batches=(object(),),
            covered_rows=rows,
        )
        if mode == "union_prefill"
        else None
    )
    main_meta = SimpleNamespace(
        num_actual_tokens=rows,
        slot_mapping=torch.arange(rows, dtype=torch.int64),
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        qsa_request_plan=plan,
    )
    side_meta = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=torch.ones(1, 1, dtype=torch.int32),
        slot_mapping=torch.arange(rows, dtype=torch.int64),
        token_to_req=torch.zeros(rows, dtype=torch.int32),
        logical_positions=torch.arange(rows, dtype=torch.int64),
        seq_lens=torch.tensor([rows], dtype=torch.int32),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
    )
    comp_meta = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        slot_mapping=torch.tensor([-1, -1, -1, 0], dtype=torch.int64),
        token_to_req=side_meta.token_to_req,
        logical_positions=side_meta.logical_positions,
        seq_lens=side_meta.seq_lens,
        query_start_loc=side_meta.query_start_loc,
        k_work_metadata=torch.tensor([[0, 0]], dtype=torch.int32),
    )
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda _: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={layer.layer_name: main_meta, "raw": side_meta, "comp": comp_meta}
        ),
    )
    monkeypatch.setattr(qsa, "can_run_qsa_c8_prepare", lambda *a, **kw: True)
    monkeypatch.setattr(qsa, "request_batched_decode_width", lambda *_: 1)

    c8_q_pair = (torch.zeros(rows, 16, 256, dtype=torch.int8), torch.ones(rows, 16))
    qli_tuple = (
        torch.zeros(rows, 4, 128, dtype=torch.int8),
        torch.ones(rows, 4, dtype=torch.float16),
        torch.ones(rows, 4, dtype=torch.float16),
    )
    raw_groups = torch.zeros(rows, 512, dtype=torch.int32)

    def fake_prepare(proj, **kw):
        events.append("qsa_c8_prepare")
        is_dec = mode != "union_prefill"
        assert kw["write_bf16_qkv"] is (not is_dec)
        assert kw["fuse_main_c8_query"] is is_dec
        assert kw["fuse_qli_query"] is (mode != "skip_topk")
        assert (kw["main_key_cache"] is not None) is is_dec
        q_bf16 = None if is_dec else torch.zeros(rows, 4096, dtype=torch.bfloat16)
        kv_bf16 = None if is_dec else torch.zeros(rows, 2, 512, dtype=torch.bfloat16)
        return q_bf16, kv_bf16, (c8_q_pair if is_dec else None), (None if mode == "skip_topk" else qli_tuple)

    def fake_qli(q_in, cache, meta, topk, ratio, out, **kw):
        events.append("qli_v2")
        assert kw["prequantized_qli_query"] is qli_tuple
        if mode == "decode":
            assert kw["return_raw_groups"] is True
            return raw_groups
        assert kw["return_raw_groups"] is False
        return out

    monkeypatch.setattr(qsa, "qsa_c8_prepare", fake_prepare)
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens_lightning_v2", fake_qli)
    layer.impl.do_kv_cache_update = Mock(side_effect=lambda *a, **kw: events.append("do_kv_update"))
    monkeypatch.setattr(
        qsa,
        "qsa_int8_c8_attention",
        lambda *a, **kw: (
            events.append("c8_gbsa")
            or (
                kw["prequantized_c8_query"] is c8_q_pair
                and kw["raw_qli_groups"] is (raw_groups if mode == "decode" else None)
            )
            or (_ for _ in ()).throw(AssertionError("unexpected c8_gbsa kwargs"))
        )
        and a[8].zero_(),
    )
    if mode == "union_prefill":
        monkeypatch.setattr(
            qsa,
            "_prepare_step_union_layout",
            lambda *a, **kw: SimpleNamespace(
                block_table=main_meta.block_table,
                request_plan=plan,
                pages=torch.zeros(1, dtype=torch.int64),
                current_destinations=torch.arange(rows, dtype=torch.int64),
                restore_indices=None,
            ),
        )
        monkeypatch.setattr(
            qsa,
            "materialize_prepared_pages",
            lambda *a, **kw: (
                torch.zeros(1, 128, 2, 256, dtype=torch.bfloat16),
                torch.zeros(1, 128, 2, 256, dtype=torch.bfloat16),
            ),
        )
        monkeypatch.setattr(
            qsa,
            "dispatch_qsa_attention",
            lambda *a, **kw: events.append("union_gbsa") or torch.zeros(rows, 16, 256, dtype=torch.bfloat16),
        )

    proj = torch.zeros(rows, 2 * 4096 + 2 * 512 + 512 + 128, dtype=torch.bfloat16)
    out = torch.empty(rows, 16, 256, dtype=torch.bfloat16)
    gate = torch.zeros(rows, 16, 256, dtype=torch.bfloat16)
    layer._run_qsa(torch.zeros(rows, 8), torch.arange(rows), None, None, None, out, gate=gate, fused_projection=proj)

    if mode == "decode":
        assert events == ["qsa_c8_prepare", "qli_v2", "c8_gbsa"]
    elif mode == "skip_topk":
        assert events == ["qsa_c8_prepare", "c8_gbsa"]
    else:
        assert events == ["qsa_c8_prepare", "qli_v2", "do_kv_update", "union_gbsa"]

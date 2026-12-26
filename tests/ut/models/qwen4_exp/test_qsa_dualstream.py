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

from vllm_ascend.models.qwen4_exp import attention_dispatch, qsa
from vllm_ascend.ops.triton.qwen4_exp.broadcast_union_inputs import broadcast_union_inputs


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


@pytest.mark.parametrize("cache_dtype,planar", [("auto", False), ("mxfp8", True)])
def test_joint_projection_selects_kv_layout(monkeypatch, cache_dtype, planar):
    layer = Mock(kv_cache_dtype=cache_dtype, _write_index_payload=not planar)
    layer.rotary_emb.mrope_section = [11, 11, 10]
    dispatch = Mock()
    monkeypatch.setattr(
        torch.ops.vllm, "triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out", dispatch, raising=False
    )
    qsa.AscendQwen4ExpQSAAttention._project_qkv_indexer_gate(
        layer, torch.empty(2, 8), torch.arange(2), torch.empty(2, 4)
    )
    assert dispatch.call_args.kwargs["planar_kv"] is planar
    assert dispatch.call_args.kwargs["write_index_payload"] is not planar


@pytest.mark.parametrize(
    "dtype,strided,rotary_layout,c8",
    [
        (torch.bfloat16, False, "text", False),
        (torch.bfloat16, False, "noninterleaved", False),
        (torch.bfloat16, False, "interleaved", False),
        (torch.bfloat16, True, "interleaved", False),
        (torch.float16, False, "interleaved", False),
        (torch.float16, True, "interleaved", False),
        (torch.bfloat16, False, "text", True),
    ],
)
def test_constructed_merged_projection_fallback_matches_separate_weights(
    monkeypatch, dtype, strided, rotary_layout, c8
):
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
        self.indexer.raw_key_cache = SimpleNamespace()
        self.indexer.compressed_key_cache = SimpleNamespace()
        self.impl = SimpleNamespace()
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
    if c8:
        config.model_config = SimpleNamespace(dtype=dtype)
        monkeypatch.setattr(qsa, "MXFP8_HEAD_DIM", 2)
        monkeypatch.setattr(qsa, "resolve_qsa_kv_cache_format", lambda *a, **kw: qsa.QSAKVCacheFormat.MXFP8_C8)
        monkeypatch.setattr(qsa, "resolve_qsa_indexer_format", lambda *a, **kw: qsa.QSAIndexerFormat.FP8_E4M3)
        monkeypatch.setattr(qsa, "validate_qsa_format_hardware_support", lambda *a: None)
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
    if c8:
        # Compare projection outputs before the NPU-only cache quantizer.
        def store_c8(owner, key, value, cache, slots):
            assert owner.qsa_kv_format is qsa.QSAKVCacheFormat.MXFP8_C8
            store(cache[0], slots, key)
            store(cache[1], slots, value)

        layer.impl.do_kv_cache_update = store_c8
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


def test_union_direct_output_gate_and_broadcast_union_inputs(monkeypatch):
    """Verify Union direct output gating without copy and multi-KV-head sparse input replication."""
    impl = qsa.AscendQSAImpl(2, 4, 0.5, 1, "int8")
    caches = (
        torch.zeros(1, 4, 1, 4, dtype=torch.int8),
        torch.zeros(1, 4, 1, 4, dtype=torch.int8),
        torch.ones(1, 1, 4, 1),
    )
    v_scale, slots = torch.ones(1, 4), torch.arange(3, dtype=torch.int64)
    cur_k, cur_v = torch.ones(3, 1, 4, dtype=torch.bfloat16), torch.ones(3, 1, 4, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        qsa_kv_format=qsa.QSAKVCacheFormat.INT8_C8,
        fa_v=SimpleNamespace(scale=v_scale),
        topk_indices_buffer=torch.zeros(4, 6, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=12, compress_ratio=4, skip_topk=False),
    )
    plan = SimpleNamespace(
        requests=(attention_dispatch.QSARequest(request_index=0, query_start=0, query_end=3, is_prefill=True),),
        union_batches=(
            attention_dispatch.QSAUnionBatch(query_start=0, query_end=3, query_starts=(0, 3), request_indices=(0,)),
        ),
        decode_spans=(),
        prepared_union_batches=(SimpleNamespace(),),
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
    monkeypatch.setattr(qsa, "materialize_prepared_pages", lambda *a, **kw: (bf16_page, bf16_page))

    def fake_dispatch(*args, allow_separate_result=False):
        assert allow_separate_result is True
        return torch.full((3, 2, 4), 2.0, dtype=torch.bfloat16)

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", fake_dispatch)
    meta = SimpleNamespace(
        num_actual_tokens=3, qsa_request_plan=plan, block_table=layout.block_table, slot_mapping=slots
    )
    output = torch.full((4, 2, 4), 99.0, dtype=torch.bfloat16)
    ret = impl.forward(
        layer,
        torch.zeros(4, 2, 4, dtype=torch.bfloat16),
        caches,
        meta,
        output,
        token_to_req=torch.zeros(4, dtype=torch.int32),
        logical_positions=torch.arange(4, dtype=torch.int64),
        seq_lens=torch.tensor([3], dtype=torch.int32),
        current_kv=(cur_k, cur_v),
        gate_out=torch.zeros(4, 2, 4, dtype=torch.bfloat16),
    )
    torch.testing.assert_close(ret, torch.ones(3, 2, 4, dtype=torch.bfloat16))
    torch.testing.assert_close(output[:3], torch.ones(3, 2, 4, dtype=torch.bfloat16))
    torch.testing.assert_close(output[3:], torch.zeros(1, 2, 4, dtype=torch.bfloat16))

    inputs = (
        torch.arange(12, dtype=torch.int32).reshape(1, 3, 4),
        torch.arange(3, dtype=torch.int32).reshape(1, 3),
        torch.arange(24, dtype=torch.int32).reshape(1, 3, 8),
    )
    for out_t, in_t in zip(broadcast_union_inputs(inputs, 2), inputs):
        assert torch.equal(out_t, in_t.expand(2, *in_t.shape[1:]).contiguous())
    assert broadcast_union_inputs(inputs, 1) == inputs


@pytest.mark.parametrize("mode", ["decode", "skip_topk", "union_prefill"])
def test_int8_c8_fused_prepare_dispatches_single_kernel_and_skips_redundant_updates(monkeypatch, mode):
    """Verify _run_qsa routes INT8 C8 prefill/decode through try_qsa_c8_prepare with inline KV cache updates."""
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name, layer.num_heads, layer.num_kv_heads, layer.head_dim = "layers.0", 2, 1, 256
    layer.qsa_kv_format, layer.hisparse_cache, layer.q_rot, layer.o_rot = qsa.QSAKVCacheFormat.INT8_C8, None, None, None
    layer.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))
    layer.rotary_emb = SimpleNamespace(
        rotary_dim=64,
        is_neox_style=True,
        mrope_interleaved=True,
        mrope_section=[11, 11, 10],
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(16, 64, dtype=torch.bfloat16),
    )
    w256 = SimpleNamespace(weight=torch.zeros(256, dtype=torch.bfloat16), variance_epsilon=1e-6)
    w128 = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.q_norm = layer.k_norm = w256
    layer.fa_v = SimpleNamespace(scale=torch.ones(1, 256))
    layer.kv_cache = (
        torch.zeros(1, 128, 1, 256, dtype=torch.int8),
        torch.zeros(1, 128, 1, 256, dtype=torch.int8),
        torch.zeros(1, 1, 128, 1),
    )
    layer.topk_indices_buffer = torch.full((2, 515), 3, dtype=torch.int32)

    idx = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(idx)
    idx.qsa_indexer_format = qsa.QSAIndexerFormat.INT8_DYNAMIC
    idx.index_n_heads, idx.index_kv_heads, idx.index_head_dim = 4, 1, 128
    idx.token_topk, idx.compress_ratio, idx.skip_topk = 2048, 4, mode == "skip_topk"
    idx.q_layernorm = idx.k_layernorm = w128
    idx.raw_key_cache = SimpleNamespace(
        prefix="raw",
        key_cache=torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16),
        rope_position_cache=torch.zeros(1, 4, 1, 3, dtype=torch.int64),
    )
    idx.compressed_key_cache = SimpleNamespace(prefix="comp", kv_cache=torch.zeros(1, 32, 1, 132, dtype=torch.int8))
    select_mock = Mock(side_effect=lambda q_in, meta, out, **kw: out)
    monkeypatch.setattr(idx, "_update_and_compress", Mock(side_effect=AssertionError("duplicate _update_and_compress")))
    monkeypatch.setattr(idx, "_select", select_mock)
    layer.indexer = idx

    impl = qsa.AscendQSAImpl(2, 256, 1.0, 1, "int8")
    kv_store_mock = Mock(side_effect=AssertionError("duplicate store_qsa_c8_kv_rows"))
    monkeypatch.setattr(qsa, "store_qsa_c8_kv_rows", kv_store_mock)
    attended: dict[str, object] = {}
    monkeypatch.setattr(impl, "_dispatch_qsa", lambda *a, **kw: attended.update(kw) or a[4])
    layer.impl = impl

    plan = (
        SimpleNamespace(decode_spans=(), union_batches=(object(),), covered_rows=2) if mode == "union_prefill" else None
    )
    side = SimpleNamespace(
        num_actual_tokens=2,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        slot_mapping=torch.arange(2, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        logical_positions=torch.arange(2, dtype=torch.int64),
        token_to_req=torch.zeros(2, dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        k_work_metadata=torch.zeros(1, 2, dtype=torch.int32),
    )
    main_meta = SimpleNamespace(
        num_actual_tokens=2, slot_mapping=side.slot_mapping, block_table=side.block_table, qsa_request_plan=plan
    )
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda *_: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"layers.0": main_meta, "raw": side, "comp": side}),
    )
    c8_q = (torch.ones(2, 2, 256, dtype=torch.int8), torch.ones(2, 2))
    qli_q = (
        torch.ones(2, 4, 128, dtype=torch.int8),
        torch.ones(2, 4, dtype=torch.float16),
        torch.ones(2, 4, dtype=torch.float16),
    )
    prep_mock = Mock(
        side_effect=lambda *a, **kw: (
            (torch.ones(2, 512, dtype=torch.bfloat16), torch.ones(2, 2, 256, dtype=torch.bfloat16), None, qli_q)
            if kw["write_bf16_qkv"]
            else (None, None, c8_q, qli_q if kw["fuse_qli_query"] else None)
        )
    )
    monkeypatch.setattr(qsa, "try_qsa_c8_prepare", prep_mock)

    layer._run_qsa(
        torch.zeros(2, 16, dtype=torch.bfloat16),
        torch.zeros(3, 2, dtype=torch.int64),
        None,
        None,
        None,
        torch.zeros(2, 2, 256, dtype=torch.bfloat16),
        gate=torch.zeros(2, 2, 256, dtype=torch.bfloat16),
        fused_projection=torch.zeros(2, 2176, dtype=torch.bfloat16),
    )
    prep_mock.assert_called_once()
    kv_store_mock.assert_not_called()
    assert prep_mock.call_args.kwargs["main_key_cache"] is layer.kv_cache[0]
    if mode == "union_prefill":
        assert prep_mock.call_args.kwargs["write_bf16_qkv"] is True
        assert prep_mock.call_args.kwargs["fuse_main_c8_query"] is False
        assert attended.get("prequantized_c8_query") is None
        assert select_mock.call_args.kwargs["prequantized_qli_query"] is qli_q
    else:
        assert prep_mock.call_args.kwargs["write_bf16_qkv"] is False
        assert prep_mock.call_args.kwargs["fuse_main_c8_query"] is True
        assert attended["prequantized_c8_query"] is c8_q
        assert select_mock.call_count == int(mode != "skip_topk")

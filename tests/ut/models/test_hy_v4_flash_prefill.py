# SPDX-License-Identifier: Apache-2.0
"""Prefill numerical behavior, launch eligibility and projection reuse."""

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.models.hy_v4_flash import attention, attention_backend, attention_metadata
from vllm_ascend.models.hy_v4_flash import config as hy4_config
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import cache as hy4_cache


@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("table_size", [2, 3])
def test_banded_c8_reader_uses_runtime_page_size(monkeypatch, block_size, table_size):
    device = SimpleNamespace(type="npu")
    cache = SimpleNamespace(
        device=device,
        dtype=torch.uint8,
        shape=(5 * block_size, attention_ops.C8_ROW_BYTES + 32),
        is_contiguous=lambda: True,
        storage_offset=lambda: 0,
    )
    table = SimpleNamespace(
        device=device, dtype=torch.int32, ndim=1, is_contiguous=lambda: True, numel=lambda: table_size
    )
    seq_len = 2 * block_size + 17
    packed = torch.zeros((table_size, block_size, attention_ops.C8_ROW_BYTES), dtype=torch.uint8)
    direct = (torch.empty(0), torch.empty(0))

    def read(rows, pages, size, count):
        assert rows is cache and pages is table
        assert (size, count) == (block_size, seq_len)
        assert table_size == 3
        return direct

    def fallback(rows, pages, size, count):
        assert rows is cache and pages is table
        assert (size, count) == (block_size, 3)
        assert table_size == 2
        return packed

    monkeypatch.setattr(attention_ops, "HAS_TRITON", True)
    monkeypatch.setattr(hy4_cache, "read_c8_banded", read)
    monkeypatch.setattr(attention_ops, "_pack_c8_pages", fallback)
    result = attention_ops._prepare_banded_c8(cache, table, block_size, seq_len)
    if table_size == 3:
        assert result is direct
    else:
        key, value = result
        assert key.shape == (2 * block_size, 576)
        assert value.shape == (2 * block_size, 512)


@pytest.mark.parametrize("full_graph", [False, True])
def test_fallback_cache_write_preserves_reserved_row_for_padding(full_graph):
    cache = torch.tensor([[10.0, 11.0], [12.0, 13.0], [14.0, 15.0]])
    layer = SimpleNamespace(
        fuse_c8_write=False,
        cache_width=2,
        indexer=None,
        _pack_kv=lambda kv, rope: torch.cat((kv, rope), dim=-1),
    )
    meta = SimpleNamespace(slot_mapping=torch.tensor([-1, 2, -1]))
    values = torch.arange(3, dtype=cache.dtype).reshape(-1, 1)

    attention.AscendHYV4FlashAttention._write_cache_rows(
        layer, cache, meta, None, values, values + 1, None, 3, full_graph=full_graph
    )

    torch.testing.assert_close(cache, torch.tensor([[10.0, 11.0], [12.0, 13.0], [1.0, 2.0]]))


@pytest.mark.parametrize("other_layer_first", [False, True])
def test_prefill_attention_uses_current_layer_metadata(monkeypatch, other_layer_first):
    layer_name = "layers.8.attn"
    metadata = attention.FlashAttentionMetadata((0, 2), (2,), torch.empty(0), torch.empty(0), prefill_reqs=(True,))
    entries = [(layer_name, metadata), ("other.attn", SimpleNamespace())]
    if other_layer_first:
        entries.reverse()
    context = SimpleNamespace(attn_metadata=dict(entries))
    monkeypatch.setattr(attention_metadata, "get_forward_context", lambda: context)
    monkeypatch.setattr(attention_metadata, "is_forward_context_available", lambda: True)
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = layer_name
    layer.native_decode_attention = False
    layer.use_cann_prefill = True
    layer.use_eager_prefill_rotary = False
    layer.fuse_attn_output_gate = False
    layer.overlap_attn_output_gate = False
    layer.sequence_parallel_output = False
    layer.post_proj_norm = None
    layer.local_heads = 1
    layer.latent_dim = layer.nope_dim = layer.rope_dim = layer.v_dim = 2
    layer._project_query = lambda hidden: (hidden, hidden)
    layer.kv_a_proj_with_mqa = lambda hidden: (hidden,)
    layer.kv_a_layernorm = lambda kv: kv
    layer._rotate_qk = lambda positions, q, k: (q, k)
    layer._project_output_gate = lambda hidden, fuse: hidden[:, :2]
    layer.o_proj = lambda output: (output,)

    def forward_paged(*args, reuse_prefill_output=False):
        assert reuse_prefill_output
        return torch.full_like(args[-1], 3)

    layer._forward_paged = forward_paged
    output = layer(torch.arange(2), torch.ones(2, 4))
    torch.testing.assert_close(output, torch.full((2, 2), 3.0))


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(
    ("query_lengths", "is_prefilling", "precise_decode", "expect_reuse"),
    [
        ((33, 35), (True, True), False, True),
        ((16, 7), (True, True), False, False),
        ((6, 6), (False, False), True, False),
        ((33, 35), (True, False), False, True),
        ((33, 35), (False, False), False, False),
        ((33, 35), None, False, False),
    ],
    ids=["prefill", "short-prefill", "verify", "mixed", "decode", "unknown"],
)
def test_prefill_history_reuse_preserves_candidates_and_outputs(
    sparse, query_lengths, is_prefilling, precise_decode, expect_reuse
):
    generator = torch.Generator().manual_seed(1024)
    heads, latent, rope, block_size = 2, 512, 64, 8
    seq_lens = (33, 79)
    starts = (0, query_lengths[0], sum(query_lengths))
    model = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(model)
    model.window = 8
    model.ops = attention.triton_ops
    model.use_cann_prefill = False
    model.use_pd_decode = False
    model.fuse_c8_prefill_window = False
    model.use_eager_prefill_fusions = False
    model.latent_dim = latent
    model.kv_width = latent + rope
    model.kv_storage_width = 656
    model.use_fp8_cache = True
    model.batch_verify_attention = False
    model.incremental_index_pool = False
    model.scale = 576**-0.5
    model.learnable_sink_param = torch.randn(heads, generator=generator)
    model.indexer = None
    if sparse:
        keys = torch.randn(20, 128, generator=generator)
        index_query = torch.randn(starts[-1], heads, 128, generator=generator)
        index_weight = torch.randn(starts[-1], heads, generator=generator)
        model.indexer = SimpleNamespace(
            ratio=4,
            budget=2,
            encode_queries=lambda *args: (index_query, index_weight),
            encode_keys=lambda raw, pos: keys[: raw.shape[0] // 4],
        )
        model._read_index_rows = lambda cache, table, size, history, ndim: (
            torch.zeros(history.numel(), 128),
            history,
        )
    # Each request has its own permuted physical pages. Include unused sidecar
    # bytes so a read cannot accidentally assume the 656-byte payload stride.
    pages = torch.randperm(20, generator=generator).reshape(2, 10)
    rows = pages.numel() * block_size
    payload = torch.randn(rows, latent, generator=generator).to(torch.float8_e4m3fn)
    rotary = torch.randn(rows, rope, generator=generator).bfloat16()
    scales = torch.rand(rows, 4, generator=generator) + 0.01
    packed = pack_c8_components(payload, rotary, scales)
    cache = torch.zeros(rows, 1024, dtype=torch.uint8)
    cache[:, :656] = packed
    query = torch.randn(starts[-1], heads, latent + rope, generator=generator).bfloat16()
    weight = torch.randn(heads, latent, 4, generator=generator).bfloat16()
    builder = attention.FlashMetadataBuilder.__new__(attention.FlashMetadataBuilder)
    builder.precise_decode = precise_decode
    metadata = builder.build(
        0,
        SimpleNamespace(
            num_reqs=len(seq_lens),
            seq_lens_cpu=torch.tensor(seq_lens),
            query_start_loc_cpu=torch.tensor(starts),
            query_start_loc=torch.tensor(starts),
            is_prefilling=torch.tensor(is_prefilling) if is_prefilling is not None else None,
            block_table_tensor=pages,
            slot_mapping=torch.empty(0, dtype=torch.long),
        ),
    )
    outputs, snapshots, reads = [], [], []
    gather = model._gather_attention_rows
    for prefill_metadata in (replace(metadata, prefill_reqs=()), metadata):
        model.topk_snapshot = torch.full((starts[-1], 80), -1, dtype=torch.int64)
        count: list[int] = []

        def recorded_gather(*args, recorded=count, **kwargs):
            recorded.append(args[3].numel())
            return gather(*args, **kwargs)

        model._gather_attention_rows = recorded_gather
        out = torch.empty(starts[-1], heads * 4, dtype=torch.bfloat16)
        attention_backend._attend_eager(
            model, prefill_metadata, cache, block_size, query, query, torch.arange(starts[-1]), query, weight, out
        )
        outputs.append(out)
        snapshots.append(model.topk_snapshot.clone())
        reads.append(count)
    torch.testing.assert_close(snapshots[0], snapshots[1], atol=0, rtol=0)
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    if expect_reuse and not sparse:
        if is_prefilling and all(is_prefilling):
            assert len(reads[1]) == len(seq_lens)
        assert len(reads[1]) < len(reads[0])
        assert sum(reads[1]) < sum(reads[0])
    else:
        assert reads[0] == reads[1]


@pytest.mark.parametrize(
    ("role", "prefill"),
    [(None, False), ("kv_both", False), ("kv_consumer", False), ("kv_producer", True)],
)
def test_hy4_operator_role(role, prefill):
    transfer = None if role is None else SimpleNamespace(kv_role=role)
    config = SimpleNamespace(kv_transfer_config=transfer)
    assert attention.uses_prefill_ops(config) is prefill


@pytest.mark.parametrize(
    ("role", "model_type", "eager", "speculative", "has_triton", "is_950", "expected"),
    [
        ("kv_producer", "hy_v4_flash", True, False, True, True, True),
        ("kv_consumer", "hy_v4_flash", True, False, True, True, False),
        ("kv_producer", "hy_v4", True, False, True, True, False),
        ("kv_producer", "hy_v4_flash", False, False, True, True, False),
        ("kv_producer", "hy_v4_flash", True, True, True, True, False),
        ("kv_producer", "hy_v4_flash", True, False, False, True, False),
        ("kv_producer", "hy_v4_flash", True, False, True, False, False),
    ],
)
def test_hy4_eager_prefill_fusions_follow_runtime_conditions(
    monkeypatch, role, model_type, eager, speculative, has_triton, is_950, expected
):
    monkeypatch.setattr(hy4_config, "HAS_TRITON", has_triton)
    monkeypatch.setattr(hy4_config, "is_950", lambda: is_950)
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type), enforce_eager=eager),
        speculative_config=object() if speculative else None,
    )
    assert hy4_config.uses_eager_prefill_fusions(config) is expected


@pytest.mark.parametrize("heads", [16, 32, 64])
def test_banded_head_groups_preserve_sink_and_head_order(monkeypatch, heads):
    generator = torch.Generator().manual_seed(41)
    query = torch.randn(3, heads, 576, generator=generator)
    key = torch.randn(5, 576, generator=generator)
    value = key[:, :512].contiguous()
    sink = torch.linspace(-3, 3, heads)
    scale = 576**-0.5
    calls = []

    def window_logits(q, k):
        scores = torch.einsum("qhd,kd->hqk", q, k) * scale
        relative = torch.arange(5) - torch.arange(2, 5)[:, None]
        return scores.masked_fill((relative > 0) | (relative < -2), -torch.inf)

    def with_sink(scores, sink_logits):
        extra = sink_logits[:, None, None].expand(-1, scores.size(1), 1)
        return torch.cat((scores, extra), dim=-1).softmax(-1)[..., :-1]

    def fusion(q, k, v, num_heads, layout, **options):
        calls.append(num_heads)
        assert layout == "BSND" and num_heads == 16 and options["pre_tockens"] == 2
        scores = window_logits(q[0], k[0, :, 0])
        probabilities = scores.softmax(-1) if options["sink"] is None else with_sink(scores, options["sink"])
        context = torch.einsum("hqk,kd->qhd", probabilities, v[0, :, 0])
        maximum = scores.amax(-1, keepdim=True)
        denominator = (scores - maximum).exp().sum(-1, keepdim=True)
        return context[None], maximum[None], denominator[None]

    monkeypatch.setattr(attention_ops, "_prepare_banded_c8", lambda *args: (key, value))
    monkeypatch.setattr(attention_ops, "_band_mask", lambda *args: None)
    monkeypatch.setattr(torch.npu, "current_stream", lambda *args: SimpleNamespace(npu_stream=0))
    monkeypatch.setattr(attention_ops.torch_npu, "npu_fusion_attention", fusion)
    actual = attention_ops._attend_c8_banded(query, None, None, 64, len(key), sink, scale, window=3)
    expected = torch.einsum("hqk,kd->qhd", with_sink(window_logits(query, key), sink), value)
    torch.testing.assert_close(actual, expected)
    assert calls == [16] * (heads // 16)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("heads", [32, 64])
def test_banded_heads_use_native_call_with_sink_correction(monkeypatch, heads):
    if not attention_ops.HAS_TRITON or not torch.npu.get_device_name().startswith("Ascend950"):
        pytest.skip("requires the 950 Triton sink path")
    generator = torch.Generator().manual_seed(41)
    query = torch.randn(512, heads, 576, generator=generator, dtype=torch.bfloat16).npu()
    key = torch.randn(1024, 576, generator=generator, dtype=torch.bfloat16).npu()
    value = key[:, :512].contiguous()
    sink = torch.linspace(-4, 8, heads).npu()
    monkeypatch.setattr(attention_ops, "_prepare_banded_c8", lambda *args: (key, value))
    fusion = attention_ops.torch_npu.npu_fusion_attention
    calls = []

    def record_call(q, k, v, num_heads, layout, **options):
        calls.append(num_heads)
        assert options["sink"] is None
        return fusion(q, k, v, num_heads, layout, **options)

    monkeypatch.setattr(attention_ops.torch_npu, "npu_fusion_attention", record_call)
    args = (query, None, None, 64, len(key), sink, 576**-0.5, 512)
    actual = attention_ops._attend_c8_banded(*args)
    assert calls == [heads]
    calls.clear()
    monkeypatch.setattr(attention_ops, "HAS_TRITON", False)
    expected = attention_ops._attend_c8_banded(*args)
    assert calls == [16] * (heads // 16)
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.01)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
def test_split_window_sink_kernel_writes_each_head_slice():
    if not attention_ops.HAS_TRITON or not attention_ops.is_950():
        pytest.skip("requires the 950 Triton sink path")
    from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import _write_window_output

    tokens, heads = 35, 16
    generator = torch.Generator().manual_seed(19)
    context = torch.randn(tokens, 2 * heads, 512, generator=generator).to(torch.bfloat16).npu()
    maximum = torch.randn(1, heads, tokens, 8, generator=generator).npu()
    total = torch.rand(1, heads, tokens, 8, generator=generator).add_(0.25).npu()
    sink = torch.linspace(-3, 3, 2 * heads).npu()
    output = torch.empty_like(context)
    log_partition = (maximum[0, :, :, 0] + total[0, :, :, 0].log()).T
    for first in (0, heads):
        part = slice(first, first + heads)
        _write_window_output(context[:, part], maximum, total, sink, output, first)
        expected = context[:, part].float() * torch.sigmoid(log_partition - sink[part]).unsqueeze(-1)
        torch.testing.assert_close(output[:, part], expected.bfloat16(), atol=0.015625, rtol=0.0078125)


@pytest.mark.parametrize(
    "heads,queries,layout",
    [
        (8, 512, "BSND"),
        (16, 512, "BSND"),
        (16, 511, "PA_BSND"),
        (32, 512, "BSND"),
        (32, 511, "PA_BSND"),
    ],
)
def test_sparse_kv_preserves_logical_page_order(monkeypatch, heads, queries, layout):
    block_size, length = 64, 513
    row_bytes = attention_ops.C8_ROW_BYTES
    table = torch.arange(8, -1, -1, dtype=torch.int32)
    # A distinct byte per physical row exposes page reordering and last-page truncation.
    row_ids = torch.arange(9 * block_size).to(torch.uint8)
    cache = row_ids[:, None].expand(-1, row_bytes + 4).contiguous()
    expected = row_ids.view(-1, block_size)[table.long()].flatten()
    sink = torch.arange(heads, dtype=torch.float32)
    query = sink.to(torch.bfloat16).view(1, heads, 1).expand(queries, heads, 576).contiguous()
    selected = torch.zeros(queries, 2048, dtype=torch.int32)
    calls = []

    def sparse(q, key, value, indices, *args, **options):
        assert options["layout_kv"] == layout
        assert q.is_contiguous()
        head_values = q[..., 0].reshape(-1, q.size(-2))[0].float()
        torch.testing.assert_close(head_values, options["sinks"])
        calls.append((q.size(-2), key.data_ptr(), indices.data_ptr()))
        assert key.data_ptr() == value.data_ptr()
        actual = key.view(torch.uint8).reshape(-1, row_bytes)[:, 0]
        if layout == "BSND":
            assert "block_table" not in options
            torch.testing.assert_close(actual, expected[:length])
        else:
            assert options["block_table"].numel() == len(table)
            torch.testing.assert_close(actual, expected)
        return q[..., :1], None, None

    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(kv_quant_sparse_flash_attention=sparse))
    context = attention_ops.attend_c8_v2(query, cache, table, block_size, selected, length, sink, 1.0, compact_prefix=0)
    torch.testing.assert_close(context, query[..., :1])
    expected_heads = [16, 16] if heads == 32 else [heads]
    assert [call[0] for call in calls] == expected_heads
    assert len({call[1:] for call in calls}) == 1


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("heads", [32, 64])
def test_pack_prefill_attention_projections_with_tp1_heads(heads):
    if not attention_ops.HAS_TRITON or not attention_ops.is_950():
        pytest.skip("requires Ascend 950 Triton")
    from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import pack_attention_projections

    generator = torch.Generator().manual_seed(27)
    rows = 515
    query = torch.randn(rows, heads, 256, generator=generator, dtype=torch.bfloat16).npu()
    kv = torch.randn(rows, 576, generator=generator, dtype=torch.bfloat16).npu()
    q_nope, q_pe, latent, k_pe = pack_attention_projections(query, kv, 64)
    torch.testing.assert_close(q_nope, query[..., :192], atol=0, rtol=0)
    torch.testing.assert_close(q_pe, query[..., 192:].reshape(rows, -1), atol=0, rtol=0)
    torch.testing.assert_close(latent, kv[..., :512], atol=0, rtol=0)
    torch.testing.assert_close(k_pe, kv[..., 512:], atol=0, rtol=0)


@pytest.mark.parametrize(("kv_padding", "uses_shared_input"), [((4, 28), True), ((0, 32), False)])
def test_qkv_share_only_identically_padded_mx_input(monkeypatch, kv_padding, uses_shared_input):
    def make_projection(padding):
        scheme = object.__new__(attention.AscendW8A8MXFP8DynamicLinearMethod)
        scheme.group_size = 32
        scheme.dynamic_mx_quant_scale_alg = 0
        return SimpleNamespace(
            quant_method=SimpleNamespace(quant_method=scheme),
            mxfp8_tp_padding=padding,
            bias=None,
            weight=SimpleNamespace(device=torch.device("npu"), ndim=2, dtype=torch.float8_e4m3fn, shape=(64, 32)),
            weight_scale=SimpleNamespace(dtype=torch.uint8),
        )

    q = make_projection((4, 28))
    kv = make_projection(kv_padding)
    layer = SimpleNamespace(q_a_proj=q, kv_a_proj_with_mqa=kv)
    cls = attention.AscendHYV4FlashAttention
    packed, schemes = cls._prepare_prefill_input_projection(layer)
    assert packed is None
    if not uses_shared_input:
        assert schemes is None
        return

    layer._prefill_shared_input_schemes = schemes
    activation = object()
    seen = []

    def prepare(self, projection, hidden_states):
        seen.append(projection)
        return activation

    def apply(self, projection, prepared):
        assert prepared is activation
        return projection

    monkeypatch.setattr(attention.AscendW8A8MXFP8DynamicLinearMethod, "prepare_input_for_overlap", prepare)
    monkeypatch.setattr(attention.AscendW8A8MXFP8DynamicLinearMethod, "apply", apply)
    assert cls._project_prefill_shared_input(layer, torch.empty(8, 32)) == (q, kv)
    assert seen == [q]


def test_native_sparse_attention_uses_wide_groups_and_keeps_32_head_tail(monkeypatch):
    class NpuQuery(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu")

    monkeypatch.setattr(attention_ops, "is_950", lambda: True)
    monkeypatch.setattr(attention_ops, "BANDED_MAX_QUERIES", 512)
    lengths = []
    rows, heads, block_size = 513, 96, 64
    sink = torch.arange(heads, dtype=torch.float32)
    query = sink.to(torch.bfloat16).view(1, heads, 1).expand(rows, heads, 576).as_subclass(NpuQuery)
    table = torch.arange(9, dtype=torch.int32)
    selected = torch.zeros((rows, 2048), dtype=torch.int32)
    packed = torch.empty((9, block_size, attention_ops.C8_ROW_BYTES), dtype=torch.uint8)

    def sparse(q, key, value, indices, *args, **kwargs):
        assert kwargs["layout_kv"] == "BSND"
        q = q.as_subclass(torch.Tensor)
        assert q.shape[1] == indices.shape[1]
        torch.testing.assert_close(q[0, 0, :, 0].float(), kwargs["sinks"])
        lengths.append((q.shape[1], q.shape[2]))
        return q[..., :1], None, None

    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(kv_quant_sparse_flash_attention=sparse))
    result = attention_ops.attend_c8_v2(
        query, None, table, block_size, selected, rows, sink, 1.0, compact_prefix=0, packed_pages=packed
    )
    assert lengths == [(257, 64), (256, 64), (257, 32), (256, 32)]
    torch.testing.assert_close(result[..., 0].float(), sink.expand(rows, heads))


def test_eager_prefill_batch_uses_current_runner_buffers(monkeypatch):
    import numpy as np
    from vllm.config import CUDAGraphMode

    from vllm_ascend.models.hy_v4_flash import prefill
    from vllm_ascend.models.hy_v4_flash.model_state import FlashModelState

    state = FlashModelState.__new__(FlashModelState)
    state.kvpp_is_dummy_run = False
    state.num_new_sampled_tokens_per_step = 1
    state.model = SimpleNamespace(token_lookback_depth=2)
    positions = torch.arange(5)
    state.rope_state = SimpleNamespace(get_positions=lambda count: positions[:count])
    state.prefill_vocab_parameters = lambda: (7, 11)
    runner = SimpleNamespace(
        model_state=state,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        block_tables=SimpleNamespace(num_kv_cache_groups=2, cp_size=1),
        pcp_manager=None,
        dcp_size=1,
        input_buffers=object(),
        req_states=object(),
    )
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.NONE)
    req = SimpleNamespace(
        num_computed_prefill_tokens_np=np.array([3, 6]),
        prefill_len_np=np.array([8, 12]),
        num_scheduled_tokens=np.array([2, 3]),
        num_tokens=5,
    )
    fusion = prefill.FlashPrefill(2, torch.device("cpu"), torch.ones(5, dtype=torch.bool))
    assert not fusion.no_padding.any()
    assert fusion.logit_offsets.tolist() == [0, 1, 2] and fusion.local_positions.tolist() == [0, 0]
    mapping, starts = torch.tensor([1, 0]), torch.tensor([0, 2, 5])

    def prepare(buffers, requests, indices, offsets, **kwargs):
        assert buffers is runner.input_buffers and requests is runner.req_states
        assert indices is mapping and offsets is starts
        assert kwargs == dict(
            lookback_depth=2, tables=runner.block_tables, num_tokens=5, rope=state.rope_state, vocab=(7, 11)
        )
        return starts[1:] - 1, None, None, None

    monkeypatch.setattr(prefill, "prepare_hy4_prefill_inputs", prepare)
    args = (runner, req, desc, mapping, starts)
    result = fusion.prepare_batch(*args, draft_tokens={}, has_padding=False)
    assert result.logits_indices.tolist() == [1, 4] and torch.equal(result.rope_positions, positions)
    assert fusion.prepare_batch(*args, draft_tokens={}, has_padding=True) is None
    assert fusion.prepare_batch(*args, draft_tokens={0: [2]}, has_padding=False) is None
    req.num_computed_prefill_tokens_np[1] = 12
    assert fusion.prepare_batch(*args, draft_tokens={}, has_padding=False) is None


@pytest.mark.parametrize(
    ("history", "rows", "width", "page_count_delta", "backend", "compact_prefix", "skip_pack"),
    [
        (2048, 16, 2048, 0, "catlass", 0, True),
        (2048, 16, 2047, 0, "cann", 0, True),
        (2048, 16, 2048, -1, "cann", 0, False),
        (2048, 15, 2048, 0, "cann", 0, False),
        (2047, 16, 2048, 0, "cann", 0, True),
        (2043, 16, 2048, 0, "cann", 1, True),
    ],
)
def test_eager_sparse_prefill_dispatch(
    monkeypatch, history, rows, width, page_count_delta, backend, compact_prefix, skip_pack
):
    class NpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu:0")

    catlass = attention_backend.sparse_catlass
    monkeypatch.setattr(catlass, "MIN_QUERY_ROWS", 16)
    monkeypatch.setattr(catlass, "is_950", lambda: True)
    monkeypatch.setattr(catlass, "get_ascend_config", lambda: SimpleNamespace(enable_sparse_prefill_catlass=True))

    seq_len = history + rows
    pages = (seq_len + 63) // 64
    query = torch.empty(rows, 32, 576, dtype=torch.bfloat16).as_subclass(NpuTensor)
    cache = torch.empty(pages * 64, 784, dtype=torch.uint8).as_subclass(NpuTensor)
    table = torch.arange(pages + page_count_delta, dtype=torch.int32).as_subclass(NpuTensor).unsqueeze(0)
    sink = torch.zeros(32, dtype=torch.float32).as_subclass(NpuTensor)
    meta = SimpleNamespace(
        prefill_reqs=(True,), precise_decode_reqs=(), seq_lens=(seq_len,), query_start_loc=(0, rows), block_table=table
    )
    indexer = SimpleNamespace(ratio=4, budget=511, encode_keys=lambda keys, _pos: keys)
    layer = SimpleNamespace(
        use_cann_prefill=True,
        fuse_c8_qk=True,
        use_c8_prefill_li=False,
        use_eager_prefill_fusions=False,
        batch_verify_attention=False,
        incremental_index_pool=False,
        fuse_c8_prefill_window=False,
        topk_snapshot=None,
        indexer=indexer,
        learnable_sink_param=sink,
        scale=1.0,
        _read_index_rows=lambda _cache, _table, _bs, history, _dim: (history, history),
    )
    index_query = torch.zeros(rows, 1)
    monkeypatch.setattr(
        attention_backend, "_encode_eager_index_queries", lambda *a, **k: (index_query, index_query, False)
    )
    monkeypatch.setattr(attention_backend, "logical_positions", lambda start, stop, _device: torch.arange(start, stop))
    monkeypatch.setattr(attention_backend.compressed_indexer, "eligible", lambda *_a: False)
    monkeypatch.setattr(
        attention_backend,
        "_select_sparse_prefill_fallback",
        lambda *_a, **_kw: (torch.zeros((rows, width), dtype=torch.int32), None),
    )
    monkeypatch.setattr(attention_backend, "_head_bmm", lambda context, _wv: context)
    calls = []

    def check_async_pack(*_a):
        calls.append("check_async_pack")
        return False

    def run_catlass(*_a):
        calls.append("catlass")
        return torch.ones(rows, 1)

    def run_cann(*_a, **kwargs):
        calls.append("cann")
        assert kwargs["packed_pages"] is None
        assert kwargs["compact_prefix"] == compact_prefix
        return torch.ones(rows, 1)

    monkeypatch.setattr(attention_backend, "supports_paged_cache_copy", check_async_pack)
    monkeypatch.setattr(catlass, "attend", run_catlass)
    monkeypatch.setattr(attention_ops, "attend_c8_v2", run_cann)
    out = torch.zeros(rows, 1)
    attention_backend._attend_eager(
        layer, meta, cache, 64, index_query, index_query, torch.arange(rows), query, None, out
    )
    assert calls == ([backend] if skip_pack else ["check_async_pack", backend])
    torch.testing.assert_close(out, torch.ones_like(out))


@pytest.mark.parametrize("enabled", [False, True])
def test_catlass_dependency_is_checked_only_when_enabled(monkeypatch, enabled):
    catlass = attention_backend.sparse_catlass
    monkeypatch.setattr(catlass, "is_950", lambda: True)
    monkeypatch.setattr(catlass, "get_ascend_config", lambda: SimpleNamespace(enable_sparse_prefill_catlass=enabled))
    monkeypatch.setitem(sys.modules, f"{catlass.__package__}.sparse_catlass_kernel", None)
    if enabled:
        with pytest.raises(RuntimeError, match="requires ascend-catlass"):
            catlass.validate_backend()
    else:
        catlass.validate_backend()


@pytest.mark.parametrize(("allow_wide_queries", "expected"), [(False, [4096, 4096]), (True, [8192])])
def test_window_launch_width_is_only_extended_for_eligible_prefill(monkeypatch, allow_wide_queries, expected):
    query = torch.empty(8192, 1, 1)
    launch_sizes = []

    def record_launch(q, cache, block_table, block_size, seq_len, sink, scale, window):
        launch_sizes.append(q.shape[0])
        return q

    monkeypatch.setattr(attention_ops, "supports_banded_window", lambda *args: True)
    monkeypatch.setattr(attention_ops, "_attend_c8_window_chunk", record_launch)
    result = attention_ops.attend_c8_window(
        query, None, None, 64, 8704, None, 1.0, window=512, allow_wide_queries=allow_wide_queries
    )
    assert launch_sizes == expected
    assert result.shape == query.shape


def test_prefill_indexer_uses_precomputed_projections():
    queries = torch.empty(32, 1, 1, dtype=torch.bfloat16)
    indexer = SimpleNamespace(ratio=4, budget=512, encode_queries=Mock(return_value=(queries, None)))
    layer = SimpleNamespace(indexer=indexer, fuse_c8_qk=True)
    meta = SimpleNamespace(query_start_loc=[0, 32], seq_lens=[4096])
    projections = (torch.empty(32), torch.empty(32))
    output, _, uses_bf16 = attention_backend._encode_eager_index_queries(
        layer,
        meta,
        torch.empty(0, dtype=torch.uint8),
        queries,
        queries,
        torch.arange(32),
        queries,
        all_prefill=True,
        projected=projections,
    )
    assert output is queries
    assert uses_bf16
    assert indexer.encode_queries.call_args.kwargs["projected"] is projections


def test_mega_mhc_post_gate_keeps_hy4_ihc_epsilon(monkeypatch):
    from vllm_ascend.models.hy_v4_flash import model

    tokens, channels, width = 2, 4, 3
    hidden = torch.zeros(tokens, width)
    residual = torch.zeros(tokens, channels, width)
    raw_post_gate = torch.full((tokens, channels, 1), 0.5)
    eps = 1e-6
    ops = ModuleType("cann_ops_transformer.ops")

    def mega_mhc(*args, **kwargs):
        assert kwargs["hc_pre_eps"] == eps
        return residual, raw_post_gate.clone(), None, None, hidden, None, None

    monkeypatch.setattr(ops, "mega_mhc", mega_mhc, raising=False)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    stream = SimpleNamespace(npu_stream=0)
    monkeypatch.setattr(model.torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(model, "_mega_mhc_identity", lambda *args: None)
    pre = SimpleNamespace(layernorm_epsilon=1e-5, hc_eps=eps, magnitude=2.0)
    norm = SimpleNamespace(variance_epsilon=1e-5)

    result, gates, result_residual = model.AscendHYV4FlashDecoderLayer._mega_mhc_boundary(
        hidden, residual, raw_post_gate.squeeze(-1), (), pre, norm
    )

    assert result is hidden
    assert result_residual is residual
    torch.testing.assert_close(gates, raw_post_gate.squeeze(-1) + eps, rtol=0, atol=0)

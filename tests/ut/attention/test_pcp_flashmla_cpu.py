# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCP-only target MLA. Run with --confcutdir=tests/ut/attention on a CPU."""

import ast
import runpy
import sys
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from types import MethodType, SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
import torch

from tests.ut.attention import test_flashmla_dcp as flashmla_cpu
from tests.ut.attention.test_flashmla_prolog_v3_cpu import MLA, ROOT, load

DTYPE = torch.bfloat16
HEADS = 8
runtime = flashmla_cpu.runtime


def bind(obj, owner, names, scope):
    for name in names:
        setattr(obj, name, MethodType(load(MLA, name, scope, owner), obj))
    return obj


def load_classes(path, names, **scope):
    # Compile complete production classes, including inherited methods, without
    # importing the NPU driver or inventing methods on the device adapter.
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=[*future, *nodes], type_ignores=[]), path, "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


mla_types = load_classes(
    MLA,
    ("AscendMLAMetadata", "DecodeMLAPreprocessResult"),
    dataclass=dataclass,
    NamedTuple=NamedTuple,
    AscendAttentionState=SimpleNamespace(ChunkedPrefill="mixed"),
)


@pytest.fixture
def writer(monkeypatch, runtime):
    def scatter(rows, slots, *, key_cache):
        assert key_cache.shape[1:] == (1, 1, 576)
        live = slots >= 0
        key_cache[slots[live], 0] = rows[live]

    def strided(cache, updates, slots, count, width, pages, size, ps, rs, us, ss, cs, paired, columns, **kwargs):
        assert not paired and count == len(slots) and ps > size * rs
        view = cache.as_strided((pages, size, width), (ps, rs, 1))
        valid = slots >= 0
        view[slots[valid] // size, slots[valid] % size] = updates[valid]

    device = load_classes(
        "vllm_ascend/device/device_op.py",
        ("BaseDeviceAdaptor", "A5DeviceAdaptor"),
        torch=torch,
        torch_npu=SimpleNamespace(npu_scatter_pa_cache=scatter),
        lru_cache=lru_cache,
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.device.device_op", SimpleNamespace(DeviceOperator=device.A5DeviceAdaptor)
    )
    plan = "vllm_ascend/attention/dsa_attn_kv_plan.py"
    write_dsa_cache = load(
        plan,
        "write_dsa_cache",
        dict(
            torch=torch,
            get_vectorcore_num=lambda: 1,
            triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
            _write_dsa_cache={(1,): strided},
        ),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.attention.dsa_attn_kv_plan", SimpleNamespace(write_dsa_cache=write_dsa_cache)
    )
    return runpy.run_path(str(ROOT / "vllm_ascend/attention/paged_cache.py"))["write_paged_cache"]


def check_schedule(flash):
    # Only the CPU metadata provider encodes the three length vectors this way.
    torch.testing.assert_close(flash.schedule, torch.cat((flash.cache_lens, flash.cu, flash.used_q)))


def make_builder(runtime):
    # Use the actual production phase split, builder, ABI checks and device
    # schedule refresh. Only the provider and RoPE lookup are CPU stand-ins.
    state = runtime.builder(size=1, use_rope=True, dtype=DTYPE, speculative=False, logical_pcp_size=2)
    mask = load(
        "vllm_ascend/attention/attention_mask.py", "get_splitfuse_attn_mask", dict(torch=torch), "AttentionMaskBuilder"
    )
    state.attn_mask = mask(SimpleNamespace(device="cpu", chunked_prefill_attn_mask=None))
    attention = runtime.attention_op.side_effect

    def checked_attention(query, cache, **kwargs):
        torch.testing.assert_close(
            kwargs["metadata"], torch.cat((kwargs["cache_seqlens"], kwargs["cu_seqlens_q"], kwargs["seqused_q"]))
        )
        torch.testing.assert_close(
            kwargs["attn_mask"], torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1)
        )
        config = runtime.metadata_op.call_args.kwargs
        assert config["num_heads_q"] == query.shape[1]
        assert config["num_heads_kv"] == cache.shape[2]
        assert config["head_dim_qk"] == query.shape[-1]
        for key in ("head_dim_v", "mask_mode", "layout_q", "max_seqlen_q", "max_seqlen_kv"):
            assert config[key] == kwargs[key]
        return attention(query, cache, **kwargs)

    runtime.attention_op.side_effect = checked_attention
    scope = dict(
        torch=torch,
        copy=copy,
        is_pd_decode_recompute_scheduler_enabled=lambda: False,
        F=torch.nn.functional,
        AscendAttentionState=SimpleNamespace(ChunkedPrefill="mixed"),
    )
    load("vllm_ascend/attention/utils.py", "split_decodes_and_prefills", scope)
    return bind(
        SimpleNamespace(
            pcp_flashmla_state=state,
            flashmla_state=None,
            use_dcp=False,
            metadata_cls=mla_types.AscendMLAMetadata,
            decode_threshold=1,
            reorder_batch_threshold=1,
        ),
        "AscendMLAMetadataBuilder",
        ["build", "build_for_cudagraph_capture", "_build_pcp_flashmla"],
        scope,
    )


def local_batch(lengths, widths, phases, slots, positions, tables):
    data = flashmla_cpu.common(lengths, widths, tokens=len(slots) // 2)
    data.num_reqs = len(widths)
    data.max_query_len = max(widths)
    data.pcp_partitioned = True
    data.is_prefilling = torch.tensor(phases)
    data._seq_lens_cpu = None
    data.attn_state = None
    data.positions = torch.tensor(positions, dtype=torch.int64)
    data.slot_mapping = torch.tensor(slots, dtype=torch.int32)
    data.block_table_tensor = torch.tensor(tables, dtype=torch.int32)
    return data


class StaticW8A8:
    """Type marker for the checkpoint's static projection method."""


def make_layer(local, remote, query, writer):
    def prolog(hidden, cos, sin, scratch, indices, *, quantize_query):
        assert not quantize_query
        n = len(hidden)
        assert indices.tolist() == list(range(n))
        assert cos.shape[0] == sin.shape[0] == n
        scratch[0].flatten(0, 1)[:n].copy_(local[:n, None, :512])
        scratch[1].flatten(0, 1)[:n].copy_(local[:n, None, 512:])
        return query[:n, :, :512], query[:n, :, 512:]

    def gather(values, dim):
        assert dim == 0
        torch.testing.assert_close(values[:, 0], local)
        return torch.cat((values, remote[:, None]), dim=0)

    group = SimpleNamespace(world_size=2, all_gather=Mock(side_effect=gather))
    scope = dict(
        torch=torch,
        FLASHMLA_QK_DIM=576,
        get_pcp_group=lambda: group,
        cdiv=lambda n, d: (n + d - 1) // d,
        wait_for_kv_layer_from_connector=Mock(),
        notify_kv_cache_written=Mock(),
        write_paged_cache=writer,
        DecodeMLAPreprocessResult=mla_types.DecodeMLAPreprocessResult,
        AscendW8A8LinearMethod=StaticW8A8,
    )
    impl = SimpleNamespace(
        use_pcp_flashmla=True,
        use_quant_flashmla=False,
        layerwise_kv_cache_hook=None,
        g_proj=None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_heads=HEADS,
        _prolog_v3_weights={"num_heads": HEADS, "quant_type": None},
        _pcp_decode_workspace=(
            torch.empty(1, 128, 1, 512, dtype=DTYPE),
            torch.empty(1, 128, 1, 64, dtype=DTYPE),
            torch.arange(128),
        ),
        _run_prolog_v3=Mock(side_effect=prolog),
        _v_up_proj=lambda latent: latent.transpose(0, 1).flatten(1),
        o_proj=Mock(side_effect=lambda x, **kw: (x,)),
        group=group,
    )
    return bind(
        impl,
        "AscendMLAImpl",
        [
            "forward",
            "_forward_pcp_flashmla",
            "_prepare_pcp_flashmla_qkv",
            "_unpack_prolog_decode_q",
            "_forward_external_flashmla",
        ],
        scope,
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_fragments_and_cached_prefix_share_one_schedule_across_two_layers(runtime, mixed, writer):
    # 126 cached rows. PCP0 takes [126,127] and [132], PCP1 takes [128..131].
    # The prefix occupies physical page 2, the continuation uses page 0.
    n = int(mixed)
    slots = [128] * n + [382, 383, 4] + [-1] * (2 - n) + [0, 1, 2, 3, -1]
    data = local_batch(
        [1] * n + [128, 133],
        [1] * n + [2, 1],
        [False] * n + [True, True],
        slots,
        [0] * n + [126, 127, 132],
        [[1, 0]] * n + [[2, 0], [2, 0]],
    )
    builder = make_builder(runtime)
    meta = builder.build(0, data)
    flash = meta.external_flashmla
    check_schedule(flash)
    assert not builder.pcp_flashmla_state.buffers
    assert flash.used_q.tolist() == [1] * n + [2, 1, 0]
    assert flash.cache_lens.tolist() == [1] * n + [128, 133, 0]
    assert flash.cu.tolist() == [0] + [1] * n + [n + 2, n + 3, 5]
    assert flash.slots.tolist() == slots
    assert meta.num_prefills == 2 and meta.num_decode_tokens == n
    assert flash.cos[: n + 3, 0, 0, 0].tolist() == data.positions.tolist()
    builds = runtime.metadata_op.call_count
    for seed in [31, 59]:
        gen = torch.Generator().manual_seed(seed)
        kv = torch.randn(133, 576, generator=gen).to(DTYPE)
        query = torch.randn(5, HEADS, 576, generator=gen).to(DTYPE)
        decode = torch.randn(1, 576, generator=gen).to(DTYPE)
        local = torch.cat((decode[:n], kv[[126, 127, 132]], torch.zeros(2 - n, 576, dtype=DTYPE)))
        remote = torch.cat((kv[128:132], torch.zeros(1, 576, dtype=DTYPE)))
        layer = make_layer(local, remote, query, writer)
        cache = torch.full((3, 130, 1, 576), -42, dtype=DTYPE)
        cache[2, :126, 0] = kv[:126]
        output = torch.empty(5, HEADS * 512, dtype=DTYPE)
        result = layer.forward("target", torch.ones(5, 1), cache[:, :128], meta, output)
        assert result is output
        assert layer.o_proj.call_args.kwargs["is_prefill"]
        layer.group.all_gather.assert_called_once()
        assert runtime.attention_op.call_args.kwargs["metadata"] is flash.schedule
        assert runtime.metadata_op.call_count == builds
        torch.testing.assert_close(cache[0, :5, 0], kv[128:])
        assert (cache[:, 128:] == -42).all()
        # Independent reference uses absolute positions in the unsplit sequence.
        for i, pos in enumerate([126, 127, 132], start=n):
            visible = kv[: pos + 1].double()
            probs = (query[i].double() @ visible.T * 0.125).softmax(-1)
            torch.testing.assert_close(output[i], (probs @ visible[:, :512]).to(DTYPE).flatten())
        if mixed:
            torch.testing.assert_close(output[0].view(HEADS, 512), decode[:, :512].expand(HEADS, -1))
        assert not output[n + 3 :].any()
    assert runtime.attention_op.call_count == 2
    assert runtime.metadata_op.call_count == 1


@pytest.mark.parametrize("decode", [0, 1])
def test_static_w8a8_preserves_prefill_projections(runtime, writer, decode):
    # The leading decode row may still use Prolog. Native prefill uses the
    # checkpoint linears, a compressed Q and dense scratch slots after it.
    rows = decode + 2
    ids = torch.arange(rows)
    slots = ids.tolist() + [-1] * rows
    batch = local_batch(
        [1] * decode + [2],
        [1] * decode + [2],
        [False] * decode + [True],
        slots,
        [0] * decode + [0, 1],
        [[0]] * (decode + 1),
    )
    meta = make_builder(runtime).build(0, batch)
    values = torch.arange(1, rows + 1, dtype=DTYPE).view(-1, 1)
    kv = values.expand(-1, 576).contiguous()
    query = values[:, None].expand(-1, HEADS, 576).contiguous()
    layer = make_layer(kv, torch.zeros_like(kv), query, writer)
    layer._prolog_v3_weights["quant_type"] = StaticW8A8
    layer.q_lora_rank = 1536
    layer.q_projection_heads = HEADS
    layer.qk_head_dim, layer.qk_nope_head_dim = 192, 128
    layer.num_kv_heads = 1
    layer._fused_qkv_a_kv_end = None
    layer.enable_kv_nz = layer.support_fp8_attention = False
    layer.use_mla_rope = True
    layer.fused_qkv_a_proj = Mock(side_effect=lambda x: (x.expand(-1, 1536 + 576),))
    layer.q_a_layernorm = Mock(side_effect=lambda x: x + 1)
    layer.q_proj = Mock(side_effect=lambda x: (x[:, :1].expand(-1, HEADS * 192),))
    layer.W_UK_T = torch.zeros(HEADS, 128, 512, dtype=DTYPE)
    layer.W_UK_T[:, 0, :] = 1
    layer.kv_a_layernorm = SimpleNamespace(weight=torch.ones(512), variance_epsilon=1e-6)

    def write_kv(x, weight, cos, sin, indices, rope, nope, **kwargs):
        assert indices.tolist() == ids[decode:].tolist()
        nope[0, indices] = x[:, 0, :, :512]
        rope[0, indices] = x[:, 0, :, 512:]
        return rope, nope, None, None

    ops = SimpleNamespace(npu_kv_rmsnorm_rope_cache=write_kv, npu_interleave_rope=lambda x, c, s: x + 2)
    bind(
        layer,
        "AscendMLAImpl",
        [
            "_split_fused_qkv_lora",
            "_q_proj_and_k_up_proj",
            "exec_kv_decode",
            "_should_use_strided_kv_writer",
            "_uses_strided_kv_adapter",
            "rope_single",
        ],
        dict(torch=torch, torch_npu=ops),
    )
    cache = torch.full((1, 128, 1, 576), -7, dtype=DTYPE)
    layer.forward("target", values, cache, meta, torch.empty(rows, HEADS * 512, dtype=DTYPE))
    layer.group.all_gather.assert_called_once()
    assert layer._run_prolog_v3.call_count == decode
    layer.fused_qkv_a_proj.assert_called_once()
    layer.q_proj.assert_called_once()
    torch.testing.assert_close(layer.fused_qkv_a_proj.call_args.args[0], values[decode:])
    torch.testing.assert_close(cache[0, :rows, 0], kv)
    expected = query.clone()
    expected[decode:, :, :512] += 1
    expected[decode:, :, 512:] += 3
    torch.testing.assert_close(runtime.attention_op.call_args.args[0], expected)


def test_decode_capture_refreshes_on_idle_rank_and_preserves_remote_writes(runtime, writer):
    builder = make_builder(runtime)
    initial = local_batch([3, 5], [1, 1], [False, False], [2, 132, 7, -1], [2, 4], [[0], [1]])
    captured = builder.build_for_cudagraph_capture(initial)
    flash = captured.external_flashmla
    check_schedule(flash)
    pointers = {k: v.data_ptr() for k, v in vars(flash).items() if isinstance(v, torch.Tensor)}
    old_schedule = flash.schedule.clone()
    # FULL graph offsets cover both padded rows, even though the only live
    # token belongs to the other rank. Clip local Q without dropping its KV.
    data = local_batch([0, 0], [1, 1], [False, False], [-1, -1, 8, -1], [0, 0], [[0], [0]])
    data.num_actual_tokens = 0
    updated = builder.build(0, data)
    assert updated.external_flashmla is flash
    check_schedule(flash)
    assert flash.cu.tolist() == [0, 0, 0, 2]
    assert all(getattr(flash, k).data_ptr() == ptr for k, ptr in pointers.items())
    assert not flash.schedule.equal(old_schedule)
    assert not flash.used_q.any() and not flash.cache_lens.any() and not flash.token_live.any()
    assert not flash.block_table.any() and not flash.positions.any()
    local = torch.zeros(2, 576, dtype=DTYPE)
    remote = torch.ones_like(local)
    layer = make_layer(local, remote, torch.zeros(2, HEADS, 576, dtype=DTYPE), writer)
    cache = torch.full((2, 128, 1, 576), -1, dtype=DTYPE)
    output = torch.empty(2, HEADS * 512, dtype=DTYPE)
    layer.forward("target", torch.zeros(2, 1), cache, captured, output)
    expected = torch.full_like(cache, -1)
    expected[0, 8].fill_(1)
    torch.testing.assert_close(cache, expected)
    assert not output.any()
    assert not layer.o_proj.call_args.kwargs["is_prefill"]
    layer.group.all_gather.assert_called_once()
    live = local_batch([9], [1], [False], [136, -1, 3, -1], [8], [[1]])
    assert builder.build(0, live).external_flashmla is flash
    check_schedule(flash)
    assert flash.token_live.tolist() == [True, False]
    assert flash.cache_lens.tolist() == [9, 0, 0]
    assert flash.slots.tolist() == [136, -1, 3, -1]
    assert flash.block_table[:, 0].tolist() == [1, 0, 0]
    # Eight cached rows and the current zero KV. Uniform attention reads the
    # refreshed page and the captured object must no longer mask this query.
    cache[1, :8].fill_(2)
    layer.forward("target", torch.zeros(2, 1), cache, captured, output)
    torch.testing.assert_close(output[0], torch.full_like(output[0], 16 / 9))
    assert not output[1].any() and (cache[0, 3] == 1).all()
    assert runtime.metadata_op.call_count == 3
    assert layer.group.all_gather.call_count == 2


@pytest.mark.parametrize(
    "field,value", [("causal", False), ("pcp_partitioned", False), ("slot_mapping", torch.tensor([1]))]
)
def test_invalid_pcp_inputs_fail_before_metadata_launch(runtime, field, value):
    builder = make_builder(runtime)
    data = local_batch([1], [1], [False], [1, -1], [0], [[0]])
    setattr(data, field, value)
    with pytest.raises(ValueError, match="PCP FlashMLA"):
        builder.build(0, data)
    runtime.metadata_op.assert_not_called()


def test_decode_capacity_includes_padded_rows(runtime, monkeypatch):
    state = make_builder(runtime).pcp_flashmla_state
    data = local_batch([1], [1], [False], [0, -1, -1, -1], [0], [[0]])
    # One live request, two graph tokens and the final padding row need three rows.
    monkeypatch.setitem(state.build.__func__.__globals__, "FLASHMLA_MAX_BATCH_SIZE", 2)
    with pytest.raises(ValueError, match="cache_seqlens"):
        state.build_pcp(data, has_prefill=False)
    runtime.metadata_op.assert_not_called()
    monkeypatch.setitem(state.build.__func__.__globals__, "FLASHMLA_MAX_BATCH_SIZE", 3)
    assert state.build_pcp(data, has_prefill=False).cache_lens.numel() == 3
    runtime.metadata_op.assert_called_once()


@pytest.mark.parametrize(
    "case",
    [
        "target",
        "a3",
        "draft",
        "draft_tag",
        "draft_spec",
        "noncausal",
        "pcp_dcp",
        "unsharded",
        "dcp_only",
        "q_rank",
        "nope_dim",
        "wide",
        "fp16_kv",
        "unsupported_heads",
        "no_ops",
        "no_writer",
        "invalid_input_size",
        "static_w8a8",
        "nz",
        "connector",
        "kvpp",
        "indexer",
    ],
)
def test_post_load_selects_fused_cache_only_for_eligible_target(runtime, case):
    class Spec(SimpleNamespace):
        pass

    spec = Spec(
        head_size=576,
        dtype=torch.float16 if case == "fp16_kv" else DTYPE,
        supports_single_raw_backing=True,
        is_draft=case == "draft_spec",
        non_causal_multi_token_decode=case == "noncausal",
    )
    owner = SimpleNamespace(
        indexer=object() if case == "indexer" else None, get_kv_cache_config=lambda cfg: SimpleNamespace(spec=spec)
    )
    kvpp_config = SimpleNamespace(size=2 if case == "kvpp" else 1)
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"layer": owner}),
        kv_transfer_config=object() if case == "connector" else None,
    )
    scope = dict(
        torch=torch,
        torch_npu=SimpleNamespace() if case == "no_writer" else SimpleNamespace(npu_mla_prolog_v3=Mock()),
        AscendW8A8LinearMethod=StaticW8A8,
        AscendW8A8DynamicLinearMethod=type("DynamicW8A8", (), {}),
        AscendW8A8MXFP8DynamicLinearMethod=type("DynamicMXFP8", (), {}),
        AscendMLAAttentionSpec=Spec,
        MLAAttentionSpec=Spec,
        MLAAttention=SimpleNamespace,
        NoopOffloader=object,
        get_offloader=object,
        enable_sfa=lambda _: False,
        get_ascend_config=lambda: SimpleNamespace(kvpp_config=kvpp_config),
        supports_strided_mla_cache=lambda *_: False,
        use_component_major_mla_pd_layout=lambda _: True,
        get_current_hardware_profile=lambda: SimpleNamespace(supports=lambda _: case != "a3"),
        HardwareCapability=SimpleNamespace(MLA_FLASH=1),
        get_flashmla_ops=lambda: None if case == "no_ops" else (Mock(), Mock()),
        MLA_FLASH_SUPPORTED_Q_HEADS=runtime.api.MLA_FLASH_SUPPORTED_Q_HEADS,
        FLASHMLA_NUM_KV_HEADS=1,
        FLASHMLA_V_DIM=512,
        FLASHMLA_QK_DIM=576,
        get_layers_from_vllm_config=lambda *_: {"layer": owner},
        AttentionLayerBase=object,
    )
    pcp_size, dcp_size = {"pcp_dcp": (2, 2), "unsharded": (1, 1), "dcp_only": (1, 2)}.get(case, (2, 1))
    quant_method = SimpleNamespace(quant_method=StaticW8A8()) if case == "static_w8a8" else None
    impl = SimpleNamespace(
        _model_tag="dspark_head" if case == "draft_tag" else "backbone",
        use_pcp_flashmla=False,
        use_flashmla=False,
        vllm_config=cfg,
        layer_name="layer",
        is_pcp_decode_sharded=pcp_size > 1 and dcp_size == 1,
        use_pcp=pcp_size > 1,
        use_dcp=dcp_size > 1,
        q_lora_rank={"q_rank": 1024, "wide": 2048}.get(case, 1536),
        qk_nope_head_dim={"nope_dim": 64, "wide": 192}.get(case, 128),
        is_draft_model=case == "draft",
        num_heads=24 if case == "unsupported_heads" else 8,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sliding_window=None,
        enable_kv_nz=case == "nz",
        dtype=DTYPE,
        fa_quant_layer=False,
        use_mla_rope=True,
        q_a_layernorm=object(),
        kv_a_layernorm=object(),
        fused_qkv_a_proj=SimpleNamespace(
            input_size=123 if case == "invalid_input_size" else 7168, quant_method=quant_method
        ),
        q_proj=SimpleNamespace(quant_method=quant_method),
        _get_context_prolog_quant_method=load(MLA, "_get_context_prolog_quant_method", scope, "AscendMLAImpl"),
        _prepare_prolog_v3_weights=Mock(),
        _get_pcp_decode_workspace=Mock(return_value=object()),
    )
    owner.impl = bind(
        impl,
        "AscendMLAImpl",
        [
            "_prepare_prolog_v3_weights_after_loading",
            "_can_use_pcp_flashmla",
            "_supports_flashmla",
            "supports_prolog_v3_writer",
            "_supports_strided_mla_projection",
            "_supports_prolog_v3_input_size",
            "supports_prolog_v3_dtype",
            "_supports_prolog_v3_ops",
            "supports_prolog_v3_projection",
            "supports_prolog_v3_quantization",
        ],
        scope,
    )
    impl._prepare_prolog_v3_weights_after_loading()
    single = load("vllm_ascend/worker/v2/attn_utils.py", "_uses_single_raw_mla_cache", scope)
    assert impl.use_pcp_flashmla is (case in ("target", "wide", "static_w8a8"))
    if case == "kvpp":
        impl._prepare_prolog_v3_weights.assert_called_once()
        impl._get_pcp_decode_workspace.assert_called_once()
    if case in ("nope_dim", "q_rank", "indexer"):
        impl._prepare_prolog_v3_weights.assert_not_called()
    assert single(cfg, "layer", spec) is impl.use_pcp_flashmla
    if pcp_size > 1:
        assert not impl._supports_flashmla(runtime.api.MLA_FLASH_SUPPORTED_Q_HEADS)


@pytest.mark.parametrize("use_pcp_flashmla", [True, False])
def test_pcp_cache_spec_matches_bound_layout(use_pcp_flashmla):
    layer = bind(
        SimpleNamespace(
            impl=SimpleNamespace(use_flashmla=False, use_pcp_flashmla=use_pcp_flashmla),
            num_heads=HEADS,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            is_draft_layer=False,
            _get_kv_cache_format=lambda spec: (576, DTYPE, None, False, False, False),
        ),
        "AscendMLAAttention",
        ["_get_ascend_cache_layout", "bind_kv_cache"],
        dict(fields=lambda _: (), HIF8_C8_KV_CACHE_DTYPE="hif8", AscendMLAAttentionSpec=SimpleNamespace),
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="deepseek_v3")))
    spec = layer._get_ascend_cache_layout(cfg, SimpleNamespace(cache_dtype_str=None, model_version=None), False)
    assert spec.mla_cache_layout == ("token_interleaved" if use_pcp_flashmla else "component_major")
    assert spec.contiguous_cache_components is (not use_pcp_flashmla)
    cache = (torch.empty(1, 128, 1, 576, dtype=DTYPE),)
    layer.bind_kv_cache(cache)
    assert layer.kv_cache is (cache[0] if use_pcp_flashmla else cache)


def test_long_prompt_keeps_local_width_and_uses_fragment_end(runtime):
    # The 2048-square causal template is not the length of a prefill fragment.
    length = 2051
    batch = local_batch(
        [length + 125], [length], [True], [-1] * (2 * length), range(125, length + 125), [list(range(17))]
    )
    flash = make_builder(runtime).build(0, batch).external_flashmla
    check_schedule(flash)
    assert flash.used_q.tolist() == [length, 0]
    assert flash.cache_lens.tolist() == [2176, 0]
    assert flash.cu.tolist() == [0, length, length]
    assert flash.query.shape == (length, HEADS, 576)

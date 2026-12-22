# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCP-only target MLA. Run with --confcutdir=tests/ut/attention on a CPU."""

from copy import copy
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.attention import test_flashmla_dcp as flashmla_cpu
from tests.ut.attention.test_flashmla_prolog_v3_cpu import MLA, load

DTYPE = torch.bfloat16
HEADS = 8
runtime = flashmla_cpu.runtime


def bind(obj, owner, names, scope):
    for name in names:
        setattr(obj, name, MethodType(load(MLA, name, scope, owner), obj))
    return obj


def make_builder(runtime):
    # Use the actual production phase split, builder, ABI checks and device
    # schedule refresh. Only the provider and RoPE lookup are CPU stand-ins.
    state = runtime.builder(size=1, use_rope=True, dtype=DTYPE, speculative=False, logical_pcp_size=2)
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
            metadata_cls=SimpleNamespace,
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


def make_layer(local, remote, query):
    def prolog(hidden, cos, sin, scratch, indices, *, quantize_query):
        assert not quantize_query
        assert indices.tolist() == list(range(len(hidden)))
        assert cos.shape[0] == sin.shape[0] == len(hidden)
        scratch[0].flatten(0, 1)[: len(local)].copy_(local[:, None, :512])
        scratch[1].flatten(0, 1)[: len(local)].copy_(local[:, None, 512:])
        return query[..., :512], query[..., 512:]

    def gather(values, dim):
        assert dim == 0
        torch.testing.assert_close(values[:, 0], local)
        return torch.cat((values, remote[:, None]), dim=0)

    def write(cache, values, slots):
        valid = slots >= 0
        cache[slots[valid] // 128, slots[valid] % 128, 0] = values[valid]

    group = SimpleNamespace(world_size=2, all_gather=Mock(side_effect=gather))
    scope = dict(
        torch=torch,
        FLASHMLA_QK_DIM=576,
        get_pcp_group=lambda: group,
        cdiv=lambda n, d: (n + d - 1) // d,
        wait_for_kv_layer_from_connector=Mock(),
        notify_kv_cache_written=Mock(),
        DeviceOperator=SimpleNamespace(write_paged_cache=write),
        DecodeMLAPreprocessResult=lambda q, r: SimpleNamespace(ql_nope=q, q_pe=r),
    )
    impl = SimpleNamespace(
        use_pcp_flashmla=True,
        use_quant_flashmla=False,
        layerwise_kv_cache_hook=None,
        g_proj=None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_heads=HEADS,
        _prolog_v3_weights={"num_heads": HEADS},
        _pcp_decode_workspace=(
            torch.empty(1, 128, 1, 512, dtype=DTYPE),
            torch.empty(1, 128, 1, 64, dtype=DTYPE),
            torch.arange(128),
        ),
        _run_prolog_v3=prolog,
        _v_up_proj=lambda latent: latent.transpose(0, 1).flatten(1),
        o_proj=Mock(side_effect=lambda x, **kw: (x,)),
        group=group,
    )
    return bind(
        impl,
        "AscendMLAImpl",
        ["forward", "_forward_pcp_flashmla", "_unpack_prolog_decode_q", "_forward_external_flashmla"],
        scope,
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_fragments_and_cached_prefix_share_one_schedule_across_two_layers(runtime, mixed):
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
        layer = make_layer(local, remote, query)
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


def test_decode_capture_refreshes_on_idle_rank_and_preserves_remote_writes(runtime):
    builder = make_builder(runtime)
    initial = local_batch([3, 5], [1, 1], [False, False], [2, 132, 7, -1], [2, 4], [[0], [1]])
    captured = builder.build_for_cudagraph_capture(initial)
    flash = captured.external_flashmla
    pointers = {k: v.data_ptr() for k, v in vars(flash).items() if isinstance(v, torch.Tensor)}
    old_schedule = flash.schedule.clone()
    # Empty owner on replay: no local tokens, but its peer wrote two tokens.
    data = local_batch([0], [0], [False], [-1, -1, 8, 130], [], [[0]])
    updated = builder.build(0, data)
    assert updated.external_flashmla is flash
    assert all(getattr(flash, k).data_ptr() == ptr for k, ptr in pointers.items())
    assert not flash.schedule.equal(old_schedule)
    assert not flash.used_q.any() and not flash.cache_lens.any() and not flash.token_live.any()
    assert not flash.block_table.any() and not flash.positions.any()
    local = torch.zeros(2, 576, dtype=DTYPE)
    remote = torch.ones_like(local)
    layer = make_layer(local, remote, torch.zeros(2, HEADS, 576, dtype=DTYPE))
    cache = torch.full((2, 128, 1, 576), -1, dtype=DTYPE)
    output = torch.empty(2, HEADS * 512, dtype=DTYPE)
    layer.forward("target", torch.zeros(2, 1), cache, captured, output)
    assert (cache[0, 8] == 1).all() and (cache[1, 2] == 1).all()
    assert not output.any()
    assert not layer.o_proj.call_args.kwargs["is_prefill"]
    layer.group.all_gather.assert_called_once()
    live = local_batch([9], [1], [False], [136, -1, 3, -1], [8], [[1]])
    assert builder.build(0, live).external_flashmla is flash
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
        "fp16_kv",
        "unsupported_heads",
        "no_ops",
        "no_writer",
        "nz",
        "connector",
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
        store_on_host=False,
    )
    owner = SimpleNamespace(indexer=None, get_kv_cache_config=lambda cfg: SimpleNamespace(spec=spec))
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"layer": owner}),
        kv_transfer_config=object() if case == "connector" else None,
    )
    scope = dict(
        torch=torch,
        AscendMLAAttentionSpec=Spec,
        MLAAttentionSpec=Spec,
        MLAAttention=SimpleNamespace,
        NoopOffloader=object,
        get_offloader=object,
        enable_sfa=lambda _: False,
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
    impl = SimpleNamespace(
        _model_tag="dspark_head" if case == "draft_tag" else "backbone",
        use_pcp_flashmla=False,
        use_flashmla=False,
        vllm_config=cfg,
        layer_name="layer",
        is_pcp_decode_sharded=case != "unsharded",
        use_pcp=True,
        use_dcp=case == "pcp_dcp",
        is_draft_model=case == "draft",
        num_heads=24 if case == "unsupported_heads" else 8,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sliding_window=None,
        enable_kv_nz=case == "nz",
        supports_prolog_v3_writer=lambda: case != "no_writer",
        _prepare_prolog_v3_weights=Mock(),
        _get_pcp_decode_workspace=Mock(return_value=object()),
    )
    owner.impl = bind(
        impl,
        "AscendMLAImpl",
        ["_prepare_prolog_v3_weights_after_loading", "_can_use_pcp_flashmla", "_supports_flashmla"],
        scope,
    )
    impl._prepare_prolog_v3_weights_after_loading()
    single = load("vllm_ascend/worker/v2/attn_utils.py", "_uses_single_raw_mla_cache", scope)
    assert impl.use_pcp_flashmla is (case == "target")
    assert single(cfg, "layer", spec) is impl.use_pcp_flashmla
    assert single(cfg, "layer", spec, pcp_flashmla_only=True) is impl.use_pcp_flashmla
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
    assert flash.used_q.tolist() == [length, 0]
    assert flash.cache_lens.tolist() == [2176, 0]
    assert flash.cu.tolist() == [0, length, length]
    assert flash.query.shape == (length, HEADS, 576)

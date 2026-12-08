# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen3.8 unified C8 architecture, A5 MXFP8 backend, and A2/A3 INT8 contracts."""

import ctypes
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from tests.ut.models.test_qwen4_exp_cache_config import _allocate_mrv2_kv_cache, _groups
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.models.qwen4_exp import gbsa, qsa
from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAIndexerFormat,
    QSAInt8C8Spec,
    QSAKVCacheFormat,
    QSAMXFP8Spec,
    QSAStaticInt8VParameters,
    qsa_int8_c8_indexer_cache_views,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    build_qwen4_kv_cache_layout,
    get_qwen4_exp_kv_cache_config,
    get_qwen4_exp_pool_bytes_per_block,
)
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2


def test_unified_format_resolution_decouples_mxfp8_int8_and_bf16() -> None:
    cfg = SimpleNamespace()
    mxfp_quant = SimpleNamespace(quant_description={"model.layers.0.self_attn.indexer.quant_type": "QK_FP8_DYNAMIC"})
    int8_quant = SimpleNamespace(
        quant_description={
            "model.layers.0.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.layers.0.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )

    fmt_a5 = resolve_qsa_kv_cache_format(cfg, mxfp_quant, "model.layers.0.self_attn", effective_cache_dtype="mxfp8")
    idx_a5 = resolve_qsa_indexer_format(mxfp_quant, "model.layers.0.self_attn", main_format=fmt_a5)
    assert fmt_a5 is QSAKVCacheFormat.MXFP8_C8
    assert idx_a5 is QSAIndexerFormat.FP8_E4M3

    fmt_skip = resolve_qsa_kv_cache_format(cfg, mxfp_quant, "mtp.layers.48.self_attn", effective_cache_dtype="auto")
    assert fmt_skip is QSAKVCacheFormat.BF16

    fmt_a2_a3 = resolve_qsa_kv_cache_format(cfg, int8_quant, "model.layers.0.self_attn", effective_cache_dtype="auto")
    idx_a2_a3 = resolve_qsa_indexer_format(int8_quant, "model.layers.0.self_attn", main_format=fmt_a2_a3)
    assert fmt_a2_a3 is QSAKVCacheFormat.INT8_C8
    assert idx_a2_a3 is QSAIndexerFormat.INT8_DYNAMIC


@pytest.mark.parametrize("skip", [False, True])
def test_qsa_construction_resolves_fp8_recipe_once(monkeypatch, skip):
    prefix = "model.layers.0.self_attn"
    quant = SimpleNamespace(
        quant_description={
            f"{prefix}.quant_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
            f"{prefix}.indexer.quant_type": "QK_FP8_DYNAMIC",
        }
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="mxfp8", block_size=256, kv_cache_dtype_skip_layers=["0"] if skip else []
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )

    def init_indexer(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.index_head_dim = 128
        self.raw_key_cache = SimpleNamespace()
        self.compressed_key_cache = SimpleNamespace(dtype=torch.bfloat16, head_size=128)

    def init_attention(self, *, prefix, quant_config, **kwargs):
        torch.nn.Module.__init__(self)
        self.head_dim = 256
        self.num_kv_heads = 1
        self.kv_cache_dtype = "auto"
        self.kv_cache_torch_dtype = torch.bfloat16
        self.impl = SimpleNamespace()
        self.indexer = qsa.upstream_qsa.QSAIndexer(prefix=f"{prefix}.indexer", quant_config=quant_config)

    monkeypatch.setattr(qsa.upstream_indexer.QSAIndexer, "__init__", init_indexer)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    monkeypatch.setattr(qsa, "validate_qsa_format_hardware_support", lambda *args: None)
    layer = qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=prefix, quant_config=quant)
    assert config.cache_config.cache_dtype == "mxfp8"
    assert layer.qsa_kv_format is (QSAKVCacheFormat.BF16 if skip else QSAKVCacheFormat.MXFP8_C8)
    assert layer.indexer.qsa_indexer_format is (QSAIndexerFormat.BF16 if skip else QSAIndexerFormat.FP8_E4M3)
    if hasattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "get_kv_cache_config"):
        spec = layer.get_kv_cache_config(config).spec
        if skip:
            assert spec.dtype == torch.bfloat16 and not isinstance(spec, QSAMXFP8Spec)
        else:
            assert isinstance(spec, QSAMXFP8Spec)
            assert spec == layer.get_kv_cache_spec(config)
            assert not spec.supports_layerwise_reuse
    cache = layer.indexer.compressed_key_cache
    assert (cache.dtype, cache.head_size) == ((torch.bfloat16, 128) if skip else (torch.uint8, 132))


def test_int8_rejected_before_cache_allocation():
    with pytest.raises(NotImplementedError, match="A2/A3 INT8"):
        qsa.validate_qsa_format_hardware_support(QSAKVCacheFormat.INT8_C8, QSAIndexerFormat.INT8_DYNAMIC)


def test_native_fa_mapping_is_layer_local():
    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

    config = AscendModelSlimConfig({"fa_quant_type": "FAKQuant"})
    config.register_native_fa_parameters("model.layers.0.self_attn")
    mapper = config.get_cache_scale_mapper()
    for suffix in ("fa_v.scale", "fa_v.offset"):
        native = f"model.layers.0.self_attn.{suffix}"
        assert mapper.map_name(native) == native
        legacy = f"model.layers.1.self_attn.mla_attn.mla_attn.{suffix}"
        assert mapper.map_name(f"model.layers.1.self_attn.{suffix}") == legacy
        assert mapper.map_name(legacy) == legacy


@pytest.mark.parametrize("head_dim", [192, 256])
def test_a5_mxfp8_scale_regions_and_mooncake_views(monkeypatch, head_dim) -> None:
    groups = _groups()
    source = groups[0].kv_cache_spec
    args = {f.name: getattr(source, f.name) for f in fields(source)}
    args.update(
        dtype=torch.float8_e4m3fn,
        head_size=head_dim,
        head_size_v=head_dim,
        num_head_slots=2,
        state_content_bytes=head_dim + head_dim // 32,
    )
    groups[0].kv_cache_spec = QSAMXFP8Spec(**args)
    if head_dim == 256:
        groups[3].kv_cache_spec = replace(groups[3].kv_cache_spec, shapes=((64, 4), (384, 128)))
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
    )
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks, vs = caches[name]
        assert k.dtype == v.dtype == torch.float8_e4m3fn
        assert ks.shape == (6, 128, 1, head_dim // 32)
        assert vs.shape == (6, 2, 1, head_dim * 2)
        assert ks.is_contiguous() and vs.is_contiguous()
    name = groups[0].layer_names[0]
    _, receiver, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    for tag, (src, dst) in enumerate(zip(caches[name], receiver[name], strict=True), start=1):
        shape = MooncakeBaseConnectorWorker._get_transfer_block_shape(groups[0].kv_cache_spec, src)
        page_bytes = src[0].numel() * src.element_size()
        assert shape[0] == 1
        stride = src.stride(0) * src.element_size()
        dense = stride == page_bytes
        local = []
        remote = []
        lengths = []
        MooncakePullRecvingThread._append_block_transfer_addresses(
            MooncakePullRecvingThread._prepare_block_transfer_ranges([4, 5], [0, 1], coalesce=dense),
            dst.data_ptr(),
            src.data_ptr(),
            dst.stride(0) * dst.element_size(),
            stride,
            page_bytes,
            local,
            remote,
            lengths,
        )
        src[:2].view(torch.uint8).fill_(tag)
        for destinations, sources, sizes in zip(local, remote, lengths, strict=True):
            for dst_addr, src_addr, length in zip(destinations, sources, sizes, strict=True):
                ctypes.memmove(int(dst_addr), int(src_addr), int(length))
        assert torch.all(dst[4:6].view(torch.uint8) == tag)
    assert layout.region("qsa_k_scale").page_size_bytes == 256 * head_dim // 32


def test_a2_a3_int8_c8_layout(monkeypatch) -> None:
    groups = _groups()
    int8_spec = QSAInt8C8Spec(
        block_size=256,
        num_kv_heads=1,
        head_size=256,
        head_size_v=256,
        dtype=torch.int8,
    )
    groups[0].kv_cache_spec = int8_spec
    groups[2].kv_cache_spec = replace(groups[2].kv_cache_spec, dtype=torch.int8, head_size=132)
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
    )
    assert config is not None
    _, caches, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks = caches[name]
        assert k.dtype == v.dtype == torch.int8
        assert ks.dtype == torch.float32 and ks.shape == (6, 1, 128)
        int8_spec.validate_head_major_scale_page(ks)
    for name in groups[2].layer_names:
        codes, scales = qsa_int8_c8_indexer_cache_views(caches[name])
        assert codes.shape == (6, 32, 1, 128) and codes.dtype == torch.int8
        assert scales.shape == (6, 32, 1) and scales.dtype == torch.float16

    v_params = QSAStaticInt8VParameters(total_heads=2, dim=256, tp_size=2, tp_rank=1)
    v_params.load_scale(v_params.scale, torch.linspace(0.1, 1.0, 512, dtype=torch.float32))
    v_params.load_offset(v_params.offset, torch.zeros(512, dtype=torch.int8))
    v_params.process_weights_after_loading()
    assert v_params.scale.shape == (1, 256)


def test_mixed_qsa_cache_keeps_c8_stride_and_private_bf16_pages(monkeypatch) -> None:
    groups = _groups()
    main = replace(groups[0], kv_cache_spec=replace(groups[0].kv_cache_spec, head_size=128, head_size_v=128))
    c8 = QSAMXFP8Spec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        head_size_v=128,
        dtype=torch.float8_e4m3fn,
        num_head_slots=2,
        state_content_bytes=132,
    )
    specs = dict.fromkeys(main.layer_names, c8)
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs.copy()))
    all_c8 = build_qwen4_kv_cache_layout(groups, num_blocks=3)
    assert all_c8 is not None
    for name in main.layer_names[1:]:
        specs[name] = main.kv_cache_spec
    groups[0] = replace(main, kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(specs))
    budget = 3 * get_qwen4_exp_pool_bytes_per_block(groups)
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None)
        ),
        groups,
        budget,
    )
    assert config is not None and config.num_blocks == 3
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    assert layout.slot_backing_size == all_c8.slot_backing_size
    assert len(caches[main.layer_names[0]]) == 4
    for name in main.layer_names[1:]:
        key, value = caches[name]
        assert key.dtype == value.dtype == torch.bfloat16

    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: object())
    with pytest.raises(ValueError, match="layerwise cache reuse"):
        _allocate_mrv2_kv_cache(config, monkeypatch)


def test_mxfp8_operator_attributes(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        gbsa,
        "prepare_qsa_gbsa_inputs",
        lambda *args, **kwargs: (
            torch.zeros(1, 1, 1, dtype=torch.int32),
            torch.ones(1, 1, dtype=torch.int32),
            torch.tensor([4]),
            torch.tensor([0, 1]),
            args[4],
        ),
    )
    monkeypatch.setattr(
        gbsa, "generic_block_sparse_attention_metadata", lambda *a, **kw: (calls.append(kw), torch.empty(0))[1]
    )
    monkeypatch.setattr(
        gbsa,
        "generic_block_sparse_attention",
        lambda *a, **kw: (calls.append(kw), (torch.zeros(1, 12, 256, dtype=torch.bfloat16), torch.empty(0)))[1],
    )
    q = torch.empty(1, 12, 256, dtype=torch.float8_e4m3fn)
    k = torch.empty(2, 128, 1, 256, dtype=torch.float8_e4m3fn)
    qs = torch.empty(1, 12, 4, 2, dtype=torch.float8_e8m0fnu)
    ks = torch.empty(2, 128, 1, 4, 2, dtype=torch.float8_e8m0fnu)
    vs = torch.empty(2, 2, 1, 256, 2, dtype=torch.float8_e8m0fnu)
    gbsa.qsa_gbsa_attention(
        q,
        k,
        k,
        torch.zeros(1, 515, dtype=torch.int32),
        torch.tensor([[0, 1]]),
        torch.tensor([0]),
        torch.tensor([3]),
        torch.tensor([4]),
        torch.empty(1, 12, 256, dtype=torch.bfloat16),
        q_scale=qs,
        k_scale=ks,
        v_scale=vs,
    )
    assert all(c["quant_mode"] == 6 and c["mask_mode"] == 1 for c in calls)


def test_mxfp8_owner_and_reassigned_page_v_scale_restore(monkeypatch) -> None:
    from vllm_ascend.attention.attention_c8_mxfp import fill_mxfp_v_scale_cache
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.utils import C8KVBlockZeroer

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda self: None)
    owner = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(owner)
    owner.qsa_kv_format = QSAKVCacheFormat.MXFP8_C8
    owner.kv_cache_dtype = "mxfp8"
    owner._qsa_model_dtype = torch.bfloat16
    owner.attn = torch.nn.Module()
    owner.attn.register_parameter(
        "v_cache_scale", torch.nn.Parameter(torch.full((256,), 255, dtype=torch.uint8), requires_grad=False)
    )
    with pytest.raises(ValueError, match="static E8M0"):
        owner.process_weights_after_loading()
    owner.attn.v_cache_scale.data.fill_(127)
    owner.process_weights_after_loading()
    owner.num_kv_heads, owner.head_dim = 1, 256
    cache = torch.empty(6, 2, 1, 512, dtype=torch.uint8)
    owner.bind_kv_cache((torch.empty(1), torch.empty(1), torch.empty(1), cache))
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(num_blocks=3),
        compilation_config=SimpleNamespace(static_forward_context={"gbsa": owner}),
    )
    NPUModelRunner._fill_c8_mxfp_v_scale_caches(cast(Any, runner))
    reciprocal = owner.v_cache_scale_reciprocal
    assert torch.all(reciprocal == 1)
    owner.attn.v_cache_scale.data.fill_(128)
    owner.process_weights_after_loading()
    assert reciprocal.data_ptr() == owner.v_cache_scale_reciprocal.data_ptr()
    assert torch.all(reciprocal == 0.5)
    NPUModelRunner.refresh_c8_mxfp_v_scale_cpu_copies(cast(Any, runner), kv_resident=True)
    assert torch.all(cache == 128)
    expected = cache.clone()
    cache.zero_()
    expected[:2].zero_()
    expected[4:].zero_()
    C8KVBlockZeroer(cast(Any, None), runner._c8_mxfp_v_scale_caches, fill_mxfp_v_scale_cache).zero_block_ids([1])
    assert torch.equal(cache, expected)
    cache.zero_()
    # A weights-only wake must defer page writes until the KV pool is mapped.
    owner.attn.v_cache_scale.data.fill_(127)
    NPUModelRunner.refresh_c8_mxfp_v_scale_cpu_copies(cast(Any, runner), kv_resident=False)
    assert torch.all(reciprocal == 1)
    assert torch.count_nonzero(cache) == 0
    owner.attn.v_cache_scale.data.zero_()
    NPUModelRunner.restore_c8_mxfp_v_scale_caches(cast(Any, runner))
    assert torch.all(cache == 127)

    @dataclass
    class _Stub:
        kv_cache_spec: Any = QSAInt8C8Spec(block_size=256, num_kv_heads=1, head_size=256, dtype=torch.int8)

    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = _Stub.kv_cache_spec
    builder.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False))
    assert builder.uses_c8_cache() and builder.uses_prefill_union()
    assert KVCacheGroupSpec(["a"], builder.kv_cache_spec).layer_names == ["a"]


def test_a3_int8_c8_framework_hooks_and_todo_stubs(monkeypatch) -> None:
    from vllm_ascend.models.qwen4_exp import int8_c8_backend as backend
    from vllm_ascend.models.qwen4_exp import lightning_indexer as li_mod
    from vllm_ascend.models.qwen4_exp import qsa, union_layout
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan
    from vllm_ascend.ops.triton.qwen4_exp.union_cache import (
        materialize_int8_union_pages,
        uses_request_superset_pages,
    )

    # 1. Step-level Union superset bounds & cross-layer step_layouts cache on padded block_table.
    lengths_cpu = torch.tensor([131072] * 20, dtype=torch.int32)
    cols, superset_ok = union_layout.active_superset_page_bounds(lengths_cpu, 20, 1120)
    assert cols == 1024 and superset_ok is True
    padded_table = torch.zeros(20, 1120, dtype=torch.int32)
    large_indices = torch.zeros(635, 515, dtype=torch.int32)
    tiny_indices = torch.zeros(8, 515, dtype=torch.int32)
    assert uses_request_superset_pages(large_indices, padded_table, 0, superset_page_budget_ok=True) is True
    assert uses_request_superset_pages(tiny_indices, padded_table, 0, superset_page_budget_ok=True) is False

    monkeypatch.setattr(
        union_layout,
        "prepare_union_pages",
        lambda num_pages, slots, *a, **kw: (
            torch.tensor([0], dtype=torch.int64),
            torch.zeros(slots.numel(), dtype=torch.int64),
            torch.zeros(num_pages, dtype=torch.int32),
            None,
        ),
    )
    plan = build_qsa_request_plan(torch.tensor([0, 635], dtype=torch.int32), 635, torch.tensor([True]))
    step_layouts: dict = {}
    slots = torch.arange(635, dtype=torch.int64)
    pos_req = torch.zeros(635, dtype=torch.int32)
    l1 = union_layout.prepare_union_layout(
        1024,
        slots,
        large_indices,
        pos_req,
        lengths_cpu[:1],
        pos_req,
        padded_table[:1],
        plan,
        None,
        step_layouts=step_layouts,
        active_table_cols=cols,
        superset_page_budget_ok=True,
    )
    l2 = union_layout.prepare_union_layout(
        1024,
        slots,
        large_indices,
        pos_req,
        lengths_cpu[:1],
        pos_req,
        padded_table[:1],
        plan,
        None,
        step_layouts=step_layouts,
        active_table_cols=cols,
        superset_page_budget_ok=True,
    )
    assert l1 is l2

    # 2. MetadataBuilder wires step_layouts bounds on prefill and skips single-token qsa_request_cu_q on decode.
    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = QSAInt8C8Spec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.int8)
    builder.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False))
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda self, *a, **k: SimpleNamespace(block_table=padded_table, num_actual_tokens=635),
    )
    prefill_common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([True] * 20),
        query_start_loc_cpu=torch.linspace(0, 635, 21, dtype=torch.int32),
        num_actual_tokens=635,
        num_reqs=20,
        seq_lens_cpu_upper_bound=lengths_cpu,
    )
    pmeta = builder.build(0, cast(Any, prefill_common))
    assert pmeta.qsa_step_union_layouts == {}
    assert pmeta.qsa_step_union_active_cols == 1024
    assert pmeta.qsa_step_union_superset_ok is True

    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda self, *a, **k: SimpleNamespace(block_table=torch.zeros(2, 4, dtype=torch.int32), num_actual_tokens=2),
    )
    decode_common = SimpleNamespace(
        pcp_context=None,
        graph_pad_size=-1,
        is_prefilling=torch.tensor([False, False]),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_actual_tokens=2,
        num_reqs=2,
    )
    dmeta = builder.build(0, cast(Any, decode_common))
    assert not hasattr(dmeta, "qsa_request_cu_q")

    # 3. Kernel/operator implementation entry points remain explicit TODO(A2/A3) stubs.
    t = torch.zeros(1)
    with pytest.raises(NotImplementedError, match="TODO"):
        backend.store_qsa_int8_c8_kv_rows(t, t, t, t, t, t, t)
    with pytest.raises(NotImplementedError, match="TODO"):
        backend.qsa_int8_c8_attention(t, t, t, t, t, t, t, t, t, t, t, key_scales=t)
    with pytest.raises(NotImplementedError, match="TODO"):
        li_mod.qsa_select_paged_tokens_int8_v2(t, t, cast(Any, decode_common), 2048, 4)
    with pytest.raises(NotImplementedError, match="TODO"):
        materialize_int8_union_pages((t, t, t), (t, t), t, t, v_scale=t)


def test_request_layout_uses_raw_lengths_and_ignores_sparse_indices(monkeypatch):
    calls = []
    monkeypatch.setattr(qsa, "prepare_union_layout", lambda *args, **kwargs: calls.append(args))
    layer = SimpleNamespace(
        kv_cache=(torch.empty(8),),
        indexer=SimpleNamespace(raw_key_cache=SimpleNamespace(prefix="raw"), compress_ratio=4, token_topk=8),
        topk_indices_buffer=torch.empty(1, 5),
    )
    side = SimpleNamespace(seq_lens=torch.tensor([128]), logical_positions=None, token_to_req=None)
    metadata = SimpleNamespace(
        qsa_step_union_layouts={}, qsa_step_union_active_cols=1, num_actual_tokens=1,
        block_table=torch.tensor([[3]]), slot_mapping=None, qsa_request_plan=None,
    )
    prepare = qsa.AscendQSAMetadataBuilder._prepare_request_layout
    prepare(layer, metadata, {"raw": side})
    assert not calls
    metadata.qsa_dense_page_layouts = {}
    prepare(layer, metadata, {"raw": side})
    assert len(calls) == 1 and calls[0][4] is side.seq_lens

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU tests for enable_layerwise_flashmla_kv policy, allocation, and PR 1A/1B integration."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import msgspec
import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import AscendConfig, KVPPConfig, SparseKVOffloadConfig
from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLABackend, AscendMLAImpl
from vllm_ascend.attention.utils import use_component_major_mla_pd_layout
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.layerwise_flashmla_policy import (
    LAYERWISE_FLASHMLA_OPTION,
    is_layerwise_flashmla_draft,
    validate_layerwise_flashmla_config,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeMetadataThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeTransferMetadataGroups,
    validate_mla_cache_layouts,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.feature_validation import _validate_layerwise_flashmla_config
from vllm_ascend.models.mistral_large4 import AscendMistralLarge4DSparkForCausalLM
from vllm_ascend.models.mistral_large4 import model as ml4
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention
from vllm_ascend.worker.v2 import attn_utils

DRAFT_LAYERS = [f"model.layers.{index}.self_attn.attn" for index in range(72, 75)]
PAGE_BYTES = 128 * 576 * 2


def _make_config(
    producer: bool,
    *,
    enabled: bool = True,
    architecture: str = "PixtralForConditionalGeneration",
    model_type: str = "mistral_large_4",
    draft_kv_dtype: str | None = "auto",
):
    role = "kv_producer" if producer else "kv_consumer"
    pd = dict(kv_connector="MooncakeConnectorV2", kv_role=role, kv_connector_extra_config=dict(use_layerwise=True))
    store = dict(
        kv_connector="AscendStoreConnector",
        kv_role=role,
        kv_connector_extra_config=dict(backend="memcache", use_layerwise=producer, enable_lookup=producer),
    )
    return NS(
        additional_config={LAYERWISE_FLASHMLA_OPTION: enabled},
        cache_config=NS(cache_dtype="fp8", block_size=128, kv_cache_layout=None),
        scheduler_config=NS(max_num_batched_tokens=8304 if producer else 256),
        compilation_config=NS(static_forward_context={}, cudagraph_capture_sizes=[]),
        model_config=NS(
            dtype=torch.bfloat16,
            hf_config=NS(),
            hf_text_config=NS(model_type=model_type),
            architecture=architecture,
        ),
        speculative_config=NS(
            method="dspark",
            kv_cache_dtype=draft_kv_dtype,
            draft_model_config=NS(architectures=["MistralLarge4DSparkModel"], hf_config=NS(num_hidden_layers=3)),
        ),
        parallel_config=NS(
            tensor_parallel_size=4,
            prefill_context_parallel_size=2 if producer else 1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        kv_transfer_config=NS(
            kv_connector="MultiConnector",
            kv_role=role,
            is_kv_producer=producer,
            is_kv_consumer=not producer,
            kv_connector_extra_config={"connectors": [pd, store]},
        ),
        quant_config=None,
    )


def _build_layer(monkeypatch, cfg, *, draft: bool = True):
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: NS(supports=lambda cap: True))
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: object())
    monkeypatch.setattr(mla_v1, "flashmla_supports_band", lambda ops: True)
    monkeypatch.setattr(mla_v1, "enable_sfa", lambda cfg: True)
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    vars(impl).update(
        vllm_config=cfg,
        num_heads=16,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        fa_quant_layer=False,
        dtype=torch.bfloat16,
        use_pcp=False,
        use_dcp=False,
        sliding_window=2051,
        _layerwise_flashmla_kv=is_layerwise_flashmla_draft(cfg, is_draft=draft),
        fused_qkv_a_proj=None,
        kv_a_layernorm=NS(weight=torch.ones(512), variance_epsilon=1e-6),
        is_draft_model=False,
        use_mla_rope=True,
        W_UV=torch.empty(0),
        use_quant_flashmla=False,
        speculative_config=cfg.speculative_config,
    )
    impl.use_flashmla = impl._can_use_flashmla()
    with monkeypatch.context() as mp:
        mp.setattr(mla_v1.backends, "model_tag", "dspark_head" if draft else "target")
        impl._flashmla_strided_kv_writer = impl._enable_flashmla_strided_kv_writer()
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = impl
    layer.num_heads, layer.kv_lora_rank, layer.qk_rope_head_dim = 16, 512, 64
    return layer


def test_ascend_config_strict_opt_in_and_child_reinit():
    base = {"sparse_kv_offload_config": SparseKVOffloadConfig()}
    assert getattr(AscendConfig(**base), LAYERWISE_FLASHMLA_OPTION) is False
    parsed = AscendConfig(**base, **{LAYERWISE_FLASHMLA_OPTION: True})
    assert getattr(parsed, LAYERWISE_FLASHMLA_OPTION) is True
    with pytest.raises(ValueError, match=LAYERWISE_FLASHMLA_OPTION):
        AscendConfig(**base, **{LAYERWISE_FLASHMLA_OPTION: "false"})


@pytest.mark.parametrize(
    ("architecture", "model_type"),
    [
        ("MistralLarge4ForCausalLM", "mistral_large_4"),
        ("MistralLarge4ForConditionalGeneration", "mistral_large4"),
        ("PixtralForConditionalGeneration", "mistral_large_4"),
        ("PixtralForConditionalGeneration", "mistral_large4"),
    ],
)
def test_validate_features_accepts_all_ml4_wrapper_architectures(architecture, model_type):
    for producer in (True, False):
        cfg = _make_config(producer, architecture=architecture, model_type=model_type)
        ascend_cfg = NS(
            enable_layerwise_flashmla_kv=True,
            kvpp_config=KVPPConfig(size=1),
            sparse_kv_offload_config=SparseKVOffloadConfig(enabled=False),
        )
        _validate_layerwise_flashmla_config(cfg, ascend_cfg)


@pytest.mark.parametrize(
    "bad",
    [
        "non_ml4_model",
        "wrong_draft",
        "explicit_fp8_draft",
        "fp16_model",
        "standalone_ascend_store",
        "standalone_mooncake",
        "pull_mode",
        "local_decode_benchmark",
        "kv_transform",
        "custom_child",
        "wrong_backend",
        "wrong_p_store_layerwise",
        "pp2",
        "dcp2",
        "tp8",
        "wrong_pcp",
        "kvpp_ascend_cfg",
        "sparse_offload_ascend_cfg",
        "shared_buffers",
        "store_tp_size",
        "d_lookup",
        "d_save",
    ],
)
def test_validate_features_fail_closed_matrix(bad):
    cfg = _make_config(True)
    ascend_cfg = NS(
        enable_layerwise_flashmla_kv=True,
        kvpp_config=KVPPConfig(size=1),
        sparse_kv_offload_config=SparseKVOffloadConfig(enabled=False),
    )
    children = cfg.kv_transfer_config.kv_connector_extra_config["connectors"]
    if bad == "non_ml4_model":
        cfg.model_config.architecture = "DeepseekV3ForCausalLM"
        cfg.model_config.hf_text_config.model_type = "deepseek_v3"
    elif bad == "wrong_draft":
        cfg.speculative_config.draft_model_config.architectures = ["OtherDraft"]
    elif bad == "explicit_fp8_draft":
        cfg.speculative_config.kv_cache_dtype = "fp8"
    elif bad == "fp16_model":
        cfg.model_config.dtype = torch.float16
    elif bad == "standalone_ascend_store":
        cfg.kv_transfer_config = NS(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"backend": "memcache", "use_layerwise": True},
        )
    elif bad == "standalone_mooncake":
        cfg.kv_transfer_config = NS(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_producer",
            kv_connector_extra_config={"use_layerwise": True},
        )
    elif bad == "pull_mode":
        children[0]["kv_connector_extra_config"]["use_layerwise"] = False
    elif bad == "local_decode_benchmark":
        children[0]["kv_connector_extra_config"]["local_decode_benchmark"] = True
    elif bad == "kv_transform":
        children[0]["kv_connector_extra_config"]["kv_transform"] = "bf16_to_c8"
    elif bad == "custom_child":
        children[0]["kv_connector_module_path"] = "custom.connector"
    elif bad == "wrong_backend":
        children[1]["kv_connector_extra_config"]["backend"] = "mooncake"
    elif bad == "wrong_p_store_layerwise":
        children[1]["kv_connector_extra_config"]["use_layerwise"] = False
    elif bad == "pp2":
        cfg.parallel_config.pipeline_parallel_size = 2
    elif bad == "dcp2":
        cfg.parallel_config.decode_context_parallel_size = 2
    elif bad == "tp8":
        cfg.parallel_config.tensor_parallel_size = 8
    elif bad == "wrong_pcp":
        cfg.parallel_config.prefill_context_parallel_size = 1
    elif bad == "kvpp_ascend_cfg":
        ascend_cfg.kvpp_config = KVPPConfig(size=2)
    elif bad == "sparse_offload_ascend_cfg":
        ascend_cfg.sparse_kv_offload_config = SparseKVOffloadConfig(enabled=True)
    elif bad == "shared_buffers":
        children[1]["kv_connector_extra_config"]["layerwise_num_shared_buffers"] = 2
    elif bad == "store_tp_size":
        children[1]["kv_connector_extra_config"]["store_tp_size"] = 2
    elif bad in ("d_lookup", "d_save"):
        cfg = _make_config(False)
        store = cfg.kv_transfer_config.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"]
        store["enable_lookup" if bad == "d_lookup" else "save_decode_cache"] = True

    with pytest.raises(ValueError, match=LAYERWISE_FLASHMLA_OPTION):
        _validate_layerwise_flashmla_config(cfg, ascend_cfg)


@pytest.mark.parametrize("producer", [True, False])
def test_selection_is_draft_only_and_retains_operator_checks(monkeypatch, producer):
    cfg = _make_config(producer)
    assert not use_component_major_mla_pd_layout(cfg)
    assert not _build_layer(monkeypatch, cfg, draft=False).impl.use_flashmla
    assert not _build_layer(monkeypatch, _make_config(producer, enabled=False)).impl.use_flashmla
    impl = _build_layer(monkeypatch, cfg, draft=True).impl
    assert impl.use_flashmla
    assert impl._flashmla_strided_kv_writer
    for attr, bad in (("num_heads", 129), ("use_pcp", True), ("fa_quant_layer", True)):
        with monkeypatch.context() as mp:
            mp.setattr(impl, attr, bad)
            assert not impl._can_use_flashmla()
    monkeypatch.setattr(mla_v1, "flashmla_supports_band", lambda ops: False)
    assert not impl._can_use_flashmla()


def test_single_raw_allocator_rejects_resolved_fp8_or_non_128_block(monkeypatch):
    cfg = _make_config(True)
    layer = _build_layer(monkeypatch, cfg, draft=True)
    base = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    spec = layer._get_ascend_cache_layout(cfg, base, is_draft=True)
    assert spec.mla_cache_layout == "token_interleaved"

    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *a, **kw: {DRAFT_LAYERS[0]: layer})
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda cfg: True)
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda cfg: False)

    # P0-2 allocation-time defense: resolved FP8 spec must fail closed.
    with pytest.raises(ValueError, match="128-token BF16"):
        attn_utils._uses_single_raw_mla_cache(cfg, DRAFT_LAYERS[0], replace(spec, dtype=torch.float8_e4m3fn))
    # Non-128 block size must also fail closed.
    with pytest.raises(ValueError, match="128-token BF16"):
        attn_utils._uses_single_raw_mla_cache(cfg, DRAFT_LAYERS[0], replace(spec, block_size=256))


def _allocate_and_register(monkeypatch, producer: bool, pad_bytes: int, fill_value: int = 23):
    cfg = _make_config(producer)
    validate_layerwise_flashmla_config(cfg)
    layers = cfg.compilation_config.static_forward_context
    layers.update({name: _build_layer(monkeypatch, cfg, draft=True) for name in DRAFT_LAYERS})
    base = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    spec = layers[DRAFT_LAYERS[0]]._get_ascend_cache_layout(cfg, base, is_draft=True)
    assert spec.mla_cache_layout == "token_interleaved"
    spec = replace(spec, page_size_padded=PAGE_BYTES + pad_bytes, is_draft=True)
    page_stride = spec.page_size_bytes
    caches = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * page_stride,
                layers=[name],
                layer_stride=page_stride,
                block_stride=page_stride,
                offset=0,
            )
            for name in DRAFT_LAYERS
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=DRAFT_LAYERS, kv_cache_spec=spec)],
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *a, **kw: layers)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda cfg: True)
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda cfg: False)
    assert attn_utils._uses_single_raw_mla_cache(cfg, DRAFT_LAYERS[0], spec)

    raw = attn_utils._allocate_kv_cache(caches, shared_layers={}, device=torch.device("cpu"))
    for (tensor,) in raw.values():
        tensor.fill_(fill_value)
    group = AttentionGroup(backend=AscendMLABackend, layer_names=DRAFT_LAYERS, kv_cache_spec=spec, kv_cache_group_id=0)
    views = attn_utils._reshape_kv_cache_v2(
        [group], raw, cache_dtype="fp8", kernel_block_sizes=[128], shared_kv_cache_layers={}, kv_cache_config=caches
    )
    for name, view in views.items():
        assert view.shape == (3, 128, 1, 576)
        assert view.stride(0) == page_stride // 2
        layers[name].bind_kv_cache((view,))
        wrapper = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)
        torch.nn.Module.__init__(wrapper)
        wrapper.mla_attn = layers[name]
        layers[name.removesuffix(".attn")] = wrapper

    worker_cls = MooncakePushConnectorWorker if producer else MooncakeBaseConnectorWorker
    worker = worker_cls.__new__(worker_cls)
    vars(worker).update(
        vllm_config=cfg,
        ascend_config=NS(kvpp_config=NS(size=1)),
        pp_rank=0,
        pp_size=1,
        pcp_rank=0,
        pcp_size=2 if producer else 1,
        tp_rank=0,
        tp_size=4,
        dcp_size=1,
        kv_cache_config=caches,
        engine_id="p" if producer else "d",
        te_rpc_port=9000,
        block_size=128,
        side_channel_host="127.0.0.1",
        handshake_port=5000,
        transform_executor=None,
        transform_name=None,
        _register_transfer_buffers=MagicMock(),
    )
    monkeypatch.setattr(base_worker, "validate_register_region_count", MagicMock())
    MooncakeBaseConnectorWorker.register_kv_caches(worker, views)
    return worker, views, raw, spec, caches


@pytest.mark.parametrize("pad_bytes", [0, 512])
def test_end_to_end_writer_allocation_pr1a_handshake_and_pr1b_keys(monkeypatch, pad_bytes):
    p_sentinel, d_sentinel = 23, 91
    p_worker, src_views, src_raw, spec, p_caches = _allocate_and_register(
        monkeypatch, True, pad_bytes, fill_value=p_sentinel
    )
    d_worker, dst_views, dst_raw, _, _ = _allocate_and_register(
        monkeypatch, False, 2 * pad_bytes, fill_value=d_sentinel
    )

    # Verify ML4 strided writer writes exact rows into single-raw fused pages under Pixtral wrapper.
    context = p_worker.vllm_config.compilation_config.static_forward_context
    model = AscendMistralLarge4DSparkForCausalLM.__new__(AscendMistralLarge4DSparkForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = NS(rotary_emb=NS(cos_sin_cache=None), layers=[])
    for name in DRAFT_LAYERS:
        wrapper = context[name.removesuffix(".attn")]
        impl = wrapper.impl
        assert impl._flashmla_strided_kv_writer and not impl.supports_prolog_v3_writer()
        impl._prepare_strided_kv_workspace()
        attn = NS(attn=wrapper, kv_lora_rank=512, kv_a_proj_with_mqa=lambda x: (x, None))
        model.model.layers.append(NS(self_attn=attn))

    slots = torch.tensor([127, 128, 250, -1, 257], dtype=torch.int32)
    rows = torch.arange(len(slots) * 576).reshape(-1, 576).remainder(211).to(torch.bfloat16)
    scatter_calls: list[tuple[int, int]] = []

    def stage(x, weight, cos, sin, indices, rope, nope, **kwargs):
        nope.flatten(0, 1)[: len(slots)].copy_(x[:, 0, :, :512])
        rope.flatten(0, 1)[: len(slots)].copy_(x[:, 0, :, 512:])

    def scatter(*, key, value, key_cache, value_cache, slot_mapping):
        scatter_calls.append((key_cache.data_ptr(), value_cache.data_ptr()))
        for i, slot in enumerate(slot_mapping.tolist()):
            if slot >= 0:
                b, t = divmod(slot, 128)
                key_cache[b, t].copy_(key[i])
                value_cache[b, t].copy_(value[i])

    monkeypatch.setattr(ml4, "gather_mla_rope", lambda *args: (None, None))
    monkeypatch.setattr(mla_v1.torch_npu, "npu_kv_rmsnorm_rope_cache", stage, raising=False)
    monkeypatch.setattr(mla_v1.DeviceOperator, "reshape_and_cache", staticmethod(scatter))
    model.precompute_and_store_context_kv(rows, torch.arange(len(slots)), slots)

    # Assert the writer actually mutated valid slots and preserved -1/unwritten/padding sentinels before transfer.
    assert len(scatter_calls) == len(DRAFT_LAYERS)
    p_page_stride = PAGE_BYTES + pad_bytes
    expected_src_raw = torch.full_like(src_raw[DRAFT_LAYERS[0]][0], p_sentinel)
    expected_src_view = (
        expected_src_raw.view(torch.bfloat16).view(3, p_page_stride // 2)[:, : 128 * 576].view(3, 128, 1, 576)
    )
    for i, slot in enumerate(slots.tolist()):
        if slot >= 0:
            b, t = divmod(slot, 128)
            expected_src_view[b, t, 0].copy_(rows[i])
    for name in DRAFT_LAYERS:
        assert torch.equal(src_raw[name][0], expected_src_raw)
        assert not torch.equal(src_views[name][1], dst_views[name][2])

    # Verify PR 1A handshake and byte transfer into D's heterogeneous-stride pages.
    thread = MooncakeMetadataThread.__new__(MooncakeMetadataThread)
    thread.engine_id, thread.pp_size, thread.pcp_size, thread.tp_size = "d", 1, 1, 4
    thread.use_kv_pp = False
    merged = thread._merge_metadata_by_pp_rank({(0, 0, tp): d_worker.transfer_metadata for tp in range(4)})
    remote_d = msgspec.msgpack.decode(
        msgspec.msgpack.encode(MooncakeTransferMetadataGroups("d", "127.0.0.1", 6000, 1, 1, 1, 4, False, merged)),
        type=MooncakeTransferMetadataGroups,
    )
    validate_mla_cache_layouts(p_worker.transfer_metadata, remote_d, require_remote_layers_covered=True)

    pp = remote_d.metadata_by_pp_rank[0]
    rank = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    req = LayerTransferRequest("req", np.array([1], np.uint64), np.array([2], np.uint64), 0, 128)
    batch = NS(partition=(0, 0, 1), requests=(req,))
    d_page_stride = PAGE_BYTES + 2 * pad_bytes
    for idx, name in enumerate(DRAFT_LAYERS):
        batch.layer_name = name
        src_addrs, dst_addrs, lens = MooncakePushConnectorWorker._build_attention_transfer_arrays(
            p_worker, batch, idx, idx, pp, rank, spec
        )
        assert lens.tolist() == [PAGE_BYTES]
        payload = src_views[name][1].view(torch.uint8).flatten()
        offset = int(dst_addrs[0]) - dst_raw[name][0].data_ptr()
        dst_raw[name][0][offset : offset + PAGE_BYTES].view(torch.uint8).copy_(payload)
        assert torch.equal(src_views[name][1], dst_views[name][2])
        assert torch.equal(dst_views[name][2, 0, 0], rows[1])
        assert torch.equal(dst_views[name][2, 122, 0], rows[2])
        assert torch.all(dst_raw[name][0][: 2 * d_page_stride] == d_sentinel)
        if pad_bytes > 0:
            assert torch.all(dst_raw[name][0][2 * d_page_stride + PAGE_BYTES :] == d_sentinel)

    # Verify PR 1B key isolation automatically activates from the real KVCacheConfig.
    keys = MemcacheBackend.bind_layerwise_keys(
        vllm_config=p_worker.vllm_config,
        kv_cache_config=p_caches,
        model_name="ml4",
        use_hybrid=False,
        grouped_block_size=[128],
    )
    assert keys.namespace == "mla-ti-g0-n3-b128-bfloat16-512x64-v1"
    assert keys.make_full_key(0, "abcd", 0, 0) == "ml4@abcd@0@layout:mla-ti-g0-n3-b128-bfloat16-512x64-v1"

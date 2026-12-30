# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU checks for the ML4 DSpARK cache ABI. No NPU execution or network traffic."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import msgspec
import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.flashmla import FlashMLADraftWindow
from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLABackend, AscendMLAImpl
from vllm_ascend.attention.utils import use_component_major_mla_pd_layout
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.ml4_flashmla_pool import ML4_POOL_OPTION, ml4_pool_draft, validate_ml4_pool
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeMetadataThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeTransferMetadataGroups,
    validate_ml4_flashmla,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)
from vllm_ascend.models.mistral_large4 import AscendMistralLarge4DSparkForCausalLM
from vllm_ascend.models.mistral_large4 import model as ml4
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention
from vllm_ascend.worker.v2 import attn_utils

NAMES = [f"model.layers.{index}.self_attn.attn" for index in range(72, 75)]
PAGE = 128 * 576 * 2


def test_ascend_config_registers_a_strict_opt_in():
    cfg = {"sparse_kv_offload_config": SparseKVOffloadConfig()}
    assert getattr(AscendConfig(**cfg), ML4_POOL_OPTION) is False
    assert getattr(AscendConfig(**cfg, **{ML4_POOL_OPTION: True}), ML4_POOL_OPTION) is True
    with pytest.raises(ValueError, match=ML4_POOL_OPTION):
        AscendConfig(**cfg, **{ML4_POOL_OPTION: "false"})


def config(producer, *, push=True, enabled=True):
    role = "kv_producer" if producer else "kv_consumer"
    pd = dict(kv_connector="MooncakeConnectorV2", kv_role=role, kv_connector_extra_config=dict(use_layerwise=push))
    store = dict(
        kv_connector="AscendStoreConnector",
        kv_role=role,
        kv_connector_extra_config=dict(backend="memcache", use_layerwise=producer),
    )
    return NS(
        additional_config={ML4_POOL_OPTION: enabled},
        cache_config=NS(cache_dtype="fp8", block_size=128),
        scheduler_config=NS(max_num_batched_tokens=8300 if producer else 256),
        compilation_config=NS(static_forward_context={}, cudagraph_capture_sizes=[]),
        model_config=NS(
            hf_config=NS(),
            hf_text_config=NS(model_type="mistral_large_4"),
            architecture="PixtralForConditionalGeneration",
        ),
        speculative_config=NS(
            method="dspark",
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


def build_layer(monkeypatch, cfg, *, draft=True):
    # Exercise the real shape, dtype, CP and connector gates. Only the A5 capability
    # and CANN operator detection are supplied in this CPU environment.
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
        _ml4_pool_flashmla=ml4_pool_draft(cfg, is_draft=draft),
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


@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize("push", [True, False])
def test_selection_is_draft_only_and_retains_operator_checks(monkeypatch, producer, push):
    cfg = config(producer, push=push)
    assert not use_component_major_mla_pd_layout(cfg)
    assert not build_layer(monkeypatch, cfg, draft=False).impl.use_flashmla
    assert not build_layer(monkeypatch, config(producer, push=push, enabled=False)).impl.use_flashmla
    impl = build_layer(monkeypatch, cfg).impl
    assert impl.use_flashmla
    for attr, bad in (("num_heads", 129), ("use_pcp", True), ("fa_quant_layer", True)):
        with monkeypatch.context() as mp:
            mp.setattr(impl, attr, bad)
            assert not impl._can_use_flashmla()
    monkeypatch.setattr(mla_v1, "flashmla_supports_band", lambda ops: False)
    assert not impl._can_use_flashmla()


@pytest.mark.parametrize(
    "bad", ["model", "custom", "count", "store", "role", "pp", "dcp", "reuse", "flag", "kvpp", "lookup", "save"]
)
def test_fail_closed(bad):
    cfg = config(True)
    children = cfg.kv_transfer_config.kv_connector_extra_config["connectors"]
    if bad == "model":
        cfg.speculative_config.draft_model_config.architectures = ["OtherDraft"]
    elif bad == "custom":
        children[0]["kv_connector_module_path"] = "other.module"
    elif bad == "count":
        children.append(children[0])
    elif bad == "store":
        children[1]["kv_connector_extra_config"]["backend"] = "mooncake"
    elif bad == "role":
        children[1]["kv_connector_extra_config"]["use_layerwise"] = False
    elif bad == "pp":
        cfg.parallel_config.pipeline_parallel_size = 2
    elif bad == "dcp":
        cfg.parallel_config.decode_context_parallel_size = 2
    elif bad == "reuse":
        children[1]["kv_connector_extra_config"]["layerwise_num_shared_buffers"] = 3
    elif bad == "flag":
        cfg.additional_config[ML4_POOL_OPTION] = "false"
    elif bad == "kvpp":
        cfg.additional_config["enable_kvpp"] = True
    elif bad in ("lookup", "save"):
        cfg = config(False)
        store = cfg.kv_transfer_config.kv_connector_extra_config["connectors"][1]
        store["kv_connector_extra_config"]["enable_lookup" if bad == "lookup" else "save_decode_cache"] = True
    with pytest.raises(ValueError, match=ML4_POOL_OPTION):
        ml4_pool_draft(cfg, is_draft=True)


def allocate(monkeypatch, producer, pad):
    cfg = config(producer)
    validate_ml4_pool(cfg)
    layers = cfg.compilation_config.static_forward_context
    layers.update({name: build_layer(monkeypatch, cfg) for name in NAMES})
    layer = layers[NAMES[0]]
    base = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    spec = layer._get_ascend_cache_layout(cfg, base, is_draft=True)
    assert spec.mla_cache_layout == "token_interleaved"
    spec = replace(spec, page_size_padded=PAGE + pad, is_draft=True)
    size = spec.page_size_bytes
    caches = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(size=3 * size, layers=[name], layer_stride=size, block_stride=size, offset=0)
            for name in NAMES
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=NAMES, kv_cache_spec=spec)],
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *a, **kw: layers)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda cfg: True)
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda cfg: False)
    assert attn_utils._uses_single_raw_mla_cache(cfg, NAMES[0], spec)
    raw = attn_utils._allocate_kv_cache(caches, shared_layers={}, device=torch.device("cpu"))
    for (tensor,) in raw.values():
        tensor.fill_(23)
    group = AttentionGroup(backend=AscendMLABackend, layer_names=NAMES, kv_cache_spec=spec, kv_cache_group_id=0)
    views = attn_utils._reshape_kv_cache_v2(
        [group], raw, cache_dtype="fp8", kernel_block_sizes=[128], shared_kv_cache_layers={}, kv_cache_config=caches
    )
    for name, view in views.items():
        assert view.shape == (3, 128, 1, 576) and view.stride(0) == size // 2
        layers[name].bind_kv_cache((view,))
        parts = AscendMistralLarge4DSparkForCausalLM._normalize_draft_kv_cache(layers[name].kv_cache, 512)
        assert layers[name].impl._is_token_fused_mla_cache(*parts)
        assert [v.shape[-1] for v in parts] == [512, 64]
        wrapper = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)
        torch.nn.Module.__init__(wrapper)
        wrapper.mla_attn = layers[name]
        layers[name.removesuffix(".attn")] = wrapper
        assert wrapper.impl is layers[name].impl
    worker_cls = MooncakePushConnectorWorker if producer else MooncakeBaseConnectorWorker
    worker = worker_cls.__new__(worker_cls)
    vars(worker).update(
        vllm_config=cfg,
        ascend_config=NS(kvpp_config=NS(size=1)),
        pcp_rank=0,
        tp_rank=0,
        tp_size=4,
        dcp_size=1,
        kv_cache_config=caches,
        engine_id="p" if producer else "d",
        te_rpc_port=9000,
        block_size=128,
        side_channel_host="127.0.0.1",
        handshake_port=5000,
        _register_transfer_buffers=MagicMock(),
    )
    # Exercise registration without starting the Push background threads.
    MooncakeBaseConnectorWorker.register_kv_caches(worker, views)
    md = worker.transfer_metadata
    assert md.ml4_flashmla_layers == tuple(NAMES)
    assert md.block_lens == [[PAGE]] * len(NAMES)
    assert md.block_strides == [[size]] * len(NAMES)
    return worker, views, raw, spec


@pytest.mark.parametrize("pad", [0, 512])
def test_draft_context_writes_the_registered_pages_with_a_bounded_workspace(monkeypatch, pad):
    p, source, _, _ = allocate(monkeypatch, True, pad)
    context = p.vllm_config.compilation_config.static_forward_context
    model = AscendMistralLarge4DSparkForCausalLM.__new__(AscendMistralLarge4DSparkForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = NS(rotary_emb=NS(cos_sin_cache=None), layers=[])
    for name in NAMES:
        wrapper = context[name.removesuffix(".attn")]
        impl = wrapper.impl
        assert impl._flashmla_strided_kv_writer and not impl.supports_prolog_v3_writer()
        impl._prepare_strided_kv_workspace()
        assert impl._strided_kv_workspace[2].numel() == 8300
        attn = NS(attn=wrapper, kv_lora_rank=512, kv_a_proj_with_mqa=lambda x: (x, None))
        model.model.layers.append(NS(self_attn=attn))
    slots = torch.tensor([127, 128, 250, -1, 257], dtype=torch.int32)
    rows = torch.arange(len(slots) * 576).reshape(-1, 576).remainder(211).to(torch.bfloat16)
    calls = []

    # Stand-ins only for RoPE lookup, the fused CANN op, and the device scatter.
    # The ML4 loop, view splitting, writer selection and staging are real.
    def stage(x, weight, cos, sin, indices, rope, nope, **kwargs):
        assert nope.is_contiguous() and rope.is_contiguous()
        assert indices.tolist() == list(range(len(slots)))
        assert kwargs["is_output_kv"] is False
        nope.flatten(0, 1)[: len(slots)].copy_(x[:, 0, :, :512])
        rope.flatten(0, 1)[: len(slots)].copy_(x[:, 0, :, 512:])

    def scatter(*, key, value, key_cache, value_cache, slot_mapping):
        calls.append(key_cache.data_ptr())
        assert value_cache.data_ptr() == key_cache.data_ptr() + 1024
        for i, slot in enumerate(slot_mapping.tolist()):
            if slot >= 0:
                b, t = divmod(slot, 128)
                key_cache[b, t].copy_(key[i])
                value_cache[b, t].copy_(value[i])

    monkeypatch.setattr(ml4, "gather_mla_rope", lambda *args: (None, None))
    monkeypatch.setattr(mla_v1.torch_npu, "npu_kv_rmsnorm_rope_cache", stage, raising=False)
    monkeypatch.setattr(mla_v1.DeviceOperator, "reshape_and_cache", staticmethod(scatter))
    model.precompute_and_store_context_kv(rows, torch.arange(len(slots)), slots)
    assert calls == [source[name].data_ptr() for name in NAMES]
    for name in NAMES:
        expected = torch.empty_like(source[name]).contiguous()
        expected.view(torch.uint8).fill_(23)
        for i, slot in enumerate(slots.tolist()):
            if slot >= 0:
                expected[slot // 128, slot % 128, 0].copy_(rows[i])
        assert torch.equal(source[name], expected)


def merged(worker):
    md = worker.transfer_metadata
    thread = MooncakeMetadataThread.__new__(MooncakeMetadataThread)
    pcp = worker.vllm_config.parallel_config.prefill_context_parallel_size
    thread.engine_id, thread.pp_size, thread.pcp_size, thread.tp_size = md.engine_id, 1, pcp, 4
    thread.use_kv_pp = False
    workers = {(0, rank, tp): md for rank in range(pcp) for tp in range(4)}
    groups = MooncakeTransferMetadataGroups(
        md.engine_id, "127.0.0.1", 6000, 1, pcp, 1, 4, False, thread._merge_metadata_by_pp_rank(workers)
    )
    workers[0, 0, 1] = replace(md, ml4_flashmla_layers=())
    with pytest.raises(ValueError, match="ml4_flashmla_layers"):
        thread._merge_metadata_by_pp_rank(workers)
    return msgspec.msgpack.decode(msgspec.msgpack.encode(groups), type=MooncakeTransferMetadataGroups)


@pytest.mark.parametrize("pad", [0, 512])
def test_real_views_registration_handshake_and_push(monkeypatch, pad):
    p, source, _, spec = allocate(monkeypatch, True, pad)
    d, dest, raw, _ = allocate(monkeypatch, False, 2 * pad)
    remote = merged(d)
    validate_ml4_flashmla(p.transfer_metadata, remote)
    validate_ml4_flashmla(d.transfer_metadata, merged(p))
    with pytest.raises(ValueError, match="layout mismatch"):
        validate_ml4_flashmla(replace(p.transfer_metadata, ml4_flashmla_layers=()), remote)
    pp = remote.metadata_by_pp_rank[0]
    legacy = replace(remote, metadata_by_pp_rank={0: replace(pp, ml4_flashmla_layers=())})
    with pytest.raises(ValueError, match="layout mismatch"):
        validate_ml4_flashmla(p.transfer_metadata, legacy)
    rank = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    req = LayerTransferRequest("request", np.array([1], np.uint64), np.array([2], np.uint64), 0, 128)
    batch = NS(partition=(0, 0, 1), requests=(req,))
    for i, name in enumerate(NAMES):
        source[name].copy_(torch.arange(source[name].numel()).reshape(source[name].shape) % 211 + i)
        batch.layer_name = name
        a, b, n = MooncakePushConnectorWorker._build_attention_transfer_arrays(p, batch, i, i, pp, rank, spec)
        assert (a.tolist(), b.tolist(), n.tolist()) == (
            [source[name][1].data_ptr()],
            [dest[name][2].data_ptr()],
            [PAGE],
        )
        # Execute the computed byte ranges against live CPU storage, guarding the padding.
        src = source[name][1].view(torch.uint8).flatten()
        offset = int(b[0]) - raw[name][0].data_ptr()
        raw[name][0][offset : offset + int(n[0])].view(torch.uint8).copy_(src)
        assert torch.equal(source[name][1], dest[name][2])
        assert torch.all(raw[name][0][:offset] == 23) and torch.all(raw[name][0][offset + PAGE :] == 23)
    with pytest.raises(ValueError, match="physical binding"):
        d.register_kv_caches({**dest, NAMES[0]: dest[NAMES[0]].view(3, 128, 2, 288)})
    d.vllm_config.compilation_config.static_forward_context.pop(NAMES[1])
    with pytest.raises(ValueError, match="registered DSpARK cache owners"):
        d.register_kv_caches(dest)


@pytest.mark.parametrize("length", [118, 2051, 2052, 131090, 132112])
def test_flashmla_three_noncausal_queries_share_the_last_window(length):
    win = 2051
    table = torch.arange(1172, dtype=torch.int32)[None, :]
    flash = NS(
        token_live=torch.ones(3, dtype=torch.bool),
        cu=torch.tensor([0, 3], dtype=torch.int32),
        cache_lens=torch.tensor([length]),
        block_table=table,
        used_q=torch.tensor([3]),
    )
    view = FlashMLADraftWindow(
        torch.arange(4, dtype=torch.int32),
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(3, 18, dtype=torch.int32),
    )
    view.refresh(flash, win)
    assert view.used_q.tolist() == [1, 1, 1]
    for pages, cache_len in zip(view.block_table, view.cache_lens.tolist(), strict=True):
        first = int(pages[0]) * 128
        assert first + cache_len == length
        assert first + max(cache_len - win, 0) == max(length - win, 0)
        assert torch.equal(pages, torch.arange(18) + first // 128)

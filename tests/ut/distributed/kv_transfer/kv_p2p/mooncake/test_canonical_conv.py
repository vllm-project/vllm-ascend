# SPDX-License-Identifier: Apache-2.0
import ctypes
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import canonical_conv as cc
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker

from .helpers import make_kv_cache_tensor, make_mamba_spec, make_pp_metadata
from .test_pull_worker import make_thread

NAME = "language_model.model.layers.20.linear_attn"
STRIDE = 2359296


def config(s=1, components=None, producer=False):
    extra = {} if components is None else {cc.OPTION: {"version": 1, "components": components}}
    return NS(
        kv_transfer_config=NS(
            kv_connector="MooncakeConnectorV2", kv_connector_extra_config=extra, is_kv_producer=producer
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=16,
        ),
        model_config=NS(
            hf_text_config=NS(
                model_type="qwen4_exp_text", linear_conv_kernel_dim=4, ple_conv_kernel_size=4, ngram_size=3
            )
        ),
        cache_config=NS(use_replayssm=False),
        speculative_config=NS(num_speculative_tokens=s, method="mtp"),
        compilation_config=NS(static_forward_context={NAME: NS(num_spec=s)}),
    )


def native_bank(s):
    raw = torch.full((3 * STRIDE // 2,), -17, dtype=torch.bfloat16)
    conv = raw.as_strided((3, 3 + s, 8192), (STRIDE // 2, 8192, 1))
    temporal = raw.view(torch.float32).as_strided((3, 32, 128, 128), (STRIDE // 4, 16384, 128, 1), (3 + s) * 8192 // 2)
    temporal.fill_(23)
    spec = replace(
        make_mamba_spec(),
        shapes=(tuple(conv.shape[1:]), tuple(temporal.shape[1:])),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    return spec, (conv, temporal)


def registered(monkeypatch, s, *, binding=None, name=NAME, cfg=None):
    spec, caches = native_bank(s) if binding is None else binding
    stride = caches[0].stride(0) * caches[0].element_size()
    worker = MooncakeBaseConnectorWorker.__new__(MooncakeBaseConnectorWorker)
    worker.vllm_config = config(s, ["gdn"]) if cfg is None else cfg
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.tp_rank, worker.tp_size, worker.pcp_rank, worker.pcp_size, worker.dcp_size = 0, 1, 0, 1, 1
    worker.kv_cache_config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            make_kv_cache_tensor(size=3 * stride, layers=[name], layer_stride=3 * stride, block_stride=stride)
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    worker.engine_id, worker.te_rpc_port = "P", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 16, "127.0.0.1", 5000
    monkeypatch.setattr(base_worker, "global_te", MagicMock())
    worker.register_kv_caches({name: caches})
    return worker, caches


@pytest.mark.parametrize("depth", [2, 7])
def test_registered_wire_native_p1_to_different_d_and_postread(monkeypatch, depth):
    p, pc = registered(monkeypatch, 1)
    d, dc = registered(monkeypatch, depth)
    pc[0][1, :3].fill_(7)
    pm = p.transfer_metadata
    dm = d.transfer_metadata
    assert pm.block_shapes == dm.block_shapes == [[(3, 8192), (32, 128, 128)]]
    assert pm.block_lens == dm.block_lens == [[49152, 2097152]]
    assert pm.block_strides == dm.block_strides == [[STRIDE, STRIDE]]
    assert pm.kv_caches_base_addr[0][1] - pm.kv_caches_base_addr[0][0] == 65536
    assert dm.kv_caches_base_addr[0][1] - dm.kv_caches_base_addr[0][0] == (3 + depth) * 8192 * 2
    remote = replace(
        make_pp_metadata(
            layer_names=[NAME],
            block_shapes=pm.block_shapes,
            block_lens=pm.block_lens,
            block_strides=pm.block_strides,
            tp_base_addrs={0: pm.kv_caches_base_addr},
        ),
        canonical_conv_layers=(NAME,),
    )
    remote = msgspec.msgpack.decode(msgspec.msgpack.encode(remote), type=type(remote))
    thread = make_thread(
        layer_names=[NAME],
        kv_cache_specs=d.kv_cache_specs,
        block_shapes=dm.block_shapes,
        block_lens=dm.block_lens,
        block_strides=dm.block_strides,
        kv_caches_base_addr=dm.kv_caches_base_addr,
        canonical_conv_layers=(NAME,),
        canonical_conv_scratch=d.canonical_conv_scratch,
    )
    src, dst, lengths = [], [], []
    post = thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 1, 1, {(0, 0): [("req-D", [1], [1])]}, remote, src, dst, lengths
    )
    assert post is not None
    # READ ABI names its local destinations src_addrs and remote origins dst_addrs.
    for local_addr, remote_addr, size in zip(src[0], dst[0], lengths[0]):
        ctypes.memmove(int(local_addr), int(remote_addr), int(size))
    assert torch.all(dc[0][1, :3] == 7)
    assert torch.all(dc[0][1, 3:] == -17)  # READ has not touched decoder scratch.
    post()
    assert torch.all(dc[0][1, :3] == 7)
    assert torch.all(dc[0][1, 3:] == 0)
    assert torch.all(dc[0][0] == -17) and torch.all(dc[0][2] == -17)
    assert torch.all(dc[1] == 23)
    # Peer must opt in even if a coincidental byte count would otherwise match.
    with pytest.raises(ValueError, match="contract mismatch"):
        thread._append_spec_transfer_addresses(
            0, 0, 0, 1, 1, 1, {(0, 0): [("req", [1], [1])]}, replace(remote, canonical_conv_layers=()), [], [], []
        )


def test_disabled_preserves_native_objects():
    spec, caches = native_bank(1)
    out_spec, out_caches, scratch = cc.canonical_binding(config(), NAME, spec, caches)
    assert out_spec is spec and out_caches is caches and scratch is None


@pytest.mark.parametrize(
    "field", ["tensor_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"]
)
def test_unsupported_topology(field):
    cfg = config(1, ["gdn"])
    setattr(cfg.parallel_config, field, 2)
    with pytest.raises(ValueError, match="TP=PCP=DCP"):
        cc.canonical_components(cfg)


@pytest.mark.parametrize(
    "bad",
    [
        False,
        {},
        {"version": True, "components": ["gdn"]},
        {"version": 1, "components": []},
        {"version": 1, "components": ["gdn", "gdn"]},
    ],
)
def test_invalid_opt_in(bad):
    cfg = config()
    cfg.kv_transfer_config.kv_connector_extra_config[cc.OPTION] = bad
    with pytest.raises(ValueError):
        cc.canonical_components(cfg)


def test_explicit_gdn_and_ple_components():
    assert cc.canonical_components(config(1, ["gdn", "ple"])) == ("gdn", "ple")


@pytest.mark.parametrize("direct_push", [False, True])
def test_push_has_no_canonical_pull_completion_protocol(direct_push):
    cfg = config(1, ["gdn"])
    if direct_push:
        cfg.kv_transfer_config.kv_connector = "MooncakePushConnector"
    else:
        cfg.kv_transfer_config.kv_connector_extra_config["use_layerwise"] = True
    with pytest.raises(ValueError, match="pull transfers"):
        cc.canonical_components(cfg)


def test_reject_common_padding_and_unknown_binding():
    spec, caches = native_bank(2)
    with pytest.raises(ValueError, match="native H.S"):
        cc.canonical_binding(config(1, ["gdn"]), NAME, spec, caches)
    with pytest.raises(ValueError, match="known Qwen4"):
        cc.canonical_binding(config(2, ["gdn"]), "other", spec, caches)


def test_producer_prefill_only_guard():
    cfg = config(1, ["gdn"], producer=True)
    req = NS(kv_transfer_params={"do_remote_decode": True}, sampling_params=NS(max_tokens=2))
    with pytest.raises(ValueError, match="max_tokens=1"):
        cc.validate_canonical_producer_request(cfg, req)
    req.sampling_params.max_tokens = 1
    cc.validate_canonical_producer_request(cfg, req)
    cfg.kv_transfer_config.is_kv_producer = False
    req.sampling_params.max_tokens = 1024
    cc.validate_canonical_producer_request(cfg, req)


@pytest.mark.parametrize("depth", [2, 7])
def test_ple_actual_consumer_suffix_origin_and_logical_scratch(monkeypatch, depth):
    name = "language_model.model.layers.1.ple"
    physical_rows, h = 18, 9
    conv = torch.full((3, physical_rows, 8192), -17, dtype=torch.bfloat16)
    spec = replace(
        make_mamba_spec(),
        shapes=((physical_rows, 8192),),
        dtypes=(torch.bfloat16,),
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )
    cfg = config(99, ["ple"])
    cfg.compilation_config.static_forward_context = {name: NS(conv_state_len=h, num_spec_tokens=depth)}
    worker, _ = registered(monkeypatch, depth, binding=(spec, (conv,)), name=name, cfg=cfg)
    origin = physical_rows - h - depth
    metadata = worker.transfer_metadata
    assert metadata.block_shapes == [[(h, 8192)]]
    assert metadata.block_lens == [[h * 8192 * 2]]
    assert metadata.kv_caches_base_addr == [[conv.data_ptr() + origin * 8192 * 2]]
    assert metadata.block_strides == [[conv.stride(0) * 2]]
    scratch = worker.canonical_conv_scratch[name]
    assert scratch.data_ptr() == conv.data_ptr() + (origin + h) * 8192 * 2
    cc.clear_loaded_scratch(scratch, [1, 1])
    assert torch.all(conv[1, : origin + h] == -17)
    assert torch.all(conv[1, origin + h :] == 0)
    assert torch.all(conv[0] == -17) and torch.all(conv[2] == -17)


def test_gdn_draft_uses_layer_depth_not_target_budget():
    spec, caches = native_bank(1)
    cfg = config(7, ["gdn"])
    cfg.compilation_config.static_forward_context[NAME].num_spec = 1
    wire, views, scratch = cc.canonical_binding(cfg, NAME, spec, caches)
    assert wire.shapes[0] == (3, 8192) and views[0].data_ptr() == caches[0].data_ptr()
    assert scratch.shape[1] == 1


@pytest.mark.parametrize("transfer", [False, True])
def test_native_target_and_draft_group_ownership(monkeypatch, transfer):
    worker, target = registered(monkeypatch, 1)
    name = "language_model.mtp.layers.0.linear_attn"
    spec, private = native_bank(1)
    worker.kv_cache_config.kv_cache_groups.append(
        KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec, enable_kv_transfer=transfer)
    )
    worker.kv_cache_config.kv_cache_tensors.append(
        make_kv_cache_tensor(size=3 * STRIDE, layers=[name], layer_stride=3 * STRIDE, block_stride=STRIDE)
    )
    worker.vllm_config.compilation_config.static_forward_context[name] = NS(num_spec=1)
    worker.register_kv_caches({NAME: target, name: private})
    assert worker.transfer_metadata.layer_names == ([NAME, name] if transfer else [NAME])
    assert set(worker.canonical_conv_scratch) == ({NAME, name} if transfer else {NAME})
    assert torch.all(private[0] == -17)


def test_scheduler_entry_rejects_multitoken_export_before_truncation():
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeBaseConnectorScheduler

    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.vllm_config = config(1, ["gdn"], producer=True)
    scheduler.need_truncate = True
    req = NS(
        kv_transfer_params={"do_remote_decode": True}, sampling_params=NS(max_tokens=2), prompt_token_ids=[1, 2, 3]
    )
    with pytest.raises(ValueError, match="max_tokens=1"):
        scheduler.on_new_request(req)
    assert req.prompt_token_ids == [1, 2, 3]


@pytest.mark.parametrize("depth", [2, 7])
def test_producer_deeper_mtp_rejected(depth):
    with pytest.raises(ValueError, match="ordinary MTP depth1"):
        cc.canonical_components(config(depth, ["gdn"], producer=True))


def test_producer_degenerate_tree_is_not_ordinary_mtp():
    cfg = config(1, ["gdn"], producer=True)
    cfg.additional_config = {"tree_spec_config": {"budget": 1}}
    with pytest.raises(ValueError, match="without a producer tree"):
        cc.canonical_components(cfg)


def test_npu_scratch_actual_device_guard_and_completion_order(monkeypatch):
    from contextlib import contextmanager

    calls = []
    device = NS(type="npu", index=1)
    scratch = NS(device=device, shape=(3, 2, 8192), index_fill_=lambda dim, ids, value: calls.append("zero"))

    @contextmanager
    def guard(selected):
        assert selected is device
        calls.append("guard")
        yield
        calls.append("guard-exit")

    def current_stream(selected):
        assert selected is device
        calls.append("cache-device-stream")
        return "stream1"

    def tensor(ids, **kwargs):
        assert kwargs["device"] is device and ids == [1]
        calls.append("ids-on-cache-device")
        return ids

    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            device=guard,
            current_stream=current_stream,
            Event=lambda: NS(
                record=lambda stream: calls.append("record-" + stream),
                synchronize=lambda: calls.append("device-complete"),
            ),
        ),
        raising=False,
    )
    cc.clear_loaded_scratch(scratch, [1, 1])
    calls.append("CPU-finishedqueue")
    assert calls == [
        "guard",
        "cache-device-stream",
        "ids-on-cache-device",
        "zero",
        "record-stream1",
        "device-complete",
        "guard-exit",
        "CPU-finishedqueue",
    ]

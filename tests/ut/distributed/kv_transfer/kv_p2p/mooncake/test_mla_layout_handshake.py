# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU tests for Mooncake V2 MLA cache-layout binding and handshake validation."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import msgspec
import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker, pull_worker, push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeMetadataThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
    validate_mla_cache_layouts,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)

DRAFT_LAYERS = [f"model.layers.{i}.self_attn.attn" for i in range(72, 75)]
BLOCK_SIZE = 128
WIDTH = 576
BF16_PAGE_BYTES = BLOCK_SIZE * WIDTH * 2


def _make_mla_spec(
    *,
    layout: str | None = "token_interleaved",
    dtype: torch.dtype = torch.bfloat16,
    block_size: int = BLOCK_SIZE,
    kv_lora_rank: int | None = 512,
    qk_rope_head_dim: int | None = 64,
    pad_bytes: int = 0,
) -> AscendMLAAttentionSpec:
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    base_bytes = block_size * WIDTH * elem_bytes
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=WIDTH,
        dtype=dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        mla_cache_layout=layout,
        contiguous_cache_components=(layout != "token_interleaved"),
        page_size_padded=base_bytes + pad_bytes if pad_bytes else None,
    )


def _register_worker(
    monkeypatch,
    *,
    engine_id: str,
    layer_names: list[str],
    spec: AscendMLAAttentionSpec,
    num_blocks: int = 3,
    pad_elems: int = 0,
    producer: bool = True,
    override_caches: dict[str, torch.Tensor | list[torch.Tensor]] | None = None,
    transform_executor: object | None = None,
):
    elem_bytes = torch.tensor([], dtype=spec.dtype).element_size()
    page_elems = spec.block_size * WIDTH
    stride_elems = page_elems + pad_elems
    stride_bytes = stride_elems * elem_bytes
    raw_buffers: dict[str, torch.Tensor] = {}
    caches: dict[str, torch.Tensor | list[torch.Tensor]] = {}
    tensors: list[KVCacheTensor] = []

    for name in layer_names:
        raw = torch.full((max(num_blocks, 1), stride_elems), 23, dtype=spec.dtype)
        raw_buffers[name] = raw
        if spec.mla_cache_layout == "token_interleaved":
            view = raw[:num_blocks, :page_elems].view(num_blocks, spec.block_size, 1, WIDTH)
            caches[name] = view
        else:
            nope_elems = spec.block_size * (spec.kv_lora_rank or 512)
            nope = raw[:num_blocks, :nope_elems].view(num_blocks, spec.block_size, 1, spec.kv_lora_rank or 512)
            rope = raw[:num_blocks, nope_elems:page_elems].view(
                num_blocks, spec.block_size, 1, spec.qk_rope_head_dim or 64
            )
            caches[name] = [nope, rope]
        tensors.append(
            KVCacheTensor(
                size=raw.nbytes,
                layers=[name],
                layer_stride=raw.nbytes,
                block_stride=stride_bytes,
                offset=0,
            )
        )

    if override_caches is not None:
        caches = override_caches

    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=[KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)],
    )
    worker_cls = MooncakePushConnectorWorker if producer else MooncakeBaseConnectorWorker
    worker = worker_cls.__new__(worker_cls)
    vars(worker).update(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
            cache_config=SimpleNamespace(kv_cache_layout=None),
        ),
        ascend_config=SimpleNamespace(kvpp_config=SimpleNamespace(size=1)),
        pp_rank=0,
        pp_size=1,
        pcp_rank=0,
        pcp_size=1,
        tp_rank=0,
        tp_size=4,
        dcp_size=1,
        kv_cache_config=kv_cache_config,
        engine_id=engine_id,
        te_rpc_port=9000,
        block_size=spec.block_size,
        side_channel_host="127.0.0.1",
        handshake_port=5000,
        transform_executor=transform_executor,
        transform_name="bf16_to_c8" if transform_executor is not None else None,
        _register_transfer_buffers=MagicMock(),
    )
    monkeypatch.setattr(base_worker, "validate_register_region_count", MagicMock())
    MooncakeBaseConnectorWorker.register_kv_caches(worker, caches)
    return worker, caches, raw_buffers, spec


def _merge_groups(
    md: MooncakeTransferMetadata, *, pcp_size: int = 1, tp_size: int = 4
) -> MooncakeTransferMetadataGroups:
    thread = MooncakeMetadataThread.__new__(MooncakeMetadataThread)
    thread.engine_id = md.engine_id
    thread.pp_size = 1
    thread.pcp_size = pcp_size
    thread.tp_size = tp_size
    thread.use_kv_pp = False
    workers = {(0, pcp, tp): md for pcp in range(pcp_size) for tp in range(tp_size)}
    merged = thread._merge_metadata_by_pp_rank(workers)
    groups = MooncakeTransferMetadataGroups(md.engine_id, "127.0.0.1", 6000, 1, pcp_size, 1, tp_size, False, merged)
    return msgspec.msgpack.decode(msgspec.msgpack.encode(groups), type=MooncakeTransferMetadataGroups)


@pytest.mark.parametrize("pad_elems", [0, 256])
def test_register_token_interleaved_bf16_and_push_copy_roundtrip(monkeypatch, pad_elems):
    p_worker, src_views, _, spec = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(pad_bytes=pad_elems * 2),
        pad_elems=pad_elems,
        producer=True,
    )
    d_worker, dst_views, dst_raw, _ = _register_worker(
        monkeypatch,
        engine_id="d",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(pad_bytes=pad_elems * 4),
        pad_elems=pad_elems * 2,
        producer=False,
    )

    expected_layouts = dict.fromkeys(DRAFT_LAYERS, "token_interleaved:bfloat16")
    assert p_worker.transfer_metadata.mla_cache_layouts == expected_layouts
    assert d_worker.transfer_metadata.mla_cache_layouts == expected_layouts
    assert p_worker.transfer_metadata.block_lens == [[BF16_PAGE_BYTES]] * len(DRAFT_LAYERS)

    remote_d = _merge_groups(d_worker.transfer_metadata, pcp_size=1, tp_size=4)
    validate_mla_cache_layouts(p_worker.transfer_metadata, remote_d, require_remote_layers_covered=True)

    pp = remote_d.metadata_by_pp_rank[0]
    rank = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    req = LayerTransferRequest("req-1", np.array([1], np.uint64), np.array([2], np.uint64), 0, BLOCK_SIZE)
    batch = SimpleNamespace(partition=(0, 0, 1), requests=(req,))

    for idx, name in enumerate(DRAFT_LAYERS):
        src_views[name].copy_(torch.arange(src_views[name].numel()).reshape(src_views[name].shape) % 211 + idx)
        batch.layer_name = name
        src_addrs, dst_addrs, lens = MooncakePushConnectorWorker._build_attention_transfer_arrays(
            p_worker, batch, idx, idx, pp, rank, spec
        )
        assert (src_addrs.tolist(), dst_addrs.tolist(), lens.tolist()) == (
            [src_views[name][1].data_ptr()],
            [dst_views[name][2].data_ptr()],
            [BF16_PAGE_BYTES],
        )
        payload = src_views[name][1].view(torch.uint8).flatten()
        offset_bytes = int(dst_addrs[0]) - dst_raw[name].data_ptr()
        dst_u8 = dst_raw[name].view(torch.uint8).flatten()
        dst_u8[offset_bytes : offset_bytes + int(lens[0])].copy_(payload)
        assert torch.equal(src_views[name][1], dst_views[name][2])
        assert torch.all(dst_raw[name][[0, 1]] == 23)
        if pad_elems > 0:
            assert torch.all(dst_raw[name][2, BLOCK_SIZE * WIDTH :] == 23)


def test_register_token_interleaved_fp8_with_640_byte_stride_budget(monkeypatch):
    # QuantFlashMLA stores 576 FP8 elements per token inside a 640-byte stride budget.
    spec = _make_mla_spec(dtype=torch.float8_e4m3fn, pad_bytes=BLOCK_SIZE * 64)
    worker, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=[DRAFT_LAYERS[0]],
        spec=spec,
        pad_elems=BLOCK_SIZE * 64,
        producer=False,
    )
    assert worker.transfer_metadata.mla_cache_layouts == {DRAFT_LAYERS[0]: "token_interleaved:float8_e4m3fn"}


def test_register_component_major_leaves_mla_cache_layouts_empty(monkeypatch):
    worker, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=[DRAFT_LAYERS[0]],
        spec=_make_mla_spec(layout="component_major"),
        producer=False,
    )
    assert worker.transfer_metadata.mla_cache_layouts == {}


@pytest.mark.parametrize(
    "bad_case", ["zero_blocks", "two_tensors", "bad_shape", "bad_dtype", "non_contig", "transform"]
)
def test_register_rejects_invalid_token_interleaved_bindings(monkeypatch, bad_case):
    spec = _make_mla_spec()
    layer = DRAFT_LAYERS[0]
    num_blocks = 0 if bad_case == "zero_blocks" else 3
    override = None
    executor = None

    if bad_case == "two_tensors":
        override = {
            layer: [
                torch.empty(3, BLOCK_SIZE, 1, 512, dtype=torch.bfloat16),
                torch.empty(3, BLOCK_SIZE, 1, 64, dtype=torch.bfloat16),
            ]
        }
    elif bad_case == "bad_shape":
        override = {layer: torch.empty(3, BLOCK_SIZE, 2, 288, dtype=torch.bfloat16)}
    elif bad_case == "bad_dtype":
        override = {layer: torch.empty(3, BLOCK_SIZE, 1, WIDTH, dtype=torch.float16)}
    elif bad_case == "non_contig":
        big = torch.empty(3, BLOCK_SIZE, 1, WIDTH + 8, dtype=torch.bfloat16)
        override = {layer: big[..., :WIDTH]}
    elif bad_case == "transform":
        executor = SimpleNamespace(layers={}, bind=lambda *a, **kw: True)

    with pytest.raises(ValueError, match="physical binding|kv_transform"):
        _register_worker(
            monkeypatch,
            engine_id="p",
            layer_names=[layer],
            spec=spec,
            num_blocks=num_blocks,
            override_caches=override,
            transform_executor=executor,
            producer=False,
        )


def test_scheduler_merge_rejects_cross_rank_mla_layout_divergence(monkeypatch):
    worker, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="d",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(),
        producer=False,
    )
    md = worker.transfer_metadata
    thread = MooncakeMetadataThread.__new__(MooncakeMetadataThread)
    thread.engine_id, thread.pp_size, thread.pcp_size, thread.tp_size = "d", 1, 1, 4
    thread.use_kv_pp = False
    workers = {(0, 0, tp): md for tp in range(4)}
    workers[(0, 0, 2)] = replace(md, mla_cache_layouts={})
    with pytest.raises(ValueError, match="mla_cache_layouts"):
        thread._merge_metadata_by_pp_rank(workers)


def test_handshake_rejects_missing_d_layer_on_push_and_layout_mismatch(monkeypatch):
    p_two, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=DRAFT_LAYERS[:2],
        spec=_make_mla_spec(),
        producer=True,
    )
    d_three, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="d",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(),
        producer=False,
    )
    remote_d = _merge_groups(d_three.transfer_metadata)

    # P0-1 regression: P missing D's 3rd draft layer must fail closed on Push even when shared 2 layers match.
    with pytest.raises(ValueError, match="missing layers required by remote decode"):
        validate_mla_cache_layouts(p_two.transfer_metadata, remote_d, require_remote_layers_covered=True)

    # Mismatch: P token_interleaved vs D legacy/FIA empty mla_cache_layouts.
    p_three, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(),
        producer=True,
    )
    legacy_pp = replace(remote_d.metadata_by_pp_rank[0], mla_cache_layouts={})
    legacy_remote = replace(remote_d, metadata_by_pp_rank={0: legacy_pp})
    with pytest.raises(ValueError, match="layout mismatch"):
        validate_mla_cache_layouts(p_three.transfer_metadata, legacy_remote, require_remote_layers_covered=True)

    # Reverse mismatch: P FIA ({}) vs D token_interleaved.
    p_fia = replace(p_three.transfer_metadata, mla_cache_layouts={})
    with pytest.raises(ValueError, match="layout mismatch"):
        validate_mla_cache_layouts(p_fia, remote_d, require_remote_layers_covered=True)

    # Dtype mismatch: BF16 vs FP16.
    fp16_pp = replace(
        remote_d.metadata_by_pp_rank[0],
        mla_cache_layouts=dict.fromkeys(DRAFT_LAYERS, "token_interleaved:float16"),
    )
    with pytest.raises(ValueError, match="layout mismatch"):
        validate_mla_cache_layouts(
            p_three.transfer_metadata,
            replace(remote_d, metadata_by_pp_rank={0: fp16_pp}),
            require_remote_layers_covered=True,
        )


def test_push_and_pull_workers_enforce_layout_validation_before_transfer(monkeypatch):
    p_worker, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(),
        producer=True,
    )
    d_fia_worker, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="d",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(layout="component_major"),
        producer=False,
    )
    remote_fia = _merge_groups(d_fia_worker.transfer_metadata)

    # Push _get_remote_metadata rejects mismatch before any WRITE can be scheduled.
    p_worker._zmq_context = Mock()
    p_worker.kvpp_layer_owners = {}
    monkeypatch.setattr(push_worker, "make_zmq_socket", Mock(return_value=Mock()))
    monkeypatch.setattr(push_worker, "ensure_zmq_send", Mock())
    monkeypatch.setattr(push_worker, "ensure_zmq_recv", Mock(return_value=msgspec.msgpack.encode(remote_fia)))
    params = dict(scheduler_address="tcp://127.0.0.1:9000", consumer_engine_id="d")
    with pytest.raises(ValueError, match="layout mismatch"):
        MooncakePushConnectorWorker._get_remote_metadata(p_worker, params)

    # Pull _build_remote_transfer_layout rejects mismatch before building any READ plan.
    pull_thread = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    pull_thread.local_metadata = p_worker.transfer_metadata
    with pytest.raises(ValueError, match="layout mismatch"):
        pull_worker.MooncakePullRecvingThread._build_remote_transfer_layout(pull_thread, remote_fia)


def test_metadata_rejects_unknown_layer_in_mla_cache_layouts(monkeypatch):
    worker, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=[DRAFT_LAYERS[0]],
        spec=_make_mla_spec(),
        producer=False,
    )
    md = worker.transfer_metadata
    with pytest.raises(ValueError, match="unknown layers"):
        replace(md, mla_cache_layouts={"nonexistent.layer": "token_interleaved:bfloat16"})

    remote = _merge_groups(md)
    pp = remote.metadata_by_pp_rank[0]
    with pytest.raises(ValueError, match="unknown layers"):
        MooncakePPTransferMetadata(
            block_size=pp.block_size,
            cp_kv_cache_interleave_size=pp.cp_kv_cache_interleave_size,
            num_blocks=pp.num_blocks,
            layer_names=pp.layer_names,
            layer_dcp_sizes=pp.layer_dcp_sizes,
            layer_block_sizes=pp.layer_block_sizes,
            group_indices=pp.group_indices,
            block_strides=pp.block_strides,
            block_lens=pp.block_lens,
            block_shapes=pp.block_shapes,
            block_size_scales=pp.block_size_scales,
            dcp_sharded=pp.dcp_sharded,
            metadata_by_pcp_rank=pp.metadata_by_pcp_rank,
            indexer_replication_sizes=pp.indexer_replication_sizes,
            mla_cache_layouts={"nonexistent.layer": "token_interleaved:bfloat16"},
        )


def test_push_rejects_pp_or_kvpp_with_token_interleaved_but_keeps_legacy_pp_push(monkeypatch):
    p_partial_ti, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=DRAFT_LAYERS[:2],
        spec=_make_mla_spec(),
        producer=True,
    )
    p_partial_fia, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="p",
        layer_names=DRAFT_LAYERS[:2],
        spec=_make_mla_spec(layout="component_major"),
        producer=True,
    )
    d_ti, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="d",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(),
        producer=False,
    )
    d_fia, _, _, _ = _register_worker(
        monkeypatch,
        engine_id="d",
        layer_names=DRAFT_LAYERS,
        spec=_make_mla_spec(layout="component_major"),
        producer=False,
    )
    remote_ti = _merge_groups(d_ti.transfer_metadata)
    remote_fia = _merge_groups(d_fia.transfer_metadata)
    params = dict(scheduler_address="tcp://127.0.0.1:9000", consumer_engine_id="d")

    monkeypatch.setattr(push_worker, "make_zmq_socket", Mock(return_value=Mock()))
    monkeypatch.setattr(push_worker, "ensure_zmq_send", Mock())

    # PP=2 Push when D declares token_interleaved (even if P stage has only FIA layers) must fail closed.
    p_partial_fia._zmq_context = Mock()
    p_partial_fia.pp_size = 2
    p_partial_fia.kvpp_layer_owners = {}
    monkeypatch.setattr(push_worker, "ensure_zmq_recv", Mock(return_value=msgspec.msgpack.encode(remote_ti)))
    with pytest.raises(ValueError, match="requires PP=1 without KVPP"):
        MooncakePushConnectorWorker._get_remote_metadata(p_partial_fia, params)

    # KVPP Push when D declares token_interleaved must fail closed.
    p_partial_ti._zmq_context = Mock()
    p_partial_ti.pp_size = 1
    p_partial_ti.kvpp_layer_owners = {DRAFT_LAYERS[0]: 0}
    with pytest.raises(ValueError, match="requires PP=1 without KVPP"):
        MooncakePushConnectorWorker._get_remote_metadata(p_partial_ti, params)

    # PP=2 Push when P declares token_interleaved and D is legacy FIA must also fail closed.
    p_partial_ti.pp_size = 2
    p_partial_ti.kvpp_layer_owners = {}
    monkeypatch.setattr(push_worker, "ensure_zmq_recv", Mock(return_value=msgspec.msgpack.encode(remote_fia)))
    with pytest.raises(ValueError, match="requires PP=1 without KVPP"):
        MooncakePushConnectorWorker._get_remote_metadata(p_partial_ti, params)

    # Legacy PP=2 Push with no token-interleaved layouts on either peer keeps existing behavior.
    p_partial_fia.pp_size = 2
    p_partial_fia.kvpp_layer_owners = {}
    returned = MooncakePushConnectorWorker._get_remote_metadata(p_partial_fia, params)
    assert returned.engine_id == "d"

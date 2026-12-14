# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU unit tests for model-agnostic PartialKVHandoffDescriptor and Mooncake V2 P1->R->D."""

from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from cachetools import LRUCache, TTLCache
from vllm.exceptions import VLLMValidationError
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_config_builder import _attach_transfer_and_speculation_metadata
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
    PartialKVHandoffDescriptor,
    build_strict_partial_kv_handoff_descriptor,
    declared_kwarg,
    resolve_partial_kv_handoff_descriptor,
    select_partial_kv_transfer_groups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeBaseConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    PARTIAL_KV_PARAM_KEYS,
    MooncakeConnectorMetadata,
    ReqMeta,
    is_partial_kv_handoff_params,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    MooncakePullRecvingThread,
    _MemFabricPullWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import MooncakePushConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
from vllm_ascend.patch.platform import patch_kv_cache_owner_map
from vllm_ascend.patch.platform.patch_engine_core import _preprocess_add_request_patch
from vllm_ascend.utils import vllm_version_is

from .helpers import (
    make_blocks,
    make_circular_spec,
    make_full_spec,
    make_mamba_spec,
    make_metadata_groups,
    make_pp_metadata,
    make_request,
    make_transfer_metadata,
)

_NS = SimpleNamespace


def _mla(ratio: int = 1) -> AscendMLAAttentionSpec:
    return AscendMLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=512, dtype=torch.bfloat16, tokens_per_state=ratio
    )


def _swa(*, replay: bool = True) -> AscendSlidingWindowMLASpec:
    kw = declared_kwarg(AscendSlidingWindowMLASpec, "bounded_replay", replay)
    return AscendSlidingWindowMLASpec(
        block_size=64, num_kv_heads=1, head_size=512, dtype=torch.bfloat16, sliding_window=128, alignment=None, **kw
    )


def _group(specs: dict[str, Any], *, xfer: bool = True, is_swa: bool = False, replay: bool = False) -> Any:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec

    cfgs = {
        k: MambaManager.layer_config(s)
        if isinstance(s, MambaSpec)
        else SlidingWindowManager.layer_config(s, sliding_window=128, bounded_replay=replay)
        if is_swa
        else FullAttentionManager.layer_config(s)
        for k, s in specs.items()
    }
    return KVCacheGroup.from_layers(cfgs, enable_kv_transfer=xfer)


def _hybrid_groups(*, num_swa: int = 2, strict: bool = False, replay: bool = True) -> list[Any]:
    mla, swa = _mla(), _swa(replay=replay)
    swa_g = [
        _group({f"model.layers.{i}.swa_cache": swa}, xfer=not strict, is_swa=True, replay=replay)
        for i in range(num_swa)
    ]
    return [
        _group({"model.layers.0.long_kv_cache": mla, "model.layers.0.indexer.k_cache": mla}),
        _group({"model.layers.0.state_ring": make_circular_spec(64)}, xfer=not strict),
        *swa_g,
    ]


def _kv_cfg(groups: list[Any]) -> SimpleNamespace:
    tids = tuple(i for i, g in enumerate(groups) if getattr(g, "enable_kv_transfer", True))
    return _NS(kv_cache_groups=groups, transfer_group_ids=tids, hash_block_size=64)


def _vllm_cfg(*, role: str = "kv_both", replay: bool = True) -> Any:
    is_p, is_c = role in ("kv_producer", "kv_both"), role in ("kv_consumer", "kv_both")
    kt = _NS(kv_role=role, is_kv_producer=is_p, is_kv_consumer=is_c, kv_connector="MooncakeConnectorV2")
    kt.kv_connector_extra_config, kt.kv_port, kt.engine_id = {}, 20000, f"engine-{role}"
    kt.kv_load_failure_policy, kt.get_from_extra_config = "recompute", lambda _k, default=None: default
    pc = _NS(pipeline_parallel_size=1, tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=1)
    pc.decode_context_parallel_size, pc.data_parallel_index, pc.cp_kv_cache_interleave_size = 1, 0, 64
    mc = _NS(hf_config=_NS(compress_ratios=[1, 1]), hf_text_config=_NS(num_key_value_heads=1))
    mc.is_deepseek_mla, mc.use_mla = True, True
    cc = _NS(block_size=64, swa_bounded_replay=replay)
    vc = _NS(kv_transfer_config=kt, cache_config=cc, model_config=mc, parallel_config=pc)
    vc.speculative_config, vc.num_hash_lookahead_tokens = None, 0
    return vc


def _sched(*, role: str, groups: list[Any], replay: bool = True) -> MooncakePullConnectorScheduler:
    vc, kc = _vllm_cfg(role=role, replay=replay), _kv_cfg(groups)
    kt = vc.kv_transfer_config
    s = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    s.vllm_config, s.kv_transfer_config, s.kv_cache_config = vc, kt, kc
    s.engine_id, s.block_size, s.dcp_size = f"engine-{role}", 64, 1
    s.side_channel_host, s.side_channel_port = "127.0.0.1", 21000
    s.kv_cache_groups, s.group_block_size = groups, [64] * len(groups)
    s.group_unique_specs = [MooncakeBaseConnectorScheduler._get_group_unique_specs(g) for g in groups]
    s._logged_mamba_allocation, s._partial_kv_handoff = True, resolve_partial_kv_handoff_descriptor(kc, vc)
    s._reqs_need_recv, s._reqs_need_send, s._reqs_in_batch, s._reqs_recv_info = {}, {}, set(), {}
    s._validated_producer_leases, s._kv_lease_duration = TTLCache(maxsize=16, ttl=60), 120
    s._sending_thread = MagicMock() if kt.is_kv_producer else None
    s._recving_thread = MagicMock() if kt.is_kv_consumer else None
    s._heartbeat_thread = MagicMock() if kt.is_kv_consumer else None
    s.need_truncate = s._needs_prefill_token_truncation()
    return s


def _req(req_id: str, plen: int, params: dict[str, Any], **kw: Any) -> SimpleNamespace:
    toks = list(range(plen))
    kw.update(request_id=req_id, prompt_token_ids=toks, _all_token_ids=toks.copy(), num_prompt_tokens=plen)
    return make_request(kv_transfer_params=params, **kw)


def _inbound(*, rid: str = "req-e", plen: int = 129, partial: bool = True, ng: int = 4) -> dict[str, Any]:
    blocks = ([1, 2], *([] for _ in range(ng - 1))) if partial else tuple([i + 1] for i in range(ng))
    p: dict[str, Any] = dict(do_remote_prefill=True, do_remote_decode=True, remote_block_ids=blocks)
    p.update(remote_host="127.0.0.1", remote_port=21000, remote_request_id=rid, remote_engine_id="eng-e")
    p["remote_kv_lease_duration"] = 120
    if partial:
        p.update(cache_only=True, remote_num_prompt_tokens=plen, remote_num_cached_tokens=128)
    return p


def _recv_thread(
    specs: list[Any],
    spec_idx: list[int],
    layers: list[str],
    groups: list[int],
    desc: PartialKVHandoffDescriptor,
    *,
    tp_size: int = 1,
    strides: list[list[int]] | None = None,
    shapes: list[list[tuple[int, ...]]] | None = None,
) -> MooncakePullRecvingThread:
    n = len(layers)
    st = strides or [[128]] * n
    kw: dict[str, Any] = dict(layer_names=layers, group_indices=groups, layer_block_sizes=[64] * n)
    kw.update(dcp_sharded=[False] * n, block_strides=st, block_lens=st, block_shapes=shapes or [[(1, 64, 2)]] * n)
    meta = make_transfer_metadata(engine_id="engine-r", **kw)
    lm = replace(meta, block_size=64, cp_kv_cache_interleave_size=64, num_blocks=16)
    t = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    for k in ("layer_names", "layer_block_sizes", "group_indices", "kv_caches_base_addr"):
        setattr(t, k, getattr(lm, k))
    for k in ("block_strides", "block_lens", "block_shapes", "block_size_scales"):
        setattr(t, k, getattr(lm, k))
    t.engine, t.vllm_config, t.local_metadata = MagicMock(), _vllm_cfg(), lm
    t.kv_cache_specs, t.spec_indices = specs, spec_idx
    t.kv_cache_config = _NS(kv_cache_groups=[_NS(host_resident=False)] * (max(groups) + 1))
    t.tp_rank, t.tp_size, t.pcp_rank, t.pcp_size, t.dcp_rank, t.dcp_size = 0, tp_size, 0, 1, 0, 1
    t.partial_kv_handoff = desc
    t._partial_transferable_groups = frozenset(desc.transferable_group_ids)
    t._partial_rebuild_groups = frozenset(desc.rebuild_group_ids)
    t._partial_transferable_layers = frozenset(desc.transferable_layer_names)
    t.remote_metadata_lock = threading.Lock()
    t.remote_metadata, t.remote_tp_rank_groups, t.remote_layer_index_pairs = LRUCache(16), LRUCache(16), LRUCache(16)
    return t


def _req_meta(eng_id: str, remote_id: str = "e-req") -> ReqMeta:
    loc, full = ([11, 12, 13], [21, 22]), ([10, 11, 12, 13], [20, 21, 22])
    rem: tuple[list[int], list[int]] = ([100, 101, 102, 103], [])
    return ReqMeta(loc, 256, 128, 64, rem, "127.0.0.1", 6000, eng_id, remote_id, 257, full, partial_kv=True)


def test_partial_kv_descriptor_classification_and_role_gating() -> None:
    desc = PartialKVHandoffDescriptor((0,), (1, 2), ("l0.kv", "l0.idx"), 64, strict_outbound=True)
    assert (desc.align_tokens(130), desc.align_tokens(63)) == (128, 0)
    for args, pat in (
        (((0, 1), (1, 2), ("l0.kv",), 64), "disjoint"),
        (((0,), (1,), ("l0.kv",), True), "positive int"),
        (((), (1,), ("l0.kv",), 64), "non-empty"),
    ):
        with pytest.raises(ValueError, match=pat):
            PartialKVHandoffDescriptor(*args)  # type: ignore[arg-type]

    full_groups = _hybrid_groups()
    narrowed = select_partial_kv_transfer_groups(full_groups)
    assert [g.enable_kv_transfer for g in narrowed] == [True, False, False, False]
    strict_desc = build_strict_partial_kv_handoff_descriptor(narrowed)
    assert strict_desc.strict_outbound and strict_desc.transferable_group_ids == (0,)
    assert strict_desc.rebuild_group_ids == (1, 2, 3)
    assert resolve_partial_kv_handoff_descriptor(_kv_cfg(narrowed)) == strict_desc
    refiner = resolve_partial_kv_handoff_descriptor(_kv_cfg(full_groups))
    assert refiner is not None and not refiner.strict_outbound
    assert resolve_partial_kv_handoff_descriptor(_kv_cfg([full_groups[0]])) is None

    assert MooncakePullConnectorScheduler.supports_kv_both and MooncakePullConnectorWorker.supports_kv_both
    for cls in (
        MooncakeBaseConnectorScheduler,
        MooncakeBaseConnectorWorker,
        MooncakePushConnectorScheduler,
        MooncakePushConnectorWorker,
        _MemFabricPullWorker,
    ):
        assert not cls.supports_kv_both
    vc = _vllm_cfg(role="kv_both")
    with pytest.raises(ValueError, match="exactly one KV transfer role"):
        MooncakeBaseConnectorScheduler(vc, "eng-base", _kv_cfg(full_groups))
    with pytest.raises(ValueError, match="strict partial-KV"):
        MooncakePullConnectorScheduler(vc, "eng-r", _kv_cfg(narrowed))


def test_kv_cache_config_declares_partial_kv_handoff_scheduler_metadata_field() -> None:
    narrowed = select_partial_kv_transfer_groups(_hybrid_groups())
    strict_desc = build_strict_partial_kv_handoff_descriptor(narrowed)

    enabled_vc = _NS(
        additional_config={"layer_pruned_kv_prefill": True},
        kv_transfer_config=_NS(
            kv_role="kv_producer",
            is_kv_producer=True,
            is_kv_consumer=False,
            kv_connector="MooncakeConnectorV2",
            kv_connector_extra_config={},
        ),
        speculative_config=None,
    )
    enabled_kc = _attach_transfer_and_speculation_metadata(enabled_vc, cast(Any, _kv_cfg(narrowed)))
    assert getattr(enabled_kc, "partial_kv_handoff", None) == strict_desc
    assert "partial_kv_handoff" in enabled_kc.scheduler_metadata_fields
    assert "kv_transfer_config" in enabled_kc.scheduler_metadata_fields
    if not vllm_version_is("0.35.0"):
        with patch("vllm.v1.core.kv_cache_planning.plan_kv_cache", return_value=(_NS(), [enabled_kc])):
            scheduler_kc, _ = patch_kv_cache_owner_map._plan_kv_cache(enabled_vc, {}, 0, [])
        assert scheduler_kc.partial_kv_handoff == strict_desc
        assert scheduler_kc.kv_transfer_config is enabled_vc.kv_transfer_config

    disabled_vc = _NS(
        additional_config={"layer_pruned_kv_prefill": False},
        kv_transfer_config=enabled_vc.kv_transfer_config,
        speculative_config=None,
    )
    disabled_kc = _attach_transfer_and_speculation_metadata(disabled_vc, cast(Any, _kv_cfg(narrowed)))
    assert not hasattr(disabled_kc, "partial_kv_handoff")
    assert disabled_kc.scheduler_metadata_fields == ("kv_transfer_config",)


@pytest.mark.parametrize("wire_key", PARTIAL_KV_PARAM_KEYS)
def test_erd_three_stage_scheduler_handoff_and_flag_clearing(wire_key: str) -> None:
    e_sched = _sched(role="kv_producer", groups=_hybrid_groups(strict=True))
    e_req = _req(
        "req-e",
        257,
        {"do_remote_decode": True, "cache_only": True},
        num_computed_tokens=257,
        status=RequestStatus.FINISHED_STOPPED,
        output_token_ids=[],
    )
    e_sched.on_new_request(e_req)
    assert e_req.num_prompt_tokens == 257
    delay_e, e_out = e_sched.request_finished(e_req, ([10, 11, 12, 13, 14], [1], [20, 21], [30, 31]))
    assert delay_e and e_out is not None and "last_token_id" not in e_out
    assert (e_out["cache_only"], e_out["remote_num_prompt_tokens"], e_out["remote_num_cached_tokens"]) == (
        True,
        257,
        256,
    )
    assert e_out["remote_block_ids"] == ([10, 11, 12, 13], [], [], [])

    r_sched = _sched(role="kv_both", groups=_hybrid_groups(num_swa=3))
    r_params = {**e_out, "do_remote_decode": True, wire_key: True}
    if wire_key != "cache_only":
        r_params.pop("cache_only", None)
    r_req = _req("req-r", 257, r_params, num_computed_tokens=0, status=RequestStatus.RUNNING, output_token_ids=[])
    r_sched.on_new_request(r_req)
    assert r_req.num_prompt_tokens == 256 and r_req.kv_transfer_params["_p_side_truncated"] is True

    conn = MooncakePullConnector.__new__(MooncakePullConnector)
    conn._kv_cache_config, conn._vllm_config = r_sched.kv_cache_config, r_sched.vllm_config
    conn.kv_transfer_config, conn._partial_kv_handoff = r_sched.kv_transfer_config, r_sched._partial_kv_handoff
    assert conn.get_loaded_kv_cache_group_ids(r_req) == (0,)
    assert r_sched.get_num_new_matched_tokens(r_req, 0) == (256, True)

    full_r = ([1, 2, 3, 4], [9], [5, 6], [7, 8], [10, 11])
    r_sched.update_state_after_alloc(r_req, make_blocks(unhashed=full_r, full=full_r), 256)
    assert not r_req.kv_transfer_params["do_remote_prefill"] and r_req.kv_transfer_params["do_remote_decode"]
    meta = r_sched.build_connector_meta(MagicMock())
    assert isinstance(meta, MooncakeConnectorMetadata) and meta.requests["req-r"].partial_kv is True

    r_req.status, r_req.output_token_ids = RequestStatus.FINISHED_LENGTH_CAPPED, [42]
    assert r_sched.request_finished(r_req, full_r) == (False, None)
    r_sched.update_connector_output(KVConnectorOutput(finished_recving={"req-r"}))
    cast(MagicMock, r_sched._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "req-e")

    delay_r, r_out = r_sched.request_finished(r_req, full_r)
    assert delay_r and r_out is not None and r_out["last_token_id"] == 42
    assert not is_partial_kv_handoff_params(r_out) and r_out[wire_key] is False and r_out["cache_only"] is False
    assert all(len(g) > 0 for g in r_out["remote_block_ids"])
    d_req = make_request(request_id="d", kv_transfer_params=r_out)
    assert conn.get_loaded_kv_cache_group_ids(d_req) == r_sched.kv_cache_config.transfer_group_ids
    chained = _req("c", 257, {**r_out, "do_remote_prefill": True, "do_remote_decode": True}, num_computed_tokens=0)
    r_sched.on_new_request(chained)
    assert chained.num_prompt_tokens == 256 and r_sched.get_num_new_matched_tokens(chained, 0) == (255, True)


@pytest.mark.parametrize(
    ("role", "partial", "mutator", "err"),
    [
        ("kv_consumer", True, lambda _p: None, "not configured to accept partial-KV"),
        ("kv_both", True, lambda p: p.update(remote_num_prompt_tokens=64), "remote_num_prompt_tokens mismatch"),
        ("kv_both", True, lambda p: p.update(remote_num_cached_tokens=65), "block-aligned integer"),
        ("kv_both", True, lambda p: p.update(remote_block_ids="bad"), "sequence remote_block_ids"),
        ("kv_both", True, lambda p: p.update(remote_block_ids=([1], [], [], [])), "missing transferable group"),
        ("kv_both", True, lambda p: p.update(remote_block_ids=([1, 2], [9], [], [])), "unexpectedly populated rebuild"),
        ("kv_both", True, lambda p: p.pop("remote_engine_id"), "remote_engine_id"),
        ("kv_both", True, lambda p: p.update(remote_port=False), "remote_port"),
        ("kv_both", False, lambda p: p.pop("remote_engine_id"), "remote_engine_id"),
    ],
)
def test_inbound_validation_rejects_malformed_and_releases_lease(
    role: str, partial: bool, mutator: Any, err: str
) -> None:
    sched = _sched(role=role, groups=_hybrid_groups())
    conn = MooncakePullConnector.__new__(MooncakePullConnector)
    conn.connector_scheduler = sched
    ec = _NS(vllm_config=sched.vllm_config, scheduler=_NS(get_kv_connector=lambda: conn))
    plen = 129 if (role == "kv_both" and partial) else 128

    p1 = _inbound(rid="req-e-bad", plen=plen, partial=partial)
    mutator(p1)
    sp = _NS(extra_args={"kv_transfer_params": p1})
    with pytest.raises(VLLMValidationError, match=err):
        _preprocess_add_request_patch(ec, _NS(request_id="r1", prompt_token_ids=list(range(plen)), sampling_params=sp))
    assert p1["do_remote_prefill"] is False
    if type(p1.get("remote_port")) is int and isinstance(p1.get("remote_block_ids"), tuple):
        cast(MagicMock, sched._recving_thread).add_request.assert_called_with("127.0.0.1", 21000, "req-e-bad")

    p2 = _inbound(rid="req-e-direct", plen=plen, partial=partial)
    mutator(p2)
    bad = _req("r2", plen, p2)
    sched.on_new_request(bad)
    assert not bad.kv_transfer_params["do_remote_prefill"] and sched.get_num_new_matched_tokens(bad, 0) == (0, False)
    cast(MagicMock, sched._heartbeat_thread).add_request.assert_not_called()

    if role == "kv_both":
        ok = _req("r-ok", 129, _inbound(rid="req-e-ok"))
        sched.on_new_request(ok)
        assert sched.get_num_new_matched_tokens(ok, 0) == (128, True)


def test_zero_replay_mamba_and_refiner_cleanup() -> None:
    full, mamba, circ = make_full_spec(64), make_mamba_spec(64), make_circular_spec(64)
    unsupported = [
        [_group({"l0": full}), _group({"l1": mamba})],
        [_group({"l0": full}), _group({"l1": _swa()}, is_swa=True, replay=True), _group({"l2": mamba})],
        [_group({"l0": full}), _group({"l1": _swa(replay=False)}, is_swa=True, replay=False)],
        [_group({"l0": full}), _group({"l1": circ})],
    ]
    for groups in unsupported:
        assert resolve_partial_kv_handoff_descriptor(_kv_cfg(groups), _vllm_cfg()) is None
        with pytest.raises(ValueError):
            select_partial_kv_transfer_groups(groups)
        sched = _sched(role="kv_both", groups=groups)
        sched._partial_kv_handoff = PartialKVHandoffDescriptor((0,), tuple(range(1, len(groups))), ("l0",), 64)
        assert not sched._can_accept_inbound_partial_handoff()
        req = _req("req-m", 128, _inbound(rid="e-m", plen=128, ng=len(groups)))
        sched.on_new_request(req)
        assert not req.kv_transfer_params["do_remote_prefill"]
        assert sched.get_num_new_matched_tokens(req, 0) == (0, False)
        cast(MagicMock, sched._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "e-m")

    r_sched = _sched(role="kv_both", groups=_hybrid_groups())
    hit = _req("req-hit", 129, _inbound(rid="e-hit"))
    r_sched.on_new_request(hit)
    r_sched.update_state_after_alloc(hit, make_blocks(), num_external_tokens=0)
    assert hit.kv_transfer_params["do_remote_decode"] is True
    cast(MagicMock, r_sched._heartbeat_thread).remove_request.assert_called_with("req-hit")
    cast(MagicMock, r_sched._recving_thread).add_request.assert_called_with("127.0.0.1", 21000, "e-hit")

    aborted = _req("req-abort", 129, _inbound(rid="e-abort"))
    r_sched.on_new_request(aborted)
    aborted.status = RequestStatus.FINISHED_ABORTED
    assert r_sched.request_finished(aborted, ([1, 2], [3], [4], [5])) == (False, None)
    cast(MagicMock, r_sched._recving_thread).add_request.assert_called_with("127.0.0.1", 21000, "e-abort")


def test_pull_worker_asymmetric_layers_and_cached_peer_guard() -> None:
    desc = PartialKVHandoffDescriptor((0,), (1,), ("model.layers.0.long_kv_cache",), 64)
    t = _recv_thread(
        [_mla(), _swa()], [0, 1], ["model.layers.0.long_kv_cache", "model.layers.0.swa_cache"], [0, 1], desc
    )
    pp = make_pp_metadata(layer_names=["model.layers.0.long_kv_cache"], layer_block_sizes=[64], dcp_sharded=[False])
    remote = make_metadata_groups(engine_id="engine-e", pp_metadata=pp)
    with t._allow_missing_rebuild_layers_ctx(True):
        tp_groups, pairs = t._build_remote_transfer_layout(remote)
    assert pairs == {0: [(0, 0)]}
    t.remote_metadata["engine-e"] = remote
    t.remote_tp_rank_groups["engine-e"], t.remote_layer_index_pairs["engine-e"] = tp_groups, pairs
    with pytest.raises(ValueError, match="missing layers"):
        t._get_remote_metadata("engine-e", "127.0.0.1", 6000)

    buckets, req_ids = t._build_transfer_block_buckets(
        pp, pairs[0], tp_groups[0], 1, 1, {"r": _req_meta("engine-e")}, {}
    )
    assert buckets[(0, 0)][0][(0, 0)] == [("r", [11, 12], [101, 102])] and req_ids[(0, 0)] == {"r"}

    bad_pp = make_pp_metadata(layer_names=["model.layers.0.swa_cache"], layer_block_sizes=[64], dcp_sharded=[False])
    with pytest.raises(ValueError, match="missing transferable layers"), t._allow_missing_rebuild_layers_ctx(True):
        t._build_remote_transfer_layout(make_metadata_groups(engine_id="engine-bad", pp_metadata=bad_pp))


@pytest.mark.parametrize(("r_tp", "r_pcp"), [(4, 2), (2, 4), (1, 4)], ids=["tp4-pcp2", "tp2-pcp4", "tp1-pcp4"])
def test_pull_worker_partial_kv_from_multi_pcp_producer(r_tp: int, r_pcp: int) -> None:
    t_layers = ("model.layers.0.long_kv_cache", "model.layers.20.long_kv_cache")
    all_layers = [*t_layers, "model.layers.0.swa_cache", "model.layers.20.swa_cache"]
    strides = [[128], [64], [128], [128]]
    shapes: list[list[tuple[int, ...]]] = [[(1, 64, 2)], [(1, 32, 2)], [(1, 64, 2)], [(1, 64, 2)]]
    desc = PartialKVHandoffDescriptor((0,), (1,), t_layers, 64)
    t = _recv_thread(
        [_mla(1), _mla(2), _swa()],
        [0, 1, 2, 2],
        all_layers,
        [0, 0, 1, 1],
        desc,
        tp_size=4,
        strides=strides,
        shapes=shapes,
    )
    addrs = {
        p: {tp: [[10000 + p * 1000 + tp * 100], [20000 + p * 1000 + tp * 100]] for tp in range(r_tp)}
        for p in range(r_pcp)
    }
    pp_kw: dict[str, Any] = dict(layer_names=list(t_layers), layer_block_sizes=[64, 64], dcp_sharded=[False, False])
    pp_kw.update(block_strides=strides[:2], block_lens=strides[:2], block_shapes=shapes[:2], pcp_tp_base_addrs=addrs)
    pp = make_pp_metadata(**pp_kw)
    remote = make_metadata_groups(engine_id="engine-pcp", tp_size=r_tp, pcp_size=r_pcp, pp_metadata=pp)
    t._validate_remote_metadata(remote, "engine-pcp")
    with t._allow_missing_rebuild_layers_ctx(True):
        tp_groups, pairs = t._build_remote_transfer_layout(remote)
    assert pairs == {0: [(0, 0), (1, 1)]}

    reqs = {f"r-{i}": _req_meta("engine-pcp", f"e-{i}") for i in range(r_tp * r_pcp)}
    buckets, req_ids = t._build_transfer_block_buckets(pp, pairs[0], tp_groups[0], r_pcp, 1, reqs, {})
    expected_ranks = {(p, tp) for tp in range(r_tp) for p in range(r_pcp)}
    assert set(buckets) == expected_ranks and set(req_ids) == expected_ranks

    read_target = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker.batch_transfer_sync_read"
    for (p, tp), entries in sorted(buckets.items()):
        assert entries[0][(0, 0)][0][1:] == ([11, 12], [101, 102])
        assert entries[1][(1, 1)][0][1:] == ([11, 12], [101, 102])
        rec: list[tuple[str, list[int]]] = []

        def _fake_read(_e: Any, sid: str, _s: Any, dst: Any, _l: Any, out: list[tuple[str, list[int]]] = rec) -> int:
            out.append((sid, dst.tolist()))
            return 0

        with patch(read_target, side_effect=_fake_read):
            t._execute_tp_transfer_bucket(0, p, tp, r_pcp, r_tp, 1, pp, entries)
        tm = pp.metadata_by_pcp_rank[p].metadata_by_tp_rank[tp]
        exp_dst = [10000 + p * 1000 + tp * 100 + 101 * 128, 20000 + p * 1000 + tp * 100 + 101 * 64]
        assert rec == [(f"{tm.local_ip}:{tm.te_rpc_port}", exp_dst)]

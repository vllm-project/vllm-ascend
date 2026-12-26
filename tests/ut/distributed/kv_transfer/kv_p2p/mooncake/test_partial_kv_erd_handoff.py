# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU unit tests for model-agnostic PartialKVHandoffDescriptor and Mooncake V2 P1->R->D."""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import replace
from types import SimpleNamespace as _NS
from typing import Any, cast
from unittest.mock import MagicMock as _M
from unittest.mock import patch

import pytest
import torch
from cachetools import LRUCache, TTLCache
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.exceptions import VLLMValidationError
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

import vllm_ascend.core.kv_cache_interface as kvi
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    base_scheduler as bs_m,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    base_worker as bw_m,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    connector as cn_m,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    metadata as md_m,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    pull_scheduler as ps_m,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    pull_worker as pw_m,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    push_scheduler as pu_s,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import (
    push_worker as pu_w,
)
from vllm_ascend.patch.platform import patch_engine_core as pe_mod

from . import helpers as H

_READ = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker.batch_transfer_sync_read"
_L0, _L1, _LS, _LC = (
    "model.layers.0.long_kv_cache",
    "model.layers.1.long_kv_cache",
    "model.layers.0.swa_cache",
    "model.layers.0.state_ring",
)
_S: dict[str, Any] = {"block_size": 64, "num_kv_heads": 1, "head_size": 512, "dtype": torch.bfloat16}


def _spec(kind: str = "mla", *, replay: bool = True, r: int = 1) -> Any:
    if kind == "mla":
        return kvi.AscendMLAAttentionSpec(**_S, tokens_per_state=r)
    kw = kvi.declared_kwarg(kvi.AscendSlidingWindowMLASpec, "bounded_replay", replay)
    return kvi.AscendSlidingWindowMLASpec(**_S, sliding_window=128, alignment=None, **kw)


def _grp(specs: dict[str, Any], *, xfer: bool = True, swa: bool = False, replay: bool = False) -> Any:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec

    def _lc(s: Any) -> Any:
        if isinstance(s, MambaSpec):
            return MambaManager.layer_config(s)
        return (
            SlidingWindowManager.layer_config(s, sliding_window=128, bounded_replay=replay)
            if swa
            else FullAttentionManager.layer_config(s)
        )

    return KVCacheGroup.from_layers({k: _lc(s) for k, s in specs.items()}, enable_kv_transfer=xfer)


def _hyb(n: int = 2, strict: bool = False, replay: bool = True) -> list[Any]:
    mla, swa = _spec(), _spec("swa", replay=replay)
    g0 = _grp({_L0: mla, "model.layers.0.indexer.k_cache": mla})
    swas = [_grp({f"model.layers.{i}.swa_cache": swa}, xfer=not strict, swa=True, replay=replay) for i in range(n)]
    return [g0, _grp({_LC: H.make_circular_spec(64)}, xfer=not strict), *swas]


def _kcfg(g: list[Any]) -> _NS:
    tids = tuple(i for i, x in enumerate(g) if getattr(x, "enable_kv_transfer", True))
    return _NS(kv_cache_groups=g, transfer_group_ids=tids, hash_block_size=64)


def _sched(role: str, groups: list[Any], replay: bool = True) -> tuple[Any, Any, Any]:
    kt = _NS(kv_role=role, is_kv_producer=role != "kv_consumer", is_kv_consumer=role != "kv_producer", kv_port=20000)
    kt.__dict__.update(kv_connector="MooncakeConnectorV2", kv_connector_extra_config={}, engine_id=f"e-{role}")
    kt.__dict__.update(kv_load_failure_policy="recompute", get_from_extra_config=lambda _k, d=None: d)
    pc = _NS(pipeline_parallel_size=1, tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=1)
    pc.__dict__.update(decode_context_parallel_size=1, data_parallel_index=0, cp_kv_cache_interleave_size=64)
    mc = _NS(hf_config=_NS(compress_ratios=[1, 1]), hf_text_config=_NS(num_key_value_heads=1), is_deepseek_mla=True)
    mc.use_mla = True
    vc = _NS(kv_transfer_config=kt, cache_config=_NS(block_size=64, swa_bounded_replay=replay), model_config=mc)
    vc.__dict__.update(parallel_config=pc, speculative_config=None, num_hash_lookahead_tokens=0)
    kc = _kcfg(groups)
    s: Any = ps_m.MooncakePullConnectorScheduler.__new__(ps_m.MooncakePullConnectorScheduler)
    s.__dict__.update(vllm_config=vc, kv_transfer_config=kt, kv_cache_config=kc, engine_id=f"e-{role}", block_size=64)
    s.__dict__.update(dcp_size=1, side_channel_host="127.0.0.1", side_channel_port=21000, kv_cache_groups=groups)
    s.group_block_size = [64] * len(groups)
    s.group_unique_specs = [bs_m.MooncakeBaseConnectorScheduler._get_group_unique_specs(g) for g in groups]
    s._logged_mamba_allocation, s._partial_kv_handoff = True, kvi.resolve_partial_kv_handoff_descriptor(kc, vc)
    s.__dict__.update(_reqs_need_recv={}, _reqs_need_send={}, _reqs_in_batch=set(), _reqs_recv_info={})
    s.__dict__.update(_validated_producer_leases=TTLCache(maxsize=16, ttl=60), _kv_lease_duration=120)
    s._sending_thread = _M() if kt.is_kv_producer else None
    s._recving_thread = _M() if kt.is_kv_consumer else None
    s._heartbeat_thread = _M() if kt.is_kv_consumer else None
    s.need_truncate = s._needs_prefill_token_truncation()
    c: Any = cn_m.MooncakePullConnector.__new__(cn_m.MooncakePullConnector)
    c.__dict__.update(connector_scheduler=s, _kv_cache_config=kc, _vllm_config=vc, kv_transfer_config=kt)
    c._partial_kv_handoff = s._partial_kv_handoff
    return s, c, _NS(vllm_config=vc, scheduler=_NS(get_kv_connector=lambda: c))


def _admit(ec: Any, p: dict[str, Any], plen: int = 128, rid: str = "r1") -> Any:
    sp = _NS(extra_args={"kv_transfer_params": p})
    req = _NS(request_id=rid, prompt_token_ids=list(range(plen)), sampling_params=sp)
    with patch.object(pe_mod, "_OriginalPreprocessAddRequest", side_effect=lambda _s, x: (x, 0)):
        return pe_mod._preprocess_add_request_patch(ec, req)


def _req(rid: str, plen: int, p: dict[str, Any], **kw: Any) -> _NS:
    toks = list(range(plen))
    kw.update(request_id=rid, prompt_token_ids=toks, _all_token_ids=toks.copy(), num_prompt_tokens=plen)
    return H.make_request(kv_transfer_params=p, **kw)


def _inb(rid: str = "req-e", plen: int = 129, partial: bool = True, ng: int = 4) -> dict[str, Any]:
    g0 = [1, 2] if partial else list(range(1, 1 + max(1, cdiv(max(plen - 1, 1), 64))))
    blks: Any = (g0, *([] if partial else [i + 10] for i in range(1, ng)))
    p: dict[str, Any] = {"do_remote_prefill": True, "do_remote_decode": partial, "remote_block_ids": blks}
    p |= {"remote_host": "127.0.0.1", "remote_port": 21000, "remote_request_id": rid, "remote_engine_id": "eng-e"}
    p |= {"remote_kv_lease_duration": 120, "remote_num_prompt_tokens": plen}
    return p | ({"cache_only": True, "remote_num_cached_tokens": 128} if partial else {})


def _rt(specs: list[Any], sidx: list[int], layers: list[str], grps: list[int], desc: Any = None, **kw: Any) -> Any:
    n = len(layers)
    st, sh = kw.get("strides") or [[128]] * n, kw.get("shapes") or [[(1, 64, 2)]] * n
    mk: dict[str, Any] = {
        "engine_id": "er",
        "layer_names": layers,
        "group_indices": grps,
        "layer_block_sizes": [64] * n,
    }
    mk |= {"dcp_sharded": [False] * n, "block_strides": st, "block_lens": st, "block_shapes": sh}
    lm = replace(H.make_transfer_metadata(**mk), block_size=64, cp_kv_cache_interleave_size=64, num_blocks=256)
    t: Any = pw_m.MooncakePullRecvingThread.__new__(pw_m.MooncakePullRecvingThread)
    attrs = (
        "layer_names layer_block_sizes group_indices kv_caches_base_addr "
        "block_strides block_lens block_shapes block_size_scales"
    )
    for k in attrs.split():
        setattr(t, k, getattr(lm, k))
    vc = _sched("kv_both", _hyb())[0].vllm_config
    t.__dict__.update(engine=_M(), vllm_config=vc, local_metadata=lm, kv_cache_specs=specs, spec_indices=sidx)
    t.__dict__.update(kv_cache_config=_NS(kv_cache_groups=[_NS(host_resident=False)] * (max(grps) + 1)))
    t.__dict__.update(
        tp_rank=0, tp_size=kw.get("tp_size", 1), pcp_rank=0, pcp_size=1, dcp_rank=0, dcp_size=1, _dp_index=0
    )
    t.partial_kv_handoff = desc
    t._partial_transferable_groups = frozenset(desc.transferable_group_ids) if desc else frozenset()
    t._partial_rebuild_groups = frozenset(desc.rebuild_group_ids) if desc else frozenset()
    t._partial_transferable_layers = frozenset(desc.transferable_layer_names) if desc else frozenset()
    t.__dict__.update(remote_metadata_lock=threading.Lock(), invalid_block_ids_lock=threading.Lock())
    t.__dict__.update(
        remote_metadata=LRUCache(16),
        remote_tp_rank_groups=LRUCache(16),
        remote_layer_index_pairs=LRUCache(16),
        _replica_selection_counters=LRUCache(16),
    )
    t.__dict__.update(
        request_queue=queue.Queue(),
        finished_requests=queue.SimpleQueue(),
        can_report_invalid_block_ids=True,
        invalid_block_ids=set(),
    )
    return t


def _pp(layers: list[str], grps: list[int] | None = None, **kw: Any) -> Any:
    n = len(layers)
    base: dict[str, Any] = {"layer_names": layers, "layer_block_sizes": [64] * n, "dcp_sharded": [False] * n}
    return replace(
        H.make_pp_metadata(**(base | kw)), group_indices=grps if grps is not None else list(range(n)), num_blocks=256
    )


def _rm(eng: str, rid: str = "e-req", **ov: Any) -> md_m.ReqMeta:
    b: dict[str, Any] = {"local_block_ids": ([11, 12, 13], [21, 22]), "local_num_prompt_tokens": 256}
    b |= {"num_external_tokens": 128, "num_computed_tokens": 64, "remote_block_ids": ([100, 101, 102, 103], [])}
    b |= {"remote_host": "127.0.0.1", "remote_port": 6000, "remote_engine_id": eng, "remote_request_id": rid}
    b |= {"remote_num_prompt_tokens": 257, "local_full_block_ids": ([10, 11, 12, 13], [20, 21, 22]), "partial_kv": True}
    return md_m.ReqMeta(**(b | ov))


def _gb(t: Any, **ov: Any) -> Any:
    b: dict[str, Any] = {"request_id": "req", "remote_tp_rank_groups": [[0]], "remote_dcp_size": 1, "spec_index": 0}
    b |= {"local_block_size": 64, "remote_block_size": 64, "local_group_block_ids": [103, 104]}
    b |= {
        "local_full_group_block_ids": [0, 0, 103, 104],
        "remote_group_block_ids": [203, 204],
        "num_computed_tokens": 0,
    }
    b |= {"local_num_prompt_tokens": 256, "remote_num_prompt_tokens": 256, "local_block_size_scale": 1}
    b |= {"remote_block_size_scale": 1, "spec": _spec("swa"), "selection_index": 0, "remote_interleave_size": 64}
    return t._compute_group_block_ids(**(b | {"num_external_tokens": 256} | ov))


def _rec_read(out: list[Any], fn: Any) -> Any:
    def _cb(_e: Any, sid: str, s: Any, d: Any, le: Any) -> int:
        out.append(fn(sid, s, d, le))
        return 0

    return _cb


def test_descriptor_role_and_hybrids() -> None:
    d = kvi.PartialKVHandoffDescriptor((0,), (1, 2), ("l0.kv", "l0.idx"), 64, strict_outbound=True)
    assert (d.align_tokens(130), d.align_tokens(63)) == (128, 0)
    for args, pat in (
        (((0, 1), (1, 2), ("l0",), 64), "disjoint"),
        (((0,), (1,), ("l0",), True), "positive int"),
        (((), (1,), ("l0",), 64), "non-empty"),
    ):
        with pytest.raises(ValueError, match=pat):
            kvi.PartialKVHandoffDescriptor(*args)  # type: ignore[arg-type]
    fg = _hyb()
    nar = kvi.select_partial_kv_transfer_groups(fg)
    sd = kvi.build_strict_partial_kv_handoff_descriptor(nar)
    assert [g.enable_kv_transfer for g in nar] == [True, False, False, False] and sd.strict_outbound
    assert kvi.resolve_partial_kv_handoff_descriptor(_kcfg(nar)) == sd
    rf = kvi.resolve_partial_kv_handoff_descriptor(_kcfg(fg))
    assert rf is not None and not rf.strict_outbound
    assert ps_m.MooncakePullConnectorScheduler.supports_kv_both and pw_m.MooncakePullConnectorWorker.supports_kv_both
    no_b = (bs_m.MooncakeBaseConnectorScheduler, bw_m.MooncakeBaseConnectorWorker, pu_s.MooncakePushConnectorScheduler)
    assert not any(c.supports_kv_both for c in (*no_b, pu_w.MooncakePushConnectorWorker, pw_m._MemFabricPullWorker))
    vc = _sched("kv_both", fg)[0].vllm_config
    with pytest.raises(ValueError, match="exactly one KV transfer role"):
        bs_m.MooncakeBaseConnectorScheduler(vc, "eb", _kcfg(fg))
    with pytest.raises(ValueError, match="strict partial-KV"):
        ps_m.MooncakePullConnectorScheduler(vc, "er", _kcfg(nar))
    f, mb, ci = H.make_full_spec(64), H.make_mamba_spec(64), H.make_circular_spec(64)
    for bg in (
        [_grp({"l0": f}), _grp({"l1": mb})],
        [_grp({"l0": f}), _grp({"l1": _spec("swa")}, swa=True, replay=True), _grp({"l2": mb})],
        [_grp({"l0": f}), _grp({"l1": _spec("swa", replay=False)}, swa=True, replay=False)],
        [_grp({"l0": f}), _grp({"l1": ci})],
    ):
        assert kvi.resolve_partial_kv_handoff_descriptor(_kcfg(bg), vc) is None
        with pytest.raises(ValueError):
            kvi.select_partial_kv_transfer_groups(bg)
        s, _, _ = _sched("kv_both", bg)
        s._partial_kv_handoff = kvi.PartialKVHandoffDescriptor((0,), tuple(range(1, len(bg))), ("l0",), 64)
        req = _req("rm", 128, _inb("em", 128, ng=len(bg)))
        s.on_new_request(req)
        assert not s._can_accept_inbound_partial_handoff() and s.get_num_new_matched_tokens(req, 0) == (0, False)
        cast(_M, s._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "em")


@pytest.mark.parametrize(("wk", "hit"), [("cache_only", 0), ("global_kv_only", 64), ("partial_kv_handoff", 64)])
def test_erd_three_stage_json_stop_and_cleanup(wk: str, hit: int) -> None:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.utils import check_stop
    from vllm.v1.request import Request

    es, _, _ = _sched("kv_producer", _hyb(strict=True))
    ep = {"do_remote_decode": True, "cache_only": True}
    er = _req("req-e", 257, ep, num_computed_tokens=257, status=RequestStatus.FINISHED_STOPPED, output_token_ids=[])
    es.on_new_request(er)
    ok_e, eo = es.request_finished(er, ([10, 11, 12, 13, 14], [1], [20, 21], [30, 31]))
    assert ok_e and eo is not None and "last_token_id" not in eo and eo["do_remote_decode"] is False
    assert (eo["cache_only"], eo["remote_num_cached_tokens"]) == (True, 256)
    assert eo["remote_block_ids"] == ([10, 11, 12, 13], [], [], [])
    w1 = json.loads(json.dumps(eo))
    if wk != "cache_only":
        w1.pop("cache_only", None)
        w1[wk] = True
    rs, rc, rec = _sched("kv_both", _hyb(3))
    _admit(rec, w1, 257, "req-r")
    rr = _req("req-r", 257, w1, max_tokens=1, num_computed_tokens=0, status=RequestStatus.RUNNING, output_token_ids=[])
    rs.on_new_request(rr)
    assert rr.kv_transfer_params["do_remote_decode"] is True and rr.num_prompt_tokens == 256
    assert rc.get_loaded_kv_cache_group_ids(rr) == (0,) and rs.get_num_new_matched_tokens(rr, hit) == (256 - hit, True)
    fr = ([1, 2, 3, 4], [9], [5, 6], [7, 8], [10, 11])
    rs.update_state_after_alloc(rr, H.make_blocks(unhashed=([2, 3, 4], *fr[1:]) if hit else fr, full=fr), 256 - hit)
    mt = rs.build_connector_meta(_M())
    assert isinstance(mt, md_m.MooncakeConnectorMetadata) and mt.requests["req-r"].partial_kv
    assert mt.requests["req-r"].num_computed_tokens == hit and not rr.kv_transfer_params["do_remote_prefill"]
    rr.status, rr.output_token_ids = RequestStatus.FINISHED_LENGTH_CAPPED, [42]
    assert rs.request_finished(rr, fr) == (False, None)
    rs.update_connector_output(KVConnectorOutput(finished_recving={"req-r"}))
    cast(_M, rs._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "req-e")
    ok_r, ro = rs.request_finished(rr, fr)
    assert ok_r and ro is not None and ro["last_token_id"] == 42 and not md_m.is_partial_kv_handoff_params(ro)
    assert ro[wk] is False and ro["cache_only"] is False and all(ro["remote_block_ids"])
    w2 = json.loads(json.dumps(ro))
    ds, dc, dec = _sched("kv_consumer", _hyb(3))
    _admit(dec, w2, 257, "req-d")
    dr = _req("req-d", 257, w2, num_computed_tokens=0, status=RequestStatus.RUNNING, output_token_ids=[])
    ds.on_new_request(dr)
    assert dr.kv_transfer_params["do_remote_decode"] is False and ds.get_num_new_matched_tokens(dr, 0) == (256, True)
    assert dc.get_loaded_kv_cache_group_ids(dr) == ds.kv_cache_config.transfer_group_ids
    if hit == 0:
        ch = _req("c", 257, ro | {"do_remote_prefill": True, "do_remote_decode": True}, num_computed_tokens=0)
        rs.on_new_request(ch)
        assert ch.num_prompt_tokens == 256 and rs.get_num_new_matched_tokens(ch, 0) == (255, True)
        sd, _, _ = _sched("kv_consumer", _hyb(strict=True))
        sr = _req("sd", 257, json.loads(json.dumps(eo)), num_computed_tokens=0, status=RequestStatus.RUNNING)
        sd.on_new_request(sr)
        assert sr.kv_transfer_params["do_remote_decode"] is False and sd.get_num_new_matched_tokens(sr, 0) == (
            256,
            True,
        )
        # Terminal RD (max_tokens > 1) keeps do_remote_decode unset/False without truncating or pinning blocks.
        for idx, omit_dec in enumerate((False, True)):
            rd_p = json.loads(json.dumps(eo))
            if omit_dec:
                rd_p.pop("do_remote_decode")
            rid = f"rd-{idx}"
            _admit(rec, rd_p, 257, rid)
            rd = _req(rid, 257, rd_p, max_tokens=16, num_computed_tokens=0, status=RequestStatus.RUNNING)
            rs.on_new_request(rd)
            assert rd.kv_transfer_params.get("do_remote_decode") is (None if omit_dec else False)
            assert rd.num_prompt_tokens == 257 and rs.get_num_new_matched_tokens(rd, 0) == (256, True)
            rs.update_state_after_alloc(rd, H.make_blocks(unhashed=fr, full=fr), 256)
            rs.update_connector_output(KVConnectorOutput(finished_recving={rid}))
            rd.status, rd.output_token_ids = RequestStatus.FINISHED_LENGTH_CAPPED, [42, 43]
            assert rs.request_finished(rd, fr) == (False, None) and rid not in rs._reqs_need_send
        r_om_p = json.loads(json.dumps(eo))
        r_om_p.pop("do_remote_decode")
        r_om = _req("r-omit", 257, r_om_p, max_tokens=1, num_computed_tokens=0, status=RequestStatus.RUNNING)
        rs.on_new_request(r_om)
        assert r_om.kv_transfer_params["do_remote_decode"] is True and r_om.num_prompt_tokens == 256
        fh, ab = _req("rh", 129, _inb("eh")), _req("ra", 129, _inb("ea"))
        rs.on_new_request(fh)
        rs.update_state_after_alloc(fh, H.make_blocks(), num_external_tokens=0)
        cast(_M, rs._heartbeat_thread).remove_request.assert_called_with("rh")
        rs.on_new_request(ab)
        ab.status = RequestStatus.FINISHED_ABORTED
        assert rs.request_finished(ab, ([1, 2], [3], [4], [5])) == (False, None)
        cast(_M, rs._recving_thread).add_request.assert_called_with("127.0.0.1", 21000, "ea")
        st_ext = {
            "do_remote_decode": False,
            "remote_num_cached_tokens": 256,
            "remote_block_ids": ([10, 11, 12, 13], [], [], []),
        }
        for tok, exp in (
            (99, RequestStatus.FINISHED_LENGTH_CAPPED),
            (2, RequestStatus.FINISHED_STOPPED),
            (7, RequestStatus.FINISHED_STOPPED),
            (99, RequestStatus.FINISHED_ABORTED),
        ):
            sp = SamplingParams(max_tokens=1, stop_token_ids=[7])
            sp._eos_token_id = 2
            rq = Request(f"st-{tok}-{exp.name}", list(range(257)), sp, None, None)
            rq.kv_transfer_params = _inb("es", 257, True) | st_ext
            rs.on_new_request(rq)
            rs.update_state_after_alloc(rq, H.make_blocks(unhashed=fr, full=fr), 256)
            rs.update_connector_output(KVConnectorOutput(finished_recving={rq.request_id}))
            rq.append_output_token_ids(tok)
            if exp == RequestStatus.FINISHED_ABORTED:
                rq.status = RequestStatus.FINISHED_ABORTED
                assert rs.request_finished(rq, fr) == (False, None) and rq.request_id not in rs._reqs_need_send
            else:
                assert check_stop(rq, max_model_len=4096) and rq.status == exp
                assert rs.request_finished(rq, fr)[1]["last_token_id"] == tok  # type: ignore[index]


def test_inbound_validation_and_roles() -> None:
    bad_inb: list[tuple[str, bool, str, Any, str]] = [
        ("kv_consumer", True, "", None, "not configured to accept partial-KV"),
        ("kv_both", True, "remote_num_prompt_tokens", 64, "remote_num_prompt_tokens mismatch"),
        ("kv_both", True, "remote_num_cached_tokens", 65, "block-aligned integer"),
        ("kv_both", True, "remote_block_ids", "bad", "sequence remote_block_ids"),
        ("kv_both", True, "remote_block_ids", ([1], [], [], []), "missing transferable group"),
        ("kv_both", True, "remote_block_ids", ([1, 2], [9], [], []), "unexpectedly populated rebuild"),
        ("kv_both", True, "pop", "remote_engine_id", "remote_engine_id"),
        ("kv_both", True, "remote_port", False, "remote_port"),
        ("kv_both", True, "pop", "remote_kv_lease_duration", "remote_kv_lease_duration"),
        ("kv_both", True, "remote_kv_lease_duration", 5, "remote_kv_lease_duration"),
        ("kv_both", True, "remote_kv_lease_duration", 60, "kv_lease_duration mismatch"),
        ("kv_both", False, "pop", "remote_block_ids", "requires sequence remote_block_ids"),
        ("kv_both", False, "remote_block_ids", ([], [], [], []), "non-empty remote_block_ids"),
        ("kv_both", False, "pop", "remote_num_prompt_tokens", "remote_num_prompt_tokens"),
        ("kv_both", False, "remote_block_ids", ([1, 2], "bad", [11], [12]), r"remote_block_ids\[1\] must be"),
        ("kv_both", False, "remote_kv_lease_duration", False, "remote_kv_lease_duration"),
    ]
    for r, pt in (("kv_consumer", False), ("kv_both", True)):
        for bv in (0.5, True, -1):
            bad_inb.append((r, pt, "pid", bv, r"must be a (non-negative|positive) integer"))
    for role, partial, op, val, err in bad_inb:
        s, _, ec = _sched(role, _hyb())
        plen = 129 if (role == "kv_both" and partial) else 128
        p1 = _inb("e-b", plen, partial) | ({"do_remote_decode": False} if role == "kv_consumer" else {})
        if op == "pop":
            p1.pop(val)
        elif op == "pid":
            p1["remote_block_ids"] = ([1, val], *p1["remote_block_ids"][1:])
        elif op:
            p1[op] = val
        with pytest.raises(VLLMValidationError, match=err):
            _admit(ec, p1, plen)
        assert p1["do_remote_prefill"] is False
        if (
            type(p1.get("remote_port")) is int
            and isinstance(p1.get("remote_block_ids"), tuple)
            and any(p1["remote_block_ids"])
        ):
            cast(_M, s._recving_thread).add_request.assert_called_with("127.0.0.1", 21000, "e-b")
    for fb_ov in ({"remote_num_cached_tokens": 65}, {"remote_kv_lease_duration": 60}):
        s_fb, _, _ = _sched("kv_both", _hyb())
        r_fb = _req("rfb", 129, _inb("efb") | fb_ov)
        s_fb.on_new_request(r_fb)
        assert not r_fb.kv_transfer_params["do_remote_prefill"] and s_fb.get_num_new_matched_tokens(r_fb, 0) == (
            0,
            False,
        )
        cast(_M, s_fb._heartbeat_thread).add_request.assert_not_called()

    cs, _, cec = _sched("kv_consumer", _hyb())
    cs.need_truncate, cs.vllm_config = True, _NS(num_hash_lookahead_tokens=0)
    b1_d: dict[str, Any] = {"do_remote_decode": True, "do_remote_prefill": False}
    for p, rel in ((b1_d, False), (_inb("ecb", 128, False) | {"do_remote_decode": True}, True)):
        with pytest.raises(VLLMValidationError, match="do_remote_decode=True is not supported on a kv_consumer-only"):
            _admit(cec, p)
        if rel:
            cast(_M, cs._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "ecb")
        else:
            assert p["do_remote_decode"] is False
    dr = _req("rcd", 128, {"do_remote_decode": True}, status=RequestStatus.FINISHED_LENGTH_CAPPED, output_token_ids=[7])
    cs.on_new_request(dr)
    assert dr.num_prompt_tokens == 128 and cs.request_finished(dr, ([1, 2], [3], [4], [5])) == (False, None)
    with pytest.raises(VLLMValidationError, match="do_remote_prefill=True is not supported on a kv_producer-only"):
        _admit(_sched("kv_producer", _hyb())[2], _inb("epi", 128, False))
    _admit(_sched("kv_both", _hyb())[2], {"do_remote_decode": True})


def test_multi_conn_virtual_benchmark_and_mm_cache() -> None:
    from vllm.multimodal.cache.lru import LruKeyReplicatedReceiverCache
    from vllm.multimodal.inputs import (
        MultiModalFeatureSpec,
        MultiModalFieldConfig,
        MultiModalFieldElem,
        MultiModalKwargsItem,
        PlaceholderRange,
    )
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.core import EngineCore

    from . import test_virtual_pull

    s, ch, ec = _sched("kv_consumer", _hyb())
    m1, m2, ca, cb = (AscendMultiConnector.__new__(AscendMultiConnector) for _ in range(4))
    m1._connectors, m2._connectors, ca._connectors, cb._connectors = [ch], [_NS(_connectors=[ch])], [cb], [ca, ch]
    for outer in (m1, _NS(_connectors=[ch]), m2, ca):
        cast(_M, s._recving_thread).reset_mock()
        oec = _NS(scheduler=_NS(get_kv_connector=lambda o=outer: o))
        with pytest.raises(VLLMValidationError, match="kv_lease_duration mismatch"):
            _admit(oec, _inb("em-b", 128, False) | {"remote_kv_lease_duration": 60})
        cast(_M, s._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "em-b")
        ok = _inb("em-ok", 128, False) | {"do_remote_decode": False}
        _admit(oec, ok)
        adm = _req("rm-ok", 128, ok)
        s.on_new_request(adm)
        assert s.get_num_new_matched_tokens(adm, 0) == (127, True)

    for bv in ("false", None):
        cast(_M, s._recving_thread).reset_mock()
        with pytest.raises(VLLMValidationError, match="do_virtual must be a boolean"):
            _admit(ec, _inb("ev-s", 128, False) | {"do_virtual": bv})
        cast(_M, s._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "ev-s")
    with pytest.raises(VLLMValidationError, match="virtual remote prefill requires sequence remote_block_ids"):
        _admit(ec, {"do_remote_prefill": True, "do_virtual": True})
    vp: dict[str, Any] = {"do_remote_prefill": True, "do_virtual": True, "remote_block_ids": ([0],) * 4}
    vp |= {"remote_engine_id": "e-kv_consumer", "remote_request_id": "rv", "remote_num_prompt_tokens": 128}
    _admit(ec, vp | {"remote_host": "", "remote_port": 0})

    bs, bc, bec = _sched("kv_consumer", _hyb())
    bc.__dict__.update(_local_decode_benchmark=True, engine_id="bench-d", kv_cache_config=bs.kv_cache_config)
    op_v = test_virtual_pull.params(virtual=False)
    _admit(bec, op_v, 256)
    cast(_M, bs._recving_thread).add_request.assert_not_called()
    br = _req("br", 256, op_v)
    bc.on_new_request(br)
    assert br.kv_transfer_params["do_virtual"] is True and br.kv_transfer_params["remote_host"] == ""
    assert br.kv_transfer_params["remote_port"] == 0

    ms, mc_conn, _ = _sched("kv_consumer", _hyb())
    mm_ec: Any = EngineCore.__new__(EngineCore)
    mm_cfg = _NS(mm_processor_cache_gb=0.01, allow_missing_mm_embeddings=False)
    mm_ec.mm_receiver_cache = LruKeyReplicatedReceiverCache(_NS(get_multimodal_config=lambda: mm_cfg))
    mm_ec.vllm_config = _NS(lora_config=None, watermark_config=None, aux_output_config=_NS(object_key_prefix=None))
    mm_ec.prefix_hash_config, mm_ec.request_block_hasher, mm_ec.scheduler = (
        None,
        None,
        _NS(get_kv_connector=lambda: mc_conn),
    )
    elem = MultiModalFieldElem(data=torch.ones((2, 4)), field=MultiModalFieldConfig.batched("image"))
    f1 = MultiModalFeatureSpec(MultiModalKwargsItem({"pixel_values": elem}), "image", "img-h", PlaceholderRange(0, 2))
    f2 = MultiModalFeatureSpec(None, "image", "img-h", PlaceholderRange(0, 2))
    bad_kv = _inb("mm-b", 4, False) | {"remote_kv_lease_duration": 60}
    sp1 = SamplingParams(max_tokens=4, extra_args={"kv_transfer_params": bad_kv})
    with pytest.raises(VLLMValidationError, match="kv_lease_duration mismatch"):
        pe_mod._preprocess_add_request_patch(
            mm_ec, EngineCoreRequest("mm1", [1, 2, 3, 4], [f1], sp1, None, 0.0, None, None, None)
        )
    cast(_M, ms._recving_thread).add_request.assert_called_once_with("127.0.0.1", 21000, "mm-b")
    r2 = EngineCoreRequest("mm2", [1, 2, 3, 4], [f2], SamplingParams(max_tokens=4), None, 0.0, None, None, None)
    out_r, _ = pe_mod._preprocess_add_request_patch(mm_ec, r2)
    assert out_r.request_id == "mm2" and out_r.mm_features is not None and out_r.mm_features[0].data is not None
    torch.testing.assert_close(out_r.mm_features[0].data["pixel_values"].data, torch.ones((2, 4)))


def test_worker_coverage_ordering_and_unequal() -> None:
    specs, layers = [_spec(), H.make_circular_spec(64), _spec("swa")], [_L0, _LC, _LS]
    t, pp = (
        _rt(specs, [0, 1, 2], layers, [0, 1, 2], kvi.PartialKVHandoffDescriptor((0,), (1, 2), (_L0,), 64)),
        _pp(layers),
    )
    rem = H.make_metadata_groups(engine_id="er", pp_metadata=pp)
    tg, pr = t._build_remote_transfer_layout(rem)
    lb = ([1, 2, 3, 4, 5], [9], [20, 21, 22, 23, 24])
    vm_k: dict[str, Any] = {"local_block_ids": lb, "local_full_block_ids": lb, "local_num_prompt_tokens": 257}
    vm_k |= {"num_external_tokens": 256, "num_computed_tokens": 0, "remote_num_prompt_tokens": 256, "partial_kv": False}
    vm = _rm("er", "r-ok", remote_block_ids=([100, 101, 102, 103], [90], [203, 204]), **vm_k)
    b = t._build_transfer_block_buckets(pp, pr[0], tg[0], 1, 1, {"d-ok": vm}, {})[0][(0, 0)]
    assert b[0][(0, 0)] == [("d-ok", [1, 2, 3, 4], [100, 101, 102, 103])]
    assert (b[1][(1, 1)], b[2][(2, 2)]) == ([("d-ok", [9], [90])], [("d-ok", [22, 23], [203, 204])])
    warm = replace(vm, local_block_ids=([4, 5], [9], lb[2]), num_computed_tokens=192, num_external_tokens=64)
    for bm, pat in (
        (
            replace(vm, remote_block_ids=([100, 101, 102], [90], [203, 204])),
            "do not cover the requested transfer range",
        ),
        (replace(vm, remote_num_prompt_tokens=192), "remote_num_prompt_tokens does not cover"),
        (replace(vm, remote_block_ids=([100, 101, 102, 103], [90], [204])), "non-null pages"),
        (replace(vm, remote_block_ids=([100, 101, 102, 103], [90], [0, 204])), "non-null pages"),
        (replace(warm, remote_block_ids=([100, 101, 102, 103], [90], [204])), "non-null pages"),
    ):
        with pytest.raises(ValueError, match=pat):
            t._build_transfer_block_buckets(pp, pr[0], tg[0], 1, 1, {"bad": bm}, {})
    assert t._build_transfer_block_buckets(pp, pr[0], tg[0], 1, 1, {"w": warm}, {})[0][(0, 0)][2][(2, 2)] == [
        ("w", [22, 23], [203, 204])
    ]
    uq: dict[str, Any] = {
        "spec_index": 2,
        "remote_block_size": 32,
        "local_group_block_ids": lb[2],
        "local_full_group_block_ids": lb[2],
    }
    uq |= {"local_num_prompt_tokens": 257, "local_block_size_scale": 2, "remote_interleave_size": 32}
    with pytest.raises(ValueError, match="non-null pages"):
        _gb(t, remote_group_block_ids=[201, 0, 203, 204], **uq)
    u_ok = _gb(t, remote_group_block_ids=[201, 202, 203, 204], num_computed_tokens=192, num_external_tokens=64, **uq)
    assert u_ok == [(0, [44, 45, 46, 47], [201, 202, 203, 204])]
    t.remote_metadata["er"], t.remote_tp_rank_groups["er"], t.remote_layer_index_pairs["er"] = rem, tg, pr
    for rid, rblks, exp in (
        ("d-short", ([100, 101, 102], [90], [203, 204]), {1, 2, 3, 4, 5}),
        ("d-swa", ([100, 101, 102, 103], [90], [204]), {20, 21, 22, 23, 24}),
    ):
        t.invalid_block_ids.clear()
        t.request_queue.put(("er", {rid: replace(vm, remote_block_ids=rblks)}))
        t._process_next_batch()
        assert t.finished_requests.get_nowait() == (rid, True) and exp.issubset(t.invalid_block_ids)

    pgrps = [_grp({_L0: specs[0]}), _grp({_LC: specs[1]}), _grp({_LS: specs[2]}, swa=True, replay=True)]
    ps, _, pec = _sched("kv_consumer", pgrps)
    pp_p = _inb("rp", 256, False) | {"do_remote_decode": False, "remote_engine_id": "ep"}
    pp_p["remote_block_ids"] = ([90], [100, 101, 102, 103], [203, 204])
    _admit(pec, pp_p, 257)
    preq = _req("dp", 257, pp_p, num_computed_tokens=0)
    ps.on_new_request(preq)
    ps.update_state_after_alloc(preq, H.make_blocks(unhashed=lb, full=lb), 256)
    pm = cast(md_m.MooncakeConnectorMetadata, ps.build_connector_meta(_M()))
    pp_perm = replace(pp, group_indices=[1, 0, 2])
    tp_p, pr_p = t._build_remote_transfer_layout(H.make_metadata_groups(engine_id="ep", pp_metadata=pp_perm))
    pb = t._build_transfer_block_buckets(pp_perm, pr_p[0], tp_p[0], 1, 1, pm.requests, {})[0][(0, 0)]
    assert pb[0][(0, 0)] == [("dp", [1, 2, 3, 4], [100, 101, 102, 103])]
    assert (pb[1][(1, 1)], pb[2][(2, 2)]) == ([("dp", [9], [90])], [("dp", [22, 23], [203, 204])])

    ds = H.make_full_spec(16)
    us, _, uec = _sched("kv_consumer", [_grp({"model.layers.0.attn": ds})])
    us.block_size, us.dcp_size, us.group_block_size, us.need_truncate = 16, 2, [16], False
    up = _inb("rd4", 128, False) | {"do_remote_decode": False, "remote_block_ids": ([20],)}
    _admit(uec, up, 128)
    ur = _req("rd2", 128, up, num_computed_tokens=0)
    us.on_new_request(ur)
    assert us.get_num_new_matched_tokens(ur, 0) == (128, True)
    us.update_state_after_alloc(ur, H.make_blocks(unhashed=([10, 11, 12, 13],), full=([10, 11, 12, 13],)), 127)
    urm = cast(md_m.MooncakeConnectorMetadata, us.build_connector_meta(_M())).requests["rd2"]
    ut = _rt([ds], [0], ["model.layers.0.attn"], [0], kvi.PartialKVHandoffDescriptor((0,), (1,), ("l",), 16))
    ut.tp_size, ut.dcp_size, ut.vllm_config.parallel_config.cp_kv_cache_interleave_size = 2, 2, 16
    uw: dict[str, Any] = {"remote_tp_rank_groups": [[0, 1, 2, 3]], "remote_dcp_size": 4, "local_block_size": 16}
    uw |= {"remote_block_size": 32, "remote_block_size_scale": 2, "spec": ds, "remote_interleave_size": 32}
    uw |= {"local_num_prompt_tokens": 128, "remote_num_prompt_tokens": 128, "num_external_tokens": 127}
    uw |= {"local_group_block_ids": urm.local_block_ids[0], "local_full_group_block_ids": urm.local_full_block_ids[0]}
    assert _gb(ut, remote_group_block_ids=urm.remote_block_ids[0], **uw) == [
        (0, [10], [40]),
        (1, [11], [40]),
        (2, [12], [40]),
        (3, [13], [40]),
    ]


@pytest.mark.parametrize(("r_tp", "r_pcp"), [(4, 2), (2, 4), (1, 4)], ids=["tp4-pcp2", "tp2-pcp4", "tp1-pcp4"])
def test_worker_multi_pcp_asymmetric_and_stubs(r_tp: int, r_pcp: int) -> None:
    tl = (_L0, "model.layers.20.long_kv_cache")
    st, sh = [[128], [64], [128], [128]], [[(1, 64, 2)], [(1, 32, 2)], [(1, 64, 2)], [(1, 64, 2)]]
    desc = kvi.PartialKVHandoffDescriptor((0,), (1,), tl, 64)
    al = [*tl, _LS, "model.layers.20.swa_cache"]
    t = _rt(
        [_spec(r=1), _spec(r=2), _spec("swa")], [0, 1, 2, 2], al, [0, 0, 1, 1], desc, tp_size=4, strides=st, shapes=sh
    )
    addrs = {
        p: {tp: [[10000 + p * 1000 + tp * 100], [20000 + p * 1000 + tp * 100]] for tp in range(r_tp)}
        for p in range(r_pcp)
    }
    pp = _pp(list(tl), [0, 0], block_strides=st[:2], block_lens=st[:2], block_shapes=sh[:2], pcp_tp_base_addrs=addrs)
    rem = H.make_metadata_groups(engine_id="epcp", tp_size=r_tp, pcp_size=r_pcp, pp_metadata=pp)
    t._validate_remote_metadata(rem, "epcp")
    with t._allow_missing_rebuild_layers_ctx(True):
        tg, pr = t._build_remote_transfer_layout(rem)
    assert pr == {0: [(0, 0), (1, 1)]}
    reqs = {f"r-{i}": _rm("epcp", f"e-{i}") for i in range(r_tp * r_pcp)}
    b, rids = t._build_transfer_block_buckets(pp, pr[0], tg[0], r_pcp, 1, reqs, {})
    exp = {(p, tp) for tp in range(r_tp) for p in range(r_pcp)}
    assert set(b) == exp and set(rids) == exp
    for (p, tp), ent in sorted(b.items()):
        assert ent[0][(0, 0)][0][1:] == ([11, 12], [101, 102]) and ent[1][(1, 1)][0][1:] == ([11, 12], [101, 102])
        rec: list[tuple[str, list[int]]] = []
        with patch(_READ, side_effect=_rec_read(rec, lambda sid, _s, dst, _l: (sid, dst.tolist()))):
            t._execute_tp_transfer_bucket(0, p, tp, r_pcp, r_tp, 1, pp, ent)
        tm = pp.metadata_by_pcp_rank[p].metadata_by_tp_rank[tp]
        dst_exp = [10000 + p * 1000 + tp * 100 + 101 * 128, 20000 + p * 1000 + tp * 100 + 101 * 64]
        assert rec == [(f"{tm.local_ip}:{tm.te_rpc_port}", dst_exp)]

    if (r_tp, r_pcp) == (4, 2):
        t.remote_metadata["epcp"], t.remote_tp_rank_groups["epcp"], t.remote_layer_index_pairs["epcp"] = rem, tg, pr
        with pytest.raises(ValueError, match="missing layers"):
            t._get_remote_metadata("epcp", "127.0.0.1", 6000)
        with pytest.raises(ValueError, match="missing transferable layers"), t._allow_missing_rebuild_layers_ctx(True):
            t._build_remote_transfer_layout(H.make_metadata_groups(engine_id="ebad", pp_metadata=_pp([_LS])))
        t2 = _rt([_spec()], [0, 0], [_L0, _L1], [0, 0])
        t2.kv_caches_base_addr = [[1000], [5000]]
        pp2 = _pp(
            [_L0, _L1],
            [1, 2],
            block_strides=[[128], [128]],
            block_lens=[[128], [128]],
            block_shapes=[[(1, 64, 2)]] * 2,
            tp_base_addrs={0: [[10000], [20000]]},
        )
        tp2, pr2 = t2._build_remote_transfer_layout(H.make_metadata_groups(engine_id="edg", pp_metadata=pp2))
        rm2_k: dict[str, Any] = {"local_block_ids": ([10, 11],), "local_full_block_ids": ([10, 11],)}
        rm2_k |= {"local_num_prompt_tokens": 129, "remote_num_prompt_tokens": 129, "num_computed_tokens": 0}
        rm2 = _rm("edg", "e-dg", remote_block_ids=([99], [20, 21], [30, 31]), partial_kv=False, **rm2_k)
        b2 = t2._build_transfer_block_buckets(pp2, pr2[0], tp2[0], 1, 1, {"rdg": rm2}, {})[0]
        cap: list[tuple[list[int], list[int], list[int]]] = []
        with patch(_READ, side_effect=_rec_read(cap, lambda _sid, s, d, le: (s.tolist(), d.tolist(), le.tolist()))):
            t2._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, pp2, b2[(0, 0)])
            st_t: Any = pw_m.MooncakePullRecvingThread.__new__(pw_m.MooncakePullRecvingThread)
            st_t.__dict__.update(engine=_M(), kv_cache_specs=[_spec()], layer_names=[_L0], kv_caches_base_addr=[[1000]])
            st_t.__dict__.update(block_strides=[[128]], block_lens=[[128]], block_shapes=[[(1, 64, 2)]])
            st_t.__dict__.update(tp_rank=0, tp_size=1, pcp_rank=0, pcp_size=1, local_metadata=_NS(local_ip="127.0.0.1"))
            peer = _NS(kv_caches_base_addr=[[10000]], local_ip="127.0.0.1", te_rpc_port=9000)
            rs = _NS(layer_dcp_sizes=[1], block_strides=[[128]], block_lens=[[128]], block_shapes=[[(1, 64, 2)]])
            rs.metadata_by_pcp_rank = {0: _NS(metadata_by_tp_rank={0: peer})}
            st_t._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, cast(Any, rs), {0: {(0, 0): [("rs", [2, 3], [5, 6])]}})
        e1 = ([1000 + 10 * 128, 5000 + 10 * 128], [10000 + 20 * 128, 20000 + 30 * 128], [256, 256])
        assert cap == [e1, ([1000 + 2 * 128], [10000 + 5 * 128], [256])]


def test_worker_rejects_null_and_oob_pages_global_circular_partial() -> None:
    t, pp = _rt([_spec(), H.make_circular_spec(64)], [0, 1], [_L0, _LC], [0, 1]), _pp([_L0, _LC])
    rem = H.make_metadata_groups(engine_id="en", pp_metadata=pp)
    tg, pr = t._build_remote_transfer_layout(rem)
    t.remote_metadata["en"], t.remote_tp_rank_groups["en"], t.remote_layer_index_pairs["en"] = rem, tg, pr
    lb = ([1, 2, 3, 4, 5], [10])
    nk: dict[str, Any] = {"local_block_ids": lb, "local_full_block_ids": lb, "local_num_prompt_tokens": 257}
    nk |= {"num_external_tokens": 256, "num_computed_tokens": 0, "partial_kv": False}
    nrg = _rm("en", "e-rg", remote_block_ids=([100, 101, 102, 0], [20]), **nk)
    t.request_queue.put(("en", {"rg": nrg}))
    t._process_next_batch()
    assert t.finished_requests.get_nowait() == ("rg", True) and {1, 2, 3, 4, 5, 10}.issubset(t.invalid_block_ids)
    t.can_report_invalid_block_ids = False
    t.invalid_block_ids.clear()
    t.request_queue.put(("en", {"rh": nrg}))
    t._process_next_batch()
    exp_res = KVConnectorTransferResults(finished_recving={"rh"}, failed_recving={"rh"})
    assert t.get_and_clear_finished_requests() == exp_res and not t.get_and_clear_invalid_block_ids()
    t.can_report_invalid_block_ids = True

    for br in (0, 0.5, True, -1, 256, 300):
        with pytest.raises(ValueError, match="full-KV remote block table"):
            t._build_transfer_block_buckets(
                pp, pr[0], tg[0], 1, 1, {"r": replace(nrg, remote_block_ids=([100, 101, 102, br], [20]))}, {}
            )  # type: ignore[list-item]
    for bl in (0, 0.5, True, -1, 256):
        lb2: Any = ([1, bl, 3, 4], [10])
        bm = replace(nrg, local_block_ids=lb2, local_full_block_ids=lb2, remote_block_ids=([100, 101, 102, 103], [20]))
        with pytest.raises(ValueError, match="full-KV local block table"):
            t._build_transfer_block_buckets(pp, pr[0], tg[0], 1, 1, {"r": bm}, {})
    for lc, rc in (([10], [0]), ([0], [20]), ([10], [0.5]), ([10], [True]), ([10], [-1]), ([10], [256]), ([256], [20])):
        lb3: Any = ([1, 2, 3, 4], lc)
        rb3: Any = ([100, 101, 102, 103], rc)
        cm = replace(nrg, local_block_ids=lb3, local_full_block_ids=lb3, remote_block_ids=rb3)
        with pytest.raises(ValueError, match="circular cache requires in-range positive integer"):
            t._build_transfer_block_buckets(pp, pr[0], tg[0], 1, 1, {"rc": cm}, {})
        t.request_queue.put(("en", {"rc": cm}))
        t._process_next_batch()
        assert t.finished_requests.get_nowait() == ("rc", True)

    pw: dict[str, Any] = {"request_id": "rp", "local_block_size_scale": 1, "remote_block_size_scale": 1}
    pw |= {"kernel_block_size": 64, "num_computed_tokens": 0, "partial_kv_end": 128}
    pw |= {"local_num_blocks": 64, "remote_num_blocks": 128}
    for br_p in ([101, 0], [101, 0.5], [101, True], [101, -1], [101, 128]):
        with pytest.raises(ValueError, match="partial-KV remote block table"):
            t._slice_partial_kv_blocks(local_full_group_block_ids=[11, 12], remote_group_block_ids=br_p, **pw)
    for bl_p in ([11, 0], [11, -1], [11, 64]):
        with pytest.raises(ValueError, match="partial-KV local block table"):
            t._slice_partial_kv_blocks(local_full_group_block_ids=bl_p, remote_group_block_ids=[101, 102], **pw)


def test_worker_rejects_null_and_oob_pages_dcp_swa_1tok_mamba() -> None:
    dt = _rt([_spec()], [0], [_L0], [0], tp_size=2)
    dt.dcp_size = 2
    dt.vllm_config = _NS(parallel_config=_NS(cp_kv_cache_interleave_size=64, enable_fault_tolerance=False))
    dw: dict[str, Any] = {"remote_tp_rank_groups": [[0, 1]], "remote_dcp_size": 2, "local_num_prompt_tokens": 257}
    dw |= {"remote_num_prompt_tokens": 257, "spec": _spec(), "local_dcp_size": 2}
    dw |= {"local_num_blocks": 64, "remote_num_blocks": 128}
    dcp_bad = [([10, 11], [100, 0]), ([10, 0], [100, 101]), ([10, 11], [100, 0.5]), ([10, 11], [100, True])]
    for lb4, rb4 in (*dcp_bad, ([10, 11], [100, -1]), ([10, 11], [100, 128]), ([10, 64], [100, 101])):
        with pytest.raises(ValueError, match="DCP block tables"):
            _gb(dt, local_group_block_ids=lb4, local_full_group_block_ids=lb4, remote_group_block_ids=rb4, **dw)

    st, spp = _rt([_spec("swa")], [0], [_LS], [0]), _pp([_LS])
    for bs in ([203, 0.5], [203, True], [203, -1], [203, 256]):
        with pytest.raises(ValueError, match="SWA remote block table"):
            _gb(st, remote_group_block_ids=bs, local_num_blocks=256, remote_num_blocks=256)
    stp, spr = st._build_remote_transfer_layout(H.make_metadata_groups(engine_id="e1t", pp_metadata=spp))
    for b1, pat in (
        (256, "SWA remote block table"),
        (0.5, "SWA remote block table"),
        (True, "SWA remote block table"),
        (-1, "SWA remote block table"),
        (0, "SWA equal-page transfer slice contains a null"),
    ):
        kw1: dict[str, Any] = {
            "local_block_ids": ([10],),
            "local_full_block_ids": ([10],),
            "local_num_prompt_tokens": 1,
        }
        kw1 |= {"remote_num_prompt_tokens": 1, "num_external_tokens": 1, "num_computed_tokens": 0, "partial_kv": False}
        with pytest.raises(ValueError, match=pat):
            st._build_transfer_block_buckets(
                spp, spr[0], stp[0], 1, 1, {"r1": _rm("e1t", "e1", remote_block_ids=([b1],), **kw1)}, {}
            )

    mt = _rt([H.make_mamba_spec()], [0], ["model.layers.0.mamba"], [0])
    mw: dict[str, Any] = {
        "local_group_block_ids": [10],
        "local_full_group_block_ids": [10],
        "local_num_prompt_tokens": 64,
    }
    mw |= {"remote_num_prompt_tokens": 64, "spec": H.make_mamba_spec(), "num_external_tokens": 64}
    mw |= {"local_num_blocks": 32, "remote_num_blocks": 32}
    for bm in (0, 0.5, True, -1, 32):
        with pytest.raises(ValueError, match="Mamba state requires in-range positive integer"):
            _gb(mt, remote_group_block_ids=[bm], **mw)


def test_worker_swa_equal_page_skips_leading_null_padding_below_live_window() -> None:
    st = _rt([_spec("swa")], [0], [_LS], [0])
    base: dict[str, Any] = {
        "local_group_block_ids": [0, 0, 22, 23, 24],
        "local_full_group_block_ids": [0, 0, 22, 23, 24],
        "remote_group_block_ids": [0, 203, 204],
        "local_num_prompt_tokens": 257,
        "remote_num_prompt_tokens": 256,
        "num_computed_tokens": 0,
        "num_external_tokens": 256,
        "local_num_blocks": 256,
        "remote_num_blocks": 256,
    }
    assert _gb(st, **base) == [(0, [22, 23], [203, 204])]
    scaled = base | {
        "local_block_size": 128,
        "remote_block_size": 128,
        "local_block_size_scale": 2,
        "remote_block_size_scale": 2,
        "local_group_block_ids": [0, 0, 22, 23],
        "local_full_group_block_ids": [0, 0, 22, 23],
        "remote_group_block_ids": [0, 203],
        "local_num_prompt_tokens": 385,
        "remote_num_prompt_tokens": 384,
        "num_external_tokens": 384,
    }
    assert _gb(st, **scaled) == [(0, [44, 45], [406, 407])]
    assert _gb(
        st,
        **(
            base
            | {
                "spec": replace(H.make_sliding_spec(64), sliding_window=128),
                "local_group_block_ids": [24],
                "num_computed_tokens": 256,
                "num_external_tokens": 0,
            }
        ),
    ) == [(0, [], [])]
    with pytest.raises(ValueError, match="remote block table does not cover the required live window"):
        _gb(st, **(base | {"remote_group_block_ids": [0, 0, 204]}))
    with pytest.raises(ValueError, match="local block table does not cover the required live window"):
        missing_local = [0, 0, 0, 23, 24]
        _gb(st, **(base | {"local_group_block_ids": missing_local, "local_full_group_block_ids": missing_local}))

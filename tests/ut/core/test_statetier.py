# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for StateTier ("Run Exact, Rest Compressed") configuration & runtime."""

from __future__ import annotations

from functools import wraps
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.attention.backends import gdn_attn, short_conv_attn
from vllm.v1.core import block_pool, kv_cache_utils, single_type_kv_cache_manager
from vllm.v1.core.sched import async_scheduler, output
from vllm.v1.request import RequestStatus

from tests.ut.distributed.kv_transfer import kv_connector_utils as kvu
from vllm_ascend import ascend_config, utils
from vllm_ascend.core import kv_cache_compat, statetier_pool
from vllm_ascend.models.qwen4_exp import cache_config
from vllm_ascend.ops.triton.mamba import statetier
from vllm_ascend.patch.platform import patch_balance_schedule, patch_kv_cache_coordinator, patch_statetier
from vllm_ascend.worker.v2 import attn_utils, model_runner
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

assert patch_statetier is not None
kvu.init_none_hash(kvu.sha256)
_AC, _STM, _KVC, _STP = ascend_config, single_type_kv_cache_manager, kv_cache_compat, statetier_pool
_Q4C, _OPS, _VER, _SP, _VCFG = cache_config, statetier, utils.vllm_version_is, kvu.SamplingParams, kvu.VllmConfig
_BF, _F32, _ABT, _OUT = torch.bfloat16, torch.float32, RequestStatus.FINISHED_ABORTED, kvu.create_model_runner_output
_COORD = patch_kv_cache_coordinator.AscendHybridKVCacheCoordinator
_HASHER, _P_CUR = kvu.get_request_block_hasher(16, kvu.sha256), "vllm.config.get_current_vllm_config_or_none"
_P_CAP = "vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity"
_FA, _CB, _MM = _STM.FullAttentionManager.layer_config, _STM.CircularBufferManager.layer_config, _STM.MambaManager
_m = lambda b, sh, dt: _MM.layer_config(kvi.MambaSpec(b, sh, dt), enable_prefix_caching=True)
_grp, _R = kvi.KVCacheGroup.from_layers, lambda a, b: list(range(a, b))
_fa = lambda b, k, h=128: _FA(kvu.FullAttentionSpec(block_size=b, num_kv_heads=k, head_size=h, dtype=_BF))
_cb = lambda b, h: _CB(_KVC.CircularBufferSpec(block_size=b, num_kv_heads=1, head_size=h, dtype=_BF, head_size_v=0))
_hashes = lambda p, n: [kv_cache_utils.BlockHash(f"{p}_{i}".encode().ljust(32, b"\x00")[:32]) for i in range(n)]
_req = lambda i, t, m=4, p=0: kvu.Request(i, t, _SP(max_tokens=m), None, block_hasher=_HASHER, priority=p)
_step = lambda s, rs: (o := s.schedule(), s.update_from_output(o, _OUT(rs)))[0]
_run = lambda s, r, rs=None: (s.add_request(r), _step(s, rs or [r]))[1]
_hit = lambda km, r, n, h=16: km.allocate_slots(r, n, h, km.get_computed_blocks(r)[0])


@pytest.fixture(autouse=True)
def _clean_statetier_state(monkeypatch: Any) -> Any:
    _ = [monkeypatch.setattr(_AC, k, None) for k in ("_ASCEND_CONFIG", "_INIT_VLLM_CONFIG")]
    _VER.cache_clear()
    yield
    _VER.cache_clear()


def _seed(s: Any, r: Any, n: int, *, free: bool = True) -> bool:
    km, c = s.kv_cache_manager, s.kv_cache_manager.coordinator
    assert km.allocate_slots(r, n) is not None and (km.unpin_statetier_units(c.take_statetier_ops()[2]) or True)
    _ = free and km.free(r), km.new_step_starts()
    return True


def _hybrid_kv(n: int = 32, bs: int = 128, *, circ: bool = False) -> kvi.KVCacheConfig:
    gdn, ple = _m(bs, ((3, 64), (4, 16, 64)), (_BF, _F32)), _m(bs, ((9, 64),), (_BF,))
    grps = [_grp({"l0.qsa": _fa(bs, 2, 64)}), _grp({"l1.gdn": gdn}), _grp({"l2.gdn": gdn}), _grp({"l0.ple": ple})]
    return kvi.KVCacheConfig(n, [], grps + ([_grp({"l0.ring": _cb(bs, 64)})] if circ else []))


def _qwen4_kv(n: int = 2, *, hv: int = 32, conv: int = 8192, kvh: int = 4, **kw: Any) -> kvi.KVCacheConfig:
    bs, slots, hs, cdt = 1152, kw.get("slots", 10), kw.get("hisparse", False), kw.get("cdt", _BF)
    comp = _FA(kvi.MLAAttentionSpec(block_size=bs, num_kv_heads=1, head_size=128, dtype=cdt, tokens_per_state=4))
    gdn, ple, cb = _m(bs, ((3, conv), (hv, 128, 128)), (_BF, _F32)), _m(bs, ((9, 8192),), (_BF,)), _cb(128, 128)
    rl = {f"layers.{i}.indexer.raw_key_cache": cb for i in range(slots)}
    cl = {f"layers.{i}.indexer.compressed_key_cache": comp for i in range(slots)}
    gg = [_grp({f"layers.{g * slots + i}.gdn": gdn for i in range(slots)}) for g in range(3)]
    ple_g = _grp({"layers.0.ple": ple})
    if hs:
        sp_hs: Any = kvi.HiSparsePageSpec(block_size=bs, page_size=bs * kvh * 512)
        return kvi.KVCacheConfig(n, [], [kvu.KVCacheGroupSpec([*rl], sp_hs), _grp(cl), _grp(rl), *gg, ple_g])  # type: ignore[list-item]
    vc: Any = NS(cache_config=NS(prefix_cache_retention_interval=None, enable_prefix_caching=True))
    grps = [_grp({f"layers.{i}.attn": _fa(bs, kvh) for i in range(slots)} | cl), _grp(rl), *gg, ple_g]
    return _Q4C.get_qwen4_exp_kv_cache_config(vc, grps, num_blocks=n)  # type: ignore[return-value]


def _wcfg(**kw: Any) -> Any:
    g, dflt_s = kw.get, "vllm.v1.core.sched.scheduler.Scheduler"
    cc = NS(enable_prefix_caching=g("pc", True), use_replayssm=g("replay", False), block_size=g("bs", 1152))
    pc = NS(decode_context_parallel_size=g("dcp", 1), prefill_context_parallel_size=g("pcp", 1))
    cc.prefix_cache_retention_interval, pc.pipeline_parallel_size = None, g("pp", 1)
    d = {"additional_config": g("add", {"statetier_config": {"enabled": g("en", True)}}), "cache_config": cc}
    d |= {"attention_config": NS(hisparse_config=g("hisparse")), "kv_transfer_config": g("kv_transfer")}
    d |= {"scheduler_config": NS(max_num_seqs=16, async_scheduling=False, scheduler_cls=g("sched_cls", dflt_s))}
    return NS(**d, parallel_config=pc, model_config=NS(max_model_len=32768), speculative_config=g("spec"))


@pytest.fixture
def make_sched(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    def _build(n: int = 24, **kw: Any) -> tuple[Any, Any, Any]:
        g, p = kw.get, str(tmp_path)
        bs, ml, cap, asy, pol = g("bs", 16), g("ml", 128), g("cap", 4), g("async_s", False), g("policy", "fcfs")

        def _fin(**k: Any) -> Any:
            k["model_config"].max_model_len, k["scheduler_config"].async_scheduling = ml, asy
            k["scheduler_config"].__dict__.update(max_model_len=ml, max_num_batched_tokens=ml, policy=pol)
            k["cache_config"].__dict__.update(enable_prefix_caching=True, use_replayssm=False, num_gpu_blocks=n)
            add = {"statetier_config": {"enabled": g("en", True)}, "runtime_config_hot_reload": False}
            add |= {"runtime_report_dir": p, "runtime_config_path": f"{p}/c_{g('tag', 's')}.json"}
            return _VCFG(**(k | {"kv_transfer_config": None, "additional_config": add}))

        with patch("tests.ut.distributed.kv_transfer.kv_connector_utils.VllmConfig", new=_fin):
            vcfg = kvu.create_vllm_config(max_num_batched_tokens=ml, block_size=bs)
        monkeypatch.setattr(_AC, "_INIT_VLLM_CONFIG", vcfg)
        s_cls, sm = (async_scheduler.AsyncScheduler if asy else kvu.Scheduler), kvu.StructuredOutputManager(vcfg)
        with patch(_P_CUR, return_value=vcfg), patch(_P_CAP, return_value=cap):
            s = s_cls(vcfg, _hybrid_kv(n, bs, circ=g("circ", False)), block_size=bs, structured_output_manager=sm)
        return s, s.kv_cache_manager.coordinator, getattr(s.kv_cache_manager.coordinator, "statetier_pool", None)

    return _build


@pytest.mark.parametrize("ver", ["0.35.0", "0.36.0.dev0"])
def test_dual_version_fail_fast_and_schema(monkeypatch: Any, make_sched: Any, ver: str) -> None:
    amb035 = (_VER("0.35.0"), monkeypatch.setenv("VLLM_VERSION", ver))[0]
    _VER.cache_clear()
    kv, off, on, mm = _hybrid_kv(16, 128), _wcfg(en=False), _wcfg(), _STM.MambaManager
    assert not (_AC.StateTierConfig().enabled or _AC.is_statetier_enabled(off) or _AC.resolve_statetier_active(off, kv))
    mc = NS(params=mm.Params(True, num_speculative_blocks=0, num_prefill_checkpoint_blocks=1))
    kw = {"config": mc, "block_size": 1152, "dcp_sharded": False, "vllm_config": off}
    assert mm.max_allocated_blocks_per_request(**kw) == 3 and mm.max_num_blocks_per_req(**kw, max_len=32768) == 29
    if ver == "0.35.0":
        for fn in (lambda: _AC.StateTierConfig(enabled=True), lambda: _AC.resolve_statetier_active(on, kv)):
            with pytest.raises(NotImplementedError, match="StateTier requires vLLM main"):
                fn()
        assert not amb035 or make_sched(12, en=False, tag="off035")[2] is None
        return
    assert _AC.StateTierConfig(enabled=True).enabled and _AC.is_statetier_enabled(on)
    for exc, bad in ((ValidationError, {"x": 1}), (ValueError, 123)):
        with pytest.raises(exc):
            _AC.is_statetier_enabled(_wcfg(add={"statetier_config": bad}))


_BS, _RC = patch_balance_schedule.BalanceScheduler, "vllm_ascend.core.recompute_scheduler.RecomputeScheduler"
_DYNTRA = {"statetier_config": {"enabled": True}, "scheduler_config": {"dyntra_lb_config": {"enabled": True}}}
_WS = type("_WS", (_BS,), {"schedule": wraps(_BS.schedule)(lambda self, *a, **k: None)})
_CU = type("_CU", (_BS,), {"update_from_output": lambda s, *a, **k: None})
_G: list[tuple[str, Any, dict[str, Any]]] = [("active", 4, {}), ("bal", 4, {"sched_cls": _BS}), ("no_cap", None, {})]
_G += [("replay", 4, {"replay": True}), ("disabled", 4, {"en": False}), ("hisparse", 4, {"hisparse": NS(top_k=64)})]
_G += [("kv_transfer", 4, {"kv_transfer": NS(kv_connector="MC")}), ("dcp", 4, {"dcp": 2}), ("pcp", 4, {"pcp": 2})]
_G += [("pp", 4, {"pp": 2}), ("dyntra", 4, {"add": _DYNTRA}), ("wrapped", 4, {"sched_cls": _WS})]
_G += [("spec", 4, {"spec": NS(num_speculative_tokens=2)}), ("recomp", 4, {"sched_cls": _RC})]
_G += [("unwrapped_base", 4, {"sched_cls": _BS.__bases__[0]}), ("custom_upd", 4, {"sched_cls": _CU})]


@pytest.mark.parametrize(("cid", "cap", "bkw"), _G)
def test_unified_gate_matrix(monkeypatch: pytest.MonkeyPatch, cid: str, cap: Any, bkw: dict[str, Any]) -> None:
    if _VER("0.35.0"):
        pytest.skip("vLLM main only")
    expect, is_hs, warns = cid in ("active", "bal"), bkw.get("hisparse") is not None, []
    kv, cfg, mm = (_qwen4_kv(2, hisparse=True) if is_hs else _hybrid_kv(32, 128)), _wcfg(**bkw), _STM.MambaManager
    monkeypatch.setattr(_AC, "_INIT_VLLM_CONFIG", cfg)
    monkeypatch.setattr(_AC.logger, "warning_once", lambda msg, *a: warns.append(msg % a if a else msg))
    with patch(_P_CAP, return_value=cap):
        assert _AC.resolve_statetier_active(cfg, kv) is expect and _AC.is_statetier_active(cfg) is expect
    assert (cid not in ("hisparse", "kv_transfer")) or any("StateTier is incompatible with" in w for w in warns)
    mc = NS(params=mm.Params(True, num_speculative_blocks=0, num_prefill_checkpoint_blocks=1))
    assert mm.max_allocated_blocks_per_request(mc, 1152, False, cfg) == (1 if expect else 3)
    assert mm.max_num_blocks_per_req(mc, 1152, False, cfg, 32768) == (1 if expect else 29)
    if cid in ("active", "disabled", "dcp"):
        monkeypatch.setattr(_AC, "_INIT_VLLM_CONFIG", cfg_c := _wcfg(**bkw))
        with patch(_P_CUR, return_value=cfg_c), patch(_P_CAP, return_value=cap):
            coord = _COORD(kv, 1024, 1024, True, False, bkw.get("dcp", 1), 128, 128)
        exp_cls = _STP.StateTierGDNManager if expect else mm
        assert (coord.statetier_pool is not None) is expect and isinstance(coord.single_type_managers[1], exp_cls)


def test_qwen4_backing_worker_and_builders(monkeypatch: pytest.MonkeyPatch, make_sched: Any) -> None:
    mp, cap_fn = monkeypatch.setattr, _OPS.compute_statetier_slab_capacity
    for hv, conv, kvh, r0 in ((16, 4096, 2, 1_179_648), (32, 8192, 4, 2_359_296)):
        kv = _qwen4_kv(2, hv=hv, conv=conv, kvh=kvh)
        lay = _Q4C.resolve_qwen4_statetier_backing(kv)
        assert lay is not None and cap_fn(kv) == 4 and lay.slot_backing_size == 2 * r0
    gl = [kv.kv_cache_groups[-1], *kv.kv_cache_groups[:-1]]
    bad = [kvi.KVCacheConfig(2, kv.kv_cache_tensors, gl), _qwen4_kv(2, cdt=torch.uint8), _qwen4_kv(2, hisparse=True)]
    assert not any(map(_Q4C.resolve_qwen4_statetier_backing, bad)) and cap_fn(_qwen4_kv(2, slots=7)) is None
    buf = torch.empty(kv.kv_cache_tensors[0].size, dtype=torch.uint8)
    plc, cv = {d.layers[0]: d for d in kv.kv_cache_tensors}, attn_utils.create_cache_component_views
    mv = lambda d, sh, dt: NS(kv_cache=cv(buf[d.offset : d.offset + 2 * d.block_stride], sh, dt, d.block_stride))
    assert lay is not None and lay.ple_layer_name is not None
    sfc = {ln: mv(plc[ln], ((2, 3, 8192), (2, 32, 128, 128)), (_BF, _F32)) for ln, _, _ in lay.gdn_owners}
    sfc[lay.ple_layer_name] = mv(plc[lay.ple_layer_name], ((2, 9, 8192),), (_BF,))
    ctx, calls = _OPS.StateTierWorkerContext(kv, sfc, torch.device("cpu")), []
    fk = {(1, 30, 32): lambda *a, **k: calls.append((len(a), a[12], k["IS_RESTORE"]))}
    monkeypatch.setattr(_OPS, "statetier_state_transfer_kernel", fk)
    (runner := model_runner.NPUModelRunner.__new__(model_runner.NPUModelRunner)).statetier_ctx = ctx
    with patch("vllm.v1.worker.gpu.model_runner.GPUModelRunner.update_requests"):
        runner.update_requests(NS(kv_cache_block_copies=None, statetier_restores=[(0, 0, 0, 1, 1, 1, 0)]))  # type: ignore[arg-type]
    assert ctx.enabled and calls == [(20, 2 * 73_728, True)]
    cap0, rsz, syncs, ev_ord, inf = _OPS._INITIAL_OP_CAP, _OPS._OP_RING_SLOTS, [], [], dict[int, int]()
    mk = lambda c: [torch.empty((c, 7), dtype=torch.int32) for _ in range(rsz)]
    ar = lambda c: ctx.__dict__.update(_ops_cpu_ring=mk(c), _ops_npu_ring=mk(c), _ops_slot_events=[None] * rsz)
    ctx.__dict__.update(device=NS(type="npu"), _alloc_ring=ar)
    rec = lambda s, _=0: inf.__setitem__(id(s), int(ctx._ops_cpu_ring[(ctx._ring_idx - 1) % rsz][0, 0]))
    ev = type("_E", (), {"record": rec, "synchronize": lambda s: ev_ord.append(inf.pop(id(s)))})
    mp(torch, "npu", NS(current_stream=lambda _: NS(synchronize=lambda: syncs.append(1)), Event=ev), raising=False)
    ctx._init_op_buffers()
    _ = [ctx._stage_ops([(i, 0, 0, 0, 0, 0, 0)]) for i in range(rsz + 2)]
    assert ev_ord == [0, 1] and not syncs and len(ctx._stage_ops([(0,) * 7] * (cap0 + 4))) == cap0 + 4 and syncs == [1]
    if not _VER("0.35.0"):
        vcfg = make_sched(bs=1152, ml=8192, tag="ple")[0].vllm_config
        st = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
        st.__dict__.update(vllm_config=vcfg, cache_config=vcfg.cache_config, prefix_caching=True, _mamba_ctx=1)
        with patch("vllm.v1.worker.gpu.model_states.mamba_hybrid.MambaHybridModelState.initialize_kv_cache"):
            st.initialize_kv_cache(kv, None)  # type: ignore[arg-type]
        assert st._statetier_active and not st.prefix_caching and st._mamba_ctx is None
        qsa, gdn, ple = (next(iter(kv.kv_cache_groups[idx].kv_cache_specs.values())) for idx in (0, 2, -1))
        pb = short_conv_attn.PleShortConvAttentionMetadataBuilder(ple, ["l0.ple"], vcfg, torch.device("cpu"))
        gb = gdn_attn.GDNAttentionMetadataBuilder(gdn, ["l1.gdn"], vcfg, torch.device("cpu"))
        i32 = lambda v: torch.tensor(v, dtype=torch.int32)
        qsl, sl, bt, z64 = i32([0, 1, 5]), i32([1153, 4096]), i32([[0], [1]]), torch.zeros(5, dtype=torch.int64)
        cm_kw = {"is_prefilling": torch.tensor([False, True]), "seq_lens_cpu_upper_bound": sl}
        cm = gdn_attn.CommonAttentionMetadata(*(qsl, qsl, sl, 2, 5, 4, 4096, bt, z64, True), **cm_kw)
        with pytest.raises((IndexError, RuntimeError)):
            pb.build(0, cm)
        pairs = ((qsa, NS(vllm_config=vcfg)), (ple, pb), (gdn, gb))
        st._disable_mamba_builder_prefix_caching([[NS(kv_cache_spec=sp, metadata_builders=[b]) for sp, b in pairs]])  # type: ignore[list-item]
        assert vcfg.cache_config.enable_prefix_caching and pb.build(0, cm).state_indices_tensor.tolist() == [0, 1]
        assert gb.build(0, cm).non_spec_state_indices_tensor.tolist() == [0, 1]


@pytest.mark.parametrize("abort", [False, True])
def test_pool_packing_tree_ref_delta_and_managers(abort: bool) -> None:
    bp: Any = block_pool.BlockPool(48, enable_caching=True, hash_block_size=16, enable_kv_cache_events=False)
    st: Any = _STP.StateTierPool(bp, 3, 4, 16, 16)
    fb, (ba, bb, bc, bd) = bp.free_block_queue.num_free_blocks, bp.get_new_blocks(4)
    ha, hab, hac, had = _hashes(f"m{int(abort)}", 4)
    ab_fn = lambda u: (st.pin_unit(u), st.abort_checkpoint(u))
    p = (st.create_checkpoint(ha, 16, [ba], [ha]), st.new_step_starts())[0]
    c1, c2 = st.create_checkpoint(hab, 32, [ba, bb], [ha, hab]), st.create_checkpoint(hac, 32, [ba, bc], [ha, hac])
    _, _, c3 = st.new_step_starts(), ab_fn(p), st.create_checkpoint(had, 32, [ba, bd], [ha, had])
    _ = bp.free_blocks(ordered_blocks=[bd, bc, bb, ba]), st.new_step_starts(), st.pin_unit(c3)
    p2, _ = st.create_checkpoint(ha, 16, [ba], [ha]), [st.on_hit(c1) for _ in range(70)]
    assert p2 and c1 and c2 and c3 and len(st.slabs) == 1 and st.num_evictable_blocks() == 2
    assert len(st._evict_heap) <= 64
    ab_fn(p2)
    if abort:
        ab_fn(c1)
    else:
        assert st._evict_unit(c1) == 1
    assert st._evict_unit(c2) == 1 and st.qsa_blk_to_unit[ba.block_id] is c3
    st.unpin_unit(c3)
    st.evict_until_free(fb)
    assert bp.free_block_queue.num_free_blocks == fb and not st.slabs
    if not abort:
        qt, ht = bp.get_new_blocks(4), _hashes("tree", 4)
        deep, mid = st.create_checkpoint(ht[3], 64, qt, ht), st.create_checkpoint(ht[1], 32, qt, ht)
        assert not bp.free_blocks(reversed(qt)) and deep and mid and deep.parent is mid and deep.delta_tokens == 32
        sp: Any = NS(block_size=16, dcp_sharded=False, manager_config=NS(params=None))
        mkw: dict[str, Any] = {"enable_caching": True, "scheduler_block_size": 16}
        g0 = _STP.StateTierGDNManager(sp, bp, kv_cache_group_id=1, needs_kv_cache_zeroing=True, **mkw)
        ple = _STP.StateTierPLEManager(sp, bp, g0, kv_cache_group_id=2, **mkw)
        assert g0.allocate_new_blocks("r1", 16, 16) == ple.allocate_new_blocks("r1", 16, 16)
        assert not ple.pop_blocks_for_free("r1") and not bp.free_blocks(g0.pop_blocks_for_free("r1"))


def test_scheduler_e2e_preemption_livelock_and_fences(make_sched: Any) -> None:
    if _VER("0.35.0"):
        pytest.skip("vLLM main only")
    s, coord, pool = make_sched(64, ml=256, cap=4, tag="on")
    km, qsa_m = s.kv_cache_manager, coord.single_type_managers[coord._statetier_qsa_gid]
    assert pool and hasattr(output.SchedulerOutput, "statetier_restores")
    r_sd, r2 = _req("sd", _R(50, 82), 16), _req("st2", _R(50, 98), 16)
    _seed(s, r_sd, 32, free=False)
    cb, unit = km.get_computed_blocks(r2)[0], pool.lookup(r_sd.block_hashes[1])
    with patch.object(coord, "allocate_new_blocks", side_effect=RuntimeError("boom")), pytest.raises(RuntimeError):
        km.allocate_slots(r2, 16, num_new_computed_tokens=32, new_computed_blocks=cb)
    assert unit and unit.pin_count == 0 and coord.take_statetier_ops() == ([], [], [])
    _ = km.free(r2), km.free(r_sd)
    rs, sr1 = _req("s", _R(10, 26)), _req("r1", _R(10, 26) + _R(50, 66))
    sr2, rf = _req("r2", _R(10, 26) + [77]), _req("fin", _R(700, 716))
    assert _seed(s, rs, 16, free=False) and _hit(km, sr1, 16) and _hit(km, sr2, 1)
    _, (rests, snaps, unp) = coord.statetier_filter_pending_ops(scheduled_req_ids={"r2"}), coord.take_statetier_ops()
    assert km.unpin_statetier_units(unp) is None and qsa_m.num_cached_block["r1"] == 1 and len(rests) == 1 and not snaps
    assert km.allocate_slots(rf, 16, delay_cache_blocks=True) and qsa_m.req_to_blocks["fin"][0].block_hash is None
    _ = [km.free(r) for r in (rs, sr1, sr2, rf)], s.reset_prefix_cache(True)
    s1, _, p1 = make_sched(12, ml=256, tag="ev")
    rl2, rs2, rc2 = _req("lg", _R(600, 696)), _req("sh", _R(600, 616)), _req("ad", _R(600, 616) + [9])
    assert _seed(s1, rl2, 96) and _seed(s1, rs2, 16) and _hit(s1.kv_cache_manager, rc2, 1, 16)
    assert not p1.has_hash(rl2.block_hashes[5]) and p1.has_hash(rs2.block_hashes[0])
    s.defer_block_free, s.sched_step_seq, s.processed_step_seq = True, 4, 3
    udf = (_run(s, rdf := _req("df1", _R(2100, 2116))), pool.hash_to_unit[rdf.block_hashes[0]])[1]
    assert udf.pin_count == 1
    s.finish_requests(["df1"], _ABT)
    _run(s, _req("df2", _R(2200, 2210)))
    assert udf.pin_count == 0 and not s.deferred_statetier_unpins
    sp, _, pp = make_sched(9, policy="priority", tag="prio")
    rl, rh = _req("low", _R(100, 114), 16, 10), _req("high", _R(200, 216), 16, 1)
    o3 = (_run(sp, rl), _run(sp, rh, [rl, rh]), sp.schedule())[2]
    assert "low" in (o3.preempted_req_ids or ()) and o3.statetier_snapshots is None and not pp.pinned_units
    _ = sp.update_from_output(o3, _OUT([rh])), sp.finish_requests(["high"], _ABT), _step(sp, [rl])
    sp.kv_cache_manager.new_step_starts()
    assert sp.kv_cache_manager.get_computed_blocks(_req("p", list(rl.all_token_ids[:16]) + [999]))[1] == 16
    sa, _, pa = make_sched(24, ml=256, async_s=True, tag="ar")
    oa1 = (sa.add_request(ra := _req("ar1", _R(2000, 2016))), sa.schedule())[1]
    assert not sa.reset_prefix_cache(False) and sa.reset_prefix_cache(True) and not pa.hash_to_unit
    oa2, u2, _ = sa.schedule(), pa.hash_to_unit[ra.block_hashes[0]], sa.update_from_output(oa1, _OUT([ra]))
    assert u2.pin_count == 1
    sa.update_from_output(oa2, _OUT([ra]))
    assert u2.pin_count == 0
    for nb, circ, evict in ((12, False, True), (12, True, False), (13, True, True)):
        sb, _, p_sb = make_sched(nb, ml=256, circ=circ, tag=f"sb{nb}{int(circ)}")
        _ = _run(sb, seed := _req("seed", _R(1200, 1297 if not circ else 1281), 1)), sb.finish_requests(["seed"], _ABT)
        sb.add_request(_req("cold", _R(1200, 1328 if not circ else 1344)))
        assert "cold" not in sb.schedule().num_scheduled_tokens and (not p_sb.has_hash(seed.block_hashes[-1])) is evict

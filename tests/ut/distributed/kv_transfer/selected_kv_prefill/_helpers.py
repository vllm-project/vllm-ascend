# SPDX-License-Identifier: Apache-2.0
import atexit
import contextlib
import ctypes
import functools
import pathlib
import shutil
import subprocess
import tempfile
import threading
from collections import Counter, deque
from dataclasses import make_dataclass
from types import SimpleNamespace as ns
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend import utils as ascend_utils
from vllm_ascend.core import kv_cache_interface as kci
from vllm_ascend.core import selected_kv_config as skv_cfg
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import (
    direct_gva_step_controller as dgsc,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer as lkt
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import (
    sparse_column_layout as scl,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import SharedBlockData
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import runtime as skv_rt

HI_GVA, _FACTS = (1 << 60) + 1, (set, dict, list, deque, Counter, threading.Event)
MAPPER_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))
_TF: list[Any] = ["layer_idx_in_group", "shared_block_data", "block_ranges", ("group_id", int, 0)]
make_task = make_dataclass("FakeTask", [*_TF, ("use_key_major_ranges", bool, False)])
_evs, _a64 = (lambda n: [threading.Event() for _ in range(n)]), (lambda v: np.array(v, np.int64))
ml = lambda i, s="attn": f"model.layers.{i}.self_attn.{s}"
_sp = lambda c, bs, hs, dt, **kw: getattr(kci, c)(block_size=bs, num_kv_heads=1, head_size=hs, dtype=dt, **kw)
mla_spec = lambda bs, hs, dt, **kw: _sp("AscendMLAAttentionSpec", bs, hs, dt, **kw)
idx_spec = lambda bs, hs, dt, **kw: _sp("AscendSFAIndexerCacheSpec", bs, hs, dt, **kw)
swa_spec = lambda bs, hs, dt, sw, **kw: _sp("AscendSlidingWindowMLASpec", bs, hs, dt, sliding_window=sw, **kw)
tail_spec = lambda: _sp(
    "AscendIndexerKPoolTailSpec", 4, 128, torch.float32, ring_capacity=4, sliding_window=4, compress_ratio=4
)
mamba_spec = lambda bs=128: MambaSpec(shapes=((2, 4),), dtypes=(torch.float32,), block_size=bs)
_W_S = (
    "F:use_block_key_layerwise,load_async,use_kvpp;T:use_layerwise_transfer,async_scheduling;1:pp_size,dcp_size;"
    "N:external_slot_release_waiter,sync_save_events,kv_send_thread;S:_invalid_block_ids;0:next_layer_to_submit;"
    "D:prefetch_layer_map,_step_leased_gva_meta;Q:_deferred_leases;C:_lease_refs,_held_removes;"
    "E:_layer_load_aborted,_save_disabled;L:_direct_step_hooks"
)
_PW_S = (
    f"{_W_S};F:_closed,use_eagle,has_shared_kv,_dflash_save_pending,consumer_is_to_put,save_decode_cache;"
    "N:kv_recv_thread,cache_coordinator,_previous_save_batch,_dflash_draft_start_layer;0:block_key_hybrid,"
    "layerwise_key_layer_offset,layerwise_max_transfer_blocks,tp_rank;T:use_layerwise,layerwise_offload;"
    "1:num_kv_cache_groups,put_step,tp_size,pcp_size;S:_step_load_keys,_failed_requests,"
    "_retired_store_req_ids,_put_started_keys,_dspark_draft_layer_names,_attention_saved_layers;"
    "Z:_compute_reachable_load_masks,_compute_reachable_store_masks,_process_save_for_layer_batch,"
    "_alloc_gvas_for_save,_build_shared_save_data;D:_masked_runs_cache,_block_key_snapshots,"
    "physical_layer_to_group_layers,_snapshot_keys,_global_to_local_layer,_extra_config"
)
_SP_K = (
    "F:enable_dbo,enable_expert_parallel,use_sequence_parallel_moe,enable_batch_sharded_sampling,"
    "enable_fault_tolerance;"
    "1:pipeline_parallel_size,prefill_context_parallel_size,decode_context_parallel_size,"
    "data_parallel_size,tensor_parallel_size"
)


def _spec(txt: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    v: dict[str, Any] = {
        "0": 0,
        "1": 1,
        "F": False,
        "T": True,
        "N": None,
        "S": set,
        "D": dict,
        "L": list,
        "Q": deque,
        "C": Counter,
        "E": threading.Event,
    } | (extra or {})
    r: dict[str, Any] = {}
    for s in txt.split(";"):
        vk, ks = s.split(":")
        val = v[vk]
        r |= {k: val() if callable(val) and val in _FACTS else val for k in ks.split(",")}
    return r


def raises(exc, pat, fn, *a, **kw):
    with pytest.raises(exc, match=pat):
        fn(*a, **kw)


def with_mapper(lib, cb, fn):
    lib.selected_kv_sim_set_mapper(None if cb is None else ctypes.cast(cb, ctypes.c_void_p).value)
    try:
        return fn()
    finally:
        lib.selected_kv_sim_set_mapper(None)


class FakeEvent:
    def __init__(self, ready: bool = True, *, _log: list[Any] | None = None) -> None:
        self.ready, self.recorded, self.synchronized, self._log = ready, 0, 0, _log
        self.recorded_streams: list[Any] = []

    def record(self, stream: Any = None, **_kw) -> None:
        sid = getattr(stream, "npu_stream", None)
        self.recorded += 1
        self.recorded_streams.append(sid)
        if self._log is not None:
            self._log.append((sid, "record", self))

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.synchronized += 1
        self.ready = True


make_shared = lambda i, g, k=None, *, req_ids=(), is_last_chunks=(), load_keys=(): SharedBlockData(
    i, g, list(req_ids), list(is_last_chunks), k, load_keys=list(load_keys)
)
make_kcfg = lambda nb, sp, bs=128, ex=(): KVCacheConfig(
    nb, [], [KVCacheGroupSpec(list(sp), UniformTypeKVCacheSpecs(bs, sp)), *ex]
)


def make_bld(le, ad, off, st=None, layer_byte_offset=0):
    b = ns(
        layer_byte_offset=layer_byte_offset,
        _block_len_np=_a64(le),
        _block_stride_np=_a64(le if st is None else st),
        _kv_caches_base_addr_np=_a64(ad),
        _layer_cache_entry_offsets_np=_a64(off),
    )
    b.num_layer_columns = lkt.LayerBatchBuilder.num_layer_columns.__get__(b)
    b.get_layer_column_geometry = lkt.LayerBatchBuilder.get_layer_column_geometry.__get__(b)
    return b


_RT_S = "N:group_builders,_fatal_error,request_queue;E:load_disabled,_load_abort_event,_step_drain_abort"


def make_recv_thread(bld=None, **kw):
    r = ns(
        **(
            _spec(_RT_S)
            | dict(layer_batch_builder=bld, raise_if_failed=lambda: None, stop=lambda: None, is_alive=lambda: False)
            | {"join": lambda timeout=None: None}
            | kw
        )
    )
    if "has_load_error_or_abort" not in kw:
        r.has_load_error_or_abort = lambda: (
            r._fatal_error is not None or r.load_disabled.is_set() or r._load_abort_event.is_set()
        )
    return r


def make_req(req_id: str, h: int, q: int, pages, gvas, **kw) -> Any:
    gid, ng = kw.get("group_id", 0), kw.get("num_groups", 1)
    sp = LoadSpec(kw.get("vllm_cached_tokens", 0), h, True, kvpool_store_skip_tokens=kw.get("skip_tokens", h))
    gb_o, gg_o = kw.get("block_ids_by_group"), kw.get("load_gvas_by_group")
    gb = [list(b) for b in gb_o] if gb_o else [list(pages) if g == gid else [] for g in range(ng)]
    gg = [_a64(g) for g in gg_o] if gg_o else [_a64(gvas if g == gid else []) for g in range(ng)]
    pt, lc = kw.get("partial") or [], kw.get("is_last_chunk", True)
    return ReqMeta(
        req_id,
        h + q,
        gb,
        load_spec=sp,
        is_last_chunk=lc,
        block_ids_by_group_np=[_a64(b) for b in gb],
        load_block_gvas_by_group_np=gg,
        partial_load_gva_per_group=pt,
        load_gva_block_offset=kw.get("load_gva_block_offset", 0),
    )


def make_sparse_entry(ln, ll, gid, lig, pr, sbr, caches, offs, rbs, dstr, cols, is_eph=True, **kw):
    assert sbr % pr == 0
    tpr, r = kw.get("tokens_per_row", 1), kw.get("role", scl.SparseColumnRole.SPARSE_MAIN)
    args = (r, ln, ll, gid, lig, caches, offs, rbs, dstr, cols, pr, sbr // pr, tpr, sbr * tpr, is_eph)
    return scl.SparseColumnDescriptor(*args)


def entry(ln, pr, sc, caches, offs, rbs, dstr=None, **kw):
    dstr, cols = dstr or tuple(pr * rb for rb in rbs), kw.pop("cols", tuple(range(len(caches))))
    lid, gid = kw.pop("lid", 0), kw.pop("gid", 0)
    return make_sparse_entry(ln, lid, gid, kw.pop("lig", lid), pr, pr * sc, caches, offs, rbs, dstr, cols, **kw)


def make_worker_stub(nb: int, layers: int, load_sh, save_sh=None, **kw):
    gid, ng = kw.pop("group_id", 0), kw.pop("num_groups", 1)
    sbs, cpl, mk = kw.pop("sched_block_size", 128), kw.pop("cols_per_layer", 2), kw.pop("task_fn", make_task)
    z = np.zeros(layers * cpl, np.int64)
    bld = make_bld(z, z, np.arange(0, layers * cpl + 1, cpl, dtype=np.int64), z)
    lt = [[mk(i, load_sh, ["r"], group_id=gid)] for i in range(layers)]
    st = [[mk(i, save_sh, ["r"], group_id=gid)] if save_sh else [] for i in range(layers)]
    d = _spec(_W_S) | dict(num_blocks=nb, num_layers=layers, num_kv_cache_groups=ng, cacheable_group_ids={gid})
    d |= dict(grouped_block_size=[sbs] * ng, num_prefetch_layers=2, _invalid_block_ids_lock=threading.RLock())
    d |= dict(_as_cache_tuple=BaseKVPoolWorker._as_cache_tuple, _drain_transfer_queues=lambda: None)
    d |= dict(kv_recv_thread=make_recv_thread(bld, group_builders={gid: bld} if ng > 1 else None))
    d |= dict(reclaim_aborted_step_leases=lambda: None, layer_load_finished_events=_evs(layers))
    w = ns(**(d | dict(layer_save_finished_events=_evs(layers), layer_load_tasks=lt, layer_save_tasks=st) | kw))
    w.detach_direct_step_hook = lambda h: w._direct_step_hooks.remove(h) if h in w._direct_step_hooks else None
    return w


def sh_worker(nb: int, nl: int, gvas, p_str: int, pages, **kw):
    sh = make_shared(_a64(pages), _a64([int(gvas[p]) for p in pages]))
    return make_worker_stub(nb, nl, sh, _step_leased_gva_meta={int(gvas[p]): p_str for p in pages}, **kw)


def make_pool_worker(orig_w=None, rt=None, rm=None, **kw) -> Any:
    p: Any = object.__new__(pool_worker.LayerwiseKVPoolWorker)
    nl, z = kw.get("num_layers", getattr(orig_w, "num_layers", 4)), lambda *_a, **_k: None
    d = _spec(_PW_S, {"Z": z}) | dict(
        num_blocks=kw.get("num_blocks", 4), cacheable_group_ids={0}, grouped_block_size=[128]
    )
    d |= dict(hash_block_size=128, kv_role="kv_producer", independent_layers=[], dflash_draft_layer_names=frozenset())
    d |= dict(group_uses_align_state=[False], layerwise_key_layers=nl, _reused_layers_by_group={0: set(range(nl))})
    d |= dict(_invalid_block_ids_lock=threading.RLock(), _direct_step_hooks=[rt] if rt is not None else [])
    d |= dict(selected_kv_runtime=rt, layer_load_finished_events=_evs(nl), layer_save_finished_events=_evs(nl))
    d |= dict(_make_layerwise_full_key=lambda g, b: f"kl_{g}_{b[:4]}")
    d["layerwise_backend"] = ns(fence_drains_recv=lambda: True, send_fence_backlog=lambda: 0)
    p.__dict__.update((orig_w.__dict__ if orig_w else {}) | d | kw)
    p._data_plane = GvaDataPlane(p)
    p.m_store = kw.get("m_store") or ns(batch_remove_lease=rm or MagicMock(return_value=0), close=MagicMock())
    return p


def make_recv_stub(bld, final_id: int = 0, **kw):
    r: Any = object.__new__(lkt.KVCacheStoreLayerRecvingThread)
    d = _spec("F:use_block_key_layerwise,use_key_major_layerwise;N:group_builders,external_slot_release_waiter")
    d |= _spec("E:load_disabled,_step_drain_abort") | dict(layerwise_backend=MagicMock(), layer_batch_builder=bld)
    fl = dict(final_layer_id=final_id, layer_load_finished_events=_evs(final_id + 1))
    r.__dict__.update(d | fl | dict(_wait_for_reuse_saves=lambda _d: True) | kw)
    return r


def run_fin_keys(pw, hook, keys, rm_spy, fence_ev=None):
    pw._step_load_keys, hook.take_step_fence = set(keys), lambda: dgsc.StepFenceHandoff(True, fence_ev)
    assert pw.get_finished(set(), ns(preempted_req_ids=set())) == (set(), set())
    pw.wait_for_previous_save()
    return [tuple(sorted(c.args[0])) for c in rm_spy.call_args_list]


class _NpuProxy:
    """Proxy torch.npu so monkeypatch restores torch.npu without delattr on MagicMock."""

    def __init__(self, target: Any) -> None:
        self._target = target

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def setup_patched_npu_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install fake NPU streams/events and CPU-safe torch.empty for selected_kv_prefill UTs."""
    log: list[tuple[int | None, str, Any]] = []
    mk_s = lambda sid: ns(npu_stream=sid, wait_event=MagicMock(side_effect=lambda ev: log.append((sid, "wait", ev))))
    comp, ids, sync_m, orig_empty = mk_s(101), iter(range(201, 999)), MagicMock(), torch.empty
    cur = [comp]

    @contextlib.contextmanager
    def _sw(x):
        cur.append(cur[0])
        cur[0] = x or comp
        try:
            yield cur[0]
        finally:
            cur[0] = cur.pop()

    proxy = _NpuProxy(torch.npu)
    monkeypatch.setattr(torch, "npu", proxy)
    attrs = (("Stream", lambda **_k: mk_s(next(ids))), ("Event", lambda ready=True: FakeEvent(ready, _log=log)))
    for k, v in (*attrs, ("current_stream", lambda: cur[0]), ("stream", _sw), ("synchronize", sync_m)):
        setattr(proxy, k, v)
    monkeypatch.setattr(ascend_utils, "enable_custom_op", lambda: True, raising=False)
    mk_e = lambda s, **kw: orig_empty(s, **{k: v for k, v in kw.items() if k != "pin_memory"})
    monkeypatch.setattr(torch, "empty", mk_e)
    return ns(compute_stream=comp, sync=sync_m, event_log=log)


def make_vllm_config(**overrides):
    ex = {"backend": "memcache", "use_layerwise": True, "load_async": False, "layerwise_num_shared_buffers": 2}
    ex["layerwise_independent_layers"] = []
    mc_d = _spec("F:is_encoder_decoder,enable_sleep_mode,is_deepseek_mla,supports_kv_cache_grouping")
    hf = ns(model_type="glm_moe_dsa", index_topk=2048)
    mc = ns(**mc_d, enforce_eager=True, architectures=None, max_model_len=200000, hf_text_config=hf)
    mc.get_num_layers, mc.get_total_num_hidden_layers = (lambda _p=None: 4), (lambda: 4)
    cc_d = _spec("N:kv_cache_memory_bytes,num_gpu_blocks_override,prefix_cache_retention_interval")
    cc = ns(**cc_d, cache_dtype="int8", enable_prefix_caching=False)
    cc.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBHNC
    mbt, mns = skv_cfg.SELECTED_KV_MAX_BATCHED_TOKENS, skv_cfg.SELECTED_KV_MAX_REQUESTS
    sc = ns(async_scheduling=False, disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=mbt, max_num_seqs=mns)
    ktc = KVTransferConfig(kv_role="kv_producer", kv_connector="AscendStoreConnector", kv_connector_extra_config=ex)
    cfg = ns(kv_transfer_config=ktc, additional_config={}, speculative_config=None, model_config=mc, cache_config=cc)
    pc, ac = ns(**_spec(_SP_K)), ns(hisparse_config=None, indexer_kv_dtype="int8")
    cfg.__dict__.update(parallel_config=pc, attention_config=ac, scheduler_config=sc)
    cfg.compilation_config = ns(use_breakable_cudagraph=False)
    for k, v in overrides.items():
        s, _, f = k.partition(".")
        setattr(getattr(cfg, s) if f else cfg, f or s, v)
    return cfg


def make_bw(specs, sfc, sel_on, avail=4 << 30, **vc_ovr):
    b = {"model_config.max_model_len": 16384, "scheduler_config.max_num_batched_tokens": 32}
    ovr = {**b, "scheduler_config.max_num_seqs": 4} | vc_ovr
    cfg = make_vllm_config(additional_config={"selected_kv_config": {"enabled": True}}, **ovr)
    rn = ns(compilation_config=ns(static_forward_context=sfc))
    w = ns(vllm_config=cfg, cache_config=cfg.cache_config, model_runner=rn, ascend_config=ns(selected_kv_config=sel_on))
    w.__dict__.update(available_kv_cache_memory_bytes=avail, get_kv_cache_spec=lambda: specs)
    return cfg, rn, w


def register_sim_pool(ops, lib, num_blocks: int, stride: int, *, seed: int = 19, mapped_pages=None):
    pool_np = np.random.default_rng(seed).integers(1, 240, size=(num_blocks, stride), dtype=np.uint8)
    gva_list = np.array([int(pool_np.ctypes.data) + p * stride for p in range(num_blocks)], dtype=np.uint64)
    allowed = None if mapped_pages is None else [(int(gva_list[p]), int(gva_list[p]) + stride) for p in mapped_pages]
    _ok = lambda g: allowed is None or any(lo <= int(g) < hi for lo, hi in allowed)
    cb = MAPPER_CB(lambda g, _m, ov: (ov.__setitem__(0, g), 0)[1] if _ok(g) else -1)

    def exporter(gvas_np, sizes_np, span_bytes, allow_unmapped=True):
        assert np.all(sizes_np >= span_bytes)
        args = (torch.from_numpy(gvas_np), torch.from_numpy(sizes_np), int(span_bytes), bool(allow_unmapped))
        return with_mapper(lib, cb, lambda: ops.selected_kv_export_bases(*args).numpy())

    exporter_any: Any = exporter
    exporter_any._cb_keepalive = cb
    return pool_np, gva_list, exporter_any


def make_rt(w, entries, obl=None, **kw):
    d = dict(entries=entries, owner_by_layer=obl or {entries[0].layer_name: entries[0].layer_name})
    d |= dict(device="cpu", max_num_batched_tokens=16, max_num_seqs=2, max_model_len=2048, min_history_tokens=128)
    return skv_rt.SelectedKVRuntime(w, **(d | dict(max_query_ratio=0.5, exporter=lambda g, *_a: g) | kw))


def make_rt_stub(w, **kw) -> Any:
    r: Any = object.__new__(skv_rt.SelectedKVRuntime)
    s_t = "N:step,_completed_fence,_prev_compute_done;F:_unsynced,_needs_abort_fence;L:_ring,scratch,outputs;"
    ex = dict(worker=w, _state=dgsc.HookState.READY, _step_seq=0, _seen_reqs=())
    r.__dict__.update(_spec(f"{s_t}D:_req_max_tokens,entry_by_name") | ex | kw)
    return r


def make_sfa_impl(**kw) -> Any:
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    im: Any = object.__new__(AscendSFAImpl)
    skip = kw.get("skip_topk", False)
    d = dict(_skip_topk=skip, indexer=None if skip else ns(topk_output_width=kw.get("topk_width", 2048)))
    d |= dict(topk_indices_buffer=kw.get("topk_buf"), use_index_cache=kw.get("use_index_cache", True))
    im.__dict__.update(d, _is_mtp_layer=kw.get("mtp", False), enable_sparse_sfa_hif8=kw.get("hif8", False))
    im.enable_sparse_sfa_turboquant = kw.get("turboquant", False)
    return im


def make_dsa_impl(**kw) -> Any:
    from vllm_ascend.attention.dsa_v1 import AscendDSAImpl

    im: Any = object.__new__(AscendDSAImpl)
    im.compress_ratio, im.turboquant = kw.get("compress_ratio", 4), kw.get("turboquant")
    im.swa_cache_layer = ns(prefix=sp) if (sp := kw.get("swa_prefix", "")) else None
    ia = dict(skip_topk=kw.get("skip_topk", False), use_index_cache=kw.get("use_index_cache", True))
    ia |= dict(topk_indices_buffer=kw.get("topk_buf"), prefix=kw.get("prefix", ""))
    ks = (("index_topk", kw.get("index_topk", 2048)), ("topk_tokens", kw.get("topk_tokens")))
    ia |= {k: v for k, v in ks if v is not None}
    if kp := kw.get("k_cache_prefix", ""):
        ia["k_cache"] = ns(prefix=kp)
    im.indexer = ns(**ia) if kw.get("has_indexer", True) else None
    hit, htt = kw.get("hf_index_topk", 2048), kw.get("hf_text_index_topk")
    hc = ns(index_topk=hit) if hit is not None else None
    im.vllm_config = ns(model_config=ns(hf_config=hc, hf_text_config=ns(index_topk=htt) if htt is not None else None))
    return im


def compile_hybm_so(tmp_path: pathlib.Path, tag: str, code: str) -> str:
    cc = shutil.which("c++") or pytest.skip("A host C++ compiler is required")
    s, o = tmp_path / f"f_{tag}.cpp", str(tmp_path / f"libf_{tag}.so")
    s.write_text(code)
    subprocess.run([cc, "-std=c++17", "-shared", "-fPIC", str(s), "-o", o], check=True)
    return o


def assert_rt_fixed_bytes_eq(runner, rt) -> None:
    b = sum(t.numel() * t.element_size() for t in (*rt.scratch, *rt.outputs))
    b += sum(r.dev_meta.numel() * r.dev_meta.element_size() for r in rt._ring)
    assert runner.selected_kv_budget.fixed_bytes == b


@functools.lru_cache(maxsize=1)
def load_host_sim():
    cc = shutil.which("c++") or pytest.skip("A host C++ compiler is required")
    hd, path_cls = pathlib.Path(__file__).resolve().parent, pathlib.Path
    csrc, tmp = hd.parents[4] / "csrc", path_cls(tempfile.mkdtemp(prefix="skv_"))
    atexit.register(shutil.rmtree, tmp, True)
    t_inc = [f for p in torch.utils.cpp_extension.include_paths() for f in ("-isystem", p)]
    fl = ["-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-DSELECTED_KV_HOST_SIM", f"-I{hd}", f"-I{csrc / 'kernels'}"]
    abi = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"
    run = lambda cmd: subprocess.run(cmd, capture_output=True, text=True)
    ko, oo, so = str(tmp / "k.o"), str(tmp / "o.o"), tmp / "libselected_kv_host_sim.so"
    p = run([cc, "-std=c++17", *fl, "-c", str(csrc / "kernels/selected_kv_kernels.cpp"), "-o", ko])
    assert p.returncode == 0, p.stderr
    for std in ("c++17", "c++20"):
        op = run([cc, f"-std={std}", *fl, *t_inc, abi, "-c", str(csrc / "selected_kv_ops.cpp"), "-o", oo])
        if op.returncode == 0:
            break
    assert op.returncode == 0, op.stderr
    ld = path_cls(torch.__file__).parent / "lib"
    lp = run([cc, "-shared", ko, oo, f"-L{ld}", f"-Wl,-rpath,{ld}", "-ltorch_cpu", "-ltorch", "-lc10", "-o", str(so)])
    assert lp.returncode == 0, lp.stderr
    torch.ops.load_library(str(so))
    lib: Any = ctypes.CDLL(str(so))
    lib.selected_kv_sim_peak_queue.restype = lib.selected_kv_sim_trap_count.restype = ctypes.c_size_t
    lib.selected_kv_sim_set_mapper.argtypes, lib.selected_kv_sim_set_mapper.restype = [ctypes.c_void_p], None
    orig_reset = lib.selected_kv_sim_reset
    lib.selected_kv_sim_reset = lambda: (lib.selected_kv_sim_set_mapper(None), orig_reset())[1]
    return torch.ops._C_ascend_host_sim, lib

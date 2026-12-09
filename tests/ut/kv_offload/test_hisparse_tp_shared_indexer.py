# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for HiSparse cross-TP shared indexer offloading."""

from __future__ import annotations

import contextlib
import mmap
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
import torch
import vllm.distributed.kv_transfer.kv_connector.v1.offloading.config as ocfg_mod
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core import single_type_kv_cache_manager as stm
from vllm.v1.kv_offload import config as oc
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.cpu import spec as cpu_spec
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

from vllm_ascend.core import kv_cache_interface as akvi
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, register_all_kvcache_specs
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native import npu as npu_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native import offloading_connector as oc_mod
from vllm_ascend.utils import vllm_version_is

ALIGN = npu_mod.NPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT
_EX32 = {"cpu_bytes_to_use": 32 * ALIGN}
_PB: dict[str, Any] = dict(pp_size=1, pcp_size=1, dcp_size=1, data_parallel_index=0, data_parallel_size=1)
_PB.update(is_parallelism_agnostic=True, data_parallel_rank_local=None)
_VP: dict[str, Any] = dict(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1)
_VP.update(data_parallel_index=0, data_parallel_size=1, data_parallel_rank_local=0, distributed_executor_backend="mp")
_OC_G = (oc.OffloadingGroupConfig(16, ("l0.idx",), 1),)
_OC_MC = (oc.OffloadingModelConfig("ds", "bfloat16"), oc.OffloadingCacheConfig(16, 1))
_V_CC = NS(block_size=16, cache_dtype="auto", kv_cache_layout="LBHNC", enable_prefix_caching=True)
_V_CC.prefix_cache_retention_interval, _V_CC.prefix_match_unit = 0, None


@pytest.fixture(autouse=True)
def _registered_kv_cache_specs() -> None:
    register_all_kvcache_specs(None)
    akvi.register_ascend_kv_cache_specs()


def _idx(c8: bool = False, max_tp: int | None = 1) -> akvi.AscendSFAIndexerCacheSpec:
    kw: dict[str, Any] = dict(scale_dim=1, scale_dtype=torch.float16, cache_sparse_li_c8=True) if c8 else {}
    kw.update(num_kv_heads=1, head_size=128, dtype=torch.int8 if c8 else torch.bfloat16, dcp_sharded=True)
    return akvi.AscendSFAIndexerCacheSpec(128 if c8 else 16, max_tp_shards=max_tp, **kw)


def _cfg(c8: bool = False, max_tp: int | None = 1, nb: int = 8, hb: int | None = 8, ls: Any = ("l0.idx",)) -> Any:
    mla = akvi.AscendMLAAttentionSpec(block_size=128 if c8 else 16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    v034, d, i = vllm_version_is("0.34.0"), kvi.KVCacheGroupRole.DEFAULT, kvi.KVCacheGroupRole.HISPARSE_INDEXER
    res_cls: Any = kvi.HiSparseResidentSpec if v034 else kvi.HiSparsePageSpec
    res = res_cls(block_size=mla.block_size, page_size=mla.page_size_bytes)
    rows: list[tuple[tuple[str, ...], Any, bool, bool, Any, Any]] = [
        (("l0.attn",), mla, False, True, d, stm.FullAttentionManager),
        (ls, _idx(c8, max_tp), True, False, i, stm.FullAttentionManager),
        (("hs.res",), res, False, False, d, stm.HiSparseResidentManager),
    ]
    kg: Any = kvi.KVCacheGroup if not v034 else None
    gs: list[Any] = (
        [KVCacheGroupSpec(list(n), s, host_resident=h, role=r) for n, s, _, h, r, _ in rows]
        if v034
        else [kg(dict.fromkeys(n, s), m.config(), s.block_size, dcp, h, role=r) for n, s, dcp, h, r, m in rows]
    )
    return kvi.KVCacheConfig(nb, [], gs, hisparse_host_num_blocks=hb, kv_tp_replicas=1)


def _ocfg(ex: dict[str, Any], r: int = 0, ws: int = 1, tp: int = 1, lws: int | None = None, rep: bool = False) -> Any:
    pkw = dict(_PB, rank=r, world_size=ws, tp_size=tp)
    if not vllm_version_is("0.34.0"):
        pkw["local_world_size"] = ws if lws is None else lws
    p = oc.OffloadingParallelConfig(**pkw)
    return oc.OffloadingConfig(_OC_G, ALIGN, False, ex, "e-t91", *_OC_MC, p, replicated_layout=rep)


def _vcfg(*, tp: int = 4, **kw: Any) -> NS:
    use_mla, ws, nn = kw.pop("use_mla", True), kw.pop("ws", tp), kw.pop("nnodes", 1)
    par = dict(_VP, rank=0, world_size=ws, tensor_parallel_size=tp, local_world_size=ws // max(1, nn))
    par.update(nnodes_within_dp=nn, **kw)
    kvt = NS(engine_id="e", kv_connector="OffloadingConnector", kv_connector_extra_config=_EX32)
    mc = NS(use_mla=use_mla, model="ds", dtype=torch.bfloat16, max_model_len=4096, get_total_num_kv_heads=lambda: 1)
    vm = dict(kv_events_config=None, speculative_config=None, use_v2_model_runner=False, num_hash_lookahead_tokens=0)
    top = dict(kv_transfer_config=kvt, parallel_config=NS(**par), model_config=mc, cache_config=_V_CC)
    return NS(**top, **vm, compilation_config=NS(static_forward_context={}))


def test_prepare_hisparse_config_and_parallel_boundaries() -> None:
    fn, v034, v8 = oc_mod.prepare_hisparse_offloading_kv_cache_config, vllm_version_is("0.34.0"), _vcfg(tp=8)
    for tp, c8 in ((1, False), (4, False), (4, True)):
        cfg = _cfg(c8=c8, ls=("l0.idx", "l1.idx"))
        prep = fn(_vcfg(tp=tp), cfg)
        assert prep.kv_tp_replicas == tp and cfg.kv_tp_replicas == 1 and ((prep is not cfg) if tp > 1 else prep is cfg)

    assert fn(_vcfg(tp=4, decode_context_parallel_size=2), _cfg()).kv_tp_replicas == 1
    assert fn(v8, _cfg(max_tp=2)).kv_tp_replicas == 4 and fn(v8, _cfg(max_tp=None)).kv_tp_replicas == 1
    assert fn(v8, (non_hs := _cfg(hb=None))) is non_hs and fn(v8, (z := _cfg(nb=0))) is z

    neg: dict[str, Any] = dict(decode_context_parallel_size=2, pipeline_parallel_size=2, nnodes=4, ws=8, use_mla=False)
    neg.update(prefill_context_parallel_size=2, distributed_executor_backend="ray", max_tp=2)
    base: list[tuple[dict[str, Any], bool]] = [({}, True), ({"nnodes": 2}, not v034), ({"tp": 1, "ws": 1}, False)]
    for ov, exp in [*base, *[({k: v}, False) for k, v in neg.items()]]:
        vc, raw = _vcfg(**{k: v for k, v in ov.items() if k != "max_tp"}), _cfg(max_tp=ov.get("max_tp", 1))
        if v034 and exp:
            assert ocfg_mod.build_offloading_config(vc, raw).replicated_layout is False
        built = ocfg_mod.build_offloading_config(vc, fn(vc, raw) if v034 else raw)
        assert built.replicated_layout is exp and npu_mod.NPUOffloadingSpec(built)._uses_shared_region() is exp


@pytest.mark.parametrize("cls", [npu_mod.NPUOffloadingSpec, npu_mod.NPUTieringOffloadingSpec])
def test_single_copy_dedup_shared_region_and_fallback(monkeypatch: pytest.MonkeyPatch, cls: type[Any]) -> None:
    rep, per = cls(_ocfg(_EX32, ws=4, tp=4, rep=True)), cls(_ocfg(_EX32, ws=4, tp=4, rep=False))
    assert rep.num_chunks == 32 and per.num_chunks == 8 and rep._uses_shared_region()
    assert rep.replicated_layout and not per.replicated_layout
    if cls is not npu_mod.NPUOffloadingSpec:
        return

    calls: list[Any] = []
    worker_kw: dict[str, Any] = {}

    def _rec(kind: str, **kw: Any) -> Any:
        if kind == "r":
            calls.append((kw, NS(**kw)))
            return calls[-1][1]
        worker_kw.update(kw)
        return "worker"

    monkeypatch.setattr(npu_mod, "SharedOffloadRegion", lambda **kw: _rec("r", **kw))
    monkeypatch.setattr(npu_mod, "NPUOffloadingWorker", lambda **kw: _rec("w", **kw))
    assert npu_mod._parse_pin_shared_mmap({"pin_shared_mmap": "true"})
    assert not npu_mod._parse_pin_shared_mmap({"pin_shared_mmap": "no"})
    spec, kv = cls(_ocfg({"cpu_bytes_to_use": 4 * ALIGN, "pin_shared_mmap": "true"}, 3, 4, 4, rep=True)), object()
    assert spec.create_worker(kv) == "worker"
    reg_kw, reg_obj = calls.pop()
    exp_reg = dict(engine_id="e-t91", num_chunks=4, rank=0, kv_bytes_per_chunk=ALIGN, cpu_page_size=ALIGN)
    exp_reg.update(barrier=cpu_spec._all_workers_barrier, num_segments=cpu_spec.REGION_SEGMENTS, populate_shard=(3, 4))
    assert reg_kw == exp_reg and reg_kw["barrier"] is cpu_spec._all_workers_barrier
    exp_worker = dict(kv_caches=kv, blocks_per_chunk=spec.blocks_per_chunk, num_cpu_blocks=4, mmap_region=reg_obj)
    assert worker_kw == {**exp_worker, "pin_shared_mmap": True, "worker_slot_only": False}
    worker_kw.clear()
    cls(_ocfg({"cpu_bytes_to_use": 8 * ALIGN}, 6, 8, 8, 4, True)).create_worker(object())
    assert calls.pop()[0]["populate_shard"] == ((6, 8) if vllm_version_is("0.34.0") else (2, 4))
    worker_kw.clear()
    cls(_ocfg({"cpu_bytes_to_use": 128}, 1, 4, 4, rep=True)).create_worker(object())
    assert not calls and "mmap_region" not in worker_kw

    cleaned: list[bool] = []
    monkeypatch.setattr(npu_mod, "SharedOffloadRegion", lambda **kw: NS(cleanup=lambda: cleaned.append(True)))
    monkeypatch.setattr(npu_mod, "NPUOffloadingWorker", lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        cls(_ocfg({"cpu_bytes_to_use": 4 * ALIGN}, 0, 4, 4, rep=True)).create_worker(object())
    assert cleaned == [True]


def test_cross_tp_single_writer_and_shared_mmap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(OffloadingSpecFactory._registry, "CPUOffloadingSpec", lambda: npu_mod.NPUOffloadingSpec)
    pb = _idx().page_size_bytes
    kc = _cfg(ls=tuple(f"l{i}.idx" for i in range(max(1, (ALIGN + pb - 1) // pb))))
    conn_cls, worker_cls = oc_mod.AscendOffloadingConnector, oc_mod.AscendOffloadingConnectorWorker
    sched = conn_cls(_vcfg(rank=0, tp=4), KVConnectorRole.SCHEDULER, kc)
    conns = [conn_cls(_vcfg(rank=r, tp=4), KVConnectorRole.WORKER, kc) for r in range(4)]
    ws, sc = [c.connector_worker for c in conns], sched.connector_scheduler
    assert kc.kv_tp_replicas == 1 and sched._kv_cache_config is kc and sc is not None
    assert sc.config.num_workers == 4 and sc.manager._num_chunks == 32  # type: ignore[attr-defined]
    assert all(isinstance(w, worker_cls) for w in ws) and all(c._kv_cache_config is kc for c in conns)
    specs = [w.spec for w in ws]  # type: ignore[union-attr]
    assert all(isinstance(s, npu_mod.NPUOffloadingSpec) and s.replicated_layout and s.num_chunks == 32 for s in specs)
    assert [w._is_store_writer for w in ws] == [True, False, False, False]  # type: ignore[union-attr]

    fb = conn_cls(_vcfg(rank=1, tp=4, decode_context_parallel_size=2), KVConnectorRole.WORKER, kc).connector_worker
    assert isinstance(fb, worker_cls) and isinstance(fb.spec, npu_mod.NPUOffloadingSpec)
    assert fb.spec.replicated_layout is False and fb.spec.num_chunks == 8 and fb._is_store_writer is True
    cb, path = specs[0].kv_bytes_per_chunk, tmp_path / "shared.mmap"
    path.write_bytes(b"\x00" * (cb * 2))
    with contextlib.ExitStack() as stk:
        mms = [stk.enter_context(mmap.mmap(stk.enter_context(open(path, "r+b")).fileno(), cb * 2)) for _ in range(4)]
        views = [torch.frombuffer(memoryview(mm), dtype=torch.int8).view(2, cb) for mm in mms]
        payload = torch.arange(cb, dtype=torch.int64).to(torch.int8)
        views[0][1].copy_(payload)
        assert all(torch.equal(views[r][1], payload) for r in range(1, 4))
        views.clear()


@pytest.mark.parametrize("c8", [False, True])
def test_ascend_worker_registers_hisparse_indexer_caches(monkeypatch: pytest.MonkeyPatch, c8: bool) -> None:
    layer, stride, idx = "l0.idx", (1 if c8 else 4), _idx(c8=c8)
    w = oc_mod.AscendOffloadingConnectorWorker.__new__(oc_mod.AscendOffloadingConnectorWorker)
    w.kv_cache_config = _cfg(c8=c8, nb=3, ls=(layer,))
    w.vllm_config = NS(compilation_config=NS(static_forward_context={layer: NS(hisparse_block_stride=stride)}))
    cap: list[CanonicalKVCaches] = []
    w._init_worker = cap.append  # type: ignore[method-assign]
    monkeypatch.setattr(oc_mod, "derive_canonical_mappings", lambda *a: {})
    if c8:
        k, s = torch.empty((3, 128, 1, 128), dtype=torch.int8), torch.empty((3, 128, 1, 1), dtype=torch.float16)
        w.register_kv_caches({layer: (k, s)})
        assert [t.tensor.data_ptr() for t in cap[0].tensors] == [k.data_ptr(), s.data_ptr()]
    else:
        w.register_kv_caches({layer: (torch.empty((3 * stride, 16, 1, 128), dtype=torch.bfloat16),)})
        assert [t.tensor.shape for t in cap[0].tensors] == [(3, idx.page_size_bytes)]
    assert sum(ref.page_size_bytes for ref in cap[0].group_data_refs[0]) == idx.unpadded_page_size_bytes

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for HiSparse cross-TP shared indexer offloading."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace as NS
from typing import Any
from uuid import uuid4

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
from vllm_ascend.core.kv_cache_compat import register_all_kvcache_specs
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native import cpu_npu as cpu_npu_mod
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
    d, i = kvi.KVCacheGroupRole.DEFAULT, kvi.KVCacheGroupRole.HISPARSE_INDEXER
    res = kvi.HiSparsePageSpec(block_size=mla.block_size, page_size=mla.page_size_bytes)
    res_mgr: Any = stm.HiSparseResidentManager if vllm_version_is("0.35.0") else stm.HiSparseDeviceManager
    rows: list[tuple[tuple[str, ...], Any, bool, bool, Any, Any]] = [
        (("l0.attn",), mla, False, True, d, stm.FullAttentionManager),
        (ls, _idx(c8, max_tp), True, False, i, stm.FullAttentionManager),
        (("hs.res",), res, False, False, d, res_mgr),
    ]
    gs: list[Any] = [
        kvi.KVCacheGroup(dict.fromkeys(n, s), m.config(), s.block_size, dcp, h, role=r) for n, s, dcp, h, r, m in rows
    ]
    extra_kw: dict[str, Any] = {}
    if not vllm_version_is("0.35.0"):
        stage_layers = frozenset(layer for group in gs for layer in group.layer_names)
        stage_bytes = sum(group.page_size_bytes for group in gs)
        extra_kw = dict(
            global_kv_cache_groups=tuple(gs),
            pipeline_stages=(kvi.KVCacheStage(bytes_per_block=stage_bytes, layers=stage_layers),),
        )
    return kvi.KVCacheConfig(nb, [], gs, hisparse_host_num_blocks=hb, kv_tp_replicas=1, **extra_kw)


def _ocfg(ex: dict[str, Any], r: int = 0, ws: int = 1, tp: int = 1, lws: int | None = None, rep: bool = False) -> Any:
    pkw = dict(_PB, rank=r, world_size=ws, tp_size=tp, local_world_size=ws if lws is None else lws)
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
    return NS(
        **top,
        **vm,
        attention_config=NS(hisparse_config=None),
        compilation_config=NS(static_forward_context={}),
    )


def test_hisparse_replicated_layout_parallel_boundaries() -> None:
    neg: dict[str, Any] = dict(decode_context_parallel_size=2, pipeline_parallel_size=2, nnodes=4, ws=8, use_mla=False)
    neg.update(prefill_context_parallel_size=2, distributed_executor_backend="ray", max_tp=2)
    base: list[tuple[dict[str, Any], bool]] = [({}, True), ({"nnodes": 2}, True), ({"tp": 1, "ws": 1}, False)]
    for ov, exp in [*base, *[({k: v}, False) for k, v in neg.items()]]:
        vc, raw = _vcfg(**{k: v for k, v in ov.items() if k != "max_tp"}), _cfg(max_tp=ov.get("max_tp", 1))
        built = ocfg_mod.build_offloading_config(vc, raw)
        assert built.replicated_layout is exp and npu_mod.NPUOffloadingSpec(built)._uses_shared_region() is exp


@pytest.mark.parametrize("cls", [npu_mod.NPUOffloadingSpec, npu_mod.NPUTieringOffloadingSpec])
def test_single_copy_dedup_shared_region_and_fallback(monkeypatch: pytest.MonkeyPatch, cls: type[Any]) -> None:
    rep, per = cls(_ocfg(_EX32, ws=4, tp=4, rep=True)), cls(_ocfg(_EX32, ws=4, tp=4, rep=False))
    assert rep.num_chunks == 32 and per.num_chunks == 8 and rep._uses_shared_region()
    assert rep.replicated_layout and not per.replicated_layout
    if not vllm_version_is("0.35.0"):
        assert "pin_shared_mmap" in cls.extra_config_keys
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
    assert calls.pop()[0]["populate_shard"] == (2, 4)
    worker_kw.clear()
    cls(_ocfg({"cpu_bytes_to_use": 128}, 1, 4, 4, rep=True)).create_worker(object())
    assert not calls and "mmap_region" not in worker_kw


@pytest.mark.parametrize("pin_shared_mmap", [False, True])
def test_replicated_create_worker_preserves_worker_rollback_ownership(
    monkeypatch: pytest.MonkeyPatch,
    pin_shared_mmap: bool,
) -> None:
    cleaned: list[bool] = []
    region = NS(
        base_tensor=torch.empty(8, dtype=torch.int8),
        create_next_worker_view=lambda size: torch.empty((4, size), dtype=torch.int8),
        cleanup=lambda: cleaned.append(True),
    )
    monkeypatch.setattr(npu_mod, "SharedOffloadRegion", lambda **kw: region)
    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(cpu_npu_mod, "register_pinned_host_memory", lambda: None)
    monkeypatch.setattr(
        cpu_npu_mod,
        "SingleDirectionNPUOffloadingHandler",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("handler boom")),
    )
    fail_unpin = True

    def _unregister(_tensor: torch.Tensor) -> None:
        if fail_unpin:
            raise RuntimeError("unpin boom")

    if pin_shared_mmap:
        ops = NS(
            supports_eccpu_offload=lambda: True,
            register_pinned_host_mmap=lambda _t: None,
            unregister_pinned_host_mmap=_unregister,
        )
        monkeypatch.setattr(torch.ops, "_C_ascend", ops, raising=False)
        monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)

    kv: Any = NS(
        tensors=[NS(tensor=torch.empty((4, 4), dtype=torch.int8), page_size_bytes=4)],
        group_data_refs=[],
    )
    extra: dict[str, Any] = {"cpu_bytes_to_use": 4 * ALIGN, "pin_shared_mmap": pin_shared_mmap}
    spec = npu_mod.NPUOffloadingSpec(_ocfg(extra, 0, 4, 4, rep=True))
    expected = "unpin boom" if pin_shared_mmap else "handler boom"
    try:
        with pytest.raises(RuntimeError, match=expected):
            spec.create_worker(kv)
        assert cleaned == ([] if pin_shared_mmap else [True])
    finally:
        fail_unpin = False
        for owner in list(cpu_npu_mod._PINNED_MMAP_REGISTRATIONS):
            if owner.mmap_region is region:
                owner.unregister()


def test_cross_tp_single_writer_and_shared_mmap(monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_replicated_shared_offload_region_real_views(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real SharedOffloadRegion + NPUOffloadingSpec.create_worker views across TP ranks."""

    class _FakeHandler:
        def __init__(self, **kw: Any) -> None:
            self.cpu_tensors: list[torch.Tensor] = kw["cpu_tensors"]

        def shutdown(self) -> None:
            self.cpu_tensors.clear()

    engine_id = f"hisparse-tp-{uuid4().hex}"
    isolated_engine_id = f"hisparse-iso-{uuid4().hex}"
    gate = Barrier(4, timeout=15)
    monkeypatch.setattr(cpu_spec, "_all_workers_barrier", gate.wait)
    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(cpu_npu_mod, "register_pinned_host_memory", lambda: None)
    monkeypatch.setattr(cpu_npu_mod, "SingleDirectionNPUOffloadingHandler", _FakeHandler)

    def _make_kv() -> Any:
        return NS(
            tensors=[
                NS(tensor=torch.empty((4, 2048), dtype=torch.int8), page_size_bytes=2048),
                NS(tensor=torch.empty((4, 256), dtype=torch.int8), page_size_bytes=256),
            ],
            group_data_refs=[],
        )

    def _make_spec(eid: str, rank: int, ws_cnt: int) -> npu_mod.NPUOffloadingSpec:
        pkw = dict(_PB, rank=rank, world_size=ws_cnt, tp_size=ws_cnt, local_world_size=ws_cnt)
        par = oc.OffloadingParallelConfig(**pkw)
        cfg = oc.OffloadingConfig(
            _OC_G, ALIGN, False, {"cpu_bytes_to_use": 4 * ALIGN}, eid, *_OC_MC, par, replicated_layout=True
        )
        return npu_mod.NPUOffloadingSpec(cfg)

    def _build_worker(rank: int) -> cpu_npu_mod.NPUOffloadingWorker:
        return _make_spec(engine_id, rank, 4).create_worker(_make_kv())

    workers: list[cpu_npu_mod.NPUOffloadingWorker] = []
    isolated_worker: cpu_npu_mod.NPUOffloadingWorker | None = None
    segment_paths: list[str] = []
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_build_worker, r) for r in range(4)]
            workers = [f.result(timeout=20) for f in futs]
        region0 = workers[0]._mmap_region
        assert region0 is not None
        segment_paths = [entry[0] for entry in getattr(region0, "_segments", [(region0.mmap_path, 0, 0)])]

        writer_views = workers[0]._store_handler.cpu_tensors  # type: ignore[attr-defined]
        assert [tuple(t.shape) for t in writer_views] == [(4, 2048), (4, 256)]
        for chunk_idx, seed in ((0, 17), (2, 91)):
            data_payload = ((torch.arange(2048, dtype=torch.int64) + seed) % 127).to(torch.int8)
            scale_payload = ((torch.arange(256, dtype=torch.int64) + seed + 3) % 127).to(torch.int8)
            writer_views[0][chunk_idx].copy_(data_payload)
            writer_views[1][chunk_idx].copy_(scale_payload)
            for peer_rank in range(1, 4):
                peer_views = workers[peer_rank]._load_handler.cpu_tensors  # type: ignore[attr-defined]
                assert torch.equal(peer_views[0][chunk_idx], data_payload)
                assert torch.equal(peer_views[1][chunk_idx], scale_payload)

        # Mutation check: a worker backed by a separate mmap file must not observe rank 0's writes.
        monkeypatch.setattr(cpu_spec, "_all_workers_barrier", lambda: None)
        isolated_worker = _make_spec(isolated_engine_id, 0, 1).create_worker(_make_kv())
        iso_views = isolated_worker._load_handler.cpu_tensors  # type: ignore[attr-defined]
        assert not torch.equal(iso_views[0][0], writer_views[0][0])
        assert not torch.equal(iso_views[1][2], writer_views[1][2])
    finally:
        for w in workers:
            w.shutdown()
        if isolated_worker is not None:
            isolated_worker.shutdown()
    assert segment_paths and all(not Path(p).exists() for p in segment_paths)


@pytest.mark.parametrize("replicated", [False, True])
def test_tiering_create_worker_rejects_multi_node_with_secondary_tiers(
    monkeypatch: pytest.MonkeyPatch,
    replicated: bool,
) -> None:
    reject_calls: list[bool] = []
    region_calls: list[dict[str, Any]] = []
    barrier_calls: list[bool] = []

    def _reject_multi_node() -> None:
        reject_calls.append(True)
        raise ValueError("Secondary tiers require all workers on one node")

    def _record_region(**kw: Any) -> NS:
        region_calls.append(kw)
        return NS(**kw)

    monkeypatch.setattr(npu_mod.tiering_spec, "_reject_workers_across_nodes", _reject_multi_node)
    monkeypatch.setattr(npu_mod, "SharedOffloadRegion", _record_region)
    monkeypatch.setattr(npu_mod, "NPUOffloadingWorker", lambda **kw: NS(**kw))
    monkeypatch.setattr(cpu_spec, "_all_workers_barrier", lambda: barrier_calls.append(True))

    extra_with_sec: dict[str, Any] = {"cpu_bytes_to_use": 8 * ALIGN, "secondary_tiers": [{"type": "fs"}]}
    spec_multi = npu_mod.NPUTieringOffloadingSpec(_ocfg(extra_with_sec, r=4, ws=8, tp=8, lws=4, rep=replicated))
    with pytest.raises(ValueError, match="one node"):
        spec_multi.create_worker(object())
    assert reject_calls == [True] and region_calls == [] and barrier_calls == []

    # Without secondary tiers, host-local replication proceeds without cross-node rejection.
    reject_calls.clear()
    spec_no_sec = npu_mod.NPUTieringOffloadingSpec(
        _ocfg({"cpu_bytes_to_use": 8 * ALIGN}, r=6, ws=8, tp=8, lws=4, rep=replicated)
    )
    spec_no_sec.create_worker(object())
    assert reject_calls == [] and len(region_calls) == 1 and barrier_calls == [True]

    # Single-worker tiering skips the multi-worker node check even with secondary tiers.
    region_calls.clear()
    barrier_calls.clear()
    spec_ws1 = npu_mod.NPUTieringOffloadingSpec(_ocfg(extra_with_sec, r=0, ws=1, tp=1, lws=1, rep=False))
    spec_ws1.create_worker(object())
    assert reject_calls == [] and len(region_calls) == 1 and barrier_calls == [True]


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

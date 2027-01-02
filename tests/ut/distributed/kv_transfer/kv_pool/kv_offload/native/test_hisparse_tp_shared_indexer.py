# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for HiSparse cross-TP shared indexer offloading."""

from __future__ import annotations

import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock, local
from types import MappingProxyType
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import config as ocfg_mod
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core import single_type_kv_cache_manager as stm
from vllm.v1.kv_offload import config, factory
from vllm.v1.kv_offload.cpu import shared_offload_region as region_mod
from vllm.v1.kv_offload.cpu import spec as cpu_spec

from vllm_ascend.core import kv_cache_compat, kv_cache_interface
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native import cpu_npu, npu, offloading_connector
from vllm_ascend.utils import vllm_version_is

ALIGN = npu.NPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT
EX32: Mapping[str, Any] = MappingProxyType({"cpu_bytes_to_use": 32 * ALIGN})
PARALLEL_BOUNDARIES: tuple[tuple[tuple[tuple[str, Any], ...], bool], ...] = (
    ((), True),
    ((("nnodes", 2),), True),
    ((("tp", 1), ("ws", 1)), False),
    ((("decode_context_parallel_size", 2),), False),
    ((("pipeline_parallel_size", 2),), False),
    ((("nnodes", 4),), False),
    ((("ws", 8),), False),
    ((("use_mla", False),), False),
    ((("prefill_context_parallel_size", 2),), False),
    ((("distributed_executor_backend", "ray"),), False),
    ((("max_tp", 2),), False),
)


class _ThreadTPGroup:
    """In-process TP broadcast double for concurrent worker threads."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = Lock()
        self._bcast_val: Any = None
        self._bcast_in = Barrier(world_size, timeout=15)
        self._bcast_out = Barrier(world_size, timeout=15)
        self._ctx = local()

    def set_rank(self, rank: int) -> None:
        self._ctx.rank = rank

    def broadcast_object(self, obj: Any = None, src: int = 0) -> Any:
        if self._ctx.rank == src:
            with self._lock:
                self._bcast_val = obj
        self._bcast_in.wait()
        val = self._bcast_val
        self._bcast_out.wait()
        return val


@pytest.fixture(autouse=True)
def _registered_kv_cache_specs() -> None:
    kv_cache_compat.register_all_kvcache_specs(None)


def _cfg(max_tp: int | None = 1) -> Any:
    mla = kv_cache_interface.AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    ikw: dict[str, Any] = dict(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, dcp_sharded=True)
    idx = kv_cache_interface.AscendSFAIndexerCacheSpec(**ikw, max_tp_shards=max_tp)
    rm: Any = stm.HiSparseDeviceManager
    d, hi, fm = kvi.KVCacheGroupRole.DEFAULT, kvi.KVCacheGroupRole.HISPARSE_INDEXER, stm.FullAttentionManager.config()
    res = kvi.HiSparsePageSpec(block_size=16, page_size=mla.page_size_bytes)
    gs = [
        kvi.KVCacheGroup({"l0.attn": mla}, fm, 16, False, True, role=d),
        kvi.KVCacheGroup({"l0.idx": idx}, fm, 16, True, False, role=hi),
        kvi.KVCacheGroup({"hs.res": res}, rm.config(), 16, False, False, role=d),
    ]
    st = kvi.KVCacheStage(sum(g.page_size_bytes for g in gs), frozenset(x for g in gs for x in g.layer_names))
    return kvi.KVCacheConfig(
        8, [], gs, hisparse_host_num_blocks=8, kv_tp_replicas=1, global_kv_cache_groups=tuple(gs), pipeline_stages=(st,)
    )


def _ocfg(ex: Any = None, r: int = 0, ws: int = 4, lws: int | None = None, **kw: Any) -> Any:
    dp_idx, dp_size = kw.pop("dp_idx", 0), kw.pop("dp_size", 1)
    pb: dict[str, Any] = dict(pp_size=1, pcp_size=1, dcp_size=1, data_parallel_index=dp_idx, data_parallel_size=dp_size)
    pb.update(is_parallelism_agnostic=True, data_parallel_rank_local=None, rank=r, world_size=ws, tp_size=ws)
    p = config.OffloadingParallelConfig(**pb, local_world_size=ws if lws is None else lws)
    ckw: dict[str, Any] = dict(
        replicated_layout=kw.pop("rep", False),
        canonical_layout=kw.pop("canonical", False),
        canonical_kv_replicas=kw.pop("canonical_kv_replicas", 1),
    )
    g = (config.OffloadingGroupConfig(16, ("l0.idx",), 1),)
    mc = (config.OffloadingModelConfig("ds", "bfloat16"), config.OffloadingCacheConfig(16, 1))
    extra = dict(EX32) if ex is None else ex
    return config.OffloadingConfig(g, ALIGN, False, extra, kw.pop("eid", "e-t91"), *mc, p, **ckw)


def _vcfg(*, tp: int = 4, eid: str | None = "e", kvt: Any = None, **kw: Any) -> NS:
    use_mla, ws, nn = kw.pop("use_mla", True), kw.pop("ws", tp), kw.pop("nnodes", 1)
    p: dict[str, Any] = dict(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1)
    p.update(data_parallel_index=0, data_parallel_size=1, data_parallel_rank_local=0, distributed_executor_backend="mp")
    p.update(rank=0, world_size=ws, tensor_parallel_size=tp, local_world_size=ws // max(1, nn), nnodes_within_dp=nn)
    p.update(kw)
    cc = NS(block_size=16, cache_dtype="auto", kv_cache_layout="LBHNC", enable_prefix_caching=True)
    cc.prefix_cache_retention_interval, cc.prefix_match_unit = 0, None
    mc = NS(use_mla=use_mla, model="ds", dtype=torch.bfloat16, max_model_len=4096, get_total_num_kv_heads=lambda: 1)
    if kvt is None:
        kvt = NS(engine_id=eid, kv_connector="OffloadingConnector", kv_connector_extra_config=dict(EX32))
    vm = dict(kv_events_config=None, speculative_config=None, use_v2_model_runner=False, num_hash_lookahead_tokens=0)
    top = dict(kv_transfer_config=kvt, parallel_config=NS(**p), model_config=mc, cache_config=cc)
    return NS(**top, **vm, attention_config=NS(hisparse_config=None), compilation_config=NS(static_forward_context={}))


def _build_multi_connector_child(
    *,
    parent_eid: str,
    child_eid: str | None,
    has_child_eid: bool,
    extra: dict[str, Any],
    rank: int,
    tp: int,
    dp_idx: int = 0,
    dp_size: int = 1,
) -> Any:
    """Build child VllmConfig through MultiConnector on main (and KVTransferConfig on v0.35.0)."""
    child: dict[str, Any] = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": dict(extra),
    }
    if has_child_eid:
        child["engine_id"] = child_eid
    parent_kvt = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        engine_id=parent_eid,
        kv_connector_extra_config={"connectors": [child]},
    )
    parent_vc = _vcfg(
        tp=tp,
        rank=rank,
        data_parallel_index=dp_idx,
        data_parallel_size=dp_size,
        kvt=parent_kvt,
    )
    (_, child_vc) = MultiConnector._get_connector_classes_and_configs(parent_vc)[0]
    return child_vc


@pytest.mark.parametrize(("pairs", "exp"), PARALLEL_BOUNDARIES)
def test_hisparse_replicated_layout_parallel_boundaries(pairs: tuple[tuple[str, Any], ...], exp: bool) -> None:
    ov = dict(pairs)
    vc = _vcfg(**{k: v for k, v in ov.items() if k != "max_tp"})
    built = ocfg_mod.build_offloading_config(vc, _cfg(max_tp=ov.get("max_tp", 1)))
    assert built.replicated_layout is exp and npu.NPUOffloadingSpec(built)._uses_shared_region() is exp


@pytest.mark.parametrize("cls", [npu.NPUOffloadingSpec, npu.NPUTieringOffloadingSpec])
def test_npu_specs_contracts_dedup_and_gates(monkeypatch: pytest.MonkeyPatch, cls: type[Any]) -> None:
    assert cls.supports_canonical_layout is False
    assert "pin_shared_mmap" in cls.extra_config_keys
    c_cases = [
        (True, 1, "canonical_layout"),
        (True, 2, "canonical_layout"),
        (False, 2, "canonical_kv_replicas"),
    ]
    for canon, crep, msg in c_cases:
        with pytest.raises(ValueError, match=msg):
            cls(_ocfg(canonical=canon, canonical_kv_replicas=crep))
    rep, per = cls(_ocfg(rep=True)), cls(_ocfg(rep=False))
    assert rep.num_chunks == 32 and per.num_chunks == 8 and rep._uses_shared_region()
    assert rep.replicated_layout and not per.replicated_layout
    reg_obj, w_fn = NS(cleanup=Mock()), Mock(return_value="worker")
    reg_fn = Mock(return_value=reg_obj)
    bcast = Mock(side_effect=lambda obj, src=0: obj)
    monkeypatch.setattr(npu, "SharedOffloadRegion", reg_fn)
    monkeypatch.setattr(npu, "NPUOffloadingWorker", w_fn)
    if cls is npu.NPUTieringOffloadingSpec:
        bar, rej_fn, sec = Mock(), Mock(side_effect=ValueError("one node")), [{"type": "fs"}]
        monkeypatch.setattr(cpu_spec, "_all_workers_barrier", bar)
        monkeypatch.setattr(npu.tiering_spec, "_reject_workers_across_nodes", rej_fn)
        for (r, ws, lws, ir), emin in (((0, 4, 4, False), 4 * ALIGN), ((0, 8, 4, True), 2 * ALIGN)):
            tiny = cls(_ocfg({"cpu_bytes_to_use": 128, "secondary_tiers": sec}, r, ws, lws, rep=ir))
            for fn in (tiny.get_manager, lambda t=tiny: t.create_worker(object())):
                with pytest.raises(ValueError, match=f"at least {emin} bytes"):
                    fn()
        assert not (reg_fn.called or bar.called or rej_fn.called)
        m_cases = [(sec, 4, 8, 4, False, True), (sec, 4, 8, 4, True, True), ([], 6, 8, 4, False, False)]
        for sc, r, ws, lws, ir, rej in [*m_cases, ([], 6, 8, 4, True, False), (sec, 0, 1, 1, False, False)]:
            for m in (reg_fn, bar, rej_fn):
                m.reset_mock()
            ex = {"cpu_bytes_to_use": 8 * ALIGN, **({"secondary_tiers": sc} if sc else {})}
            spec = cls(_ocfg(ex, r, ws, lws, rep=ir))
            if rej:
                with pytest.raises(ValueError, match="one node"):
                    spec.create_worker(object())
            else:
                spec.create_worker(object())
            assert (rej_fn.call_count, reg_fn.call_count, bar.call_count) == ((1, 0, 0) if rej else (0, 1, 1))
        return
    monkeypatch.setattr(npu, "get_tp_group", lambda: NS(world_size=4, broadcast_object=bcast))
    spec, kv = cls(_ocfg({"cpu_bytes_to_use": 4 * ALIGN, "pin_shared_mmap": "true"}, 3, 4, rep=True)), object()
    assert spec.create_worker(kv) == "worker"
    bcast.assert_called_once()
    assert bcast.call_args.kwargs == {"src": 0}
    actual_eid = reg_fn.call_args.kwargs["engine_id"]
    assert actual_eid.startswith("e-t91_") and actual_eid != "e-t91"
    exp_r: dict[str, Any] = dict(engine_id=actual_eid, num_chunks=4, rank=0, kv_bytes_per_chunk=ALIGN)
    exp_r.update(cpu_page_size=ALIGN, barrier=cpu_spec._all_workers_barrier, num_segments=cpu_spec.REGION_SEGMENTS)
    exp_r["populate_shard"] = (3, 4)
    if not vllm_version_is("0.36.0"):
        exp_r["unlink_owner"] = False
    wk = w_fn.call_args.kwargs
    assert reg_fn.call_args.kwargs == exp_r and wk["pin_shared_mmap"] is True and wk["worker_slot_only"] is False
    assert wk["num_cpu_blocks"] == 4 and wk["mmap_region"] is reg_obj
    w_fn.side_effect = RuntimeError("worker boom")
    with pytest.raises(RuntimeError, match="worker boom"):
        spec.create_worker(kv)
    reg_obj.cleanup.assert_not_called()
    w_fn.side_effect = None
    cls(_ocfg({"cpu_bytes_to_use": 8 * ALIGN}, 4, 8, 4, rep=True)).create_worker(object())
    assert reg_fn.call_args.kwargs["populate_shard"] == (0, 4)
    if not vllm_version_is("0.36.0"):
        assert reg_fn.call_args.kwargs["unlink_owner"] is True
    cls(_ocfg({"cpu_bytes_to_use": 8 * ALIGN}, 6, 8, 4, rep=True)).create_worker(object())
    assert reg_fn.call_args.kwargs["populate_shard"] == (2, 4)
    if not vllm_version_is("0.36.0"):
        assert reg_fn.call_args.kwargs["unlink_owner"] is False
    reg_fn.reset_mock()
    cls(_ocfg({"cpu_bytes_to_use": 128}, 1, 4, rep=True)).create_worker(object())
    assert not reg_fn.called and "mmap_region" not in w_fn.call_args.kwargs


@pytest.mark.parametrize(
    "mode",
    ["child_null_eid", "child_fixed_eid_colocated_dp", "child_fixed_eid_non_moe_dp"],
)
def test_multi_connector_shared_region_tp_consistency_and_dp_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
) -> None:
    """Verify MultiConnector child engine_id overrides remain TP-consistent and DP-isolated."""
    if not Path(region_mod.SHM_PATH).is_dir():
        monkeypatch.setattr(region_mod, "SHM_PATH", str(tmp_path))
    monkeypatch.setitem(factory.OffloadingSpecFactory._registry, "CPUOffloadingSpec", lambda: npu.NPUOffloadingSpec)
    monkeypatch.setattr(cpu_npu, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(cpu_npu, "register_pinned_host_memory", lambda: None)
    monkeypatch.setattr(
        cpu_npu,
        "SingleDirectionNPUOffloadingHandler",
        lambda **kw: NS(cpu_tensors=kw["cpu_tensors"], shutdown=kw["cpu_tensors"].clear),
    )

    kc = _cfg()
    extra = {"cpu_bytes_to_use": 4 * ALIGN}
    conn, role_w = offloading_connector.AscendOffloadingConnector, KVConnectorRole.WORKER

    if mode == "child_null_eid":
        dp_groups = [0]
        child_vcs = [
            _build_multi_connector_child(
                parent_eid=f"parent-{uuid4().hex}",
                child_eid=None,
                has_child_eid=True,
                extra=extra,
                rank=r,
                tp=2,
            )
            for r in range(2)
        ]
        # Verify the reproducer: explicit child engine_id=None produces distinct per-worker UUIDs.
        assert child_vcs[0].kv_transfer_config.engine_id != child_vcs[1].kv_transfer_config.engine_id
        cws = [conn(vc, role_w, kc).connector_worker for vc in child_vcs]
        cw_dcp = conn(_vcfg(rank=1, tp=2, decode_context_parallel_size=2), role_w, kc).connector_worker
        assert [w._is_store_writer for w in cws] == [True, False] and cw_dcp is not None and cw_dcp._is_store_writer
    else:
        dp_groups = [0, 1]
        # Cover both MoE DP (dp_size=2) and independent non-MoE DP where upstream resets data_parallel_size=1.
        dp_size = 2 if mode == "child_fixed_eid_colocated_dp" else 1
        fixed_eid = f"shared-fixed-{uuid4().hex[:8]}"
        child_vcs = [
            _build_multi_connector_child(
                parent_eid=f"parent-{uuid4().hex[:8]}_dp{dp_idx}",
                child_eid=fixed_eid,
                has_child_eid=True,
                extra=extra,
                rank=r,
                tp=2,
                dp_idx=dp_idx,
                dp_size=dp_size,
            )
            for dp_idx in dp_groups
            for r in range(2)
        ]
        # Verify the reproducer: fixed child engine_id overwrites parent's _dp{rank} suffix.
        assert {vc.kv_transfer_config.engine_id for vc in child_vcs} == {fixed_eid}

    tp_groups = {dp_idx: _ThreadTPGroup(2) for dp_idx in dp_groups}
    barriers = {dp_idx: Barrier(2, timeout=15) for dp_idx in dp_groups}
    thread_state = local()
    recorded_inodes: dict[tuple[int, int], tuple[str, int]] = {}
    inode_lock = Lock()

    def _thread_tp_group() -> _ThreadTPGroup:
        return tp_groups[thread_state.dp_idx]

    def _thread_barrier() -> None:
        barriers[thread_state.dp_idx].wait()

    real_region = npu.SharedOffloadRegion

    def _tracked_region(**kwargs: Any) -> Any:
        dp_idx, rank = thread_state.dp_idx, thread_state.rank
        orig_barrier = kwargs["barrier"]

        def _capture_and_wait() -> None:
            if (dp_idx, rank) not in recorded_inodes:
                path = os.path.join(region_mod.SHM_PATH, f"vllm_offload_{kwargs['engine_id']}.mmap")
                stat_ino = os.stat(path).st_ino
                with inode_lock:
                    recorded_inodes[(dp_idx, rank)] = (path, stat_ino)
            orig_barrier()

        kwargs["barrier"] = _capture_and_wait
        return real_region(**kwargs)

    monkeypatch.setattr(npu, "get_tp_group", _thread_tp_group)
    monkeypatch.setattr(cpu_spec, "_all_workers_barrier", _thread_barrier)
    monkeypatch.setattr(npu, "SharedOffloadRegion", _tracked_region)

    workers: list[cpu_npu.NPUOffloadingWorker] = []

    def _mk(vc: Any) -> cpu_npu.NPUOffloadingWorker:
        dp_idx = vc.parallel_config.data_parallel_index
        rank = vc.parallel_config.rank
        thread_state.dp_idx = dp_idx
        thread_state.rank = rank
        tp_groups[dp_idx].set_rank(rank)
        built = ocfg_mod.build_offloading_config(vc, kc)
        assert built.replicated_layout is True
        ts = [NS(tensor=torch.empty((4, s), dtype=torch.int8), page_size_bytes=s) for s in (2048, 256)]
        spec = npu.NPUOffloadingSpec(built)
        return spec.create_worker(NS(tensors=ts, group_data_refs=[]))  # type: ignore[arg-type]

    try:
        with ThreadPoolExecutor(max_workers=len(child_vcs)) as pool:
            futs = [pool.submit(_mk, vc) for vc in child_vcs]
            workers = [f.result(timeout=20) for f in futs]

        da = ((torch.arange(2048) + 17) % 127).to(torch.int8)
        sa = ((torch.arange(256) + 23) % 127).to(torch.int8)
        # TP ranks within DP0 must map the identical backing file & inode and observe writer's stores.
        assert recorded_inodes[(0, 0)] == recorded_inodes[(0, 1)]
        workers[0]._store_handler.cpu_tensors[0][1].copy_(da)  # type: ignore[attr-defined]
        workers[0]._store_handler.cpu_tensors[1][2].copy_(sa)  # type: ignore[attr-defined]
        assert torch.equal(workers[1]._load_handler.cpu_tensors[0][1], da)  # type: ignore[attr-defined]
        assert torch.equal(workers[1]._load_handler.cpu_tensors[1][2], sa)  # type: ignore[attr-defined]

        if len(dp_groups) == 2:
            db = ((torch.arange(2048) + 59) % 127).to(torch.int8)
            assert recorded_inodes[(1, 0)] == recorded_inodes[(1, 1)]
            assert recorded_inodes[(0, 0)][0] != recorded_inodes[(1, 0)][0]
            assert recorded_inodes[(0, 0)][1] != recorded_inodes[(1, 0)][1]
            assert not torch.equal(workers[2]._load_handler.cpu_tensors[0][1], da)  # type: ignore[attr-defined]
            workers[2]._store_handler.cpu_tensors[0][1].copy_(db)  # type: ignore[attr-defined]
            assert torch.equal(workers[3]._load_handler.cpu_tensors[0][1], db)  # type: ignore[attr-defined]
            assert torch.equal(workers[0]._load_handler.cpu_tensors[0][1], da)  # type: ignore[attr-defined]
    finally:
        for w in workers:
            w.shutdown()
    assert all(not Path(path).exists() for path, _ in recorded_inodes.values())


def test_npu_device_runtime_registers_shared_region_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    """register_connector() advertises shared_region=True via DeviceRuntimeFactory."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.platforms import PlatformEnum
    from vllm.v1.kv_offload.cpu.platforms.factory import DeviceRuntimeFactory, get_device_runtime

    from vllm_ascend.distributed.kv_transfer import register_connector

    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    monkeypatch.setattr(factory.OffloadingSpecFactory, "_registry", dict(factory.OffloadingSpecFactory._registry))
    monkeypatch.setattr(
        DeviceRuntimeFactory,
        "_registry",
        {**DeviceRuntimeFactory._registry, PlatformEnum.OOT: lambda: object},
    )
    register_connector()

    runtime = DeviceRuntimeFactory.get_runtime(PlatformEnum.OOT)
    assert isinstance(runtime, npu.NPURuntime)
    assert runtime.capabilities.shared_region is True
    assert runtime.capabilities.cpu_offload is False
    assert runtime.capabilities.async_init is False
    assert runtime.register_host(0, 64) is False
    with pytest.raises(RuntimeError, match="NPUOffloadingWorker"):
        runtime.create_copy_engine(device_to_cpu=True, host_memory_is_pinned=False, page_sizes=(4096,))

    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.platforms.factory.current_platform",
        NS(_enum=PlatformEnum.OOT),
    )
    assert get_device_runtime().capabilities.shared_region is True

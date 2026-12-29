# SPDX-License-Identifier: Apache-2.0
import atexit
import ctypes
import functools
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as ns
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import vllm.envs as vllm_envs
from numpy.typing import NDArray
from pydantic import TypeAdapter
from torch.utils.cpp_extension import include_paths
from vllm.config import CacheConfig, KVTransferConfig, ModelConfig, ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorMetadata as _MKCM
from vllm.sequence import IntermediateTensors
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheTensor
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.ascend_config import SelectedKVConfig
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl
from vllm_ascend.core import kv_cache_interface as kci
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker as base_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import create_kv_pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import cache_planner, layerwise_cache_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer as lkt
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import metadata as lw_meta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import runtime as skv_rt
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import spec, store
from vllm_ascend.distributed.pp_transport import pp_util as pp_transport
from vllm_ascend.worker.v2 import attn_utils

HI_GVA, i8 = (1 << 60) + 1, torch.int8
MAPPER_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))
ml = lambda i, s="attn": f"model.layers.{i}.self_attn.{s}"
_sp = lambda cls, bs, hs, dt, **kw: cls(block_size=bs, num_kv_heads=1, head_size=hs, dtype=dt, **kw)
mla_spec = functools.partial(_sp, kci.AscendMLAAttentionSpec)
idx_spec = functools.partial(_sp, kci.AscendSFAIndexerCacheSpec)
sfa_spec = lambda block=128, width=656: mla_spec(block, width, i8, cache_sparse_sfa_c8=True)
c8_indexer_spec = lambda: idx_spec(128, 128, i8, scale_dim=1, scale_dtype=torch.float16, cache_sparse_li_c8=True)
make_task = lambda i, sh, r, group_id=0: lw_meta.LayerTransferTask(i, r, sh, group_id=group_id, layer_idx_in_group=i)
make_shared = lambda pages, gvas: lw_meta.SharedBlockData(pages, gvas, [], [])
make_kcfg = lambda nb, sp, _bs=128: KVCacheConfig(
    nb, [], [KVCacheGroup.from_layers({n: FullAttentionManager.layer_config(s) for n, s in sp.items()})]
)
sfa_context = lambda n, **kw: {ml(i): ns(impl=make_sfa_impl(skip_topk=i > 0, layer_name=ml(i), **kw)) for i in range(n)}


def raises(exc, pat, fn, *args, **kwargs):
    with pytest.raises(exc, match=pat):
        fn(*args, **kwargs)


class FakeEvent:
    def __init__(self, ready=True, *, _log=None):
        self.ready, self.synchronized, self._log = ready, 0, _log

    def record(self, s=None, **_kw):
        if self._log is not None:
            self._log.append((getattr(s, "npu_stream", None), "record", self))

    def query(self):
        return self.ready

    def synchronize(self) -> None:
        self.synchronized += 1
        self.ready = True


def make_req(req_id, h, q, pages, gvas, *, vllm_cached_tokens=0, other_groups=(), partial=()):
    ids, ls = [list(pages), *other_groups], LoadSpec(vllm_cached_tokens, h, True, kvpool_store_skip_tokens=h)
    gv = [np.asarray(g, dtype=np.uint64) for g in (gvas, *([()] * len(other_groups)))]
    b_np = [np.array(b, np.int64) for b in ids]
    kw = dict(load_spec=ls, is_last_chunk=True, num_prompt_tokens=h + q, block_ids_by_group_np=b_np)
    return ReqMeta(req_id, h + q, ids, **kw, load_block_gvas_by_group_np=gv, partial_load_gva_per_group=list(partial))


def make_inputs(*specs):
    reqs, sched = [r for r, _ in specs], {r.req_id: q for r, q in specs}
    b = ns(req_ids=list(sched), query_start_loc_np=np.cumsum([0, *sched.values()], dtype=np.int32))
    b.num_computed_tokens_np = np.array([r.target_token_len - q for r, q in specs])
    b.prefill_len_np = np.array([r.target_token_len for r in reqs])
    return ns(kv_connector_metadata=_MKCM(metadata=(ns(requests=reqs[::-1]),)), num_scheduled_tokens=sched), b


def entry(ln, pr, sc, caches, offs, rbs, dstr=None, *, lid=0):
    st, cols = dstr or tuple(pr * r for r in rbs), tuple(range(len(caches)))
    return spec.SparseColumnDescriptor(ln, lid, 0, lid, caches, offs, rbs, st, cols, pr, sc, pr * sc)


def make_worker_stub(nb, layers, load_sh, save_shared=None):
    caches = {ml(i): tuple(pair) for i, pair in enumerate(torch.empty((layers, 2, nb, 1), dtype=i8))}
    w = make_pool_worker(num_layers=layers, num_blocks=nb, caches=caches)
    for sh, tasks in ((load_sh, w.layer_load_tasks), (save_shared, w.layer_save_tasks)):
        if sh is not None:
            for layer, batch in enumerate(tasks):
                batch.append(make_task(layer, sh, []))
    return w


def sh_worker(nb, nl, gvas, p_str, pages, *, save_shared=None):
    sh = make_shared(np.array(pages, np.int64), np.array(gvas[pages], np.int64))
    w = make_worker_stub(nb, nl, sh, save_shared)
    w._step_leased_gva_meta = dict.fromkeys(map(int, sh.block_gvas_arr), p_str)
    w._step_lease_deadline = float("inf")
    return w


def make_pool_worker(*, num_layers=4, num_blocks=4, config=None, cache=None, caches=None, **overrides):
    config = config or make_vllm_config(layers=num_layers, selected=True)
    cache = cache or make_kcfg(num_blocks, {ml(i): sfa_spec() for i in range(num_layers)})
    cache.hash_block_size = cache.cache_hit_alignment_tokens = 128
    pg = ns(world_size=1)
    parallel = patch.multiple(
        base_worker,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_pcp_group=lambda: pg,
        get_dcp_group=lambda: pg,
    )
    with parallel, patch.object(base_worker.BaseKVPoolWorker, "_init_backend"):
        w = create_kv_pool_worker(config, True, cache)
    w.m_store, w.num_blocks = MagicMock(batch_remove_lease=MagicMock(return_value=0)), num_blocks
    if isinstance(w, store.SelectedKVPoolWorker):
        w.async_scheduling = True
    vars(w).update(overrides)
    if caches is not None:
        start = patch.object(lkt.KVTransferThread, "start", lambda t: t.ready_event.set())
        with start, patch.object(torch, "npu", ns(Event=FakeEvent)):
            w.register_kv_caches(caches)
    return w


@pytest.fixture(name="patched_npu_env")
def npu_fixture(monkeypatch):
    log: list[tuple[int | None, str, FakeEvent]] = []
    ids = iter(range(101, 999))

    def new_stream(**_kw):
        sid = next(ids)
        return ns(npu_stream=sid, wait_event=lambda ev: log.append((sid, "wait", ev)))

    compute, sync, mp = new_stream(), MagicMock(), monkeypatch.setattr
    mp(torch.npu, "Stream", new_stream)
    mp(torch.npu, "current_stream", lambda: compute)
    mp(torch.npu, "synchronize", sync)
    mp(torch.npu, "stream", lambda s: patch.object(torch.npu, "current_stream", lambda: s))
    mp(torch.npu, "Event", functools.partial(FakeEvent, _log=log))
    return ns(compute_stream=compute, sync=sync, event_log=log)


def make_vllm_config(*, layers=4, hf=None, bounds=None, selected=None, **overrides):
    mt, ms, ml_ = bounds or (spec.MAX_BATCHED_TOKENS, spec.MAX_REQUESTS, 200000)
    ex = {"backend": "memcache", "use_layerwise": True, "load_async": False, "layerwise_num_shared_buffers": 2}
    ex["layerwise_independent_layers"] = []
    mc = ns(model="/models/glm", enforce_eager=True, architectures=None, max_model_len=ml_, hf_config=hf)
    mc.hf_text_config, mc.get_total_num_kv_heads = hf or ns(model_type="glm_moe_dsa", index_topk=2048), lambda: 1
    mc.is_encoder_decoder = mc.enable_sleep_mode = mc.is_deepseek_mla = mc.supports_kv_cache_grouping = False
    mc.get_num_layers = mc.get_total_num_hidden_layers = lambda _=None: layers
    cc = CacheConfig(block_size=128, enable_prefix_caching=False)
    cc.prefix_cache_retention_interval, cc.kv_cache_layout, cc.cache_dtype = None, "LBHNC", "int8"
    sc = ns(async_scheduling=False, disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=mt, max_num_seqs=ms)
    ktc = KVTransferConfig(kv_role="kv_producer", kv_connector="AscendStoreConnector", kv_connector_extra_config=ex)
    pc = ParallelConfig(distributed_executor_backend="mp", enable_batch_sharded_sampling=False)
    cfg = ns(kv_transfer_config=ktc, model_config=mc, cache_config=cc, parallel_config=pc, scheduler_config=sc)
    cfg.additional_config = {"selected_kv_config": {"enabled": selected}} if selected is not None else {}
    cfg.speculative_config, cfg.kv_events_config, cfg.num_hash_lookahead_tokens = None, None, 0
    cfg.attention_config = ns(hisparse_config=None, indexer_kv_dtype="int8")
    cfg.compilation_config = ns(use_breakable_cudagraph=False, cudagraph_capture_sizes=[])
    for key, value in overrides.items():
        section, _, field = key.partition(".")
        setattr(getattr(cfg, section) if field else cfg, field or section, value)
    return cfg


def register_sim_pool(ops, lib, num_blocks, stride, *, mapped_pages=None):
    pool = np.random.default_rng(19).integers(1, 240, size=(num_blocks, stride), dtype=np.uint8)
    ok = None if mapped_pages is None else set(mapped_pages)
    gvas = pool.ctypes.data + np.arange(num_blocks, dtype=np.uint64) * stride

    @MAPPER_CB
    def translate(gva, _kind, out):
        if ok is not None and (gva - pool.ctypes.data) // stride not in ok:
            return -1
        out[0] = gva
        return 0

    def exporter(gvas_np, sizes_np, span_bytes, allow_unmapped=True):
        assert np.all(sizes_np >= span_bytes)
        lib.selected_kv_sim_set_mapper(ctypes.cast(translate, ctypes.c_void_p).value)
        try:
            a = torch.from_numpy(gvas_np), torch.from_numpy(sizes_np), int(span_bytes), bool(allow_unmapped)
            return ops.selected_kv_export_bases(*a).numpy()
        finally:
            lib.selected_kv_sim_set_mapper(None)

    return pool, gvas, exporter


def make_rt(w, entries, *, bounds=(16, 2, 2048), max_topk_width=spec.DEFAULT_TOPK_WIDTH, **kw):
    ws = spec.SelectedWorkspaceSpec.from_bounds(*bounds, topk_width=max_topk_width)
    owners = {e.layer_name: entries[0].layer_name for e in entries}
    # Keep one-page (128-token) histories on the native path in mixed batches.
    defaults = dict(
        owner_by_layer=owners, device="cpu", min_history_tokens=129, min_history_ratio=0.5, exporter=lambda g, *_: g
    )
    return skv_rt.SelectedKVRuntime(w, entries=entries, workspace=ws, **(defaults | kw))


def make_step(layers=1):
    nb = 5
    gvas: NDArray[np.int64] = np.arange(5, dtype=np.int64) + HI_GVA
    w = sh_worker(nb, layers, gvas, 128 * 656, [1, 2])
    caches = [torch.zeros((nb, 128, 1, 656), dtype=i8) for _ in range(layers)]
    rt = make_rt(w, [entry(ml(i), 128, 1, (c,), (0,), (656,), lid=i) for i, c in enumerate(caches)])
    w.attach_selected_kv_runtime(rt)
    return w, rt, make_req("r", 256, 1, [1, 2, 3], gvas[1:3])


def plan_cache(cfg, nb, sp, block_size=128):
    c = make_kcfg(nb, sp, block_size)
    c.kv_cache_tensors = [KVCacheTensor(nb * s.page_size_bytes, [n], 0, s.page_size_bytes) for n, s in sp.items()]
    r = cache_planner.plan_layerwise_cache_reuse(c, cfg)
    return c if r is None else layerwise_cache_layout.apply_layerwise_kv_cache_plan(c, cfg.kv_transfer_config, r)


def _register_sfa(cfg, cache, caches, backing):
    for name, layer in cfg.compilation_config.static_forward_context.items():
        layer.kv_cache = caches[name]
    sc = TypeAdapter(SelectedKVConfig).validate_python(cfg.additional_config.get("selected_kv_config"))
    worker = make_pool_worker(config=cfg, cache=cache, num_blocks=cache.num_blocks, caches=caches)
    return ns(
        worker=worker,
        vllm_config=cfg,
        ascend_config=ns(selected_kv_config=sc),
        compilation_config=cfg.compilation_config,
        caches=caches,
        backing=backing,
        device="cpu",
    )


def registered_sfa(*, selected=True, num_blocks=4, topk_width=2048):
    cfg = make_vllm_config(layers=2, bounds=(16, 2, 1024), selected=selected)
    owner, indexer, follower = ml(0), ml(0, "indexer.k_cache"), ml(1)
    main, idx = sfa_spec(), c8_indexer_spec()
    if selected:
        cfg.kv_transfer_config.kv_connector_extra_config["layerwise_num_shared_buffers"] = 1
    cache = plan_cache(cfg, num_blocks, {owner: main, indexer: idx, follower: main})
    size = num_blocks * main.page_size_bytes
    backing = torch.full((2 * size + num_blocks * idx.page_size_bytes,), -7, dtype=i8)
    desc = KVCacheTensor(backing.nbytes, [indexer], 0, idx.page_size_bytes, offset=size)
    group = AttentionGroup(AscendSFAIndexerBackend, [indexer], idx, 0, kernel_block_size=idx.block_size)
    idx_cache = KVCacheConfig(
        num_blocks, [desc], [KVCacheGroup.from_layers({indexer: FullAttentionManager.layer_config(idx)})]
    )
    views = attn_utils.create_kv_cache_runtime_views(idx_cache, backing, [group], [idx.block_size], {})
    slot = backing[:size].view(num_blocks, main.block_size, main.num_kv_heads, main.head_size)
    follower_slot = slot if selected else backing[-size:].view_as(slot)
    caches = {owner: (slot,), indexer: list(views[indexer]), follower: (follower_slot,)}
    ctx = sfa_context(2, width=topk_width, topk=torch.zeros(16, topk_width, dtype=torch.int32), selected=selected)
    ctx[indexer], cfg.compilation_config.static_forward_context = ns(impl=object()), ctx
    return _register_sfa(cfg, cache, caches, backing)


def registered_pp_sfa(
    monkeypatch,
    *,
    partition=None,
    pattern="FSSFSSFSSFFS",
    rank=1,
    num_blocks=4,
    buffers=2,
    topk_width=2048,
    selected=True,
    independent=(),
    index_share=False,
):
    """Project global cache groups onto one PP stage and register its real rotating views."""
    # Restore any existing override or leave vllm.envs.__getattr__ in charge after teardown.
    monkeypatch.setitem(vars(vllm_envs), "VLLM_PP_LAYER_PARTITION", partition)
    pp_size = 3 if partition is None else len(partition.split(","))
    hf = ns(model_type="glm_moe_dsa", num_hidden_layers=len(pattern), index_topk=topk_width)
    hf.use_index_cache, hf.index_topk_pattern = not index_share, pattern
    if index_share:
        hf.indexer_types = ["shared" if kind == "S" else "full" for kind in pattern]
    cfg = make_vllm_config(layers=len(pattern), hf=hf, bounds=(16, 2, 1024), selected=selected)
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        layerwise_num_shared_buffers=buffers, layerwise_independent_layers=list(independent)
    )
    mc, pc = cfg.model_config, cfg.parallel_config
    pc.pipeline_parallel_size, pc.world_size, pc.rank = pp_size, pp_size, rank
    mc.get_layers_start_end_indices = ModelConfig.get_layers_start_end_indices.__get__(mc)
    mc.get_num_layers = ModelConfig.get_num_layers.__get__(mc)
    start, end = mc.get_layers_start_end_indices(pc)
    topk = torch.zeros(cfg.scheduler_config.max_num_batched_tokens, topk_width, dtype=torch.int32)
    model = ns(config=hf, start_layer=start, end_layer=end, topk_indices_buffer=topk)
    types = (pp_transport.PPTransportDataType.TOPK_INDICES,)
    pp_transport.configure_pp_topk_transport(model, types)
    factory = pp_transport.make_empty_intermediate_tensors(model, lambda *_: IntermediateTensors({}), types)
    incoming = factory(len(topk), torch.bfloat16, torch.device("cpu")) if rank else None

    main, idx = sfa_spec(), c8_indexer_spec()
    specs, ctx = {}, {}
    for i, kind in enumerate(pattern):
        specs[ml(i)] = main
        if kind == "F":
            specs[ml(i, "indexer.k_cache")] = idx
        if start <= i < end:
            impl = make_sfa_impl(
                layer_name=ml(i),
                skip_topk=kind == "S",
                topk=topk,
                width=topk_width,
                selected=selected,
                enable_sparse_sfa_c8=True,
            )
            ctx[ml(i)] = ns(impl=impl)
            if kind == "F":
                ctx[ml(i, "indexer.k_cache")] = ns(impl=object())
    cfg.compilation_config.static_forward_context = ctx
    builder = AscendKVCacheConfigBuilder()
    layers = make_layer_cache_configs(specs)
    groups = builder.get_kv_cache_groups(cfg, layers)
    local = {name: layers[name] for name in ctx}
    # vLLM 0.35 projects the group list. Later versions project each group.
    project = getattr(kv_cache_planning, "_project_kv_cache_groups_to_worker", None)
    groups = project(groups, local) if project else [g.for_layers(local) for g in groups]
    cache = builder.get_kv_cache_config_from_groups(cfg, groups, num_blocks)
    if (reuse := cache_planner.plan_layerwise_cache_reuse(cache, cfg)) is not None:
        cache = layerwise_cache_layout.apply_layerwise_kv_cache_plan(cache, cfg.kv_transfer_config, reuse)
    backing = torch.full((cache.kv_cache_tensors[0].size,), -7, dtype=i8)
    backends = {type(main): AscendSFABackend, type(idx): AscendSFAIndexerBackend}
    attn = [
        AttentionGroup(backends[type(s)], [name], s, gid)
        for gid, group in enumerate(groups)
        for name, s in group.kv_cache_specs.items()
    ]
    caches = attn_utils.create_kv_cache_runtime_views(cache, backing, attn, [g.block_size for g in groups], {})
    with patch.object(base_worker, "get_pp_group", return_value=ns(rank_in_group=rank, world_size=pp_size)):
        runner = _register_sfa(cfg, cache, caches, backing)
    runner.model = ns(model=model)
    runner.intermediate_tensors = incoming
    runner.kv_cache_config = cache
    runner.specs = {name: specs[name] for name in ctx}
    return runner


def make_sfa_impl(*, selected=True, skip_topk=False, width=2048, topk=None, **kw):
    im = object.__new__(skv_rt.SelectedSFAImpl if selected else AscendSFAImpl)
    im._skip_topk, im.use_index_cache, im._is_mtp_layer = skip_topk, True, kw.pop("mtp", False)
    im.indexer = None if skip_topk else ns(topk_output_width=kw.pop("topk_width", width))
    im.topk_indices_buffer = kw.pop("topk_buf", topk)
    im.enable_sparse_sfa_hif8, im.enable_sparse_sfa_turboquant = kw.pop("hif8", False), kw.pop("turboquant", False)
    vars(im).update(kw)
    return im


class SimState(ctypes.Structure):
    _u32 = ("core_count", "union_blocks", "copy_blocks", "union_launches", "copy_launches", "sync_count")
    _fields_ = [("peak_queue", ctypes.c_size_t), ("trap_count", ctypes.c_size_t), *[(k, ctypes.c_uint32) for k in _u32]]


class HostSimLibrary(ctypes.CDLL):
    @property
    def sim(self) -> SimState:
        return self.selected_kv_sim_state().contents


@functools.cache
def load_host_sim():
    cc, hd = shutil.which("c++"), Path(__file__).resolve().parent
    if cc is None:
        return pytest.skip("A host C++ compiler is required")
    skv, tmp = hd.parents[4] / "csrc/selected_kv", Path(tempfile.mkdtemp(prefix="skv_"))
    atexit.register(shutil.rmtree, tmp, True)
    flags = ["-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-pthread", f"-I{hd}", f"-I{skv}"]
    abi, ld = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}", Path(torch.__file__).parent / "lib"
    obj, so = tmp / "kernels.o", str(tmp / "libselected_kv_host_sim.so")
    subprocess.run([cc, "-std=c++17", *flags, "-c", skv / "selected_kv_kernels.cpp", "-o", obj], check=True)
    t_inc = [f for p in include_paths() for f in ("-isystem", p)]
    base = [*flags, "-DSELECTED_KV_HOST_SIM", *t_inc, abi, "-shared", skv / "selected_kv_ops.cpp", obj]
    libs = [f"-L{ld}", f"-Wl,-rpath,{ld}", "-ltorch_cpu", "-ltorch", "-lc10", "-o", so]
    for standard in ("c++20", "c++17"):
        build = subprocess.run([cc, f"-std={standard}", *base, *libs], capture_output=True, text=True)
        if build.returncode == 0:
            break
    else:
        pytest.fail(build.stderr)
    torch.ops.load_library(so)
    lib = HostSimLibrary(so)
    lib.selected_kv_sim_state.restype = ctypes.POINTER(SimState)
    lib.selected_kv_sim_set_mapper.argtypes, lib.selected_kv_sim_reset.argtypes = [ctypes.c_void_p], []
    lib.selected_kv_sim_set_mapper.restype = lib.selected_kv_sim_reset.restype = None
    return torch.ops._C_ascend_host_sim, lib


@pytest.fixture(name="sim_env")
def sim_fixture(patched_npu_env, monkeypatch):
    ops, lib = load_host_sim()
    lib.selected_kv_sim_reset()
    monkeypatch.setattr("torch.ops._C_ascend_selected_kv_v1", ops, raising=False)
    try:
        yield ops, lib, patched_npu_env
    finally:
        lib.selected_kv_sim_reset()

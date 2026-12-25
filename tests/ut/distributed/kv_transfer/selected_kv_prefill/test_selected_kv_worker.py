# SPDX-License-Identifier: Apache-2.0

import importlib.util
import subprocess
import sys
import threading
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _pool_bytes_per_block_from_builder
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec, MambaSpec

from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as ct
from tests.ut.distributed.kv_transfer.selected_kv_prefill._helpers import npu_fixture as npu_fixture
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend import ascend_config, platform
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.device import hardware_profile
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.kv_transfer import selected_kv_prefill
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import attention_fence
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import metadata as store_meta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import create_kv_pool_scheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import DEVICE_BUFFER_ALIGNMENT
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import plan, runtime, spec, store
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.v2 import attn_utils, kv_connector

ACM, LS, RM = store_meta.AscendConnectorMetadata, store_meta.LoadSpec, store_meta.ReqMeta
RT, SGL = store_meta.RequestTracker, store_meta.SchedulerGvaReadLease
ns, partial, i8, i32 = ct.ns, ct.functools.partial, torch.int8, torch.int32
ml, vc, raises, P = ct.ml, ct.make_vllm_config, ct.raises, pytest.mark.parametrize
INDEXER, GVA, BUFFERS = ml(0, "indexer.k_cache"), ct.HI_GVA, "layerwise_num_shared_buffers"


def test_cold_platform_discovery_does_not_import_transfer_modules():
    script = """import sys
from types import SimpleNamespace as ns
attempts = set()
sys.meta_path.insert(0, ns(find_spec=lambda fullname, path, target=None: attempts.add(fullname)))
sys.modules["vllm_ascend._build_info"] = ns(__device_type__="A3")
from vllm_ascend.ascend_config import AscendConfig, SelectedKVConfig
for raw in ({}, {"selected_kv_config": {"enabled": False}}):
    cfg = AscendConfig(sparse_kv_offload_config=ns(enabled=False), **raw)
    vc = ns(additional_config=raw)
    assert not SelectedKVConfig.is_enabled(cfg) and not SelectedKVConfig.is_enabled_in_vllm_config(vc)
    cfg.selected_kv_config.validate_deployment(vc, cfg)
for r in ("vllm.config", "vllm.distributed.kv_transfer", "vllm_ascend.distributed.kv_transfer",
          "vllm_ascend.attention", "vllm_ascend.worker"):
    assert not any(n == r or n.startswith(r + ".") for n in attempts | set(sys.modules)), r"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


_enabled_config = lambda: ct.TypeAdapter(ascend_config.SelectedKVConfig).validate_python({"enabled": True})
_FAC: list[tuple[object, float | None, int | None]] = [(None, None, None), ({"enabled": False}, None, None)]
_FAC += [({"enabled": True}, 0.01, 65536), (_enabled_config(), 0.01, 65536)]
_FAC += [(0.0, 0.0, 65536), ({"min_history_tokens": 0}, 0.01, 0)]


@P("raw,ratio,history", _FAC)
def test_store_factory_agrees_with_normalized_config(raw, ratio, history):
    cfg, off = vc(additional_config={"selected_kv_config": raw}), {"sparse_kv_offload_config": ns(enabled=False)}
    sel = ct.TypeAdapter(ascend_config.AscendConfig).validate_python(cfg.additional_config | off).selected_kv_config
    assert (sel.enabled, sel.max_query_ratio, sel.min_history_tokens) == (ratio is not None, ratio, history)
    cls = LayerwiseKVPoolWorker if ratio is None else store.SelectedKVPoolWorker
    assert type(ct.make_pool_worker(config=cfg)) is cls


def test_invalid_config_and_deployment(monkeypatch):
    monkeypatch.setattr(torch.npu, "is_available", lambda: False, raising=False)
    parse, val = ct.TypeAdapter(ascend_config.SelectedKVConfig).validate_python, _enabled_config().validate_deployment
    bads = [{k: v} for k in ("min_history_tokens", "max_query_ratio") for v in (-1, True)]
    bads += [{k: 0, "enabled": False} for k in ("min_history_tokens", "max_query_ratio")]
    for raw in (-0.01, 1.01, float("nan"), True, "0.01", {"unknown": 1}, *bads):
        raises(ValidationError, None, parse, raw)
    val(vc())
    parse({"min_history_tokens": 1048576}).validate_deployment(vc())
    raises(ValueError, "min_history_tokens", parse({"min_history_tokens": 1048577}).validate_deployment, vc())

    def reject(cfg):
        ascend_config.SelectedKVConfig().validate_deployment(cfg)
        raises(ValueError, "selected_kv_config", val, cfg)

    fields: list[tuple[str, object]] = [("model_config.enforce_eager", False), ("model_config.enable_sleep_mode", True)]
    fields += [("attention_config.hisparse_config", object()), ("speculative_config", object())]
    fields += [("model_config.hf_text_config", ns(model_type="deepseek_v4")), ("parallel_config.enable_dbo", True)]
    fields += [("parallel_config.enable_fault_tolerance", True), ("parallel_config.worker_cls", "my.CustomWorker")]
    fields += [("model_config.hf_config", ns(model_type="kimi_k31")), ("cache_config.num_gpu_blocks_override", 0)]
    fields += [("scheduler_config.max_num_batched_tokens", 65537), ("scheduler_config.max_num_seqs", 257)]
    fields += [("parallel_config.pipeline_parallel_size", pp) for pp in (0, -1, True, 1.5)]
    fields += [(f"parallel_config.{ax}_parallel_size", 2) for ax in ("prefill_context", "decode_context")]
    for field, value in fields:
        reject(vc(**{field: value}))
    for dtype in (None, "", "auto", "bfloat16", "bf16", "float16", "fp16", "int8"):
        val(vc(**{"cache_config.cache_dtype": dtype}))
    for dtype in ("fp8", "fp8_e4m3", "INT8", "Auto", "BF16", "float32"):
        reject(vc(**{"cache_config.cache_dtype": dtype}))
    raises(ValueError, "cache_dtype='INT8'", val, vc(**{"cache_config.cache_dtype": "INT8"}))
    raises(ValueError, "enable_fault_tolerance=False", val, vc(**{"parallel_config.enable_fault_tolerance": True}))
    for attr, mt in (("hf_config", "deepseek_v41"), ("hf_text_config", "deepseek_v41_text")):
        bad_cfg = vc(**{f"model_config.{attr}": ns(model_type=mt)})
        reject(bad_cfg)
        raises(ValueError, "DeepSeek V4.1", val, bad_cfg)
    extras: dict[str, list[object]] = {"backend": [" memcache "], "load_async": [True], "use_layerwise": [False]}
    extras.update(store_tp_size=[1, 2], layerwise_prefetch_layers=[0], use_scheduler_lookup=[True])
    extras[BUFFERS] = [None, True, 0, -1, 1.5, "2"]
    for key, values in extras.items():
        for value in values:
            cfg = vc()
            cfg.kv_transfer_config.kv_connector_extra_config[key] = value
            reject(cfg)
    for key in ("kvpp_config", "sparse_kv_offload_config", "xlite_graph_config", "enable_kv_nz"):
        raises(ValueError, "enforce_eager", val, vc(), ns(**{key: ns(enabled=True, size=2)}))
    cfg = vc()
    ex = cfg.kv_transfer_config.kv_connector_extra_config
    child = dict(kv_connector="MooncakeConnectorStoreV1", kv_connector_extra_config=ex)
    p = cfg.kv_transfer_config = ct.KVTransferConfig(kv_connector="MultiConnector", kv_role="kv_producer")
    p.kv_connector_extra_config["connectors"] = [child]
    raises(ValueError, "kv_producer", val, cfg)
    for p.kv_role, child["kv_role"] in (("kv_producer", "kv_both"), ("kv_consumer", "kv_producer")):
        raises(ValueError, "kv_producer", val, cfg)
    p.kv_role = child["kv_role"] = "kv_producer"
    cfg.parallel_config.pipeline_parallel_size = 2
    val(cfg)
    for field in (
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
        "enable_dbo",
        "enable_fault_tolerance",
    ):
        with patch.object(cfg.parallel_config, field, True if field.startswith("enable_") else 2, create=True):
            reject(cfg)
    p.kv_connector_extra_config["connectors"].append(child)
    raises(ValueError, "GVA MemCache", val, cfg)


def test_hybm_candidates_are_scoped_to_the_loaded_store(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "sys", ns(modules=(modules := {})))
    monkeypatch.setattr(importlib.util, "find_spec", Mock(side_effect=AssertionError("unexpected SDK import")))
    candidates = lambda name: runtime.hybm_candidate_paths(ns(m_store=ns(store=type("B", (), {"__module__": name})())))
    root, lib, pkgs = tmp_path.resolve(), "libmf_hybm_core.so", ("plugin", "memcache_hybrid", "memfabric_hybrid")
    for name in ("plugin", "plugin.native", *pkgs[1:], "unrelated"):
        modules[name] = type(sys)(name)
        modules[name].__file__ = str(root / name.partition(".")[0] / (name + ".so"))
    vars(modules["plugin.native"])["sdk"], modules["plain"] = modules["memcache_hybrid"], type(sys)("plain")
    raises(RuntimeError, "MemcacheBackend", runtime.hybm_candidate_paths, ns(m_store=None))
    assert candidates("plain") == []
    core = root / "memfabric_hybrid" / lib
    core.parent.mkdir()
    (root / lib).touch()
    core.symlink_to(root / lib)
    exp = [modules[k].__file__ for k in ("plugin", "plugin.native", *pkgs[1:])]
    exp += [*(str(root / n / r) for n in pkgs for r in ("lib/" + lib, lib)), str(root / lib), lib]
    assert candidates("plugin.native") == exp


def test_scheduler_lookup_validation_and_ray_passthrough(monkeypatch):
    monkeypatch.setattr(torch.npu, "is_available", lambda: False, raising=False)
    cfg = (worker := ct.make_pool_worker()).vllm_config
    cfg.kv_transfer_config.kv_connector_extra_config["use_scheduler_lookup"] = True
    create, client = partial(create_kv_pool_scheduler, cfg, True, worker.kv_cache_config), Mock()
    monkeypatch.setattr(worker.layerwise_backend, "create_scheduler_client", client)
    raises(ValueError, "use_scheduler_lookup=false", _enabled_config().validate_deployment, cfg)
    cfg.parallel_config.distributed_executor_backend = "ray"
    _enabled_config().validate_deployment(cfg)
    client.return_value.exists.return_value = [1]
    sched = create()
    assert not sched.use_scheduler_lookup
    assert sched._query_layerwise_block_hits([["k"]]) == [True]


@P("enabled", [False, True])
def test_worker_defers_ops_until_start_with_final_layout(monkeypatch, tmp_path, enabled):
    cfg, mp = vc(selected=enabled, is_mm_encoder_only=False), monkeypatch.setattr
    monkeypatch.chdir(tmp_path)
    mp(torch.npu, "is_available", lambda: False, raising=False)
    mp(ascend_config, "validate_expert_offload_config", Mock())
    ascend_config.clear_ascend_config()
    try:
        if enabled:
            bad = vc(selected=True, **{"model_config.enforce_eager": False})
            raises(ValueError, "enforce_eager", ascend_config.init_ascend_config, bad)
        settings = ascend_config.init_ascend_config(cfg)
    finally:
        ascend_config.clear_ascend_config()
    settings.ascend_compilation_config.enable_npugraph_ex = False
    mp(platform, "get_current_hardware_profile", lambda: hardware_profile.get_hardware_profile(AscendDeviceType.A3))
    mp(platform, "refresh_block_size", Mock())
    pc = cfg.parallel_config
    assert pc.worker_cls == "auto"
    pc.worker_extension_cls = "custom.Extension"
    platform._setup_worker_and_scheduler(cfg, settings)
    assert (pc.worker_cls, pc.worker_extension_cls) == ("vllm_ascend.worker.worker.NPUWorker", "custom.Extension")
    settings.selected_kv_config.validate_deployment(cfg, settings)
    cfg.cache_config.cache_dtype, cfg.model_config.dtype, order = "auto", torch.bfloat16, Mock()
    runner = ns(initialize_kv_cache=order.allocate, kv_cache_config=object(), shutdown=order.shutdown)

    def init_base(self, **kwargs):
        self.vllm_config, self.model_config, self.cache_config = cfg, cfg.model_config, cfg.cache_config
        self.profiler = None
        self.elastic_ep_executor = Mock()

    hooks = "_force_fx_aot_cache set_potential_max_tokens _register_atb_extensions register_ascend_customop"
    hooks += " register_ascend_fla_customop check_ascend_device_type"
    for name in hooks.split():
        mp(worker_module, name, Mock())
    mp(worker_module, "init_ascend_config", lambda _: settings)
    mp(worker_module, "get_ascend_config", lambda: settings)
    mp(worker_module, "plan_layerwise_cache_reuse", lambda *_: None)
    mp(worker_module.gpu_worker, "has_kv_transfer_group", lambda: False)
    mp(worker_module.gpu_worker, "ensure_kv_transfer_initialized", order.transfer)
    mp(worker_module.gpu_worker, "ensure_kv_transfer_shutdown", order.stop)
    mp(worker_module.gpu_worker, "ensure_ec_transfer_shutdown", Mock())
    mp("vllm.distributed.kv_transfer.ensure_kv_transfer_shutdown", order.stop)
    mp(worker_module.GPUWorker, "__init__", init_base)
    for t in ("utils.adapt_patch", "ops.register_dummy_fusion_op", "logger.configure_ascend_file_logging"):
        mp(f"vllm_ascend.{t}", Mock())
    mp(spec, "load_selected_kv_ops", order.load)
    mp(runtime, "load_selected_kv_ops", order.load)
    mp(kv_connector, "maybe_wrap_c8_v_scale_connector", order.wrap)
    mp(runtime, "start_selected_kv", order.start)
    mp("vllm.model_executor.layers.linear.WEIGHT_LOADER_V2_SUPPORTED", [])
    w = worker_module.NPUWorker(cfg, local_rank=0, rank=0, distributed_init_method="env://")
    w._init_device = order.device
    w._init_workspace_and_model_runner = partial(setattr, w, "model_runner", runner)
    pl = ns(
        num_blocks=4,
        kv_cache_layout=None,
        hash_block_size=128,
        cache_hit_alignment_tokens=128,
        needs_kv_cache_zeroing=False,
    )
    w.init_device()
    assert "_selected_kv" not in worker_module.NPUWorker.__dict__.get("__annotations__", {})
    assert worker_module.NPUWorker._selected_kv is None
    order.load.assert_not_called()
    w.initialize_from_config(pl)
    if enabled:
        order.start.assert_called_once_with(runner, runner.kv_cache_config)
    w.shutdown()
    setup = ["transfer", "allocate", "wrap", "start"] if enabled else ["transfer", "allocate", "wrap"]
    teardown = ["stop", "stop", "shutdown"] if enabled else ["stop", "shutdown"]
    assert [c[0] for c in order.mock_calls] == ["device", *setup, *teardown]
    if not enabled:
        pc.worker_cls = "custom.Worker"
        platform._setup_worker_and_scheduler(cfg, settings)
        assert (pc.worker_cls, pc.worker_extension_cls) == ("custom.Worker", "custom.Extension")


def _discover(ctx, specs, caches, *, blocks=6, rows=128, independent=(), buffers=1):
    cfg = vc(layers=len(ctx), selected=True)
    ex = cfg.kv_transfer_config.kv_connector_extra_config
    ex.update(layerwise_num_shared_buffers=buffers, layerwise_independent_layers=independent or [])
    cache = ct.plan_cache(cfg, blocks, specs, rows)
    worker = ct.make_pool_worker(num_blocks=blocks, config=cfg, cache=cache, caches=caches)
    runner = ns(vllm_config=cfg, compilation_config=ns(static_forward_context=ctx))
    return worker, partial(spec.discover_selected_main_entries, runner, worker, cache)


@P("group_id,override,rows", [(1, None, 64), (1, 32, 32), (9, None, 128), (1, 0, None), (1, -1, None)])
def test_kernel_page_geometry(group_id, override, rows):
    case = ct.registered_sfa()
    group = ns(layer_names=[ml(0)], kv_cache_group_id=group_id, kernel_block_size=override)
    case.attn_groups, case.kernel_block_sizes = [[group]], [128, 64]
    discover = partial(spec.discover_selected_main_entries, case, case.worker, case.worker.kv_cache_config)
    if rows is None:
        return raises(ValueError, "positive kernel_block_size", discover)
    (entry, unmatched), _, _ = discover()
    assert (entry.page_rows, entry.block_scale, entry.dst_block_strides) == (rows, 128 // rows, (656 * rows,))
    assert entry.caches[0].data_ptr() == case.caches[ml(0)][0].data_ptr()
    assert (unmatched.page_rows, unmatched.block_scale) == (128, 1)


def test_independent_topk_owner_and_segmented_shared_followers():
    main, idx = ct.sfa_spec(512, 528), ct.idx_spec(512, 128, i8, scale_dim=1, scale_dtype=torch.float16)
    specs = {ml(0): main, INDEXER: idx, ml(1): main, ml(2): main}
    slot = torch.empty_strided((24, 128, 1, 528), (128 * 592, 528, 528, 1), dtype=i8)
    caches = {ml(0): torch.empty_like(slot), INDEXER: torch.empty(6, 512, 1, 130, dtype=i8), ml(1): slot, ml(2): slot}
    ctx = ct.sfa_context(3, width=2051, topk=(topk := torch.empty(4, 2051, dtype=i32)).unsqueeze(1))
    ctx[ml(0)].impl = ct.make_sfa_impl(selected=False, topk_width=2051, topk_buf=topk)
    worker, discover = _discover(ctx, specs, caches, independent=[0], rows=512)
    worker.vllm_config.model_config.hf_text_config.index_kpool = 4
    entries, owners, width = discover()
    assert owners == {ml(1): ml(0), ml(2): ml(0)} and width == 2051
    b, shared = worker.kv_recv_thread.group_builders[0], ct.make_shared(np.array([2]), np.array([GVA], np.uint64))
    sel = store.SelectedBlockData.with_omission(shared, np.array([True]), plan.build_main_col_masks(b, entries))
    assert b.build_addrs(sel, 0).addr_array[-1] == caches[INDEXER][2].data_ptr()
    for layer, entry in enumerate(entries, start=1):
        off, native = 512 * (layer * 528 + 130), b.build_addrs(shared, layer)
        assert (entry.layer_name, entry.src_offsets, entry.block_scale) == (ml(layer), (off,), 4)
        assert native.addr_array.tolist() == [p.data_ptr() for p in slot[8:12]]
        assert native.gvas_array.tolist() == [GVA + off + i * 128 * 528 for i in range(4)]
        assert not b.build_addrs(sel, layer).addr_array.size
    ctx[ml(0)].impl.use_index_cache = False
    raises(ValueError, "share topk_indices_buffer", discover)
    ctx[ml(0)].impl.use_index_cache = True
    for worker.pcp_size, worker.use_kvpp in ((2, False), (1, True)):
        raises(ValueError, "synchronous GVA", discover)


@P("case", ["mixed", "independent", "no_indexer", "no_rotation", "indexers_only"])
def test_only_rotating_sfa_with_cacheable_indexer_can_omit_columns(case):
    main, plain, ctx = ml(0), ml(1), ct.sfa_context(2, topk=torch.empty(1, 2048, dtype=i32))
    specs = {main: ct.sfa_spec(), plain: ct.sfa_spec(width=528 if case == "indexers_only" else 656)}
    if case != "no_indexer":
        specs[INDEXER] = ct.idx_spec(128, 128, i8)
    if case == "indexers_only":
        specs[ml(1, "indexer.k_cache")] = specs[INDEXER]
    caches = {name: torch.empty(1, 128, 1, s.head_size, dtype=i8) for name, s in specs.items()}
    if case == "mixed":
        ctx[plain], specs[plain] = ns(impl=object()), ct.mla_spec(128, 656, i8)
        caches[main] = torch.empty_strided((1, 128, 1, 656), (128 * 672, 656, 656, 1), dtype=i8)
        caches[plain] = caches[main].view(1, 2, 128, 1, -1).unbind(1)
    ind, bufs = "all" if case == "independent" else [], 2 if case == "no_rotation" else 1
    worker, discover = _discover(ctx, specs, caches, blocks=1, independent=ind, buffers=bufs)
    if case != "mixed":
        return raises(ValueError, "reused SFA main", discover)
    (entry,), owners, _ = discover()
    assert owners == {main: main} and entry.dst_block_strides == (128 * 656,)
    b, native = worker.kv_recv_thread.group_builders[0], ct.make_shared(np.array([0]), np.array([GVA]))
    sel = store.SelectedBlockData.with_omission(native, np.array([True]), plan.build_main_col_masks(b, [entry]))
    assert b.build_addrs(sel, 0).addr_array.tolist() == [caches[INDEXER].data_ptr()]
    assert b.build_addrs(sel, 1).addr_array.tolist() == [t.data_ptr() for t in caches[plain]]


def test_topk_ownership_requires_matching_int32_rows():
    ctx = ct.sfa_context(2, topk=(buf := torch.empty(4, 4096, dtype=i32)[:, :2048]))
    resolve = partial(spec.resolve_sparse_topk_owners, ctx)
    for v in (None, buf.clone(), buf.view(torch.float32), buf.as_strided(buf.shape, (2048, 1)), buf[:2], buf[:0]):
        ctx[ml(1)].impl.topk_indices_buffer = v
        raises(ValueError, "share topk_indices_buffer", resolve, None)
    ctx[ml(1)].impl.topk_indices_buffer = buf
    raises(ValueError, "exceeds kernel limit", resolve, ns(hf_text_config=ns(index_topk=16384, index_kpool=4)))
    for width, msg in ((1024, "share topk_indices_buffer"), (16385, "out of bounds")):
        ctx[ml(0)].impl.indexer.topk_output_width = width
        raises(ValueError, msg, resolve, None)
    for option in ("mtp", "turboquant", "hif8"):
        ctx[ml(0)].impl = ct.make_sfa_impl(**{option: True})
        raises(ValueError, "earlier TopK owner", resolve, None)


def _budget_worker(monkeypatch, specs, *, width=2048, bounds=(32, 4, 16384), runner=None):
    b_cls = "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder"
    monkeypatch.setattr(current_platform, "get_kv_cache_config_builder_cls", lambda _: b_cls)
    monkeypatch.setattr(torch.npu, "is_available", lambda: False, raising=False)
    if runner is None:
        c = vc(hf=ns(model_type="glm_moe_dsa", index_topk=width), bounds=bounds, selected=True)
        c.compilation_config.static_forward_context = ct.sfa_context(max(len(specs), 1), width=width)
        ek = ns(selected_kv_config=_enabled_config())
        runner = ns(compilation_config=c.compilation_config, ascend_config=ek, profile_run=Mock())
    else:
        c = runner.vllm_config
    w = object.__new__(worker_module.NPUWorker)
    w.vllm_config, w.cache_config, w.model_config = c, c.cache_config, c.model_config
    w.parallel_config, w._kvpp_cache_allocation_plan = c.parallel_config, None
    w.init_snapshot = ns(free_memory=2 << 30)
    monkeypatch.setattr(w, "get_kv_cache_layer_configs", lambda: make_layer_cache_configs(specs))
    w.model_runner = runner
    b = AscendKVCacheConfigBuilder()
    groups = b.get_kv_cache_groups(c, w.get_kv_cache_layer_configs()) if specs else []
    return w, (c, b, groups, _pool_bytes_per_block_from_builder(b, c, groups) if groups else 0)


@P(
    "pattern,rank,start,owners",
    [
        ("FSSFSSFSS", 0, 0, [0, 0, 0, 3]),
        ("FSSFSSFSS", 1, 4, [4, 4, 6, 6, 6]),
        ("FSSFFSSSS", 1, 4, [4, 4, 4, 4, 4]),
    ],
)
def test_pp_profile_and_start_use_projected_layers(monkeypatch, patched_npu_env, pattern, rank, start, owners):
    runner = ct.registered_pp_sfa(monkeypatch, partition="4,5", pattern=pattern, rank=rank, topk_width=32)
    worker, (_, _, _, page) = _budget_worker(monkeypatch, runner.specs, runner=runner)
    pool, cache = runner.worker, runner.kv_cache_config
    assert page * cache.num_blocks == runner.backing.nbytes
    workspace = spec.SelectedWorkspaceSpec.from_config(runner.vllm_config, topk_width=32)
    needed = workspace.fixed_bytes + 16 * cache.num_blocks
    available = runner.backing.nbytes + ((needed + page - 1) // page) * page
    with monkeypatch.context() as deferred:
        # Model loading can defer the entire shared buffer until after profiling.
        if rank and pattern[start] == "S":
            deferred.setattr(runner, "intermediate_tensors", None)
            deferred.setattr(runner.model.model, "topk_indices_buffer", None)
            for name in map(ml, range(start, start + len(owners))):
                impl = runner.compilation_config.static_forward_context[name].impl
                deferred.setattr(impl, "topk_indices_buffer", None)
        assert selected_kv_prefill.reserve(worker, available) == runner.backing.nbytes
        assert needed <= runner._selected_kv_reserved_bytes == available - runner.backing.nbytes

    monkeypatch.setattr(runtime, "get_kv_transfer_group", lambda: ns(connector_worker=pool))
    monkeypatch.setattr(runtime, "bind_default_gva_exporter", lambda _: Mock())
    runner.kv_connector = Mock()
    selected_kv_prefill.start(runner)
    raises(RuntimeError, "started exactly once", selected_kv_prefill.start, runner)
    rt = pool.selected_kv_runtime
    assert rt.max_topk_width == 32 and rt.capacity == workspace.union_capacity
    assert pool._make_layerwise_full_key(0, "abc") == f"glm@pp{rank}@abc@0"
    assert [(e.layer_name, e.local_layer, e.layer_idx_in_group) for e in rt.entries] == [
        (ml(start + i), i, i) for i in range(len(owners))
    ]
    assert rt.entries[0].src_offsets == (0,)
    assert set(rt._followers) == {ml(start + i) for i in range(len(owners) - 1) if owners[i] == owners[i + 1]}
    runtime.stop_selected_kv(runner)


@P("enabled", [True, False])
def test_pp_all_follower_stage_needs_local_indexer_only_when_selected(monkeypatch, enabled):
    runner = ct.registered_pp_sfa(monkeypatch, partition="4,4", pattern="FSSFSSSS", selected=enabled)
    worker, _ = _budget_worker(monkeypatch, runner.specs, runner=runner)
    if enabled:
        with pytest.raises(ValueError, match="cacheable SFA indexer"):
            selected_kv_prefill.reserve(worker, 1 << 30)
        with pytest.raises(ValueError, match="cacheable SFA indexer"):
            spec.discover_selected_main_entries(runner, runner.worker, runner.kv_cache_config)
    else:
        assert type(runner.worker) is LayerwiseKVPoolWorker
        assert selected_kv_prefill.reserve(worker, 1 << 30) == 1 << 30
        selected_kv_prefill.start(runner)
        assert not hasattr(runner, "_selected_kv_runtime")
    assert not hasattr(runner, "_selected_kv_reserved_bytes")


@P("case", ["no_rotation", "empty_group", "rank", "offset", "mapping"])
def test_pp_discovery_rejects_invalid_local_layout(monkeypatch, case):
    runner = ct.registered_pp_sfa(monkeypatch, partition="4,4,4", buffers=4 if case == "no_rotation" else 2)
    pool, cache = runner.worker, runner.kv_cache_config
    error = "PP stage"
    if case == "no_rotation":
        error = "reused SFA main"
    elif case == "empty_group":
        cache.kv_cache_groups.append(replace(cache.kv_cache_groups[0], kv_cache_specs={}))
        pool.cacheable_group_ids.append(1)
        error = "empty cacheable group"
    elif case == "rank":
        pool.pp_rank = 0
    elif case == "offset":
        pool.pp_layer_offset = 3
    else:
        pool._global_to_local_layer[4] = 1
    raises(ValueError, error, spec.discover_selected_main_entries, runner, pool, cache)


@P(
    "source,enabled",
    [(source, enabled) for source in ("explicit", "profiled", "fractional") for enabled in (False, True)]
    + [("unscaled_fractional", True)],
)
def test_worker_reserves_after_pool_scaling(monkeypatch, patched_npu_env, source, enabled):
    unscaled = source == "unscaled_fractional"
    layers = {ml(i): ct.sfa_spec() for i in range(4 if unscaled else 1)}
    if not unscaled:
        layers[ml(1, "mamba")] = MambaSpec(shapes=((2, 4),), dtypes=(torch.float32,), block_size=128)
    w, (_, _, _, page) = _budget_worker(monkeypatch, layers)
    phys = 1 << 30
    available = phys + 0.75 if source.endswith("fractional") else phys
    w.cache_config.kv_cache_memory_bytes = phys if source == "explicit" else None
    w._selected_kv, mp = selected_kv_prefill.SelectedKVController(w) if enabled else None, monkeypatch.setattr
    mp(worker_module, "maybe_apply_startup_plan", Mock())
    mp(w, "_apply_kv_offload_decode_memory_constraints", lambda s: s)
    mp(worker_module, "set_current_vllm_config", lambda _: nullcontext())
    if source != "explicit":
        w.device, w.requested_memory, w.model_runner.model_memory_usage = "npu:0", available + 3500, 500
        prof = ns(
            non_torch_increase=1000,
            torch_peak_increase=2000,
            total_consumed=1500,
            non_kv_cache_memory=3500,
            before_profile=ns(torch_peak=500),
            after_profile=ns(free_memory=phys, torch_allocated=500),
        )
        mp(worker_module, "memory_profiling", lambda *a, **kw: nullcontext(prof))
        mp(torch.npu, "memory_stats", lambda _: {"allocated_bytes.all.peak": 2500})
    scaled = w._scale_kv_cache_memory_for_multi_group(available)
    assert scaled == available if unscaled else 0 < scaled < phys
    budget = w.determine_available_memory()
    assert type(budget) is int and w.available_kv_cache_memory_bytes == budget
    if not enabled:
        assert budget == scaled
        return
    fixed, mr = spec.SelectedWorkspaceSpec.from_bounds(32, 4, 16384).fixed_bytes, w.model_runner
    assert mr._selected_kv_reserved_bytes == int(scaled) - budget == (int(scaled) // page - budget // page) * page
    assert mr._selected_kv_reserved_bytes >= fixed + 16 * (budget // page)
    frac = spec.reserve_selected_kv_workspace(w, int(scaled) + 0.75)
    assert type(frac) is int and frac == budget


def _check_workspace_boundary(worker, page, fixed):
    reserve = partial(spec.reserve_selected_kv_workspace, worker)
    bnd = ((fixed + 16 + page - 1) // page) * page
    raises(ValueError, "Insufficient memory", reserve, bnd + page - 1)
    assert reserve(bnd + page) == page
    blocks = (bnd - fixed) // 16
    for extra in (0, page - 1, page, 2 * page - 1):
        assert reserve(bnd + blocks * page + extra) == blocks * page + extra % page
        assert worker.model_runner._selected_kv_reserved_bytes == bnd + extra // page * page


def test_native_pool_retains_partial_page_at_workspace_boundary(monkeypatch, patched_npu_env):
    main = ct.sfa_spec()
    worker, _ = _budget_worker(monkeypatch, {ml(0): main})
    builder = "vllm.v1.core.kv_cache_config_builder.get_kv_cache_config_builder"
    monkeypatch.setattr(builder, lambda _: DefaultKVCacheConfigBuilder())
    fixed = spec.SelectedWorkspaceSpec.from_bounds(32, 4, 16384).fixed_bytes
    _check_workspace_boundary(worker, main.page_size_bytes, fixed)


@P("block,rows,width,cap", [(256, 256, 2048, 16384), (384, 128, 128, 128), (512, 256, 257, 384)])
def test_reservation_covers_actual_aligned_pool_and_runtime(monkeypatch, patched_npu_env, block, rows, width, cap):
    main, bounds = ct.sfa_spec(block), (1, 1, 1024) if block > rows else (32, 4, 16384)
    worker, info = _budget_worker(monkeypatch, {ml(i): main for i in range(4)}, width=width, bounds=bounds)
    cfg, builder, groups, page = info
    fixed = spec.SelectedWorkspaceSpec.from_bounds(*bounds, topk_width=width).fixed_bytes
    _check_workspace_boundary(worker, page, fixed)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(attn_utils, "create_kv_cache_runtime_views", lambda _, buf, *args: {"pool": buf})
    kl, cp, ly = cfg.cache_config.get_resolved_kv_cache_layout(), ct.cache_planner, ct.layerwise_cache_layout
    available = 10 << 20
    budget = spec.reserve_selected_kv_workspace(worker, available)
    blocks = budget // page
    cache = torch.empty(blocks * (block // rows), rows, 1, 656, dtype=i8)
    e = [ct.entry(ml(0), rows, block // rows, (cache,), (0,), (656,))]
    rt = ct.make_rt(ct.make_worker_stub(blocks, 4, None), e, bounds=bounds, max_topk_width=width)
    ws = sum(t.nbytes for t in (*rt.scratch, *rt.outputs, *(x for s in rt._ring for x in (s.dev_meta, s.dev_bases))))
    assert rt.capacity == cap and type(budget) is int
    assert worker.model_runner._selected_kv_reserved_bytes == available - budget == (available // page - blocks) * page
    allocs = []
    for count in (blocks, available // page):
        c = builder.get_kv_cache_config_from_groups(cfg, groups, num_blocks=count)
        p = ly.apply_layerwise_kv_cache_plan(c, cfg.kv_transfer_config, cp.plan_layerwise_cache_reuse(c, cfg))
        v = attn_utils.unified_allocate_kv_cache(p, torch.device("cpu"), kl, [], attn_groups=[], shared_layers={})
        allocs.append(v["pool"].untyped_storage().nbytes())
    assert ws <= worker.model_runner._selected_kv_reserved_bytes < ws + page + 16 and allocs[0] + ws <= allocs[1]
    rt.close()


def test_reservation_rejects_empty_pool_kpool_only_and_wrong_device(monkeypatch, patched_npu_env):
    layers: dict[str, KVCacheSpec] = {}
    worker, _ = _budget_worker(monkeypatch, layers)
    reserve = partial(spec.reserve_selected_kv_workspace, worker, 1 << 30)
    raises(ValueError, "non-empty KV cache specs", reserve)
    layers[ml(0)] = ct.sfa_spec()
    with patch("vllm.v1.core.kv_cache_planning._pool_bytes_per_block_from_builder", return_value=0):
        raises(ValueError, "positive KV cache pool bytes", reserve)
    kw = dict(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, model_version="glm5_next")
    for cls, ratio in ((ct.kci.AscendIndexerKPoolSpec, 4), (ct.kci.AscendMLAAttentionSpec, 16)):
        layers[INDEXER] = cls(tokens_per_state=ratio, **kw)
        raises(ValueError, "GLM-5.3.*KPool", reserve)
    layers[ml(1, "indexer.k_cache")] = ct.c8_indexer_spec()
    spec._validate_selected_indexers(worker.get_kv_cache_layer_configs())
    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    a2 = hardware_profile.get_hardware_profile(AscendDeviceType.A2)
    monkeypatch.setattr(hardware_profile, "get_current_hardware_profile", lambda: a2)
    raises(ValueError, "A3 build", reserve)
    assert not hasattr(worker.model_runner, "_selected_kv_reserved_bytes")


def test_same_width_selectors_distinguish_patterns_and_snapshot_step_rows():
    native = ct.make_shared(np.array([9, 4]), np.array([GVA, GVA + 4096]))
    masks = _planner(ct.make_worker_stub(10, 3, native), (0, 0, 1)).main_col_masks
    drop = np.array([True, False])
    selected = store.SelectedBlockData.with_omission(native, drop, dict(masks))
    first = selected.transfer_columns(0, 2)
    assert first is not None and selected.transfer_columns(1, 2) is first
    assert all(index is not None and not index.flags.writeable for index in first)
    drop[:] = [False, True]
    later = store.SelectedBlockData.with_omission(native, drop, masks)
    t0, t1 = later.transfer_columns, selected.transfer_columns
    assert later.column_masks is masks
    assert list(zip(*t0(0, 2))) == [(0, 0), (0, 1), (1, 1)] and list(zip(*t0(2, 2))) == [(0, 0), (0, 1), (1, 0)]
    assert list(zip(*t1(0, 2))) == [(0, 1), (1, 0), (1, 1)] and list(zip(*t1(2, 2))) == [(0, 0), (1, 0), (1, 1)]
    raises(ValueError, "already", store.SelectedBlockData.with_omission, selected, drop, masks)
    raises(ValueError, "shape mismatch", store.SelectedBlockData.with_omission, native, drop[:1], masks)
    raises(ValueError, "shape mismatch", selected.transfer_columns, 0, 3)


def _planner(worker, columns=(0,), *, ratio=0.01, history=0):
    t = (torch.empty(1),)
    e = [replace(ct.entry(ml(i), 128, 1, t, (0,), (4,), lid=i), col_indices=(c,)) for i, c in enumerate(columns)]
    masks = plan.build_main_col_masks(worker.kv_recv_thread.group_builders[0], e)
    return plan.StepPlanner(tuple(e), masks, spec.SelectedWorkspaceSpec.from_bounds(8192, 4), 65536, ratio, history)


def test_ratio_is_inclusive_and_minimum_history_is_exclusive():
    ids = np.arange(1, 8194, dtype=np.int64)
    gvas = GVA + ids * 65536
    worker, leased = ct.make_worker_stub(8194, 1, ct.make_shared(ids, gvas)), dict.fromkeys(map(int, gvas), 65536)
    cases = [(69300, 700, 0.01, True), (69299, 701, 0.01, False), (65536, 1, 0.01, False), (65537, 1, 0.01, True)]
    cases += [(1048576, 1, 0.01, True), (1048577, 1, 0.01, False), (69999, 1, 0.0, False), (66000, 4000, 1.0, True)]
    for history, query, ratio, selected in cases:
        inp = ct.make_inputs((ct.make_req("r", history, query, ids, gvas), query))
        s = _planner(worker, ratio=ratio, history=65536).prepare(*inp, worker, leased, lambda g, *_: g)
        assert (s is not None) is selected
        if selected:
            assert (s.host.histories, s.host.queries) == ([history], [query])


_MIXED = [("aliased_source", [1, 9, 10]), ("missing_mapping", [1]), ("load_offset", [1]), ("short_lease", [1])]
_MIXED += [("short_tail", [9, 10]), ("saved_alias", [1, 10]), ("all_protected", []), ("missing_decode", [])]
_MIXED += [("conflicting_source", []), ("duplicate_group", []), ("missing_tail", []), ("wrong_source", [])]


@P("case,expected", _MIXED)
def test_mixed_batch_omits_only_exclusive_history_and_falls_back_per_request(case, expected):
    pages, gvas = np.array([1, 2, 3, 4, 6, 9, 10, 21]), GVA + np.arange(22) * 65536
    gvas[9] = gvas[1]
    native = ct.make_shared(pages, gvas[pages])
    saved = {"saved_alias": [4, 6, 9], "all_protected": [1, 4, 6, 9, 10]}.get(case, [4, 6])
    worker = ct.make_worker_stub(32, 3, native, ct.make_shared(np.array(saved), gvas[saved]))
    dense = ct.make_req("dense", 128, 4, [3, 5], [gvas[3]])
    a = ct.make_req("a", 639, 5, [1, 2, 3, 4, 21, 8], [*gvas[1:5], 0], partial=[gvas[21]], other_groups=[[2]])
    b = ct.make_req("b", 256, 1, [9, 10, 11], gvas[9:11], vllm_cached_tokens=128)
    protected = ct.make_req("saved", 128, 1, [6, 7], [gvas[6]])
    scheduler, batch = ct.make_inputs((dense, 4), (a, 5), (b, 1), (protected, 1))
    loads, ranges = worker.layer_load_tasks, [ct.lw_meta.LayerBlockRange(a, 0, 4), ct.lw_meta.LayerBlockRange(b, 0, 2)]
    t0 = loads[1][0]
    other = ct.make_task(1, ct.make_shared(pages[1:2], gvas[2:3]), [ct.lw_meta.LayerBlockRange(a, 0, 1)], group_id=1)
    t0.block_ranges = ranges
    loads[1].append(other)
    leased = dict.fromkeys(map(int, gvas), 65536)
    if case == "missing_decode":
        batch.prefill_len_np[0] = 128
        scheduler.kv_connector_metadata.metadata[0].requests.remove(dense)
    elif case in ("short_tail", "short_lease"):
        leased[int(gvas[21 if case == "short_tail" else 10])] -= 1
    elif case == "conflicting_source":
        protected.transfer.block_ids_by_group_np[0][0] = 4
    elif case == "duplicate_group":
        loads[1].append(ct.make_task(1, native, ranges))
    elif case == "missing_tail":
        t0.shared_block_data = ct.make_shared(pages[:-1], gvas[pages[:-1]])
    elif case == "wrong_source":
        t0.shared_block_data = ct.make_shared(pages, gvas[pages[::-1]])
    elif case == "load_offset":
        b.transfer.load_gva_block_offset = 1

    def export(addresses, sizes, span, allow_unmapped):
        assert span == 65536 and allow_unmapped and (sizes == span).all()
        assert addresses.tolist() == gvas[[1] if case in ("short_lease", "load_offset") else [1, 10]].tolist()
        mapped = addresses + np.uint64(128)
        if case == "missing_mapping":
            mapped[-1] = 0
        return mapped

    step = _planner(worker, (0, 0)).prepare(scheduler, batch, worker, leased, export)
    assert worker.layer_load_tasks is loads and loads[0][0].shared_block_data is native
    assert a.transfer.load_block_gvas_by_group_np[0][-1] == 0
    if not expected:
        assert step is None
        return
    requests = {1: (1, 639, 4, 5), 10: (2, 256, 9, 1)}
    included = [row for page, row in requests.items() if page in expected]
    h_exp = [list(col) for col in zip(*included)]
    assert step.ids.tolist() == expected and step.va_addrs.tolist() == (gvas[expected] + 128).tolist()
    assert step.domain == (22 if 1 in expected else 11)
    assert step.host == plan.HostRequests(*h_exp, 11, 5 if 1 in expected else 2)
    first, untouched = step.loads[1]
    assert first.block_ranges is ranges and untouched is other and step.loads[2] is loads[2]
    for layer in (0, 1):
        tr = step.loads[layer][0].shared_block_data
        assert tr.block_mask.tolist() == [p in expected for p in pages] and tr.column_masks[layer] == bytes([1, 0])


@pytest.fixture
def grouped_worker(monkeypatch, patched_npu_env):
    monkeypatch.setattr(attention_fence, "_attention_load_gate", None)
    indexer, swa = ml(1, "indexer.k_cache"), ml(1, "swa_cache")
    cache = ct.make_kcfg(4, {ml(0): ct.sfa_spec(), ml(1): ct.sfa_spec(), indexer: ct.c8_indexer_spec()})
    swa_sp = ct._sp(ct.kci.AscendSlidingWindowMLASpec, 128, 128, i8, sliding_window=512)
    cache.kv_cache_groups.append(
        KVCacheGroup.from_layers({swa: SlidingWindowManager.layer_config(swa_sp, sliding_window=512)})
    )
    lengths = [4 * 128 * width for width in (656, 656, 128, 2, 128)]
    raw = np.empty(sum(lengths) + DEVICE_BUFFER_ALIGNMENT, dtype=np.int8)
    offset = -raw.ctypes.data % DEVICE_BUFFER_ALIGNMENT
    a, b, k, s, wv = torch.from_numpy(raw[offset : offset + sum(lengths)]).split(lengths)
    caches: dict[str, tuple[torch.Tensor, ...]] = {}
    for name, view in ((ml(0), a), (ml(1), b), (swa, wv)):
        caches[name] = (view.view(4, 128, 1, -1),)
    caches[indexer] = (k.view(4, 128, 1, 128), s.view(torch.float16).view(4, 128, 1, 1))
    w = ct.make_pool_worker(num_layers=2, cache=cache, caches=caches, cache_coordinator=None)
    w.attach_selected_kv_runtime(Mock(is_unsynced=False, take_step_fence=Mock(return_value=(True, None))))
    w.m_store.batch_add_lease.side_effect = lambda keys, ttl: [0] * len(keys)
    return w


_info = lambda address, size=1 << 20: ns(size=lambda: size, gva_list=lambda: [0, address])


@P("private", [False, True])
@P("alias", [None, "large-first", "small-first"])
def test_short_group_extent_rejects_only_affected_request_before_publication(grouped_worker, private, alias):
    worker = grouped_worker
    worker.layerwise_offload, worker._reused_layers_by_group = private, {0: {0, 1}, 1: {1}}
    reqs = []
    for name, page in (("bad", 2), ("good", 3)):
        ids = [[1, page], [1, page]] if private else [[page], [page]]
        if private:
            worker._snapshot_keys[name] = {g: {1: f"{name}-tail-{g}"} for g in range(2)}
        hit, ls = (129, LS(0, 129, True, layerwise_previous_step=True)) if private else (128, LS(0, 128, True))
        reqs.append(RM(name, hit + 1, ids, ["shared" if private else name], load_spec=ls, ids_source=ids))
    bad, good = reqs
    main, window, addresses = 128 * (2 * 656 + 128 + 2), 128 * 128, [GVA + (i << 20) for i in range(6)]
    invalid = [_info(addresses[5] if alias else addresses[2], main if alias else main - 1), _info(addresses[3], window)]
    valid = [_info(addresses[4], main), _info(addresses[5], window)]
    requests, results = ([good, bad], [valid, invalid]) if alias == "small-first" else ([bad, good], [invalid, valid])
    backend, public = worker.m_store, [_info(g) for g in addresses[:2]]
    backend.batch_get_key_info.side_effect = [public, *results] if private else [results[0] + results[1]]
    worker.process_layer_data(requests)
    assert not worker._loads_retired and not worker._step_cancelled.is_set()
    assert worker._layer_load_aborted.is_set() is private and worker.has_preparation_load_errors()
    assert worker.get_failed_requests() == {"bad"} and not bad.load_spec.can_load
    assert bad.transfer.load_block_gvas_by_group_np is None and not bad.transfer.partial_load_gva_per_group
    tr = good.transfer
    actual = tr.partial_load_gva_per_group if private else [a[0] for a in tr.load_block_gvas_by_group_np]
    assert good.load_spec.can_load and actual == addresses[4:]
    worker.reclaim_aborted_step_leases()
    queries, rem = backend.batch_get_key_info.call_args_list, backend.batch_remove_lease.call_args_list
    assert [len(c.args[0]) for c in queries] == ([2, 2, 2] if private else [4]) and len(rem) == 1
    assert sorted(rem[0].args[0]) == sorted(k for c in queries for k in c.args[0])
    assert not worker._step_leased_gva_meta and not worker._step_load_keys


def _drive_queues(worker, metadata, layer, reads, writes):
    recv, send = worker.kv_recv_thread, worker.kv_send_thread
    recv._batch_copy, send._batch_copy, worker.num_prefetch_layers = Mock(return_value=0), Mock(return_value=0), 0
    worker._submit_ready_layer_loads()
    task, se = recv.request_queue.get_nowait(), worker.layer_save_finished_events
    assert task.layer_id == layer and all(se[i].is_set() for i in task.wait_for_save_layers)
    if not reads:
        task.load_gate = Mock()
    recv._handle_request(task)
    assert worker.layer_load_finished_events[layer].is_set() and not recv.load_disabled.is_set()
    assert reads or not task.load_gate.wait.called
    worker.wait_for_layer_load()
    with attention_fence.attention_transfer_window():
        pass
    worker.save_kv_layer(metadata)
    send._handle_request(send.request_queue.get_nowait())
    for thread, direction, exp in ((recv, 1, reads), (send, 0, writes)):
        assert thread.request_queue.unfinished_tasks == 0 and bool(exp) == thread._batch_copy.called
        if exp:
            gvas, addrs, szs, mode = thread._batch_copy.call_args.args
            assert thread._batch_copy.call_count == 1 and mode == direction
            assert gvas.dtype.kind in "iu" and list(zip(addrs, szs, gvas, strict=True)) == exp


@P("expired", [False, True])
def test_aborted_preparation_cannot_submit_until_next_dual_group_step(grouped_worker, expired):
    w, meta = grouped_worker, ACM(set())
    w.current_layer, meta.scheduler_gva_read_lease = 1, SGL(0, {"k": GVA}, float("inf"))
    raises(RuntimeError, "scheduler_gva_read_lease", w.prepare_layerwise_step, meta)
    assert w.current_layer == 1 and w._scheduler_gva_read_lease is None
    meta.scheduler_gva_read_lease = None
    w._step_cancelled.set()
    abort = lambda *a, **kw: w._step_cancelled.set()
    with patch.object(LayerwiseKVPoolWorker, "process_layer_data", abort):
        raises(RuntimeError, "load aborted", w.prepare_layerwise_step, meta)
    assert w._loads_retired and w._step_cancelled.is_set()
    raises(RuntimeError, "retired", w._submit_ready_layer_loads)
    assert not (w.kv_recv_thread.request_queue.unfinished_tasks or w.selected_kv_runtime.on_layer_load_ready.called)
    meta.add_request(RM("load", 129, r := [[1, 3], [2, 3]], [b"h"], load_spec=LS(0, 128, True), ids_source=r))
    meta.add_request(RM("save", 128, wr := [[3], [3]], [b"s"], can_save=True, ids_source=wr))
    be = w.m_store

    def lookup(keys):
        assert w._step_load_keys == set(keys) and w._step_lease_deadline is not None
        raises(RuntimeError, "retired", w._submit_ready_layer_loads)
        return [_info(GVA), _info(GVA + (1 << 20))]

    w._step_load_keys.add("previous")
    be.batch_get_key_info.side_effect, be.batch_is_exist.return_value = lookup, [0]
    be.batch_alloc.side_effect, be.batch_write_finish.return_value = [[GVA + (2 << 20)], [GVA + (3 << 20)]], [0, 0]
    w.prepare_layerwise_step(meta)
    assert not w._loads_retired and not w._step_cancelled.is_set()
    be.batch_remove_lease.assert_called_once_with(["previous"])
    leased = set(meta.requests[0].transfer.load_keys)
    assert not be.close.called and len(leased) == 2 and w._step_load_keys == leased
    assert w._step_lease_deadline is not None and w._step_leased_gva_meta == {GVA: 1 << 20, GVA + (1 << 20): 1 << 20}
    if expired:
        w._step_lease_deadline = 0.0
    cs, main, (key, sc) = w.kv_caches, 128 * 656, w.kv_caches[ml(1, "indexer.k_cache")]
    c1 = [(cs[ml(1)][0], 1, main), (key, 1, 2 * main), (sc, 1, 2 * main + 128 * 128)]
    c1.append((cs[ml(1, "swa_cache")][0], 2, 1 << 20))
    for layer, views in enumerate(([(cs[ml(0)][0], 1, 0)], c1)):
        reads = [(t[i].data_ptr(), t[i].nbytes, GVA + off) for t, i, off in views]
        writes = [(t[3].data_ptr(), t[3].nbytes, GVA + (2 << 20) + off) for t, _, off in views]
        _drive_queues(w, meta, layer, reads, writes)
    assert w.get_finished({"load"}, meta) == (set(), set())
    if expired:
        be.batch_remove_lease.assert_called_once_with(["previous"])
        assert not w.has_preparation_load_errors()
    else:
        assert be.batch_remove_lease.call_count == 2 and sorted(be.batch_remove_lease.call_args.args[0]) == sorted(
            leased
        )


@P("sel,hist,expired", [(False, 128, False), (True, 128, False), (True, 129, False), (True, 129, True)])
def test_registered_c8_queues_keep_indexer_scale_tail_and_writes(monkeypatch, patched_npu_env, sel, hist, expired):
    monkeypatch.setattr(attention_fence, "_attention_load_gate", None)
    case = ct.registered_sfa(selected=sel)
    worker, cache, be = case.worker, case.worker.kv_cache_config, case.worker.m_store
    if sel:
        monkeypatch.setattr("torch.ops._C_ascend_selected_kv_v1", MagicMock(), raising=False)
        extra = cache.kv_transfer_config.kv_connector_extra_config
        extra[ct.layerwise_cache_layout.LAYERWISE_REUSE_BACKING_BYTES] = cache.kv_cache_tensors[0].size
    with patch.object(worker.layerwise_backend, "create_scheduler_client"):
        scheduler = create_kv_pool_scheduler(worker.vllm_config, True, cache)
    tail, dst = GVA + (1 << 20), GVA + (2 << 20)
    be.batch_add_lease.return_value, be.batch_get_key_info.side_effect = [0], [[_info(GVA)], [_info(tail)]]
    be.batch_is_exist.return_value, be.batch_alloc.return_value, be.batch_write_finish.return_value = [0], [dst], [0]
    lk = scheduler.layerwise_keys
    assert lk.make_hit_check_keys(0, "abc", 1) == [worker._make_layerwise_full_key(0, "abc")] == ["glm@abc@0"]
    target, meta = hist + 1, ACM(set())
    tracker, sw = RT("r", target, [[1, 2]], prefill_end_tokens=target), RT("save", 128, [[3]], prefill_end_tokens=128)
    load = scheduler._running_load_spec(tracker, hist) if sel else LS(0, 128, True)
    req = scheduler._build_req_meta(tracker, ns(block_hashes=[b"h"]), load, [1] * target, True)
    save = scheduler._build_req_meta(sw, ns(block_hashes=[b"s"]), None, [1] * 128, False)
    meta.add_request(req)
    meta.add_request(save)
    if sel:
        entries, owners, _ = spec.discover_selected_main_entries(case, worker, cache)
        rt = ct.make_rt(worker, entries, owner_by_layer=owners, min_history_tokens=0)
        worker.attach_selected_kv_runtime(rt)
        raises(ValueError, "external slot waiters", worker.set_external_slot_release_waiter, Mock())
        if hist == 129:
            worker._snapshot_keys["r"] = {0: {1: "glm@partial@r@0@1@129@0"}}
    worker.prepare_layerwise_step(meta)
    if sel:
        output, batch = ct.make_inputs((req, 1), (save, 1))
        output.kv_connector_metadata = meta
        assert rt.bind(output, batch)
        assert rt.step.object_bases.tolist() == ([0, GVA, 0] if hist == 129 else [0, GVA])
    base, main, key, scale = case.backing.data_ptr(), 128 * 656, 128 * 128, 128 * 2
    kb, sb = base + 4 * main, base + 4 * main + 4 * key
    follower = base if sel else sb + 4 * scale
    layers = [[(base, main, 0), (kb, key, main), (sb, scale, main + key)], [(follower, main, main + key + scale)]]
    topk, bkw = torch.zeros(2, 8, dtype=i32), dict(block_table=torch.zeros(2, 2, dtype=i32), num_actual_tokens=2)
    for layer, columns in enumerate(layers):
        first_page = columns[1:] if sel else columns
        reads = [(ptr + size, size, GVA + offset) for ptr, size, offset in first_page]
        if hist == 129:
            reads.extend((ptr + 2 * size, size, tail + offset) for ptr, size, offset in columns)
        writes = [(ptr + 3 * size, size, dst + offset) for ptr, size, offset in columns]
        _drive_queues(worker, meta, layer, reads, [] if expired and layer == 1 else writes)
        if sel:
            if expired and layer == 0:
                worker._step_lease_deadline = 0.0
            e = entries[layer]
            rt.before_attention(e.layer_name, topk, e.caches, **bkw, page_rows=e.page_rows)
            rt.after_attention(e.layer_name)
            if expired:
                # The missed direct load invalidates block 1. The native sender separately
                # reports the unpublished save of block 3 when it drains the last layer.
                assert worker.get_block_ids_with_load_errors() == ({1} if layer == 0 else {3})
    if sel:
        assert req.is_last_chunk and not worker.kv_recv_thread.finished_requests
        rt.finish()
    else:
        worker.wait_for_previous_save()
    assert worker.get_finished(set(), meta) == (set(), set())
    worker.shutdown()
    if expired:
        be.batch_write_finish.assert_not_called()
        be.batch_remove_lease.assert_not_called()
        return
    be.batch_write_finish.assert_called_once_with(save.transfer.save_keys, [0])
    rem = be.batch_remove_lease.call_args_list
    assert len(rem) == 1 and sorted(rem[0].args[0]) == sorted(req.transfer.load_keys) and be.close.called


def test_register_kv_caches_is_one_shot_before_startup():
    case = ct.registered_sfa()
    case.worker.register_kv_caches(case.caches)
    assert case.worker.selected_kv_runtime is None
    changed = case.caches | {ml(0): (case.caches[ml(0)][0].clone(),)}
    raises(RuntimeError, "binds KV cache tensors once", case.worker.register_kv_caches, changed)


def test_process_layer_data_rejects_first_layer_prefetch():
    worker = ct.make_pool_worker()
    raises(ValueError, "first-layer prefetch", worker.process_layer_data, [], prefetch_first_layer=True)


@P(
    "grouped,case",
    [(True, "idle"), (False, "native"), (True, "timeout"), (False, "sync"), (True, "ec"), (False, "profiler")],
)
def test_shutdown_retains_owners_until_join_and_sync(monkeypatch, patched_npu_env, grouped, case):
    w, (pool, rt, _) = object.__new__(worker_module.NPUWorker), ct.make_step()
    w._selected_kv, w._static_kernel_runtime_initialized = selected_kv_prefill.SelectedKVController(w), False
    w.elastic_ep_executor = Mock()
    err = lambda tag: RuntimeError(f"{tag} failed")
    w.profiler = Mock(shutdown=Mock(side_effect=err("profiler"))) if case == "profiler" else None
    rt._attention_bindings.append(runtime.bind_attention(impl := ct.make_sfa_impl(), ml(0), rt))
    conn = runtime.SelectedKVConnector(inner := Mock(), rt)
    runner = w.model_runner = ns(_selected_kv_runtime=rt, kv_connector=conn, shutdown=Mock())
    pool._step_load_keys = set() if case == "idle" else {"native"}
    mp = monkeypatch.setattr
    kv_shutdown = pool.shutdown if grouped else Mock()
    mp("vllm.distributed.kv_transfer.ensure_kv_transfer_shutdown", kv_shutdown)
    mp(worker_module.gpu_worker, "ensure_kv_transfer_shutdown", kv_shutdown)
    mp(worker_module.gpu_worker, "ensure_ec_transfer_shutdown", Mock(side_effect=err("ec") if case == "ec" else None))
    recv = pool.kv_recv_thread = MagicMock(is_alive=MagicMock(side_effect=[True, case == "timeout"]))
    order: list[str] = []

    def check_owners():
        assert runner._selected_kv_runtime is pool.selected_kv_runtime is rt and rt.scratch
        assert impl._selected_kv_binding.runtime is rt and type(runner.kv_connector) is runtime.SelectedKVConnector
        assert not (pool.m_store.batch_remove_lease.called or pool.m_store.close.called or runner.shutdown.called)

    def on(ev, timeout=None):
        check_owners()
        order.append(ev)
        if ev == "join":
            assert 0 <= timeout <= 5
        elif case == "sync":
            raise err("sync")

    recv.join.side_effect = partial(on, "join")
    patched_npu_env.sync.side_effect = partial(on, "sync")
    success = case in ("idle", "native")
    fail = "did not exit" if case == "timeout" else f"{case} failed"
    with nullcontext() if success else pytest.raises(RuntimeError, match=fail):
        w.shutdown()
    assert runner.shutdown.call_count == int(success)
    if case in ("timeout", "sync"):
        raises(RuntimeError, "unsynchronized", w.shutdown)
        check_owners()
        assert rt.is_unsynced and pool._step_load_keys == {"native"}
    else:
        assert runner._selected_kv_runtime is pool.selected_kv_runtime is None
        assert not rt.scratch and impl._selected_kv_binding is None and runner.kv_connector is inner
        assert pool.m_store.batch_remove_lease.call_args_list == ([] if case == "idle" else [call(["native"])])
        pool.m_store.close.assert_called_once()
    assert order == (["join"] if case == "timeout" else ["join", "sync"])


def test_preparation_soft_errors_and_unretired_state_separation(grouped_worker):
    w = grouped_worker
    w.selected_kv_runtime.has_unretired_step = False
    assert not w.has_preparation_load_errors() and not w._has_unretired_step()
    signals = [
        (lambda: w._invalid_block_ids.add(1), w._invalid_block_ids.clear),
        (lambda: w._failed_requests.add("bad"), w._failed_requests.clear),
        (w._save_disabled.set, w._save_disabled.clear),
        (w._layer_load_aborted.set, w._layer_load_aborted.clear),
        (w.kv_recv_thread.load_disabled.set, w.kv_recv_thread.load_disabled.clear),
    ]
    for trigger, clear in signals:
        trigger()
        assert w.has_preparation_load_errors() and not w._has_unretired_step()
        clear()
        assert not w.has_preparation_load_errors()

    w._layer_load_aborted.set()
    with patch.object(w, "reclaim_aborted_step_leases") as reclaim:
        w.wait_for_previous_save()
    reclaim.assert_not_called()

    w._layer_load_aborted.clear()
    w._step_cancelled.set()
    assert not w.has_preparation_load_errors() and w._has_unretired_step()
    with patch.object(w, "reclaim_aborted_step_leases", wraps=w.reclaim_aborted_step_leases) as reclaim:
        w.wait_for_previous_save()
    reclaim.assert_called_once_with()

    w.kv_recv_thread._fatal_error = RuntimeError("fatal")
    assert not w.has_preparation_load_errors()


def test_selected_recv_thread_put_only_isolation_and_monotonic_suffix(grouped_worker):
    w = grouped_worker
    builder = w.kv_recv_thread.group_builders[0]
    recv = store.SelectedLayerRecvingThread(
        MagicMock(),
        w.token_database,
        128,
        0,
        1,
        builder.page_size_bytes,
        threading.Event(),
        [threading.Event() for _ in range(3)],
        [threading.Event() for _ in range(3)],
        [ct.FakeEvent() for _ in range(3)],
        3,
        group_builders=[builder],
        load_abort_event=w._layer_load_aborted,
    )
    recv.check_step = lambda *_: None
    recv._step_cancelled = threading.Event()
    recv.save_disabled = save_disabled = threading.Event()
    assert not recv._cancelled() and not recv.layer_load_failed(0)

    save_disabled.set()
    recv._load_abort_event.set()
    assert not recv._cancelled()

    req = RM("r", 129, [[1], [1]], [b"k"], load_spec=LS(0, 128, True), ids_source=[[1], [1]])
    shared = ct.make_shared(np.array([1]), np.array([GVA], dtype=np.uint64))
    t0 = ct.lw_meta.LayerLoadTask([], [ct.make_task(0, shared, [ct.lw_meta.LayerBlockRange(req, 0, 1)])], 0)
    t1 = ct.lw_meta.LayerLoadTask([], [ct.make_task(1, shared, [ct.lw_meta.LayerBlockRange(req, 0, 1)])], 1)
    recv._batch_copy = Mock(side_effect=[0, -1])
    recv.request_queue.put(t0)
    recv._handle_request(recv.request_queue.get_nowait())
    assert recv._batch_copy.call_count == 1 and not recv.load_disabled.is_set() and not recv.layer_load_failed(0)

    recv.request_queue.put(t1)
    recv._handle_request(recv.request_queue.get_nowait())
    assert recv._batch_copy.call_count == 2 and recv.load_disabled.is_set()
    assert [recv.layer_load_failed(i) for i in range(4)] == [False, True, True, True]

    recv._step_cancelled.set()
    assert recv._cancelled()
    recv.reset_step_state()
    assert not recv._step_cancelled.is_set() and not any(recv.layer_load_failed(i) for i in range(4))


def test_ineligible_step_preserves_non_raising_policy_and_runs_native_loads(patched_npu_env, monkeypatch):
    monkeypatch.setattr(attention_fence, "_attention_load_gate", None)
    case = ct.registered_sfa(selected=True)
    w, cache, be = case.worker, case.worker.kv_cache_config, case.worker.m_store
    entries, owners, _ = spec.discover_selected_main_entries(case, w, cache)
    rt = ct.make_rt(w, entries, owner_by_layer=owners, min_history_tokens=1024)
    w.attach_selected_kv_runtime(rt)
    w.layerwise_offload = True
    w.m_store.batch_add_lease.side_effect = lambda keys, ttl: [0] * len(keys)

    bad = RM("bad", 129, [[1]], [b"b"], load_spec=LS(0, 128, True), ids_source=[[1]])
    good = RM("good", 129, [[2]], [b"g"], load_spec=LS(0, 128, True), ids_source=[[2]])
    be.batch_get_key_info.return_value = [_info(GVA, 1), _info(GVA + (1 << 20), 1 << 20)]
    meta = ACM(set())
    meta.add_request(bad)
    meta.add_request(good)

    w.prepare_layerwise_step(meta)
    assert w._layer_load_aborted.is_set() and not w._step_cancelled.is_set() and w.has_preparation_load_errors()
    assert not rt.bind(*ct.make_inputs((good, 1))) and rt.step is None

    recv = w.kv_recv_thread
    recv._batch_copy = Mock(return_value=0)
    w.num_prefetch_layers = 0
    w._submit_ready_layer_loads()
    recv._handle_request(recv.request_queue.get_nowait())
    w.wait_for_layer_load()
    assert recv._batch_copy.call_count == 1 and w._layer_load_aborted.is_set() and not w._step_cancelled.is_set()
    rt.finish()
    assert w.get_finished(set(), meta) == (set(), set())
    assert not w._has_unretired_step() and be.batch_remove_lease.called
    rt.close()

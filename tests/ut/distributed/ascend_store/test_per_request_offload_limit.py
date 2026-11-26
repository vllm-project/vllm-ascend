# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.core import block_pool
from vllm.v1.core import kv_cache_utils as kv_utils
from vllm.v1.core.sched import output as sched_out

from tests.ut.distributed.ascend_store import test_request_lifecycle as lc
from tests.ut.distributed.ascend_store.test_request_lifecycle import devices_and_store  # noqa: F401
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import metadata as md_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_scheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import layerwise_cache_layout as lw_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_scheduler as lw_sched

PKG = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"
pytestmark = pytest.mark.usefixtures("devices_and_store")


def _cfg(backend="cpu", kv_role="kv_both", bs=128, pmu=None, extra_groups=(), extra=None):
    kv_cfg = lc.KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role=kv_role,
        kv_connector_module_path=f"{PKG}.ascend_store_connector",
        kv_connector_extra_config={"backend": backend, "lookup_rpc_port": "0", **(extra or {})},
    )
    cfg = lc.create_vllm_config(max_num_batched_tokens=2048, block_size=bs, kv_transfer_config=kv_cfg)
    cfg.cache_config.num_gpu_blocks, cfg.cache_config.prefix_match_unit = 32, pmu
    cfg.cache_config.prefix_cache_retention_interval = None
    attn = lc.FullAttentionSpec(block_size=bs, num_kv_heads=1, head_size=16, dtype=torch.float16)
    groups = [lc.KVCacheGroupSpec(["model.layers.0.kv"], attn), *extra_groups]
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = len(groups) <= 1
    plan = lc.KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
    plan.kv_transfer_config = kv_cfg
    return cfg, lc.make_resolved_cache_config(cfg, plan)


def _req(rid, toks, cap=..., hash_bs=128):
    extra = None if cap is ... else {"kv_transfer_params": {"max_offload_tokens": cap}}
    sp = lc.SamplingParams(max_tokens=2, extra_args=extra)
    bh = kv_utils.get_request_block_hasher(hash_bs, lc.sha256)
    return lc.Request(rid, list(toks), sp, pooling_params=None, block_hasher=bh)


def _md(rid, **kw):
    md = md_mod.AscendConnectorMetadata(set())
    md.add_request(md_mod.ReqMeta(rid, **kw))
    return md


def test_validation_and_req_meta_boundaries(caplog):
    """Validate param parsing and ReqMeta block rounding, zero disablement, and None default."""
    assert md_mod.get_max_offload_tokens(None) is None and md_mod.get_max_offload_tokens({}) is None
    cases = ((None, None, False), (0, 0, False), (100, 100, False), (False, None, True), (-1, None, True))
    for val, exp, warn in cases + ((1.5, None, True), ("0", None, True)):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            res = md_mod.get_max_offload_tokens({"max_offload_tokens": val})
        assert res == exp and (exp is None or type(res) is int)
        assert any("max_offload_tokens" in r.message for r in caplog.records) is warn
    hs, bids, from_tr = [f"h{i}".encode() for i in range(16)], list(range(1, 18)), md_mod.ReqMeta.from_request_tracker
    z_tr = md_mod.RequestTracker("z", 36, allocated_block_ids=[1, 2, 3], last_block_gva=4096, max_offload_tokens=0)
    assert from_tr(z_tr, 16, block_hashes=hs[:2]) is None
    z_ld = from_tr(z_tr, 16, load_spec=md_mod.LoadSpec(0, 32, True), block_hashes=hs[:2])
    assert z_ld is not None and (z_ld.can_save, z_ld.target_token_len) == (False, 36)
    for cap, exp_pre, exp_dec in ((15, 0, 0), (20, 16, 0), (100, 96, 0), (200, 128, 192), (None, 128, 208)):
        tr = md_mod.RequestTracker("c", 134, allocated_block_ids=bids, last_block_gva=4096, max_offload_tokens=cap)
        meta = from_tr(tr, 16, block_hashes=hs)
        assert (meta.token_len_chunk if meta else 0) == exp_pre
        assert meta is None or cap is None or meta.partial_block_index is None
        tr.token_len = 208
        assert (d.token_len_chunk if (d := from_tr(tr, 16, block_hashes=hs)) else 0) == exp_dec


@pytest.mark.parametrize("load_async", [False, True])
def test_real_scheduler_offload_limits_and_mixed_batch(load_async):
    """Real Scheduler + AscendStoreConnector honors caps, read invariance, mixed batches, and worker paths."""
    cfg, plan = _cfg(extra={"load_async": load_async, "save_decode_cache": True})
    bs, hs = kv_utils.resolve_kv_cache_block_sizes(plan, cfg)
    worker = lc.KVConnectorFactory.create_connector(cfg, lc.KVConnectorRole.WORKER, plan)
    raw = lc.aligned_buffer(32 * 2 * 128 * 16 * 2).view(torch.float16).view(2, 32, 128, 1, 16)
    worker.register_kv_caches({"model.layers.0.kv": (raw[0], raw[1])})
    sched = lc.Scheduler(cfg, plan, lc.StructuredOutputManager(cfg), block_size=bs, hash_block_size=hs)
    pool = worker.connector_worker

    def run(items, put_spy):
        assert sched.reset_prefix_cache()
        raw.zero_()
        put_spy.reset_mock()
        reqs = [(_req(rid, toks, cap, hs), hit) for rid, toks, cap, hit in items]
        req_map, verified = {r.request_id: r for r, _ in reqs}, set()
        for r, _ in reqs:
            sched.add_request(r)
        for _ in range(16):
            out = sched.schedule()
            worker.bind_connector_metadata(meta := out.kv_connector_metadata)
            worker.start_load_kv(SimpleNamespace() if out.total_num_scheduled_tokens else None)
            if rv := pool.kv_recv_thread:
                rv.request_queue.join()
                rv.raise_if_failed()
            loaded = {m.req_id: m for m in (meta.requests if meta else ()) if m.load_spec and m.load_spec.can_load}
            for req, hit in reqs:
                if (rid := req.request_id) not in sched.requests:
                    continue
                bids = sched.kv_cache_manager.get_blocks(rid).get_block_ids()[0]
                if hit and (rm := loaded.get(rid)) and (ls := rm.load_spec):
                    if len(req.prompt_token_ids) == hit and hit % 128 == 0:
                        assert ls.kvpool_cached_tokens == rm.target_token_len - 1
                        assert rm.max_offload_tokens != 0 or rm.token_len_chunk == 0
                    n = hit // 128
                    assert len(bids) >= n and all(b and torch.all(raw[:, b] == i + 1) for i, b in enumerate(bids[:n]))
                    verified.add(rid)
                for i, b in enumerate(bids[: req.num_computed_tokens // 128]):
                    if b and out.num_scheduled_tokens.get(rid, 0):
                        raw[:, b].fill_(i + 1)
            worker.wait_for_save()
            pool.wait_for_previous_save()
            sending, recving = worker.get_finished(out.finished_req_ids)
            res = lc.create_model_runner_output([req_map[r] for r, c in out.num_scheduled_tokens.items() if c > 0])
            res.kv_connector_output = lc.KVConnectorOutput(sending, recving, worker.build_connector_worker_meta())
            sched.update_from_output(out, res)
            worker.clear_connector_metadata()
            if not sched.requests and not sched.finished_req_ids:
                break
        assert verified == {r.request_id for r, hit in reqs if hit > 0}

    try:
        with patch.object(pool.m_store, "put", wraps=pool.m_store.put) as put_spy:
            m1 = (("m0", range(4000, 4300), 0, 0), ("mc", range(5000, 5300), 200, 0))
            m2 = (("mu", range(6000, 6300), None, 0), ("mr", range(1000, 1420), 0, 256))
            for items, exp_puts, exp_stored in (
                ((("zero", range(300), 0, 0),), 0, 0),
                ((("cap200", range(300), 200, 0),), 1, 1),
                ((("uncap", range(1000, 1300), None, 0),), 2, 3),
                ((("z-read", range(1000, 1450), 0, 256),), 0, 3),
                ((("z-full", range(1000, 1256), 0, 256),), 0, 3),
                (m1 + m2, 3, 6),
            ):
                run(items, put_spy)
                assert sum(len(c.args[0]) for c in put_spy.call_args_list) == exp_puts
                assert len(lc.MemoryBackend.payloads) == exp_stored
        lc.assert_scheduler_empty(sched)
        if not load_async:
            raw.fill_(7.0)
            bh, bp = [b"\x01" * 16, b"\x02" * 16], [md_mod.BoundaryPut(0, 1, 128), md_mod.BoundaryPut(0, 2, 256)]
            pfx = pool.token_database._get_key_prefix(0)
            for cap, idx in ((0, ()), (128, (0,)), (None, (0, 1))):
                lc.MemoryBackend.payloads.clear()
                bm = md_mod.ReqMeta("s", block_hashes=bh, boundary_puts=bp, max_offload_tokens=cap)
                assert pool.kv_send_thread._store_boundary_puts(bm)
                assert sorted(lc.MemoryBackend.payloads) == [pfx + md_mod.block_hash_to_str(bh[i]) for i in idx]
            raw.zero_()
            ls = md_mod.LoadSpec(0, 127, True)
            spec_kw = {"token_len_chunk": 0, "block_ids": [1], "block_hashes": bh[:1], "target_token_len": 131}
            pool.start_load_kv(_md("spec-hit", **spec_kw, num_prompt_tokens=128, load_spec=ls, max_offload_tokens=0))
            assert ls.token_len == 128 and torch.all(raw[:, 1] == 7.0)
            pool.dspark_prefix_cache = (dsp := MagicMock())
            for cap, exp in ((0, None), (128, 128), (None, 256)):
                dsp.reset_mock()
                worker.save_dspark_prefix(_md("d", max_offload_tokens=cap), "d", 256, {0: [1, 2]})
                assert (dsp.save.call_args.args[1] if dsp.save.called else None) == exp
        else:
            ls = md_mod.LoadSpec(0, 144, True)
            p_kw = {"token_len_chunk": 128, "block_ids": [1, 2], "target_token_len": 145, "num_prompt_tokens": 145}
            with patch.object(pool, "kv_recv_thread", MagicMock()):
                pool.start_load_kv(_md("partial-145", **p_kw, load_spec=ls))
            assert ls.token_len == 144
    finally:
        sched.shutdown()
        worker.shutdown()


def test_boundary_puts_and_layerwise_offload_fallback(caplog):
    """Fine-grained Mamba/partial-tail boundary puts and layerwise_offload fallback honor offload limits."""
    mspec = LegacyMambaSpec(shapes=((4,),), dtypes=(torch.float32,), block_size=32, mamba_cache_mode="align")
    cfg, plan = _cfg("mooncake", bs=16, pmu=8, extra_groups=(lc.KVCacheGroupSpec(["model.layers.1.mamba"], mspec),))
    with patch(f"{PKG}.backend.mooncake_backend.MooncakeBackend.create_scheduler_client"):
        sched = pool_scheduler.KVPoolScheduler(cfg, use_layerwise=False, kv_cache_config=plan)
    sched.bind_gpu_block_pool(block_pool.BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=8))
    toks, bids, m_puts = list(range(28)), ([1, 2], [3]), [(1, 3, 16), (1, 4, 24)]
    full = [(0, 1, 16), (0, 2, 24), *m_puts]
    for cap, exp_puts, exp_fin in ((0, [], False), (16, [(1, 3, 16)], False), (24, full, True), (None, full, True)):
        req = _req(rid := f"b-{cap}", toks, cap, hash_bs=8)
        sched.update_state_after_alloc(req, SimpleNamespace(get_block_ids=lambda: bids), 0)
        out = sched_out.SchedulerOutput.make_empty()
        out.preempted_req_ids, out.num_scheduled_tokens = set(), {rid: 28}
        out.scheduled_new_reqs = [sched_out.NewRequestData.from_request(req, bids, toks)]
        out.kv_connector_block_state = sched_out.KVConnectorBlockState({rid}, {rid: bids}.__getitem__, {rid: m_puts})
        b_meta = sched.build_connector_meta(out)
        assert [tuple(p) for m in b_meta.requests if m.req_id == rid for p in (m.boundary_puts or ())] == exp_puts
        sched.register_finished_partial_tail(req, bids, [(1, 3, 24)])
        assert (rid in sched._finished_partial_tail_metas) is exp_fin
        sched._finished_partial_tail_metas.clear()
    lw_ext = {"use_layerwise": True, lw_layout.LAYERWISE_REUSE_BACKING_BYTES: 4096}
    rw_cfg, rw_plan = _cfg("memcache", "kv_producer", extra=lw_ext)
    with patch(f"{PKG}.backend.memcache_backend.MemcacheBackend.create_scheduler_client"):
        rw_sched = lw_sched.LayerwiseKVPoolScheduler(rw_cfg, use_layerwise=True, kv_cache_config=rw_plan)
    with caplog.at_level(logging.WARNING):
        assert rw_sched._parse_max_offload_tokens(_req("lw-reuse", range(32), 0)) is None
    assert any("layerwise buffer reuse" in r.message for r in caplog.records)

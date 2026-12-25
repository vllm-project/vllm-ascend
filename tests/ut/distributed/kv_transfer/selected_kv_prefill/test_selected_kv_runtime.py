# SPDX-License-Identifier: Apache-2.0
import gc
import threading
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from unittest.mock import MagicMock, call, create_autospec, patch

import numpy as np
import pytest
import torch
from pydantic import TypeAdapter
from vllm.v1.worker.gpu.kv_connector import KVConnector

from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as ct
from tests.ut.distributed.kv_transfer.selected_kv_prefill._helpers import npu_fixture as npu_fixture
from tests.ut.distributed.kv_transfer.selected_kv_prefill._helpers import sim_fixture as sim_fixture
from vllm_ascend.attention import sfa_v1
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import attention_fence
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerBlockRange
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import gva
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import plan, runtime, spec, store
from vllm_ascend.worker.v2 import pp_transport

ns, ml, i8, i32 = ct.ns, ct.ml, torch.int8, torch.int32
P, R, RE = pytest.mark.parametrize, ct.raises, partial(ct.raises, RuntimeError)
LEASE_TTL, _EMPTY = gva.LAYERWISE_READ_LEASE_TTL_MS / 1000, AscendConnectorMetadata(set())
_t12, _nop = (lambda: torch.tensor([[1, 2]], dtype=i32)), (lambda *a: None)
_reader = lambda: MagicMock(is_unsynced=False, take_step_fence=MagicMock(return_value=(True, None)))
_info = lambda addr=ct.HI_GVA, size=4096: ns(size=lambda: size, gva_list=lambda: [addr])
_DECLINED = ["batch", "unmapped", "truncated", "export_error", "invalid_blocks", "columns", "unleased", "no_deadline"]
_SDMA = [("native", "expired"), ("native", "expired_fail"), ("gate", "expired"), ("reuse", "expired_fail")]
_SDMA += [("gate", "stale"), ("gate", "retired"), ("gate", "abort"), ("queued", "stop")]
_SDMA += [("reuse", "stop"), ("copy", "abort"), ("disabled", "abort"), ("disabled", "failed")]


def _attend(rt, layer=0, topk=None, table=None, *, tokens=None):
    e, tk = rt.entries[layer], torch.zeros(1, 8, dtype=i32) if topk is None else topk
    bt, nt = torch.zeros(1, 2, dtype=i32) if table is None else table, tk.shape[0] if tokens is None else tokens
    rt.before_attention(e.layer_name, tk, e.caches, block_table=bt, num_actual_tokens=nt, page_rows=e.page_rows)
    rt.after_attention(e.layer_name)


def _row_matches(cache, pool, page, row, offset, width):
    s = offset + row * width
    return torch.equal(cache[page, row, 0].view(i8), torch.from_numpy(pool[page, s : s + width].view(np.int8)))


def test_mixed_batch_strided_pages_save_conflict_and_partial_domain(sim_env):
    ops, lib, _ = sim_env
    raw, size = torch.full((96, stride := 128 * 592), 0x2D, dtype=i8), 2048 + 512 * 528 + 256
    exp, cache = raw.clone(), raw.as_strided((96, 128, 1, 528), (stride, 528, 528, 1))
    pool, gvas, export = ct.register_sim_pool(ops, lib, 24, size, mapped_pages=range(20))
    loads = [1, 2, 3, 4, 5, 6, 7, 9, 10, 14, 15, 18, 19, 20]
    w = ct.sh_worker(24, 1, gvas, size, loads, save_shared=ct.make_shared(np.array([2, 18]), gvas[[2, 18]]))
    w._step_lease_deadline = float("inf")
    w.layer_load_tasks[0].append(other := ct.make_task(0, ct.make_shared(np.array([12]), gvas[[12]]), [], group_id=1))
    e0 = ct.entry(ml(0), 128, 4, (cache,), (2048,), (528,), (stride,))
    rt = ct.make_rt(w, [e0], exporter=export, bounds=(16, 4, 8192), max_topk_width=2051, min_history_tokens=512)
    bs = [("selected", 4096, 2, [1, 2, 3, 4, 5, 6, 7, 9, 8], 12), ("dense", 256, 2, [10, 11], 13)]
    bs += [("tail", 1536, 1, [14, 15, 18, 16], 17), ("remote", 1024, 2, [19, 20, 21], 22)]
    reqs = [(ct.make_req(n, h, q, ps, gvas[ps[:-1]], other_groups=[[og]]), q) for n, h, q, ps, og in bs]
    table, topk = torch.zeros(4, 40, dtype=i32), torch.full((7, 2064), -2, dtype=i32)[:, :2051].fill_(-1)
    for i, (_, _, _, ps, _) in enumerate(bs):
        table[i, : len(ps) * 4] = torch.tensor([p * 4 + j for p in ps for j in range(4)])
    topk[0, :3], topk[1, 2050] = torch.tensor([5, 513, 3585]), 4095
    topk[2, 0], topk[4, :3], topk[5:, :2] = 17, torch.tensor([23, 1023, 1535]), torch.tensor([0, 512])
    assert rt.bind(*ct.make_inputs(*reqs))
    _attend(rt, topk=topk, table=table)
    rt.finish()
    m = w.layer_load_tasks[0][0].shared_block_data.block_mask.tolist()
    assert lib.sim.union_launches == lib.sim.copy_launches == 1 and not lib.sim.trap_count
    assert w.layer_load_tasks[0][1] is other and m == [p not in {2, 10, 18, 19, 20} for p in loads]
    for p, tok in ((1, 5), (9, 1), (9, 511), (14, 23), (15, 511)):
        s, d = 2048 + tok * 528, tok % 128 * 528
        exp[p * 4 + tok // 128, d : d + 528] = torch.from_numpy(pool[p, s : s + 528].view(np.int8))
    assert torch.equal(raw, exp)
    rt.close()


@P("num_slots", [1, 2])
def test_three_steps_share_topk_and_rotate_slots(sim_env, monkeypatch, num_slots):
    ops, lib, env = sim_env
    st = 128 * 656
    pool, gvas, export = ct.register_sim_pool(ops, lib, 4, 3 * st)
    slots = [torch.zeros(4, 128, 1, 656, dtype=i8) for _ in range(num_slots)]
    entries = [ct.entry(ml(i), 128, 1, (slots[i % num_slots],), (i * st,), (656,), lid=i) for i in range(3)]
    w, rc, wt = ct.sh_worker(4, 3, gvas, 3 * st, [1, 2]), "record", "wait"
    w._step_lease_deadline = float("inf")
    rt, table = ct.make_rt(w, entries, exporter=export), _t12()
    req, native, log = ct.make_req("rot", 256, 2, [1, 2, 3], gvas[[1, 2]]), w.layer_load_tasks, env.event_log
    cp, cs, h2d = env.compute_stream.npu_stream, rt._copy_stream.npu_stream, rt._h2d_stream.npu_stream

    def trace_op(op, label, *args):
        log.append((torch.npu.current_stream().npu_stream, label, None))
        return op(*args)

    for name, lbl in (("selected_kv_union_plan", "union"), ("selected_kv_inplace_copy", "copy")):
        monkeypatch.setattr(ops, name, partial(trace_op, getattr(ops, name), lbl))
    rings: list[runtime._RingSlot] = []
    for step in range(3):
        w.next_layer_to_submit, w.layer_load_tasks = 0, native
        log.clear()
        rt.begin_step()
        assert rt.bind(*ct.make_inputs((req, 2)))
        w.next_layer_to_submit = 3
        w.layer_load_finished_events[1].set()
        ring, topk = rt.step.ring, torch.full((2, 2048), -1, dtype=i32)
        if step == 2:
            assert ring is rings[0] and ring.ddr_done.synchronized == 1
        if step == 1 and num_slots == 2:
            w.layer_load_finished_events[1].clear()
            rt.on_layer_load_ready(1)
        topk[0, 0] = 5 + step
        if step == 1:
            topk[0, 1] = 135
            topk = topk.unsqueeze(1)
        exp = [(h2d, rc, ring.h2d_ev), (cp, wt, ring.h2d_ev)]
        if rings:
            exp.append((cp, wt, rings[-1].compute_done))
        exp += [(cp, "union", None), (cp, "copy", None)]
        for layer, e in enumerate(entries):
            if layer:
                done, copied = ring.attn_evs[ml(layer - 1)], ring.main_evs[ml(layer)]
                assert ((cs, rc, copied) in log) == (layer == 1 and num_slots == 2)
                rt.on_layer_load_ready(layer)
                rt.on_layer_load_ready(layer)  # Duplicate notification must not enqueue a second copy.
                exp += [(cp, rc, done), (cs, wt, done), (cs, "copy", None), (cs, rc, copied), (cp, wt, copied)]
            _attend(rt, layer, topk, table)
            assert _row_matches(e.caches[0], pool, 1, 5 + step, layer * st, 656)
            if step == 1:
                assert _row_matches(e.caches[0], pool, 2, 7, layer * st, 656)
        rt.finish()
        rings.append(ring)
        assert rt.take_step_fence() == (True, ring.ddr_done)
        assert lib.sim.union_launches == step + 1 and lib.sim.copy_launches == (step + 1) * 3
        assert log == exp + [(cp, rc, ring.ddr_done), (cp, rc, ring.compute_done)]
    rt.close()


@P("history", [16384, 16386])
def test_distinct_topk_owners_keep_separate_unions_and_protect_partial_tail(sim_env, history):
    ops, lib, _ = sim_env
    pages, partial, size = list(range(1, 130)), history % 128 != 0, 128 * 656 + 1024
    pool, gvas, export = ct.register_sim_pool(ops, lib, 130, size)
    w = ct.sh_worker(130, 2, gvas, size, pages if partial else pages[:-1])
    w._step_lease_deadline = float("inf")
    (caches := torch.zeros(2, 130, 128, 1, 656, dtype=i8))[:, -1].fill_(0x3A)
    entries = [ct.entry(ml(i), 128, 1, (c,), (1024,), (656,), lid=i) for i, c in enumerate(caches)]
    rt = ct.make_rt(w, entries, exporter=export, bounds=(16, 2, 32768), owner_by_layer={ml(0): ml(0), ml(1): ml(1)})
    req = ct.make_req("r", history, 2, pages, [*gvas[1:-1], 0], partial=[int(gvas[-1])] if partial else [])
    sel, topks = [[3, 127, 16380, 16383], [5, 128, 16379, 16382]], torch.full((2, 2, 1, 2048), -1, dtype=i32)
    topks[:, 0, 0, :4], topks[:, 0, 0, 4], table = torch.tensor(sel), 16384, torch.tensor([pages], dtype=i32)
    assert rt.bind(*ct.make_inputs((req, 2)))
    for i, c in enumerate(caches):
        _attend(rt, i, topks[i], table)
        assert all(_row_matches(c, pool, t // 128 + 1, t % 128, 1024, 656) for t in sel[i])
        assert not c[1, sel[1 - i][0]].any() and (c[-1] == 0x3A).all()
    rt.finish()
    assert lib.sim.union_launches == lib.sim.copy_launches == 2
    rt.close()


@P("enabled", [None, False, True])
def test_sfa_selection_at_construction(monkeypatch, enabled):
    cfg = ct.make_vllm_config(selected=enabled)
    sel = TypeAdapter(ct.SelectedKVConfig).validate_python(cfg.additional_config.get("selected_kv_config"))
    settings = ns(selected_kv_config=sel, sparse_kv_offload_config=ns(enabled=False))
    monkeypatch.setattr(sfa_v1, "get_ascend_config", lambda *_: settings)
    monkeypatch.setattr(sfa_v1, "get_current_vllm_config", lambda *_: cfg)
    monkeypatch.setattr(sfa_v1, "enable_sfa_dcp", lambda *_: False)
    assert sfa_v1.AscendSFABackend.get_impl_cls() is (runtime.SelectedSFAImpl if enabled else sfa_v1.AscendSFAImpl)


@P("widths,n_idx", [((656,), 0), ((656,), 1), ((656,), 2), ((512, 64), 1), ((512, 64), 2)])
def test_sfa_window_one_token_prefill_and_decode(sim_env, monkeypatch, widths, n_idx):
    ops, lib, _ = sim_env
    main = tuple(torch.zeros(4, 128, 1, w, dtype=i8 if len(widths) == 1 else torch.bfloat16) for w in widths)
    rbs = tuple(c.element_size() * c.shape[-1] for c in main)
    offsets, size = tuple(1024 + 128 * sum(rbs[:i]) for i in range(len(rbs))), 1024 + 128 * sum(rbs)
    pool, gvas, export = ct.register_sim_pool(ops, lib, 4, size)
    w, topk = ct.sh_worker(4, 1, gvas, size, [1, 2]), torch.tensor([[3, 133]], dtype=i32)
    w._step_lease_deadline = float("inf")
    rt = ct.make_rt(w, [ct.entry(ml(0), 128, 1, main, offsets, rbs)], exporter=export)
    so, batch = ct.make_inputs((ct.make_req("r", 256, 1, [1, 2, 3], gvas[1:3]), 1))
    trace, af, sfa = MagicMock(), attention_fence, sfa_v1
    idx = (torch.zeros(4, 128, 1, 128, dtype=i8), torch.zeros(4, 128, 1, 1, dtype=torch.float16))[:n_idx]
    kw = dict(layer_name=ml(0), has_indexer=bool(n_idx), scale=1.0, qk_rope_head_dim=64 if n_idx else 0, g_proj=None)
    kw |= dict(is_pcp_decode_sharded=False, _decode_o_proj_out=False, layerwise_kv_cache_hook=None)
    kw |= dict(enable_sparse_sfa_c8=bool(n_idx) and len(main) == 1, _parallel_o_proj=None, _v_up_proj=lambda x: x)
    kw |= dict(_get_indexer_attn_metadata=ns, preprocess_type=sfa.PreprocessType.PROLOG_V3, o_proj=lambda x: (x,))
    kw |= dict(indexer=MagicMock(return_value=topk, k_cache=ns(kv_cache=idx), num_cache_tensors=n_idx))
    kw["_sfa_preprocess_prolog_v3"] = lambda hidden_states, **_: (hidden_states,) * 4
    if n_idx == 2:
        trace.project.return_value = (torch.zeros(1, 80),)
        kw |= dict(preprocess_type=sfa.PreprocessType.NATIVE, q_lora_rank=8, kv_lora_rank=8, q_a_layernorm=lambda x: x)
        kw |= dict(fused_qkv_a_proj=trace.project, _q_proj_and_k_up_proj=lambda x: (x, x), _store_packed_kv_cache=_nop)
        kw |= dict(exec_kv=lambda *a: (None, None), rope_single=lambda q, c, s: q)
    impl = ct.make_sfa_impl(skip_topk=not n_idx, topk_buf=topk, **kw)
    m_kw = dict(num_input_tokens=1, num_actual_tokens=1, pcp_partitioned=False, block_size=128, cos=None, sin=None)
    meta = ns(block_table=_t12(), cum_query_lens=[0, 1], seq_lens=[257], slot_mapping=torch.tensor([0]), **m_kw)
    args = ml(0), torch.zeros(1, 64), main, meta, torch.empty(1, 64)

    @contextmanager
    def window():
        with af.attention_transfer_window():
            trace.enter()
            yield
            trace.exit()

    monkeypatch.setattr(af, "_attention_load_gate", af.AttentionLoadGate())
    sfa_kw = dict(attention_transfer_window=window, get_forward_context=lambda: ns(cudagraph_runtime_mode=None))
    sfa_kw |= dict(wait_for_kv_layer_from_connector=trace.wait, notify_kv_cache_written=_nop)
    sfa_kw |= dict(maybe_save_kv_layer_to_connector=_nop, sparse_mla=trace.attention)
    for name, value in sfa_kw.items():
        monkeypatch.setattr(sfa, name, value)
    monkeypatch.setattr(sfa.DeviceOperator, "execute_sparse_flash_attention_process", trace.attention)
    trace.attention.return_value, trace.before.side_effect = torch.ones_like(args[-1]), rt.before_attention
    trace.after.side_effect, rt.before_attention, rt.after_attention = rt.after_attention, trace.before, trace.after

    def forward(selected=False):
        trace.reset_mock()
        assert impl._forward_impl(*args) is args[-1]
        c = trace.attention.call_args.args
        assert c[3] == main + idx if n_idx else c[1] is main[0]
        assert not selected or trace.before.call_args.args[1] is c[4 if n_idx else 2]
        mid = ["before", "attention", "after"] if selected else ["attention"]
        prefix = ["project"] if n_idx == 2 else []
        assert [x[0] for x in trace.mock_calls] == [*prefix, "wait", "enter", *mid, "exit"]

    forward()
    unbind, native = runtime.bind_attention(impl, ml(0), rt), w.layer_load_tasks
    for end, selected in ((258, True), (256, False), (257, True)):
        w.layer_load_tasks, batch.prefill_len_np[0] = native, end
        for c in main:
            c.zero_()
        rt.begin_step()
        assert rt.bind(so, batch) is selected and (w.layer_load_tasks is not native) is selected
        forward(selected)
        for c, off, rb in zip(main, offsets, rbs):
            copied = _row_matches(c, pool, 1, 3, off, rb) and _row_matches(c, pool, 2, 5, off, rb)
            assert copied if selected else not c.any()
        rt.finish()
        assert (rt.take_step_fence().ddr_done_fence is not None) is selected
    assert lib.sim.union_launches == lib.sim.copy_launches == 2
    unbind()
    forward()
    rt.close()


@pytest.fixture
def lease_clock(monkeypatch):
    clock = ns(now=0.0)
    monkeypatch.setattr(store, "time", ns(monotonic=lambda: clock.now))
    return clock


@pytest.fixture
def mock_ops(patched_npu_env, monkeypatch):
    monkeypatch.setattr("torch.ops._C_ascend_selected_kv_v1", ops := MagicMock(), raising=False)
    monkeypatch.setattr(attention_fence, "_attention_load_gate", None)
    return ops


@pytest.fixture
def step(mock_ops, lease_clock):
    w, rt, req = ct.make_step(layers=2)
    w._step_load_keys, w._step_lease_deadline = {"held"}, LEASE_TTL
    return w, rt, req


def test_idle_attention_runs_native_when_ready_and_rejects_failed_or_closed(mock_ops, monkeypatch):
    (w, rt, req), impl, native = ct.make_step(), ct.make_sfa_impl(enable_sparse_sfa_c8=True), MagicMock()
    w._step_lease_deadline = float("inf")
    unbind = runtime.bind_attention(impl, ml(0), rt)
    monkeypatch.setattr(sfa_v1.AscendSFAImpl, "_execute_sparse_flash_attention_process", native)
    meta = ns(block_table=torch.zeros(1, 2, dtype=i32), num_actual_tokens=1, block_size=128)
    args = (None, None, rt.entries[0].caches, torch.zeros(1, 8, dtype=i32), meta, [0, 1], [257])
    fn = impl._execute_sparse_flash_attention_process
    assert fn(*args) is native.return_value
    assert rt.bind(*ct.make_inputs((req, 1)))
    native.side_effect = lambda *_: rt.abort_step()
    RE("step has failed or is stale", fn, *args)
    rt._state = runtime.HookState.ABORTED
    RE("step has failed", fn, *args)
    rt.close()
    RE("step has failed", fn, *args)
    assert native.call_count == 2
    unbind()


@P("expiry", [None, "owner_copy", "ready", "copy_wait"])
def test_duplicate_ready_submits_or_skips_follower_once(step, mock_ops, patched_npu_env, lease_clock, expiry):
    w, rt, req = step
    assert rt.bind(*ct.make_inputs((req, 1)))
    ring, table = rt.step.ring, torch.zeros(1, 2, dtype=i32)

    def expire(*_):
        lease_clock.now = LEASE_TTL

    if expiry == "owner_copy":
        rt.on_layer_load_ready(1)
        mock_ops.selected_kv_inplace_copy.side_effect = expire
    _attend(rt, table=table)
    mock_ops.selected_kv_inplace_copy.assert_called_once()
    assert w._save_disabled.is_set() == (expiry == "owner_copy")
    if expiry == "ready":
        expire()
    elif expiry == "copy_wait":
        rt._copy_stream.wait_event = expire
    rt.on_layer_load_ready(1)
    assert w.get_block_ids_with_load_errors() == ({1, 2} if expiry else set())
    rt.on_layer_load_ready(1)
    _attend(rt, 1, table=table)
    rt.finish()
    _finish(w)
    assert not w.get_block_ids_with_load_errors() and not w.is_layer_get_failed(1)
    assert w.m_store.batch_remove_lease.call_args_list == ([] if expiry else [call(["held"])])
    assert mock_ops.selected_kv_union_plan.call_count == 1
    assert mock_ops.selected_kv_inplace_copy.call_count == (1 if expiry else 2)
    if expiry == "copy_wait":
        log, cp = patched_npu_env.event_log, patched_npu_env.compute_stream.npu_stream
        assert log.index((cp, "wait", ring.main_evs[ml(1)])) < log.index((cp, "record", ring.ddr_done))


@P("fault", _DECLINED)
def test_declined_bind_keeps_native_reads_without_staging(step, patched_npu_env, monkeypatch, fault):
    w, rt, req = step
    if fault == "unleased":
        w._step_leased_gva_meta.clear()
    elif fault == "no_deadline":
        w._step_lease_deadline = None
    elif fault == "invalid_blocks":
        w._invalid_block_ids.add(1)
    native, leased = w.layer_load_tasks, w._step_leased_gva_meta.copy()
    so, batch = ct.make_inputs((req, 1))
    shared = native[0][0].shared_block_data

    def export(gvas, *_):
        if fault == "export_error":
            raise ValueError("boom")
        return np.zeros_like(gvas) if fault == "unmapped" else (gvas[:-1] if fault == "truncated" else gvas)

    if fault == "batch":
        bads = ({"req_ids": ["unknown"]}, {"prefill_len_np": None}, {"num_computed_tokens_np": [255]})
        for bad in (*bads, {"query_start_loc_np": [0, 2]}):
            assert not rt.bind(so, ns(**(vars(batch) | bad)))
    else:
        monkeypatch.setattr(plan, "MAX_TABLE_COLUMNS", 1 if fault == "columns" else plan.MAX_TABLE_COLUMNS)
        rt.exporter, warn = MagicMock(side_effect=export), MagicMock()
        monkeypatch.setattr(runtime.logger, "warning_once", warn)
        assert not rt.bind(so, batch)
        assert rt.exporter.call_count == int(fault not in ("unleased", "no_deadline", "invalid_blocks"))
        assert fault != "export_error" or warn.call_count == 1
    assert w.layer_load_tasks is native and native[0][0].shared_block_data is shared
    assert w._step_leased_gva_meta == leased and w._step_load_keys == {"held"}
    assert not (patched_npu_env.event_log or rt.step or rt.is_unsynced or w.m_store.batch_remove_lease.called)
    if fault in ("columns", "export_error", "invalid_blocks"):
        monkeypatch.setattr(plan, "MAX_TABLE_COLUMNS", 2)
        w._invalid_block_ids.clear()
        rt.exporter = lambda g, *_: g
        assert rt.bind(so, batch)
    rt.abort_step()
    w.m_store.batch_remove_lease.assert_called_once_with(["held"])


@P("fault", ["width", "heads", "short", "table", "order", "early", "duplicate", "incomplete"])
def test_attention_failure_requires_abort_fence(step, patched_npu_env, mock_ops, fault):
    w, rt, req = step
    assert rt.bind(*ct.make_inputs((req, 1)))
    shapes = {"width": (1, rt.max_topk_width + 1), "heads": (1, 2, 8), "short": (0, 8)}
    if fault in shapes:
        R(ValueError, "max_topk_width|H/Q span", _attend, rt, topk=torch.zeros(shapes[fault], dtype=i32), tokens=1)
        mock_ops.selected_kv_union_plan.assert_not_called()
    elif fault == "order":
        RE("out of order", _attend, rt, 1)
    else:
        table = (raw := torch.zeros(1, 4, dtype=i32))[:, :2]
        _attend(rt, table=table)
        if fault == "table":
            R(ValueError, "stable block_table", _attend, rt, 1, table=raw.view(2, 2))
        elif fault == "incomplete":
            RE("every target", rt.finish)
        else:
            RE("released|duplicated", _attend, rt, 0 if fault == "duplicate" else 1, table=table)
    RE("step has failed", rt.on_layer_load_ready, 1)
    assert not w.m_store.batch_remove_lease.called
    rt.abort_step()
    patched_npu_env.sync.assert_called_once()
    w.m_store.batch_remove_lease.assert_called_once_with(["held"])
    RE("retired", w.wait_for_layer_load)
    assert not w.kv_recv_thread.request_queue.unfinished_tasks


def _submit_while_leased(w, key, on_submit=_nop):
    recv, rem = w.kv_recv_thread, w.m_store.batch_remove_lease
    enqueue, removals = recv.add_request, rem.call_count

    def submit(task):
        assert w._step_load_keys == {key} and w._step_leased_gva_meta and rem.call_count == removals
        on_submit(task.layer_id)
        enqueue(task)

    with patch.object(recv, "add_request", submit):
        w._submit_ready_layer_loads()


@P("wait,outcome", _SDMA)
def test_sdma_rechecks_step_after_waits(step, lease_clock, mock_ops, wait, outcome):
    w, rt, req = step
    rt.exporter = (lambda g, *_: np.zeros_like(g)) if wait == "native" else rt.exporter
    assert rt.bind(*ct.make_inputs((req, 1))) is (wait != "native")
    recv, w.next_layer_to_submit, w.num_prefetch_layers = w.kv_recv_thread, 1, 1
    w.prefetch_layer_map = {1: (0,)} if wait in ("reuse", "disabled") else w.prefetch_layer_map
    _submit_while_leased(w, "held")
    if wait == "queued":
        recv.stop()
    data = recv.request_queue.get_nowait()
    data.load_gate.record()
    t0 = data.transfer_tasks[0]
    t0.block_ranges = [LayerBlockRange(req, 0, 2)]
    assert recv.group_builders[0].build_addrs(t0.shared_block_data, 1).gvas_array.size == (4 if wait == "native" else 2)

    def interrupt(*args, **kwargs):
        if outcome in ("expired", "expired_fail", "stale", "retired"):
            lease_clock.now = LEASE_TTL
        if outcome == "stale":
            w.layer_load_tasks[1] = []
        elif outcome == "retired":
            w._loads_retired = True
        elif outcome in ("abort", "stop"):
            cancel = recv.stop if outcome == "stop" else w._step_cancelled.set
            cancel()
        return -1

    if wait == "disabled":
        recv.load_disabled.set()
    if wait in ("reuse", "disabled"):
        w.layer_save_finished_events[0].set()
        w.sync_save_events[0].synchronize = interrupt
    elif wait != "copy":
        data.load_gate._event.synchronize = interrupt
    recv._batch_copy = MagicMock(
        return_value=0 if outcome == "expired" else -1, side_effect=interrupt if wait == "copy" else None
    )
    if outcome in ("retired", "stale"):
        RE("retired step", recv._handle_request, data)
        RE("asynchronous transfer", recv.raise_if_failed)
    else:
        recv._handle_request(data)
        recv.raise_if_failed()
    assert w.layer_load_finished_events[1].is_set() and not recv.request_queue.unfinished_tasks
    failed = outcome in ("failed", "expired_fail")
    assert recv.layer_load_failed(1) == failed and not recv.layer_load_failed(0)
    assert recv._batch_copy.call_count == int(wait == "copy" or outcome in ("expired", "expired_fail"))
    assert w._save_disabled.is_set() == failed and recv.load_disabled.is_set() == (failed or wait == "disabled")
    assert w.get_block_ids_with_load_errors() == (set(req.block_ids_by_group[0]) if failed else set())
    if outcome == "stop":
        _attend(rt)
        mock_ops.selected_kv_inplace_copy.assert_called_once()


@P("fault", ["soft-get-fail", "step-cancelled", "abort-during-wait", "receiver-stop", "timeout", "callback"])
def test_failed_final_load_cancels_gate_before_follower_read(step, mock_ops, monkeypatch, fault):
    w, rt, req = step
    assert rt.bind(*ct.make_inputs((req, 1)))
    _attend(rt)
    w.current_layer, w.next_layer_to_submit, recv, gate = 1, 1, w.kv_recv_thread, MagicMock()
    monkeypatch.setattr(store, "reset_attention_load_gate", lambda: gate)
    w._submit_ready_layer_loads()
    data = recv.request_queue.get_nowait()
    data.transfer_tasks[0].block_ranges = [LayerBlockRange(req, 0, 2)]
    recv._batch_copy = MagicMock(return_value=-1 if fault in ("soft-get-fail", "step-cancelled") else 0)
    recv._handle_request(data)
    notify = rt.on_layer_load_ready = MagicMock(wraps=rt.on_layer_load_ready)
    if fault == "soft-get-fail":
        assert recv.load_disabled.is_set() and not w._layer_load_aborted.is_set() and w.is_layer_get_failed(1)
        w.layerwise_offload = True
        w.wait_for_layer_load()
        assert w._layer_load_aborted.is_set() and not w._step_cancelled.is_set()
        assert notify.call_count == 0 and gate.cancel.call_count == 0
        assert rt.step.follower is not None and rt.step.follower.copy_done is None
        _attend(rt, 1, table=torch.zeros(1, 2, dtype=i32))
        rt.finish()
        assert rt.step is None and mock_ops.selected_kv_inplace_copy.call_count == 1
        return
    if fault == "step-cancelled":
        assert recv.load_disabled.is_set() and not w._layer_load_aborted.is_set()
        w.layerwise_offload, w._check_hybrid_load_errors = True, w._step_cancelled.set
    elif fault == "callback":
        notify.side_effect = RuntimeError("callback")
    else:
        interrupt = w._step_cancelled.set if fault == "abort-during-wait" else recv.stop

        def wait(timeout):
            interrupt()
            return fault != "timeout"

        monkeypatch.setattr(w.layer_load_finished_events[1], "wait", wait)
    RE("aborted|stopped|callback", w.wait_for_layer_load)
    assert notify.call_count == int(fault == "callback") and w._layer_load_aborted.is_set()
    assert gate.cancel.call_count == mock_ops.selected_kv_inplace_copy.call_count == 1


@P("attached", [False, True])
def test_aborted_queues_drain_before_release(patched_npu_env, monkeypatch, attached):
    w = ct.registered_sfa().worker
    if attached:
        w.attach_selected_kv_runtime(_reader())
    recv, send = w.kv_recv_thread, w.kv_send_thread
    monkeypatch.setattr(pool_worker, "reset_attention_load_gate", lambda: None)
    monkeypatch.setattr(attention_fence, "_attention_load_gate", None)
    evs = (
        *w.layer_load_finished_events,
        w._step_cancelled,
        w._layer_load_aborted,
        w._save_disabled,
        recv.load_disabled,
    )
    w.next_layer_to_submit, w._step_load_keys = 1, {"inflight"}
    for ev in (evs[0], w._save_disabled, recv.load_disabled):
        ev.set()
    waiting = {}

    def signal_wait(entered, wait, timeout=None):
        # get_nowait cannot acquire the queue lock until the real wait releases it.
        entered.set()
        return wait(timeout)

    for thread in (recv, send):
        thread.is_alive = lambda: True
        thread.add_request("inflight")
        queue = thread.request_queue
        waiting[queue] = threading.Event()
        cond = queue.all_tasks_done
        monkeypatch.setattr(cond, "wait", partial(signal_wait, waiting[queue], cond.wait))
    pending, rq, sq = MagicMock(return_value=0), recv.request_queue, send.request_queue

    def drain(queue):
        waited = waiting[queue].wait(5)
        aborted = recv._step_cancelled.is_set() and recv._load_abort_event.is_set()
        queue.get_nowait()
        queue.task_done()  # Unblock the worker even if the wait timed out.
        assert waited and aborted

    w.m_store.batch_remove_lease.side_effect = lambda keys: pending(rq.unfinished_tasks, sq.unfinished_tasks, keys)
    with ThreadPoolExecutor(max_workers=2) as pool:
        drained = [pool.submit(drain, queue) for queue in waiting]
        w.prepare_layerwise_step(_EMPTY)
        for task in drained:
            task.result(timeout=6)
    pending.assert_called_once_with(0, 0, ["inflight"])
    assert not any(ev.is_set() for ev in evs)


def _finish(w, mode="complete"):
    if mode == "abort":
        w.reclaim_aborted_step_leases()
    elif mode == "shutdown":
        w.shutdown()
    else:
        assert w.get_finished(set(), _EMPTY) == (set(), set())


@pytest.fixture
def worker():
    w = ct.make_pool_worker(selected_kv_runtime=_reader())
    w.m_store.batch_add_lease.return_value, w.m_store.batch_get_key_info.return_value = [0], [_info()]
    return w


@P("mode", ["hybrid", "fatal"])
def test_hybrid_load_error_at_get_finished_releases_leases_without_poisoning(step, mode):
    w, rt, _ = step
    if mode == "hybrid":
        w.layerwise_offload = True
        w._save_disabled.set()
        _finish(w)
        assert w._layer_load_aborted.is_set() and not w._step_cancelled.is_set() and not w._has_unretired_step()
    else:
        w.kv_recv_thread.request_queue.put("queued")
        w.kv_recv_thread._fatal_error = RuntimeError("boom")
        RE("asynchronous transfer", _finish, w)
    assert not w.kv_recv_thread.request_queue.unfinished_tasks
    assert not (w._direct_reads_unsynced or rt.is_unsynced or w._step_load_keys)
    w.m_store.batch_remove_lease.assert_called_once_with(["held"])
    w.shutdown()
    w.m_store.close.assert_called_once()


@P("mode", ["sync", "abort", "uncommitted", "async"])
def test_outstanding_ddr_fences_lease_release(worker, mode, monkeypatch):
    event, reader, released = ct.FakeEvent(False), worker.selected_kv_runtime, MagicMock(return_value=0)
    rem, worker.async_scheduling, worker._step_load_keys = worker.m_store.batch_remove_lease, mode != "sync", {"held"}
    reader.take_step_fence.return_value = (mode != "uncommitted", event)

    def synchronize():
        assert worker._step_load_keys == {"held"} and worker.selected_kv_runtime is reader
        assert not (worker.m_store.close.called or rem.called)
        ct.FakeEvent.synchronize(event)

    monkeypatch.setattr(event, "synchronize", synchronize)
    rem.side_effect = lambda keys: released(event.ready, event.synchronized, keys)
    _finish(worker, mode)
    if mode == "async":
        assert not rem.called and not event.synchronized
        event.ready = True
        worker.wait_for_previous_save()
    released.assert_called_once_with(True, int(mode != "async"), ["held"])


@P("retry", ["success", "failed", "short", "lease", "invalid"])
def test_ssd_retry_preserves_hits_and_uses_fresh_size_only_at_leased_position(worker, retry):
    worker._step_load_keys, keys = {"held"}, ["held", "ssd", "ram", "ssd", "missing", "expired"]
    held, stale, ram, fresh = (ct.HI_GVA + i * 8192 for i in range(4))
    cold, absent, ms = gva.MEMCACHE_UNMATCHED_STATE, gva.MEMCACHE_UNMATCHED_KEY, worker.m_store
    ms.batch_add_lease.side_effect = [[cold, 0, absent, absent, cold], None if retry == "lease" else [-1, 0, 0]]
    first = [_info(held), _info(stale), _info(ram, 2048), _info(stale), None, _info(stale)]
    resp = [_info(fresh, 8192), None]
    if retry == "invalid":
        resp = [_info(gva.MEMCACHE_SSD_HIT_GVA), _info(stale, 0)]
    ms.batch_get_key_info.side_effect = [first, {"short": resp[:1], "failed": None}.get(retry, resp)]
    missing: set[str] = set()
    addresses = worker._data_plane._lease_load_gvas(keys, missing_keys=missing)
    assert addresses == [held, 0, ram, fresh if retry == "success" else 0, 0, 0] and missing == {"missing"}
    assert worker._step_leased_gva_meta == {held: 4096, ram: 2048} | ({fresh: 8192} if retry == "success" else {})
    if retry != "lease":
        ms.batch_get_key_info.assert_called_with(["ssd", "expired"])
    _finish(worker)
    exp = ["held", "ram"] if retry == "lease" else ["expired", "held", "ram", "ssd"]
    assert len(rem := ms.batch_remove_lease.call_args_list) == 1 and sorted(rem[0].args[0]) == exp


@P("detached", [False, True])
def test_read_deadline_and_completion_keep_live_leases(worker, lease_clock, monkeypatch, detached):
    def acquire(*args):
        lease_clock.now += LEASE_TTL / 2
        return [0]

    worker.m_store.batch_add_lease.side_effect = acquire
    if detached:
        worker.detach_selected_kv_runtime(worker.selected_kv_runtime)
    for key in ("public", "private"):
        assert worker._data_plane._lease_load_gvas([key]) == [ct.HI_GVA]
    _finish(worker)
    assert not (worker.m_store.batch_remove_lease.called or worker._step_load_keys or worker._step_leased_gva_meta)
    if detached:
        return
    worker._step_load_keys, worker._snapshot_keys = {"old"}, {"done": {}, "interrupted": {}, "live": {}}
    finish = worker._retire_direct_reads

    def finish_then_bind():
        finish()
        assert worker._data_plane._lease_load_gvas(["new"]) == [ct.HI_GVA]

    monkeypatch.setattr(worker, "_retire_direct_reads", finish_then_bind)
    meta = AscendConnectorMetadata({"interrupted"}, cancelled_load_req_ids={"cancelled"})
    assert worker.get_finished({"done"}, meta) == (set(), {"cancelled"})
    assert worker.get_failed_requests() == {"cancelled"} and worker._snapshot_keys == {"live": {}}
    assert worker._step_load_keys == {"new"}
    worker.m_store.batch_remove_lease.assert_called_once_with(["old"])


@P("last", ["complete", "detached", "abort", "shutdown"])
def test_overlapping_readers_keep_individual_deadlines_until_ddr_finishes(worker, lease_clock, last):
    class PendingFence(ct.FakeEvent):
        def synchronize(self) -> None:
            assert worker._pending_leases[0] is self
            super().synchronize()

    rem, fences = worker.m_store.batch_remove_lease, [PendingFence(False) for _ in range(8)]
    rt, dp, lc = worker.selected_kv_runtime, worker._data_plane, lease_clock
    synced: list[int] = []

    def release(keys):
        if "only-0" in keys:
            synced.append(fences[0].synchronized)
        if rem.call_count == 3:  # A second pin expires during the first shared removal.
            lc.now += LEASE_TTL / 2
        return 0

    rem.side_effect = release
    for i, fence in enumerate(fences):
        lc.now = i * LEASE_TTL / 4
        if i in (0, 7):
            worker._step_load_keys.add(f"only-{i}")
        assert dp._lease_load_gvas(["shared"]) == [ct.HI_GVA]
        rt.take_step_fence.return_value = (True, fence)
        _finish(worker)
    assert synced == [1] and all(f.synchronized == 1 for f in fences[:-1]) and not fence.synchronized
    assert len(worker._pending_leases[1]["shared"]) == 4 and rem.call_args_list == [call(["only-0"])]
    if last == "detached":
        worker.detach_selected_kv_runtime(rt)
    else:
        rt.take_step_fence.return_value = (True, None)
    lc.now += LEASE_TTL / 4
    assert dp._lease_load_gvas(["shared"]) == [ct.HI_GVA]
    worker._step_load_keys.add("current")
    _finish(worker)
    assert rem.call_args_list == [call(["only-0"]), call(["current"])]
    worker._step_load_keys, fence.ready = {"next"}, last != "shutdown"
    _finish(worker, last)
    assert last != "shutdown" or fence.synchronized == 1
    batches = [c.args[0] for c in rem.call_args_list[2:]]
    assert len(batches) == 3 and all(len(set(b)) == len(b) for b in batches)
    assert Counter(k for b in batches for k in b) == {"shared": 3, "only-7": 1, "next": 1}


@pytest.fixture(name="inner")
def native_connector():
    return create_autospec(KVConnector, instance=True)


def _prepare_startup(runner, monkeypatch, inner, width, *, mock_exporter=True):
    runner.kv_connector, w = inner, runner.worker
    actual = spec.SelectedWorkspaceSpec.from_config(runner.vllm_config, topk_width=width)
    runner._selected_kv_reserved_bytes = actual.fixed_bytes + w.num_blocks * spec.OBJECT_BASE_BYTES_PER_BLOCK
    monkeypatch.setattr(runtime, "get_kv_transfer_group", lambda: ns(sub_connectors=[ns(connector_worker=w)]))
    if mock_exporter:
        monkeypatch.setattr(runtime, "bind_default_gva_exporter", lambda worker: lambda g, *args: g)
    return runner


def _make_startup_runner(monkeypatch, inner, *, mock_exporter=True):
    runner = ct.registered_sfa(num_blocks=32, topk_width=2051)
    cfg = runner.vllm_config
    cfg.scheduler_config.max_num_batched_tokens = cfg.scheduler_config.max_num_seqs = 1
    cfg.model_config.max_model_len = 4096
    return _prepare_startup(runner, monkeypatch, inner, 2051, mock_exporter=mock_exporter)


@pytest.fixture
def startup(monkeypatch, patched_npu_env, inner):
    return _make_startup_runner(monkeypatch, inner)


@pytest.fixture
def pp_stage(request, monkeypatch, patched_npu_env, inner):
    runner = ct.registered_pp_sfa(monkeypatch, **getattr(request, "param", {}))
    runner.ascend_config.selected_kv_config.min_history_tokens = 128
    return _prepare_startup(runner, monkeypatch, inner, runner.model.model.config.index_topk)


@P(
    "pp_stage,first_selected",
    [({}, 0), (dict(index_share=True, independent=[4], buffers=1), 1)],
    ids=["index_cache", "index_share_independent_first"],
    indirect=["pp_stage"],
)
def test_pp_topk_reuse_stops_at_local_writer_and_step_boundary(pp_stage, first_selected, sim_env, monkeypatch):
    runner, (ops, lib, _) = pp_stage, sim_env
    w, model = runner.worker, runner.model.model
    size = w._layerwise_object_size_bytes()
    pool, gvas, export = ct.register_sim_pool(ops, lib, w.num_blocks, size)
    monkeypatch.setattr(runtime, "bind_default_gva_exporter", lambda worker: export)
    monkeypatch.setattr(sfa_v1.AscendSFAImpl, "_execute_sparse_flash_attention_process", _nop)
    runtime.start_selected_kv(runner, runner.kv_cache_config)
    rt, conn = w.selected_kv_runtime, runner.kv_connector
    (receive,) = pp_transport.get_pp_transport_tensors(
        runner.intermediate_tensors, pp_transport.PPTransportDataType.TOPK_INDICES
    )
    shared = ct.make_shared(np.array([1, 2]), gvas[1:3])
    native = [[ct.make_task(i, shared, [])] for i in range(4)]
    w._step_leased_gva_meta = dict.fromkeys(map(int, gvas[1:3]), size)
    w._step_lease_deadline = float("inf")
    inputs = ct.make_inputs((ct.make_req("pp", 256, 2, [1, 2, 3], gvas[1:3]), 2))
    meta = ns(block_table=_t12(), num_actual_tokens=2, block_size=128)
    remote, local = torch.full_like(receive[:2], -1), torch.full_like(receive[:2], -1)
    for step in range(2):
        remote[:, 0], local[:, 0] = torch.tensor([3, 139]) + step, torch.tensor([17, 163]) + step
        receive[:2].copy_(remote)
        w.layer_load_tasks = native
        conn.pre_forward(*inputs)
        for layer, expected in enumerate((remote, remote, local, local)):
            attn = runner.compilation_config.static_forward_context[ml(4 + layer)]
            impl, cache = attn.impl, attn.kv_cache[0].zero_()
            rt.on_layer_load_ready(layer)
            if impl.skip_topk:
                topk = impl._get_indexcache_topk_indices(2)
            else:
                topk = local.unsqueeze(1)
                impl._update_indexcache_topk_indices(topk)
            impl._execute_sparse_flash_attention_process(None, None, attn.kv_cache, topk, meta, [0, 2], [258])
            if layer < first_selected:
                assert w.layer_load_tasks[layer][0].shared_block_data is shared
                assert lib.sim.union_launches == 2 * step and not cache.any()
                continue
            entry = rt.entries[layer - first_selected]
            assert lib.sim.union_launches == 2 * step + layer // 2 + 1
            assert cache.any(dim=-1).sum() == 2
            for page, token in enumerate(expected[:, 0].tolist(), start=1):
                assert _row_matches(cache, pool, page, token % 128, entry.src_offsets[0], 656)
        conn.finish_forward()
        assert rt.take_step_fence().step_committed and lib.sim.copy_launches == (4 - first_selected) * (step + 1)
        assert torch.equal(model.topk_indices_buffer[:2], local)
    runtime.stop_selected_kv(runner)


def _assert_pp_start_rejected(runner, reason):
    R(ValueError, reason, runtime.start_selected_kv, runner, runner.kv_cache_config)
    assert runner.worker.selected_kv_runtime is None
    ctx = runner.compilation_config.static_forward_context
    assert all(ctx[ml(i)].impl._selected_kv_binding is None for i in range(4, 8))


@P("fault", ["receive", "send", "missing", "detached", "short", "extra", "follower", "outbound"])
def test_pp_topk_rejects_broken_transport_before_binding(pp_stage, fault):
    ctx, model = pp_stage.compilation_config.static_forward_context, pp_stage.model.model
    topk = model.topk_indices_buffer
    if fault in ("receive", "send"):
        setattr(model, f"{fault}_pp_topk_indices", False)
        reason = "transport flags"
    elif fault == "follower":
        ctx[ml(5)].impl.topk_indices_buffer = topk.clone()
        reason = "must share the receive buffer"
    elif fault == "outbound":
        ctx[ml(6)].impl.topk_indices_buffer = ctx[ml(7)].impl.topk_indices_buffer = topk.clone()
        reason = "must write the model"
    else:
        incoming = pp_stage.intermediate_tensors
        incoming.tensors.clear()
        payloads = {"missing": [], "detached": [topk.clone()], "short": [topk[:-1]], "extra": [topk, topk]}
        pp_transport.add_pp_transport_tensors(incoming, pp_transport.PPTransportDataType.TOPK_INDICES, payloads[fault])
        reason = "must populate the model"
    _assert_pp_start_rejected(pp_stage, reason)


@P("fault", ["no_write", "width"])
@P(
    "pp_stage,writer,reason",
    [
        ({}, 6, "share topk_indices_buffer"),
        # L7 writes for L8 on the next rank, so no local follower can catch a broken writer.
        (dict(pattern="FSSFSSFFSFFS"), 7, "must write the model"),
    ],
    ids=["local_follower", "outbound"],
    indirect=["pp_stage"],
)
def test_pp_topk_rejects_broken_writer_before_binding(pp_stage, writer, reason, fault):
    owner = pp_stage.compilation_config.static_forward_context[ml(writer)].impl
    if fault == "no_write":
        owner.use_index_cache = False
    else:
        owner.indexer.topk_output_width -= 1
    _assert_pp_start_rejected(pp_stage, reason)


@P("reason", ["workspace exceeds", "block count", "geometry", "cannot bind", "Duplicate", "already bound"])
def test_start_rejects_bad_budget_or_targets_before_allocation(startup, reason):
    runner, w, ctx = startup, startup.worker, startup.compilation_config.static_forward_context
    owner, follower, prev = ctx[ml(0)].impl, ctx[ml(1)].impl, _reader()
    runner._selected_kv_reserved_bytes -= reason == "workspace exceeds"
    w.num_blocks += reason == "block count"
    if reason == "geometry":
        runner.attn_groups = [[ns(layer_names=[ml(1)], kv_cache_group_id=0, kernel_block_size=64)]]
    elif reason == "cannot bind":
        ctx[ml(1)].impl = ct.make_sfa_impl(selected=False, skip_topk=True, topk_buf=owner.topk_indices_buffer)
    elif reason == "Duplicate":
        ctx[ml(1)].impl = owner
    elif reason == "already bound":
        runtime.bind_attention(follower, ml(1), prev)
    with patch.object(torch, "empty", side_effect=AssertionError("premature allocation")):
        R((RuntimeError, ValueError), reason, runtime.start_selected_kv, runner, w.kv_cache_config)
    assert owner._selected_kv_binding is w.selected_kv_runtime is None
    assert reason != "already bound" or follower._selected_kv_binding.runtime is prev


def test_failed_start_rolls_back_bindings_and_allows_restart(startup):
    runner, w = startup, startup.worker
    inner, ctx, bind = runner.kv_connector, runner.compilation_config.static_forward_context, runtime.bind_attention
    first, second = ctx[ml(0)].impl, ctx[ml(1)].impl
    changed = runner.caches | {ml(0): (runner.caches[ml(0)][0].clone(),)}

    def install(impl, name, rt):
        if impl is second:
            assert first._selected_kv_binding.runtime is rt
            raise RuntimeError("second layer failed")
        return bind(impl, name, rt)

    def assert_unbound():
        assert first._selected_kv_binding is second._selected_kv_binding is None
        assert getattr(runner, "_selected_kv_runtime", None) is w.selected_kv_runtime is None

    with patch.object(runtime, "bind_attention", install):
        RE("second layer failed", runtime.start_selected_kv, runner, w.kv_cache_config)
    assert runner.kv_connector is inner
    assert_unbound()
    runtime.start_selected_kv(runner, w.kv_cache_config)
    rt = w.selected_kv_runtime
    assert first._selected_kv_binding.runtime is second._selected_kv_binding.runtime is rt and rt.capacity == 2176
    w.register_kv_caches(runner.caches)
    RE("binds KV cache tensors once", w.register_kv_caches, changed)
    assert isinstance(runner.kv_connector, runtime.SelectedKVConnector) and runner.kv_connector._connector is inner
    runtime.stop_selected_kv(runner)
    assert_unbound()
    assert runner.kv_connector is inner and not (rt.scratch or rt.outputs or rt._ring)
    RE("binds KV cache tensors once", w.register_kv_caches, changed)
    runtime.start_selected_kv(runner, w.kv_cache_config)
    outer = runner.kv_connector = runtime.SelectedKVConnector(runner.kv_connector, _reader())
    runtime.stop_selected_kv(runner)
    assert_unbound()
    assert runner.kv_connector is outer and isinstance(outer._connector, runtime.SelectedKVConnector)


def test_start_loads_ops_via_default_exporter_before_workspace_allocation(monkeypatch, patched_npu_env, inner):
    runner = _make_startup_runner(monkeypatch, inner, mock_exporter=False)
    w, ctx = runner.worker, runner.compilation_config.static_forward_context
    owner, follower = ctx[ml(0)].impl, ctx[ml(1)].impl
    monkeypatch.setattr(runtime, "hybm_candidate_paths", lambda worker: ["libmf_hybm_core.so"])

    with (
        patch.object(runtime, "load_selected_kv_ops", side_effect=RuntimeError("missing libselected_kv.so")),
        patch.object(torch, "empty", side_effect=AssertionError("premature allocation")),
    ):
        RE("missing libselected_kv.so", runtime.start_selected_kv, runner, w.kv_cache_config)
    assert all(impl._selected_kv_binding is None for impl in (owner, follower))
    assert (getattr(runner, "_selected_kv_runtime", None), w.selected_kv_runtime) == (None, None)
    assert runner.kv_connector is inner

    order, orig_empty, ops = MagicMock(), torch.empty, MagicMock()
    load = MagicMock(side_effect=lambda: (order.load(), ops)[1])
    empty = MagicMock(side_effect=lambda *a, **kw: (order.empty(), orig_empty(*a, **kw))[1])
    with patch.object(runtime, "load_selected_kv_ops", load), patch.object(torch, "empty", empty):
        runtime.start_selected_kv(runner, w.kv_cache_config)
    assert order.mock_calls[0] == call.load() and any(c == call.empty() for c in order.mock_calls[1:])
    load.assert_called_once_with()
    ops.selected_kv_bind_hybm.assert_called_once_with(["libmf_hybm_core.so"])
    assert owner._selected_kv_binding.runtime is follower._selected_kv_binding.runtime is w.selected_kv_runtime
    runtime.stop_selected_kv(runner)


@P("next_step", ["decode", "disabled", "failed"])
def test_finish_hands_off_at_post_and_next_native_submit_waits_for_compute(step, inner, next_step):
    w, rt, req = step
    conn, (so, batch) = runtime.SelectedKVConnector(inner, rt), ct.make_inputs((req, 1))
    native, leases, w._step_leased_gva_meta = w.layer_load_tasks, w._step_leased_gva_meta, {}
    inner.pre_forward.side_effect = lambda *_: w._step_leased_gva_meta.update(leases)
    conn.pre_forward(so, batch)
    ring, remove, table, trace = rt.step.ring, w.m_store.batch_remove_lease, torch.zeros(1, 2, dtype=i32), MagicMock()
    for i in range(2):
        rt.on_layer_load_ready(i)
        _attend(rt, i, table=table)

    inner.finish_forward.side_effect = lambda: trace.finish(rt.step, set(w._step_load_keys))
    inner.post_forward.side_effect = lambda ids: w.get_finished(ids, _EMPTY)
    conn.finish_forward()
    assert trace.mock_calls == [call.finish(None, {"held"})] and not remove.called
    assert conn.post_forward({"r"}) == (set(), set()) and remove.call_args_list == [call(["held"])]
    if next_step == "disabled":
        w._step_load_keys = {"skipped"}
        assert conn.no_forward(so) is inner.no_forward.return_value
        remove.assert_called_with(["skipped"])
        conn.set_disabled(True)
    batch.prefill_len_np[0] -= int(next_step != "disabled")
    w.prepare_layerwise_step(_EMPTY)
    inner.pre_forward.side_effect = None
    w.layer_load_tasks, w._step_leased_gva_meta, w._step_load_keys = native, leases, {"native"}
    w._step_lease_deadline = LEASE_TTL
    w.num_prefetch_layers, recv = 0, w.kv_recv_thread
    conn.pre_forward(so, input_batch=batch)
    inner.pre_forward.assert_called_with(so, input_batch=batch)
    assert rt.step is None and w.layer_load_tasks is native
    trace.reset_mock()
    ring.compute_done.synchronize = trace.wait
    if next_step == "failed":
        trace.wait.side_effect = RuntimeError("compute failed")
        RE("compute failed", _submit_while_leased, w, "native", trace.submit)
        for fn in (w._submit_ready_layer_loads, w.shutdown):
            RE("unsynchronized", fn)
        assert trace.mock_calls == [call.wait()] and w._step_load_keys == {"native"} and not w.m_store.close.called
        remove.assert_called_once_with(["held"])
        return
    _submit_while_leased(w, "native", trace.submit)
    recv._batch_copy = MagicMock(return_value=0)
    recv._handle_request(recv.request_queue.get_nowait())
    w.wait_for_layer_load()
    assert trace.mock_calls == [call.wait(), call.submit(0)] and recv._batch_copy.call_count == 1 and rt.step is None
    assert not w.layer_load_finished_events[0].is_set()
    if next_step == "disabled":
        rt.finish = MagicMock(side_effect=AssertionError("no"))
        inner.close = lambda: trace.close(rt._closed)
        inner.finish_forward.reset_mock(side_effect=True)
        conn.finish_forward()
        inner.finish_forward.assert_called_once()
        conn.close()
        trace.close.assert_called_once_with(True)
    w.shutdown()


@P("when", ["before", "export", "export_failure", "ring_wait", "h2d"])
def test_expiry_before_publication_preserves_native_loads(step, inner, patched_npu_env, lease_clock, when):
    w, rt, req = step
    conn, native, ring = runtime.SelectedKVConnector(inner, rt), w.layer_load_tasks, rt._ring[0]

    def expire(*_):
        lease_clock.now = LEASE_TTL

    def export(gvas, *_):
        if when in ("export", "export_failure"):
            expire()
        if when == "export_failure":
            raise ValueError("export failed")
        return gvas

    rt.exporter = MagicMock(side_effect=export)
    if when == "before":
        expire()
    elif when == "ring_wait":
        ring.ddr_fence = ns(synchronize=expire)
    elif when == "h2d":
        ring.h2d_ev.record = expire
    conn.pre_forward(*ct.make_inputs((req, 1)))
    assert rt.exporter.call_count == int(when != "before")
    assert not rt.has_unretired_step and w.layer_load_tasks is native
    assert ring.h2d_ev.synchronized == int(when in ("ring_wait", "h2d"))

    recv, w.num_prefetch_layers = w.kv_recv_thread, 0
    recv._batch_copy = MagicMock(return_value=0)
    _submit_while_leased(w, "held")
    recv._handle_request(recv.request_queue.get_nowait())
    w.wait_for_layer_load()
    assert recv._batch_copy.call_args.args[0].size == 4 and not w.has_preparation_load_errors()
    conn.finish_forward()
    _finish(w)
    assert not (w._has_unretired_step() or patched_npu_env.sync.called or w.m_store.batch_remove_lease.called)


@P("fault", ["prepare", "record", "submit", "reenter"])
def test_connector_failure_retires_reads_after_abort(step, inner, patched_npu_env, mock_ops, fault):
    w, rt, req = step
    conn, (so, batch) = runtime.SelectedKVConnector(inner, rt), ct.make_inputs((req, 1))
    fail = RuntimeError("injected")

    if fault == "reenter":
        conn.pre_forward(so, input_batch=batch)
        assert rt.step is not None
        conn.pre_forward(so, input_batch=batch)
        assert inner.pre_forward.call_args_list == [call(so, input_batch=batch)] * 2
    elif fault == "submit":
        conn.pre_forward(so, input_batch=batch)
        _attend(rt)
        w._submit_ready_layer_loads()
        mock_ops.selected_kv_inplace_copy.side_effect = fail
        RE("injected", rt.on_layer_load_ready, 1)
        assert mock_ops.selected_kv_inplace_copy.call_count == 2
        RE("step has failed", conn.finish_forward)
        inner.finish_forward.assert_called_once()
        conn.reset_capture_state()
    else:
        if fault == "prepare":
            inner.pre_forward.side_effect = fail
        else:
            rt._ring[0].h2d_ev.record = MagicMock(side_effect=fail)
        RE("injected", conn.pre_forward, so, batch)
    assert rt.step is None and not w._step_load_keys and not w._step_leased_gva_meta
    assert patched_npu_env.sync.call_count == int(fault != "prepare")
    w.m_store.batch_remove_lease.assert_called_once_with(["held"])
    conn.close()
    assert not rt.scratch
    if fault == "submit":
        RE("stopped", w.register_kv_caches, {})
        RE("stopped", rt.bind, so, batch)
        RE("stopped", w._submit_ready_layer_loads)
        RE("stopped", w._submit_layer_save, 0)
        w.shutdown()
        w.m_store.close.assert_called_once()


@P("fault", ["h2d", "close", "handoff", "query", "shutdown"])
def test_failed_sync_quarantines_workspace_leases_and_store(mock_ops, patched_npu_env, fault):
    def poison():
        w, rt, req = ct.make_step()
        w._step_load_keys, w._step_lease_deadline = {"held"}, float("inf")
        ring = rt._ring[0]
        refs = [weakref.ref(x) for x in (rt, rt.scratch[0], rt.outputs[0], ring.dev_bases)]
        fail = RuntimeError("injected")
        if fault == "h2d":
            ring.h2d_ev.record = lambda *_: setattr(w, "_step_lease_deadline", 0.0)
            ring.h2d_ev.synchronize = MagicMock(side_effect=fail)
            RE("injected", rt.bind, *ct.make_inputs((req, 1)))
        else:
            assert rt.bind(*ct.make_inputs((req, 1)))
        if fault == "close":
            patched_npu_env.sync.side_effect = fail
            RE("injected", rt.close)
        elif fault == "shutdown":
            recv, w.next_layer_to_submit = w.kv_recv_thread, 1
            with patch.object(recv, "is_alive", return_value=True), patch.object(recv, "join") as join:
                RE("did not exit", w.shutdown, join_timeout=0.01)
                join.assert_called_once()
            patched_npu_env.sync.assert_not_called()
        elif fault in ("handoff", "query"):
            _attend(rt)
            rt.finish()
            target, attr = (rt, "take_step_fence") if fault == "handoff" else (rt._completed_slot.ddr_done, "query")
            with patch.object(target, attr, side_effect=fail):
                RE("injected", _finish, w)
        fail.__traceback__ = None
        return w, refs

    w, refs = poison()
    mock_ops.reset_mock()
    gc.collect()
    assert all(r() is not None for r in refs) and refs[0]().is_unsynced
    runtime.SelectedKVConnector(ns(close=w.m_store.close), refs[0]()).close()
    gc.collect()
    assert all(r() is not None for r in refs)
    q1 = (partial(w.attach_selected_kv_runtime, _reader()), partial(w.register_kv_caches, {}))
    for fn in (*q1, w.wait_for_previous_save, w.shutdown):
        RE("unsynchronized", fn)
    assert not (w.m_store.batch_remove_lease.called or w.m_store.close.called) and w._step_load_keys == {"held"}


@P("signal", ["failed_requests", "save_disabled", "layer_load_aborted", "load_disabled"])
def test_bind_declines_soft_preparation_errors(step, signal):
    w, rt, req = step
    native = w.layer_load_tasks
    so, batch = ct.make_inputs((req, 1))
    rt.exporter = MagicMock(side_effect=AssertionError("unexpected export"))
    {
        "failed_requests": lambda: w._failed_requests.add("bad"),
        "save_disabled": w._save_disabled.set,
        "layer_load_aborted": w._layer_load_aborted.set,
        "load_disabled": w.kv_recv_thread.load_disabled.set,
    }[signal]()
    assert not rt.bind(so, batch) and rt.step is None and not rt.is_unsynced and w._step_load_keys == {"held"}
    rt.exporter.assert_not_called()
    assert w.layer_load_tasks is native


@P(
    "when,failure",
    [
        ("before", "recv"),
        ("before", "send"),
        ("before", "cancel"),
        ("export", "recv"),
        ("export", "cancel"),
        ("h2d", "cancel"),
        ("union", "send"),
    ],
)
def test_fatal_and_hard_cancel_take_priority_over_expiry(step, lease_clock, mock_ops, when, failure):
    w, rt, req = step
    so, batch = ct.make_inputs((req, 1))

    def interrupt(*_):
        lease_clock.now = LEASE_TTL
        if failure == "cancel":
            w._step_cancelled.set()
        else:
            getattr(w, f"kv_{failure}_thread")._fatal_error = RuntimeError("boom")
        if when == "export":
            raise ValueError("export failed")

    if when == "before":
        interrupt()
    elif when == "export":
        rt.exporter = interrupt
    elif when == "h2d":
        rt._ring[0].h2d_ev.record = interrupt
    else:
        assert rt.bind(so, batch)
        mock_ops.selected_kv_union_plan.side_effect = interrupt
    action = partial(_attend, rt) if when == "union" else partial(rt.bind, so, batch)
    RE("Layerwise load aborted" if failure == "cancel" else "asynchronous transfer", action)
    assert (rt.step is not None) == (when == "union") and not w.get_block_ids_with_load_errors()
    mock_ops.selected_kv_inplace_copy.assert_not_called()


def test_mid_step_put_only_failure_keeps_selected_and_next_step_healthy(step, mock_ops, lease_clock):
    w, rt, req = step
    w.layerwise_offload = True
    native, leases = w.layer_load_tasks, w._step_leased_gva_meta.copy()
    so, batch = ct.make_inputs((req, 1))
    table = torch.zeros(1, 2, dtype=i32)
    assert rt.bind(so, batch)
    recv = w.kv_recv_thread
    recv._batch_copy = MagicMock(return_value=0)
    w.num_prefetch_layers = 0
    w._submit_ready_layer_loads()
    recv._handle_request(recv.request_queue.get_nowait())
    w.wait_for_layer_load()
    _attend(rt, 0, table=table)

    w._save_disabled.set()
    w._layer_load_aborted.set()
    w.current_layer = 1
    w._submit_ready_layer_loads()
    recv._handle_request(recv.request_queue.get_nowait())
    assert rt._recv_ready(1) and not w.is_layer_get_failed(1)
    w.wait_for_layer_load()
    assert mock_ops.selected_kv_inplace_copy.call_count == 2
    _attend(rt, 1, table=table)
    rt.finish()
    _finish(w)
    assert not w._has_unretired_step()

    w.prepare_layerwise_step(_EMPTY)
    w.layer_load_tasks, w._step_leased_gva_meta, w._step_load_keys = native, leases, {"next"}
    w._step_lease_deadline = lease_clock.now + LEASE_TTL
    assert rt.bind(so, batch)
    _attend(rt, 0, table=table)
    rt.on_layer_load_ready(1)
    _attend(rt, 1, table=table)
    rt.finish()
    _finish(w)
    assert mock_ops.selected_kv_inplace_copy.call_count == 4


@P("fault", ["get", "expired", "expired_during_union"])
def test_mid_step_owner_failure_suppresses_kernels_and_recovers(step, patched_npu_env, mock_ops, lease_clock, fault):
    w, rt, req = step
    w.layerwise_offload = True
    native, leases = w.layer_load_tasks, w._step_leased_gva_meta.copy()
    prev_ev = rt._prev_compute_done = ct.FakeEvent(False)
    # Block 2 is shared with a native request. Only block 1 loses its Main-KV load on expiry.
    dense = ct.make_req("native", 128, 1, [2, 4], [ct.HI_GVA + 2])
    so, batch = ct.make_inputs((req, 1), (dense, 1))
    table, topk = torch.tensor([[1, 2], [2, 4]], dtype=i32), torch.zeros(2, 8, dtype=i32)
    assert rt.bind(so, batch)
    assert w.layer_load_tasks[0][0].shared_block_data.block_mask.tolist() == [True, False]
    ring, recv = rt.step.ring, w.kv_recv_thread
    w.num_prefetch_layers = 0
    w._submit_ready_layer_loads()
    assert prev_ev.synchronized == 1 and rt._prev_compute_done is None
    data0 = recv.request_queue.get_nowait()
    data0.transfer_tasks[0].block_ranges = [LayerBlockRange(req, 0, 2)]
    get_failed = fault == "get"
    recv._batch_copy = MagicMock(return_value=-1 if get_failed else 0)
    recv._handle_request(data0)
    assert w.is_layer_get_failed(0) == w.is_layer_get_failed(1) == get_failed
    w.wait_for_layer_load()

    patched_npu_env.event_log.clear()
    prev_ev2 = rt._prev_compute_done = ct.FakeEvent(False)
    if fault == "expired":
        lease_clock.now = LEASE_TTL
    elif fault == "expired_during_union":
        mock_ops.selected_kv_union_plan.side_effect = lambda *_: setattr(lease_clock, "now", LEASE_TTL)
    _attend(rt, 0, topk, table)
    cp = patched_npu_env.compute_stream.npu_stream
    assert (cp, "wait", ring.h2d_ev) in patched_npu_env.event_log
    assert (cp, "wait", prev_ev2) in patched_npu_env.event_log
    assert rt.step.follower is None
    assert w._save_disabled.is_set() and w._layer_load_aborted.is_set() and not w._step_cancelled.is_set()
    if not get_failed:
        w.current_layer = 1
        w._submit_ready_layer_loads()
        recv._handle_request(recv.request_queue.get_nowait())
        w.wait_for_layer_load()
        assert recv._batch_copy.call_count == 2 and recv._batch_copy.call_args.args[0].size == 3
        assert not recv.load_disabled.is_set() and not w.is_layer_get_failed(1)
    _attend(rt, 1, topk, table)
    assert (cp, "record", ring.ddr_done) in patched_npu_env.event_log
    assert mock_ops.selected_kv_union_plan.call_count == int(fault == "expired_during_union")
    mock_ops.selected_kv_inplace_copy.assert_not_called()
    rt.finish()
    assert (cp, "record", ring.compute_done) in patched_npu_env.event_log
    _finish(w)
    assert w.m_store.batch_remove_lease.call_args_list == ([call(["held"])] if get_failed else [])
    assert not (w._has_unretired_step() or patched_npu_env.sync.called)

    assert w.get_failed_requests() == set()
    assert w.get_block_ids_with_load_errors() == (set(req.block_ids_by_group[0]) if get_failed else {1})
    mock_ops.reset_mock(side_effect=True)
    w.prepare_layerwise_step(_EMPTY)
    w.layer_load_tasks, w._step_leased_gva_meta, w._step_load_keys = native, leases, {"next"}
    w._step_lease_deadline = lease_clock.now + LEASE_TTL
    assert rt.bind(so, batch)
    _attend(rt, 0, topk, table)
    assert (cp, "wait", ring.compute_done) in patched_npu_env.event_log
    rt.on_layer_load_ready(1)
    _attend(rt, 1, topk, table)
    rt.finish()
    _finish(w)
    assert mock_ops.selected_kv_union_plan.call_count == 1 and mock_ops.selected_kv_inplace_copy.call_count == 2
    w.m_store.batch_remove_lease.assert_called_with(["next"])


def test_mid_step_pending_follower_get_failure_drops_follower(step, mock_ops):
    w, rt, req = step
    w.layerwise_offload = True
    table = torch.zeros(1, 2, dtype=i32)
    assert rt.bind(*ct.make_inputs((req, 1)))
    recv = w.kv_recv_thread
    recv._batch_copy = MagicMock(side_effect=[0, -1])
    w.num_prefetch_layers = 0
    w._submit_ready_layer_loads()
    recv._handle_request(recv.request_queue.get_nowait())
    w.wait_for_layer_load()
    _attend(rt, 0, table=table)
    assert rt.step.follower is not None and rt.step.follower.copy_done is None

    w.current_layer = 1
    w._submit_ready_layer_loads()
    data1 = recv.request_queue.get_nowait()
    data1.transfer_tasks[0].block_ranges = [LayerBlockRange(req, 0, 2)]
    recv._handle_request(data1)
    assert w.is_layer_get_failed(1) and not w.is_layer_get_failed(0)
    w.wait_for_layer_load()
    rt.on_layer_load_ready(1)
    assert 1 not in rt.step.slots_ready and rt.step.follower.copy_done is None
    _attend(rt, 1, table=table)
    assert rt.step.follower is None and mock_ops.selected_kv_inplace_copy.call_count == 1
    rt.finish()
    _finish(w)


@P("signal", ["get_failure", "expiry"])
def test_launched_follower_joins_copy_done(step, patched_npu_env, mock_ops, lease_clock, signal):
    w, rt, req = step
    table = torch.zeros(1, 2, dtype=i32)
    assert rt.bind(*ct.make_inputs((req, 1)))
    recv, ring = w.kv_recv_thread, rt.step.ring
    recv._batch_copy = MagicMock(return_value=0)
    w.num_prefetch_layers = 0
    for layer in range(2):
        w.current_layer = layer
        w._submit_ready_layer_loads()
        recv._handle_request(recv.request_queue.get_nowait())
        w.wait_for_layer_load()
    _attend(rt, 0, table=table)
    assert rt.step.follower is not None and (copy_done := rt.step.follower.copy_done) is not None

    if signal == "get_failure":
        recv._record_failed_get_layer(1)
    else:
        lease_clock.now = LEASE_TTL
        rt.on_layer_load_ready(1)
    patched_npu_env.event_log.clear()
    _attend(rt, 1, table=table)
    cp = patched_npu_env.compute_stream.npu_stream
    wait_idx = patched_npu_env.event_log.index((cp, "wait", copy_done))
    ddr_idx = patched_npu_env.event_log.index((cp, "record", ring.ddr_done))
    assert wait_idx < ddr_idx and rt.step.follower is None
    rt.finish()
    _finish(w)
    assert not w.has_preparation_load_errors()
    assert mock_ops.selected_kv_inplace_copy.call_count == 2


def test_mid_step_prefetched_follower_succeeds_when_later_layer_fails(mock_ops, lease_clock):
    w, rt, req = ct.make_step(layers=3)
    w._step_load_keys, w._step_lease_deadline = {"held"}, LEASE_TTL
    w.layerwise_offload = True
    table = torch.zeros(1, 2, dtype=i32)
    assert rt.bind(*ct.make_inputs((req, 1)))
    recv = w.kv_recv_thread
    recv._batch_copy = MagicMock(side_effect=[0, 0, -1])
    w.num_prefetch_layers = 2
    w._submit_ready_layer_loads()
    for _ in range(3):
        data = recv.request_queue.get_nowait()
        data.transfer_tasks[0].block_ranges = [LayerBlockRange(req, 0, 2)]
        if data.load_gate is not None:
            data.load_gate.record()
        recv._handle_request(data)
    assert recv.load_disabled.is_set() and rt._recv_ready(1)
    assert not w.is_layer_get_failed(0) and not w.is_layer_get_failed(1) and w.is_layer_get_failed(2)

    w.wait_for_layer_load()
    _attend(rt, 0, table=table)
    assert mock_ops.selected_kv_inplace_copy.call_count == 2 and rt.step.follower is not None
    w.current_layer = 1
    w.wait_for_layer_load()
    _attend(rt, 1, table=table)
    assert rt.step.follower is None
    w.current_layer = 2
    w.wait_for_layer_load()
    _attend(rt, 2, table=table)
    assert mock_ops.selected_kv_inplace_copy.call_count == 2
    rt.finish()
    _finish(w)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Unit tests for opt-in ACLGraph target sampling and speculative verification."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest
import torch
from vllm.config import SpeculativeConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from vllm_ascend import ascend_config as acfg_mod
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.model_states.diffusion_gemma import AscendDiffusionGemmaModelState as DiffState
from vllm_ascend.worker.v2.sample import aclgraph as mod

_HW_PROFILE = "vllm_ascend.device.hardware_profile.get_current_hardware_profile"
_FALLBACK_KW: dict[str, Any] = {"max_num_reqs": 4, "max_num_tokens": 12, "decode_query_len": 3, "num_spec_steps": 2}


def _stream() -> NS:
    w: list[Any] = []
    return NS(waited_on=w, wait_stream=w.append)


class _RecordingGraph:
    fn: Any = None

    def replay(self) -> None:
        self.fn()


def _fake_model_state(w: torch.Tensor) -> NS:
    ms = NS(num_new_sampled_tokens_per_step=1, supports_target_sampling_aclgraph=True, last_hidden=None)

    def _compute(h: torch.Tensor) -> torch.Tensor:
        ms.last_hidden = h.clone()
        return h.float() @ w.t()

    ms.compute_sample_logits = _compute
    return ms


def _make_runner(**kw: Any) -> tuple[NPUModelRunner, mod.TargetSamplingAclGraphRunner]:
    n, vocab = kw.get("max_num_reqs", 6), kw.get("vocab_size", 16)
    k, dscale = kw.get("num_spec_steps", 0), kw.get("draft_temp_scale", 1.0)
    buf = lambda dt: NS(gpu=(t := torch.zeros(n, dtype=dt)), np=t.numpy(), copy_to_uva=lambda: None)
    temp, req_st = buf(torch.float32), NS(prefill_len=buf(torch.int32))
    st = NS(max_num_reqs=n, vocab_size=vocab, temperature=temp, seeds_set=np.zeros(n, bool))
    st.num_logprobs, st.top_k, st.seeds = np.full(n, -1), buf(torch.int32), buf(torch.int64)
    st.top_p, st.min_p = buf(torch.float32), buf(torch.float32)
    if not vllm_version_is("0.34.0"):
        st.draft_temperature_scale, st.draft_temperature = dscale, temp if dscale == 1.0 else buf(torch.float32)
    st.top_k.np[:], st.top_p.np[:] = vocab, 1.0
    for fn in ("add_request", "masks_logits", "max_num_logprobs"):
        setattr(st, fn, getattr(SamplingStates, fn).__get__(st, NS))
    s = Sampler.__new__(Sampler)
    s.compute_nans = s.use_fp64_gumbel = s.return_sampling_mask = False
    s.logprobs_mode, s.num_speculative_tokens, s.trace_replay_state = "raw_logprobs", 1, None
    s.needs_logits_processing, s.may_mask_logits = np.zeros(n, bool), np.zeros(n, bool)
    s.sampling_states, s.req_states = st, req_st  # type: ignore[assignment]
    s.thinking_budget_state = NS(add_request=lambda _i, _p: False)  # type: ignore[assignment]
    s.logprob_token_ids_state = NS(add_request=lambda _i, _p: None, max_num_token_ids=lambda _x: 0)  # type: ignore
    pen = lambda _i, p: (p.repetition_penalty, p.frequency_penalty, p.presence_penalty) != (1.0, 0.0, 0.0)
    s.logits_processors = [NS(add_request=pen)]  # type: ignore[list-item]
    spec_cfg = SpeculativeConfig(method="ngram", num_speculative_tokens=k, prompt_lookup_max=2) if k > 0 else None
    mr = NPUModelRunner.__new__(NPUModelRunner)
    mr.is_last_pp_rank, mr.device, mr.dtype, mr.max_num_reqs = True, torch.device("cpu"), torch.float32, n
    mr.max_num_tokens, mr.vocab_size = kw.get("max_num_tokens", 16), vocab
    mr.decode_query_len, mr.num_speculative_steps = kw.get("decode_query_len", 1), k
    mr.vllm_config = NS(parallel_config=NS(tensor_parallel_size=kw.get("tp_size", 1)))  # type: ignore[assignment]
    cc = NS(decode_cudagraph_capture_request_sizes=kw.get("req_sizes"), max_cudagraph_capture_size=0)
    cc.cudagraph_capture_sizes, cc.max_decode_cudagraph_capture_tokens = kw.get("capture_sizes", [1, 4]), 0
    ac = NS(ascend_compilation_config=NS(enable_target_sampling_aclgraph=True, enable_static_kernel=False))
    mr.compilation_config, mr.ascend_config = cc, ac  # type: ignore[assignment]
    mr.model_config = NS(enforce_eager=False, get_hidden_size=lambda: 4)  # type: ignore[assignment]
    mr.cudagraph_manager = NS(needs_capture=lambda: True, pool=(11, 22), capture_stream=_stream())  # type: ignore
    mr.speculator = NS(draft_logits=kw["draft_logits"]) if kw.get("draft_logits") is not None else None  # type: ignore
    mr.model_state = kw.get("model_state") or _fake_model_state(kw.get("weight", torch.eye(vocab, 4)))  # type: ignore
    mr.rejection_sampler = RejectionSampler(s, spec_cfg, torch.device("cpu")) if spec_cfg else None
    mr.output_copy_stream, mr.sampler, mr.req_states = _stream(), s, req_st  # type: ignore[assignment]
    mr._target_sampling_graph_runner = mod.TargetSamplingAclGraphRunner(mr)
    return mr, mr._target_sampling_graph_runner


def _make_batch(idx, exp, lp, cu, sl, pos, ids, *, li=None, num_drafts=0) -> NS:
    t64, t32 = lambda v: torch.tensor(v, dtype=torch.int64), lambda v: torch.tensor(v, dtype=torch.int32)
    b = NS(num_reqs=len(idx), num_draft_tokens=num_drafts, idx_mapping_np=np.array(idx, np.intp))
    li = list(range(len(exp))) if li is None else li
    b.logits_indices, b.idx_mapping, b.expanded_idx_mapping, b.positions = t64(li), t64(idx), t64(exp), t64(pos)
    b.expanded_local_pos, b.cu_num_logits, b.seq_lens, b.input_ids = t32(lp), t32(cu), t32(sl), t32(ids)
    return b


def _ref_cat_sample(logits, exp_idx, temp, seed, pos, apply_temperature, **_kw):
    out = []
    for i, r in enumerate(exp_idx.tolist()):
        t = float(temp[r]) if r >= 0 else 0.0
        rl = logits[i].float() / t if (t and apply_temperature) else logits[i].float()
        g = torch.Generator().manual_seed(abs(int(seed[r]) ^ (int(pos[i]) + 17)) % (2**31 - 1)) if t else None
        out.append(int(torch.multinomial(torch.softmax(rl, -1), 1, generator=g)) if g else int(rl.argmax()))
    return torch.tensor(out, dtype=torch.int64)


def _make_ref_rej(sentinel_idx: int, draft_ptr: int | None, records: list[dict[str, Any]]):
    def _ref(t_logits, d_logits, d_tok, cu, pos, idx, exp_idx, local_pos, temp, seed, k, _r=None, **kw):
        assert (d_logits is None) == (draft_ptr is None)
        assert draft_ptr is None or (d_logits is not None and d_logits.data_ptr() == draft_ptr)
        n_reqs, n_logits, live = cu.shape[0] - 1, t_logits.shape[0], int(cu[-1])
        assert t_logits.dtype == torch.float32 and d_tok.shape[0] == n_logits + 1 and live < n_logits
        assert (local_pos[live:] == 0).all() and (d_tok[live:] == -1).all() and (pos[live:] == 0).all()
        assert float(temp[sentinel_idx]) == 0.0 and int(seed[sentinel_idx]) == 0
        dt = kw.get("draft_temperature")
        if not vllm_version_is("0.34.0"):
            assert dt is not None and dt.shape == temp.shape and float(dt[sentinel_idx]) == 0.0
        sampled, ns = torch.zeros((n_reqs, k + 1), dtype=torch.int64), torch.zeros(n_reqs, dtype=torch.int32)
        for r in range(n_reqs):
            s, e = int(cu[r]), int(cu[r + 1])
            if s == e:
                assert int(exp_idx[s]) == sentinel_idx and int(d_tok[s + 1]) == -1
                ns[r] = 1
                continue
            for step in range(e - s - 1):
                dtok, ttok = int(d_tok[s + step + 1]), int(t_logits[s + step].argmax())
                sampled[r, step] = ttok
                if dtok < 0 or dtok != ttok:
                    ns[r] = step + 1
                    break
            else:
                sampled[r, e - s - 1], ns[r] = int(t_logits[e - 1].argmax()), e - s
        dt_vals = [float(dt[int(r)]) for r in idx] if dt is not None else None
        records.append({"draft_sampled": d_tok[:live].tolist(), "draft_temp": dt_vals})
        return sampled, ns

    return _ref


@pytest.fixture
def rt(monkeypatch: pytest.MonkeyPatch):
    main_s, pools, mp = _stream(), [], monkeypatch.setattr  # type: ignore[var-annotated]
    orig = mod.TargetSamplingAclGraphRunner._capture_single_bucket
    n_sr = lambda ns, sl, cu, i, pl: (n := ns.masked_fill(c := sl < pl[i], 0), (cu[1:] - cu[:-1] - n).masked_fill(c, 0))
    apply_t = lambda lg, ei, t: lg.copy_(lg.float() / torch.where(((v := t[ei, None]) != 0) & (v != 1), v, 1.0))

    def _pool(p: Any, _c: Any):
        pools.append(p)
        return nullcontext(p)

    def _rec(self, bucket, **kw):
        g = orig(self, bucket, **kw)
        g.fn = lambda: self._run_bucket_body(bucket, kw["model_state"], kw["draft_tensor"])
        return g

    mp(mod, "capture_pool", _pool)
    mp(mod, "graph_capture", lambda _d, s=None: nullcontext(NS(stream=s or _stream())))
    mp(mod, "set_current_vllm_config", lambda _c: nullcontext())
    mp(mod, "lmhead_tp_enable", lambda: False)
    mp(mod, "get_ascend_config", lambda: NS(rejection_sampler_config=acfg_mod.RejectionSamplerConfig()))
    mp(mod, "categorical_sample", _ref_cat_sample)
    mp(mod, "apply_temperature", apply_t)
    mp(mod, "get_num_sampled_and_rejected", n_sr)
    mp(mod.TargetSamplingAclGraphRunner, "_capture_single_bucket", _rec)
    mp(torch.npu, "NPUGraph", _RecordingGraph, raising=False)
    mp(torch.npu, "graph", lambda _g, **_kw: nullcontext(), raising=False)
    mp(torch.npu, "current_stream", lambda: main_s, raising=False)
    mp(torch.npu, "mem_get_info", lambda: (1000, 2000), raising=False)
    for fn in ("synchronize", "empty_cache"):
        mp(torch.npu, fn, lambda: None, raising=False)
    return main_s, pools


def test_opt_in_buckets_and_empty_request_sizes(monkeypatch: pytest.MonkeyPatch, rt: Any):
    monkeypatch.setattr(_HW_PROFILE, lambda: NS(supports=lambda *_: True))
    assert acfg_mod.AscendCompilationConfig().enable_target_sampling_aclgraph is False
    assert AscendModelState.supports_target_sampling_aclgraph and not DiffState.supports_target_sampling_aclgraph
    b_kw: dict[str, Any] = {"max_num_reqs": 256, "max_num_tokens": 4096, "decode_query_len": 8}
    reg, spec = mod.build_target_sampling_buckets(
        [1, 64, 256], **b_kw, max_chunk_logits=1765, include_speculative=True, max_decode_tokens=512
    )
    assert reg == tuple(mod.TargetSamplingGraphBucket(s, s, False) for s in (1, 64, 256))
    assert spec == tuple(mod.TargetSamplingGraphBucket(r, n, True) for r, n in ((1, 8), (64, 512), (256, 512)))
    mr, runner = _make_runner(req_sizes=[], capture_sizes=[1, 4, 8])
    assert runner.capture(mr) == 0 and not runner.is_captured
    # When decode_cudagraph_capture_request_sizes is None under spec decode,
    # token capture_sizes must be converted to request counts (// decode_query_len).
    monkeypatch.setattr(mod, "rejection_sample", _make_ref_rej(32, None, []))
    mr_tok, runner_tok = _make_runner(
        max_num_reqs=32, max_num_tokens=64, decode_query_len=8, num_spec_steps=7, capture_sizes=[8, 16, 24]
    )
    assert runner_tok.capture(mr_tok) >= 0 and runner_tok.is_captured
    assert [b.num_reqs for b in runner_tok._regular_buckets] == [1, 2, 3]
    assert [(b.num_reqs, b.num_logits) for b in runner_tok._spec_buckets] == [(1, 8), (2, 16), (3, 24)]


def test_enable_sleep_mode_fail_fast(monkeypatch: pytest.MonkeyPatch, tmp_path: Any):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_HW_PROFILE, lambda: NS(supports=lambda *_: True))
    vc = VllmConfig(additional_config={"ascend_compilation_config": {"enable_target_sampling_aclgraph": True}})
    vc.model_config = NS(enable_sleep_mode=True, architectures=[], hf_text_config=NS())  # type: ignore[assignment]
    try:
        with pytest.raises(ValueError, match="enable_sleep_mode"):
            acfg_mod.init_ascend_config(vc)
    finally:
        acfg_mod.clear_ascend_config()


def test_regular_sampling_capture_replay_and_chunked_prefill(monkeypatch: pytest.MonkeyPatch, rt: Any):
    torch.manual_seed(7)
    main_s, pools, mem = rt[0], rt[1], iter([1000, 880, 1000, 850])
    monkeypatch.setattr(torch.npu, "mem_get_info", lambda: (next(mem), 2000), raising=False)
    mr, runner = _make_runner(weight=torch.randn(16, 4))
    for r, sp, pl in ((1, SamplingParams(temperature=0.0), 10), (3, SamplingParams(temperature=0.7, seed=42), 5)):
        mr.sampler.add_request(r, sp)
        mr.req_states.prefill_len.gpu[r] = pl
    assert runner.capture(mr, profile_only=True) == 120 and not runner.is_captured
    assert runner.capture(mr, profile_only=False) == 150 and (11, 22) in pools and len(runner._graphs) == 2
    hidden = torch.randn(6, 4)
    batch = _make_batch([1, 3], [1, 3], [0, 0], [0, 1, 2], [4, 6], [0, 1, 3, 4, 5, 5], list(range(6)), li=[2, 5])
    empty_g = GrammarOutput(structured_output_request_ids=[], grammar_bitmask=np.empty((0, 1), np.int32))
    res1 = runner.try_replay(mr, hidden, batch, empty_g)  # type: ignore[arg-type]
    assert res1 is not None and mr.output_copy_stream in main_s.waited_on
    st, pos = mr.sampler.sampling_states, batch.positions[batch.logits_indices]
    logits = mr.model_state.compute_sample_logits(hidden[batch.logits_indices])
    exp = _ref_cat_sample(logits, batch.idx_mapping, st.temperature.gpu, st.seeds.gpu, pos, True)
    assert res1[1].tolist() == [0, 1] and res1[2].tolist() == [0, 0]
    assert torch.equal(res1[0].sampled_token_ids, exp.view(-1, 1))
    batch.seq_lens = torch.tensor([10, 7], dtype=torch.int32)
    assert (r2 := runner.try_replay(mr, hidden, batch, None)) is not None  # type: ignore[arg-type]
    assert r2[1].tolist() == [1, 1] and r2[2].tolist() == [0, 0]


def test_speculative_varlen_replay_shrinking_and_sentinel_staging(monkeypatch: pytest.MonkeyPatch, rt: Any):
    main_s, pp_s, records = rt[0], _stream(), []  # type: ignore[var-annotated]
    dc = DraftLogitsCache(6, 4, 12, dtype=torch.float32, fill=0.0, device="cpu", sharded=False)
    monkeypatch.setattr(mod, "rejection_sample", _make_ref_rej(6, dc.values.data_ptr(), records))
    skw: dict[str, Any] = {"max_num_tokens": 8, "vocab_size": 12, "decode_query_len": 5, "num_spec_steps": 4}
    mr, runner = _make_runner(**skw, req_sizes=[1, 4], draft_logits=dc, draft_temp_scale=0.5)
    mr.pp_handler = NS(broadcast_stream=pp_s)  # type: ignore[assignment]
    for r, t, s, pl in ((0, 0.8, 11, 3), (2, 0.0, None, 3), (4, 0.0, None, 8)):
        mr.sampler.add_request(r, SamplingParams(temperature=t, seed=s))
        mr.req_states.prefill_len.gpu[r] = pl
    assert runner.capture(mr) >= 0 and runner.is_captured
    hidden = torch.nn.functional.one_hot(torch.tensor([1, 2, 3, 0, 2, 1, 3, 0]), 4).float() * 4.0
    ea, la = [0, 0, 0, 0, 2, 2, 4, 4], [0, 1, 2, 3, 0, 1, 0, 1]
    pa, ia = [5, 6, 7, 8, 5, 6, 6, 7], [9, 1, 0, 3, 9, 2, 9, 3]
    ba = _make_batch([0, 2, 4], ea, la, [0, 4, 6, 8], [9, 7, 8], pa, ia, num_drafts=5)
    records.clear()
    res_a = runner.try_replay(mr, hidden, ba, None)  # type: ignore[arg-type]
    assert res_a is not None and mr.output_copy_stream in main_s.waited_on and pp_s in main_s.waited_on
    assert res_a[1].tolist() == [2, 2, 1] and res_a[2].tolist() == [2, 0, 1] and records[0]["draft_sampled"][-1] == -1
    assert res_a[0].sampled_token_ids[0, :2].tolist() == [1, 2] and res_a[0].sampled_token_ids[2, :1].tolist() == [3]
    if not vllm_version_is("0.34.0"):
        assert records[0]["draft_temp"][:3] == pytest.approx([0.4, 0.0, 0.0])
    mr.req_states.prefill_len.gpu = torch.tensor([3, 3, 3, 3, 8, 3, 99], dtype=torch.int32)
    pb, ib = [7, 8, 9, 6, 7], [9, 1, 2, 9, 0]
    bb = _make_batch([0, 2], [0, 0, 0, 2, 6], [0, 1, 2, 0, 0], [0, 3, 5], [11, 9], pb, ib, num_drafts=2)
    res_b = runner.try_replay(mr, hidden[:5], bb, None)  # type: ignore[arg-type]
    assert res_b is not None and mr.model_state.last_hidden is not None and runner._buffers is not None
    assert (mr.model_state.last_hidden[5:] == 0.0).all() and runner._buffers.prefill_len[6].item() == 0
    assert res_b[1].tolist() == [3, 2] and res_b[2].tolist() == [0, 0]


@pytest.mark.parametrize(
    ("owner", "attr", "val", "expected"),
    [
        ("sampler", "use_fp64_gumbel", True, (False, False)),
        ("model_state", "supports_target_sampling_aclgraph", False, (False, False)),
        ("rejection_sampler", "enable_adaptive_verification", True, (True, False)),
    ],
)
def test_runner_eligibility_gates(
    monkeypatch: pytest.MonkeyPatch, rt: Any, owner: str, attr: str, val: bool, expected: tuple[bool, bool]
):
    mr, _ = _make_runner(**_FALLBACK_KW, req_sizes=[2])
    setattr(getattr(mr, owner), attr, val)
    assert mod.TargetSamplingAclGraphRunner.is_supported_runner(mr) == expected
    mr_ub, _ = _make_runner(**_FALLBACK_KW, req_sizes=[2])
    mr_ub.ubatch_runner = object()  # type: ignore[attr-defined]
    assert mod.TargetSamplingAclGraphRunner.is_supported_runner(mr_ub) == (False, False)
    mr_bi, _ = _make_runner(**_FALLBACK_KW, req_sizes=[2])
    monkeypatch.setattr(mod.envs_vllm, "VLLM_BATCH_INVARIANT", True)
    assert mod.TargetSamplingAclGraphRunner.is_supported_runner(mr_bi) == (False, False)


def test_per_step_fallbacks(monkeypatch: pytest.MonkeyPatch, rt: Any):
    dc = DraftLogitsCache(4, 2, 16, dtype=torch.float32, fill=0.0, device="cpu")
    monkeypatch.setattr(mod, "rejection_sample", _make_ref_rej(4, dc.values.data_ptr(), []))
    mr, runner = _make_runner(**_FALLBACK_KW, req_sizes=[2], draft_logits=dc)
    assert runner.capture(mr) >= 0 and runner.is_captured
    hidden, li, im, im_np = torch.zeros((3, 4)), torch.arange(3), torch.tensor([0]), np.array([0], np.intp)
    batch = NS(num_reqs=1, num_draft_tokens=2, logits_indices=li, idx_mapping=im, idx_mapping_np=im_np)
    for kw in ({"top_p": 0.9}, {"top_k": 4}, {"min_p": 0.05}, {"repetition_penalty": 1.2}, {"logprobs": 1}):
        mr.sampler.add_request(0, SamplingParams(**kw))  # type: ignore[arg-type]
        assert runner.try_replay(mr, hidden, batch, None) is None  # type: ignore[arg-type]
    mr.sampler.add_request(0, SamplingParams(temperature=0.0))
    active_g = GrammarOutput(structured_output_request_ids=["r0"], grammar_bitmask=np.ones((3, 1), np.int32))
    assert runner.try_replay(mr, hidden, batch, active_g) is None  # type: ignore[arg-type]
    mr.speculator.draft_logits = DraftLogitsCache(4, 2, 16, dtype=torch.float32, fill=0.0, device="cpu")  # type: ignore
    assert runner.try_replay(mr, hidden, batch, None) is None  # type: ignore[arg-type]
    mr.speculator.draft_logits = dc  # type: ignore[union-attr]
    oversized = NS(**vars(batch) | {"num_reqs": 3, "idx_mapping_np": np.array([0, 0, 0], np.intp)})
    assert runner.try_replay(mr, hidden, oversized, None) is None  # type: ignore[arg-type]
    if not vllm_version_is("0.34.0"):
        monkeypatch.setattr(mr, "masked_token_ids", torch.tensor([0, 2], dtype=torch.int64), raising=False)
        assert runner.try_replay(mr, hidden, batch, None) is None  # type: ignore[arg-type]
        assert mr._capture_target_sampling_graphs() == 0


def test_shutdown_and_tp_capture_failure(monkeypatch: pytest.MonkeyPatch, rt: Any):
    mr, runner = _make_runner()
    assert mr._capture_target_sampling_graphs() >= 0 and runner.is_captured
    events: list[str] = []
    monkeypatch.setattr("vllm_ascend.distributed.expert_transfer.expert_offload_utils.shutdown", lambda _r: None)
    monkeypatch.setattr("vllm.v1.worker.gpu.model_runner.GPUModelRunner.shutdown", lambda _s: events.append("super"))
    mr.shutdown()
    assert events == ["super"] and not runner.is_captured
    boom_fn = lambda _h: (_ for _ in ()).throw(RuntimeError("unsupported op"))
    boom = NS(num_new_sampled_tokens_per_step=1, supports_target_sampling_aclgraph=True, compute_sample_logits=boom_fn)
    assert (r1 := _make_runner(tp_size=1, model_state=boom))[1].capture(r1[0]) == 0 and not r1[1].is_captured
    mr2, r2 = _make_runner(tp_size=2, model_state=boom)
    with pytest.raises(RuntimeError, match="unsupported op"):
        r2.capture(mr2)
    assert not r2.is_captured


def test_bare_runner_guards_missing_target_sampling_attr(monkeypatch: pytest.MonkeyPatch, rt: Any):
    monkeypatch.delattr(NPUModelRunner, "_target_sampling_graph_runner", raising=False)
    bare = NPUModelRunner.__new__(NPUModelRunner)
    comp_cfg = NS(enable_static_kernel=False, enable_npugraph_ex=False)
    bare.ascend_config = NS(ascend_compilation_config=comp_cfg)  # type: ignore[assignment]
    events: list[str] = []
    monkeypatch.setattr("vllm_ascend.distributed.expert_transfer.expert_offload_utils.shutdown", lambda _r: None)
    monkeypatch.setattr("vllm.v1.worker.gpu.model_runner.GPUModelRunner.shutdown", lambda _s: events.append("super"))
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    monkeypatch.setattr("vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample", lambda _s, _h, _b, _g: "eager")

    bare.shutdown()
    assert events == ["super"]
    assert bare.sample(None, None, None) == "eager"

    mr_cap, _ = _make_runner()
    del mr_cap._target_sampling_graph_runner
    assert mr_cap._capture_target_sampling_graphs() >= 0
    assert mr_cap._target_sampling_graph_runner is not None and mr_cap._target_sampling_graph_runner.is_captured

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

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.config import SpeculativeConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from vllm_ascend.ascend_config import AscendCompilationConfig, RejectionSamplerConfig
from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.sample import aclgraph as aclgraph_mod
from vllm_ascend.worker.v2.sample.aclgraph import (
    TargetSamplingAclGraphRunner,
    TargetSamplingGraphBucket,
    build_target_sampling_buckets,
)


class _CpuBuf:
    def __init__(self, size: int, dtype: torch.dtype) -> None:
        self.gpu = torch.zeros(size, dtype=dtype, device="cpu")
        self.np = self.gpu.numpy()

    def copy_to_uva(self) -> None:
        pass


class _FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name
        self.waited_on: list[Any] = []

    def wait_stream(self, other: Any) -> None:
        self.waited_on.append(other)


class _RecordingGraph:
    def __init__(self) -> None:
        self.fn: Any = None

    def replay(self) -> None:
        assert self.fn is not None
        self.fn()


class _FakeModelState:
    num_new_sampled_tokens_per_step = 1

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight, self.last_hidden = weight, None

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.last_hidden = hidden_states.clone()
        return hidden_states.float() @ self.weight.t()


@contextmanager
def _null_ctx():
    yield


def _make_real_sampler(max_num_reqs: int, vocab_size: int) -> tuple[Sampler, SimpleNamespace]:
    sampler = Sampler.__new__(Sampler)
    sampler.logprobs_mode, sampler.compute_nans = "raw_logprobs", False
    sampler.use_fp64_gumbel, sampler.num_speculative_tokens = False, 1
    sampler.return_sampling_mask, sampler.trace_replay_state = False, None
    sampler.needs_logits_processing = np.zeros(max_num_reqs, dtype=bool)
    sampler.may_mask_logits = np.zeros(max_num_reqs, dtype=bool)
    states = SimpleNamespace(
        max_num_reqs=max_num_reqs,
        vocab_size=vocab_size,
        temperature=_CpuBuf(max_num_reqs, torch.float32),
        top_k=_CpuBuf(max_num_reqs, torch.int32),
        top_p=_CpuBuf(max_num_reqs, torch.float32),
        min_p=_CpuBuf(max_num_reqs, torch.float32),
        seeds=_CpuBuf(max_num_reqs, torch.int64),
        seeds_set=np.zeros(max_num_reqs, dtype=bool),
        num_logprobs=np.full(max_num_reqs, -1, dtype=np.int32),
    )
    states.top_k.np.fill(vocab_size)
    states.top_p.np.fill(1.0)
    states.add_request = SamplingStates.add_request.__get__(states, SimpleNamespace)
    states.masks_logits = SamplingStates.masks_logits.__get__(states, SimpleNamespace)
    states.max_num_logprobs = SamplingStates.max_num_logprobs.__get__(states, SimpleNamespace)
    sampler.sampling_states = states  # type: ignore[assignment]
    sampler.logits_processors = [
        SimpleNamespace(
            add_request=lambda _i, p: bool(
                p.repetition_penalty != 1.0 or p.frequency_penalty != 0.0 or p.presence_penalty != 0.0
            )
        )
    ]  # type: ignore[list-item]
    sampler.thinking_budget_state = SimpleNamespace(add_request=lambda _i, _p: False)  # type: ignore[assignment]
    sampler.logprob_token_ids_state = SimpleNamespace(add_request=lambda _i, _p: None, max_num_token_ids=lambda _idx: 0)  # type: ignore[assignment]
    req_states = SimpleNamespace(prefill_len=_CpuBuf(max_num_reqs, torch.int32))
    sampler.req_states = req_states  # type: ignore[assignment]
    return sampler, req_states


def _make_real_rejection_sampler(sampler: Sampler, num_spec_steps: int) -> RejectionSampler:
    cfg = SpeculativeConfig(
        method="ngram", num_speculative_tokens=num_spec_steps, prompt_lookup_max=2, rejection_sample_method="standard"
    )
    return RejectionSampler(sampler, cfg, torch.device("cpu"))


def _make_runner(
    *,
    max_num_reqs: int = 6,
    max_num_tokens: int = 16,
    vocab_size: int = 16,
    hidden_size: int = 4,
    decode_query_len: int = 1,
    num_speculative_steps: int = 0,
    tp_size: int = 1,
) -> TargetSamplingAclGraphRunner:
    vllm_cfg = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp_size))
    return TargetSamplingAclGraphRunner(
        vllm_cfg,  # type: ignore[arg-type]
        torch.device("cpu"),
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        hidden_dtype=torch.float32,
        decode_query_len=decode_query_len,
        num_speculative_steps=num_speculative_steps,
    )


def _make_batch(
    *,
    idx: list[int],
    expanded_idx: list[int],
    local_pos: list[int],
    cu: list[int],
    seq_lens: list[int],
    positions: list[int],
    input_ids: list[int],
    logits_indices: list[int] | None = None,
    num_draft_tokens: int = 0,
) -> SimpleNamespace:
    li = logits_indices if logits_indices is not None else list(range(len(expanded_idx)))
    return SimpleNamespace(
        num_reqs=len(idx),
        num_draft_tokens=num_draft_tokens,
        logits_indices=torch.tensor(li, dtype=torch.int64),
        idx_mapping=torch.tensor(idx, dtype=torch.int64),
        idx_mapping_np=np.array(idx, dtype=np.intp),
        expanded_idx_mapping=torch.tensor(expanded_idx, dtype=torch.int64),
        expanded_local_pos=torch.tensor(local_pos, dtype=torch.int32),
        cu_num_logits=torch.tensor(cu, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        input_ids=torch.tensor(input_ids, dtype=torch.int32),
    )


def _ref_apply_temperature(logits: torch.Tensor, expanded_idx: torch.Tensor, temp: torch.Tensor) -> None:
    for row in range(logits.shape[0]):
        t = float(temp[int(expanded_idx[row])].item())
        if t != 0.0 and t != 1.0:
            logits[row] = logits[row].float() / t


def _ref_categorical_sample(
    logits: torch.Tensor,
    expanded_idx: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    **_kwargs: Any,
) -> torch.Tensor:
    out = torch.empty(logits.shape[0], dtype=torch.int64)
    for row in range(logits.shape[0]):
        req_idx = int(expanded_idx[row].item())
        t = float(temperature[req_idx].item()) if req_idx >= 0 else 0.0
        row_logits = logits[row].float() / t if (t != 0.0 and apply_temperature) else logits[row].float()
        if t != 0.0:
            s = abs(int(seed[req_idx].item()) ^ (int(pos[row].item()) + 17)) % (2**31 - 1)
            gen = torch.Generator().manual_seed(s)
            out[row] = int(torch.multinomial(torch.softmax(row_logits, dim=-1), 1, generator=gen).item())
        else:
            out[row] = int(torch.argmax(row_logits).item())
    return out


def _ref_get_num_sampled_and_rejected(
    num_sampled: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Mirror upstream in-place update of num_sampled.
    num_rejected = torch.empty_like(num_sampled)
    for r in range(idx_mapping.shape[0]):
        is_chunked = int(seq_lens[r].item()) < int(prefill_len[int(idx_mapping[r].item())].item())
        ns = 0 if is_chunked else int(num_sampled[r].item())
        num_sampled[r] = ns
        num_rejected[r] = 0 if is_chunked else int(cu_num_logits[r + 1].item() - cu_num_logits[r].item()) - ns
    return num_sampled, num_rejected


def _make_ref_rejection_sample(sentinel_idx: int, expected_draft_ptr: int | None, records: list[dict[str, Any]]):
    def _ref(
        target_logits,
        draft_logits,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
        num_spec_steps,
        _rates=None,
        **_kwargs,
    ):
        assert (draft_logits is None) == (expected_draft_ptr is None)
        if expected_draft_ptr is not None:
            assert draft_logits is not None and draft_logits.data_ptr() == expected_draft_ptr
        num_reqs, num_logits = cu_num_logits.shape[0] - 1, target_logits.shape[0]
        live_logits = int(cu_num_logits[num_reqs].item())
        assert target_logits.dtype == torch.float32 and draft_sampled.shape[0] == num_logits + 1
        assert live_logits < num_logits and bool((expanded_local_pos[live_logits:] == 0).all())
        assert bool((draft_sampled[live_logits:] == -1).all()) and bool((pos[live_logits:] == 0).all())
        assert float(temperature[sentinel_idx].item()) == 0.0 and int(seed[sentinel_idx].item()) == 0

        sampled = torch.zeros((num_reqs, num_spec_steps + 1), dtype=torch.int64)
        num_sampled = torch.zeros((num_reqs,), dtype=torch.int32)
        padded_reqs = 0
        for r in range(num_reqs):
            start, end = int(cu_num_logits[r].item()), int(cu_num_logits[r + 1].item())
            if start == end:
                padded_reqs += 1
                assert start < num_logits and int(expanded_idx_mapping[start].item()) == sentinel_idx
                assert int(draft_sampled[start + 1].item()) == -1
                num_sampled[r] = 1
                continue
            accepted = 0
            for step in range(end - start - 1):
                row = start + step
                assert int(expanded_local_pos[row + 1].item()) != 0
                draft_tok, target_tok = int(draft_sampled[row + 1].item()), int(torch.argmax(target_logits[row]).item())
                if draft_tok >= 0 and draft_tok == target_tok:
                    sampled[r, step] = draft_tok
                    accepted += 1
                else:
                    sampled[r, step], num_sampled[r] = target_tok, accepted + 1
                    break
            else:
                bonus_row = end - 1
                assert bonus_row + 1 >= num_logits or int(expanded_local_pos[bonus_row + 1].item()) == 0
                sampled[r, accepted], num_sampled[r] = int(torch.argmax(target_logits[bonus_row]).item()), accepted + 1

        req0 = int(idx_mapping[0].item())
        records.append(
            {
                "num_reqs": num_reqs,
                "live_logits": live_logits,
                "padded_reqs": padded_reqs,
                "pos": pos[:live_logits].tolist(),
                "req0_temp": float(temperature[req0].item()),
                "req0_seed": int(seed[req0].item()),
                "req0_row0_max": float(target_logits[0].max().item()),
                "draft_val": float(draft_logits[req0, 0, 1].item()) if draft_logits is not None else None,
            }
        )
        return sampled, num_sampled

    return _ref


def _patch_graph_runtime(
    monkeypatch: pytest.MonkeyPatch,
    current_stream: _FakeStream,
    captured_pools: list[Any],
    capture_streams: list[Any] | None = None,
) -> None:
    @contextmanager
    def _fake_pool(pool: Any, _cfg: Any):
        captured_pools.append(pool)
        yield pool

    @contextmanager
    def _fake_gc(_dev: Any, stream: Any = None):
        chosen = stream if stream is not None else _FakeStream("capture")
        if capture_streams is not None:
            capture_streams.append(chosen)
        yield SimpleNamespace(stream=chosen)

    monkeypatch.setattr(aclgraph_mod, "capture_pool", _fake_pool)
    monkeypatch.setattr(aclgraph_mod, "graph_capture", _fake_gc)
    monkeypatch.setattr(aclgraph_mod, "set_current_vllm_config", lambda _cfg: _null_ctx())
    monkeypatch.setattr(aclgraph_mod, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(
        aclgraph_mod, "get_ascend_config", lambda: SimpleNamespace(rejection_sampler_config=RejectionSamplerConfig())
    )
    monkeypatch.setattr(torch.npu, "NPUGraph", _RecordingGraph, raising=False)
    monkeypatch.setattr(torch.npu, "graph", lambda _g, **_kw: _null_ctx(), raising=False)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current_stream, raising=False)
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None, raising=False)

    orig_capture_single = TargetSamplingAclGraphRunner._capture_single_bucket

    def _rec(self, bucket, *, model_state, draft_tensor, graph_pool, stream):
        graph = orig_capture_single(
            self, bucket, model_state=model_state, draft_tensor=draft_tensor, graph_pool=graph_pool, stream=stream
        )
        graph.fn = lambda b=bucket, ms=model_state, dt=draft_tensor: self._run_bucket_body(b, ms, dt)
        return graph

    monkeypatch.setattr(TargetSamplingAclGraphRunner, "_capture_single_bucket", _rec)


def test_config_opt_in_production_sampler_binding_and_buckets():
    assert aclgraph_mod.categorical_sample is categorical_sample
    with patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile") as mock_profile:
        mock_profile.return_value.supports.return_value = True
        assert AscendCompilationConfig().enable_target_sampling_aclgraph is False
        assert AscendCompilationConfig(enable_target_sampling_aclgraph=True).enable_target_sampling_aclgraph is True

    reg, spec = build_target_sampling_buckets(
        [1, 2, 4, 8, 16],
        max_num_reqs=6,
        max_num_tokens=20,
        decode_query_len=5,
        max_chunk_logits=16,
        include_speculative=True,
    )
    assert reg == tuple(TargetSamplingGraphBucket(s, s, False) for s in (1, 2, 4, 6))
    assert spec == (
        TargetSamplingGraphBucket(1, 5, True),
        TargetSamplingGraphBucket(2, 10, True),
        TargetSamplingGraphBucket(4, 15, True),
        TargetSamplingGraphBucket(6, 15, True),
    )
    assert spec[0].capture_logits == 6 and reg[0].capture_logits == 1
    with pytest.raises(ValueError, match="max_num_reqs"):
        build_target_sampling_buckets(
            [1],
            max_num_reqs=True,  # type: ignore[arg-type]
            max_num_tokens=4,
            decode_query_len=1,
            max_chunk_logits=16,
            include_speculative=False,
        )


def test_regular_sampling_graph_capture_replay_and_chunked_prefill(monkeypatch: pytest.MonkeyPatch):
    sampler, req_states = _make_real_sampler(6, 16)
    sampler.add_request(1, SamplingParams(temperature=0.0))
    sampler.add_request(3, SamplingParams(temperature=0.7, seed=42))
    req_states.prefill_len.gpu[1], req_states.prefill_len.gpu[3] = 10, 5

    torch.manual_seed(7)
    model_state = _FakeModelState(torch.randn(16, 4, dtype=torch.float32))
    main_s, copy_s, cap_s = _FakeStream("main"), _FakeStream("copy"), _FakeStream("cap")
    pools: list[Any] = []
    cap_streams: list[Any] = []
    _patch_graph_runtime(monkeypatch, main_s, pools, cap_streams)
    monkeypatch.setattr(aclgraph_mod, "categorical_sample", _ref_categorical_sample)
    monkeypatch.setattr(aclgraph_mod, "get_num_sampled_and_rejected", _ref_get_num_sampled_and_rejected)

    runner = _make_runner()
    # profile_only=True captures only the widest regular bucket; normal capture captures all buckets.
    assert runner.capture(
        model_state=model_state,
        sampler=sampler,
        rejection_sampler=None,
        draft_logits=None,
        capture_sizes=[1, 4],
        graph_pool=(11, 22),
        capture_stream=cap_s,
        profile_only=True,
    )
    assert list(runner._graphs) == [TargetSamplingGraphBucket(4, 4, False)]
    assert runner.capture(
        model_state=model_state,
        sampler=sampler,
        rejection_sampler=None,
        draft_logits=None,
        capture_sizes=[1, 4],
        graph_pool=(11, 22),
        capture_stream=cap_s,
    )
    assert (11, 22) in pools and cap_streams[-1] is cap_s and len(runner._graphs) == 2

    hidden = torch.randn(6, 4, dtype=torch.float32)
    batch = _make_batch(
        idx=[1, 3],
        expanded_idx=[1, 3],
        local_pos=[0, 0],
        cu=[0, 1, 2],
        seq_lens=[4, 6],
        positions=[0, 1, 3, 4, 5, 5],
        input_ids=list(range(6)),
        logits_indices=[2, 5],
    )
    empty_grammar = GrammarOutput(structured_output_request_ids=[], grammar_bitmask=np.empty((0, 1), np.int32))
    assert runner.can_replay(
        hidden_states=hidden,
        input_batch=batch,  # type: ignore[arg-type]
        grammar_output=empty_grammar,
        sampler=sampler,
        rejection_sampler=None,
        draft_logits=None,
        model_state=model_state,
    )
    out1, ns1, nr1 = runner.replay(
        hidden_states=hidden,
        input_batch=batch,  # type: ignore[arg-type]
        sampler=sampler,
        req_states=req_states,
        speculative=False,
        output_copy_stream=copy_s,
    )
    assert copy_s in main_s.waited_on and ns1.tolist() == [0, 1] and nr1.tolist() == [0, 0]
    expected = _ref_categorical_sample(
        model_state.compute_sample_logits(hidden[batch.logits_indices]),
        batch.idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        batch.positions[batch.logits_indices],
        apply_temperature=True,
    )
    assert torch.equal(out1.sampled_token_ids, expected.view(-1, 1))

    # Step 2: req 0 finishes prefill -> verifies ones_num_sampled was not mutated in-place.
    batch.seq_lens = torch.tensor([10, 7], dtype=torch.int32)
    _, ns2, nr2 = runner.replay(
        hidden_states=hidden,
        input_batch=batch,  # type: ignore[arg-type]
        sampler=sampler,
        req_states=req_states,
        speculative=False,
    )
    assert ns2.tolist() == [1, 1] and nr2.tolist() == [0, 0]


def test_speculative_varlen_verification_parity_stochastic_staging_and_zeroing(monkeypatch: pytest.MonkeyPatch):
    sampler, req_states = _make_real_sampler(6, 12)
    sampler.add_request(0, SamplingParams(temperature=0.8, seed=11))
    sampler.add_request(2, SamplingParams(temperature=0.0))
    sampler.add_request(4, SamplingParams(temperature=0.0))
    req_states.prefill_len.gpu[0], req_states.prefill_len.gpu[2], req_states.prefill_len.gpu[4] = 3, 3, 8

    rej_sampler = _make_real_rejection_sampler(sampler, 4)
    draft_cache = DraftLogitsCache(6, 4, 12, dtype=torch.float32, fill=0.0, device="cpu", sharded=False)
    draft_cache.values[0, 0, 1] = 2.75
    model_state = _FakeModelState(torch.eye(12, 4, dtype=torch.float32))
    main_s, copy_s, pp_s = _FakeStream("main"), _FakeStream("copy"), _FakeStream("pp")
    records: list[dict[str, Any]] = []
    _patch_graph_runtime(monkeypatch, main_s, [])
    monkeypatch.setattr(aclgraph_mod, "categorical_sample", _ref_categorical_sample)
    monkeypatch.setattr(aclgraph_mod, "apply_temperature", _ref_apply_temperature)
    monkeypatch.setattr(
        aclgraph_mod, "rejection_sample", _make_ref_rejection_sample(6, draft_cache.values.data_ptr(), records)
    )
    monkeypatch.setattr(aclgraph_mod, "get_num_sampled_and_rejected", _ref_get_num_sampled_and_rejected)

    runner = _make_runner(max_num_tokens=8, vocab_size=12, decode_query_len=5, num_speculative_steps=4)
    assert runner.capture(
        model_state=model_state,
        sampler=sampler,
        rejection_sampler=rej_sampler,
        draft_logits=draft_cache,
        capture_sizes=[1, 4],
        graph_pool=(3, 4),
    )

    hidden = torch.zeros((8, 4), dtype=torch.float32)
    for r_idx, tok in enumerate([1, 2, 3, 0, 2, 1, 3, 0]):
        hidden[r_idx, tok] = 4.0
    batch_a = _make_batch(
        idx=[0, 2, 4],
        expanded_idx=[0, 0, 0, 0, 2, 2, 4, 4],
        local_pos=[0, 1, 2, 3, 0, 1, 0, 1],
        cu=[0, 4, 6, 8],
        seq_lens=[9, 7, 8],
        positions=[5, 6, 7, 8, 5, 6, 6, 7],
        input_ids=[9, 1, 0, 3, 9, 2, 9, 3],
        num_draft_tokens=5,
    )
    records.clear()
    out, ns, nr = runner.replay(
        hidden_states=hidden,
        input_batch=batch_a,  # type: ignore[arg-type]
        sampler=sampler,
        req_states=req_states,
        speculative=True,
        output_copy_stream=copy_s,
        pp_broadcast_stream=pp_s,
    )
    assert copy_s in main_s.waited_on and pp_s in main_s.waited_on
    assert records[0]["num_reqs"] == 4 and records[0]["live_logits"] == 8 and records[0]["padded_reqs"] == 1
    assert records[0]["pos"] == [5, 6, 7, 8, 5, 6, 6, 7]
    assert records[0]["req0_temp"] == pytest.approx(0.8) and records[0]["req0_seed"] == 11
    assert records[0]["req0_row0_max"] == pytest.approx(4.0 / 0.8) and records[0]["draft_val"] == pytest.approx(2.75)
    assert ns.tolist() == [2, 2, 1] and nr.tolist() == [2, 0, 1]
    assert out.sampled_token_ids[0, :2].tolist() == [1, 2] and out.sampled_token_ids[1, :2].tolist() == [2, 1]
    assert out.sampled_token_ids[2, :1].tolist() == [3]

    # Batch B (shrinking step on same (4, 8) bucket: R=2, L=5) checks stale local_pos AND hidden zeroing.
    batch_b = _make_batch(
        idx=[0, 2],
        expanded_idx=[0, 0, 0, 2, 2],
        local_pos=[0, 1, 2, 0, 1],
        cu=[0, 3, 5],
        seq_lens=[11, 9],
        positions=[7, 8, 9, 6, 7],
        input_ids=[9, 1, 2, 9, 0],
        num_draft_tokens=3,
    )
    records.clear()
    out_b, ns_b, nr_b = runner.replay(
        hidden_states=hidden[:5],
        input_batch=batch_b,  # type: ignore[arg-type]
        sampler=sampler,
        req_states=req_states,
        speculative=True,
    )
    assert model_state.last_hidden is not None and bool((model_state.last_hidden[5:] == 0.0).all())
    assert records[0]["live_logits"] == 5 and records[0]["padded_reqs"] == 2
    assert ns_b.tolist() == [3, 2] and nr_b.tolist() == [0, 0]
    assert out_b.sampled_token_ids[0, :3].tolist() == [1, 2, 3] and out_b.sampled_token_ids[1, :2].tolist() == [0, 2]


@pytest.mark.parametrize(
    "case",
    [
        "top_p",
        "top_k",
        "min_p",
        "penalty_even_when_greedy",
        "logprobs",
        "grammar_active",
        "sharded_draft_cache",
        "reallocated_draft_cache",
        "entropy_verify",
        "adaptive_verification",
        "fp64_gumbel",
        "lmhead_tp",
        "batch_sharder",
        "oversized_batch",
    ],
)
def test_can_replay_gates_unsupported_features_safely(monkeypatch: pytest.MonkeyPatch, case: str):
    sampler, _ = _make_real_sampler(4, 16)
    sampler.add_request(0, SamplingParams(temperature=0.0))
    rej_sampler = _make_real_rejection_sampler(sampler, 2)
    draft_cache = DraftLogitsCache(4, 2, 16, dtype=torch.float32, fill=0.0, device="cpu")
    model_state = _FakeModelState(torch.eye(16, 4, dtype=torch.float32))
    _patch_graph_runtime(monkeypatch, _FakeStream("main"), [])
    monkeypatch.setattr(aclgraph_mod, "apply_temperature", _ref_apply_temperature)
    monkeypatch.setattr(aclgraph_mod, "categorical_sample", _ref_categorical_sample)
    monkeypatch.setattr(
        aclgraph_mod, "rejection_sample", _make_ref_rejection_sample(4, draft_cache.values.data_ptr(), [])
    )
    monkeypatch.setattr(aclgraph_mod, "get_num_sampled_and_rejected", _ref_get_num_sampled_and_rejected)

    runner = _make_runner(max_num_reqs=4, max_num_tokens=12, decode_query_len=3, num_speculative_steps=2)
    assert runner.capture(
        model_state=model_state,
        sampler=sampler,
        rejection_sampler=rej_sampler,
        draft_logits=draft_cache,
        capture_sizes=[2],
        graph_pool=(1, 2),
    )
    batch = SimpleNamespace(
        num_reqs=1,
        num_draft_tokens=2,
        logits_indices=torch.arange(3, dtype=torch.int64),
        idx_mapping=torch.tensor([0], dtype=torch.int64),
        idx_mapping_np=np.array([0], dtype=np.intp),
    )
    grammar_output, live_draft, batch_sharder = None, draft_cache, None
    if case == "top_p":
        sampler.add_request(0, SamplingParams(temperature=0.7, top_p=0.9))
    elif case == "top_k":
        sampler.add_request(0, SamplingParams(temperature=0.7, top_k=4))
    elif case == "min_p":
        sampler.add_request(0, SamplingParams(temperature=0.7, min_p=0.05))
    elif case == "penalty_even_when_greedy":
        sampler.add_request(0, SamplingParams(temperature=0.0, repetition_penalty=1.2))
    elif case == "logprobs":
        sampler.add_request(0, SamplingParams(temperature=0.0, logprobs=1))
    elif case == "grammar_active":
        grammar_output = GrammarOutput(structured_output_request_ids=["r0"], grammar_bitmask=np.ones((3, 1), np.int32))
    elif case == "sharded_draft_cache":
        live_draft = SimpleNamespace(values=draft_cache.values, row_mapping=torch.zeros(4))  # type: ignore[assignment]
    elif case == "reallocated_draft_cache":
        live_draft = DraftLogitsCache(4, 2, 16, dtype=torch.float32, fill=0.0, device="cpu")
    elif case == "entropy_verify":
        monkeypatch.setattr(
            aclgraph_mod,
            "get_ascend_config",
            lambda: SimpleNamespace(rejection_sampler_config=RejectionSamplerConfig(enable_entropy_verify=True)),
        )
    elif case == "adaptive_verification":
        rej_sampler.enable_adaptive_verification = True
    elif case == "fp64_gumbel":
        sampler.use_fp64_gumbel = True
    elif case == "lmhead_tp":
        monkeypatch.setattr(aclgraph_mod, "lmhead_tp_enable", lambda: True)
    elif case == "batch_sharder":
        batch_sharder = object()
    elif case == "oversized_batch":
        batch.num_reqs, batch.idx_mapping_np = 3, np.array([0, 0, 0], dtype=np.intp)

    assert not runner.can_replay(
        hidden_states=torch.zeros((3, 4), dtype=torch.float32),
        input_batch=batch,  # type: ignore[arg-type]
        grammar_output=grammar_output,
        sampler=sampler,
        rejection_sampler=rej_sampler,
        draft_logits=live_draft,
        batch_sharder=batch_sharder,
        model_state=model_state,
    )


def test_model_runner_capture_profile_only_request_sizes_sleep_and_shutdown(monkeypatch: pytest.MonkeyPatch):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    # CompilationMode.NONE + FULL_DECODE_ONLY: use_aclgraph=False, enforce_eager=False, needs_capture()=True.
    runner.use_aclgraph, runner.is_last_pp_rank, runner._is_diffusion_gemma = False, True, False
    runner.max_num_reqs, runner.max_num_tokens, runner.vocab_size = 4, 8, 16
    runner.dtype, runner.decode_query_len, runner.num_speculative_steps = torch.float32, 1, 0
    runner.device = torch.device("cpu")
    runner.vllm_config = SimpleNamespace()  # type: ignore[assignment]
    runner.model_config = SimpleNamespace(enforce_eager=False, get_hidden_size=lambda: 4)  # type: ignore[assignment]
    runner.compilation_config = SimpleNamespace(
        decode_cudagraph_capture_request_sizes=[1, 2], cudagraph_capture_sizes=[8, 16]
    )  # type: ignore[assignment]
    runner.ascend_config = SimpleNamespace(
        ascend_compilation_config=SimpleNamespace(enable_target_sampling_aclgraph=True, enable_static_kernel=False)
    )  # type: ignore[assignment]
    runner.cudagraph_manager = SimpleNamespace(
        needs_capture=lambda: True, pool=(5, 6), capture_stream=None, graphs={"k": "v"}, _graphs_captured=True
    )  # type: ignore[assignment]
    runner.speculator = runner.rejection_sampler = runner.pcp_manager = runner.lora_config = None
    runner.batch_sharder = runner.pp_handler = runner.eplb = None
    runner.output_copy_stream = _FakeStream("copy")
    model_state = SimpleNamespace(supports_mm_inputs=False, num_new_sampled_tokens_per_step=1)
    runner.model_state = model_state  # type: ignore[assignment]
    runner.sampler, runner.req_states = _make_real_sampler(4, 16)  # type: ignore[assignment]
    runner._target_sampling_graph_runner = None

    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper", lambda: _null_ctx())
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.communicator_switch", lambda: _null_ctx())
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    mem_values = iter([1000, 880, 1000, 850])
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (next(mem_values), 2000))
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.GPUModelRunner.capture_model", lambda self, *, profile_only=False: 500
    )

    events: list[Any] = []

    class _StubGraphRunner:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.is_captured = False

        def capture(self, **kwargs: Any) -> bool:
            events.append(("capture", kwargs["capture_sizes"], kwargs["profile_only"]))
            self.is_captured = True
            return True

        def can_replay(self, **kwargs: Any) -> bool:
            return self.is_captured and kwargs["grammar_output"] is None

        def replay(self, **kwargs: Any):
            events.append("replay")
            ns, nr = torch.ones(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
            return SamplerOutput(torch.ones((1, 1), dtype=torch.int64), None, None, ns, nr), ns, nr

        def destroy(self) -> None:
            self.is_captured = False
            events.append("destroy")

    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.TargetSamplingAclGraphRunner", _StubGraphRunner)

    assert runner.capture_model(profile_only=True) == 620
    assert events == [("capture", [1, 2], True), "destroy"]
    assert runner._target_sampling_graph_runner is not None and not runner._target_sampling_graph_runner.is_captured

    runner.compilation_config.decode_cudagraph_capture_request_sizes = None
    assert runner.capture_model(profile_only=False) == 650
    assert events[-1] == ("capture", [8, 16], False)

    runner.sample(torch.zeros(1, 4), SimpleNamespace(num_draft_tokens=0), None)
    assert events[-1] == "replay"

    AclGraphSleepWakeupManager.reset_model_runner_graph_manager(runner)
    assert events[-1] == "destroy" and not runner._target_sampling_graph_runner.is_captured
    assert runner.cudagraph_manager.graphs == {} and runner.cudagraph_manager._graphs_captured is False

    monkeypatch.setattr("vllm_ascend.distributed.expert_transfer.expert_offload_utils.shutdown", lambda _r: None)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.GPUModelRunner.shutdown", lambda self: events.append("super_shutdown")
    )
    runner.shutdown()
    assert events[-2:] == ["destroy", "super_shutdown"]


@pytest.mark.parametrize("tp_size", [1, 2])
def test_capture_failure_single_rank_fallback_vs_tp_propagation(monkeypatch: pytest.MonkeyPatch, tp_size: int):
    sampler, _ = _make_real_sampler(4, 16)
    _patch_graph_runtime(monkeypatch, _FakeStream("main"), [])

    class _BoomModelState:
        num_new_sampled_tokens_per_step = 1

        def compute_sample_logits(self, _hidden: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("unsupported op during ACLGraph capture")

    runner = _make_runner(max_num_reqs=4, max_num_tokens=8, tp_size=tp_size)
    if tp_size == 1:
        assert not runner.capture(
            model_state=_BoomModelState(),
            sampler=sampler,
            rejection_sampler=None,
            draft_logits=None,
            capture_sizes=[1, 2],
            graph_pool=(1, 2),
        )
    else:
        with pytest.raises(RuntimeError, match="unsupported op"):
            runner.capture(
                model_state=_BoomModelState(),
                sampler=sampler,
                rejection_sampler=None,
                draft_logits=None,
                capture_sizes=[1, 2],
                graph_pool=(1, 2),
            )
    assert not runner.is_captured and runner._buffers is None and runner._graphs == {}


def test_masked_token_ids_bypasses_target_sampling_aclgraph_on_vllm_main(monkeypatch: pytest.MonkeyPatch):
    from vllm_ascend.utils import vllm_version_is

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.is_last_pp_rank, runner._is_diffusion_gemma = True, False
    runner.model_config = SimpleNamespace(enforce_eager=False, get_hidden_size=lambda: 4)  # type: ignore[assignment]
    runner.ascend_config = SimpleNamespace(
        ascend_compilation_config=SimpleNamespace(enable_target_sampling_aclgraph=True)
    )  # type: ignore[assignment]
    runner.cudagraph_manager = SimpleNamespace(needs_capture=lambda: True)  # type: ignore[assignment]
    runner.speculator = runner.rejection_sampler = runner.pcp_manager = runner.lora_config = None
    runner.batch_sharder = runner.pp_handler = runner.output_copy_stream = None
    runner.sampler = runner.req_states = runner.model_state = None  # type: ignore[assignment]
    runner._target_sampling_graph_runner = None
    monkeypatch.setattr(runner, "masked_token_ids", torch.tensor([0, 2], dtype=torch.int64), raising=False)

    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    events: list[str] = []

    class _StubGraphRunner:
        def can_replay(self, **kwargs: Any) -> bool:
            events.append("can_replay")
            return True

        def replay(self, **kwargs: Any):
            events.append("replay")
            return "graph_out"

    def _eager_sample(self: Any, hidden_states: Any, input_batch: Any, grammar_output: Any) -> str:
        events.append("eager")
        return "eager_out"

    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_runner.TargetSamplingAclGraphRunner",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not construct runner when masked")),
    )
    monkeypatch.setattr("vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample", _eager_sample)

    hidden = torch.zeros(1, 4)
    batch = SimpleNamespace(num_draft_tokens=0)

    if not vllm_version_is("0.34.0"):
        assert runner._capture_target_sampling_graphs() == 0
        assert runner._target_sampling_graph_runner is None

        runner._target_sampling_graph_runner = _StubGraphRunner()  # type: ignore[assignment]
        assert runner.sample(hidden, batch, None) == "eager_out"
        assert events == ["eager"]

        monkeypatch.setattr(runner, "masked_token_ids", None, raising=False)
        assert runner.sample(hidden, batch, None) == "graph_out"
        assert events == ["eager", "can_replay", "replay"]
    else:
        runner._target_sampling_graph_runner = _StubGraphRunner()  # type: ignore[assignment]
        assert runner.sample(hidden, batch, None) == "graph_out"
        assert events == ["can_replay", "replay"]

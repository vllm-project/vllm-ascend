#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
#
"""TP2 probabilistic DSpark batch-sharded draft-logits cache and plain-sampling E2E tests.

Run:
pytest tests/e2e/pull_request/two_card/spec_decode/test_dspark_batch_sharded_draft_logits.py
"""

import math
import os
import socket
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm import SamplingParams
from vllm.v1.worker.gpu.spec_decode import draft_logits as draft_logits_module

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample

TARGET_MODEL = "Qwen/Qwen3-8B"
DRAFT_MODEL = "deepseek-ai/dspark_qwen3_8b_block7"
NUM_SPECULATIVE_TOKENS = 7
MAX_NUM_SEQS = 5
# Cover (K + 1) * B for B in {1, 2, 3, 4, 5} with K=7: 8, 16, 24, 32, 40.
DECODE_GRAPH_CAPTURE_SIZES = [8, 16, 24, 32, 40]
PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
    "Explain why speculative decoding accelerates inference:",
]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _inspect_sharded_draft_cache_state(worker) -> dict:
    runner = worker.model_runner
    speculator = runner.speculator
    draft_logits = getattr(speculator, "draft_logits", None)
    graph_mgr = getattr(runner, "cudagraph_manager", None) or getattr(runner, "aclgraph_manager", None)
    capture_sizes = getattr(runner.compilation_config, "cudagraph_capture_sizes", None)
    return {
        "has_batch_sharder": getattr(runner, "batch_sharder", None) is not None,
        "has_sharded_seq_comm": getattr(speculator, "_sharded_sequential_comm", None) is not None,
        "has_draft_logits": draft_logits is not None,
        "cache_rows": int(draft_logits.values.shape[0]) if draft_logits is not None else -1,
        "has_row_mapping": (draft_logits.row_mapping is not None) if draft_logits is not None else False,
        "capture_sizes": list(capture_sizes) if capture_sizes is not None else [],
        "has_graph_manager": graph_mgr is not None,
    }


def _install_draft_activity_probe(worker) -> None:
    runner = worker.model_runner
    speculator = runner.speculator
    if getattr(speculator, "_draft_probe_installed", False):
        return
    speculator._draft_probe_propose_calls = 0
    speculator._draft_probe_valid_proposed_tokens = 0
    speculator._draft_probe_verified_draft_tokens = 0
    speculator._draft_probe_accepted_draft_tokens = 0
    orig_propose = speculator.propose

    def _wrapped_propose(*args, **kwargs):
        out = orig_propose(*args, **kwargs)
        speculator._draft_probe_propose_calls += 1
        if isinstance(out, torch.Tensor):
            # Count actual non-placeholder proposed draft tokens, not pre-allocated buffer capacity.
            speculator._draft_probe_valid_proposed_tokens += int((out >= 0).sum().item())
        return out

    speculator.propose = _wrapped_propose

    rejection_sampler = getattr(runner, "rejection_sampler", None)
    if rejection_sampler is not None:
        orig_verify = rejection_sampler._verify

        def _wrapped_verify(
            logits,
            draft_logits,
            draft_sampled,
            pos,
            cu_num_logits,
            idx_mapping,
            idx_mapping_np,
            expanded_idx_mapping,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        ):
            valid_drafts = (expanded_local_pos > 0) & (draft_sampled >= 0)
            speculator._draft_probe_verified_draft_tokens += int(valid_drafts.sum().item())
            processed_logits, sampled, num_sampled = orig_verify(
                logits,
                draft_logits,
                draft_sampled,
                pos,
                cu_num_logits,
                idx_mapping,
                idx_mapping_np,
                expanded_idx_mapping,
                expanded_local_pos,
                seq_lens_upper_bound_np,
            )
            speculator._draft_probe_accepted_draft_tokens += int((num_sampled - 1).clamp_min(0).sum().item())
            return processed_logits, sampled, num_sampled

        rejection_sampler._verify = _wrapped_verify
    speculator._draft_probe_installed = True


def _read_draft_activity_probe(worker) -> dict:
    speculator = worker.model_runner.speculator
    return {
        "propose_calls": int(getattr(speculator, "_draft_probe_propose_calls", 0)),
        "valid_proposed_tokens": int(getattr(speculator, "_draft_probe_valid_proposed_tokens", 0)),
        "verified_draft_tokens": int(getattr(speculator, "_draft_probe_verified_draft_tokens", 0)),
        "accepted_draft_tokens": int(getattr(speculator, "_draft_probe_accepted_draft_tokens", 0)),
    }


def _tp2_deterministic_sharded_cache_worker(rank: int, world_size: int, port: int) -> None:
    """Two-rank NPU worker verifying the deterministic probabilistic cache lifecycle.

    Exercises owners_of -> verify -> assign -> write -> next verify across:
    - Non-uniform adversarial sentinel cache values (peak at token 88) so bypassing
      cache writes produces a provably different residual token (70 vs 88).
    - Round 1 (B=1): rank 1 has an empty owner set and its sentinel rows stay untouched.
    - Round 2 (B=3): uneven non-divisible split (2 reqs on rank 0, 1 on rank 1).
    - Round 3 (B=2, [3, 4]): req 0 skipped while req 3 overwrites row 0 on rank 0,
      leaving row_mapping[0] == 0 >= 0 while inverse_row_mapping[0] == 3 != 0.
    - Round 4: real sampled drafts from r2/r3 feed rejection_sample; stale req 0
      recovers bitwise from target, live req 3 resamples token 88 (vs 70 on sentinel),
      and live req 4 accepts both real drafts plus bonus token 99.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    init_device_properties_triton()

    orig_get_tp_group = draft_logits_module.get_tp_group
    draft_logits_module.get_tp_group = lambda: SimpleNamespace(world_size=world_size, rank_in_group=rank)
    try:
        max_num_reqs, num_steps, vocab_size = 5, 2, 128
        expected_rows = math.ceil(max_num_reqs / world_size)
        cache = draft_logits_module.DraftLogitsCache(
            max_num_reqs,
            num_steps,
            vocab_size,
            dtype=torch.float32,
            fill=-20.0,
            device=device,
            sharded=True,
        )
        assert cache.values.shape == (expected_rows, num_steps, vocab_size)
        assert cache.row_mapping is not None and cache.row_mapping.shape == (max_num_reqs,)

        # Populate a non-uniform adversarial sentinel: q_sentinel puts ~100% mass
        # on token 88 and ~0% on token 70, whereas written draft logits put ~100%
        # mass on each request's preferred token (11/22/33/44/55) and ~0% on 88.
        sentinel_row = torch.full((num_steps, vocab_size), -20.0, dtype=torch.float32, device=device)
        sentinel_row[:, 88] = 20.0
        cache.values.copy_(sentinel_row.unsqueeze(0).expand(expected_rows, -1, -1))

        temperature = torch.full((max_num_reqs,), 0.8, dtype=torch.float32, device=device)
        seed = torch.tensor([101, 202, 303, 404, 505], dtype=torch.int64, device=device)

        def _draft_step(req_ids: list[int], preferred_tokens: dict[int, int], step_base_pos: int):
            req_np = np.array(req_ids, dtype=np.int32)
            req_t = torch.tensor(req_ids, dtype=torch.int32, device=device)
            cache.assign(req_t, req_np)
            sampled_steps = []
            written_logits = []
            for step in range(num_steps):
                logits = torch.full((len(req_ids), vocab_size), -20.0, dtype=torch.float32, device=device)
                for b_idx, req_id in enumerate(req_ids):
                    logits[b_idx, preferred_tokens[req_id]] = 20.0
                pos = torch.full((len(req_ids),), step_base_pos + step, dtype=torch.int32, device=device)
                tok = categorical_sample(
                    logits,
                    req_t,
                    temperature,
                    seed,
                    pos,
                    apply_temperature=True,
                    is_drafting=True,
                    logits_cache=cache.values,
                    logits_cache_col=torch.tensor(step, dtype=torch.int32, device=device),
                    logits_cache_row_mapping=cache.row_mapping,
                )
                sampled_steps.append(tok)
                written_logits.append(logits)
            # Verify exact pre-temperature cache writes for owned rows after every round.
            for b_idx, req_id in enumerate(req_ids):
                row = int(cache.row_mapping[req_id].item())
                if row >= 0:
                    for step in range(num_steps):
                        torch.testing.assert_close(cache.values[row, step], written_logits[step][b_idx], rtol=0, atol=0)
            return torch.stack(sampled_steps, dim=1)

        # Round 1: B=1 ([0]) -> rank 0 owns slot 0 (row 0), rank 1 owns nothing.
        r1_drafts = _draft_step([0], {0: 11}, step_base_pos=10)
        assert r1_drafts[0].cpu().tolist() == [11, 11]
        owners_r1, _ = cache.owners_of(np.array([0], dtype=np.int32))
        assert owners_r1.tolist() == [0]
        if rank == 0:
            assert int(cache.row_mapping[0].item()) == 0
            assert int(cache.inverse_row_mapping[0].item()) == 0
            # Untouched rows 1..expected_rows-1 must stay bit-identical to sentinel.
            for untouched in range(1, expected_rows):
                torch.testing.assert_close(cache.values[untouched], sentinel_row, rtol=0, atol=0)
        else:
            assert int(cache.row_mapping[0].item()) == -1
            # Empty owner rank must not modify any sentinel cache row.
            for untouched in range(expected_rows):
                torch.testing.assert_close(cache.values[untouched], sentinel_row, rtol=0, atol=0)
        dist.barrier()

        # Round 2: B=3 ([0, 1, 2]) -> uneven split (rank 0: [0, 2], rank 1: [1]).
        r2_drafts = _draft_step([0, 1, 2], {0: 11, 1: 22, 2: 33}, step_base_pos=20)
        assert r2_drafts.cpu().tolist() == [[11, 11], [22, 22], [33, 33]]
        owners_r2, _ = cache.owners_of(np.array([0, 1, 2], dtype=np.int32))
        assert owners_r2.tolist() == [0, 1, 0]
        if rank == 0:
            assert int(cache.row_mapping[0].item()) == 0
            assert int(cache.row_mapping[2].item()) == 1
            assert int(cache.row_mapping[1].item()) == -1
            assert cache.inverse_row_mapping[:2].cpu().tolist() == [0, 2]
            torch.testing.assert_close(cache.values[2], sentinel_row, rtol=0, atol=0)
        else:
            assert int(cache.row_mapping[1].item()) == 0
            assert int(cache.row_mapping[0].item()) == -1
            assert int(cache.inverse_row_mapping[0].item()) == 1
            for untouched in range(1, expected_rows):
                torch.testing.assert_close(cache.values[untouched], sentinel_row, rtol=0, atol=0)
        dist.barrier()

        # Round 3: B=2 ([3, 4]) -> req 0 is skipped while req 3 overwrites row 0 on rank 0.
        r3_drafts = _draft_step([3, 4], {3: 44, 4: 55}, step_base_pos=30)
        assert r3_drafts.cpu().tolist() == [[44, 44], [55, 55]]
        if rank == 0:
            # Critical stale-row invariant: req 0 still has row_mapping[0] == 0 >= 0,
            # while inverse_row_mapping[0] now points to req 3!
            assert int(cache.row_mapping[0].item()) == 0
            assert int(cache.row_mapping[3].item()) == 0
            assert int(cache.inverse_row_mapping[0].item()) == 3
        dist.barrier()

        # Round 4: Verify using the real sampled draft tensors from r2/r3 (no hardcoded IDs).
        torch.manual_seed(901)
        anchor = torch.tensor([9], dtype=torch.int64, device=device)
        if rank == 0:
            # Stitch real sampled drafts: req 0 from r2_drafts[0], req 3 from r3_drafts[0].
            draft_sampled = torch.cat([anchor, r2_drafts[0], anchor, r3_drafts[0]])
            target_logits = torch.full((2 * (num_steps + 1), vocab_size), -20.0, dtype=torch.float32, device=device)
            # Req 0 (stale): equal mass on 66 & 77 so target-only RNG parity is non-trivial.
            target_logits[0:3, 66] = 15.0
            target_logits[0:3, 77] = 15.0
            # Req 3 (live owner of row 0): step 0 rejects draft 44 (p(44) == 0) with p(88) ~ 0.99995
            # and p(70) ~ 0.00005. With written q (q(88) ~ 0), residual selects 88; if cache write
            # were bypassed (q_sentinel(88) ~ 1.0), p(88) - q_sentinel(88) == 0 so residual selects 70!
            target_logits[3:6].fill_(float("-inf"))
            target_logits[3:6, 88] = 12.0
            target_logits[3:6, 70] = 2.0

            cu_num_logits = torch.tensor([0, 3, 6], dtype=torch.int32, device=device)
            pos = torch.tensor([40, 41, 42, 50, 51, 52], dtype=torch.int32, device=device)
            idx_mapping = torch.tensor([0, 3], dtype=torch.int32, device=device)
            expanded_idx = torch.tensor([0, 0, 0, 3, 3, 3], dtype=torch.int32, device=device)
            expanded_local_pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32, device=device)

            sampled, counts = rejection_sample(
                target_logits=target_logits,
                draft_logits_cache=cache,
                draft_sampled=draft_sampled,
                cu_num_logits=cu_num_logits,
                pos=pos,
                idx_mapping=idx_mapping,
                expanded_idx_mapping=expanded_idx,
                expanded_local_pos=expanded_local_pos,
                temperature=temperature,
                seed=seed,
                num_speculative_steps=num_steps,
                use_entropy_verify=False,
            )
            # Stale req 0 must reject stale draft and match pure target-only bitwise.
            ref0_sampled, ref0_counts = rejection_sample(
                target_logits=target_logits[:3],
                draft_logits_cache=None,
                draft_sampled=torch.tensor([9, -1, -1], dtype=torch.int64, device=device),
                cu_num_logits=torch.tensor([0, 3], dtype=torch.int32, device=device),
                pos=pos[:3],
                idx_mapping=torch.tensor([0], dtype=torch.int32, device=device),
                expanded_idx_mapping=torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
                expanded_local_pos=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
                temperature=temperature,
                seed=seed,
                num_speculative_steps=num_steps,
                use_entropy_verify=False,
            )
            assert counts[0].item() == ref0_counts[0].item() == 1
            assert sampled[0, 0].item() == ref0_sampled[0, 0].item()
            assert sampled[0, 0].item() in (66, 77)

            # Live req 3 must reject draft 44 and resample 88 using the written q.
            assert counts[1].item() == 1
            assert sampled[1, 0].item() == 88

            # Negative control: prove that bypassing the cache write (leaving sentinel_row)
            # would deterministically produce token 70 instead of 88.
            sentinel_cache = SimpleNamespace(
                values=sentinel_row.unsqueeze(0).expand(expected_rows, -1, -1).contiguous(),
                row_mapping=cache.row_mapping,
                stale_drafts=cache.stale_drafts,
            )
            bypass_sampled, bypass_counts = rejection_sample(
                target_logits=target_logits[3:6],
                draft_logits_cache=sentinel_cache,
                draft_sampled=torch.cat([anchor, r3_drafts[0]]),
                cu_num_logits=torch.tensor([0, 3], dtype=torch.int32, device=device),
                pos=pos[3:6],
                idx_mapping=torch.tensor([3], dtype=torch.int32, device=device),
                expanded_idx_mapping=torch.tensor([3, 3, 3], dtype=torch.int32, device=device),
                expanded_local_pos=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
                temperature=temperature,
                seed=seed,
                num_speculative_steps=num_steps,
                use_entropy_verify=False,
            )
            assert bypass_counts[0].item() == 1
            assert bypass_sampled[0, 0].item() == 70
        else:
            # Rank 1: verify live req 4 using real r3_drafts[1] -> full acceptance + bonus 99.
            req4_draft_sampled = torch.cat([anchor, r3_drafts[1]])
            target_logits = torch.full((num_steps + 1, vocab_size), -20.0, dtype=torch.float32, device=device)
            target_logits[0:2, 55] = 20.0
            target_logits[2, 99] = 20.0
            sampled, counts = rejection_sample(
                target_logits=target_logits,
                draft_logits_cache=cache,
                draft_sampled=req4_draft_sampled,
                cu_num_logits=torch.tensor([0, 3], dtype=torch.int32, device=device),
                pos=torch.tensor([60, 61, 62], dtype=torch.int32, device=device),
                idx_mapping=torch.tensor([4], dtype=torch.int32, device=device),
                expanded_idx_mapping=torch.tensor([4, 4, 4], dtype=torch.int32, device=device),
                expanded_local_pos=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
                temperature=temperature,
                seed=seed,
                num_speculative_steps=num_steps,
                use_entropy_verify=False,
            )
            assert counts[0].item() == num_steps + 1
            assert sampled[0].cpu().tolist() == [55, 55, 99]
        dist.barrier()
    finally:
        draft_logits_module.get_tp_group = orig_get_tp_group
        dist.destroy_process_group()


@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_tp2_deterministic_sharded_cache_stale_and_live_loop() -> None:
    """Deterministic two-rank NPU test for owners_of -> verify -> assign -> write -> stale recovery."""
    port = _find_free_port()
    mp.spawn(
        _tp2_deterministic_sharded_cache_worker,
        args=(2, port),
        nprocs=2,
        join=True,
    )


@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        # collective_rpc transports the test-only state probe callable across workers.
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dspark_probabilistic_batch_sharded_draft_logits_tp2() -> None:
    """Exercise real-model TP2 probabilistic DSpark across B=1, B=3, and staggered B=5."""
    with VllmRunner(
        TARGET_MODEL,
        tensor_parallel_size=2,
        max_model_len=1024,
        max_num_seqs=MAX_NUM_SEQS,
        enforce_eager=False,
        async_scheduling=True,
        enable_prefix_caching=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": DECODE_GRAPH_CAPTURE_SIZES,
        },
        enable_batch_sharded_sampling=True,
        speculative_config={
            "model": DRAFT_MODEL,
            "method": "dspark",
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            "draft_sample_method": "probabilistic",
        },
    ) as runner:
        states = runner.model.collective_rpc(_inspect_sharded_draft_cache_state)
        assert len(states) == 2
        expected_rows = math.ceil(MAX_NUM_SEQS / 2)
        for state in states:
            assert state["has_batch_sharder"] is True
            # Part 1 keeps the sequential draft chain replicated while sharding the cache.
            assert state["has_sharded_seq_comm"] is False
            assert state["has_draft_logits"] is True
            assert state["has_row_mapping"] is True
            assert state["cache_rows"] == expected_rows
            assert all(size in state["capture_sizes"] for size in (8, 24, 40))

        runner.model.collective_rpc(_install_draft_activity_probe)

        # 1. Single request (B=1 < TP=2): empty owner rank and uneven splits.
        single = runner.model.generate(
            PROMPTS[:1],
            SamplingParams(max_tokens=24, temperature=0.8, seed=42),
        )
        assert len(single) == 1 and len(single[0].outputs[0].token_ids) > 0

        # 2. Odd batch (B=3): uneven split across TP=2 covering capture size 24.
        odd_batch = runner.model.generate(
            PROMPTS[:3],
            SamplingParams(max_tokens=20, temperature=0.7, seed=77),
        )
        assert len(odd_batch) == 3
        assert all(len(out.outputs[0].token_ids) > 0 for out in odd_batch)

        # 3. Full odd batch (B=5) with staggered lengths covering capture size 40
        # to exercise slot reuse, request completion/reordering, and stale protection.
        staggered_params = [
            SamplingParams(max_tokens=8, temperature=0.7, seed=101),
            SamplingParams(max_tokens=24, temperature=0.9, seed=102),
            SamplingParams(max_tokens=12, temperature=0.0, seed=103),
            SamplingParams(max_tokens=28, temperature=0.8, seed=104),
            SamplingParams(max_tokens=16, temperature=1.1, seed=105),
        ]
        outputs_a = runner.model.generate(PROMPTS, staggered_params)
        outputs_b = runner.model.generate(PROMPTS, staggered_params)
        assert len(outputs_a) == len(PROMPTS)
        assert len(outputs_b) == len(PROMPTS)
        for out_a, out_b in zip(outputs_a, outputs_b):
            assert len(out_a.outputs[0].token_ids) > 0
            assert out_a.outputs[0].token_ids == out_b.outputs[0].token_ids

        # Confirm the DSpark drafter actually proposed real non-placeholder tokens
        # that entered verification and achieved draft acceptances on TP2.
        activity = runner.model.collective_rpc(_read_draft_activity_probe)
        assert all(
            entry["propose_calls"] > 0 and entry["valid_proposed_tokens"] > 0 and entry["verified_draft_tokens"] > 0
            for entry in activity
        )
        assert sum(entry["accepted_draft_tokens"] for entry in activity) > 0


@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_batch_sharded_sampling_toggle_without_dspark_tp2() -> None:
    """Confirm plain non-DSpark Qwen3-8B TP2 decoding stays identical with batch sharding toggled.

    DeepSeek-V4.1 wrapper (`AscendDeepseekV41ForCausalLM`) local-logits toggle parity is
    verified separately in `tests/ut/models/test_deepseek_v41_local_logits.py` because
    full DeepSeek-V4.1 weights exceed the 2-card PR runner memory budget.
    """
    sampling = SamplingParams(max_tokens=24, temperature=0.0)
    results = {}
    for enabled in (False, True):
        with VllmRunner(
            TARGET_MODEL,
            tensor_parallel_size=2,
            max_model_len=1024,
            max_num_seqs=4,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_batch_sharded_sampling=enabled,
        ) as runner:
            outputs = runner.model.generate(PROMPTS[:3], sampling)
            results[enabled] = [list(out.outputs[0].token_ids) for out in outputs]

    assert len(results[True]) == len(results[False]) == 3
    assert results[True] == results[False]

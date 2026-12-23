# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A3 TP2 validation with the Qwen4 W4A8C8 and DFlash2 checkpoints."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.config import CompilationConfig

from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend, AscendPLELayer
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type
from vllm_ascend.worker.worker import NPUWorker


class ValidationPLEBackend(AscendPLEBackend):
    """Only the test worker opts in until the state and replay checks pass."""

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls):
        # Speculative convolution consumes device starts. The CPU split only
        # describes the invariant total of the contiguous verification prefix.
        return True


class ValidationPLELayer(AscendPLELayer):
    def get_attn_backend(self):
        return ValidationPLEBackend


class ValidationWorker(NPUWorker):
    def load_model(self):
        from vllm_ascend.models.qwen4_exp import model
        from vllm_ascend.models.qwen4_exp.qsa import _adaptive_qsa_bound

        assert _adaptive_qsa_bound(self.vllm_config) in (4, 8)
        # Register the candidate layer before allocating its host tables.
        # Leave the upstream builder, manager and graph admission checks intact.
        with patch.object(model.upstream_model, "Qwen4ExpPLELayer", ValidationPLELayer):
            super().load_model()

    def start_av_probe(self):
        runner = self.model_runner
        assert type(runner.speculator).__name__ == "AscendDFlash2Speculator"
        config = runner.speculator.draft_model_config.hf_config.dflash_config
        assert list(config["target_layer_ids"]) == [19, 23, 27, 31, 35]
        assert not runner.use_fia
        manager = runner.adaptive_verification
        assert manager is not None and manager.cost_tables is not None
        estimator = runner.speculator.acceptance_estimator
        self.initial = estimator.intercepts.clone()
        self.refits = estimator._refits
        self.trace = []
        self.forced = False
        self.partial_replays = 0
        self.partial = False
        self.rejections = []
        observe = runner.speculator.observe_verification
        choose = manager.get_num_tokens
        prepare = runner._prepare_inputs_impl
        replay = runner.cudagraph_manager.run_fullgraph

        def feedback(mapping, sampled, rejected):
            observe(mapping, sampled, rejected)
            self.rejections.append(rejected.clone())

        def budget(*args, **kwargs):
            total = choose(*args, **kwargs)
            if not self.forced:
                return total
            capacities, base, _ = manager._batch_budget
            limit = min(int(capacities.sum()), manager._max_total_logits - len(base) * manager.num_bonus_tokens)
            count = (0, min(1, limit), limit // 2, limit)[len(self.trace) % 4]
            manager._batch_budget = capacities, base, count
            return int(base.sum()) + count

        def record(*args, **kwargs):
            batch = prepare(*args, **kwargs)
            caps = batch.num_draft_tokens_per_req
            self.partial = caps is not None and 0 < batch.num_draft_tokens < int(caps.sum())
            if caps is not None:
                n = batch.num_reqs
                # Snapshot graph-owned buffers on device before the next step.
                self.trace.append(
                    (
                        self.forced,
                        batch.has_prefill,
                        batch.num_draft_tokens,
                        caps.copy(),
                        batch.num_scheduled_tokens - caps,
                        batch.query_start_loc[: n + 1].clone(),
                        batch.cu_num_logits[: n + 1].clone(),
                    )
                )
            return batch

        def run(desc):
            output = replay(desc)
            self.partial_replays += int(self.partial)
            return output

        runner.speculator.observe_verification = feedback
        manager.get_num_tokens = budget
        runner._prepare_inputs_impl = record
        runner.cudagraph_manager.run_fullgraph = run

    def force_av_budgets(self):
        # Keep the production interval for natural allocation, then force
        # multiple real refits during the boundary cases.
        self.model_runner.speculator.acceptance_estimator.REFIT_INTERVAL = 4
        self.forced = True

    def finish_av_probe(self):
        estimator = self.model_runner.speculator.acceptance_estimator
        assert estimator._refits > self.refits
        assert torch.isfinite(estimator.intercepts).all() and torch.isfinite(estimator.slope).all()
        assert not torch.equal(self.initial, estimator.intercepts)
        assert self.partial_replays > 1
        assert any((step > 0).any().item() for step in self.rejections[:-1])
        steps = []
        for forced, mixed, count, caps, base, starts, logits in self.trace:
            admitted = np.diff(logits.cpu().numpy()) - 1
            np.testing.assert_array_equal(np.diff(starts.cpu().numpy()), base + admitted)
            assert (admitted >= 0).all() and (admitted <= caps).all() and admitted.sum() == count
            steps.append((forced, mixed, int(caps.sum()), admitted.tolist()))
        return steps


@pytest.mark.parametrize("k", [3, 7])
def test_pp1_dflash2_av(monkeypatch, k):
    from tests.e2e.conftest import VllmRunner

    if get_ascend_device_type() != AscendDeviceType.A3 or torch.npu.device_count() < 2:
        pytest.skip("requires two A3 devices")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = ["Count from 1 to 100:", "def gcd(a, b):", "Explain gravity.", "One two three. " * 220]
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)

    def generate(llm):
        outputs = llm.generate(prompts, params, use_tqdm=False)
        return [list(out.outputs[0].token_ids) for out in outputs]

    for adaptive in (False, True):
        with VllmRunner(
            "Eco-Tech/Qwen4-35B-A3B-w4a8c8",
            quantization="ascend",
            dtype="bfloat16",
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            enable_expert_parallel=True,
            block_size=2048,
            max_model_len=4096,
            max_num_seqs=4,
            max_num_batched_tokens=512,
            enable_prefix_caching=False,
            engram_config={"cpu_offload": True, "dp_shared_memory": False},
            worker_cls="tests.e2e.nightly.single_node.model_runner_v2.test_qwen4_dflash2_av.ValidationWorker"
            if adaptive
            else "auto",
            speculative_config={
                "method": "dflash",
                "model": "RadixArk/Qwen4-35B-A3B-Dflash2",
                "num_speculative_tokens": k,
                "enable_adaptive_verification": adaptive,
                "use_local_argmax_reduction": False,
            },
            compilation_config=CompilationConfig(cudagraph_mode="FULL_DECODE_ONLY"),
            additional_config={
                "enable_shared_expert_dp": True,
                "multistream_overlap_shared_expert": True,
                "enable_fused_mc2": 0,
                "ascend_compilation_config": {"enable_static_kernel": False, "enable_super_kernel": False},
            },
        ) as runner:
            if not adaptive:
                expected = generate(runner.model)
                assert len(expected) == 4 and all(len(ids) == 64 for ids in expected)
                continue
            rpc = runner.model.collective_rpc
            rpc("start_av_probe")
            natural = generate(runner.model)
            rpc("force_av_budgets")
            forced = generate(runner.model)
            rank0, rank1 = rpc("finish_av_probe")
            assert rank0 == rank1
            assert any(not forced_step and mixed and cap for forced_step, mixed, cap, _ in rank0)
            budgets = [(sum(rows), cap) for manual, mixed, cap, rows in rank0 if manual and not mixed and cap]
            assert any(b == 0 for b, _ in budgets)
            assert any(0 < b < cap for b, cap in budgets)
            assert any(b == cap for b, cap in budgets)
            assert natural == expected
            assert forced == expected

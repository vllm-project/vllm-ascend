# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Compare eager and captured DMTP drafts with a local verifier and residual export."""

import os

import pytest

from tests.e2e.conftest import VllmRunner


@pytest.mark.skipif(
    not (os.getenv("DMTP_TARGET") and os.getenv("DMTP_DRAFT")),
    reason="Set DMTP_TARGET and DMTP_DRAFT to the verifier and the exported draft directory",
)
def test_residual_draft_graph_matches_eager(monkeypatch, capfd):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = ["List the first twenty prime numbers.", "Write a Python function that merges two sorted lists."]
    runs = []
    for eager in (True, False):
        with VllmRunner(
            os.environ["DMTP_TARGET"],
            tensor_parallel_size=int(os.getenv("DMTP_TP", "1")),
            max_model_len=4096,
            max_num_seqs=2,
            block_size=128,
            seed=17,
            async_scheduling=False,
            disable_log_stats=False,
            enable_prefix_caching=False,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "decode_cudagraph_capture_request_sizes": [1, 2]},
            speculative_config={
                "method": "dflash",
                "model": os.environ["DMTP_DRAFT"],
                "num_speculative_tokens": 7,
                "enforce_eager": eager,
                "draft_sample_method": "greedy",
            },
        ) as runner:
            # Exercise both captured batch sizes with identical target settings.
            ids = []
            # A non-page-aligned prompt longer than the 2048-token window
            # exercises a moving left edge as well as right-side padding.
            long_prompt = "test " * 2173 + prompts[0]
            for batch in (prompts[:1], prompts, [long_prompt]):
                ids.extend(tokens for tokens, _ in runner.generate_greedy(batch, max_tokens=64))
            metrics = {m.name: m for m in runner.model.get_metrics()}
            drafts = metrics["vllm:spec_decode_num_drafts"].value
            accepted = tuple(metrics["vllm:spec_decode_num_accepted_tokens_per_pos"].values)
            assert drafts > 0 and len(accepted) == 7
            runs.append((ids, drafts, accepted))
        captured = capfd.readouterr()
        logs = captured.out + captured.err
        for phase in ("DMTP2 T1", "the DMTP2 residual draft trunk"):
            assert (f"ACL graph replay is active for {phase}." in logs) == (not eager), logs[-8000:]
    assert runs[0] == runs[1]

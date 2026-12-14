# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Compare eager and captured DMTP drafts with a local verifier and residual export."""

import os
from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from tests.e2e.conftest import VllmRunner


@torch.inference_mode()
def test_dmtp_window_capture_with_runtime_mode_none():
    """Capture the eight-token dummy, then replay real interleaved KV pages without model weights."""
    from vllm_ascend.models.qwen3_dmtp2 import _paged_anchor_attention

    torch.manual_seed(17)
    slots, page_size, window = 8, 128, 2048
    opts = {"device": "npu", "dtype": torch.bfloat16}
    query = torch.randn(1, slots, 8, 128, **opts)
    key, value = torch.randn(2, 1, slots, 2, 128, **opts)
    cache = torch.randn(21, 2, page_size, 2, 128, **opts)
    anchors = torch.zeros(1, device="npu", dtype=torch.long)
    tables = torch.arange(1, 21, device="npu", dtype=torch.int32).unsqueeze(0)
    mapping = torch.arange(slots, device="npu", dtype=torch.long) + page_size

    def attend(storage, length):
        meta = SimpleNamespace(block_tables=tables, slot_mapping=mapping, seq_lens_list=[length])
        return _paged_anchor_attention(
            query,
            key,
            value,
            anchors,
            storage[:, 0],
            storage[:, 1],
            meta,
            window,
            2560,
            False,
            {},
            runtime_mode=CUDAGraphMode.NONE,
        )

    assert attend(cache, slots) is not None
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = attend(cache, slots)
    assert output is not None
    for anchor in (353, 355, 381, 2173):
        anchors.fill_(anchor)
        tables.copy_(tables.roll(1, dims=1))
        positions = torch.arange(slots, device="npu") + anchor
        mapping.copy_(tables[0].long()[positions // page_size] * page_size + positions % page_size)
        reference = cache.clone()
        expected = attend(reference, anchor + slots)
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected.cpu(), rtol=0.02, atol=0.002)
        torch.testing.assert_close(cache.cpu(), reference.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(
    not (os.getenv("DMTP_TARGET") and os.getenv("DMTP_DRAFT")),
    reason="Set DMTP_TARGET and DMTP_DRAFT to the verifier and the exported draft directory",
)
@pytest.mark.parametrize("attention_mode", ["anchor", "dflash"])
def test_residual_draft_graph_matches_eager(monkeypatch, capfd, attention_mode):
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
            additional_config={"draft_attention_mode": attention_mode},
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

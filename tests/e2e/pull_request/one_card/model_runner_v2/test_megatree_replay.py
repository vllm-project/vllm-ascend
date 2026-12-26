# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare the real MegaTree target in eager execution and FULL decode replay."""

from typing import Any

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CUDAGraphMode
from vllm.inputs import TokensPrompt

from tests.e2e.conftest import VllmRunner

_TARGET = "Qwen/Qwen3.8-27B"
_DRAFT = "z-lab/Qwen3.8-27B-DFlash2"
_DEPTH = 15
_BUDGET = 32


class TreeReplayWorker:
    """Observe the tree consumed by the target, before the next draft replaces it."""

    model_runner: Any

    def install_tree_probe(self) -> None:
        from vllm_ascend.attention.tree_attention.fa3_tree import AscendTreeVerifyFA3AttentionImpl

        assert any(
            isinstance(getattr(layer, "impl", None), AscendTreeVerifyFA3AttentionImpl)
            for layer in self.model_runner.model.modules()
        ), "The target must use the mask-aware FA3 implementation"
        from vllm_ascend.attention.tree_attention.gdn_tree import AscendTreeGatedDeltaNetAttention

        assert any(isinstance(layer, AscendTreeGatedDeltaNetAttention) for layer in self.model_runner.model.modules())
        state = self.model_runner.model_state
        commit = state.commit_tree_step
        self.replay_parents: list[torch.Tensor] = []

        def observe(batch, num_sampled):
            if state.tree_state.graph_mode == CUDAGraphMode.FULL:
                self.replay_parents.append(batch.spec_tree_parents[0].clone())
            return commit(batch, num_sampled)

        state.commit_tree_step = observe

    def read_tree_replays(self) -> tuple[int, bool]:
        # Read the snapshots once per request, keeping the decode loop asynchronous.
        snapshots = self.replay_parents
        self.replay_parents = []
        if len(snapshots) < 2:
            return len(snapshots), False
        parents = torch.stack(snapshots).cpu()
        return len(snapshots), not torch.equal(parents[1:], parents[:-1])


def _greedy_tree_outputs(eager: bool) -> list[list[int]]:
    with VllmRunner(
        _TARGET,
        dtype="bfloat16",
        block_size=128,
        max_model_len=512,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=eager,
        speculative_config={
            "method": "dflash",
            "model": _DRAFT,
            "num_speculative_tokens": _DEPTH,
            "enforce_eager": eager,
        },
        additional_config={"tree_spec_config": {"budget": _BUDGET}},
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [_DEPTH + 1, _BUDGET + 1],
        },
        worker_extension_cls=f"{__name__}.TreeReplayWorker",
    ) as runner:
        model = runner.model
        model.collective_rpc("install_tree_probe")
        tokenizer = model.get_tokenizer()
        tokens = tokenizer.encode(
            "Continue the sequence: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, " * 3, add_special_tokens=False
        )
        # A single request reuses the same graph. Both prompts must outlive
        # two verification steps even if every draft token is accepted.
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=48)
        outputs = []
        for length in (2, _BUDGET + 2):
            prompt = TokensPrompt(prompt_token_ids=tokens[:length])
            assert len(prompt["prompt_token_ids"]) == length
            result = model.generate([prompt], params, use_tqdm=False)[0]
            assert len(result.outputs[0].token_ids) == params.max_tokens
            outputs.append(list(result.outputs[0].token_ids))
            [(replays, changed)] = model.collective_rpc("read_tree_replays")
            print(f"{length=}, {eager=}, {replays=}, parents_changed={changed}")
            if eager:
                assert replays == 0
            else:
                assert replays >= 2 and changed, (length, replays, changed)
        return outputs


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode,aclgraph",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager,full_decode_only",
)
def test_megatree_fa3_greedy_replay_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    eager = _greedy_tree_outputs(eager=True)
    replay = _greedy_tree_outputs(eager=False)
    assert replay == eager

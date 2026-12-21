#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#


from typing import get_args, get_type_hints

import pytest
from vllm import SamplingParams
from vllm.config import ObservabilityConfig
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.one_card.model_runner_v2.utils import calculate_acceptance_per_pos
from vllm_ascend.observability.anchor_replay import iter_anchor_replay

DSPARK_MAIN_MODEL = ["Qwen/Qwen3-8B"]
DSPARK_MODELS = ["deepseek-ai/dspark_qwen3_8b_block7"]


@pytest.mark.parametrize("model", DSPARK_MAIN_MODEL)
@pytest.mark.parametrize("dspark_model", DSPARK_MODELS)
@pytest.mark.parametrize("max_tokens", [32])
@pytest.mark.parametrize("enforce_eager", [False])
@pytest.mark.parametrize(
    ("compilation_config", "enable_adaptive_verification", "replay"),
    [
        pytest.param(
            {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8]},
            False,
            False,
            id="full_decode_only",
        ),
        pytest.param({}, False, False, id="default_full_and_piecewise"),
        pytest.param(
            {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8]},
            True,
            False,
            id="full_decode_only-adaptive",
        ),
        pytest.param(
            {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8]},
            True,
            True,
            id="anchor-replay",
            marks=pytest.mark.skipif(
                "replay" not in get_args(get_type_hints(ObservabilityConfig).get("per_request_spec_decode_metrics")),
                reason="Requires vLLM with per-request replay metrics",
            ),
        ),
    ],
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dspark_spec_decoding(
    model: str,
    dspark_model: str,
    max_tokens: int,
    enforce_eager: bool,
    enable_adaptive_verification: bool,
    compilation_config: dict,
    replay: bool,
) -> None:
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]

    num_speculative_tokens = 7
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
    with VllmRunner(
        model,
        max_model_len=1024,
        enforce_eager=enforce_eager,
        disable_log_stats=False,
        async_scheduling=True,
        speculative_config={
            "model": dspark_model,
            "method": "dspark",
            "num_speculative_tokens": num_speculative_tokens,
            **({"enable_adaptive_verification": True} if enable_adaptive_verification else {}),
        },
        compilation_config=compilation_config,
        **({"per_request_spec_decode_metrics": "replay"} if replay else {}),
    ) as runner:
        results = runner.model.generate(prompts, sampling_params)
        metrics = runner.model.get_metrics()

    if replay:
        accepted = rejected = 0
        for result in results:
            output = result.outputs[0]
            trajectory = [*result.prompt_token_ids, *output.token_ids]
            anchor = len(result.prompt_token_ids)  # First generated token precedes drafting.
            for branch in iter_anchor_replay(output.spec_decode_metrics.to_dict()):
                assert branch.anchor == anchor
                assert len(branch.proposal_ids) == num_speculative_tokens
                assert branch.scoring_input_ids(trajectory) == trajectory[: anchor + 1] + list(branch.proposal_ids)
                accepted += branch.accepted_count
                anchor += branch.accepted_count + 1
                if branch.first_rejected_token_id is not None and anchor < len(trajectory):
                    assert branch.first_rejected_token_id != trajectory[anchor]
                    rejected += 1
            assert anchor >= len(trajectory) - 1
        assert accepted > 0 and rejected > 0

    if enable_adaptive_verification:
        return

    acceptance_per_pos = calculate_acceptance_per_pos(
        metrics,
        num_speculative_tokens,
        Counter,
        Vector,
    )
    golden = [0.84, 0.48, 0.32, 0.20, 0.09, 0.09, 0.02]
    match = all(abs(a - b) < 0.1 for a, b in zip(acceptance_per_pos, golden))
    assert match, f"acceptance_per_pos {acceptance_per_pos} does not match golden {golden}"


@pytest.mark.parametrize("model", DSPARK_MAIN_MODEL)
@pytest.mark.parametrize("dspark_model", DSPARK_MODELS)
@pytest.mark.parametrize("max_tokens", [64])
@pytest.mark.parametrize("enforce_eager", [False])
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dspark_probabilistic_spec_decoding(
    model: str,
    dspark_model: str,
    max_tokens: int,
    enforce_eager: bool,
) -> None:
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    num_speculative_tokens = 7
    seed = 42
    other_seed = 1234

    def sampling_params(request_seed: int) -> SamplingParams:
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=0.7,
            top_k=20,
            top_p=0.95,
            seed=request_seed,
            ignore_eos=True,
        )

    with VllmRunner(
        model,
        max_model_len=1024,
        enforce_eager=enforce_eager,
        disable_log_stats=False,
        async_scheduling=True,
        enable_prefix_caching=False,
        speculative_config={
            "model": dspark_model,
            "method": "dspark",
            "num_speculative_tokens": num_speculative_tokens,
            "draft_sample_method": "probabilistic",
        },
    ) as runner:
        outputs = runner.model.generate(prompts, sampling_params(seed))
        outputs_other_seed = runner.model.generate(prompts, sampling_params(other_seed))
        metrics = runner.model.get_metrics()

    def token_ids(outputs: list) -> list[list[int]]:
        return [out.outputs[0].token_ids for out in outputs]

    ids = token_ids(outputs)
    ids_other_seed = token_ids(outputs_other_seed)

    for request_ids in ids + ids_other_seed:
        assert len(request_ids) == max_tokens
        assert len(set(request_ids)) > 1, "Degenerate output: single repeated token"
    assert any(a != o for a, o in zip(ids, ids_other_seed)), (
        "Outputs identical across different seeds: probabilistic sampling likely fell back to greedy"
    )
    acceptance_per_pos = calculate_acceptance_per_pos(
        metrics,
        num_speculative_tokens,
        Counter,
        Vector,
    )
    print(f"probabilistic acceptance_per_pos: {acceptance_per_pos}")
    golden = [0.74, 0.48, 0.36, 0.27, 0.17, 0.10, 0.04]
    match = all(abs(a - b) < 0.2 for a, b in zip(acceptance_per_pos, golden))
    assert match, f"acceptance_per_pos {acceptance_per_pos} does not match golden {golden}"

#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

"""End-to-end trace replay coverage for the Ascend Model Runner V2 path."""

import math

from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner

MODEL_NAME = "Qwen/Qwen3-0.6B"
PROMPT = "Hello, my name is"
TRACE_SUFFIX = [13, 358, 2776, 264, 220, 17]


def test_trace_replay_outputs_requested_tokens_and_scores() -> None:
    """Forcing a non-greedy token must preserve its score under the original distribution."""
    with VllmRunner(
        MODEL_NAME,
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
        enable_trace_replay=True,
        enable_prefix_caching=False,
    ) as runner:
        greedy_ids, _, reference = runner.generate_greedy_logprobs([PROMPT], max_tokens=2, num_logprobs=5)[0]
        assert reference is not None
        # Keep the same first token so both runs score the second token in the same decode context.
        candidates = reference[1]
        forced = min(candidates, key=lambda token: candidates[token].logprob)
        assert forced != greedy_ids[1]
        trace = [greedy_ids[0], forced, *TRACE_SUFFIX]
        sampling_params = SamplingParams(temperature=0, trace_decode_token_ids=trace, logprobs=1)
        outputs = runner.generate_w_logprobs([PROMPT], sampling_params)

    output_ids, _, output_logprobs = outputs[0]
    assert output_ids == trace
    assert output_logprobs is not None
    assert len(output_logprobs) == len(trace)

    assert math.isclose(output_logprobs[1][forced].logprob, candidates[forced].logprob, abs_tol=1e-6)

    for token_id, step_logprobs in zip(trace, output_logprobs):
        assert step_logprobs is not None
        assert token_id in step_logprobs
        token_logprob = step_logprobs[token_id]
        assert math.isfinite(token_logprob.logprob)
        assert token_logprob.rank is not None

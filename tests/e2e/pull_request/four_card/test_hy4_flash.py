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
"""Four-card HY4 Flash regression on Ascend 950DT.

The offline A5 runner needs the public FP8 checkpoint in its ModelScope cache. For a local
snapshot, map the same model ID through vLLM's VLLM_MODEL_REDIRECT_PATH.
"""

import pytest
import torch
from vllm import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e.conftest import VllmRunner
from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import vllm_version_is

MODEL = "Tencent-Hunyuan/Hy4-flash-FP8"
TP_SIZE = 4
MAX_MODEL_LEN = 8192
NUM_SPECULATIVE_TOKENS = 5
CACHE_OUTPUT_TOKENS = 16

# Fixed, answer-derived references from the published FP8 tokenizer. Compare
# completions only, including the leading space. The counting task is long
# enough for several DFly verification steps even at full acceptance.
GOLDEN_CASES = (
    ("The capital of Germany is Berlin.\nThe capital of France is", " Paris", (15641,)),
    ("1 + 1 = 2\n2 + 2 =", " 4", (220, 19)),
    (
        ", ".join(str(i) for i in range(1, 17)) + ",",
        " 17, 18, 19, 20, 21, 22",
        (220, 1162, 11, 220, 1004, 11, 220, 627, 11, 220, 405, 11, 220, 1723, 11, 220, 1411),
    ),
)


@pytest.fixture(scope="module")
def hy4_runner():
    if not is_950():
        pytest.skip("HY4 Flash FP8 with DFly requires Ascend 950DT")
    if vllm_version_is("0.34.0"):
        pytest.skip("HY4 Flash DFly requires the paired vLLM main")
    assert torch.npu.device_count() >= TP_SIZE, "HY4 Flash requires four visible A5 NPUs"

    with VllmRunner(
        maybe_model_redirect(MODEL),
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        limit_mm_per_prompt={"image": 0, "video": 0},
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.85,
        engram_config={"cpu_offload": True, "dp_shared_memory": False},
        block_size=64,
        kv_cache_dtype="fp8",
        enable_prefix_caching=True,
        disable_log_stats=False,
        speculative_config={"method": "dfly", "num_speculative_tokens": NUM_SPECULATIVE_TOKENS},
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 3, 4],
        },
        additional_config={"enable_fused_mc2": 0},
        seed=1024,
    ) as runner:
        yield runner


@pytest.mark.e2e_model("Tencent-Hunyuan/Hy4-flash-FP8")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="spec_decode",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
def test_hy4_flash_tp4_greedy_and_dfly(hy4_runner):
    """Check known completions and require new drafts and acceptances in this batch."""
    prompts = [prompt for prompt, _, _ in GOLDEN_CASES]
    params = [SamplingParams(temperature=0, max_tokens=len(ids)) for _, _, ids in GOLDEN_CASES]
    before = hy4_runner.get_metrics()
    results = hy4_runner.model.generate(prompts, params, use_tqdm=False)
    after = hy4_runner.get_metrics()

    assert len(results) == len(GOLDEN_CASES)
    assert all(result.finished and len(result.outputs) == 1 for result in results)
    print("HY4 Flash greedy completion IDs:", [list(r.outputs[0].token_ids) for r in results])
    for result, (prompt, expected_text, expected_ids) in zip(results, GOLDEN_CASES):
        completion = result.outputs[0]
        assert tuple(completion.token_ids) == expected_ids, f"unexpected tokens for {prompt!r}: {completion.token_ids}"
        assert completion.text == expected_text, f"unexpected completion for {prompt!r}: {completion.text!r}"

    for name in ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_accepted_tokens"):
        assert name in after, f"missing DFly counter: {name}"
        delta = after[name] - before.get(name, 0)
        print(f"{name} delta: {delta}")
        assert delta > 0, f"DFly counter did not increase: {name}"


@pytest.mark.e2e_model("Tencent-Hunyuan/Hy4-flash-FP8")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,spec_decode",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
def test_hy4_flash_tp4_prefix_cache(hy4_runner):
    """Prove the second request reuses KV pages and preserves the generated tokens."""
    model = hy4_runner.model
    assert model.reset_prefix_cache()
    block_size = model.llm_engine.vllm_config.cache_config.block_size
    # A predictable continuation avoids near-ties on arbitrary token IDs.
    # Include several full blocks and leave a suffix for DFly verification.
    sequence = ", ".join(str(i) for i in range(1, block_size + 2))
    ids = model.get_tokenizer().encode(sequence, add_special_tokens=False)
    assert 2 * block_size < len(ids) <= MAX_MODEL_LEN - CACHE_OUTPUT_TOKENS
    prompt = [{"prompt_token_ids": ids}]
    params = SamplingParams(temperature=0, max_tokens=CACHE_OUTPUT_TOKENS, ignore_eos=True)
    cold = model.generate(prompt, params, use_tqdm=False)[0]
    warm = model.generate(prompt, params, use_tqdm=False)[0]

    print(f"HY4 Flash cached tokens: cold={cold.num_cached_tokens}, warm={warm.num_cached_tokens}, block={block_size}")
    assert cold.finished and warm.finished
    assert cold.num_cached_tokens == 0
    assert warm.num_cached_tokens is not None and warm.num_cached_tokens >= block_size, (
        f"expected at least one cached block ({block_size} tokens), got {warm.num_cached_tokens}"
    )
    assert len(cold.outputs[0].token_ids) == CACHE_OUTPUT_TOKENS
    assert warm.outputs[0].token_ids == cold.outputs[0].token_ids

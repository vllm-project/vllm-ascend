# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from vllm import SamplingParams
from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CUDAGraphMode
from vllm.utils.system_utils import set_env_var

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.device.device_config import is_950

MODEL = "thinkingmachines/Inkling-2-Mini"


@pytest.mark.e2e_model(MODEL)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_inkling_eager_and_piecewise(monkeypatch):
    if not is_950():
        pytest.skip("Requires Ascend A5")
    prompts = ["Count upwards: 1, 2, 3,", "blue sky " * 550 + "Continue: blue sky"]
    params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    results = []
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    with set_env_var("VLLM_WORKER_MULTIPROC_METHOD", "spawn"), set_env_var("VLLM_USE_BREAKABLE_CUDAGRAPH", "1"):
        for eager in (True, False):
            config = (
                {}
                if eager
                else {
                    "cudagraph_mode": "PIECEWISE",
                    "cudagraph_mm_encoder": False,
                    "decode_cudagraph_capture_request_sizes": [1, 2],
                    "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 32],
                }
            )
            with VllmRunner(
                MODEL,
                dtype="bfloat16",
                block_size=128,
                max_model_len=2048,
                kv_cache_memory_bytes=6 * 1024**3,
                limit_mm_per_prompt={"image": 0},
                max_num_seqs=2,
                max_num_batched_tokens=544,
                enable_prefix_caching=False,
                enforce_eager=eager,
                compilation_config=config,
            ) as runner:
                if not eager:
                    compilation = runner.model.llm_engine.vllm_config.compilation_config
                    assert compilation.cudagraph_mode == CUDAGraphMode.PIECEWISE
                    assert is_breakable_cudagraph_enabled(compilation)
                for batch in (prompts, prompts[::-1]):
                    outputs = runner.model.generate(batch, params, use_tqdm=False)
                    ids = [list(output.outputs[0].token_ids) for output in outputs]
                    assert len(ids) == 2 and all(len(row) == 16 for row in ids)
                    results.append(ids)
    assert results[0] == results[1][::-1] == results[2] == results[3][::-1]

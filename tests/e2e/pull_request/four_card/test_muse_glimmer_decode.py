# SPDX-License-Identifier: Apache-2.0
"""Compare text-only eager and graph decode across capture boundaries."""

import os
from unittest.mock import patch

from vllm import SamplingParams
from vllm.config import CUDAGraphMode

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"


def _decode(eager: bool) -> list[list[int]]:
    with VllmRunner(
        os.getenv("MUSE_GLIMMER_MODEL_PATH", MODEL),
        revision=REVISION,
        language_model_only=True,
        tensor_parallel_size=4,
        dtype="bfloat16",
        enforce_eager=eager,
        compilation_config={}
        if eager
        else {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]},
        seed=42,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        max_model_len=12288,
        gpu_memory_utilization=0.7,
    ) as runner:
        llm = runner.model
        if not eager:
            assert llm.llm_engine.vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        tokenizer = llm.get_tokenizer()
        fill = tokenizer.encode("A quiet road leads through the forest. " * 1300, add_special_tokens=False)
        prompts = []
        for i in range(8):
            suffix = tokenizer.encode(f"\nQuestion {i}: The capital of France is", add_special_tokens=False)
            prompts.append({"prompt_token_ids": fill[: 2048 - len(suffix)] + suffix})

        params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True, logprobs=1)
        tokens = []
        # Exercise exact captures and padding from 3 to 4 and 7 to 8.
        for size in (1, 3, 4, 7, 8):
            batch = llm.generate(prompts[:size], params, use_tqdm=False)
            assert len(batch) == size
            for result in batch:
                ids = list(result.outputs[0].token_ids)
                assert len(ids) == 16
                tokens.append(ids)
        return tokens


@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free()
def test_muse_glimmer_decode_graph() -> None:
    reference = _decode(eager=True)
    assert _decode(eager=False) == reference

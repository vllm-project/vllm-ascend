# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import pytest
from vllm.tokenizers import get_tokenizer
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e.pull_request.ascendstore_v1_benchmark import (
    BLOCK_SIZE,
    MODEL,
    assert_prompt_sources,
    make_requests,
    reset_local_prefix_cache,
    run_benchmark,
)
from tests.e2e.pull_request.one_card.v1_rewrite.mooncake_server import serve_mooncake


@pytest.mark.e2e_model(MODEL)
def test_whole_block_mooncake_round_trip(tmp_path: Path) -> None:
    model = maybe_model_redirect(MODEL)
    tokenizer = get_tokenizer(model)
    prompt_tokens = 2 * BLOCK_SIZE + 1
    samples = make_requests(tokenizer, "rewrite-smoke", count=1, prompt_tokens=prompt_tokens, output_tokens=8)
    with serve_mooncake(tmp_path, model, "AscendStoreRewriteConnector") as server:
        cold = run_benchmark(server, tokenizer, samples)
        assert_prompt_sources(cold, external=False, request_count=1, prompt_tokens=prompt_tokens)
        reset_local_prefix_cache(server)
        warm = run_benchmark(server, tokenizer, samples)
        assert_prompt_sources(warm, external=True, request_count=1, prompt_tokens=prompt_tokens)
        assert warm["generated_texts"] == cold["generated_texts"]

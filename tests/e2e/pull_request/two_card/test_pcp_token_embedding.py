# SPDX-License-Identifier: Apache-2.0
"""Compare the same checkpoint with and without unnamed PCP input sharding."""

import pytest
from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free


def _input_partition(model):
    table = model.model.embed_tokens
    indices = table.shard_indices
    return table.parallel_mode.name, indices.org_vocab_start_index, indices.org_vocab_end_index


@wait_until_npu_memory_free()
def _generate(infer: bool):
    # Llama builds its input table without a prefix. Hold PCP and LM head
    # sharding constant to isolate the input table's contribution.
    with VllmRunner(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        tensor_parallel_size=1,
        prefill_context_parallel_size=2,
        block_size=128,
        enforce_eager=True,
        enable_prefix_caching=False,
        additional_config={"enable_pcp_embedding_lmhead_weight_sharding": True, "infer_pcp_token_embedding": infer},
    ) as runner:
        partitions = sorted(runner.model.apply_model(_input_partition))
        prompts = ["The capital of France is", "One two three four. " * 40 + "The next number is"]
        params = SamplingParams(temperature=0, max_tokens=8, logprobs=1, ignore_eos=True)
        outputs = runner.model.generate(prompts, sampling_params=params)
        assert len(outputs) == len(prompts)
        results = []
        for output in outputs:
            seq = output.outputs[0]
            assert seq.logprobs is not None
            assert len(seq.token_ids) == len(seq.logprobs) == 8
            results.append(
                (list(seq.token_ids), [row[token].logprob for row, token in zip(seq.logprobs, seq.token_ids)])
            )
        return partitions, results


def test_pcp_unnamed_input_matches_standard_tp():
    reference, expected = _generate(False)
    sharded, actual = _generate(True)
    assert reference == [("STANDARD", 0, 32000)] * 2
    assert sharded == [("PCP_X_TP", 0, 16000), ("PCP_X_TP", 16000, 32000)]
    for (tokens, scores), (expected_tokens, expected_scores) in zip(actual, expected, strict=True):
        assert tokens == expected_tokens
        assert scores == pytest.approx(expected_scores, abs=1e-3, rel=1e-3)

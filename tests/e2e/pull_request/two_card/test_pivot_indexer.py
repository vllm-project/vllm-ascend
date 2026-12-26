# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end output-consistency guard for the PIVOT sparse-attention indexer.

DeepSeek-V3.2-W8A8-Pruning runs sparse attention, which PIVOT replaces when
``additional_config.pivot_config.enabled`` is set. This test exercises both
``refine`` and ``reuse`` modes on a mixed batch (one long prompt exercising
prefill grouping plus short prompts that decode together with MTP grouped
decode ``g=2``) and verifies deterministic output consistency against recorded
reference goldens. The long prompt is longer than 4096 tokens so that it takes
the grouped coarse-screen path with grouped-mean expansion and loses history
rows to the top-2048 eviction, rather than the short-sequence fallback.

PIVOT runs on Ascend 910B and 910C only, so the test skips on any other device.
The fused operators themselves are covered by
``tests/e2e/nightly/single_node/ops/singlecard_ops/test_pivot_indexer_ops.py``.
"""

import os
from collections.abc import Sequence

import pytest
from vllm import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

MODEL = os.getenv("DSV3_2_MODEL_PATH", "vllm-ascend/DeepSeek-V3.2-W8A8-Pruning")
TP_SIZE = 2
BLOCK_SIZE = 128
MAX_MODEL_LEN = 64 * BLOCK_SIZE
MAX_TOKENS = 16
PREFILL_GROUP_SIZE = 4

# The pruned DeepSeek-V3.2 model provides an output-consistency baseline,
# not semantic accuracy. Verified identical across repeated refine/reuse runs.
PIVOT_MIXED_BATCH_GOLDENS: dict[str, tuple[list[str], ...]] = {
    "refine": (
        [
            " Brassolygons之间的矛盾DX-HallPBiless862adierpole favourihofer�via",
            "omp-breuste procrastinar和责任bangladeshia对角elike挂iauflage careers Mott",
            "omp-breuste procrastinar和责任bangladeshia对角elike Choprodyomot tactaura",
            "ankerilorాలు Starrantan FossilsIEEE scrubbersLatitudinal人均 Charm与技术oi",
        ],
    ),
    "reuse": (
        [
            " Brassiany Bourgeoisievedeerlier徵 jarensenitrircuitsjahyte",
            "omp-breuste procrastinar和责任bangladeshia对角elike挂iauflage careers Mott",
            "omp-breuste procrastinar和责任bangladeshia对角elike Choprodyomot tactaura",
            "ankerilorాలు Starrantan FossilsIEEE scrubbersLatitudinal人均 Charm与技术oi",
        ],
    ),
}

pytestmark = pytest.mark.e2e_model("vllm-ascend/DeepSeek-V3.2-W8A8-Pruning")


def require_pivot_hardware() -> None:
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("PIVOT runs on Ascend 910B and 910C only")


def token_prompt(tokenizer, text: str, length: int) -> list[int]:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    assert tokens
    return (tokens * ((length + len(tokens) - 1) // len(tokens)))[:length]


def _match_outputs_with_goldens(outputs: Sequence[str], goldens: Sequence[str]) -> None:
    """Compare complete outputs with goldens, ignoring only leading and trailing whitespace."""
    assert len(outputs) == len(goldens)
    for output, golden in zip(outputs, goldens):
        assert isinstance(output, str) and isinstance(golden, str)
        assert output and golden
        assert output.strip() == golden.strip()


def _assert_matches_any_golden_set(
    outputs: Sequence[str],
    expected_sets: Sequence[Sequence[str]],
) -> None:
    last_error: AssertionError | None = None
    for golden_set in expected_sets:
        try:
            _match_outputs_with_goldens(outputs, golden_set)
            return
        except AssertionError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _run_mixed_batch(pivot_config: dict) -> list[str]:
    with VllmRunner(
        maybe_model_redirect(MODEL),
        dtype="auto",
        quantization="ascend",
        tensor_parallel_size=TP_SIZE,
        enable_expert_parallel=True,
        enforce_eager=True,
        distributed_executor_backend="mp",
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=4,
        max_num_batched_tokens=MAX_MODEL_LEN,
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.8,
        seed=42,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1, "enforce_eager": True},
        additional_config={"pivot_config": pivot_config},
    ) as runner:
        tokenizer = runner.model.get_tokenizer()
        prompts = [
            token_prompt(tokenizer, "Summarise the history of computing in one paragraph. ", 36 * BLOCK_SIZE),
            token_prompt(tokenizer, "Name a primary colour: ", 8),
            token_prompt(tokenizer, "Name a secondary colour: ", 8),
            token_prompt(tokenizer, "Name a shape: ", 8),
        ]
        outputs = runner.model.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts],
            SamplingParams(temperature=0, ignore_eos=True, max_tokens=MAX_TOKENS),
            use_tqdm=False,
        )
    results: list[str] = []
    assert len(outputs) == len(prompts)
    for prompt, output in zip(prompts, outputs):
        assert output.prompt_token_ids == prompt
        assert output.finished
        assert len(output.outputs) == 1
        token_ids = list(output.outputs[0].token_ids)
        text = output.outputs[0].text
        assert len(token_ids) == MAX_TOKENS
        assert text
        results.append(text)
    return results


@pytest.mark.e2e_coverage(
    arch="moe",
    feature="sfa_dsa,pivot",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="eager",
)
@pytest.mark.parametrize("mode", ["refine", "reuse"])
@wait_until_npu_memory_free()
def test_pivot_indexer_output_consistency(mode: str):
    """Verify PIVOT refine and reuse produce consistent outputs on DeepSeek-V3.2."""
    require_pivot_hardware()
    pivot_outputs = _run_mixed_batch(
        {
            "enabled": True,
            "mode": mode,
            "prefill_group_size": PREFILL_GROUP_SIZE,
        }
    )
    _assert_matches_any_golden_set(pivot_outputs, PIVOT_MIXED_BATCH_GOLDENS[mode])

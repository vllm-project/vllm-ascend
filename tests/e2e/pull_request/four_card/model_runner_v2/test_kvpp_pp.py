# SPDX-License-Identifier: Apache-2.0
import json
import math
import warnings
from typing import Any

import pytest
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kvpp import MODEL, PROMPTS, complete, server_args
from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

pytestmark = pytest.mark.e2e_model(MODEL)

_OUTPUT_TOKENS = 16
_BATCH_EXACT_PREFIX_LEN = 4
_NEAR_TIE_TOP_K = 5
_NEAR_TIE_LOGPROB_MARGIN = 0.1
# Distinct short/long batch pair whose greedy outputs diverge from index 0 with
# wide A2 top-2 margins on indices 0-3 (>=0.3125 on row 0 and >=0.1875 on row 1).
# Both arms must keep distinct first token IDs and match indices 0-3 exactly;
# later tokens (indices 4-15) allow only mutual top-2 near-ties (< 0.1 nats).
_BATCH_PROMPTS = [
    "In Python, a dictionary maps keys to",
    "This is background information. " * 80 + "The speed of light in vacuum is",
]

_CompletionRow = tuple[list[int], str]
_StepLogprobs = dict[int, float]
_CompletionWithLogprobs = tuple[list[int], str, list[_StepLogprobs]]


def _extract_completions(
    response: dict[str, Any],
    expected_choices: int,
) -> tuple[int, list[_CompletionRow]]:
    """Validate response choices, 16-token IDs, and APC cached_tokens detail."""
    usage = response.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    assert type(prompt_tokens) is int and prompt_tokens > 0, (
        f"Missing or invalid usage.prompt_tokens: {prompt_tokens!r}"
    )
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = details.get("cached_tokens")
    assert type(cached_tokens) is int and 0 <= cached_tokens <= prompt_tokens, (
        f"Missing or invalid prompt_tokens_details.cached_tokens: {cached_tokens!r} (prompt_tokens={prompt_tokens})"
    )

    choices = sorted(response.get("choices") or [], key=lambda choice: choice["index"])
    assert len(choices) == expected_choices, f"Expected {expected_choices} choices, got {len(choices)}"
    assert [choice["index"] for choice in choices] == list(range(expected_choices)), (
        f"Unexpected choice indices: {[choice['index'] for choice in choices]!r}"
    )

    rows: list[_CompletionRow] = []
    for choice in choices:
        assert choice.get("finish_reason") == "length", f"Unexpected finish_reason: {choice.get('finish_reason')!r}"
        token_ids = choice.get("token_ids")
        assert (
            isinstance(token_ids, list)
            and len(token_ids) == _OUTPUT_TOKENS
            and all(type(token) is int for token in token_ids)
        ), f"Expected {_OUTPUT_TOKENS} int token IDs, got {token_ids!r}"
        text = choice.get("text")
        assert isinstance(text, str), f"Expected text string, got {text!r}"
        rows.append((token_ids, text))

    return cached_tokens, rows


def _parse_step_logprobs(step: Any, chosen_token: int) -> _StepLogprobs:
    """Parse one step's top_logprobs dict returned with return_tokens_as_token_ids=True."""
    assert isinstance(step, dict), f"Expected top_logprobs dict per step, got {step!r}"
    parsed: _StepLogprobs = {}
    for key, value in step.items():
        assert isinstance(key, str) and key.startswith("token_id:"), (
            f"Expected 'token_id:<id>' key from return_tokens_as_token_ids=True, got {key!r}"
        )
        token_str = key.removeprefix("token_id:")
        assert token_str.isdigit(), f"Invalid token_id key in top_logprobs: {key!r}"
        token_id = int(token_str)
        assert isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value), (
            f"Expected finite numeric logprob for {key!r}, got {value!r}"
        )
        parsed[token_id] = float(value)
    assert len(parsed) >= 2, f"Expected at least 2 top logprobs per step, got {parsed!r}"
    assert chosen_token in parsed, f"Chosen token {chosen_token} missing from step top_logprobs: {parsed!r}"
    return parsed


def _extract_completions_with_logprobs(
    response: dict[str, Any],
    expected_choices: int,
) -> tuple[int, list[_CompletionWithLogprobs]]:
    """Validate completions plus per-step token-ID top-k logprobs across all 16 tokens."""
    cached_tokens, base_rows = _extract_completions(response, expected_choices)
    choices = sorted(response.get("choices") or [], key=lambda choice: choice["index"])

    rows_with_logprobs: list[_CompletionWithLogprobs] = []
    for choice, (token_ids, text) in zip(choices, base_rows):
        logprobs = choice.get("logprobs")
        assert isinstance(logprobs, dict), f"Missing logprobs payload: {logprobs!r}"
        top_logprobs = logprobs.get("top_logprobs")
        assert isinstance(top_logprobs, list) and len(top_logprobs) == _OUTPUT_TOKENS, (
            f"Expected {_OUTPUT_TOKENS} top_logprobs steps, got {top_logprobs!r}"
        )
        step_logprobs = [_parse_step_logprobs(step, token_id) for step, token_id in zip(top_logprobs, token_ids)]
        rows_with_logprobs.append((token_ids, text, step_logprobs))

    return cached_tokens, rows_with_logprobs


def _top_two_logprobs(step_logprobs: _StepLogprobs) -> list[tuple[int, float]]:
    ranked = sorted(step_logprobs.items(), key=lambda item: (-item[1], item[0]))
    assert len(ranked) >= 2, f"Expected at least two logprobs per step, got {step_logprobs!r}"
    return ranked[:2]


def _assert_same_or_near_tie(
    rows_a: list[_CompletionWithLogprobs],
    rows_b: list[_CompletionWithLogprobs],
    label: str,
    min_near_tie_index: int = _BATCH_EXACT_PREFIX_LEN,
) -> None:
    """Require exact indices 0..min_near_tie_index-1 and allow only a mutual top-2 near-tie at the first later diff."""
    assert len(rows_a) == len(rows_b), f"{label}: row count mismatch ({len(rows_a)} vs {len(rows_b)})"
    for row_idx, ((seq_a, text_a, logprobs_a), (seq_b, text_b, logprobs_b)) in enumerate(zip(rows_a, rows_b)):
        assert len(seq_a) == len(seq_b) == len(logprobs_a) == len(logprobs_b) == _OUTPUT_TOKENS, (
            f"{label}: row {row_idx} expected {_OUTPUT_TOKENS} tokens and logprob steps"
        )
        if seq_a == seq_b:
            assert text_a == text_b, (
                f"{label}: row {row_idx} text mismatch for identical token IDs: {text_a!r} vs {text_b!r}"
            )
            continue

        first_diff = next(i for i, (token_a, token_b) in enumerate(zip(seq_a, seq_b)) if token_a != token_b)
        token_a, token_b = seq_a[first_diff], seq_b[first_diff]
        step_a, step_b = logprobs_a[first_diff], logprobs_b[first_diff]
        top2_a = _top_two_logprobs(step_a)
        top2_b = _top_two_logprobs(step_b)
        top2_ids_a = {top2_a[0][0], top2_a[1][0]}
        top2_ids_b = {top2_b[0][0], top2_b[1][0]}
        missing_from_topk = [token for token in (token_a, token_b) if token not in step_a or token not in step_b]
        gap_a = step_a[token_a] - step_a[token_b] if not missing_from_topk else None
        gap_b = step_b[token_b] - step_b[token_a] if not missing_from_topk else None
        is_near_tie = (
            first_diff >= min_near_tie_index
            and not missing_from_topk
            and top2_ids_a == {token_a, token_b}
            and top2_ids_b == {token_a, token_b}
            and gap_a is not None
            and gap_b is not None
            and 0.0 <= gap_a < _NEAR_TIE_LOGPROB_MARGIN
            and 0.0 <= gap_b < _NEAR_TIE_LOGPROB_MARGIN
        )
        if is_near_tie:
            assert gap_a is not None and gap_b is not None
            warnings.warn(
                f"{label}: row {row_idx} first differs at index {first_diff}; "
                f"accepting top-2 near-tie {token_a} vs {token_b} with margins "
                f"{gap_a:.4f}/{gap_b:.4f} nats < {_NEAR_TIE_LOGPROB_MARGIN:.4f}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        raise AssertionError(
            f"{label}: row {row_idx} diverged at index {first_diff} without an allowed mutual top-2 near-tie "
            f"(min_near_tie_index={min_near_tie_index}): "
            f"tokens=({token_a}, {token_b}), top2_a={top2_a}, top2_b={top2_b}, "
            f"margins=({gap_a}, {gap_b}), threshold={_NEAR_TIE_LOGPROB_MARGIN} nats, "
            f"missing_from_top{_NEAR_TIE_TOP_K}={missing_from_topk}, "
            f"token_ids_a={seq_a}, token_ids_b={seq_b}"
        )


@pytest.mark.e2e_coverage(
    arch="moe",
    feature="kvpp,chunked_prefill,prefix_caching",
    parallel="TP,PP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_kvpp_pipeline_parallel():
    """Check KVPP off/on parity and cold/warm prefix-cache reuse under PP=2."""
    seq_results: list[tuple[_CompletionRow, _CompletionRow, _CompletionRow]] = []
    batch_results: list[list[_CompletionWithLogprobs]] = []
    batch_warm_results: list[list[_CompletionWithLogprobs]] = []

    for enabled in (False, True):
        port = get_open_port()
        args = server_args() + [
            "--port",
            str(port),
            "--pipeline-parallel-size",
            "2",
            "--enable-prompt-tokens-details",
            "--additional-config",
            json.dumps({"enable_kvpp": enabled}),
        ]
        with RemoteOpenAIServer(
            maybe_model_redirect(MODEL),
            args,
            server_port=port,
            auto_port=False,
            env_dict={"HCCL_DETERMINISTIC": "strict"},
        ) as server:
            # 1. Sequential parity across cold short, cold long, and warm
            # prefix-cache repeat (exact 16-token ID and text comparison).
            short_cached, short_rows = _extract_completions(
                complete(server.url_root, PROMPTS[0], return_token_ids=True, cache_salt="seq"),
                expected_choices=1,
            )
            assert short_cached == 0, f"Expected cold short prefill, got cached_tokens={short_cached}"

            long_cold_cached, long_cold_rows = _extract_completions(
                complete(server.url_root, PROMPTS[1], return_token_ids=True, cache_salt="seq"),
                expected_choices=1,
            )
            assert long_cold_cached == 0, f"Expected cold long prefill, got cached_tokens={long_cold_cached}"

            long_warm_cached, long_warm_rows = _extract_completions(
                complete(server.url_root, PROMPTS[1], return_token_ids=True, cache_salt="seq"),
                expected_choices=1,
            )
            assert long_warm_cached > 0, f"Expected prefix-cache hit on repeat, got cached_tokens={long_warm_cached}"
            assert long_warm_rows == long_cold_rows, "Warm prefix-cache repeat diverged from cold long prefill"

            seq_results.append((short_rows[0], long_cold_rows[0], long_warm_rows[0]))

            # 2. Use a separate salt to keep the short/long batch cold without
            # dev-mode cache resets, then check warm reuse of its long row.
            # Collect 16 IDs and compare through the first accepted near-tie.
            batch_cached, batch_rows = _extract_completions_with_logprobs(
                complete(
                    server.url_root,
                    _BATCH_PROMPTS,
                    return_token_ids=True,
                    logprobs=_NEAR_TIE_TOP_K,
                    return_tokens_as_token_ids=True,
                    cache_salt="batch",
                ),
                expected_choices=len(_BATCH_PROMPTS),
            )
            assert batch_cached == 0, f"Expected cold batch prefill, got cached_tokens={batch_cached}"
            assert batch_rows[0][0][0] != batch_rows[1][0][0], (
                f"Batch prompts must produce distinct first tokens (enable_kvpp={enabled}): "
                f"{batch_rows[0][0]!r} vs {batch_rows[1][0]!r}"
            )

            batch_warm_cached, batch_warm_rows = _extract_completions_with_logprobs(
                complete(
                    server.url_root,
                    _BATCH_PROMPTS[1],
                    return_token_ids=True,
                    logprobs=_NEAR_TIE_TOP_K,
                    return_tokens_as_token_ids=True,
                    cache_salt="batch",
                ),
                expected_choices=1,
            )
            assert batch_warm_cached > 0, (
                f"Expected prefix-cache hit after batched prefill, got cached_tokens={batch_warm_cached}"
            )
            _assert_same_or_near_tie(
                batch_warm_rows,
                [batch_rows[1]],
                f"Post-batch warm repeat vs cold batch (enable_kvpp={enabled})",
            )
            batch_results.append(batch_rows)
            batch_warm_results.append(batch_warm_rows)

    assert seq_results[0] == seq_results[1]

    _assert_same_or_near_tie(
        batch_results[0],
        batch_results[1],
        "Concurrent batch KVPP off vs on",
    )
    _assert_same_or_near_tie(
        batch_warm_results[0],
        batch_warm_results[1],
        "Post-batch warm repeat KVPP off vs on",
    )

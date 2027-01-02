# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Kimi K2.5 Model Runner V1 / V2 parity regression (snapshot mode).

Two identically configured servers are started from
``tests/SIT/cases/models/configs/Kimi/Kimi-K2.5-W4A8-MRV{1,2}-A3.yaml``.
They differ only in ``VLLM_USE_V2_MODEL_RUNNER``.  While each server is up,
run ``python test_kimi_k25_mrv1_mrv2_parity.py mrv1`` (resp. ``mrv2``) to store
raw responses under ``KIMI_K25_PARITY_DIR``; the pytest cases then compare the
two snapshots.  **This file does not start a server and does not collect data**;
the complete weight fingerprint, download / serve commands and the manual
collection procedure are in ``REPRODUCE-kimi-k25-mrv.md`` next to this file.
A missing snapshot is a hard ``pytest.fail``, never a skip: **if this file is
wired into a CI job or run manually**, an unpopulated snapshot directory fails
instead of being silently skipped. This describes the test's own behaviour; the
test is not registered in any nightly / weekly matrix and no CI job runs it.

Accuracy gate: greedy token strings must match exactly and the logprob of the
selected token must stay within ``LOGPROB_ABS_TOL``.  Non-greedy sampling with a
fixed seed is recorded as diagnostic data only: MRV1 and MRV2 use different RNG
implementations, so exact sampling equality is not a valid gate (see the
upstream Model Runner V2 parity discussion).  This mirrors the repository's
existing accuracy rules instead of inventing a new tolerance.

Environment:
  KIMI_MODEL            model id recorded in snapshots / e2e_model marker
  KIMI_K25_BASE_URL     OpenAI-compatible base URL (default http://127.0.0.1:8000/v1)
  KIMI_K25_PARITY_DIR   directory holding mrv1.json / mrv2.json (default /tmp/kimi_k25_parity)
"""

import json
import os
import warnings
from pathlib import Path
from typing import Any

import pytest
import requests

MODEL = os.getenv("KIMI_MODEL", "Eco-Tech/Kimi-K2.5-W4A8")
SERVED_MODEL_NAME = "kimi"
SEED = 1234
MAX_TOKENS = 128
TEMPERATURE = 0.7
TOP_P = 0.95
TOP_LOGPROBS = 5
LOGPROB_ABS_TOL = 0.02
REQUEST_TIMEOUT_SEC = 1800

# Short / long, Chinese / English / code and boundary prompts.
PROMPTS: dict[str, str] = {
    "short_zh": "请用一句话解释什么是张量并行。",
    "short_en": "The capital of France is",
    "code_en": "def quicksort(arr):\n    # implement in Python\n",
    "long_zh": ("请从架构、训练与推理三个角度，详细分析混合专家模型在长上下文场景下的优势与局限。" * 20),
    "long_en": (
        "Explain how mixture-of-experts routing interacts with KV cache management during long "
        "context decoding, and describe the trade-offs for throughput and latency. " * 20
    ),
    "boundary": "",
}

pytestmark = [
    pytest.mark.e2e_model(MODEL),
    pytest.mark.e2e_coverage(
        arch="moe",
        feature="logprobs,long_sequence,mixed_lengths",
        parallel="TP,DP,EP",
        deploy="pd_mix",
        hardware="A3",
        quantization="W4A8",
        graph_mode="full_decode_only",
    ),
]


def _base_url() -> str:
    return os.getenv("KIMI_K25_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")


def _parity_dir() -> Path:
    return Path(os.getenv("KIMI_K25_PARITY_DIR", "/tmp/kimi_k25_parity"))


def _snapshot(runner: str) -> dict[str, Any]:
    path = _parity_dir() / f"{runner}.json"
    if not path.exists():
        pytest.fail(
            f"missing parity snapshot {path}; collect it first with "
            f"`python {__file__} {runner}` while the {runner} server is up. "
            "See REPRODUCE-kimi-k25-mrv.md §6 for the full procedure."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _chat(payload: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(f"{_base_url()}/chat/completions", json=payload, timeout=REQUEST_TIMEOUT_SEC)
    resp.raise_for_status()
    return resp.json()


def _selected_logprobs(choice: dict[str, Any]) -> list[float]:
    """Extract the logprob of each selected token from OpenAI logprobs content."""
    content = (choice.get("logprobs") or {}).get("content") or []
    return [float(item["logprob"]) for item in content if item.get("logprob") is not None]


def _tokens(choice: dict[str, Any]) -> list[str]:
    """OpenAI-compatible logprobs expose token strings, not token ids."""
    content = (choice.get("logprobs") or {}).get("content") or []
    return [str(item["token"]) for item in content if item.get("token") is not None]


def collect(runner: str) -> Path:
    """Capture raw greedy / non-greedy responses for one runner.

    Run once per runner while the corresponding server is serving on
    KIMI_K25_BASE_URL.  The file is intentionally raw: conclusions and derived
    tables are produced from these snapshots, never baked into them.
    """
    if runner not in ("mrv1", "mrv2"):
        raise ValueError("runner must be mrv1 or mrv2")
    snapshot: dict[str, Any] = {
        "runner": runner,
        "model": MODEL,
        "base_url": _base_url(),
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "top_logprobs": TOP_LOGPROBS,
        "greedy": {},
        "non_greedy": {},
    }
    for name, prompt in PROMPTS.items():
        messages = [{"role": "user", "content": prompt or " "}]
        for mode, sampling in (
            ("greedy", {"temperature": 0.0}),
            ("non_greedy", {"temperature": TEMPERATURE, "top_p": TOP_P}),
        ):
            payload = {
                "model": SERVED_MODEL_NAME,
                "messages": messages,
                "max_tokens": MAX_TOKENS,
                "seed": SEED,
                "logprobs": True,
                "top_logprobs": TOP_LOGPROBS,
                **sampling,
            }
            body = _chat(payload)
            choice = body["choices"][0]
            message = choice.get("message") or {}
            # With --reasoning-parser kimi_k2, v0.30.0-a3 returns message.content=None
            # and puts the answer in message.reasoning (verified on the MRV1 server).
            # Older/other builds use reasoning_content; accept either.
            reasoning = message.get("reasoning") or message.get("reasoning_content")
            snapshot[mode][name] = {
                "text": message.get("content") or reasoning,
                "has_reasoning_content": bool(reasoning),
                "reasoning_field": (
                    "reasoning"
                    if message.get("reasoning")
                    else "reasoning_content"
                    if message.get("reasoning_content")
                    else None
                ),
                "tool_calls": message.get("tool_calls"),
                "finish_reason": choice.get("finish_reason"),
                "tokens": _tokens(choice),
                "selected_logprobs": _selected_logprobs(choice),
                "usage": body.get("usage"),
            }
    out_dir = _parity_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{runner}.json"
    out.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


@pytest.mark.parametrize("prompt_name", list(PROMPTS))
def test_kimi_k25_greedy_tokens_match(prompt_name: str) -> None:
    """Hard gate: greedy token ids must be identical between MRV1 and MRV2."""
    mrv1 = _snapshot("mrv1")["greedy"]
    mrv2 = _snapshot("mrv2")["greedy"]
    assert prompt_name in mrv1 and prompt_name in mrv2
    assert mrv1[prompt_name]["tokens"], "no tokens captured (logprobs unavailable?)"
    assert mrv2[prompt_name]["tokens"] == mrv1[prompt_name]["tokens"]


@pytest.mark.parametrize("prompt_name", list(PROMPTS))
def test_kimi_k25_greedy_logprobs_match(prompt_name: str) -> None:
    """Hard gate: selected-token logprobs must stay within the repository tolerance."""
    mrv1 = _snapshot("mrv1")["greedy"]
    mrv2 = _snapshot("mrv2")["greedy"]
    left, right = mrv1[prompt_name]["selected_logprobs"], mrv2[prompt_name]["selected_logprobs"]
    assert len(left) == len(right) > 0
    for a, b in zip(left, right, strict=True):
        assert b == pytest.approx(a, abs=LOGPROB_ABS_TOL)


@pytest.mark.parametrize("prompt_name", list(PROMPTS))
def test_kimi_k25_model_specific_output_parseable(prompt_name: str) -> None:
    """Kimi K2.5 reasoning / tool-call output must remain parseable on both runners."""
    for runner in ("mrv1", "mrv2"):
        greedy = _snapshot(runner)["greedy"][prompt_name]
        assert isinstance(greedy["has_reasoning_content"], bool)
        # At least one parseable body: either plain content or the reasoning field.
        assert greedy["text"] or greedy["has_reasoning_content"]
        assert greedy["tool_calls"] is None or isinstance(greedy["tool_calls"], list)
        assert greedy["finish_reason"] is not None


def test_kimi_k25_non_greedy_diagnostic() -> None:
    """Record fixed-seed sampling agreement as diagnostic data, not a gate.

    MRV1 and MRV2 use different RNG implementations, so a mismatch here is
    expected and is deliberately not asserted as a gate.  The numbers belong in
    the accuracy report; they are diagnostic only, whether run by hand or in CI.
    """
    mrv1, mrv2 = _snapshot("mrv1"), _snapshot("mrv2")
    report: dict[str, Any] = {}
    for name in PROMPTS:
        left = mrv1["non_greedy"][name]["tokens"]
        right = mrv2["non_greedy"][name]["tokens"]
        common = min(len(left), len(right))
        matched = sum(a == b for a, b in zip(left, right, strict=False))
        report[name] = {
            "mrv1_tokens": len(left),
            "mrv2_tokens": len(right),
            "matched_prefix_tokens": matched,
            "match_ratio": matched / common if common else None,
        }
        if common and matched / common < 0.5:
            warnings.warn(f"non-greedy diagnostic: low token agreement for {name}", stacklevel=2)
    out = _parity_dir() / "non_greedy_diagnostic.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    assert report, "no diagnostic data produced"


if __name__ == "__main__":
    import sys

    print(collect(sys.argv[1] if len(sys.argv) > 1 else "mrv1"))

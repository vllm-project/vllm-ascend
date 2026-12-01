from math import ceil
from uuid import uuid4

import requests

from tools.spec_decode_metrics import analysis_metrics, fetch_metrics

_ACCURACY_SUMS = ((2, 3), (3, 6), (1, 7), (2, 4), (3, 4), (6, 7))


def check_local_prefix_cache(
    server,
    model: str,
    *,
    prefix_tokens: int = 4096,
    spec_tokens: int = 0,
    dp_rank: int | None = None,
    min_cache_hit_ratio: float = 0.0,
    accuracy_min_correct: int | None = None,
    accuracy_max_warm_drop: int = 0,
) -> None:
    """Check prefix reuse and optionally score paired cold and warm answers."""
    headers = {"X-data-parallel-rank": str(dp_rank)} if dp_rank is not None else {}
    assert 0 <= min_cache_hit_ratio <= 1, "min_cache_hit_ratio must be between zero and one"
    min_hits = max(1, ceil(prefix_tokens * min_cache_hit_ratio))

    def assert_shared_prefix_hit(hits: int) -> None:
        assert min_hits <= hits <= prefix_tokens, (
            f"Expected reuse of {min_hits} to {prefix_tokens} shared prefix tokens, got {hits}"
        )

    def tokenize(prompt: str) -> list[int]:
        response = requests.post(
            server.url_for("tokenize"),
            json={"model": model, "prompt": prompt, "add_special_tokens": False},
            timeout=60,
        )
        response.raise_for_status()
        tokens = response.json()["tokens"]
        assert tokens, f"Tokenizer returned no tokens for {prompt!r}"
        return tokens

    seed = tokenize(" This paragraph describes a quiet afternoon in the library.")
    prefix = (seed * ((prefix_tokens + len(seed) - 1) // len(seed)))[:prefix_tokens]
    primer = prefix + tokenize("\nThe library closes at")
    probe = prefix + tokenize("\nCount the numbers in order: 1, 2, 3, 4, 5,")
    salt = uuid4().hex

    def complete(
        prompt: list[int], cache_salt: str, output_tokens: int = 1, *, ignore_eos: bool = True
    ) -> tuple[list[int], int, str]:
        response = requests.post(
            server.url_for("v1", "completions"),
            headers=headers,
            json={
                "model": model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": output_tokens,
                "ignore_eos": ignore_eos,
                "return_token_ids": True,
                "cache_salt": cache_salt,
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        token_ids = choice["token_ids"]
        assert token_ids, "APC probe produced no output tokens"
        details = data["usage"]["prompt_tokens_details"]
        assert details is not None and details.get("cached_tokens") is not None, "Missing APC token details"
        return token_ids, details["cached_tokens"], choice["text"]

    _, cold_hits, _ = complete(primer, salt)
    assert cold_hits == 0, f"Isolated prefix unexpectedly hit {cold_hits} cached tokens"
    baseline = analysis_metrics(fetch_metrics(server), spec_tokens) if spec_tokens else None
    reference_tokens = 8
    warm_ids, warm_hits, _ = complete(probe, salt, output_tokens=32 if spec_tokens else reference_tokens)
    assert_shared_prefix_hit(warm_hits)

    if baseline is not None:
        drafts, accepted = analysis_metrics(fetch_metrics(server), spec_tokens)
        assert drafts > baseline[0], "The warm APC request did not produce any speculative drafts"
        assert sum(accepted) > sum(baseline[1]), "The warm APC request did not accept any speculative tokens"

    repeated_ids, repeated_hits, _ = complete(probe, salt, output_tokens=reference_tokens)
    assert repeated_hits >= warm_hits, f"Repeat regressed from {warm_hits} to {repeated_hits} cached tokens"
    cold_ids, reference_hits, _ = complete(probe, uuid4().hex, output_tokens=reference_tokens)
    assert reference_hits == 0, f"Cold reference unexpectedly hit {reference_hits} cached tokens"
    assert len(cold_ids) == reference_tokens, f"Expected {reference_tokens} cold output tokens, got {len(cold_ids)}"
    assert warm_ids[:reference_tokens] == repeated_ids == cold_ids, (
        f"Greedy output changed with cache state: warm={warm_ids[:reference_tokens]}, "
        f"repeat={repeated_ids}, cold={cold_ids}"
    )
    print(
        f"APC probe: shared={prefix_tokens}, cold={cold_hits}, warm={warm_hits}, "
        f"repeat={repeated_hits}, reference={reference_hits}"
    )

    if accuracy_min_correct is None:
        return

    total = len(_ACCURACY_SUMS)
    assert 1 <= accuracy_min_correct <= total, f"accuracy_min_correct must be between 1 and {total}"
    assert accuracy_max_warm_drop >= 0, "accuracy_max_warm_drop must be nonnegative"
    cold_correct = warm_correct = 0
    for left, right in _ACCURACY_SUMS:
        question = (
            "\nComplete the arithmetic equations with the sum as a number.\n"
            "1 + 2 = 3\n4 + 5 = 9\n7 + 8 = 15\n"
            f"{left} + {right} ="
        )
        prompt = prefix + tokenize(question)
        _, cold_hits, cold_text = complete(prompt, uuid4().hex, output_tokens=4, ignore_eos=False)
        _, warm_hits, warm_text = complete(prompt, salt, output_tokens=4, ignore_eos=False)
        assert cold_hits == 0, f"Cold accuracy request unexpectedly hit {cold_hits} cached tokens"
        assert_shared_prefix_hit(warm_hits)
        expected = [str(left + right)]
        cold_correct += cold_text.split()[:1] == expected
        warm_correct += warm_text.split()[:1] == expected
    scores = f"cold={cold_correct}/{total}, warm={warm_correct}/{total}"
    assert min(cold_correct, warm_correct) >= accuracy_min_correct, (
        f"APC accuracy below {accuracy_min_correct}/{total}: {scores}"
    )
    assert cold_correct - warm_correct <= accuracy_max_warm_drop, (
        f"APC warm accuracy lost more than {accuracy_max_warm_drop} correct answers: {scores}"
    )
    print(f"APC accuracy: {scores}")

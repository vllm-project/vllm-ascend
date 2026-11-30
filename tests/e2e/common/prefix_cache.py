from uuid import uuid4

import requests

from tools.spec_decode_metrics import analysis_metrics, fetch_metrics


def check_local_prefix_cache(
    server,
    model: str,
    *,
    prefix_tokens: int = 4096,
    spec_tokens: int = 0,
    dp_rank: int | None = None,
) -> None:
    """Exercise two requests sharing exact prompt token IDs and compare with a cold request."""
    headers = {"X-data-parallel-rank": str(dp_rank)} if dp_rank is not None else {}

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

    def complete(prompt: list[int], cache_salt: str, output_tokens: int = 1) -> tuple[list[int], int]:
        response = requests.post(
            server.url_for("v1", "completions"),
            headers=headers,
            json={
                "model": model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": output_tokens,
                "ignore_eos": True,
                "return_token_ids": True,
                "cache_salt": cache_salt,
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        token_ids = data["choices"][0]["token_ids"]
        assert token_ids, "APC probe produced no output tokens"
        details = data["usage"]["prompt_tokens_details"]
        assert details is not None and details.get("cached_tokens") is not None, "Missing APC token details"
        return token_ids, details["cached_tokens"]

    _, cold_hits = complete(primer, salt)
    assert cold_hits == 0, f"Isolated prefix unexpectedly hit {cold_hits} cached tokens"
    baseline = analysis_metrics(fetch_metrics(server), spec_tokens) if spec_tokens else None
    reference_tokens = 8
    warm_ids, warm_hits = complete(probe, salt, output_tokens=32 if spec_tokens else reference_tokens)
    assert 0 < warm_hits <= prefix_tokens, f"Expected reuse of the shared {prefix_tokens}-token prefix: {warm_hits}"

    if baseline is not None:
        drafts, accepted = analysis_metrics(fetch_metrics(server), spec_tokens)
        assert drafts > baseline[0], "The warm APC request did not produce any speculative drafts"
        assert sum(accepted) > sum(baseline[1]), "The warm APC request did not accept any speculative tokens"

    repeated_ids, repeated_hits = complete(probe, salt, output_tokens=reference_tokens)
    assert repeated_hits >= warm_hits, f"Repeat regressed from {warm_hits} to {repeated_hits} cached tokens"
    cold_ids, reference_hits = complete(probe, uuid4().hex, output_tokens=reference_tokens)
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

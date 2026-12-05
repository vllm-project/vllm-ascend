# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import requests
from vllm.tokenizers import get_tokenizer
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e.pull_request.ascendstore_v1_benchmark import (
    BLOCK_SIZE,
    CONCURRENCY,
    MODEL,
    OUTPUT_TOKEN_COUNT,
    PROMPT_TOKEN_COUNT,
    REUSABLE_TOKEN_COUNT,
    _read_serving_counters,
    _wait_for_prompt_tokens,
    call_worker_rpc,
    make_requests,
    reset_local_prefix_cache,
    write_report,
)
from tests.e2e.pull_request.one_card.v1_rewrite.correctness_worker import prompt_key
from tests.e2e.pull_request.one_card.v1_rewrite.mooncake_server import serve_mooncake

WORKER = "tests.e2e.pull_request.one_card.v1_rewrite.correctness_worker.CorrectnessWorker"


def run_phase(server, prompts: list[list[int]], path: Path, source: str) -> list:
    baseline, preemptions = _read_serving_counters(server)
    call_worker_rpc(server, "start_kv_trace", args=[str(path), str(OUTPUT_TOKEN_COUNT)])
    try:
        response = requests.post(
            server.url_for("v1", "completions"),
            json={
                "model": MODEL,
                "prompt": prompts,
                "max_tokens": OUTPUT_TOKEN_COUNT,
                "temperature": 0,
                "seed": 42,
                "ignore_eos": True,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
                "logprobs": 5,
            },
            timeout=600,
        )
        response.raise_for_status()
        choices = sorted(response.json()["choices"], key=lambda choice: choice["index"])
        assert [choice["index"] for choice in choices] == list(range(len(prompts)))
        for prompt, choice in zip(prompts, choices, strict=True):
            assert choice["prompt_token_ids"] == prompt
            assert choice["finish_reason"] == "length" and len(choice["token_ids"]) == OUTPUT_TOKEN_COUNT
            assert len(choice["logprobs"]["top_logprobs"]) == OUTPUT_TOKEN_COUNT
            steps = json.loads((path / prompt_key(prompt) / "steps.json").read_text())
            assert len(steps) == OUTPUT_TOKEN_COUNT
        total = len(prompts) * PROMPT_TOKEN_COUNT
        delta, after = _wait_for_prompt_tokens(server, baseline, total)
        expected = dict.fromkeys(delta, 0)
        expected["local_compute"] = total if source == "local_compute" else len(prompts)
        if source != "local_compute":
            expected[source] = total - len(prompts)
        assert after == preemptions and delta == expected, (delta, expected, after - preemptions)
        return choices
    finally:
        call_worker_rpc(server, "stop_kv_trace")


def compare_request(left: dict, right: dict, a: Path, b: Path) -> dict:
    pairs = zip(left["token_ids"], right["token_ids"], strict=True)
    split = next((i for i, (x, y) in enumerate(pairs) if x != y), None)
    end = PROMPT_TOKEN_COUNT + (OUTPUT_TOKEN_COUNT - 1 if split is None else split)
    names = sorted(p.name for p in a.glob("*.npy"))
    assert names and names == sorted(p.name for p in b.glob("*.npy"))
    mismatches: dict[str, dict] = {}
    bad_prefix_blocks: set[int] = set()
    prefix_bytes = 0
    for name in names:
        lhs, rhs = (np.load(folder / name, mmap_mode="r") for folder in (a, b))
        is_prefix = name.endswith(".prefix.npy")
        base = 0 if is_prefix else REUSABLE_TOKEN_COUNT
        length = REUSABLE_TOKEN_COUNT if is_prefix else OUTPUT_TOKEN_COUNT
        assert lhs.shape == rhs.shape and len(lhs) == length
        if is_prefix:
            prefix_bytes += lhs.nbytes
        if (a / name).samefile(b / name):
            continue
        stop = min(length, end - base)
        indices = np.flatnonzero(np.any(lhs[:stop] != rhs[:stop], axis=1))
        if not indices.size:
            continue
        if is_prefix:
            bad_prefix_blocks.update((indices // BLOCK_SIZE).tolist())
        pos = int(indices[0])
        label = "transferred_prefix" if is_prefix else "computed_suffix"
        first = mismatches.get(label)
        if first is None or base + pos < first["input_token"]:
            offset = int(np.flatnonzero(lhs[pos] != rhs[pos])[0])
            mismatches[label] = {
                "layer_component": name.rsplit(".", 2)[0],
                "input_token": base + pos,
                "byte_in_token": offset,
                "left": int(lhs[pos, offset]),
                "right": int(rhs[pos, offset]),
            }
    result = {
        "prefix_bytes_compared": prefix_bytes,
        "different_prefix_blocks": sorted(bad_prefix_blocks),
        "first_kv_difference": mismatches,
        "output_ids_equal": split is None,
        "text_equal": left["text"] == right["text"],
    }
    scores = zip(left["logprobs"]["top_logprobs"], right["logprobs"]["top_logprobs"], strict=True)
    score_split = next((i for i, (x, y) in enumerate(scores) if i <= end - PROMPT_TOKEN_COUNT and x != y), None)
    for label, index in (("first_score_difference", score_split), ("first_output_difference", split)):
        if index is None:
            continue
        result[label] = {
            "output_index": index,
            "sides": [
                {
                    "token_id": choice["token_ids"][index],
                    "top_logprobs": choice["logprobs"]["top_logprobs"][index],
                    "scheduled_tokens_by_request": json.loads((folder / "steps.json").read_text())[str(index)],
                }
                for choice, folder in ((left, a), (right, b))
            ],
        }
    return result


@pytest.mark.e2e_model(MODEL)
def test_same_requests_kv_and_decode(tmp_path: Path) -> None:
    model = maybe_model_redirect(MODEL)
    prompts = [s.prompt for s in make_requests(get_tokenizer(model), "benchmark", count=2)]
    keys = [prompt_key(p) for p in prompts]
    assert len(set(keys)) == len(prompts)
    report: dict = {"prompt_keys": keys, "comparisons": {}}
    with TemporaryDirectory(dir=tmp_path) as prefix:
        root = Path(prefix)
        choices: dict[str, list] = {}

        def compare(left: str, right: str):
            rows = [
                compare_request(x, y, root / left / key, root / right / key)
                for x, y, key in zip(choices[left], choices[right], keys, strict=True)
            ]
            report["comparisons"][f"{left} vs {right}"] = rows
            return rows

        try:
            for name, connector in (("production", "AscendStoreConnector"), ("rewrite", "AscendStoreRewriteConnector")):
                with serve_mooncake(
                    tmp_path,
                    model,
                    connector,
                    max_len=16384,
                    max_seqs=CONCURRENCY,
                    pool_bytes=8 << 30,
                    buffer_bytes=1 << 30,
                    worker_extension=WORKER,
                ) as server:
                    for phase, source in (
                        ("cold", "local_compute"),
                        ("local", "local_cache_hit"),
                        ("external", "external_kv_transfer"),
                        ("repeat", "external_kv_transfer"),
                    ):
                        if source == "external_kv_transfer":
                            reset_local_prefix_cache(server)
                            call_worker_rpc(server, "clear_local_kv_data")
                        label = f"{name}-{phase}"
                        choices[label] = run_phase(server, prompts, root / label, source)
                for first, second in (
                    ("cold", "local"),
                    ("cold", "external"),
                    ("local", "external"),
                    ("external", "repeat"),
                ):
                    compare(f"{name}-{first}", f"{name}-{second}")
            for phase in ("cold", "local", "external", "repeat"):
                compare(f"production-{phase}", f"rewrite-{phase}")
        finally:
            write_report(tmp_path / "correctness.json", "ASCENDSTORE_REWRITE_CORRECTNESS", report)
    assert all(
        not row["different_prefix_blocks"] and row["output_ids_equal"] and row["text_equal"]
        for rows in report["comparisons"].values()
        for row in rows
    ), "See the per-request KV, token and scheduling comparisons above"

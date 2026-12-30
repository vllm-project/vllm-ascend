# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check a BF16 Huginn-0125 server in reference or accelerated mode."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

# Generated on 910B3 by the checkpoint's RavenForCausalLM.forward with
# num_steps=32, init_scale=0, FP32 rotary frequencies and greedy selection.
CASES = {
    "What is 2 + 2?": [10, 50, 425, 402, 305, 264, 1101, 376],
    "The capital of France is": [17402, 46, 1147, 305, 264, 4669, 5830, 291],
}


def verify(base_url: str, graph_log: Path | None = None) -> None:
    model = "huginn-0125"
    response = requests.get(f"{base_url}/models", timeout=30)
    response.raise_for_status()
    assert model in {entry["id"] for entry in response.json()["data"]}

    def generate(endpoint, **inputs):
        response = requests.post(
            f"{base_url}/{endpoint}",
            json={"model": model, "temperature": 0, "max_tokens": 8, "return_token_ids": True, **inputs},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["choices"]

    prompts = list(CASES)
    batch = generate("completions", prompt=prompts)
    assert sorted(choice["index"] for choice in batch) == list(range(len(prompts)))
    for choice in batch:
        prompt = prompts[choice["index"]]
        (single,) = generate("completions", prompt=prompt)
        assert single["token_ids"] == choice["token_ids"] == CASES[prompt], (prompt, single, choice)
    (chat,) = generate("chat/completions", messages=[{"role": "user", "content": prompts[0]}])
    assert chat["message"]["content"].strip()

    def at_depth(depth):
        (choice,) = generate(
            "completions", prompt=prompts[1], max_tokens=5, ignore_eos=True, vllm_xargs={"num_steps": depth}
        )
        return choice["token_ids"]

    # The first five greedy reference tokens agree at 8, 16 and 32 passes.
    # Include a distinct one-step output to catch accidental graph replay.
    expected = CASES[prompts[1]][:5]
    short = at_depth(1)
    assert short != expected
    assert at_depth(8) == at_depth(16) == expected
    if graph_log:
        for depth in (8, 16, 32):
            options = {"max_tokens": 5, "ignore_eos": True, "vllm_xargs": {"num_steps": depth}}
            paired = generate("completions", prompt=prompts, **options)
            assert len(paired) == 2
            for choice in paired:
                (single,) = generate("completions", prompt=prompts[choice["index"]], **options)
                assert single["token_ids"] == choice["token_ids"], (depth, single, choice)
        log = graph_log.read_text()
        for depth in (8, 16, 32):
            for size in (1, 2):
                assert f"Replaying Huginn decode ACLGraph with {depth} steps and {size} token" in log, (depth, size)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(at_depth, [1, 32])) == [short, expected]

    response = requests.post(
        f"{base_url}/completions",
        json={"model": model, "prompt": prompts[1], "vllm_xargs": {"num_steps": 0}},
        timeout=30,
    )
    assert response.status_code == 400 and "num_steps" in response.text
    assert at_depth(32) == expected
    print("Huginn-0125 passed greedy parity, chat generation and per-request recurrence checks.")


# This repeated library prompt has a stable greedy continuation across the
# stock and optimized BF16 benchmark runs with default initialization.
LIBRARY = [
    475,
    4984,
    286,
    461,
    6856,
    305,
    302,
    3803,
    1097,
    259,
    5830,
    5723,
    15200,
    856,
    12430,
    46,
    4256,
    3544,
    12073,
    259,
    15356,
    786,
    44,
    259,
    4241,
    2596,
    44,
    295,
    259,
    8067,
    286,
    856,
    2171,
    5113,
    46,
    39691,
    3709,
    264,
    10427,
    1121,
    5233,
    295,
    4820,
    756,
    5104,
    337,
    8607,
    46,
    32,
]


def verify_accelerated(base_url: str, log: Path) -> None:
    assert "Enabled Huginn C220" in log.read_text(), "The server did not select the C220 kernels"
    # The tokenizer splits the space and 'The' at each repetition boundary.
    sequence = LIBRARY * 12
    response = requests.post(
        f"{base_url}/completions",
        json={
            "model": "huginn-0125",
            "prompt": sequence[:512],
            "max_tokens": 64,
            "temperature": 0,
            "return_token_ids": True,
            "ignore_eos": True,
            "skip_special_tokens": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()
    assert result["usage"]["prompt_tokens"] == 512
    tokens = result["choices"][0]["token_ids"]
    assert tokens == sequence[512:576], tokens
    print("Huginn C220 matched all 64 benchmark tokens.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--graph-log", type=Path, help="Check deterministic decode graph replay in this server log")
    mode.add_argument("--accelerated-log", type=Path, help="Check default initialization using this server log")
    args = parser.parse_args()
    if args.accelerated_log:
        verify_accelerated(args.base_url.rstrip("/"), args.accelerated_log)
    else:
        verify(args.base_url.rstrip("/"), args.graph_log)

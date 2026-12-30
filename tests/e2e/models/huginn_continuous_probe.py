# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check continuous compute on a zero-initialized Huginn-0125 server."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import requests

PROMPTS = ["The capital of France is", "What is 2 + 2?"]
# Original Raven forward, BF16, FP32 RoPE, init_scale=0. After prefill,
# pass latent_states[:, -1:] as input_states on each cached decode step.
ARITHMETIC = [10, 50, 425, 402, 305, 264, 1101, 376]
FRANCE = [17402, 46, 1147, 305, 264, 1474, 51493, 5830]
EXPECTED = {
    2: [[264, 9090, 286, 17402, 44, 17402, 44, 17402], [10, 50, 425, 402, 425, 402, 328, 532]],
    8: [FRANCE, ARITHMETIC],
    16: [[17402, 46, 1147, 305, 264, 4669, 5830, 291], ARITHMETIC],
    32: [FRANCE, ARITHMETIC],
}


def verify(base_url):
    def generate(depth, flag, prompt):
        response = requests.post(
            f"{base_url}/completions",
            json={
                "model": "huginn-0125",
                "temperature": 0,
                "max_tokens": 8,
                "return_token_ids": True,
                "ignore_eos": True,
                "prompt": prompt,
                "vllm_xargs": {"num_steps": depth, "continuous_compute": flag},
            },
            timeout=120,
        )
        if flag == 2:
            assert response.status_code == 400 and "continuous_compute" in response.text
            return
        response.raise_for_status()
        return [c["token_ids"] for c in sorted(response.json()["choices"], key=lambda c: c["index"])]

    regular = generate(2, False, PROMPTS[0])
    assert regular != EXPECTED[2][:1]
    for depth, expected in EXPECTED.items():
        single = generate(depth, True, PROMPTS[0])
        paired = generate(depth, 1, PROMPTS)
        print(depth, single, paired, flush=True)
        assert single == expected[:1] and paired == expected, depth
    with ThreadPoolExecutor(max_workers=2) as pool:
        for depth in (2, 8):
            carried = pool.submit(generate, depth, True, PROMPTS[1])
            fresh = pool.submit(generate, 2, False, PROMPTS[0])
            assert carried.result() == EXPECTED[depth][1:]
            assert fresh.result() == regular
    generate(2, 2, PROMPTS[0])
    assert generate(2, 0, PROMPTS[0]) == regular
    print("Continuous compute passed reference, batching, isolation and validation checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    verify(parser.parse_args().base_url.rstrip("/"))

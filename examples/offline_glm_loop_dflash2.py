# SPDX-License-Identifier: Apache-2.0
"""Compare two fresh eager engines with the same BF16 GLM Loop checkpoint.

Run on an Ascend host with a vLLM build containing GLM Loop:
python examples/offline_glm_loop_dflash2.py --target /path/to/bf16 --draft /path/to/dflash2 --tp 16
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def generate(target, draft, tp):
    from vllm import LLM, SamplingParams

    spec = {"method": "dflash", "model": draft, "num_speculative_tokens": 7} if draft else None
    llm = LLM(
        model=target,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=4096,
        tensor_parallel_size=tp,
        disable_log_stats=False,
        speculative_config=spec,
    )
    outputs = llm.generate(
        ["The capital of France is", "Write a Python function that computes the Fibonacci sequence."],
        SamplingParams(temperature=0, max_tokens=64),
    )
    if draft:
        metrics = llm.get_metrics()
        for name in ("num_draft_tokens", "num_accepted_tokens"):
            count = sum(m.value for m in metrics if m.name == f"vllm:spec_decode_{name}")
            print(f"{name} = {count}")
            if count <= 0:
                raise RuntimeError(f"No {name} recorded for DFlash2")
    return [list(output.outputs[0].token_ids) for output in outputs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--baseline-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.baseline_output:
        args.baseline_output.write_text(json.dumps(generate(args.target, None, args.tp)), encoding="utf-8")
        return
    # Release all device memory before loading the second engine.
    with tempfile.TemporaryDirectory() as directory:
        baseline = Path(directory) / "baseline.json"
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--baseline-output", str(baseline)], check=True)
        expected = json.loads(baseline.read_text(encoding="utf-8"))
    if generate(args.target, args.draft, args.tp) != expected:
        raise RuntimeError("Greedy generated token IDs differ with DFlash2 enabled")
    print("GLM Loop greedy parity passed")


if __name__ == "__main__":
    main()

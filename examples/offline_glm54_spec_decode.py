# SPDX-License-Identifier: Apache-2.0
"""Compare two fresh eager engines with the same GLM-5.4 checkpoint.

Requires the experimental image with the integration in examples/glm54_spec_decode.
Choose TP to fit the checkpoint and the draft head counts.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def check_engine_draft(spec, method):
    """Check the resolved engine configuration before interpreting shared counters."""
    if method is None:
        if spec is not None:
            raise RuntimeError("Baseline unexpectedly enabled speculative decoding")
        return
    actual = getattr(spec, "method", None)
    if actual != method:
        raise RuntimeError(f"Requested {method}, engine resolved {actual}")
    hf = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
    architectures = getattr(hf, "architectures", None) or []
    expected = {"dspark": ("Qwen3DSparkModel", "Glm5DSparkForCausalLM"), "dflash": ("DFlash2DraftModel",)}
    if not architectures or architectures[0] not in expected[method]:
        raise RuntimeError(f"Unexpected draft architecture for {method}: {architectures}")
    print(f"Resolved method={actual}, draft={architectures[0]}")


def generate(args, draft):
    from vllm import LLM, SamplingParams

    spec = {"method": args.method, "model": draft, "num_speculative_tokens": args.tokens} if draft else None
    llm = LLM(
        model=args.target,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=4096,
        tensor_parallel_size=args.tp,
        disable_log_stats=False,
        speculative_config=spec,
    )
    check_engine_draft(llm.llm_engine.vllm_config.speculative_config, args.method if draft else None)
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
                raise RuntimeError(f"No {name} recorded for {args.method}")
    sequences = [list(output.outputs[0].token_ids) for output in outputs]
    if len(sequences) != 2 or not all(sequences):
        raise RuntimeError("Expected two non-empty generations")
    return sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--method", choices=("dflash", "dspark"), default="dflash")
    parser.add_argument("--tokens", type=int, help="Draft proposals per step (DFlash2 default 7)")
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--baseline-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens is None and args.method == "dflash":
        args.tokens = 7
    if not args.tokens or args.tokens < 1:
        parser.error("Supply a positive --tokens count matching the draft")
    if args.baseline_output:
        args.baseline_output.write_text(json.dumps(generate(args, None)), encoding="utf-8")
        return
    # Release all device memory before loading the second engine.
    with tempfile.TemporaryDirectory() as directory:
        baseline = Path(directory) / "baseline.json"
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--baseline-output", str(baseline)], check=True)
        expected = json.loads(baseline.read_text(encoding="utf-8"))
    if generate(args, args.draft) != expected:
        raise RuntimeError("Greedy generated token IDs differ with speculation enabled")
    print("GLM Loop greedy parity passed")


if __name__ == "__main__":
    main()

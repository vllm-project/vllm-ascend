# SPDX-License-Identifier: Apache-2.0
"""Check greedy parity or measure probabilistic DFlash2 acceptance on GLM-5.4.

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


def report_acceptance(metrics, require_acceptance=True, steps=None):
    counts = {}
    for name in ("num_drafts", "num_draft_tokens", "num_accepted_tokens"):
        values = [m.value for m in metrics if m.name == f"vllm:spec_decode_{name}"]
        if not values:
            raise RuntimeError(f"Missing speculation counter {name}")
        counts[name] = sum(values)
        print(f"{name} = {counts[name]}")
    drafts, proposed, accepted = counts.values()
    if drafts <= 0 or proposed < drafts or not 0 <= accepted <= proposed:
        raise RuntimeError("Invalid speculation counters")
    if steps is not None and proposed > drafts * steps:
        raise RuntimeError("Draft token count exceeds the configured proposal budget")
    positions = [m.values for m in metrics if m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"]
    if positions:
        by_step = [sum(values) for values in zip(*positions, strict=True)]
        if sum(by_step) != accepted or any(b > a for a, b in zip([drafts] + by_step, by_step)):
            raise RuntimeError("Inconsistent accepted draft prefix counters")
        print(f"Accepted tokens by position = {by_step}")
    if require_acceptance and accepted == 0:
        raise RuntimeError("No accepted tokens recorded")
    length = 1 + accepted / drafts
    print(f"Acceptance length (including bonus) = {length:.4f}")
    return length


def target_options(w8a8c8, spec):
    if not w8a8c8:
        return {}
    if spec is not None:
        spec["kv_cache_dtype"] = "auto"
    return {
        "quantization": "ascend",
        "kv_cache_dtype": "int8",
        "attention_config": {"indexer_kv_dtype": "int8"},
        "block_size": 128,
    }


def generate(args, draft):
    from vllm import LLM, SamplingParams

    spec = {"method": args.method, "model": draft, "num_speculative_tokens": args.tokens} if draft else None
    if draft and args.method == "dflash":
        spec["draft_tensor_parallel_size"] = args.tp
    if draft and args.probabilistic:
        spec.update(draft_sample_method="probabilistic", rejection_sample_method="block", kv_cache_dtype="auto")
    if draft and args.dcp > 1:
        # Replicate draft KV independently of the sharded target history.
        spec["draft_decode_context_parallel_size"] = 1
    options = target_options(args.w8a8c8, spec)
    if args.acl_graph:
        options["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY"}
        if spec is not None:
            spec["enforce_eager"] = False
    llm = LLM(
        **options,
        enable_prefix_caching=False,
        model=args.target,
        dtype="bfloat16",
        enforce_eager=not args.acl_graph,
        max_model_len=4096,
        tensor_parallel_size=args.tp,
        pipeline_parallel_size=args.pp,
        prefill_context_parallel_size=args.pcp,
        decode_context_parallel_size=args.dcp,
        disable_log_stats=False,
        speculative_config=spec,
    )
    resolved = llm.llm_engine.vllm_config.speculative_config
    if args.acl_graph:
        config = llm.llm_engine.vllm_config
        if (
            config.model_config.enforce_eager
            or config.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY"
            or (resolved is not None and resolved.enforce_eager)
        ):
            raise RuntimeError("Engine did not retain the requested decode graph configuration")
    check_engine_draft(resolved, args.method if draft else None)
    prompts = ["The capital of France is", "Write a Python function that computes the Fibonacci sequence."]
    if args.probabilistic:
        hf = resolved.draft_model_config.hf_config
        selector = (getattr(hf, "dflash_config", None) or {}).get("selector_top_k")
        if (
            resolved.draft_sample_method,
            resolved.rejection_sample_method,
            resolved.num_speculative_tokens,
            selector,
        ) != ("probabilistic", "block", 7, 16):
            raise RuntimeError("Expected probabilistic top-16 DFlash2 with seven proposals and block verification")
        outputs = llm.chat(
            [[{"role": "user", "content": text}] for text in prompts],
            SamplingParams(temperature=1.0, top_p=0.95, max_tokens=64),
            chat_template_kwargs={"reasoning_effort": "max"},
        )
    else:
        outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=64))
    if draft:
        report_acceptance(llm.get_metrics(), require_acceptance=not args.probabilistic, steps=args.tokens)
    sequences = [list(output.outputs[0].token_ids) for output in outputs]
    if len(sequences) != 2 or not all(sequences):
        raise RuntimeError("Expected two non-empty generations")
    return sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acl-graph", action="store_true", help="Capture uniform decode batches only")
    parser.add_argument("--target", required=True)
    parser.add_argument("--w8a8c8", action="store_true", help="ModelSlim W8A8 target and INT8 MLA/indexer caches")
    parser.add_argument("--draft", required=True)
    parser.add_argument("--method", choices=("dflash", "dspark"), default="dflash")
    parser.add_argument("--tokens", type=int, help="Draft proposals per step (DFlash2 default 7)")
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--pcp", type=int, default=1)
    parser.add_argument("--dcp", type=int, default=1)
    parser.add_argument("--pp", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--probabilistic", action="store_true", help="Measure DFlash2 acceptance with block verification"
    )
    parser.add_argument("--baseline-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens is None and args.method == "dflash":
        args.tokens = 7
    if not args.tokens or args.tokens < 1:
        parser.error("Supply a positive --tokens count matching the draft")
    if args.probabilistic:
        if args.method != "dflash" or args.tokens != 7 or args.baseline_output:
            parser.error("--probabilistic requires DFlash2 with seven proposals and no baseline")
        generate(args, args.draft)
        return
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

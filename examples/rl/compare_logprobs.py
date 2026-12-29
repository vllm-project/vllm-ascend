# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare vLLM rollout and verl FSDP2 response logprobs on one NPU."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean

RESPONSE_LEN = 12
PROMPTS = [
    "The capital of France is",
    "Write a Python expression to calculate the area of a circle with radius r. Answer:",
    "One, two, three, four,",
]


def compare(train_logprobs, rows):
    errors = []
    for prompt, (scores, row) in enumerate(zip(train_logprobs, rows, strict=True), start=1):
        prompt_len = len(row["prompt"])
        response = row["response"]
        if not prompt_len or not response or len(scores) != prompt_len + len(response):
            raise ValueError("Expected one trainer score per input position and a nonempty prompt and response")
        # Position i predicts token i+1. The last position has no next token.
        tokens = zip(response, scores[prompt_len - 1 : -1], row["scores"], strict=True)
        for position, (token, trainer_score, rollout_score) in enumerate(tokens, start=1):
            diff = abs(trainer_score - rollout_score)
            if not math.isfinite(diff):
                raise ValueError(f"Non-finite logprob at prompt {prompt}, response position {position}")
            errors.append((diff, prompt, position, token, trainer_score, rollout_score))

    if not errors:
        raise ValueError("Expected at least one response token")
    largest, prompt, position, token, trainer_score, rollout_score = max(errors, key=lambda item: item[0])
    return {
        "response_tokens": len(errors),
        "mean_abs_diff": mean(item[0] for item in errors),
        "max_abs_diff": largest,
        "prompt": prompt,
        "position": position,
        "token_id": token,
        "trainer_logprob": trainer_score,
        "rollout_logprob": rollout_score,
    }


def check_trajectory(rows, reference):
    for row, trace in zip(rows, reference, strict=True):
        if row["prompt"] != trace["prompt"] or row["response"] != trace["response"]:
            raise ValueError("Expected identical prompt and response token IDs")


def make_prompts(encode):
    prompts = [encode(text) for text in PROMPTS]
    # Exercise the last slot in a page, the first slot in the next page and a second crossing.
    context = encode("The following is an exercise in geometry. " * 40)
    for length in (127, 128, 129, 255, 257):
        prompts.append(context[: length - len(prompts[1])] + prompts[1])
    return [{"prompt_token_ids": ids} for ids in prompts]


def rollout(model, replay_from, fa3, batch_invariant, batch_size):
    # Start each process with the same defaults. The RL config enables invariance when requested.
    for name in ("VLLM_BATCH_INVARIANT", "HCCL_DETERMINISTIC", "LCCL_DETERMINISTIC"):
        os.environ.pop(name, None)

    from vllm import LLM, PromptType, SamplingParams

    options = {}
    if replay_from:
        options = {
            "enable_trace_replay": True,
            "additional_config": {
                "rl_config": {
                    "enabled": True,
                    "enable_training_consistency": fa3,
                    "enable_batch_invariant": batch_invariant,
                }
            },
        }
    llm = LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_model_len=512,
        max_num_seqs=4,
        block_size=128,
        enable_chunked_prefill=False,
        gpu_memory_utilization=0.5,
        enable_prefix_caching=False,
        seed=0,
        **options,
    )
    prompts: list[PromptType]
    if replay_from:
        traces = json.loads(replay_from.read_text())
        prompts = [{"prompt_token_ids": row["prompt"]} for row in traces]
        params = [SamplingParams(temperature=0, logprobs=1, trace_decode_token_ids=row["response"]) for row in traces]
    else:
        prompts = make_prompts(llm.get_tokenizer().encode)
        params = [SamplingParams(temperature=0, max_tokens=RESPONSE_LEN, ignore_eos=True, logprobs=1) for _ in prompts]

    rows = []
    for start in range(0, len(prompts), batch_size):
        group = slice(start, start + batch_size)
        for result in llm.generate(prompts[group], params[group], use_tqdm=False):
            output = result.outputs[0]
            scores = [step[t].logprob for t, step in zip(output.token_ids, output.logprobs, strict=True)]
            rows.append({"prompt": result.prompt_token_ids, "response": list(output.token_ids), "scores": scores})
    if replay_from:
        check_trajectory(rows, traces)
    elif len(rows) != len(prompts) or any(len(row["response"]) != RESPONSE_LEN for row in rows):
        raise ValueError(f"Expected {len(prompts)} responses of {RESPONSE_LEN} tokens each")
    return rows


def trainer(model, rows):
    import torch
    from verl.trainer.config import CheckpointConfig
    from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group
    from verl.utils.tensordict_utils import get_tensordict
    from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    def nested(tensor):
        return torch.nested.nested_tensor([tensor], layout=torch.jagged)

    initialize_global_process_group()
    try:
        engine = FSDPEngineWithLMHead(
            HFModelConfig(
                path=model, enable_gradient_checkpointing=False, use_fused_kernels=False, use_remove_padding=True
            ),
            FSDPEngineConfig(strategy="fsdp2", forward_only=True, model_dtype="bf16", use_torch_compile=False),
            FSDPOptimizerConfig(),
            CheckpointConfig(),
        )
        engine.initialize()
        scores = []
        with engine.eval_mode(), torch.no_grad():
            for row in rows:
                ids = torch.tensor(row["prompt"] + row["response"])
                batch = get_tensordict(
                    {"input_ids": nested(ids), "position_ids": nested(torch.arange(len(ids)))},
                    {"temperature": 1.0},
                )
                _, output = engine.forward_step(batch, loss_function=None, forward_only=True)
                scores.append(output["model_output"]["log_probs"].values().float().cpu().tolist())
        return scores
    finally:
        destroy_global_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rollout", "trainer"])
    parser.add_argument("model", help="Local checkpoint directory shared by both stages")
    parser.add_argument(
        "trace", nargs="+", type=Path, help="One rollout output or one or more trainer input JSON files"
    )
    parser.add_argument("--replay-from", type=Path, help="Force the saved token IDs during decoding")
    parser.add_argument("--fa3", action="store_true", help="Use FA3 attention for rollout")
    parser.add_argument("--batch-invariant", action="store_true", help="Enable batch-invariant rollout operators")
    parser.add_argument("--batch-size", type=int, choices=[1, 4], help="Submit one prompt at a time or groups of four")
    args = parser.parse_args()
    if args.stage == "trainer" and (args.replay_from or args.batch_size):
        parser.error("--replay-from and --batch-size only apply to rollout")
    if (args.fa3 or args.batch_invariant) and not args.replay_from:
        parser.error("--fa3 and --batch-invariant require --replay-from")
    if args.stage == "rollout":
        if len(args.trace) != 1:
            parser.error("rollout requires exactly one output file")
        rows = rollout(args.model, args.replay_from, args.fa3, args.batch_invariant, args.batch_size or 4)
        args.trace[0].write_text(json.dumps(rows, allow_nan=False))
    else:
        traces = [json.loads(path.read_text()) for path in args.trace]
        for rows in traces[1:]:
            check_trajectory(rows, traces[0])
        scores = trainer(args.model, traces[0])
        for path, rows in zip(args.trace, traces, strict=True):
            print(json.dumps({"trace": path.name, **compare(scores, rows)}))


if __name__ == "__main__":
    main()

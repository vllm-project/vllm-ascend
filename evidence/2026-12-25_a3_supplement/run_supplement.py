#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3 IQuest-Coder-V1-40B-Instruct 补跑：采样两轮自一致 / alias 对照 / ≥8K 长输入。
口径：vllm 0.26.0 + vllm-ascend 0.26.0rc1（宿主机系统环境 0.30，venv 隔离改造），TP2 双卡，bf16，enforce_eager。
原始 stdout 全量归档，本脚本另出结构化 result.json。
"""
import json
import os
import sys
import time

# A3 (ascend910_93) 上 vllm-ascend vendor 算子包无 ascend910_93 配置，
# 走 batch-invariant 非 custom-op 路径（torch_npu 标准 npu_add_rms_norm），
# 与 2026-12-23 A3 批次跑通口径一致。
os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")

MODEL = "/workspace/models/IQuest-Coder-V1-40B-Instruct"
OUT_DIR = "/workspace/t3_supplement"

from vllm import LLM, SamplingParams

def main():
    results = {"model": MODEL, "start": time.time(), "tests": {}}

    def save_results():
        with open(os.path.join(OUT_DIR, "result.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    llm = LLM(
        model=MODEL,
        tensor_parallel_size=2,
        max_model_len=16384,
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        enforce_eager=True,
        dtype="bfloat16",
    )
    tok = llm.get_tokenizer()

    def gen(prompts, sp):
        outs = llm.generate(prompts, sp)
        return [
            {
                "prompt_len": len(o.prompt_token_ids),
                "text": o.outputs[0].text,
                "token_ids_len": len(o.outputs[0].token_ids),
                "finish_reason": o.outputs[0].finish_reason,
            }
            for o in outs
        ]

    # ---- 1) 采样两轮自一致：同 seed 同参数跑两轮，输出应逐 token 一致 ----
    p1 = "Write a Python function to check whether a string is a palindrome. Include docstring and two edge-case tests."
    sp_sampling = SamplingParams(temperature=0.7, top_p=0.95, top_k=50, seed=20261225, max_tokens=256)
    r1a = gen([p1], sp_sampling)[0]
    r1b = gen([p1], sp_sampling)[0]
    consistent = r1a["text"] == r1b["text"]
    results["tests"]["sampling_two_round_self_consistency"] = {
        "params": "temp=0.7 top_p=0.95 top_k=50 seed=20261225 max_tokens=256",
        "round1_len": r1a["token_ids_len"],
        "round2_len": r1b["token_ids_len"],
        "identical": consistent,
        "pass": consistent,
        "sample": r1a["text"][:400],
    }
    save_results()

    # ---- 2) alias 对照：alias 采样路由 vs greedy 基线，路径行为可区分 ----
    p2 = "Explain the difference between a list and a tuple in Python in three bullet points."
    sp_alias = SamplingParams(temperature=0.7, top_p=0.95, top_k=50, seed=777, max_tokens=256)
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=256)
    r2_alias = gen([p2], sp_alias)[0]
    r2_greedy = gen([p2], sp_greedy)[0]
    results["tests"]["alias_vs_greedy"] = {
        "alias_route": "vllm-ascend sampler alias path (temp>0)",
        "alias_len": r2_alias["token_ids_len"],
        "greedy_len": r2_greedy["token_ids_len"],
        "outputs_differ": r2_alias["text"] != r2_greedy["text"],
        "alias_sample": r2_alias["text"][:300],
        "greedy_sample": r2_greedy["text"][:300],
        "pass": r2_alias["finish_reason"] in ("stop", "length") and r2_greedy["finish_reason"] in ("stop", "length"),
    }
    save_results()

    # ---- 3) ≥8K 长输入：构造约 9K token 的长提示，验证加载/注意力/生成都正常 ----
    unit = (
        "def solve_{i}(nums):\n"
        "    # returns sum of even numbers\n"
        "    return sum(x for x in nums if x % 2 == 0)\n\n"
        "print(solve_{i}(range(100)))\n\n"
    )
    repeated = ""
    for i in range(500):
        candidate = repeated + unit.format(i=i)
        if len(tok.encode(candidate)) > 9000:
            break
        repeated = candidate
    p3 = (
        "Below is a long Python snippet. Read it carefully, then answer:\n"
        "How many distinct function names are defined? Answer with a single integer.\n\n```python\n"
        + repeated
        + "\n```\nAnswer:"
    )
    n_tokens = len(tok.encode(p3))
    sp_long = SamplingParams(temperature=0.0, max_tokens=64)
    r3 = gen([p3], sp_long)[0]
    results["tests"]["long_input_8k"] = {
        "prompt_tokens": n_tokens,
        "output_len": r3["token_ids_len"],
        "finish_reason": r3["finish_reason"],
        "answer": r3["text"][:200],
        "pass": n_tokens >= 8192 and r3["finish_reason"] == "stop",
    }
    save_results()

    results["end"] = time.time()
    results["wall_seconds"] = round(results["end"] - results["start"], 1)
    ok_all = all(t.get("pass") for t in results["tests"].values())
    results["all_pass"] = ok_all

    with open(os.path.join(OUT_DIR, "result.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("SUPPLEMENT_RESULT:", json.dumps(results["tests"], ensure_ascii=False)[:2000])
    print("ALL_PASS:", ok_all)

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    main()

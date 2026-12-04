#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Offline benchmark for Grammar-as-a-Drafter (``additional_config["gaad"]``).

Reports wall time, output tokens, acceptance length and the output text and
token ids, so two runs can be compared for speed and for identical outputs.
Run one configuration per process and compare wall times of runs measured in
the same window: the result files carry everything needed for that.

Workloads:

``character``
    The regex benchmark the GaaD paper uses (arXiv 2611.28349 sec. 5.1): the
    LMSYS compressed-FSM character regex, as published with SGLang's
    jump-forward decoding. Eleven fixed keys with fixed indentation, four
    enums, one number and five free-text fields; 50 prompts.
``character_unbounded``
    The same regex with ``{1,16}`` replaced by ``+``. xgrammar fills a bitmask
    row far more slowly for a bounded repeat, so this separates that host-side
    cost from the device side.
``extract``, ``extract_compact``
    A ground-truth variant: each prompt states a synthetic character's facts
    and the model fills the same regex (``extract_compact`` without the
    indentation). ``--score`` then reports per-field accuracy, so fast mode's
    effect on output content can be measured. Nothing here is recalled from
    the model's parameters.

Examples::

    # GaaD, fast mode: rows 8 wide, the MTP drafter fills 3 slots
    python benchmark_gaad_structured_output.py --model Qwen/Qwen3.5-2B \\
        --workload character --k 8 --gaad-draft-tokens 3 --out gaad_fast.json

    # Baseline for it: MTP alone with 3 draft tokens
    python benchmark_gaad_structured_output.py --model Qwen/Qwen3.5-2B \\
        --workload character --k 3 --out mtp_k3.json

    # Speedup, the paper's metric (wall time, not tokens/s: GaaD emits fewer)
    python benchmark_gaad_structured_output.py --compare mtp_k3.json gaad_fast.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import regex as re  # type: ignore[import-untyped]

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# The LMSYS compressed-FSM character regex, as used by the paper.
CHARACTER_REGEX = (
    r"""\{\n"""
    r"""    "name": "[\w\d\s]{1,16}",\n"""
    r"""    "house": "(Gryffindor|Slytherin|Ravenclaw|Hufflepuff)",\n"""
    r"""    "blood status": "(Pure-blood|Half-blood|Muggle-born)",\n"""
    r"""    "occupation": "(student|teacher|auror|ministry of magic|death eater|order of the phoenix)",\n"""
    r"""    "wand": \{\n"""
    r"""        "wood": "[\w\d\s]{1,16}",\n"""
    r"""        "core": "[\w\d\s]{1,16}",\n"""
    r"""        "length": [0-9]{1,2}\.[0-9]{0,2}\n"""
    r"""    \},\n"""
    r"""    "alive": "(Alive|Deceased)",\n"""
    r"""    "patronus": "[\w\d\s]{1,16}",\n"""
    r"""    "bogart": "[\w\d\s]{1,16}"\n"""
    r"""\}"""
)
FIELDS = ["name", "house", "blood status", "occupation", "wood", "core", "length", "alive", "patronus", "bogart"]

# 50 prompts, as in the paper.
CHARACTERS = [
    "Harry Potter",
    "Hermione Granger",
    "Ron Weasley",
    "Albus Dumbledore",
    "Severus Snape",
    "Draco Malfoy",
    "Luna Lovegood",
    "Neville Longbottom",
    "Minerva McGonagall",
    "Rubeus Hagrid",
    "Ginny Weasley",
    "Sirius Black",
    "Remus Lupin",
    "Bellatrix Lestrange",
    "Lord Voldemort",
    "Cedric Diggory",
    "Cho Chang",
    "Fred Weasley",
    "George Weasley",
    "Dolores Umbridge",
    "Gilderoy Lockhart",
    "Nymphadora Tonks",
    "Kingsley Shacklebolt",
    "Arthur Weasley",
    "Molly Weasley",
    "Lucius Malfoy",
    "Peter Pettigrew",
    "Horace Slughorn",
    "Filius Flitwick",
    "Pomona Sprout",
    "Alastor Moody",
    "Viktor Krum",
    "Fleur Delacour",
    "Dobby",
    "Kreacher",
    "Argus Filch",
    "Quirinus Quirrell",
    "Bill Weasley",
    "Charlie Weasley",
    "Percy Weasley",
    "Dean Thomas",
    "Seamus Finnigan",
    "Lavender Brown",
    "Oliver Wood",
    "Lily Potter",
    "James Potter",
    "Narcissa Malfoy",
    "Gellert Grindelwald",
    "Newt Scamander",
    "Rita Skeeter",
]

# Synthetic characters for the ground-truth workloads.
EXTRACT_NAMES = [
    "Elara Thornwood",
    "Cedric Ashby",
    "Mira Holloway",
    "Tobias Fenn",
    "Isolde Marsh",
    "Rowan Blackwell",
    "Nina Castell",
    "Felix Ardent",
    "Odette Rook",
    "Silas Wren",
    "Lyra Quill",
    "Jasper Vane",
    "Hazel Morrow",
    "Ezra Penhallow",
    "Clara Sterling",
    "Milo Hartley",
    "Ivy Calloway",
    "Rufus Grimsby",
    "Thea Lindqvist",
    "Arlo Pemberton",
    "Wren Ashcombe",
    "Gideon Pratt",
    "Selene Darrow",
    "Hugo Beaumont",
    "Petra Vossler",
]
EXTRACT_VALUES = {
    "house": ["Gryffindor", "Slytherin", "Ravenclaw", "Hufflepuff"],
    "blood status": ["Pure-blood", "Half-blood", "Muggle-born"],
    "occupation": ["student", "teacher", "auror", "ministry of magic", "death eater", "order of the phoenix"],
    "wood": ["Oak", "Holly", "Willow", "Elm", "Ash", "Cherry", "Vine", "Hawthorn", "Walnut", "Rowan"],
    "core": ["Phoenix feather", "Unicorn hair", "Dragon heart", "Veela hair", "Thestral hair"],
    "alive": ["Alive", "Deceased"],
    "patronus": ["Otter", "Stag", "Hare", "Silver fox", "Wolf", "Swan", "Barn owl", "Horse", "Badger", "Lynx"],
    "bogart": ["Giant spider", "Dementor", "Snake", "Fire", "Clown", "Werewolf", "Banshee", "Mummy", "Storm"],
}


def workload_regex(workload: str) -> str:
    if workload == "character_unbounded":
        return CHARACTER_REGEX.replace("{1,16}", "+")
    if workload == "extract_compact":
        return CHARACTER_REGEX.replace(r"\n", "").replace("        ", "").replace("    ", "").replace('": ', '":')
    return CHARACTER_REGEX


def extract_truths(num_prompts: int) -> list[dict]:
    rng = random.Random(0)
    truths = []
    for i in range(num_prompts):
        truth = {"name": EXTRACT_NAMES[i % len(EXTRACT_NAMES)]}
        truth |= {key: rng.choice(values) for key, values in EXTRACT_VALUES.items()}
        truth["length"] = f"{rng.randint(8, 14)}.{rng.choice(['0', '25', '5', '75'])}"
        truths.append(truth)
    return truths


def extract_prompt(truth: dict) -> str:
    return (
        f"Profile notes. {truth['name']} belongs to {truth['house']}. By blood, "
        f"{truth['name'].split()[0]} is {truth['blood status']}, and their occupation is listed as "
        f"{truth['occupation']}. Their patronus takes the form of a {truth['patronus']}, and their "
        f"boggart appears as {truth['bogart']}. The wand is {truth['length']} inches, made of "
        f"{truth['wood']} with a {truth['core']} core. Current status: {truth['alive']}. "
        "Please fill in the following information about this character."
    )


def build_prompts(workload: str, num_prompts: int) -> list[list[dict]]:
    if workload.startswith("extract"):
        contents = [extract_prompt(truth) for truth in extract_truths(num_prompts)]
    else:
        contents = [
            f"{CHARACTERS[i % len(CHARACTERS)]} is a character in Harry Potter. "
            "Please fill in the following information about this character."
            for i in range(num_prompts)
        ]
    return [[{"role": "user", "content": content}] for content in contents]


def parse_fields(text: str) -> dict:
    parsed = {}
    for field in FIELDS:
        match = re.search(rf'"{re.escape(field)}":\s*"?([^"\n,}}]*)"?', text)
        parsed[field] = match.group(1).strip() if match else None
    return parsed


def field_matches(field: str, value: str | None, truth: str | None) -> bool:
    if value is None or truth is None:
        return False
    if field == "length":
        try:
            return float(value) == float(truth)
        except ValueError:
            return False
    return value.casefold() == truth.casefold()


def score(result: dict) -> dict | None:
    """Per-field accuracy against the ground truth, for the extract workloads."""
    truths = result.get("truths")
    if not truths:
        return None
    per_field = {
        field: sum(
            field_matches(field, parse_fields(text)[field], truth[field])
            for text, truth in zip(result["texts"], truths)
        )
        for field in FIELDS
    }
    return {
        "num_prompts": len(truths),
        "fields_correct": f"{sum(per_field.values())}/{len(FIELDS) * len(truths)}",
        "per_field": per_field,
    }


def metric_delta(before, after, name):
    def value(metrics):
        for metric in metrics:
            if metric.name == name:
                return getattr(metric, "value", None)
        return None

    start, end = value(before), value(after)
    return None if start is None or end is None else end - start


def compare(baseline_path: str, candidate_path: str) -> None:
    with open(baseline_path) as handle:
        baseline = json.load(handle)
    with open(candidate_path) as handle:
        candidate = json.load(handle)
    identical = sum(a == b for a, b in zip(baseline["token_ids"], candidate["token_ids"]))
    print(
        json.dumps(
            {
                "baseline_wall_s": round(baseline["wall_s"], 2),
                "candidate_wall_s": round(candidate["wall_s"], 2),
                "speedup": round(baseline["wall_s"] / candidate["wall_s"], 3),
                "output_tokens": [baseline["out_tokens"], candidate["out_tokens"]],
                "token_identical": f"{identical}/{len(baseline['token_ids'])}",
                "regex_valid": [baseline.get("regex_valid"), candidate.get("regex_valid")],
                "score": [score(baseline), score(candidate)],
            },
            indent=2,
        )
    )


def run(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    speculative_config = None
    if args.k > 0:
        speculative_config = {"method": args.method, "num_speculative_tokens": args.k}
        if args.method == "ngram":
            speculative_config.update(prompt_lookup_min=2, prompt_lookup_max=5)
    additional_config = {}
    if args.gaad or args.gaad_draft_tokens is not None or args.gaad_mode is not None:
        gaad = {"mode": args.gaad_mode or "fast"}
        if args.gaad_draft_tokens is not None:
            gaad["draft_tokens"] = args.gaad_draft_tokens
        additional_config["gaad"] = gaad

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_num_seqs=args.batch,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.memory_utilization,
        speculative_config=speculative_config,
        # GaaD plans its rows from the committed grammar state.
        async_scheduling=False,
        enable_prefix_caching=False,
        disable_log_stats=False,
        # The xgrammar backend reads the engine-level flag; the per-request
        # StructuredOutputsParams.disable_any_whitespace is ignored (vLLM 0.34).
        structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True},
        **({"additional_config": additional_config} if additional_config else {}),
    )
    prompts = build_prompts(args.workload, args.n)
    regex = workload_regex(args.workload)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        structured_outputs=StructuredOutputsParams(regex=regex),
    )
    chat_kwargs = {"enable_thinking": False}

    llm.chat(prompts[: min(4, len(prompts))], sampling_params, chat_template_kwargs=chat_kwargs, use_tqdm=False)
    before = llm.get_metrics()
    start = time.perf_counter()
    outputs = llm.chat(prompts, sampling_params, chat_template_kwargs=chat_kwargs, use_tqdm=False)
    wall_s = time.perf_counter() - start
    after = llm.get_metrics()

    num_drafts = metric_delta(before, after, "vllm:spec_decode_num_drafts")
    num_accepted = metric_delta(before, after, "vllm:spec_decode_num_accepted_tokens")
    texts = [output.outputs[0].text for output in outputs]
    out_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    result = {
        "config": vars(args),
        "wall_s": wall_s,
        "out_tokens": out_tokens,
        "tok_per_s": out_tokens / wall_s,
        "num_drafts": num_drafts,
        "num_draft_tokens": metric_delta(before, after, "vllm:spec_decode_num_draft_tokens"),
        "num_accepted": num_accepted,
        "acceptance_length": (1 + num_accepted / num_drafts) if num_drafts else None,
        # The paper's tau: output tokens per target forward pass (one prefill
        # pass per request plus one pass per decode step).
        "tau": (out_tokens / (num_drafts + len(outputs))) if num_drafts else None,
        "regex_valid": f"{sum(bool(re.fullmatch(regex, text)) for text in texts)}/{len(texts)}",
        "truths": extract_truths(args.n) if args.workload.startswith("extract") else None,
        "texts": texts,
        "token_ids": [list(output.outputs[0].token_ids) for output in outputs],
    }
    with open(args.out, "w") as handle:
        json.dump(result, handle, ensure_ascii=False)
    summary = {key: value for key, value in result.items() if key not in ("texts", "token_ids", "truths", "config")}
    summary["score"] = score(result)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), help="compare two result files")
    parser.add_argument("--model")
    parser.add_argument("--out", help="result file")
    parser.add_argument(
        "--workload",
        default="character",
        choices=["character", "character_unbounded", "extract", "extract_compact"],
    )
    parser.add_argument("--k", type=int, default=8, help="num_speculative_tokens (row width); 0 disables")
    parser.add_argument("--method", default="mtp", help="speculative method")
    parser.add_argument("--gaad", action="store_true", help="turn GaaD on (implied by the two options below)")
    parser.add_argument("--gaad-draft-tokens", type=int, default=None, help="additional_config.gaad.draft_tokens")
    parser.add_argument("--gaad-mode", default=None, choices=["fast", "lossless"], help="additional_config.gaad.mode")
    parser.add_argument("--n", type=int, default=50, help="number of prompts")
    parser.add_argument("--batch", type=int, default=1, help="max_num_seqs")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--memory-utilization", type=float, default=0.85)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()

    if args.compare:
        compare(*args.compare)
        return
    if not args.model or not args.out:
        parser.error("--model and --out are required unless --compare is given")
    run(args)


if __name__ == "__main__":
    main()

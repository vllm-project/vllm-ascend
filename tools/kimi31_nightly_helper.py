"""Prepare data and collect cache counters for the Kimi K3.1 five-scene Nightly case."""

import argparse
import gzip
import json
from collections import defaultdict
from os.path import commonprefix
from pathlib import Path
from time import monotonic
from urllib.request import urlopen
from uuid import uuid4

import regex as re

from tests.e2e.common.multi_node.utils import get_cluster_ips
from tools.aisbench import REQUEST_CONF_DIR

WORK_ROOT = Path("/tmp/kimi31-five-scenes")
OUTPUT_ROOT = Path("outputs/kimi31-cache")
DATA_ROOT = Path("/root/.cache/modelscope/hub/datasets/ares8364")
DATASETS = {
    16384: DATA_ROOT / "GSM8K-Kimi-K3.1-Pro-in16384-prefix0",
    131072: DATA_ROOT / "GSM8K-Kimi-K3.1-Pro-in131072-prefix90",
}
# Round name, dataset, zero-based offset, warmup count, formal count, cache mode.
ROUNDS = (
    ("s1_r1", DATASETS[16384], 902, 0, 8, "cold"),
    ("s2_r1", DATASETS[131072], 636, 2, 24, "shared_prefix"),
    ("s3_r1", DATASETS[131072], 243, 0, 8, "cold"),
    ("s4_r1", DATASETS[16384], 500, 1, 48, "near_full_prefix"),
    ("s5_r1", DATASETS[131072], 500, 1, 48, "near_full_prefix"),
)
MIN_NEAR_FULL_PREFIX_CHAR_FRACTION = 0.98
CACHE_FAMILIES = ("prefix_cache", "external_prefix_cache")
COUNTERS = tuple(f"{family}_{kind}_total" for family in CACHE_FAMILIES for kind in ("queries", "hits"))
COUNTERS += ("num_preemptions_total",)
COUNTER_LINE = re.compile(r"^vllm:(\w+)(?:\{.*\})?\s+(\S+)")
SERVICE_PORT = 8080
METRICS_TIMEOUT_SECONDS = 10

COLD_CHAT_SOURCE = """from uuid import uuid4

from ais_bench.benchmark.models import VLLMCustomAPIChat


class Kimi31NightlyColdChat(VLLMCustomAPIChat):
    async def get_request_body(self, *args, **kwargs):
        body = await super().get_request_body(*args, **kwargs)
        if body:
            body["cache_salt"] = uuid4().hex
        return body
"""


def iter_dataset_rows(source):
    # Prefer the reassembled file if the cache contains both forms.
    jsonl = source / "test.jsonl"
    compressed = source / "test.jsonl.gz"
    if jsonl.is_file():
        files = [jsonl]
    elif compressed.is_file():
        files = [compressed]
    else:
        files = sorted(source.glob("test-*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(
            f"{source}: expected test.jsonl, test.jsonl.gz, or test-*.jsonl.gz. "
            f"Stage the merged ModelScope dataset ares8364/{source.name} in this CI cache path before running Nightly."
        )

    for file in files:
        open_file = gzip.open if file.suffix == ".gz" else open
        with open_file(file, "rt", encoding="utf-8") as stream:
            yield from (line.rstrip("\r\n") for line in stream if line.strip())


def read_selected_rows(source, indices):
    rows = {}
    for index, line in enumerate(iter_dataset_rows(source)):
        if index in indices:
            rows[index] = line
            if len(rows) == len(indices):
                return rows
    raise ValueError(f"{source}: missing dataset rows {sorted(indices - rows.keys())}")


def prepare_datasets():
    required_rows = defaultdict(set)
    for _, dataset, offset, warmup_count, formal_count, _ in ROUNDS:
        required_rows[dataset].update(range(offset, offset + warmup_count + formal_count))
    selected = {dataset: read_selected_rows(dataset, indices) for dataset, indices in required_rows.items()}

    for name, dataset, offset, warmup_count, formal_count, mode in ROUNDS:
        rows = [selected[dataset][index] for index in range(offset, offset + warmup_count + formal_count)]
        questions = [json.loads(row)["question"] for row in rows]
        if len(set(questions)) != len(rows):
            raise ValueError(f"{name}: dataset slice contains duplicate questions")
        if mode == "near_full_prefix":
            # Catch the original dataset being staged by mistake. Cache hit rates are measured separately.
            shared_fraction = len(commonprefix(questions)) / max(map(len, questions))
            if shared_fraction < MIN_NEAR_FULL_PREFIX_CHAR_FRACTION:
                raise ValueError(
                    f"{name}: {dataset} rows [{offset}, {offset + len(rows)}) share only "
                    f"{shared_fraction:.1%} of prompt text; stage the merged near-full-prefix dataset"
                )
        splits = {"warmup": rows[:warmup_count], "formal": rows[warmup_count:]}
        for phase, split in splits.items():
            if not split:
                continue
            directory = WORK_ROOT / f"{name}_{phase}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "train.jsonl").write_text("", encoding="utf-8")
            (directory / "test.jsonl").write_text("\n".join(split) + "\n", encoding="utf-8")


def prepare_request_configs():
    configs = Path(REQUEST_CONF_DIR)
    source = (configs / "vllm_api_stream_chat.py").read_text(encoding="utf-8")
    model_type = "type=VLLMCustomAPIChat,"
    generation = "generation_kwargs=dict("
    if source.count(model_type) != 1 or source.count(generation) != 1:
        raise ValueError("Unexpected AISBench streaming-chat template")

    # Keep the case-specific model importable from the editable AISBench checkout.
    model_path = configs.parents[2] / "models/api_models/kimi31_nightly_cold_chat.py"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(COLD_CHAT_SOURCE, encoding="utf-8")
    cold_config = (
        "from ais_bench.benchmark.models.api_models.kimi31_nightly_cold_chat import Kimi31NightlyColdChat\n"
        + source.replace(model_type, "type=Kimi31NightlyColdChat,", 1)
    )
    (configs / "vllm_api_stream_chat_kimi31_cold.py").write_text(cold_config, encoding="utf-8")
    for name, _, _, _, _, mode in ROUNDS:
        if mode != "cold":
            config = source.replace(generation, f'{generation}\n            cache_salt="{uuid4().hex}",', 1)
            (configs / f"vllm_api_stream_chat_kimi31_{name}.py").write_text(config, encoding="utf-8")


def read_counters(host):
    counters = dict.fromkeys(COUNTERS)
    with urlopen(f"http://{host}:{SERVICE_PORT}/metrics", timeout=METRICS_TIMEOUT_SECONDS) as response:
        for line in response.read().decode().splitlines():
            match = COUNTER_LINE.match(line)
            if match and match[1] in counters:
                name, value = match.groups()
                counters[name] = (counters[name] or 0) + float(value)
    return counters


def cache_delta(previous, current):
    deltas = {}
    for counter, end in current.items():
        start = previous[counter]
        deltas[counter] = end - start if end is not None and start is not None and end >= start else None
    for family in CACHE_FAMILIES:
        hits = deltas[f"{family}_hits_total"]
        queries = deltas[f"{family}_queries_total"]
        deltas[f"{family}_hit_rate"] = hits / queries if hits is not None and queries else None
    return deltas


def snapshot(name, phase):
    nodes = {role: read_counters(host) for role, host in zip(("P", "D"), get_cluster_ips(2), strict=True)}
    current = {"time": monotonic(), "nodes": nodes}
    checkpoint = WORK_ROOT / f"{name}_before.json"
    if phase == "before":
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(json.dumps(current), encoding="utf-8")
        return

    before = json.loads(checkpoint.read_text(encoding="utf-8"))
    report = {
        "counter_window": "formal_aisbench_task_including_its_internal_warmup",
        "wall_seconds": round(current["time"] - before["time"], 3),
    }
    report.update({role: cache_delta(before["nodes"][role], counters) for role, counters in nodes.items()})
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare")
    snapshots = actions.add_parser("snapshot")
    snapshots.add_argument("name", choices=[name for name, *_ in ROUNDS])
    snapshots.add_argument("phase", choices=("before", "after"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_datasets()
        prepare_request_configs()
    else:
        snapshot(args.name, args.phase)


if __name__ == "__main__":
    main()

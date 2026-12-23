# SPDX-License-Identifier: Apache-2.0
"""Recover the DeepSeek V4 Flash 1M performance fixture on offline A5 runners."""

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

_DATASET = "vllm-ascend/GSM8K_prefix100_in1047400_DeepSeek-V4-Flash-0731"
# ModelScope revision 90f27f3a3ba8e576415f7001c5d92d80b2779e2e, test.jsonl.
_TEST_SHA256 = "c3c4bc31b8d87061e890d16354ca5c2c439d19326a2a565e6cb41abd4db6ea49"
_CORPUS_CHARS = 316_390
_QUESTION_CHARS = 4_262_054
_ROWS = 50


def _restore_snapshot(source: Path, destination: Path) -> None:
    # Both snapshots start with the same GSM8K corpus. The 1M snapshot repeats
    # it to a fixed character boundary, with the same question in every row.
    with (source / "test.jsonl").open("rb") as data:
        corpus = json.loads(data.readline())["question"][:_CORPUS_CHARS]
    repeats, tail = divmod(_QUESTION_CHARS, _CORPUS_CHARS)
    question = corpus * repeats + corpus[:tail]
    row = (json.dumps({"question": question, "answer": ""}, ensure_ascii=False) + "\n").encode()

    digest = hashlib.sha256()
    for _ in range(_ROWS):
        digest.update(row)
    if digest.hexdigest() != _TEST_SHA256:
        raise ValueError(f"Cannot reproduce {_DATASET} from {source}: test.jsonl SHA-256 mismatch")

    destination.mkdir()
    with (destination / "test.jsonl").open("wb") as output:
        output.writelines([row] * _ROWS)
    (destination / "train.jsonl").touch()


def prepare_deepseek_1m(benchmarks: dict[str, Any], destination: Path, resolve: Callable[..., str]) -> dict[str, Any]:
    """Prefer the installed snapshot and keep any reconstruction private to this test."""
    perf = benchmarks.get("perf") or {}
    if perf.get("dataset_path") != _DATASET or perf.get("dataset_path_local"):
        return benchmarks

    try:
        path = Path(resolve(_DATASET, repo_type="dataset"))
    except ValueError as error:
        if "Cannot find the requested files in the cached path" not in str(error):
            raise
        source = Path(resolve(benchmarks["perf_128"]["dataset_path"], repo_type="dataset"))
        _restore_snapshot(source, destination)
        logging.info("Verified offline copy of %s from %s", _DATASET, source)
        path = destination
    return {**benchmarks, "perf": {**perf, "dataset_path_local": str(path)}}

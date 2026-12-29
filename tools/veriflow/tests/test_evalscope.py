"""Unit tests for :mod:`veriflow.runners.evalscope` — parsing + command.

Covers the stdout result-table parser (the fallback when no report JSON
exists), the report-JSON v2 parser (legacy + snake_case metric names,
per-subset scores, the primary-metric score, flattened perf metrics), the
perf-metric flattener, report-file discovery, and ``build_command``
(model/served-name resolution, sanitized ``--model-id``, the two-level
``evalscope_args`` merge chain — dataset block < case block — with
dict/string JSON flags, ``--limit`` suppression, managed-flag drops, and
underscores→dashes passthrough).
"""
from __future__ import annotations

import json
import os

from veriflow.config import DatasetConfig, ModelConfig, NodeConfig, SpecMethod
from veriflow.runners.evalscope import (EvalScopeRunner, _flatten_perf,
                                        _is_separator, _split_row,
                                        find_report_files,
                                        parse_evalscope_report,
                                        parse_evalscope_table)

LOCAL = NodeConfig(name="local")
BASE_SPEC = SpecMethod(name="baseline", method="none")
MODEL = ModelConfig(name="m", path="/models/m", served_model_name="smn")


def flag_value(cmd: list[str], flag: str):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


# --------------------------------------------------------------------------- #
# table parsing (legacy fallback)
# --------------------------------------------------------------------------- #
SAMPLE_TABLE = """\
Some preamble text.
| Model | Dataset | Metric | Subset | Num | Score | Cat.0 |
|-------|---------|--------|--------|-----|-------|-------|
| Qwen3 | gsm8k | AverageAccuracy | main | 10 | 0.8 | default |
+------+--------+-----------------+------+-----+-------+
| Qwen3 | gsm8k | AverageAccuracy | math | 4 | 0.7 | default |
| Qwen3 | gsm8k | NotAScore | main | 10 | n/a | default |
| Qwen3 | ceval | AverageAccuracy | main | 52 | 0.6 | default |
not a table line anymore
| Model | Dataset | Metric | Subset | Num | Score |
| late | row | Metric | main | 1 | 0.9 |
"""


def test_is_separator():
    assert _is_separator("+----+")
    assert _is_separator("| ---- |")
    assert _is_separator("+====+")
    assert not _is_separator("| a | b |")
    assert not _is_separator("")


def test_split_row():
    assert _split_row("| a | b c |") == ["a", "b c"]


def test_parse_evalscope_table():
    out = parse_evalscope_table(SAMPLE_TABLE)
    # the base <metric> key holds the LAST row seen for it (the math subset
    # row below overwrites the main row's 0.8)...
    assert out["gsm8k"]["AverageAccuracy"] == 0.7
    # ...while each subset keeps its own dotted key
    assert out["gsm8k"]["AverageAccuracy.math"] == 0.7
    assert out["ceval"]["AverageAccuracy"] == 0.6
    # non-numeric scores skipped
    assert "NotAScore" not in out["gsm8k"]
    # the table ends at the first non-table line: the late header is ignored
    assert "late" not in out


def test_parse_evalscope_table_first_row_only():
    text = ("| Model | Dataset | Metric | Subset | Num | Score |\n"
            "|---|---|---|---|---|---|\n"
            "| m | gsm8k | AverageAccuracy | main | 10 | 0.8 |\n")
    out = parse_evalscope_table(text)
    assert out["gsm8k"]["AverageAccuracy"] == 0.8
    assert "AverageAccuracy.main" not in out["gsm8k"]   # 'main' is implied


def test_parse_evalscope_table_no_header():
    assert parse_evalscope_table("no table at all\nhere") == {}
    assert parse_evalscope_table("") == {}


def test_parse_evalscope_table_missing_columns():
    # a table without Dataset/Metric/Score columns is not a result table
    text = "| A | B |\n|---|---|\n| 1 | 2 |"
    assert parse_evalscope_table(text) == {}


# --------------------------------------------------------------------------- #
# perf flattening + report JSON (schema v2) parsing
# --------------------------------------------------------------------------- #
def test_flatten_perf():
    # NOTE: the 'summary' wrapper is unwrapped by parse_evalscope_report
    # BEFORE flattening — _flatten_perf sees the summary's contents.
    perf = {"n_samples": 10,
            "latency": {"mean": 1.2, "25%": 1.0, "99%": 2.0},
            "ttft": None}
    assert _flatten_perf(perf) == {"n_samples": 10, "latency_mean": 1.2,
                                   "latency_p25": 1.0, "latency_p99": 2.0}


def test_flatten_perf_arbitrary_nesting():
    assert _flatten_perf({"first_token": {"mean": 0.5}}) == \
        {"first_token_mean": 0.5}


def _report():
    return {
        "num": 100,
        "primary_metric_identity": {"name": "average_accuracy",
                                    "aggregation": "mean", "dimensions": {}},
        "metrics": [
            {"identity": {"name": "average_accuracy", "aggregation": "mean",
                          "dimensions": {}},
             "legacy_name": "AverageAccuracy", "score": 0.75, "num": 100,
             "categories": [{"subsets": [{"name": "main", "score": 0.75},
                                         {"name": "math", "score": 0.6}]}]},
            {"identity": {"name": "pass_rate", "aggregation": "mean",
                          "dimensions": {}},
             "score": 0.5, "num": 100, "categories": []},
        ],
        "perf_metrics": {"summary": {"latency": {"mean": 1.5},
                                     "n_samples": 100}},
    }


def test_parse_evalscope_report():
    entry = parse_evalscope_report(_report())
    # legacy + snake_case spellings both address the metric
    assert entry["AverageAccuracy"] == 0.75
    assert entry["average_accuracy"] == 0.75
    assert entry["average_accuracy_num"] == 100
    # per-subset scores
    assert entry["AverageAccuracy.main"] == 0.75
    assert entry["AverageAccuracy.math"] == 0.6
    # the PRIMARY metric supplies <task>.score, not the first one
    assert entry["score"] == 0.75
    assert entry["num"] == 100
    assert entry["pass_rate"] == 0.5
    # flattened perf metrics
    assert entry["latency_mean"] == 1.5
    assert entry["n_samples"] == 100


def test_parse_evalscope_report_empty():
    entry = parse_evalscope_report({"num": 0, "metrics": []})
    assert entry["score"] is None
    assert entry["num"] == 0


def test_parse_evalscope_report_no_primary_falls_back_to_first():
    report = _report()
    report["primary_metric_identity"] = None
    # primary absent -> the first metric (AverageAccuracy) supplies score
    assert parse_evalscope_report(report)["score"] == 0.75


def test_find_report_files(tmp_path):
    work = tmp_path / "work"
    (work / "reports" / "smn" / "gsm8k.json").parent.mkdir(parents=True)
    (work / "reports" / "smn" / "gsm8k.json").write_text("{}")
    (work / "reports" / "ceval.json").write_text("{}")
    (work / "other.txt").write_text("ignored")
    files = find_report_files(str(work))
    assert [os.path.basename(f) for f in files] == ["ceval.json", "gsm8k.json"]


# --------------------------------------------------------------------------- #
# build_command
# --------------------------------------------------------------------------- #
def _runner():
    return EvalScopeRunner(LOCAL, "http://127.0.0.1:8000", 8000)


def _cmd(ds, case_kw=None, model=MODEL):
    from veriflow.config import TestCase
    case = TestCase(name="c", model="m", test_tool="evalscope",
                    **(case_kw or {}))
    return _runner().build_command(case, model, ds, BASE_SPEC,
                                   output_dir="/tmp/esc",
                                   download=False)


def test_build_command_shape():
    """A task with no local store, no repo id and no registry default:
    evalscope falls back to its own remote dataset (no dataset_id)."""
    ds = DatasetConfig(name="vf_unlikely_task_xyz")
    cmd = _cmd(ds)
    assert cmd[:6] == ["evalscope", "eval", "--model", "smn",
                       "--model-id", "smn"]
    assert flag_value(cmd, "--api-url") == "http://127.0.0.1:8000/v1"
    assert flag_value(cmd, "--api-key") == "EMPTY"
    assert flag_value(cmd, "--eval-type") == "openai_api"
    assert flag_value(cmd, "--datasets") == "vf_unlikely_task_xyz"
    assert flag_value(cmd, "--work-dir") == "/tmp/esc"
    assert "--no-timestamp" in cmd
    args = json.loads(flag_value(cmd, "--dataset-args"))
    assert list(args) == ["vf_unlikely_task_xyz"]


def test_build_command_task_resolution():
    # dataset_name wins, then the dataset key itself
    ds = DatasetConfig(name="key", dataset_name="gsm8k")
    assert flag_value(_cmd(ds), "--datasets") == "gsm8k"
    ds3 = DatasetConfig(name="named_after_task")
    assert flag_value(_cmd(ds3), "--datasets") == "named_after_task"


def test_build_command_model_id_sanitized():
    m = ModelConfig(name="m", path="/models/Qwen/Qwen3-0.6B")
    cmd = _cmd(DatasetConfig(name="t"), model=m)
    # a model *path* must not leak slashes into the report directory name
    # (it must stay inside the work dir)
    mid = flag_value(cmd, "--model-id")
    assert "/" not in mid
    assert mid == "_models_Qwen_Qwen3-0.6B"


def test_build_command_two_level_settings():
    ds = DatasetConfig(name="t",
                       evalscope_args={"eval_batch_size": 5,
                                       "generation_config": {"max_tokens": 100}})
    # the case's `evalscope_args:` block overrides the dataset level,
    # deep-merged per key
    cmd = _cmd(ds, case_kw={"evalscope_args": {
        "eval_batch_size": 9,
        "generation_config": {"retries": 3}}})
    assert flag_value(cmd, "--eval-batch-size") == "9"
    gen = json.loads(flag_value(cmd, "--generation-config"))
    assert gen == {"max_tokens": 100, "retries": 3}   # deep-merged per key


def test_build_command_case_block_overrides_dataset_flat_key():
    ds = DatasetConfig(name="t", evalscope_args={"limit": 4})
    cmd = _cmd(ds, case_kw={"evalscope_args": {"limit": 2}})
    assert cmd.count("--limit") == 1
    assert flag_value(cmd, "--limit") == "2"


def test_build_command_limit_sources():
    ds = DatasetConfig(name="t")
    assert flag_value(_cmd(ds, case_kw={"limit": 8}), "--limit") == "8"
    ds2 = DatasetConfig(name="t", limit=20)
    assert flag_value(_cmd(ds2), "--limit") == "20"
    assert "--limit" not in _cmd(DatasetConfig(name="t"))


def test_build_command_limit_suppressed_when_block_carries_one(caplog):
    """A `limit` inside an evalscope_args block is emitted by the generic
    tail — the case/dataset limit FIELDS are suppressed with a warning so the
    flag never appears twice (a double --limit silently evaluates only the
    last one)."""
    import logging
    with caplog.at_level(logging.WARNING, logger="veriflow.runners.evalscope"):
        # case field vs dataset-level block key
        cmd = _cmd(DatasetConfig(name="t",
                                 evalscope_args={"limit": 100}),
                   case_kw={"limit": 8})
        assert cmd.count("--limit") == 1
        assert flag_value(cmd, "--limit") == "100"
        # dataset field vs case-level block key
        cmd2 = _cmd(DatasetConfig(name="t", limit=20),
                    case_kw={"evalscope_args": {"limit": 2}})
        assert cmd2.count("--limit") == 1
        assert flag_value(cmd2, "--limit") == "2"
        # no case/dataset limit -> single emission, no warning
        cmd3 = _cmd(DatasetConfig(name="t", evalscope_args={"limit": 7}))
        assert cmd3.count("--limit") == 1
    assert sum("limit field" in r.getMessage() for r in caplog.records) == 2


def test_build_command_case_block_passthrough():
    case_kw = {"evalscope_args": {"judge-strategy": "normal",
                                  "few_shot_num": 2,
                                  "stream": True, "skip": False}}
    cmd = _cmd(DatasetConfig(name="t"), case_kw=case_kw)
    assert flag_value(cmd, "--judge-strategy") == "normal"
    assert flag_value(cmd, "--few-shot-num") == "2"     # _ -> -
    assert "--stream" in cmd                            # True -> bare
    assert "--skip" not in cmd                          # False -> skipped


def test_build_command_block_flags_via_generic_tail():
    """Plain block keys (eval_batch_size, judge_strategy, ...) reach the
    command through the generic tail loop (underscores -> dashes)."""
    ds = DatasetConfig(name="t", evalscope_args={
        "eval_batch_size": 6, "judge_strategy": "normal"})
    cmd = _cmd(ds)
    assert flag_value(cmd, "--eval-batch-size") == "6"
    assert flag_value(cmd, "--judge-strategy") == "normal"


def test_build_command_dataset_args_wrapping_and_injection(tmp_path):
    """A dict `dataset_args` is the INNER payload: veriflow wraps the task
    key and injects the resolved dataset_id (raw store stays authoritative)."""
    store = tmp_path / "race"
    store.mkdir()
    ds = DatasetConfig(name="race", dataset_name="race",
                       modelscope_dataset_id=str(store),
                       evalscope_args={"dataset_args": {"subset_list": ["high"]}})
    cmd = _cmd(ds)
    args = json.loads(flag_value(cmd, "--dataset-args"))
    assert args == {"race": {"subset_list": ["high"],
                             "dataset_id": str(store)}}


def test_build_command_dataset_args_payload_dataset_id_overwritten(tmp_path,
                                                                  caplog):
    """A dataset_id written inside the payload is overwritten by the
    resolved one (with a warning) — the data source belongs to the dataset
    level, not the payload."""
    import logging
    store = tmp_path / "t"
    store.mkdir()
    with caplog.at_level(logging.WARNING, logger="veriflow.runners.evalscope"):
        ds = DatasetConfig(name="t",
                           modelscope_dataset_id=str(store),
                           evalscope_args={"dataset_args":
                                           {"dataset_id": "rogue/source"}})
        cmd = _cmd(ds)
    args = json.loads(flag_value(cmd, "--dataset-args"))
    assert args["t"]["dataset_id"] == str(store)
    assert any("overwritten with the resolved" in r.getMessage()
               for r in caplog.records)


def test_build_command_dataset_args_string_verbatim():
    """A string `dataset_args` is passed to --dataset-args VERBATIM — no
    task wrapping, no dataset_id injection (the escape hatch)."""
    ds = DatasetConfig(name="t", evalscope_args={
        "dataset_args": '{"t": {"subset_list": ["high"], '
                        '"dataset_id": "my/own/source"}}'})
    cmd = _cmd(ds)
    assert flag_value(cmd, "--dataset-args") == \
        '{"t": {"subset_list": ["high"], "dataset_id": "my/own/source"}}'


def test_build_command_generation_config_string_verbatim():
    ds = DatasetConfig(name="t", evalscope_args={
        "generation_config": '{"max_tokens": 100}'})
    cmd = _cmd(ds)
    assert flag_value(cmd, "--generation-config") == '{"max_tokens": 100}'


def test_build_command_managed_flags_never_emitted():
    """Veriflow-managed flags (model/api-url/...) are dropped at load time,
    so they can never fight the runner's own head flags."""
    ds = DatasetConfig(name="t", evalscope_args={
        "model": "rogue", "api_url": "http://elsewhere", "limit": 3})
    cmd = _cmd(ds)
    assert cmd[cmd.index("--model") + 1] == "smn"
    assert flag_value(cmd, "--api-url") == "http://127.0.0.1:8000/v1"
    assert flag_value(cmd, "--limit") == "3"


def test_build_command_local_dataset_dir_override():
    ds = DatasetConfig(name="t", evalscope_args={"dataset_dir": "/custom/cache"})
    cmd = _cmd(ds)
    assert flag_value(cmd, "--dataset-dir") == "/custom/cache"
    # default: the out-of-repo veriflow cache
    cmd2 = _cmd(DatasetConfig(name="t"))
    assert flag_value(cmd2, "--dataset-dir").endswith("evalscope")


def test_build_command_preview_has_no_side_effects():
    from veriflow.config import TestCase
    case = TestCase(name="c", model="m", test_tool="evalscope")
    cmd = _runner().build_command_preview(case, MODEL,
                                          DatasetConfig(name="t"), BASE_SPEC)
    assert cmd[0] == "evalscope"

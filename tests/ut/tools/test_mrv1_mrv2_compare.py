"""Offline archive comparisons and a loopback test of the concurrent GLM workload."""

import http.client
import json
import subprocess
import sys
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
from pathlib import Path
from threading import Barrier, Thread
from unittest.mock import Mock

import pytest

from tools import mrv1_mrv2_compare as tool

PROMPT_SET = Path(tool.__file__).with_name("mrv1_mrv2_prompts.jsonl")
PROMPT = {"id": "p1", "prompt": "hello"}
ENV_VAR = tool.BACKEND_ENV_VAR
RATE_FLAGS = ("--min-exact-match-rate", "--max-single-sided-missing-ratio", "--min-logprob-coverage")
MISSING = object()


def pair(count=16, **fields):
    record = {
        "id": "p1",
        "prompt_sha1": tool.prompt_sha1("hello"),
        "tokens": [""] * count,
        "token_ids": [94] * count,
        "logprobs": [-0.1] * count,
        "finish_reason": "length",
        "parsed_ok": True,
        "temperature": 0.0,
        **fields,
    }
    return {**record, "backend": "mrv1"}, {**record, "backend": "mrv2"}


def compare(path, left, right, *options, suffix=".json"):
    a, b, out = path / "a.jsonl", path / "b.jsonl", path / f"report{suffix}"
    tool.write_jsonl(a, left if isinstance(left, list) else [left])
    tool.write_jsonl(b, right if isinstance(right, list) else [right])
    out.unlink(missing_ok=True)
    code = tool.main(["compare", "--a", str(a), "--b", str(b), "--out", str(out), *options])
    if not out.exists():
        return code, None
    text = out.read_text(encoding="utf-8")
    return code, json.loads(text) if suffix == ".json" else text


@pytest.mark.parametrize("labels", [("baseline", "candidate"), ("mrv1", "mrv2")])
def test_matching_archives_and_report_labels(tmp_path, labels):
    a, b = pair()
    a["backend"], b["backend"] = labels
    b["tokens"] = ["\ufffd"] * 16  # Decoded display strings can differ for identical IDs.
    code, data = compare(tmp_path, a, b)
    assert code == 0 and data["passed"] and data["verdict"] == "PASS"
    assert (data["backend_a"], data["backend_b"]) == labels
    assert data["policy"] == {"max_logprob_delta": 0.05, "greedy_require_exact": True}
    (row,) = data["records"]
    assert row["id"] == "p1" and row["exact_tokens"] and row["comparable_positions"] == 16
    metrics = data["metrics"]
    assert metrics["records_compared"] == metrics["records_passed"] == 1
    assert metrics["exact_token_match_rate"] == metrics["mean_token_match_rate"] == metrics["exact_match_rate"] == 1
    assert metrics["max_logprob_delta"] == metrics["mean_logprob_delta"] == metrics["single_sided_missing_ratio"] == 0
    assert metrics["parsed_ok_rate"] == metrics["logprob_coverage"] == 1
    assert metrics["thresholds"] == data["thresholds"]
    assert data["thresholds"] == {
        "min_exact_match_rate": 0.9,
        "min_comparable_positions": 16,
        "min_logprob_coverage": 0.9,
        "max_single_sided_missing_ratio": 0,
    }
    code, md = compare(tmp_path, a, b, suffix=".md")
    assert code == 0 and "## Verdict: PASS" in md
    assert f"{labels[0].upper()} vs {labels[1].upper()}" in md
    if labels[0] == "baseline":
        assert "MRV1" not in md and "MRV2" not in md


@pytest.mark.parametrize(
    "payload,expected",
    [(None, "cannot read"), ("bad", "invalid JSON"), ("[]", "expected a JSON object"), ("", "no records found")],
)
def test_unreadable_archive(tmp_path, capsys, payload, expected):
    path, out = tmp_path / "a.jsonl", tmp_path / "report.md"
    if payload is not None:
        path.write_text(payload)
    assert tool.main(["compare", "--a", str(path), "--b", str(path), "--out", str(out)]) == 2
    assert expected in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize("field", ["id", "tokens", "logprobs"])
def test_missing_record_field(tmp_path, capsys, field):
    a, b = pair()
    del a[field]
    assert compare(tmp_path, a, b) == (2, None)
    assert field in capsys.readouterr().err


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "0"])
def test_non_numeric_or_non_finite_logprobs(tmp_path, bad):
    assert compare(tmp_path, *pair(1, logprobs=[bad])) == (2, None)


@pytest.mark.parametrize(
    "flag,value,reason",
    [
        ("--max-logprob-delta", "-0.1", "negative"),
        ("--max-logprob-delta", "nan", "finite"),
        ("--min-comparable-positions", "-1", "negative"),
        *((flag, value, "[0, 1]") for flag, value in product(RATE_FLAGS, ["-0.1", "1.5"])),
    ],
)
def test_invalid_policy_writes_no_report(tmp_path, capsys, flag, value, reason):
    assert compare(tmp_path, *pair(), flag, value) == (2, None)
    assert reason in capsys.readouterr().err


def test_archive_consistency(tmp_path):
    a, b = pair()
    x, y = pair(id="p2")
    x["backend"], y["backend"] = "baseline", "candidate"
    assert compare(tmp_path, a, b, suffix=".txt") == (2, None)
    assert compare(tmp_path, [a, a], b) == (2, None)
    code, data = compare(tmp_path, [a, x], [b, y])
    assert code == 1 and "mixed comparison legs" in data["failures"][0]
    code, data = compare(tmp_path, [a, {**a, "id": "missing"}], b)
    assert code == 1 and data["metrics"]["missing_ids"] == ["missing"]
    assert "id(s) collected for MRV1 but missing from MRV2" in data["failures"][0]


@pytest.mark.parametrize(
    "field,left,right,reason",
    [
        ("parsed_ok", True, False, "parsed_ok is false"),
        ("prompt_sha1", "a", "b", "prompt_sha1 differs"),
        ("model", "glm-5.1", "different", "model"),
        ("model", "glm-5.1", MISSING, "model"),
        ("model", "glm-5.1", "glm-5.1", "incomplete sampling_params"),
        ("sampling_params", MISSING, {"temperature": 0}, "sampling_params differ"),
        ("sampling_params", {"temperature": 0.7}, {}, "temperature disagrees"),
        ("prompt_token_ids", [1, 2], [5, 2], "prompt_token_ids differ"),
        ("prompt_token_ids", [1, 2], [True, 2], "prompt_token_ids differ"),
        ("prompt_token_ids", [1, 2], MISSING, "prompt_token_ids differ"),
        ("backend", "mrv2", "mrv2", "expected backend"),
        ("backend", "candidate", "baseline", "expected backend"),
        ("backend", "baseline", "baseline", "expected backend"),
        ("backend", "mrv1", "candidate", "expected backend"),
        ("backend", "baseline", "mrv2", "expected backend"),
        ("finish_reason", "stop", "length", "finish_reason"),
        ("finish_reason", "length", None, "finish_reason"),
        ("finish_reason", None, None, "finish_reason"),
        ("finish_reason", "abort", "abort", "finish_reason"),
        ("finish_reason", "error", "error", "finish_reason"),
    ],
)
def test_mismatched_metadata(tmp_path, field, left, right, reason):
    a, b = pair()
    for row, value in ((a, left), (b, right)):
        if value is not MISSING:
            row[field] = value
    code, data = compare(tmp_path, a, b)
    assert code == 1 and reason in data["failures"][0]


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("temperature", [None, 0.7])
def test_temperature_is_required_and_must_match(exact, temperature):
    a, b = pair()
    if temperature is None:
        del b["temperature"]
    else:
        b["temperature"] = temperature
    diff = tool.compare_record(a, b, greedy_require_exact=exact)
    reason = "has no numeric 'temperature'" if temperature is None else "temperature differs"
    assert diff.verdict == "FAIL" and reason in diff.verdict_reason


@pytest.mark.parametrize(
    "ids", [None, [True] * 16, [-1] * 16, ["94"] * 16, [94] * 15, [94] * 17, "missing", "both missing"]
)
def test_token_ids_required_including_legacy_archives(tmp_path, ids):
    a, b = pair()
    if isinstance(ids, str):
        del a["token_ids"]
        if ids == "both missing":
            del b["token_ids"]
    else:
        a["token_ids"] = ids
    code, data = compare(tmp_path, a, b)
    assert code == 1 and "collect it again with token ID support" in data["failures"][0]
    row = data["records"][0]
    assert not row["exact_tokens"] and row["position_matches"] == row["comparable_positions"] == 0


def test_greedy_byte_fallback_and_markdown_escaping(tmp_path):
    # IDs 94 and 95 may both decode to the empty string.
    a, b = pair(17)
    b["token_ids"] = [94] * 16 + [95]
    code, data = compare(tmp_path, a, b)
    row = data["records"][0]
    assert code == 1 and not row["exact_tokens"] and row["divergence_at"] == 16
    assert row["position_matches"] == row["comparable_positions"] == 16
    assert row["fragment_a"].endswith("token_id:94 | token_id:94 | token_id:94")
    assert row["fragment_b"].endswith("token_id:95") and "\\|" not in row["verdict_reason"]
    code, md = compare(tmp_path, a, b, suffix=".md")
    assert code == 1 and "greedy generation diverged at token 16" in md
    for title, borders in [("Token divergences", 5), ("Failed records", 3)]:
        section = md.split(f"## {title}")[1].split("\n##")[0]
        line = next(line for line in section.splitlines() if "p1" in line)
        assert line.replace("\\|", "").count("|") == borders and "p1: greedy" not in line
    assert compare(tmp_path, a, b, "--no-greedy-require-exact")[0] == 0


@pytest.mark.parametrize("temperature,reason", [(0, "diverged at token 2"), (0.7, "66.67% is below")])
def test_length_mismatch(temperature, reason):
    a, _ = pair(3, temperature=temperature)
    _, b = pair(2, temperature=temperature)
    diff = tool.compare_record(a, b)
    assert diff.verdict == "FAIL" and reason in diff.verdict_reason


def test_length_cap_must_match_even_when_sampled_prefix_meets_threshold(tmp_path):
    params = {"max_tokens": 24, "temperature": 0.7, "ignore_eos": True}
    a, _ = pair(20, sampling_params=params, temperature=0.7)
    _, b = pair(18, sampling_params=params, temperature=0.7)
    code, data = compare(tmp_path, a, b)
    assert code == 1 and "length" in data["records"][0]["verdict_reason"]
    assert data["metrics"]["incomparable_positions"] == 2
    assert data["records"][0]["incomparable"][-1] == {"position": 19, "a": "token_id:94", "b": None}


@pytest.mark.parametrize("prefix,verdict", [(0, "INCONCLUSIVE"), (15, "INCONCLUSIVE"), (16, "PASS"), (19, "PASS")])
def test_only_shared_prefix_counts_for_sampled_logprobs(tmp_path, prefix, verdict):
    a, b = pair(20, temperature=0.7)
    b["token_ids"] = [94] * prefix + [95] + [94] * (19 - prefix)
    b["logprobs"] = [-0.1] * prefix + [None] * (19 - prefix) + [-9]
    code, data = compare(tmp_path, a, b)
    assert data["verdict"] == verdict and code == (0 if verdict == "PASS" else 2)
    row, m = data["records"][0], data["metrics"]
    assert m["exact_match_rate"] == row["exact_rate"] == 19 / 20
    assert m["comparable_positions_total"] == prefix and m["incomparable_positions"] == 20 - prefix
    assert m["logprob_coverage"] == (1 if prefix else None)
    assert m["single_sided_missing_ratio"] == m["max_logprob_delta"] == (0 if prefix else None)
    assert row["incomparable"][0] == {"position": prefix, "a": "token_id:94", "b": "token_id:95"}
    assert [p["position"] for p in row["incomparable"]] == list(range(prefix, 20))


@pytest.mark.parametrize("temperature", [0, 0.7])
def test_logprob_delta_applies_before_divergence(tmp_path, temperature):
    a, b = pair(temperature=temperature)
    b["logprobs"] = [-0.1, -0.4] + [-0.1] * 14
    code, md = compare(tmp_path, a, b, suffix=".md")
    assert code == 1 and "logprob delta 0.300000 at position 1 exceeds" in md
    assert compare(tmp_path, a, b, "--max-logprob-delta", "0.5")[0] == 0


@pytest.mark.parametrize("matched,code", [(0, 1), (16, 1), (18, 0)])
def test_sampled_exact_rate_boundary(tmp_path, matched, code):
    a, b = pair(20, temperature=0.7)
    b["token_ids"] = [94] * matched + [95] * (20 - matched)
    result, data = compare(tmp_path, a, b)
    assert result == code and data["metrics"]["exact_match_rate"] == matched / 20
    if code:
        assert "non-greedy exact token match rate" in data["records"][0]["verdict_reason"]


@pytest.mark.parametrize(
    "count,missing,asymmetric,code,reason",
    [
        (0, 0, 0, 2, "both runs produced no tokens"),
        (15, 0, 0, 2, "only 15 comparable"),
        (16, 0, 0, 0, ""),
        (16, 16, 0, 2, "logprob coverage 0/16"),
        (16, 0, 16, 1, "single-sided missing logprobs 16/16"),
        (1000, 0, 1, 1, "single-sided missing logprobs 1/1000"),
        (18, 2, 0, 2, "logprob coverage 16/18"),
        (20, 2, 0, 0, ""),
        (100, 1, 0, 0, ""),
    ],
)
def test_logprob_evidence_boundaries(tmp_path, count, missing, asymmetric, code, reason):
    a, b = pair(count)
    a["logprobs"] = [None] * missing + [-0.1] * (count - missing)
    b["logprobs"] = [None] * (missing + asymmetric) + [-0.1] * (count - missing - asymmetric)
    result, data = compare(tmp_path, a, b)
    assert result == code
    row = data["records"][0]
    assert reason in row["verdict_reason"] if code else row["verdict_reason"] == ""
    assert row["missing_both_logprobs"] == missing and row["missing_one_side_logprobs"] == asymmetric
    assert row["logprob_coverage"] == ((count - missing - asymmetric) / count if count else None)


def test_custom_thresholds_on_partial_evidence(tmp_path):
    a, b = pair(10, temperature=0.7)
    b["token_ids"] = [94] * 5 + [95] * 5
    a["logprobs"] = [None, None] + [-0.1] * 8
    b["logprobs"] = [None] + [-0.1] * 9
    options = "--min-exact-match-rate 0.5 --min-comparable-positions 5 --min-logprob-coverage 0.6"
    code, md = compare(tmp_path, a, b, *options.split(), "--max-single-sided-missing-ratio", "0.2", suffix=".md")
    assert code == 0
    assert "| min exact match rate (non-greedy) | 50.00% |" in md and "| min comparable positions | 5 |" in md
    assert "| min logprob coverage | 60.00% |" in md and "| max single-sided missing ratio | 20.00% |" in md


@pytest.mark.parametrize("failed", [False, True])
def test_verdict_order_and_reporting(tmp_path, capsys, failed):
    a, b = pair()
    x, y = pair(id="short", logprobs=[None] * 16)
    if failed:
        b["parsed_ok"] = False
    code, data = compare(tmp_path, [a, x], [y, b])
    m = data["metrics"]
    assert code == (1 if failed else 2)
    assert m["records_inconclusive"] == 1 and m["inconclusive_records"] == ["short"]
    assert m["records_passed"] == int(not failed) and m["records_failed"] == int(failed)
    assert capsys.readouterr().out.splitlines()[-1] == ("verdict: FAIL" if failed else "verdict: INCONCLUSIVE")


def response(count=16, prompt_count=2):
    ids = list(range(count))
    choice = {
        "index": 0,
        "finish_reason": "length",
        "text": "",
        "token_ids": ids,
        "logprobs": {"tokens": [f"token_id:{i}" for i in ids], "token_logprobs": [-0.1] * count},
    }
    return {"choices": [choice], "usage": {"completion_tokens": count, "prompt_tokens": prompt_count}}


def collect(monkeypatch, reply, request=PROMPT, backend="baseline", mixed=False):
    monkeypatch.setattr(tool, "post_completion", lambda *_: reply)
    payload = tool.build_completion_payload(request, "glm-5.1", glm_mixed=mixed)
    return tool.collect_one(request, payload, backend, "unused", 1, glm_mixed=mixed)


def test_collector_records_model_and_rejects_wrong_response(monkeypatch):
    reply = response()
    reply["model"] = "glm-5.1"
    row = collect(monkeypatch, reply)
    assert row["parsed_ok"] and row["model"] == "glm-5.1"
    reply["model"] = "different"
    row = collect(monkeypatch, reply)
    assert not row["parsed_ok"] and "model" in row["error"]


def collect_cli(path, backend, *options, prompts=None):
    requests, out = path / "requests.jsonl", path / "out.jsonl"
    tool.write_jsonl(requests, prompts if prompts is not None else [PROMPT])
    args = ["collect", "--backend", backend, "--model", "glm-5.1", "--requests", str(requests), "--out", str(out)]
    return tool.main([*args, *options]), tool.load_jsonl(out) if out.exists() else None


def test_builtin_prompt_matrix_runs_with_stdlib_only():
    # -I -S isolates the direct script entry point from installed third-party dependencies.
    command = [sys.executable, "-I", "-S", tool.__file__, "collect", "--dry-run"]
    args = ["--backend", "baseline", "--model", "glm", "--requests", str(PROMPT_SET)]
    output = subprocess.check_output(command + args, text=True)
    rows = [json.loads(line) for line in output.splitlines()]
    requests = tool.load_requests(PROMPT_SET)
    assert len(rows) == len({r["id"] for r in requests}) == 12
    assert {tuple(r["id"].split("-")[:2]) for r in rows} == set(
        product(["short", "medium", "long"], ["zh", "en", "code"])
    )
    assert {r["id"].split("-")[2] for r in rows} == {"greedy", "sampled"}
    for row, request in zip(rows, requests, strict=True):
        length, _, mode = row["id"].split("-")
        p = row["payload"]
        assert p["prompt"] == request["prompt"] and p["max_tokens"] == request["max_tokens"] > 0
        assert p["logprobs"] == 5 and p["return_token_ids"] and p["return_tokens_as_token_ids"]
        if length == "long":
            assert len(p["prompt"]) >= 2000
        if mode == "greedy":
            assert p["temperature"] == 0
        else:
            assert (p["temperature"], p["top_p"], p["seed"]) == (0.7, 0.95, 1234)


def test_dry_run_defaults_and_no_io(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(ENV_VAR, raising=False)
    prompts = [PROMPT, {**PROMPT, "id": "p2", "temperature": None, "max_tokens": None}]
    prompts.append({**PROMPT, "id": "p3", "temperature": 0, "top_p": 1, "seed": 12})
    assert collect_cli(tmp_path, "mrv1", "--dry-run", prompts=prompts) == (0, None)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["id"] for r in rows] == ["p1", "p2", "p3"]
    p = rows[-1]["payload"]
    assert type(p["temperature"]) is type(p["top_p"]) is float and type(p["seed"]) is int
    for row in rows[:2]:
        p = row["payload"]
        assert p["temperature"] == 0 and p["max_tokens"] == 128 and "seed" not in p


@pytest.mark.parametrize(
    "backend,env",
    [("mrv1", None), ("mrv1", "1"), ("mrv2", "0"), *product(["baseline", "candidate"], [None, "irrelevant"])],
)
def test_backend_environment_and_archive_label(tmp_path, monkeypatch, capsys, backend, env):
    monkeypatch.delenv(ENV_VAR, raising=False)
    if env:
        monkeypatch.setenv(ENV_VAR, env)
    post = Mock(return_value=response())
    monkeypatch.setattr(tool, "post_completion", post)
    code, records = collect_cli(tmp_path, backend)
    if backend in ("baseline", "candidate"):
        assert code == 0 and records[0]["backend"] == backend
    else:
        assert code == 2 and records is None and not post.called
        assert ("contradicts" if env else "is unset") in capsys.readouterr().err


@pytest.mark.parametrize("timeout", ["0", "-5", "nan", "inf"])
def test_invalid_timeout(tmp_path, capsys, timeout):
    assert collect_cli(tmp_path, "baseline", "--timeout", timeout) == (2, None)
    assert "--timeout" in capsys.readouterr().err


@pytest.mark.parametrize(
    "prompts,reason",
    [
        ([PROMPT, PROMPT], "duplicate id"),
        ([{**PROMPT, "ignore_eos": "false"}], "ignore_eos"),
        ([{**PROMPT, "seed": True}], "seed"),
        ([{**PROMPT, "top_p": "1.0"}], "top_p"),
        ([{**PROMPT, "temperature": float("inf")}], "temperature"),
        ([{"id": "empty"}], "prompt"),
        ([PROMPT], "--out is required"),
    ],
)
def test_collect_bad_input(tmp_path, capsys, prompts, reason):
    path = tmp_path / "requests.jsonl"
    tool.write_jsonl(path, prompts)
    assert tool.main(["collect", "--backend", "baseline", "--model", "glm", "--requests", str(path)]) == 2
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("error", [urllib.error.URLError("connection refused"), http.client.IncompleteRead(b"{", 2)])
def test_http_failures_remain_in_archive(tmp_path, monkeypatch, capsys, error):
    monkeypatch.setenv(ENV_VAR, "0")
    monkeypatch.setattr(tool, "post_completion", Mock(side_effect=error))
    code, records = collect_cli(tmp_path, "mrv1")
    assert code == 1 and "failed to collect" in capsys.readouterr().err
    (record,) = records
    assert not record["parsed_ok"] and record["tokens"] == record["logprobs"] == []
    assert type(error).__name__ in record["error"]


@pytest.mark.parametrize("prompt_ids", [None, [100, 101]])
def test_completion_ids_and_padding(monkeypatch, prompt_ids):
    reply = response(3)
    choice = reply["choices"][0]
    choice.update(prompt_token_ids=prompt_ids, finish_reason="stop")
    choice["logprobs"]["token_logprobs"] = [-0.5, None]
    row = collect(monkeypatch, reply)
    assert row["parsed_ok"] and row["finish_reason"] == "stop" and row["text"] == ""
    assert row["token_ids"] == [0, 1, 2] and row["logprobs"] == [-0.5, None, None]
    assert row.get("prompt_token_ids") == prompt_ids


@pytest.mark.parametrize(
    "changes,reason",
    [
        *[({"finish_reason": value}, "finish_reason") for value in ("abort", "error", None)],
        *[({"token_ids": ids}, "token_ids") for ids in (None, [True], [-1], [0, 1])],
        *[
            ({"logprobs": {"tokens": ["token_id:0"], "token_logprobs": values}}, "CollectError")
            for values in (None, [], [None], [True], [-0.1, -1])
        ],
        ({"prompt_token_ids": "hello"}, "prompt_token_ids"),
        ({"logprobs": {"tokens": [""], "token_logprobs": [-1]}}, "token_ids"),
        ({"index": 1}, "single completion"),
        ({"logprobs": "bad"}, "logprobs"),
        ({"logprobs": {"tokens": [], "token_logprobs": []}, "token_ids": []}, "usage"),
    ],
)
def test_invalid_completion(monkeypatch, changes, reason):
    reply = response(1)
    reply["choices"][0].update(changes)
    row = collect(monkeypatch, reply)
    assert not row["parsed_ok"] and reason in row["error"] and "prompt_token_ids" not in row


@pytest.mark.parametrize("field", ["top_p", "top_k", "seed", "max_tokens", "ignore_eos"])
def test_collected_sampling_parameters_reject_different_requests(monkeypatch, field):
    params = {"temperature": 0.7, "seed": -17, "top_p": 0.85, "top_k": 40, "max_tokens": 128, "ignore_eos": True}
    changed = {"top_p": 0.5, "top_k": 1, "seed": 1, "max_tokens": 64, "ignore_eos": False}
    a = collect(monkeypatch, response(), {**PROMPT, **params})
    b = collect(monkeypatch, response(), {**PROMPT, **params, field: changed[field]}, "candidate")
    assert a["parsed_ok"] and b["parsed_ok"] and a["sampling_params"] == params
    assert "sampling_params differ" in tool.compare_record(a, b).verdict_reason


def test_custom_ignore_eos_accepts_a_server_cap_and_replays_it(tmp_path, monkeypatch):
    request = {**PROMPT, "max_tokens": 24, "ignore_eos": True}
    reply = response(16)
    reply["choices"][0]["prompt_token_ids"] = [5, 6]
    reply["usage"]["total_tokens"] = 18
    # Generated Unicode separators are valid inside JSONL strings.
    text = "one\u2028two\u2029three\u0085four"
    reply["choices"][0]["text"] = text
    monkeypatch.setattr(tool, "post_completion", lambda *_: reply)
    rows = []
    for backend in ("baseline", "candidate"):
        code, records = collect_cli(tmp_path, backend, prompts=[request])
        assert code == 0 and records[0]["sampling_params"]["ignore_eos"] is True
        assert records[0]["text"] == text
        rows.append(records[0])
    assert compare(tmp_path, *rows)[0] == 0
    rows[0].update(client_start_ns=1, client_finish_ns=2)
    assert compare(tmp_path, *rows)[0] == 0
    reply["choices"][0]["finish_reason"] = "stop"
    assert not collect(monkeypatch, reply, request)["parsed_ok"]


@pytest.mark.parametrize(
    "budget,reason,completion,prompt,valid",
    [
        (24, "length", 24, 2, False),
        (24, "length", 16, 8176, True),
        (16, "stop", 17, 2, False),
        (15, "stop", 16, 2, False),
        (16, "stop", 16, 3, False),
    ],
)
def test_ordinary_completion_budget_and_usage(monkeypatch, budget, reason, completion, prompt, valid):
    reply = response(16, prompt)
    reply["usage"]["completion_tokens"] = completion
    reply["choices"][0].update(finish_reason=reason, prompt_token_ids=[2] * (8176 if valid else 2))
    row = collect(monkeypatch, reply, {**PROMPT, "max_tokens": budget})
    assert row["parsed_ok"] is valid
    row["parsed_ok"] = True  # Older archives may have passed collection.
    assert bool(tool.compare_record(row, {**row, "backend": "candidate"}).failures) is not valid


@pytest.mark.parametrize("tokens,total", [(3, 19), (True, 17), (-1, 15), (2, 20)])
def test_prompt_usage_even_without_ids(tokens, total):
    usage = {"prompt_tokens": tokens, "total_tokens": total}
    a, b = pair(usage={"prompt_tokens": 2, "completion_tokens": 16})
    b["usage"] = {"completion_tokens": 16, **usage}
    assert "usage." in tool.compare_record(a, b).verdict_reason


def test_glm_mixed_cohorts_overlap_with_the_frozen_sampling_inputs(tmp_path, monkeypatch):
    received = []
    gate = Barrier(4)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(payload)
            gate.wait(timeout=5)
            data = json.dumps(response(16, len(payload["prompt"]))).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(ENV_VAR, "1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    out = tmp_path / "mixed.jsonl"
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        args = ["collect", "--glm-mixed", "--backend", "mrv2", "--model", "glm-5.1"]
        assert tool.main([*args, "--base-url", url, "--out", str(out)]) == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    short_id = "17407e122575f6ffc8866a84aa3b244a001996e1"
    long_id = "32fc1c5167be262acaf375df487d2b0131f1e327"
    rows = tool.load_jsonl(out)
    assert len(rows) == len(received) == 20
    for i in range(5):
        cohort = rows[4 * i : 4 * i + 4]
        wire = received[4 * i : 4 * i + 4]
        assert [r["id"] for r in cohort] == [f"{i}-{name}" for name in ("seed-a", "seed-b", "long", "greedy")]
        assert sorted(len(p["prompt"]) for p in wire) == [16, 16, 16, 512]
        for p in wire:
            assert p["model"] == "glm-5.1" and p["logprobs"] == 6 and p["ignore_eos"]
            assert p["return_token_ids"] and p["return_tokens_as_token_ids"]
        assert max(r["client_start_ns"] for r in cohort) <= min(r["client_finish_ns"] for r in cohort)
        assert [r["prompt_sha1"] for r in cohort] == [short_id, short_id, long_id, short_id]
        assert all(
            r["parsed_ok"] and r["token_ids"] == list(range(16)) and r["finish_reason"] == "length" for r in cohort
        )
        assert all(r["workload"] == "glm_mixed" for r in cohort)
        assert cohort[2]["prompt_token_ids"] == cohort[0]["prompt_token_ids"] * 32
        common = {"temperature": 0.7, "max_tokens": 16, "seed": 1024, "top_p": 0.95, "ignore_eos": True}
        assert [r["sampling_params"] for r in cohort] == [
            common,
            common,
            {**common, "seed": -17, "top_p": 0.85, "top_k": 40},
            {**common, "temperature": 0},
        ]


@pytest.mark.parametrize(
    "fields,choice",
    [
        ({"choices": [None]}, {}),
        ({"choices": []}, {}),
        ({"usage": {"prompt_tokens": 512, "completion_tokens": 16}}, {}),
        ({}, {"prompt_token_ids": [1] * 16}),
        ({}, {"token_ids": [18] * 16}),
        ({}, {"finish_reason": "stop"}),
    ],
)
def test_glm_mixed_rejects_malformed_responses(monkeypatch, fields, choice):
    request = tool.glm_mixed_cohorts()[0][0]
    reply = response(16, 16)
    reply["choices"][0].update(choice)
    reply.update(fields)
    row = collect(monkeypatch, reply, request, mixed=True)
    assert not row["parsed_ok"] and row["error"]
    assert row["prompt_token_ids"] == request["prompt"] and row["sampling_params"]["ignore_eos"]


@pytest.mark.parametrize("fault", ["missing", "seed", "overlap", "timestamp", "sampling"])
def test_matching_mixed_archives_cannot_hide_the_same_fault(tmp_path, monkeypatch, fault):
    rows = []
    for cohort in tool.glm_mixed_cohorts():
        for request in cohort:
            row = collect(monkeypatch, response(16, len(request["prompt"])), request, mixed=True)
            rows.append({**row, "client_start_ns": 10, "client_finish_ns": 20})
    if fault == "missing":
        rows.pop()
    elif fault == "seed":
        rows[1]["token_ids"][0] = 99
        rows[1]["tokens"][0] = "token_id:99"
    elif fault == "overlap":
        rows[2].update(client_start_ns=20, client_finish_ns=30)
    elif fault == "timestamp":
        del rows[3]["client_start_ns"]
    else:
        rows[1]["sampling_params"]["seed"] = 42
    code, report = compare(tmp_path, rows, [{**r, "backend": "candidate"} for r in reversed(rows)])
    assert code == 1 and "GLM mixed" in report["failures"][0]


def test_capped_glm_mixed_fails_collection_and_archive_replay(monkeypatch):
    request = tool.glm_mixed_cohorts()[0][0]
    record = collect(monkeypatch, response(15, 16), request, "mrv1", mixed=True)
    assert not record["parsed_ok"] and "token budget" in record["error"]
    record["parsed_ok"] = True
    legacy = {**record, "backend": "mrv2", "client_start_ns": 1, "client_finish_ns": 2}
    del legacy["workload"]
    diff = tool.compare_record(record, legacy, 0.01, True)
    assert sum("token budget" in issue for issue in diff.failures) == 2
    del record["workload"]
    assert any("different workloads" in issue for issue in tool.compare_record(record, legacy, 0.01, True).failures)


def test_broken_mixed_start_barrier_persists_request_failure_without_sending(monkeypatch):
    case = tool.glm_mixed_cohorts()[0][2]
    payload = tool.build_completion_payload(case, "glm-5.1", glm_mixed=True)
    barrier = Barrier(4)
    barrier.abort()
    monkeypatch.setattr(tool, "post_completion", lambda *_: pytest.fail("request should not be sent"))
    record = tool.collect_one(case, payload, "mrv2", "unused", 1, start_barrier=barrier)
    assert not record["parsed_ok"] and "BrokenBarrierError" in record["error"]
    assert record["id"] == "0-long" and record["sampling_params"]["seed"] == -17

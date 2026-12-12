import ast
import json
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Thread

import pytest

from tools import mrv1_mrv2_compare as compare_tool

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPT_SET = REPO_ROOT / "tools" / "mrv1_mrv2_prompts.jsonl"
ENV_VAR = compare_tool.BACKEND_ENV_VAR


def fixture_token_ids(tokens: list[str]) -> list[int]:
    """Give the synthetic fixture vocabulary stable, distinct IDs."""
    return [int.from_bytes(b"\x01" + token.encode("utf-8"), "big") for token in tokens]


def make_record(
    record_id: str,
    tokens: list[str],
    logprobs: list[float | None] | None = None,
    backend: str = "mrv1",
    temperature: float = 0.0,
    parsed_ok: bool = True,
    prompt: str = "same prompt",
    token_ids: list[int] | None = None,
) -> dict:
    if logprobs is None:
        logprobs = [-0.1 * (position + 1) for position in range(len(tokens))]
    return {
        "id": record_id,
        "backend": backend,
        "prompt_sha1": compare_tool.prompt_sha1(prompt),
        "tokens": list(tokens),
        "token_ids": fixture_token_ids(tokens) if token_ids is None else token_ids,
        "logprobs": list(logprobs),
        "finish_reason": "length",
        "parsed_ok": parsed_ok,
        "temperature": temperature,
    }


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def write_pair(tmp_path: Path, records_a: list[dict], records_b: list[dict]) -> tuple[Path, Path]:
    return write_jsonl(tmp_path / "mrv1.jsonl", records_a), write_jsonl(tmp_path / "mrv2.jsonl", records_b)


def run_compare(tmp_path: Path, path_a: Path, path_b: Path, *extra: str) -> tuple[int, str]:
    out = tmp_path / "report.md"
    # Legacy fixtures are tiny; the 16-position default is exercised by its own tests.
    code = compare_tool.main(
        [
            "compare",
            "--a",
            str(path_a),
            "--b",
            str(path_b),
            "--out",
            str(out),
            "--min-comparable-positions",
            "0",
            *extra,
        ]
    )
    report = out.read_text(encoding="utf-8") if out.exists() else ""
    return code, report


def test_identical_runs_pass(tmp_path: Path):
    tokens = ["Hell", "o", " wor", "ld"]
    logprobs = [-0.1, -0.2, -0.3, -0.4]
    records_a = [make_record("p1", tokens, logprobs, backend="mrv1")]
    records_b = [make_record("p1", tokens, logprobs, backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_OK
    assert "## Verdict: PASS" in report
    assert "| records compared | 1 |" in report
    assert "| max logprob delta | 0.000000 |" in report


def test_summary_metrics_for_identical_runs(tmp_path: Path):
    path_a, path_b = write_pair(
        tmp_path,
        [make_record("p1", ["a", "b"], backend="mrv1")],
        [make_record("p1", ["a", "b"], backend="mrv2")],
    )

    report = compare_tool.compare_files(path_a, path_b, thresholds=compare_tool.Thresholds(min_comparable_positions=0))
    metrics = compare_tool.summarize(report)

    assert report.passed is True
    assert metrics["records_compared"] == 1
    assert metrics["exact_token_match_rate"] == 1.0
    assert metrics["mean_token_match_rate"] == 1.0
    assert metrics["max_logprob_delta"] == 0.0
    assert metrics["mean_logprob_delta"] == 0.0
    assert metrics["parsed_ok_rate"] == 1.0


def test_token_divergence_fails_and_reports_position(tmp_path: Path):
    records_a = [
        make_record("p1", ["a", "b", "c"], backend="mrv1"),
        make_record("p2", ["x", "y", "z"], backend="mrv1"),
    ]
    records_b = [
        make_record("p1", ["a", "b", "c"], backend="mrv2"),
        make_record("p2", ["x", "other", "z"], backend="mrv2"),
    ]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "## Verdict: FAIL" in report
    assert "p2: greedy generation diverged at token 1" in report
    assert "| `p2` | 1 |" in report
    path_a, path_b = write_pair(tmp_path, records_a, records_b)
    diffs = {diff.record_id: diff for diff in compare_tool.compare_files(path_a, path_b).diffs}
    assert diffs["p1"].exact_tokens is True
    assert diffs["p2"].exact_tokens is False
    assert diffs["p2"].divergence_at == 1


def test_logprob_delta_over_threshold_fails(tmp_path: Path):
    tokens = ["a", "b"]
    records_a = [make_record("p1", tokens, [-0.1, -0.2], backend="mrv1")]
    records_b = [make_record("p1", tokens, [-0.1, -0.5], backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "logprob delta 0.300000 at position 1 exceeds" in report
    assert "| `p1` | yes | 2/2 | 100.00% | 2 pos (100.00% of 2) | 2/2 (100.00%) | 0 | 0.300000 | yes | FAIL |" in report
    assert "## Verdict: FAIL" in report


def test_logprob_delta_within_threshold_passes(tmp_path: Path):
    tokens = ["a", "b"]
    records_a = [make_record("p1", tokens, [-0.1, -0.2], backend="mrv1")]
    records_b = [make_record("p1", tokens, [-0.1, -0.5], backend="mrv2")]

    code, _ = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b), "--max-logprob-delta", "0.5")

    assert code == compare_tool.EXIT_OK


@pytest.mark.parametrize(
    "payload, expected",
    [
        pytest.param("not json\n", "invalid JSON", id="invalid-json"),
        pytest.param("[]\n", "expected a JSON object", id="json-array"),
        pytest.param("", "no records found", id="empty-file"),
    ],
)
def test_malformed_json_is_input_error(tmp_path: Path, payload: str, expected: str, capsys: pytest.CaptureFixture):
    good = write_jsonl(tmp_path / "mrv2.jsonl", [make_record("p1", ["a"], backend="mrv2")])
    broken = tmp_path / "mrv1.jsonl"
    broken.write_text(payload, encoding="utf-8")

    code, _ = run_compare(tmp_path, broken, good)

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert expected in capsys.readouterr().err


def test_missing_record_field_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    broken_record = make_record("p1", ["a"], backend="mrv1")
    del broken_record["tokens"]
    good = write_jsonl(tmp_path / "mrv2.jsonl", [make_record("p1", ["a"], backend="mrv2")])
    broken = write_jsonl(tmp_path / "mrv1.jsonl", [broken_record])

    code, _ = run_compare(tmp_path, broken, good)

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "'tokens'" in capsys.readouterr().err


def test_missing_id_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    broken_record = make_record("p1", ["a"], backend="mrv1")
    del broken_record["id"]
    good = write_jsonl(tmp_path / "mrv2.jsonl", [make_record("p1", ["a"], backend="mrv2")])
    broken = write_jsonl(tmp_path / "mrv1.jsonl", [broken_record])

    code, _ = run_compare(tmp_path, broken, good)

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "'id'" in capsys.readouterr().err


def test_duplicate_id_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    duplicated = [make_record("p1", ["a"], backend="mrv1"), make_record("p1", ["a"], backend="mrv1")]
    good = write_jsonl(tmp_path / "mrv2.jsonl", [make_record("p1", ["a"], backend="mrv2")])

    code, _ = run_compare(tmp_path, write_jsonl(tmp_path / "mrv1.jsonl", duplicated), good)

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "duplicate id" in capsys.readouterr().err


def test_missing_input_file_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    good = write_jsonl(tmp_path / "mrv2.jsonl", [make_record("p1", ["a"], backend="mrv2")])

    code, _ = run_compare(tmp_path, tmp_path / "does_not_exist.jsonl", good)

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "cannot read" in capsys.readouterr().err


def test_unknown_report_suffix_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    path_a, path_b = write_pair(tmp_path, [make_record("p1", ["a"])], [make_record("p1", ["a"], backend="mrv2")])
    out = tmp_path / "report.txt"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--min-comparable-positions", "0"]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "must end with one of" in capsys.readouterr().err
    assert not out.exists()


def test_exact_match_rule_applies_only_to_non_greedy_records(tmp_path: Path):
    sampled = 0.7
    records_a = [make_record("p1", ["a", "b"], backend="mrv1", temperature=sampled)]
    records_b = [make_record("p1", ["a", "c"], backend="mrv2", temperature=sampled)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    # 1 of 2 token positions match: 50% < the 90% non-greedy exact-rate default.
    assert code == compare_tool.EXIT_MISMATCH
    assert "| `p1` | 1 |" in report
    assert "non-greedy exact token match rate 50.00% is below --min-exact-match-rate 90%" in report
    assert "judged by --min-exact-match-rate" in report

    records_a = [make_record("p1", ["a", "b"], backend="mrv1", temperature=0.0)]
    records_b = [make_record("p1", ["a", "c"], backend="mrv2", temperature=0.0)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "greedy generation diverged" in report


def test_greedy_check_can_be_disabled(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b"], backend="mrv1", temperature=0.0)]
    records_b = [make_record("p1", ["a", "c"], backend="mrv2", temperature=0.0)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b), "--no-greedy-require-exact")

    assert code == compare_tool.EXIT_OK
    assert "greedy exact tokens required: no" in report


def test_greedy_policy_needs_temperature_metadata(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b"], backend="mrv1", temperature=0.0)]
    records_b = [make_record("p1", ["a", "b"], backend="mrv2", temperature=0.0)]
    records_a[0].pop("temperature")

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "has no numeric 'temperature'" in report


def test_parsed_ok_false_fails(tmp_path: Path):
    records_a = [make_record("p1", [], backend="mrv1", parsed_ok=False)]
    records_b = [make_record("p1", [], backend="mrv2", parsed_ok=True)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "parsed_ok is false" in report


def test_id_present_in_only_one_run_fails(tmp_path: Path):
    records_a = [make_record("p1", ["a"], backend="mrv1"), make_record("p2", ["b"], backend="mrv1")]
    records_b = [make_record("p1", ["a"], backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "id(s) collected for MRV1 but missing from MRV2: p2" in report


def test_same_backend_on_both_sides_fails(tmp_path: Path):
    records_a = [make_record("p1", ["a"], backend="mrv2")]
    records_b = [make_record("p1", ["a"], backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "expected backend mrv1 in --a and mrv2 in --b" in report


def test_different_prompt_hash_fails(tmp_path: Path):
    records_a = [make_record("p1", ["a"], backend="mrv1", prompt="left prompt")]
    records_b = [make_record("p1", ["a"], backend="mrv2", prompt="right prompt")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "prompt_sha1 differs" in report


@pytest.mark.parametrize("other", [[5, 2], [True, 2], None])
def test_same_text_with_inconsistent_prompt_ids_fails(tmp_path: Path, other):
    left = make_record("p1", ["a"])
    right = make_record("p1", ["a"], backend="mrv2")
    left["prompt_token_ids"] = [1, 2]
    if other is not None:
        right["prompt_token_ids"] = other
    code, report = run_compare(tmp_path, *write_pair(tmp_path, [left], [right]))
    assert code == compare_tool.EXIT_MISMATCH
    assert "prompt_token_ids differ" in report


def test_json_report_shape(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b"], backend="mrv1")]
    records_b = [make_record("p1", ["a", "b"], backend="mrv2")]
    path_a, path_b = write_pair(tmp_path, records_a, records_b)
    out = tmp_path / "report.json"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--min-comparable-positions", "0"]
    )

    assert code == compare_tool.EXIT_OK
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["policy"] == {"max_logprob_delta": 0.05, "greedy_require_exact": True}
    assert payload["metrics"]["records_compared"] == 1
    assert payload["records"][0]["id"] == "p1"
    assert payload["records"][0]["exact_tokens"] is True


def test_check_backend_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    unset_message = compare_tool.check_backend_env("mrv1")
    assert unset_message is not None
    assert "is unset" in unset_message

    monkeypatch.setenv(ENV_VAR, "1")
    assert compare_tool.check_backend_env("mrv2") is None
    mismatch = compare_tool.check_backend_env("mrv1")
    assert mismatch is not None
    assert "contradicts --backend mrv1" in mismatch

    monkeypatch.setenv(ENV_VAR, "0")
    assert compare_tool.check_backend_env("mrv1") is None
    assert compare_tool.check_backend_env("mrv2") is not None


def test_collect_refuses_mismatched_env_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    prompts = write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p1", "prompt": "hello", "max_tokens": 8}])
    out = tmp_path / "collected.jsonl"
    monkeypatch.setenv(ENV_VAR, "1")

    code = compare_tool.main(
        ["collect", "--backend", "mrv1", "--model", "GLM-5.1", "--requests", str(prompts), "--out", str(out)]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "contradicts --backend mrv1" in capsys.readouterr().err
    assert not out.exists()


def test_collect_dry_run_builds_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    prompts = write_jsonl(
        tmp_path / "prompts.jsonl",
        [
            {"id": "p1", "prompt": "hello", "max_tokens": 8, "temperature": 0.0, "top_p": 0.9, "seed": 1234},
            {"id": "p2", "prompt": "world"},
        ],
    )
    monkeypatch.delenv(ENV_VAR, raising=False)

    code = compare_tool.main(
        ["collect", "--backend", "mrv1", "--model", "GLM-5.1", "--requests", str(prompts), "--dry-run"]
    )

    assert code == compare_tool.EXIT_OK
    payloads = [compare_tool.json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert payloads[0]["id"] == "p1"
    assert payloads[0]["payload"] == {
        "model": "GLM-5.1",
        "prompt": "hello",
        "max_tokens": 8,
        "logprobs": 5,
        "return_tokens_as_token_ids": True,
        "return_token_ids": True,
        "temperature": 0.0,
        "top_p": 0.9,
        "seed": 1234,
    }
    assert payloads[1]["payload"]["max_tokens"] == compare_tool.DEFAULT_MAX_TOKENS
    assert "seed" not in payloads[1]["payload"]


def test_validate_record_rejects_non_finite_logprobs():
    """NaN/inf used to slip through and made nan > threshold false, i.e. PASS."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        record = make_record("p1", ["a"], [bad])
        with pytest.raises(compare_tool.InputError, match="not finite"):
            compare_tool.validate_record(record, "mrv1")


def test_collect_requires_out_without_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    prompts = write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p1", "prompt": "hello"}])
    monkeypatch.setenv(ENV_VAR, "0")

    code = compare_tool.main(["collect", "--backend", "mrv1", "--model", "GLM-5.1", "--requests", str(prompts)])

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "--out is required" in capsys.readouterr().err


def test_collect_rejects_duplicate_prompt_ids(tmp_path: Path, capsys: pytest.CaptureFixture):
    prompts = write_jsonl(
        tmp_path / "prompts.jsonl",
        [{"id": "p1", "prompt": "hello"}, {"id": "p1", "prompt": "hello again"}],
    )

    code = compare_tool.main(
        ["collect", "--backend", "mrv1", "--model", "GLM-5.1", "--requests", str(prompts), "--dry-run"]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "duplicate id" in capsys.readouterr().err


def test_extract_choice_aligns_logprobs():
    response = {
        "choices": [
            {
                "logprobs": {"tokens": ["a", "b", "c"], "token_logprobs": [-0.5, None]},
                "finish_reason": "stop",
            }
        ]
    }

    tokens, logprobs, finish_reason = compare_tool.extract_choice(response)

    assert tokens == ["a", "b", "c"]
    assert logprobs == [-0.5, None, None]
    assert finish_reason == "stop"


def test_extract_choice_without_choices_raises():
    with pytest.raises(compare_tool.CollectError, match="no 'choices'"):
        compare_tool.extract_choice({"choices": []})


def test_prompt_set_covers_lengths_languages_and_sampling_modes():
    records = compare_tool.load_jsonl(PROMPT_SET)

    assert len(records) >= 9
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids))

    combinations = set()
    modes = set()
    for record in records:
        assert set(record) == {"id", "prompt", "max_tokens", "temperature", "top_p", "seed"}
        assert isinstance(record["prompt"], str) and record["prompt"]
        assert isinstance(record["max_tokens"], int) and record["max_tokens"] > 0
        length, language, mode = record["id"].split("-")
        combinations.add((length, language))
        modes.add(mode)
        if length == "long":
            assert len(record["prompt"]) >= 2000, record["id"]
        if mode == "greedy":
            assert record["temperature"] == 0, record["id"]
        else:
            assert record["temperature"] == 0.7, record["id"]
            assert record["top_p"] == 0.95, record["id"]
            assert record["seed"] == 1234, record["id"]

    assert combinations == {
        ("short", "zh"),
        ("short", "en"),
        ("short", "code"),
        ("medium", "zh"),
        ("medium", "en"),
        ("medium", "code"),
        ("long", "zh"),
        ("long", "en"),
        ("long", "code"),
    }
    assert modes == {"greedy", "sampled"}


def test_prompt_set_is_replayable_by_collect():
    requests = compare_tool.load_requests(PROMPT_SET)

    assert len(requests) >= 9
    for request in requests:
        payload = compare_tool.build_completion_payload(request, "GLM-5.1")
        assert payload["logprobs"] == compare_tool.LOGPROB_TOP_K
        assert payload["prompt"] == request["prompt"]


def test_non_greedy_divergence_skips_logprobs_of_that_position(tmp_path: Path):
    # R1: the two runs emitted different tokens at position 1, so the two logprobs
    # belong to different random variables and must not be compared.
    tokens_a = ["m", "n", "o"]
    tokens_b = ["m", "NN", "o"]
    records_a = [make_record("s1", tokens_a, [-0.1, -0.2, -0.3], backend="mrv1", temperature=0.7)]
    records_b = [make_record("s1", tokens_b, [-0.1, -0.7, -0.3], backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-exact-match-rate", "0.5")

    assert code == compare_tool.EXIT_OK
    assert "non-comparable positions (tokens differ) | 1 |" in report
    assert "| `s1` | 1 | `token_id:366` | `token_id:85582` |" in report
    assert "## Verdict: PASS" in report


def test_same_token_position_over_threshold_still_fails(tmp_path: Path):
    tokens = ["m", "n"]
    records_a = [make_record("s1", tokens, [-0.1, -0.2], backend="mrv1", temperature=0.7)]
    records_b = [make_record("s1", tokens, [-0.1, -0.7], backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "logprob delta 0.500000 at position 1 exceeds" in report
    assert "comparable position(s) over threshold" in report
    assert "non-comparable positions (tokens differ) | 0 |" in report


def test_incomparable_positions_reach_the_json_report(tmp_path: Path):
    records_a = [make_record("s1", ["m", "n"], [-0.1, -0.2], backend="mrv1", temperature=0.7)]
    records_b = [make_record("s1", ["m", "NN"], [-0.1, -0.9], backend="mrv2", temperature=0.7)]
    path_a, path_b = write_pair(tmp_path, records_a, records_b)
    out = tmp_path / "report.json"

    code = compare_tool.main(
        [
            "compare",
            "--a",
            str(path_a),
            "--b",
            str(path_b),
            "--out",
            str(out),
            "--min-exact-match-rate",
            "0.4",
            "--min-comparable-positions",
            "0",
        ]
    )

    assert code == compare_tool.EXIT_OK
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["metrics"]["incomparable_positions"] == 1
    assert payload["records"][0]["incomparable"] == [{"position": 1, "a": "token_id:366", "b": "token_id:85582"}]
    assert payload["records"][0]["exact_rate"] == 0.5
    assert payload["records"][0]["comparable_positions"] == 1
    assert payload["records"][0]["logprob_coverage"] == 1.0
    assert payload["records"][0]["verdict"] == "PASS"


def test_token_length_mismatch_under_greedy_fails(tmp_path: Path):
    records_a = [make_record("g1", ["a", "b", "c"], backend="mrv1", temperature=0.0)]
    records_b = [make_record("g1", ["a", "b"], backend="mrv2", temperature=0.0)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "g1: greedy generation diverged at token 2" in report


def test_token_length_mismatch_under_sampling_fails_exact_rate(tmp_path: Path):
    records_a = [make_record("s1", ["a", "b", "c"], backend="mrv1", temperature=0.7)]
    records_b = [make_record("s1", ["a", "b"], backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "| 3/2 |" in report
    assert "non-greedy exact token match rate 66.67% is below --min-exact-match-rate 90%" in report
    assert "## Verdict: FAIL" in report


def test_temperature_mismatch_fails(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b"], backend="mrv1", temperature=0.0)]
    records_b = [make_record("p1", ["a", "b"], backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "temperature differs (--a=0.0, --b=0.7)" in report
    assert "the two runs are not the same configuration" in report


def test_temperature_mismatch_fails_even_without_greedy_policy(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b"], backend="mrv1", temperature=0.0)]
    records_b = [make_record("p1", ["a", "b"], backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b), "--no-greedy-require-exact")

    assert code == compare_tool.EXIT_MISMATCH
    assert "temperature differs" in report


def test_collect_request_failure_writes_out_and_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    prompts = write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p1", "prompt": "hello", "max_tokens": 8}])
    out = tmp_path / "collected.jsonl"
    monkeypatch.setenv(ENV_VAR, "0")

    def boom(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(compare_tool, "post_completion", boom)

    code = compare_tool.main(
        ["collect", "--backend", "mrv1", "--model", "GLM-5.1", "--requests", str(prompts), "--out", str(out)]
    )

    assert code == compare_tool.EXIT_MISMATCH
    assert "failed to collect" in capsys.readouterr().err
    records = compare_tool.load_jsonl(out)
    assert len(records) == 1
    assert records[0]["parsed_ok"] is False
    assert records[0]["tokens"] == []
    assert records[0]["logprobs"] == []
    assert "URLError" in records[0]["error"]


def test_negative_max_logprob_delta_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    path_a, path_b = write_pair(tmp_path, [make_record("p1", ["a"])], [make_record("p1", ["a"], backend="mrv2")])
    out = tmp_path / "report.md"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--max-logprob-delta", "-0.1"]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "must not be negative" in capsys.readouterr().err
    assert not out.exists()


def test_non_greedy_zero_exact_match_fails(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b", "c"], backend="mrv1", temperature=0.7)]
    records_b = [make_record("p1", ["x", "y", "z"], backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "non-greedy exact token match rate 0.00% is below --min-exact-match-rate 90%" in report
    assert "## Verdict: FAIL" in report


def test_both_sides_missing_logprobs_is_inconclusive(tmp_path: Path):
    tokens = ["a", "b"]
    records_a = [make_record("p1", tokens, [None, None], backend="mrv1")]
    records_b = [make_record("p1", tokens, [None, None], backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "## Verdict: INCONCLUSIVE" in report
    assert "## Inconclusive records" in report
    assert "logprob coverage 0/2" in report
    assert "both missing 2, one side missing 0" in report


def test_one_side_missing_logprobs_fails(tmp_path: Path):
    tokens = ["a", "b"]
    records_a = [make_record("p1", tokens, [-0.1, -0.2], backend="mrv1")]
    records_b = [make_record("p1", tokens, [None, None], backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    # Asymmetric evidence: one leg carries logprobs, the other does not.
    assert code == compare_tool.EXIT_MISMATCH
    assert "single-sided missing logprobs 2/2 (100.00%) exceed" in report
    assert "--max-single-sided-missing-ratio 0.00%" in report
    assert "## Verdict: FAIL" in report


def test_too_few_comparable_positions_is_inconclusive(tmp_path: Path):
    tokens = ["a", "b", "c"]
    records_a = [make_record("p1", tokens, backend="mrv1")]
    records_b = [make_record("p1", tokens, backend="mrv2")]

    code, report = run_compare(
        tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "16"
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "evidence insufficient: only 3 comparable position(s), --min-comparable-positions is 16" in report
    assert "## Verdict: INCONCLUSIVE" in report


def test_exact_rate_at_the_threshold_passes(tmp_path: Path):
    tokens_a = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    tokens_b = list(tokens_a[:-1]) + ["Z"]
    records_a = [make_record("p1", tokens_a, backend="mrv1", temperature=0.7)]
    records_b = [make_record("p1", tokens_b, backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_OK
    assert "| 90.00% | 9 pos (90.00% of 10) |" in report
    assert "## Verdict: PASS" in report


def test_exact_rate_below_the_threshold_fails(tmp_path: Path):
    tokens_a = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    tokens_b = list(tokens_a[:-2]) + ["Y", "Z"]
    records_a = [make_record("p1", tokens_a, backend="mrv1", temperature=0.7)]
    records_b = [make_record("p1", tokens_b, backend="mrv2", temperature=0.7)]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "non-greedy exact token match rate 80.00% is below --min-exact-match-rate 90%" in report


def test_empty_tokens_are_inconclusive(tmp_path: Path):
    records_a = [make_record("p1", [], [], backend="mrv1")]
    records_b = [make_record("p1", [], [], backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "both runs produced no tokens" in report
    assert "## Verdict: INCONCLUSIVE" in report


def test_inconclusive_aggregation_beats_pass(tmp_path: Path):
    records_a = [
        make_record("pass1", ["a"], backend="mrv1"),
        make_record("inc1", ["b"], [None], backend="mrv1"),
    ]
    records_b = [
        make_record("pass1", ["a"], backend="mrv2"),
        make_record("inc1", ["b"], [None], backend="mrv2"),
    ]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "## Verdict: INCONCLUSIVE" in report
    assert "| records PASS / FAIL / INCONCLUSIVE | 1 / 0 / 1 |" in report


def test_fail_aggregation_beats_inconclusive(tmp_path: Path):
    records_a = [
        make_record("inc1", ["b"], [None], backend="mrv1"),
        make_record("fail1", ["a", "b"], backend="mrv1", temperature=0.7),
    ]
    records_b = [
        make_record("inc1", ["b"], [None], backend="mrv2"),
        make_record("fail1", ["x", "y"], backend="mrv2", temperature=0.7),
    ]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    assert code == compare_tool.EXIT_MISMATCH
    assert "## Verdict: FAIL" in report
    assert "| records PASS / FAIL / INCONCLUSIVE | 0 / 1 / 1 |" in report


def test_thresholds_are_echoed_in_markdown(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b"], backend="mrv1")]
    records_b = [make_record("p1", ["a", "b"], backend="mrv2")]

    code, report = run_compare(
        tmp_path,
        *write_pair(tmp_path, records_a, records_b),
        "--min-exact-match-rate",
        "0.5",
        "--min-comparable-positions",
        "2",
        "--min-logprob-coverage",
        "0.6",
        "--max-single-sided-missing-ratio",
        "0.1",
    )

    assert code == compare_tool.EXIT_OK
    assert "- min exact match rate (non-greedy): 0.5" in report
    assert "- min comparable positions: 2" in report
    assert "- min logprob coverage: 0.6" in report
    assert "- max single-sided missing ratio: 0.1" in report
    assert "| min exact match rate (non-greedy) | 50.00% |" in report
    assert "| min comparable positions | 2 |" in report
    assert "| min logprob coverage | 60.00% |" in report
    assert "| max single-sided missing ratio | 10.00% |" in report


def test_thresholds_are_echoed_in_json(tmp_path: Path):
    records_a = [make_record("p1", ["a", "b"], backend="mrv1")]
    records_b = [make_record("p1", ["a", "b"], backend="mrv2")]
    path_a, path_b = write_pair(tmp_path, records_a, records_b)
    out = tmp_path / "report.json"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--min-comparable-positions", "0"]
    )

    assert code == compare_tool.EXIT_OK
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["thresholds"] == {
        "min_exact_match_rate": 0.90,
        "min_comparable_positions": 0,
        "min_logprob_coverage": 0.90,
        "max_single_sided_missing_ratio": 0.0,
    }
    assert payload["metrics"]["thresholds"] == payload["thresholds"]
    assert payload["metrics"]["exact_match_rate"] == 1.0
    assert payload["metrics"]["comparable_positions_total"] == 2
    assert payload["metrics"]["single_sided_missing_ratio"] == 0.0
    assert payload["metrics"]["logprob_coverage"] == 1.0
    assert payload["metrics"]["inconclusive_records"] == []
    assert payload["metrics"]["records_passed"] == 1
    assert payload["records"][0]["verdict"] == "PASS"
    assert payload["records"][0]["exact_rate"] == 1.0
    assert payload["records"][0]["comparable_positions"] == 2
    assert payload["records"][0]["single_sided_missing_ratio"] == 0.0


def test_inconclusive_json_metrics(tmp_path: Path):
    tokens = ["a", "b"]
    records_a = [make_record("p1", tokens, [None, None], backend="mrv1")]
    records_b = [make_record("p1", tokens, [None, None], backend="mrv2")]
    path_a, path_b = write_pair(tmp_path, records_a, records_b)
    out = tmp_path / "report.json"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--min-comparable-positions", "0"]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["verdict"] == "INCONCLUSIVE"
    assert payload["metrics"]["inconclusive_records"] == ["p1"]
    assert payload["metrics"]["records_inconclusive"] == 1
    assert payload["records"][0]["missing_both_logprobs"] == 2
    assert payload["records"][0]["missing_one_side_logprobs"] == 0
    assert payload["records"][0]["logprob_coverage"] == 0.0
    assert "evidence insufficient" in payload["records"][0]["verdict_reason"]


def test_min_comparable_positions_can_be_lowered(tmp_path: Path):
    tokens = ["a", "b", "c"]
    records_a = [make_record("p1", tokens, backend="mrv1")]
    records_b = [make_record("p1", tokens, backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "3")

    assert code == compare_tool.EXIT_OK
    assert "## Verdict: PASS" in report


def test_logprob_coverage_threshold_can_be_lowered(tmp_path: Path):
    tokens = ["a", "b"]
    records_a = [make_record("p1", tokens, [None, None], backend="mrv1")]
    records_b = [make_record("p1", tokens, [None, None], backend="mrv2")]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-logprob-coverage", "0.0")

    assert code == compare_tool.EXIT_OK
    assert "## Verdict: PASS" in report


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--min-exact-match-rate", "-0.1"),
        ("--min-exact-match-rate", "1.5"),
        ("--max-single-sided-missing-ratio", "-0.1"),
        ("--max-single-sided-missing-ratio", "1.5"),
        ("--min-logprob-coverage", "-0.1"),
        ("--min-logprob-coverage", "1.5"),
    ],
)
def test_threshold_outside_unit_interval_is_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture, flag: str, value: str
):
    path_a, path_b = write_pair(tmp_path, [make_record("p1", ["a"])], [make_record("p1", ["a"], backend="mrv2")])
    out = tmp_path / "report.md"

    code = compare_tool.main(["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), flag, value])

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "must be within [0, 1]" in capsys.readouterr().err
    assert not out.exists()


def test_stdout_last_line_is_the_verdict(tmp_path: Path, capsys: pytest.CaptureFixture):
    tokens = ["a", "b"]
    records_a = [make_record("p1", tokens, [None, None], backend="mrv1")]
    records_b = [make_record("p1", tokens, [None, None], backend="mrv2")]
    path_a, path_b = write_pair(tmp_path, records_a, records_b)
    out = tmp_path / "report.md"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--min-comparable-positions", "0"]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines[-1] == "verdict: INCONCLUSIVE"


def test_single_sided_missing_one_of_a_thousand_fails(tmp_path: Path):
    """D1: one asymmetric leg is enough to reject the record, however large the sample."""
    tokens = [f"t{index}" for index in range(1000)]
    logprobs_a = [-0.1] * 1000
    logprobs_b = [-0.1] * 1000
    logprobs_b[0] = None
    records_a = [make_record("p1", tokens, logprobs_a, backend="mrv1")]
    records_b = [make_record("p1", tokens, logprobs_b, backend="mrv2")]

    code, report = run_compare(
        tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "16"
    )

    assert code == compare_tool.EXIT_MISMATCH
    assert "single-sided missing logprobs 1/1000 (0.10%) exceed" in report
    assert "--max-single-sided-missing-ratio 0.00%" in report
    assert "## Verdict: FAIL" in report


def test_missing_ten_percent_drops_coverage_below_the_threshold(tmp_path: Path):
    """D1/D2: 10% both-missing evidence leaves coverage below 0.90 for a real sample."""
    tokens_a = ["A", "B"] + [f"t{index}" for index in range(18)]
    tokens_b = ["X", "Y"] + list(tokens_a[2:])
    logprobs_a = [-0.1] * 20
    logprobs_b = [-0.1] * 20
    for position in (2, 3):
        logprobs_a[position] = None
        logprobs_b[position] = None
    records_a = [make_record("p1", tokens_a, logprobs_a, backend="mrv1", temperature=0.7)]
    records_b = [make_record("p1", tokens_b, logprobs_b, backend="mrv2", temperature=0.7)]

    code, report = run_compare(
        tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "16"
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "logprob coverage 16/18 (88.89%)" in report
    assert "## Verdict: INCONCLUSIVE" in report


def test_coverage_above_the_threshold_passes(tmp_path: Path):
    tokens = [f"t{index}" for index in range(100)]
    logprobs_a = [-0.1] * 100
    logprobs_b = [-0.1] * 100
    logprobs_a[0] = None
    logprobs_b[0] = None
    records_a = [make_record("p1", tokens, logprobs_a, backend="mrv1", temperature=0.7)]
    records_b = [make_record("p1", tokens, logprobs_b, backend="mrv2", temperature=0.7)]

    code, report = run_compare(
        tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "16"
    )

    assert code == compare_tool.EXIT_OK
    assert "| logprob coverage (all records) | 99.00% |" in report
    assert "## Verdict: PASS" in report


def test_fifteen_comparable_positions_are_inconclusive(tmp_path: Path):
    """D2: a tiny but perfectly agreeing sample is not evidence."""
    tokens = [f"t{index}" for index in range(15)]
    records_a = [make_record("p1", tokens, backend="mrv1")]
    records_b = [make_record("p1", tokens, backend="mrv2")]

    code, report = run_compare(
        tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "16"
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "only 15 comparable position(s), --min-comparable-positions is 16" in report
    assert "## Verdict: INCONCLUSIVE" in report


def test_sixteen_comparable_positions_pass(tmp_path: Path):
    tokens = [f"t{index}" for index in range(16)]
    records_a = [make_record("p1", tokens, backend="mrv1")]
    records_b = [make_record("p1", tokens, backend="mrv2")]

    code, report = run_compare(
        tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "16"
    )

    assert code == compare_tool.EXIT_OK
    assert "## Verdict: PASS" in report


def test_negative_min_comparable_positions_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    path_a, path_b = write_pair(tmp_path, [make_record("p1", ["a"])], [make_record("p1", ["a"], backend="mrv2")])
    out = tmp_path / "report.md"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--min-comparable-positions", "-1"]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "must not be negative" in capsys.readouterr().err
    assert not out.exists()


def test_coverage_equal_to_threshold_passes(tmp_path: Path):
    """Strict less-than: 9/10 = 90.00% coverage is not below the 0.90 default, so it passes."""
    tokens = [f"t{index}" for index in range(10)]
    logprobs_a = [-0.1] * 10
    logprobs_b = [-0.1] * 10
    logprobs_a[0] = None
    logprobs_b[0] = None
    records_a = [make_record("p1", tokens, logprobs_a, backend="mrv1", temperature=0.7)]
    records_b = [make_record("p1", tokens, logprobs_b, backend="mrv2", temperature=0.7)]

    code, report = run_compare(
        tmp_path, *write_pair(tmp_path, records_a, records_b), "--min-comparable-positions", "10"
    )

    assert code == compare_tool.EXIT_OK
    assert "| logprob coverage (all records) | 90.00% |" in report
    assert "## Verdict: PASS" in report


def test_nan_max_logprob_delta_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    path_a, path_b = write_pair(tmp_path, [make_record("p1", ["a"])], [make_record("p1", ["a"], backend="mrv2")])
    out = tmp_path / "report.md"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--max-logprob-delta", "nan"]
    )

    # A NaN threshold compares false against every delta, which silently turns the
    # only quantitative gate off and reports PASS.
    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "--max-logprob-delta must be a finite number" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("timeout", ["0", "-5", "nan", "inf"])
def test_collect_rejects_an_unusable_timeout(tmp_path: Path, capsys: pytest.CaptureFixture, timeout: str):
    requests = tmp_path / "requests.jsonl"
    requests.write_text('{"id":"p1","prompt":"hi"}\n', encoding="utf-8")
    out = tmp_path / "mrv1.jsonl"

    code = compare_tool.main(
        [
            "collect",
            "--backend",
            "mrv1",
            "--model",
            "m",
            "--requests",
            str(requests),
            "--out",
            str(out),
            "--timeout",
            timeout,
        ]
    )

    assert code == compare_tool.EXIT_INPUT_ERROR
    assert "--timeout must be a positive number" in capsys.readouterr().err
    assert not out.exists()


def test_failed_record_reason_stays_inside_its_cell(tmp_path: Path):
    tokens_a = ["alpha", "beta", "gamma", "delta", "epsilon"]
    tokens_b = ["alpha", "beta", "ZETA", "DELTA", "EPSILON"]
    records_a = [make_record("g1", tokens_a, backend="mrv1", temperature=0.0)]
    records_b = [make_record("g1", tokens_b, backend="mrv2", temperature=0.0)]

    _, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    section = report.split("## Failed records", 1)[1].split("\n##", 1)[0]
    row = next(line for line in section.splitlines() if line.startswith("|") and "g1" in line)
    # Three unescaped borders: the escaped fragment separators must not add cells.
    assert row.replace("\\|", "").count("|") == 3
    assert "g1: greedy" not in row


def test_compare_tool_imports_only_the_standard_library():
    """The docstring promises a CPU-only host: no vLLM, no torch_npu, no yaml, no re."""
    allowed = {
        "__future__",
        "argparse",
        "concurrent",
        "dataclasses",
        "hashlib",
        "json",
        "math",
        "os",
        "pathlib",
        "sys",
        "threading",
        "time",
        "typing",
        "urllib",
    }
    tree = ast.parse(Path(compare_tool.__file__).read_text(encoding="utf-8"))
    modules = {node.module.split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom) and node.module}
    modules |= {alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}

    assert modules <= allowed
    assert not modules & {"re", "regex", "vllm", "torch", "yaml", "vllm_ascend"}


def test_token_fragment_stays_plain_for_the_json_report():
    fragment = compare_tool.token_fragment(["a", "b", "c", "d", "e"], 2)

    # The fragment is stored in the JSON report and in verdict reasons, where a
    # Markdown escape would be a lie; only the Markdown renderer escapes it.
    assert fragment == "a | b | c | d | e"


def test_json_fragments_carry_no_markdown_escape(tmp_path: Path):
    records_a = [make_record("g1", ["alpha", "beta", "gamma"], backend="mrv1", temperature=0.0)]
    records_b = [make_record("g1", ["alpha", "beta", "ZETA"], backend="mrv2", temperature=0.0)]
    path_a, path_b = write_pair(tmp_path, records_a, records_b)
    out = tmp_path / "report.json"

    code = compare_tool.main(
        ["compare", "--a", str(path_a), "--b", str(path_b), "--out", str(out), "--min-comparable-positions", "0"]
    )

    assert code == compare_tool.EXIT_MISMATCH
    record = json.loads(out.read_text(encoding="utf-8"))["records"][0]
    assert record["fragment_a"] == " | ".join(f"token_id:{token}" for token in records_a[0]["token_ids"])
    assert record["fragment_b"] == " | ".join(f"token_id:{token}" for token in records_b[0]["token_ids"])
    assert "\\|" not in record["verdict_reason"]


def test_divergence_table_row_keeps_its_cells(tmp_path: Path):
    records_a = [make_record("p1", ["x", "y", "z"], backend="mrv1", temperature=0.7)]
    records_b = [make_record("p1", ["x", "Q", "z"], backend="mrv2", temperature=0.7)]

    _, report = run_compare(tmp_path, *write_pair(tmp_path, records_a, records_b))

    row = next(line for line in report.splitlines() if line.startswith("| `p1` | 1 |"))
    assert row.count("\\|") == 4
    # Four cells means five unescaped cell borders; anything else broke the table.
    assert row.replace("\\|", "").count("|") == 5


@pytest.mark.parametrize("reason_a,reason_b", [("stop", "length"), ("length", None), (None, None)])
def test_terminal_finish_reasons_are_required_and_compared(tmp_path, reason_a, reason_b):
    a = {**make_record("p1", ["a"]), "finish_reason": reason_a}
    b = {**make_record("p1", ["a"], backend="mrv2"), "finish_reason": reason_b}
    code, report = run_compare(tmp_path, *write_pair(tmp_path, [a], [b]))
    assert code == compare_tool.EXIT_MISMATCH
    assert "finish_reason" in report


@pytest.mark.parametrize("field", ["seed", "top_p", "top_k", "max_tokens"])
def test_collected_sampling_parameters_reject_different_requests(tmp_path, monkeypatch, field):
    request = {"id": "p1", "prompt": "hello", "temperature": 0.7, "seed": -17, "top_p": 0.85, "top_k": 40}
    expected = {"temperature": 0.7, "seed": -17, "top_p": 0.85, "top_k": 40, "max_tokens": 128}
    response = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "token_ids": [17],
                "logprobs": {"tokens": ["token_id:17"], "token_logprobs": [-0.5]},
            }
        ]
    }
    monkeypatch.setattr(compare_tool, "post_completion", lambda *_: response)

    def collect(settings, backend):
        payload = compare_tool.build_completion_payload(settings, "model")
        return compare_tool.collect_one(settings, payload, backend, "unused", 1)

    a = collect(request, "mrv1")
    assert a["parsed_ok"]
    assert a["sampling_params"] == expected
    b = collect({**request, field: expected[field] / 2 if field == "top_p" else 1}, "mrv2")
    assert b["parsed_ok"]
    code, report = run_compare(tmp_path, *write_pair(tmp_path, [a], [b]))
    assert code == compare_tool.EXIT_MISMATCH
    assert "sampling_params differ" in report


def test_mixed_legacy_and_current_sampling_records_are_detected(tmp_path):
    a = make_record("p1", ["t"])
    b = {**make_record("p1", ["t"], backend="mrv2"), "sampling_params": {"temperature": 0.0, "max_tokens": 16}}
    code, report = run_compare(tmp_path, *write_pair(tmp_path, [a], [b]))
    assert code == compare_tool.EXIT_MISMATCH
    assert "sampling_params differ" in report


def test_glm_mixed_cohorts_overlap_with_the_frozen_sampling_inputs(tmp_path, monkeypatch):
    received = []
    gate = Barrier(4)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(payload)
            gate.wait(timeout=5)
            ids = list(range(16))
            response = {
                "id": f"cmpl-{len(payload['prompt'])}",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "token_ids": ids,
                        "logprobs": {"tokens": [f"token_id:{token}" for token in ids], "token_logprobs": [-0.1] * 16},
                    }
                ],
                "usage": {"completion_tokens": 16, "prompt_tokens": len(payload["prompt"])},
            }
            data = json.dumps(response).encode()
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
        assert (
            compare_tool.main(
                [
                    "collect",
                    "--glm-mixed",
                    "--backend",
                    "mrv2",
                    "--model",
                    "glm-5.1",
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}",
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    short_id = "17407e122575f6ffc8866a84aa3b244a001996e1"
    long_id = "32fc1c5167be262acaf375df487d2b0131f1e327"
    rows = compare_tool.load_jsonl(out)
    assert len(rows) == len(received) == 20
    for i in range(5):
        cohort = rows[4 * i : 4 * i + 4]
        wire = received[4 * i : 4 * i + 4]
        assert [r["id"] for r in cohort] == [f"{i}-{name}" for name in ("seed-a", "seed-b", "long", "greedy")]
        assert sorted(len(p["prompt"]) for p in wire) == [16, 16, 16, 512]
        assert all(
            p["model"] == "glm-5.1"
            and p["logprobs"] == 6
            and p["return_token_ids"]
            and p["return_tokens_as_token_ids"]
            and p["ignore_eos"]
            for p in wire
        )
        assert max(r["client_start_ns"] for r in cohort) <= min(r["client_finish_ns"] for r in cohort)
        assert [r["prompt_sha1"] for r in cohort] == [short_id, short_id, long_id, short_id]
        assert all(
            r["parsed_ok"] and r["token_ids"] == list(range(16)) and r["finish_reason"] == "length" for r in cohort
        )
        assert cohort[2]["prompt_token_ids"] == cohort[0]["prompt_token_ids"] * 32
        common = {"temperature": 0.7, "max_tokens": 16, "seed": 1024, "top_p": 0.95, "ignore_eos": True}
        assert [r["sampling_params"] for r in cohort] == [
            common,
            common,
            {**common, "seed": -17, "top_p": 0.85, "top_k": 40},
            {**common, "temperature": 0},
        ]


@pytest.mark.parametrize("defect", ["token_ids", "usage", "finish_reason", "choices"])
def test_glm_mixed_rejects_malformed_successful_responses(monkeypatch, defect):
    req = compare_tool.glm_mixed_cohorts()[0][0]
    payload = compare_tool.build_completion_payload(req, "glm-5.1", glm_mixed=True)
    choice = {
        "index": 0,
        "finish_reason": "length",
        "token_ids": [17] * 16,
        "logprobs": {"tokens": ["token_id:17"] * 16, "token_logprobs": [-0.1] * 16},
    }
    response = {"choices": [choice], "usage": {"prompt_tokens": 16, "completion_tokens": 16}}
    if defect == "choices":
        response["choices"] = [None]
    elif defect == "usage":
        response["usage"] = {"prompt_tokens": 512, "completion_tokens": 16}
    elif defect == "token_ids":
        choice["token_ids"] = [18] * 16
    else:
        choice["finish_reason"] = "stop"
    monkeypatch.setattr(compare_tool, "post_completion", lambda *_: response)
    record = compare_tool.collect_one(req, payload, "mrv2", "unused", 10)
    assert not record["parsed_ok"] and record["error"]
    assert record["prompt_token_ids"] == payload["prompt"] and record["sampling_params"]["ignore_eos"]


def test_broken_mixed_start_barrier_persists_request_failure_without_sending(monkeypatch):
    case = compare_tool.glm_mixed_cohorts()[0][2]
    payload = compare_tool.build_completion_payload(case, "glm-5.1", glm_mixed=True)
    barrier = Barrier(4)
    barrier.abort()
    monkeypatch.setattr(compare_tool, "post_completion", lambda *_: pytest.fail("request should not be sent"))
    record = compare_tool.collect_one(case, payload, "mrv2", "unused", 1, start_barrier=barrier)
    assert not record["parsed_ok"] and "BrokenBarrierError" in record["error"]
    assert record["id"] == "0-long" and record["sampling_params"]["seed"] == -17


def test_identical_decoded_tokens_with_different_ids_fail_greedy_parity(tmp_path):
    # Byte fallback IDs 94 and 95 can both be returned as an empty decoded string.
    tokens = ["A"] * 15 + [""]
    a = make_record("byte-tail", tokens, [-1.0] * 16, token_ids=[32] * 15 + [94])
    b = make_record("byte-tail", tokens, [-1.0] * 16, backend="mrv2", token_ids=[32] * 15 + [95])
    code, report = run_compare(tmp_path, *write_pair(tmp_path, [a], [b]))
    diff = compare_tool.compare_record(a, b, 0.05, True)

    assert code == compare_tool.EXIT_MISMATCH
    assert not diff.exact_tokens and diff.divergence_at == 15
    assert diff.position_matches == diff.logprob_positions == 15
    assert "token_id:94" in report and "token_id:95" in report


def test_sampled_logprobs_are_aligned_by_id_despite_identical_decoded_tokens():
    tokens = [""] * 20
    a = make_record("sample", tokens, [-1.0] * 20, temperature=0.7, token_ids=[32] * 19 + [94])
    b = make_record("sample", tokens, [-1.0] * 19 + [-9.0], backend="mrv2", temperature=0.7, token_ids=[32] * 19 + [95])
    diff = compare_tool.compare_record(a, b, 0.05, True)

    assert diff.verdict == compare_tool.VERDICT_PASS
    assert not diff.exact_tokens and diff.exact_rate == 0.95
    assert diff.position_matches == diff.logprob_positions == 19
    assert diff.max_logprob_delta == 0.0
    assert [position.position for position in diff.incomparable] == [19]


def test_decoded_display_strings_do_not_override_matching_token_ids():
    a = make_record("display", [""] * 16, token_ids=[94] * 16)
    b = make_record("display", ["\ufffd"] * 16, backend="mrv2", token_ids=[94] * 16)

    diff = compare_tool.compare_record(a, b, 0.05, True)

    assert diff.verdict == compare_tool.VERDICT_PASS and diff.exact_tokens
    assert diff.position_matches == diff.logprob_positions == 16


@pytest.mark.parametrize("both_missing", [False, True])
def test_legacy_records_without_ids_fail_with_a_recollection_report(tmp_path, both_missing):
    a = make_record("legacy", [""] * 16)
    b = make_record("legacy", [""] * 16, backend="mrv2")
    del a["token_ids"]
    if both_missing:
        del b["token_ids"]

    code, report = run_compare(tmp_path, *write_pair(tmp_path, [a], [b]))
    diff = compare_tool.compare_record(a, b, 0.05, True)

    assert code == compare_tool.EXIT_MISMATCH
    assert "collect it again with token ID support" in report
    assert not diff.exact_tokens and diff.position_matches == diff.logprob_positions == 0


@pytest.mark.parametrize("ids", [None, [True] * 16, [-1] * 16, ["94"] * 16, [94] * 15, [94] * 17])
def test_invalid_or_unaligned_record_token_ids_cannot_pass(tmp_path, ids):
    a = {**make_record("bad-ids", [""] * 16), "token_ids": ids}
    b = make_record("bad-ids", [""] * 16, backend="mrv2")
    code, report = run_compare(tmp_path, *write_pair(tmp_path, [a], [b]))

    assert code == compare_tool.EXIT_MISMATCH
    assert "lacks valid token_ids aligned with tokens" in report


@pytest.mark.parametrize("prompt_ids", [None, [100, 101]])
def test_ordinary_collection_records_response_ids_without_treating_text_as_ids(monkeypatch, prompt_ids):
    request = {"id": "ordinary", "prompt": "hello", "temperature": 0.0, "max_tokens": 16, "seed": 1024}
    payload = compare_tool.build_completion_payload(request, "glm-5.1")
    choice = {
        "index": 0,
        "finish_reason": "stop",
        "text": "",
        "prompt_token_ids": prompt_ids,
        "token_ids": [94, 95],
        "logprobs": {"tokens": ["token_id:94", "token_id:95"], "token_logprobs": [-0.5, -0.25]},
    }
    monkeypatch.setattr(compare_tool, "post_completion", lambda *_: {"choices": [choice]})

    record = compare_tool.collect_one(request, payload, "mrv1", "unused", 1)

    assert payload["return_token_ids"] and payload["return_tokens_as_token_ids"]
    assert record["parsed_ok"] and record["finish_reason"] == "stop"
    assert record["token_ids"] == [94, 95] and record["logprobs"] == [-0.5, -0.25]
    assert record["text"] == "" and record["sampling_params"]["seed"] == 1024
    if prompt_ids is None:
        assert "prompt_token_ids" not in record
    else:
        assert record["prompt_token_ids"] == prompt_ids


@pytest.mark.parametrize("defect", ["missing", "boolean", "negative", "length", "decoded", "prompt_ids"])
def test_ordinary_collection_rejects_missing_or_inconsistent_id_evidence(monkeypatch, defect):
    request = {"id": "ordinary", "prompt": "hello", "temperature": 0.0}
    payload = compare_tool.build_completion_payload(request, "glm-5.1")
    choice = {
        "index": 0,
        "finish_reason": "length",
        "token_ids": [94],
        "logprobs": {"tokens": ["token_id:94"], "token_logprobs": [-1.0]},
    }
    if defect == "missing":
        del choice["token_ids"]
    elif defect == "boolean":
        choice["token_ids"] = [True]
    elif defect == "negative":
        choice["token_ids"] = [-1]
    elif defect == "length":
        choice["token_ids"] = [94, 95]
    elif defect == "decoded":
        choice["logprobs"]["tokens"] = [""]
    else:
        choice["prompt_token_ids"] = "hello"
    monkeypatch.setattr(compare_tool, "post_completion", lambda *_: {"choices": [choice]})

    record = compare_tool.collect_one(request, payload, "mrv1", "unused", 1)

    assert not record["parsed_ok"] and "token_ids" in record["error"]
    assert "prompt_token_ids" not in record


@pytest.mark.parametrize("backend", ["baseline", "candidate"])
def test_current_comparison_labels_do_not_require_a_runner_switch(monkeypatch, backend):
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert compare_tool.check_backend_env(backend) is None
    monkeypatch.setenv(ENV_VAR, "unrelated inherited value")
    assert compare_tool.check_backend_env(backend) is None


def test_current_comparison_pair_reports_its_actual_labels(tmp_path):
    left, right = write_pair(
        tmp_path,
        [make_record("p1", ["a", "b"], backend="baseline")],
        [make_record("p1", ["a", "b"], backend="candidate")],
    )
    code, report = run_compare(tmp_path, left, right)
    assert code == compare_tool.EXIT_OK
    assert "BASELINE vs CANDIDATE" in report
    assert "MRV1" not in report and "MRV2" not in report
    result = compare_tool.compare_files(left, right, thresholds=compare_tool.Thresholds(min_comparable_positions=0))
    data = compare_tool.report_to_dict(result, compare_tool.summarize(result))
    assert (data["backend_a"], data["backend_b"]) == ("baseline", "candidate")


@pytest.mark.parametrize(
    "left_label,right_label",
    [
        ("candidate", "baseline"),
        ("baseline", "baseline"),
        ("mrv1", "candidate"),
        ("baseline", "mrv2"),
    ],
)
def test_comparison_rejects_swapped_or_mixed_modes(tmp_path, left_label, right_label):
    left, right = write_pair(
        tmp_path,
        [make_record("p1", ["a"], backend=left_label)],
        [make_record("p1", ["a"], backend=right_label)],
    )
    code, report = run_compare(tmp_path, left, right)
    assert code == compare_tool.EXIT_MISMATCH
    assert "expected backend" in report


def test_one_archive_cannot_mix_historical_and_current_labels(tmp_path):
    left, right = write_pair(
        tmp_path,
        [make_record("p1", ["a"], backend="mrv1"), make_record("p2", ["b"], backend="baseline")],
        [make_record("p1", ["a"], backend="mrv2"), make_record("p2", ["b"], backend="candidate")],
    )
    code, report = run_compare(tmp_path, left, right)
    assert code == compare_tool.EXIT_MISMATCH
    assert "mixed comparison legs are invalid" in report


def test_current_collector_writes_its_label_without_runner_env(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    prompts = write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p1", "prompt": "hello"}])
    monkeypatch.setattr(
        compare_tool,
        "collect_one",
        lambda request, payload, backend, url, timeout: make_record(request["id"], ["a"], backend=backend),
    )
    out = tmp_path / "baseline.jsonl"
    assert (
        compare_tool.main(
            [
                "collect",
                "--backend",
                "baseline",
                "--model",
                "current-model",
                "--requests",
                str(prompts),
                "--out",
                str(out),
            ]
        )
        == compare_tool.EXIT_OK
    )
    assert json.loads(out.read_text())["backend"] == "baseline"

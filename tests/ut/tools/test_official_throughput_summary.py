# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Incremental publication and shell integration without a server or NPU."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tests.ut.tools.test_vq2a8_throughput_benchmark import startup_record
from tools.tests import official_throughput_summary as summary

REPO_ROOT = Path(__file__).resolve().parents[3]


def initialize(run_dir, expected_points=2):
    return summary.initialize_summary(
        run_dir,
        model_path="/models/original-0731",
        model_name="baseline",
        mode="tp4",
        group="pc0",
        expected_points=expected_points,
    )


def write_point(run_dir, concurrency=1, repeat=1):
    arguments = {
        "case": "4k-2k-p0",
        "concurrency": concurrency,
        "repeat": repeat,
        "seed": 123,
        "num_prompts": 4 * concurrency,
        "input_tokens": 4096,
        "output_tokens": 2048,
        "prefix_tokens": 0,
    }
    count = arguments["num_prompts"]
    result = {
        "completed": count,
        "failed": 0,
        "input_lens": [4096] * count,
        "output_lens": [2048] * count,
        "total_input_tokens": count * 4096,
        "total_output_tokens": count * 2048,
        "duration": 4.0,
        "output_throughput": count * 2048 / 4,
        "request_throughput": count / 4,
        "errors": [""] * count,
        "generated_texts": ["Not copied into the summary"] * count,
        **{
            f"{statistic}_{metric}_ms": 1.0
            for metric in ("ttft", "tpot", "itl", "e2el")
            for statistic in ("mean", "median", "std", "p50", "p90", "p95", "p99")
        },
    }
    directory = run_dir / f"4k-2k-p0_c{concurrency}_r{repeat}"
    directory.mkdir(exist_ok=True)
    result_path = directory / "result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    return arguments, result_path, result


def test_summary_is_available_after_each_point_and_completes_only_when_all_points_finish(tmp_path):
    initialize(tmp_path)
    path = tmp_path / "summary.json"
    assert json.loads(path.read_text())["completed_points"] == 0
    first, result_path, _ = write_point(tmp_path)
    # A warmup beside the formal result must not become another summary row.
    (result_path.parent / "warm-rank0.json").write_text('{"completed": 1}')
    summary.update_summary(tmp_path, **first)
    partial = json.loads(path.read_text())
    assert partial["completed_points"] == 1 and partial["complete"] is False
    assert partial["model_path"] == "/models/original-0731"
    assert partial["mode"] == "tp4" and partial["group"] == "pc0"
    row = partial["runs"][0]
    assert row["output_throughput"] == 2048 and row["qps"] == 1
    assert row["p95_ttft_ms"] == 1 and row["p90_e2el_ms"] == 1
    assert row["result_file"] == "4k-2k-p0_c1_r1/result.json"
    assert "generated_texts" not in row and "input_lens" not in row

    second, _, _ = write_point(tmp_path, concurrency=2)
    summary.update_summary(tmp_path, **second)
    finished = json.loads(path.read_text())
    assert finished["completed_points"] == finished["expected_points"] == 2
    assert finished["complete"] is True
    assert [row["concurrency"] for row in finished["runs"]] == [1, 2]


def test_republishing_a_point_does_not_inflate_progress(tmp_path):
    initialize(tmp_path)
    point, path, raw = write_point(tmp_path)
    summary.update_summary(tmp_path, **point)
    raw.update(duration=8.0, output_throughput=1024, request_throughput=0.5)
    path.write_text(json.dumps(raw))
    published = summary.update_summary(tmp_path, **point)
    assert published["completed_points"] == 1 and published["complete"] is False
    assert published["runs"][0]["output_throughput"] == 1024


def test_failed_point_can_be_replaced_by_a_successful_retry(tmp_path):
    initialize(tmp_path)
    first, _, _ = write_point(tmp_path)
    summary.update_summary(tmp_path, **first)
    second, _, _ = write_point(tmp_path, concurrency=2)
    failed = summary.record_failure(
        tmp_path, **second, stage="benchmark", exit_code=73, log_dir="point", serve_log="server/serve.log"
    )
    assert failed["completed_points"] == failed["failed_points"] == 1
    assert failed["status"] == "failed" and not failed["complete"]
    assert "output_throughput" not in failed["runs"][1]
    finished = summary.update_summary(tmp_path, **second)
    assert finished["complete"] and finished["failed_points"] == 0
    assert len(finished["runs"]) == 2


def test_setup_failure_does_not_invent_an_attempted_point(tmp_path):
    initialize(tmp_path)
    failed = summary.record_failure(
        tmp_path, stage="setup", exit_code=7, log_dir=tmp_path, serve_log="server/serve.log"
    )
    assert failed["runs"] == [] and failed["completed_points"] == 0
    assert failed["status"] == "failed" and not failed["complete"]
    assert failed["failure"]["stage"] == "setup"


@pytest.mark.parametrize("failure", ["failed", "input", "output", "total_input", "latency", "json"])
def test_invalid_second_point_preserves_the_previous_summary(tmp_path, failure):
    initialize(tmp_path)
    first, _, _ = write_point(tmp_path)
    summary.update_summary(tmp_path, **first)
    previous = (tmp_path / "summary.json").read_bytes()
    second, path, raw = write_point(tmp_path, concurrency=2)
    if failure == "failed":
        raw["failed"] = 1
    elif failure == "input":
        raw["input_lens"][0] -= 1
    elif failure == "output":
        raw["output_lens"][0] -= 1
    elif failure == "total_input":
        raw["total_input_tokens"] -= 1
    elif failure == "latency":
        raw["p95_ttft_ms"] = float("nan")
    path.write_text("{" if failure == "json" else json.dumps(raw))
    with pytest.raises(ValueError):
        summary.update_summary(tmp_path, **second)
    assert (tmp_path / "summary.json").read_bytes() == previous


def test_failed_atomic_replace_preserves_a_readable_summary(tmp_path, monkeypatch):
    initialize(tmp_path)
    first, _, _ = write_point(tmp_path)
    summary.update_summary(tmp_path, **first)
    previous = (tmp_path / "summary.json").read_bytes()
    second, _, _ = write_point(tmp_path, concurrency=2)

    def fail_replace(source, destination):
        assert source.name == "summary.tmp" and destination.name == "summary.json"
        raise OSError("Simulated publication failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="publication failure"):
        summary.update_summary(tmp_path, **second)
    assert (tmp_path / "summary.json").read_bytes() == previous
    assert json.loads(previous)["completed_points"] == 1


def test_initialization_cannot_erase_existing_progress(tmp_path):
    initialize(tmp_path)
    first, _, _ = write_point(tmp_path)
    summary.update_summary(tmp_path, **first)
    previous = (tmp_path / "summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        initialize(tmp_path)
    assert (tmp_path / "summary.json").read_bytes() == previous


@pytest.mark.parametrize("expected", [0, -1])
def test_empty_or_negative_plan_is_rejected(tmp_path, expected):
    with pytest.raises(ValueError, match="positive"):
        initialize(tmp_path, expected_points=expected)
    assert not (tmp_path / "summary.json").exists()


def mock_commands(directory):
    # The real shell script and summary CLI run; only external service commands
    # and package collection are replaced. No vLLM/Torch installation is needed.
    scripts = {
        "python": """import os, sys
if sys.argv[1:] == ['-m', 'pip', 'freeze']:
    print('mock-vllm==0.30.0')
else:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
""",
        "readlink": """import sys
from pathlib import Path
assert sys.argv[1] == '-e'
print(Path(sys.argv[2]).resolve(strict=True))
""",
        "curl": """import json, os, sys
url = sys.argv[-1]
if url.endswith('/v1/models'):
    print(json.dumps({'data': [{'id': os.environ['MOCK_MODEL_NAME'], 'root': os.environ['MOCK_MODEL_PATH']}]}))
elif url.endswith('/reset_prefix_cache'):
    print('{"success": true}')
elif url.endswith('/metrics'):
    print('# mock metrics')
else:
    print('{}')
""",
        "vllm": """import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if args == ['--version']:
    print('0.30.0')
    sys.exit(0)
assert args[:2] == ['bench', 'serve']
def value(flag):
    return args[args.index(flag) + 1]
directory = Path(value('--result-dir'))
formal = value('--result-filename') == 'result.json'
failure = os.environ.get('MOCK_FAILURE', 'none')
if not formal and '_c2_' in directory.name and failure == 'warmup':
    sys.exit(73)
if formal and value('--max-concurrency') == '2':
    previous = json.loads((directory.parent / 'summary.json').read_text())
    assert previous['completed_points'] == 1 and previous['complete'] is False
    assert previous['runs'][0]['concurrency'] == 1
    if failure == 'benchmark':
        sys.exit(73)
n = int(value('--num-prompts'))
i = int(value('--prefix-repetition-prefix-len')) + int(value('--prefix-repetition-suffix-len'))
o = int(value('--prefix-repetition-output-len'))
result = dict(completed=n, failed=0, input_lens=[i]*n, output_lens=[o]*n,
              total_input_tokens=n*i, total_output_tokens=n*o, duration=float(n),
              output_throughput=float(o), request_throughput=1.0, errors=['']*n)
if formal and value('--max-concurrency') == '2' and failure == 'invalid':
    result['failed'] = 1
for metric in ('ttft', 'tpot', 'itl', 'e2el'):
    for statistic in ('mean', 'p50', 'p90', 'p95', 'p99'):
        result[f'{statistic}_{metric}_ms'] = 1.0
(directory / value('--result-filename')).write_text(json.dumps(result))
""",
    }
    directory.mkdir()
    for name, code in scripts.items():
        path = directory / name
        path.write_text(f"#!{sys.executable}\n{code}")
        path.chmod(0o755)


@pytest.mark.parametrize("model,case_filter", [("dsv4", None), ("vq2a8", None), ("vq2a8", "16k-1k-p0")])
@pytest.mark.parametrize("failure", ["none", "benchmark", "warmup", "invalid"])
def test_shell_publishes_before_the_next_point_and_preserves_progress_on_failure(tmp_path, model, case_filter, failure):
    binary_dir = tmp_path / "bin"
    mock_commands(binary_dir)
    source = (REPO_ROOT / f"run_official_{model}_throughput.sh").read_text()
    model_path = source.split("\nMODEL_PATH=", 1)[1].splitlines()[0]
    model_name = "vq2a8" if model == "vq2a8" else "deepseek-v4-flash-0731"
    source = source.replace("cd /home/g00872988/vllm-ascend-vq2a8", f"cd {shlex.quote(str(REPO_ROOT))}")
    if model == "vq2a8":
        server_dir = tmp_path / "server"
        server_dir.mkdir()
        record = startup_record()
        record.update(
            model_path=model_path,
            port=8003,
            serving_config={
                "tensor_parallel_size": 4,
                "data_parallel_size": 1,
                "expert_parallel_size": 4,
                "max_num_seqs": 64,
                "max_num_batched_tokens": 8192,
                "max_model_len": 136192,
                "block_size": 32,
                "enable_prefix_caching": case_filter is None,
                "enable_log_stats": True,
            },
        )
        (server_dir / "service-runtime.json").write_text(json.dumps(record))
        source = source.replace(
            'SERVE_LINK="$PWD/benchmark-results/batch-throughput/current-native-tp4-8003"',
            f"SERVE_LINK={shlex.quote(str(server_dir))}",
        )
    script = tmp_path / "client.sh"
    script.write_text(source)
    environment = {
        key: value for key, value in os.environ.items() if key not in {"NUM_PROMPTS", "MODEL_NAME", "BASE_URL"}
    }
    environment.update(
        PATH=f"{binary_dir}{os.pathsep}{os.environ['PATH']}",
        RESULT_ROOT=str(tmp_path / "results"),
        GROUP="pc0" if case_filter else "pc90",
        CONCURRENCIES="1 2",
        REPEATS="1",
        MOCK_MODEL_NAME=model_name,
        MOCK_MODEL_PATH=model_path,
        MOCK_FAILURE=failure,
    )
    arguments = ["--cases", case_filter] if case_filter else []
    process = subprocess.run(["bash", str(script), *arguments], env=environment, capture_output=True, text=True, timeout=60)
    stop_second = failure != "none"
    expected_code = 1 if failure == "invalid" else 73 if stop_second else 0
    assert process.returncode == expected_code, process.stdout + process.stderr
    paths = list((tmp_path / "results").rglob("summary.json"))
    assert len(paths) == 1
    report = json.loads(paths[0].read_text())
    assert report["expected_points"] == 2
    assert report["completed_points"] == (1 if stop_second else 2)
    assert report["complete"] is not stop_second
    assert report["model_path"] == model_path and report["model_name"] == model_name
    assert [row["num_prompts"] for row in report["runs"]] == ([4] if stop_second and model == "dsv4" else [4, 8])
    if case_filter:
        assert all(row["case"] == case_filter and row["input_tokens"] == 16384 for row in report["runs"])
    if stop_second and model == "vq2a8":
        row = report["runs"][-1]
        assert row["status"] == "failed" and report["failed_points"] == 1
        assert row["failure"]["stage"] == {"benchmark": "benchmark", "warmup": "warmup_rank0", "invalid": "validate_result"}[failure]
        assert row["failure"]["exit_code"] == expected_code
        assert row["failure"]["serve_log"] == str(server_dir / "serve.log")


@pytest.mark.parametrize("cases", [[], ["128k-1k-p90"], ["16k-1k-p0", "16k-1k-p0"], ["4k-2k-p0 16k-1k-p0"], ["unknown"]])
def test_case_filter_rejects_invalid_selection_before_creating_results(tmp_path, cases):
    source = (REPO_ROOT / "run_official_vq2a8_throughput.sh").read_text()
    source = source.replace("cd /home/g00872988/vllm-ascend-vq2a8", f"cd {shlex.quote(str(REPO_ROOT))}")
    script = tmp_path / "client.sh"
    script.write_text(source)
    process = subprocess.run(
        ["bash", str(script), "--cases", *cases],
        env={**os.environ, "GROUP": "pc0", "RESULT_ROOT": str(tmp_path / "results")},
        capture_output=True, text=True, timeout=10,
    )
    assert process.returncode == 2
    assert not (tmp_path / "results").exists()


def test_shell_records_setup_failure_before_any_point(tmp_path):
    binary_dir = tmp_path / "bin"
    mock_commands(binary_dir)
    source = (REPO_ROOT / "run_official_vq2a8_throughput.sh").read_text()
    source = source.replace("cd /home/g00872988/vllm-ascend-vq2a8", f"cd {shlex.quote(str(REPO_ROOT))}")
    missing_server = tmp_path / "missing-server"
    source = source.replace(
        'SERVE_LINK="$PWD/benchmark-results/batch-throughput/current-native-tp4-8003"',
        f"SERVE_LINK={shlex.quote(str(missing_server))}",
    )
    script = tmp_path / "client.sh"
    script.write_text(source)
    process = subprocess.run(
        ["bash", str(script), "--cases", "16k-1k-p0"],
        env={**os.environ, "PATH": f"{binary_dir}{os.pathsep}{os.environ['PATH']}",
             "GROUP": "pc0", "RESULT_ROOT": str(tmp_path / "results"), "CONCURRENCIES": "2"},
        capture_output=True, text=True, timeout=30,
    )
    assert process.returncode != 0
    report = json.loads(next((tmp_path / "results").rglob("summary.json")).read_text())
    assert report["status"] == "failed", process.stdout + process.stderr
    assert report["runs"] == [] and report["completed_points"] == 0
    assert report["failure"]["stage"] == "setup"
    assert report["failure"]["serve_log"] == str(missing_server / "serve.log")

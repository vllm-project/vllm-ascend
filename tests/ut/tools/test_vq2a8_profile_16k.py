# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the profiling shell workflow without vLLM, HTTP or NPU hardware."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tests.ut.tools.test_official_throughput_summary import mock_commands
from tests.ut.tools.test_vq2a8_throughput_benchmark import startup_record

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def profile_client(tmp_path):
    source = (REPO_ROOT / "tools/run_vq2a8_profile_16k.sh").read_text()
    model_path = source.split("\nMODEL_PATH=", 1)[1].splitlines()[0]
    source = source.replace("cd /home/g00872988/vllm-ascend-vq2a8", f"cd {shlex.quote(str(REPO_ROOT))}")
    script = tmp_path / "client.sh"
    script.write_text(source)
    root = tmp_path / "profiles"
    server = root / "server"
    server.mkdir(parents=True)
    (root / "current-tp4-8003").symlink_to(server, target_is_directory=True)
    # Previous captures must not make a new, incomplete capture appear complete.
    for rank in range(4):
        old = server / "traces" / f"old_rank{rank}_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
        old.mkdir(parents=True)
        (old / "trace_view.json").write_text("{}")
    record = startup_record()
    record.update(
        model_path=model_path,
        port=8003,
        serving_config={
            "tensor_parallel_size": 4,
            "data_parallel_size": 1,
            "expert_parallel_size": 4,
            "max_num_batched_tokens": 8192,
            "max_num_seqs": 64,
            "max_model_len": 136192,
            "enable_prefix_caching": False,
            "block_size": 32,
        },
    )
    (server / "service-runtime.json").write_text(json.dumps(record))
    binaries = tmp_path / "bin"
    mock_commands(binaries)
    replacements = {
        "flock": """import fcntl, sys
fcntl.flock(int(sys.argv[-1]), fcntl.LOCK_EX | fcntl.LOCK_NB)
""",
        "curl": """import json, os, sys
from pathlib import Path
endpoint = sys.argv[-1].rsplit('/', 1)[-1]
with open(os.environ['MOCK_EVENTS'], 'a') as stream:
    stream.write(endpoint + '\\n')
if endpoint == 'models':
    print(json.dumps({'data': [{'id': 'vq2a8', 'root': os.environ['MOCK_MODEL_PATH']}]}))
elif endpoint == 'start_profile':
    if os.environ.get('MOCK_FAILURE') == 'start':
        sys.exit(22)
elif endpoint == 'stop_profile':
    if os.environ.get('MOCK_FAILURE') == 'stop':
        sys.exit(22)
    count = 2 if os.environ.get('MOCK_FAILURE') == 'missing_traces' else 4
    for rank in range(count):
        directory = Path(os.environ['MOCK_SERVER']) / 'traces' / f'new_rank{rank}_ascend_pt' / 'ASCEND_PROFILER_OUTPUT'
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'trace_view.json').write_text('{}')
else:
    print('{}')
""",
        "vllm": """import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert args[:2] == ['bench', 'serve']
def value(flag):
    return args[args.index(flag) + 1]
directory = Path(value('--result-dir'))
phase = 'warmup' if directory.name == 'warmup' else ('unprofiled' if 'unprofiled' in directory.name else 'profiled')
with open(os.environ['MOCK_EVENTS'], 'a') as stream:
    stream.write(phase + '\\n')
assert value('--prefix-repetition-prefix-len') == '0'
assert value('--prefix-repetition-suffix-len') == '16384'
assert value('--prefix-repetition-output-len') == '10'
assert value('--num-warmups') == value('--ready-check-timeout-sec') == '0'
assert '--ignore-eos' in args and '--profile' not in args
count = int(value('--num-prompts'))
concurrency = int(value('--max-concurrency'))
assert count == (4 * concurrency if phase == 'unprofiled' else concurrency)
if phase == 'profiled':
    summary = json.loads((directory.parent / 'summary.json').read_text())
    assert summary['completed_points'] == 1 and summary['complete'] is False
    assert summary['runs'][0]['case'] == '16k-10-p0-unprofiled'
    if os.environ.get('MOCK_FAILURE') == 'request':
        sys.exit(73)
result = dict(completed=count, failed=0, input_lens=[16384]*count, output_lens=[10]*count,
              total_input_tokens=count*16384, total_output_tokens=count*10, duration=float(count),
              output_throughput=10.0, request_throughput=1.0, errors=['']*count)
if os.environ.get('MOCK_FAILURE') == phase:
    result['output_lens'][0] = 9
for metric in ('ttft', 'tpot', 'itl', 'e2el'):
    for statistic in ('mean', 'p50', 'p90', 'p95', 'p99'):
        result[f'{statistic}_{metric}_ms'] = 1.0
(directory / 'result.json').write_text(json.dumps(result))
""",
    }
    for name, code in replacements.items():
        path = binaries / name
        path.write_text(f"#!{sys.executable}\n{code}")
        path.chmod(0o755)
    environment = dict(
        os.environ,
        PATH=f"{binaries}{os.pathsep}{os.environ['PATH']}",
        PROFILE_ROOT=str(root),
        CONCURRENCY="2",
        MOCK_MODEL_PATH=model_path,
        MOCK_SERVER=str(server),
        MOCK_EVENTS=str(tmp_path / "events"),
        MOCK_FAILURE="",
    )

    def run(**overrides):
        result = subprocess.run(
            ["bash", str(script), "run"],
            env={**environment, **overrides},
            capture_output=True,
            text=True,
            timeout=45,
        )
        events = Path(environment["MOCK_EVENTS"])
        return result, server, events.read_text().splitlines() if events.exists() else []

    return run


def read_summary(server):
    paths = list(server.glob("run-*/summary.json"))
    assert len(paths) == 1
    return paths[0].parent, json.loads(paths[0].read_text())


def test_profiling_window_excludes_warmup_and_reference_and_lists_only_new_traces(profile_client):
    result, server, events = profile_client()
    assert result.returncode == 0, result.stdout + result.stderr
    assert events == [
        "health",
        "models",
        "warmup",
        "unprofiled",
        "metrics",
        "start_profile",
        "profiled",
        "stop_profile",
        "metrics",
    ]
    run_dir, summary = read_summary(server)
    assert summary["complete"] is True and summary["completed_points"] == 2
    assert [row["num_prompts"] for row in summary["runs"]] == [8, 2]
    assert all(row["input_tokens"] == 16384 and row["output_tokens"] == 10 for row in summary["runs"])
    manifest = json.loads((run_dir / "trace-manifest.json").read_text())
    assert manifest["exports_complete"] is True
    assert len(manifest["exported_traces"]) == 4
    assert all("new_rank" in path for path in manifest["exported_traces"])


@pytest.mark.parametrize("failure", ["request", "start", "stop"])
def test_capture_failures_attempt_stop_and_preserve_the_unprofiled_result(profile_client, failure):
    result, server, events = profile_client(MOCK_FAILURE=failure)
    assert result.returncode != 0
    assert events[-1] == "stop_profile"
    _, summary = read_summary(server)
    assert summary["complete"] is False and summary["completed_points"] == 1
    assert summary["runs"][0]["case"] == "16k-10-p0-unprofiled"


@pytest.mark.parametrize("failure", ["warmup", "unprofiled"])
def test_invalid_lengths_abort_before_enabling_profiler(profile_client, failure):
    result, server, events = profile_client(MOCK_FAILURE=failure)
    assert result.returncode != 0
    assert "start_profile" not in events
    _, summary = read_summary(server)
    assert summary["completed_points"] == 0 and summary["complete"] is False


def test_missing_rank_traces_are_not_reported_as_success(profile_client):
    result, server, _ = profile_client(MOCK_FAILURE="missing_traces")
    assert result.returncode != 0
    run_dir, summary = read_summary(server)
    assert summary["complete"] is True  # Requests passed; trace exports are checked separately.
    manifest = json.loads((run_dir / "trace-manifest.json").read_text())
    assert manifest["exports_complete"] is False
    assert len(manifest["exported_traces"]) == 2


@pytest.mark.parametrize("concurrency", ["0", "65", "1 2", "abc"])
def test_invalid_concurrency_is_rejected_before_sending_requests(profile_client, concurrency):
    result, _, events = profile_client(CONCURRENCY=concurrency)
    assert result.returncode == 2 and not events

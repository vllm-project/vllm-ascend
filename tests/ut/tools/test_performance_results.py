# Copyright (c) 2026 vLLM Ascend contributors.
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

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from tools.performance_results import (
    _collapse_run_observations,
    build_report,
    collect_from_github,
    collect_from_local_inputs,
    main,
    normalize_benchmark_result,
    render_markdown,
    select_benchmark_artifacts,
)


def _sample_result(model: str = "Qwen/Qwen3-8B", output_tps: float = 123.4) -> dict:
    return {
        "model_name": model,
        "hardware": "A2",
        "dtype": "w8a8",
        "feature": ["expert_parallel", "aclgraph"],
        "vllm_version": "0.19.0",
        "vllm_ascend_version": "abc1234",
        "tasks": [
            {
                "name": "gsm8k",
                "metrics": {
                    "Output_Token_Throughput(OTT)": output_tps,
                    "Input_Token_Throughput(ITT)": 456.7,
                },
                "test_input": {
                    "num_prompts": 256,
                    "max_out_len": 1500,
                    "batch_size": 64,
                    "request_rate": 0,
                },
                "target": {"baseline": 100.0, "threshold": 0.97},
                "pass_fail": "pass",
            }
        ],
        "serve_cmd": {"mix": "vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2"},
        "environment": {"OMP_NUM_THREADS": "1"},
        "pass_fail": "pass",
    }


def _result_zip_bytes(result: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("benchmark_results/nightly-a2.json", json.dumps(result))
    return buffer.getvalue()


def _observations_for_result(result: dict, run_id: int) -> list[dict]:
    source = {
        "repository": "vllm-project/vllm-ascend",
        "workflow_name": "Nightly-A2",
        "workflow_path": ".github/workflows/schedule_nightly_test_a2.yaml",
        "run_id": run_id,
        "run_attempt": 1,
        "run_created_at": "",
        "run_conclusion": "success",
        "run_url": f"https://github.com/vllm-project/vllm-ascend/actions/runs/{run_id}",
        "artifact_id": run_id,
        "artifact_name": "nightly-a2",
        "artifact_created_at": "",
        "file": "benchmark_results/nightly-a2.json",
    }
    return normalize_benchmark_result(result, source)


def _write_result_zip(path: Path, result: dict) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("benchmark_results/nightly-a2.json", json.dumps(result))
        archive.writestr("benchmark_results/README.txt", "not json")


def test_select_benchmark_artifacts_prefers_merged_and_falls_back():
    artifacts = [
        {"name": "single-node-a2-ascend-logs"},
        {"name": "nightly-test-benchmark-results-case-1"},
        {"name": "nightly-a2"},
        {"name": "aisbench-outputs-case-1"},
    ]

    selected = select_benchmark_artifacts(artifacts)

    assert [artifact["name"] for artifact in selected] == ["nightly-a2"]


def test_select_benchmark_artifacts_falls_back_to_individual_results():
    artifacts = [
        {"name": "single-node-a2-ascend-logs"},
        {"name": "nightly-test-benchmark-results-case-1"},
        {"name": "nightly-test-benchmark-results-case-2"},
    ]

    selected = select_benchmark_artifacts(artifacts)

    assert [artifact["name"] for artifact in selected] == [
        "nightly-test-benchmark-results-case-1",
        "nightly-test-benchmark-results-case-2",
    ]


def test_select_benchmark_artifacts_ignores_expired_artifacts():
    artifacts = [
        {"name": "nightly-a2", "expired": True},
        {"name": "nightly-test-benchmark-results-case-1", "expired": False},
    ]

    selected = select_benchmark_artifacts(artifacts)

    assert [artifact["name"] for artifact in selected] == ["nightly-test-benchmark-results-case-1"]


def test_collect_from_github_skips_runs_without_benchmark_artifacts():
    class FakeClient:
        repository = "vllm-project/vllm-ascend"

        def list_workflow_runs(self, workflow: str, limit: int) -> list[dict]:
            return [
                {"id": 2, "name": "Nightly-A2", "run_attempt": 1, "created_at": "2026-12-29T00:00:00Z"},
                {"id": 1, "name": "Nightly-A2", "run_attempt": 1, "created_at": "2026-12-28T00:00:00Z"},
            ][:limit]

        def list_artifacts(self, run_id: int) -> list[dict]:
            if run_id == 1:
                return [{"id": 100, "name": "nightly-a2", "created_at": "2026-12-28T01:00:00Z"}]
            return []

        def download_artifact(self, artifact_id: int) -> bytes:
            assert artifact_id == 100
            return _result_zip_bytes(_sample_result())

    observations = collect_from_github(
        FakeClient(),
        workflows=["schedule_nightly_test_a2.yaml"],
        run_ids=[],
        runs_per_workflow=1,
        max_artifacts_per_run=10,
    )

    assert len(observations) == 1
    assert observations[0]["source"]["run_id"] == 1


def test_collect_from_github_skips_pr_runs_by_default():
    class FakeClient:
        repository = "vllm-project/vllm-ascend"

        def list_workflow_runs(self, workflow: str, limit: int) -> list[dict]:
            return [
                {"id": 3, "name": "Nightly-A5 (PR) 123", "run_attempt": 1, "created_at": "2026-12-29T00:00:00Z"},
                {"id": 2, "name": "Nightly-A5 (Daily)", "run_attempt": 1, "created_at": "2026-12-28T00:00:00Z"},
            ]

        def list_artifacts(self, run_id: int) -> list[dict]:
            return [{"id": run_id * 100, "name": "nightly-a5", "created_at": "2026-12-28T01:00:00Z"}]

        def download_artifact(self, artifact_id: int) -> bytes:
            return _result_zip_bytes(_sample_result())

    observations = collect_from_github(
        FakeClient(),
        workflows=["schedule_nightly_test_a5.yaml"],
        run_ids=[],
        runs_per_workflow=1,
        max_artifacts_per_run=10,
    )

    assert len(observations) == 1
    assert observations[0]["source"]["run_id"] == 2


def test_collect_from_zip_normalizes_benchmark_result(tmp_path: Path):
    artifact = tmp_path / "nightly-a2.zip"
    _write_result_zip(artifact, _sample_result())

    observations = collect_from_local_inputs([artifact])

    assert len(observations) == 1
    observation = observations[0]
    assert observation["model"] == "Qwen/Qwen3-8B"
    assert observation["hardware"] == "A2"
    assert observation["dtype"] == "w8a8"
    assert observation["metrics"]["Output_Token_Throughput(OTT)"] == 123.4
    assert observation["test_input"]["batch_size"] == 64
    assert observation["source"]["file"] == "benchmark_results/nightly-a2.json"
    assert len(observation["workload_signature"]) == 16


def test_normalize_hardware_handles_runner_style_310p_label():
    result = _sample_result()
    result["hardware"] = "linux-aarch64-310p-8"
    observation = _observations_for_result(result, run_id=1)[0]

    assert observation["hardware"] == "310P"
    assert observation["hardware_raw"] == "linux-aarch64-310p-8"


def test_normalize_model_and_task_names_from_local_model_cache():
    result = _sample_result(model="/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4-Flash")
    result["tasks"][0]["name"] = "root/.cache/modelscope/hub/datasets/vllm-ascend/gsm8k_step"

    observation = _observations_for_result(result, run_id=1)[0]

    assert observation["model"] == "deepseek-ai/DeepSeek-V4-Flash"
    assert observation["task"] == "vllm-ascend/gsm8k_step"


def test_collapse_run_observations_prefers_the_newer_artifact():
    older = _observations_for_result(_sample_result(output_tps=100.0), run_id=1)[0]
    newer = _observations_for_result(_sample_result(output_tps=200.0), run_id=1)[0]
    older["source"].update({"artifact_id": 10, "artifact_created_at": "2026-12-28T21:05:38Z"})
    newer["source"].update({"artifact_id": 11, "artifact_created_at": "2026-12-29T00:42:57Z"})

    selected = _collapse_run_observations([older, newer])

    assert len(selected) == 1
    assert selected[0]["source"]["artifact_id"] == 11
    assert selected[0]["metrics"]["Output_Token_Throughput(OTT)"] == 200.0


def test_render_markdown_skips_accuracy_rows_but_json_keeps_them():
    result = _sample_result()
    result["tasks"].append(
        {
            "name": "gpqa",
            "metrics": {"accuracy": 0.91},
            "test_input": {"num_prompts": 32},
            "pass_fail": "pass",
        }
    )
    observations = _observations_for_result(result, run_id=1)
    report = build_report(observations)
    markdown = render_markdown(report)

    assert report["observation_count"] == 2
    assert {item["case_type"] for item in report["observations"]} == {"performance", "accuracy"}
    assert "gsm8k" in markdown
    assert "gpqa" not in markdown


def test_build_report_keeps_same_workload_from_different_local_artifacts(tmp_path: Path):
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    _write_result_zip(first, _sample_result(output_tps=100.0))
    _write_result_zip(second, _sample_result(output_tps=200.0))

    observations = collect_from_local_inputs([first, second])
    report = build_report(observations)

    assert len(observations) == 2
    assert report["observation_count"] == 2


def test_workload_signature_ignores_ephemeral_ports_and_tracks_batch_size():
    first = _sample_result()
    second = _sample_result()
    first["serve_cmd"] = {"mix": "vllm serve Qwen/Qwen3-8B --port 12345 --tensor-parallel-size 2"}
    second["serve_cmd"] = {"mix": "vllm serve Qwen/Qwen3-8B --port 54321 --tensor-parallel-size 2"}

    first_observation = _observations_for_result(first, run_id=1)[0]
    second_observation = _observations_for_result(second, run_id=2)[0]
    second["tasks"][0]["test_input"]["batch_size"] = 128
    changed_observation = _observations_for_result(second, run_id=3)[0]

    assert first_observation["workload_signature"] == second_observation["workload_signature"]
    assert changed_observation["workload_signature"] != first_observation["workload_signature"]


def test_render_markdown_uses_latest_observation_for_workload():
    older = _observations_for_result(_sample_result(output_tps=100.0), run_id=1)
    newer = _observations_for_result(_sample_result(output_tps=200.0), run_id=2)
    older[0]["source"]["run_created_at"] = "2026-12-28T00:00:00Z"
    newer[0]["source"]["run_created_at"] = "2026-12-29T00:00:00Z"

    report = build_report([older[0], newer[0]], repository="vllm-project/vllm-ascend")
    markdown = render_markdown(report)

    assert report["observation_count"] == 2
    assert "200.00" in markdown
    assert "100.00" not in markdown
    assert "run 2" in markdown


def test_cli_writes_latest_json_and_markdown(tmp_path: Path):
    source = tmp_path / "benchmark.json"
    source.write_text(json.dumps(_sample_result()), encoding="utf-8")
    output_dir = tmp_path / "out"

    exit_code = main(["--input", str(source), "--output-dir", str(output_dir)])

    assert exit_code == 0
    payload = json.loads((output_dir / "latest.json").read_text(encoding="utf-8"))
    markdown = (output_dir / "latest.md").read_text(encoding="utf-8")
    assert payload["observation_count"] == 1
    assert payload["observations"][0]["model"] == "Qwen/Qwen3-8B"
    assert "Qwen/Qwen3-8B" in markdown
    assert "123.40" in markdown

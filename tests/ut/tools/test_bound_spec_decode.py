# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests

from tests.e2e.common import single_node
from tests.e2e.nightly.scripts import result_postprocess
from tools import aisbench
from tools.spec_decode_metrics import MetricsEndpoint


def _write_config(work_dir: Path) -> Path:
    config = {
        "test_cases": [
            {
                "name": "bound-accuracy",
                "model": "test-model",
                "envs": {},
                "server_cmd": ["--speculative-config", '{"num_speculative_tokens": 2}'],
                "test_content": ["spec_decode_acceptance"],
                "acceptance_rate": {"benchmark": "acc", "baseline": [0.8, 0.6], "tolerance": 0.05},
                "benchmarks": {
                    "acc": {
                        "case_type": "accuracy",
                        "dataset_path_local": str(work_dir),
                        "model_path": str(work_dir),
                        "request_conf": "test-request",
                        "dataset_conf": "gsm8k/test",
                        "max_out_len": 128,
                        "batch_size": 1,
                        "baseline": 0.8,
                        "threshold": 0.05,
                    }
                },
            }
        ]
    }
    path = work_dir / "case.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _load_runner():
    path = Path(single_node.__file__).with_name("test_single_node.py")
    spec = spec_from_file_location("single_node_benchmark_harness", path)
    assert spec is not None and spec.loader is not None
    harness = module_from_spec(spec)
    # The harness imports NPU server fixtures even when only its benchmark path runs.
    with patch.dict(
        sys.modules,
        {
            "vllm": SimpleNamespace(__version__="test"),
            "vllm.utils.network_utils": SimpleNamespace(get_open_port=lambda: 8000),
            "tests.e2e.conftest": Mock(),
            "tests.e2e.common.single_node.kv_pool_runtime": Mock(),
        },
    ):
        spec.loader.exec_module(harness)
    return harness._run_benchmarks_and_spec_decode, harness.configs[0]


def _metrics_response(drafts: int, pos0: int, pos1: int) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response._content = (
        f"vllm:spec_decode_num_drafts {drafts}\n"
        f'vllm:spec_decode_num_accepted_tokens_per_pos{{position="0"}} {pos0}\n'
        f'vllm:spec_decode_num_accepted_tokens_per_pos{{position="1"}} {pos1}\n'
    ).encode()
    return response


def _stub_external_services(monkeypatch, work_dir, score, pos1_rate):
    # The stand-in CLI emits an AISBench result file for the real runner to parse and verify.
    cli = work_dir / "fake_aisbench.py"
    cli.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "result = Path(sys.argv[sys.argv.index('--work-dir') + 1]) / 'summary.csv'\n"
        f"result.write_text('accuracy\\n{score}\\n', encoding='utf-8')\n"
        "print(f'Current exp folder: {result.parent}')\n"
        "print(f'write csv to {result}')\n",
        encoding="utf-8",
    )
    popen = subprocess.Popen

    def launch(command, **kwargs):
        assert command[0] == "ais_bench"
        return popen([sys.executable, str(cli), *command[1:]], **kwargs)

    monkeypatch.setattr(aisbench.subprocess, "Popen", launch)
    monkeypatch.setattr(aisbench.AisbenchRunner, "_init_dataset_conf", lambda self: None)
    monkeypatch.setattr(aisbench.AisbenchRunner, "_init_request_conf", lambda self: None)
    monkeypatch.setattr(result_postprocess, "_load_preset_json", lambda path: None)
    monkeypatch.setattr(requests, "post", Mock())
    monkeypatch.setattr(
        requests,
        "get",
        Mock(side_effect=[_metrics_response(10, 8, 6), _metrics_response(110, 88, 6 + round(100 * pos1_rate))]),
    )


class TestBoundSpecDecode(unittest.TestCase):
    def test_accuracy_and_acceptance_verdicts_and_measurements(self):
        cases = [
            ("low acceptance", 0.82, 0.55, "pass", "fail", "acceptance rate pos1"),
            ("low accuracy", 0.7, 0.6, "fail", "pass", "some aisbench cases failed"),
            ("both pass", 0.9, 0.6, "pass", "pass", None),
        ]
        for scenario, score, pos1_rate, accuracy_status, acceptance_status, failure in cases:
            with (
                self.subTest(scenario=scenario),
                tempfile.TemporaryDirectory() as tmp,
                pytest.MonkeyPatch.context() as monkeypatch,
            ):
                work_dir = Path(tmp)
                monkeypatch.chdir(work_dir)
                monkeypatch.setenv("CONFIG_YAML_PATH", str(_write_config(work_dir)))
                monkeypatch.delenv("BENCHMARK_JOB_NAME", raising=False)
                _stub_external_services(monkeypatch, work_dir, score, pos1_rate)

                run_benchmarks, config = _load_runner()
                run = run_benchmarks(config, MetricsEndpoint("localhost", 8000), 8000)
                if failure is None:
                    asyncio.run(run)
                else:
                    with self.assertRaisesRegex(AssertionError, failure):
                        asyncio.run(run)

                path = work_dir / "benchmark_results" / "bound-accuracy.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(report["pass_fail"], "pass" if failure is None else "fail")
                accuracy = report["tasks"][0]
                self.assertEqual(accuracy["pass_fail"], accuracy_status)
                self.assertEqual(accuracy["metrics"], {"accuracy": score})
                acceptance = report["tasks"][1]
                self.assertEqual(acceptance["pass_fail"], acceptance_status)
                self.assertEqual(
                    acceptance["metrics"],
                    {"acceptance_rate_pos_0": 0.8, "acceptance_rate_pos_1": pos1_rate},
                )

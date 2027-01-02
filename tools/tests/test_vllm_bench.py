# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import json

import pytest

from tools import vllm_bench


@pytest.mark.parametrize("config_key", ["ignore_eos", "ignore-eos"])
@pytest.mark.parametrize("enabled", [True, False])
def test_bench_ignore_eos_is_a_flag(config_key, enabled):
    config = {config_key: enabled, "num_prompts": 10}
    runner = vllm_bench.VllmbenchRunner.__new__(vllm_bench.VllmbenchRunner)
    runner.config = config

    # Match the vLLM bench serve CLI contract for these options.
    parser = argparse.ArgumentParser()
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--num-prompts", type=int)

    for _ in range(2):
        argv: list[str] = []
        runner._concat_config_args(argv)
        args = parser.parse_args(argv)
        assert args.ignore_eos is enabled
        assert args.num_prompts == 10
        assert config == {config_key: enabled, "num_prompts": 10}


@pytest.mark.parametrize(
    "counts, expected_error",
    [
        pytest.param({"completed": 499, "failed": 1}, "1 failed", id="partial-failure"),
        pytest.param({"completed": 499, "failed": "1"}, "1 failed", id="string-failure"),
        pytest.param({"completed": 500, "failed": 0}, None, id="all-completed"),
        pytest.param({"completed": 500, "failed": "0"}, None, id="string-zero"),
        pytest.param({"completed": 500, "failed": None}, None, id="unreported-count"),
        pytest.param({"completed": 500}, None, id="legacy-result"),
        pytest.param({"completed": 500, "failed": 0.5}, "Invalid failed count", id="fractional-count"),
        pytest.param({"completed": 500, "failed": False}, "Invalid failed count", id="boolean-count"),
        pytest.param({"completed": 500, "failed": ""}, "Invalid failed count", id="empty-count"),
    ],
)
def test_bench_checks_failed_requests_even_when_throughput_passes(tmp_path, counts, expected_error):
    result_file = tmp_path / "result.json"
    result_file.write_text(json.dumps({"output_throughput": 1600, **counts}), encoding="utf-8")
    runner = vllm_bench.VllmbenchRunner.__new__(vllm_bench.VllmbenchRunner)
    runner.result_filename = str(result_file)
    runner.baseline = 1514
    runner.threshold = 0.97

    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            runner._performance_verify()
    else:
        runner._performance_verify()
        assert runner.result["completed"] == 500

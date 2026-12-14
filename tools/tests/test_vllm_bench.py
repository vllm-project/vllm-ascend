# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse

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

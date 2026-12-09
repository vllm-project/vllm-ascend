# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest

from tests.e2e.conftest import VllmRunner


def test_tp2_profile_after_rejected_stack_override(monkeypatch, tmp_path):
    # Keep the executor in this process and run its two TP workers in subprocesses.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with VllmRunner(
        "Qwen/Qwen3-0.6B",
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enforce_eager=True,
        max_model_len=64,
        profiler_config={"profiler": "torch", "torch_profiler_dir": str(tmp_path)},
    ) as runner:
        llm = runner.model
        with patch.object(llm.llm_engine.model_executor, "collective_rpc") as dispatch:
            with pytest.raises(ValueError, match=r"profiler_kwargs\.with_stack must be a boolean"):
                llm.start_profile(profiler_kwargs={"with_stack": "false"})
            dispatch.assert_not_called()

        llm.start_profile(profiler_kwargs={"with_stack": False})
        try:
            runner.generate_greedy(["Hello"], max_tokens=1)
        finally:
            llm.stop_profile()

        assert len(list(tmp_path.rglob("operator_details.csv"))) == 2

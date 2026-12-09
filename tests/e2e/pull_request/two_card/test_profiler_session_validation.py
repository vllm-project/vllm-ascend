# SPDX-License-Identifier: Apache-2.0

from tests.e2e.conftest import VllmRunner


def test_tp2_profile_exports_worker_traces(tmp_path):
    with VllmRunner(
        "Qwen/Qwen3-0.6B",
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enforce_eager=True,
        max_model_len=64,
        profiler_config={"profiler": "torch", "torch_profiler_dir": str(tmp_path)},
    ) as runner:
        llm = runner.model
        llm.start_profile(profiler_kwargs={"with_stack": False})
        try:
            runner.generate_greedy(["Hello"], max_tokens=1)
        finally:
            llm.stop_profile()

        assert len(list(tmp_path.rglob("operator_details.csv"))) == 2

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Keep graph execution working when a new process reuses an AOT cache."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

MODEL = "Qwen/Qwen3-0.6B"
STARTUP_TIMEOUT_SECONDS = 600


class AotCacheWorkerExtension:
    def get_aot_cache_test_state(self) -> dict[str, bool | int]:
        # Import in the worker so these counters describe its compilation state.
        import vllm.envs as envs
        from vllm.compilation.counter import compilation_counter

        return {
            "aot_enabled": envs.VLLM_USE_AOT_COMPILE,
            "mega_enabled": envs.VLLM_USE_MEGA_AOT_ARTIFACT,
            "saved": compilation_counter.num_aot_artifacts_saved,
            "loaded": compilation_counter.num_aot_artifacts_loaded,
            "captured": compilation_counter.num_cudagraph_captured,
        }


STARTUP_SCRIPT = textwrap.dedent(
    """
    import json
    import sys
    from pathlib import Path

    from vllm import LLM, SamplingParams

    if __name__ == "__main__":
        llm = LLM(
            model=sys.argv[1],
            dtype="bfloat16",
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=2,
            gpu_memory_utilization=0.3,
            distributed_executor_backend="mp",
            worker_extension_cls=sys.argv[4],
            enforce_eager=False,
            seed=0,
            compilation_config={
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2],
            },
            additional_config={
                "ascend_compilation_config": {"enable_npugraph_ex": json.loads(sys.argv[3])},
            },
        )
        try:
            params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
            outputs = []
            for prompts in (["The capital of France is"], ["Hello", "The future of AI is"]):
                results = llm.generate(prompts, params, use_tqdm=False)
                outputs.append([list(result.outputs[0].token_ids) for result in results])
            state = llm.collective_rpc("get_aot_cache_test_state")
            Path(sys.argv[2]).write_text(json.dumps({"outputs": outputs, "state": state}))
        finally:
            llm.llm_engine.engine_core.shutdown()
    """
)


@pytest.mark.e2e_model(MODEL)
@pytest.mark.parametrize("enable_npugraph_ex", [False, True], ids=["fusion", "npugraph_ex"])
def test_aot_cache_survives_process_restart(tmp_path, enable_npugraph_ex):
    env = {
        **os.environ,
        "VLLM_CACHE_ROOT": str(tmp_path / "cache"),
        "VLLM_DISABLE_COMPILE_CACHE": "0",
        "VLLM_USE_AOT_COMPILE": "1",
        # Exercise the unsupported upstream opt-in even on older Torch builds
        # where it is not yet the default. The Ascend startup patch must win.
        "VLLM_USE_MEGA_AOT_ARTIFACT": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        # Keep RPC serialization restricted even if the parent opted into pickle.
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "0",
    }
    runs = []
    for warm_start in (False, True):
        result_path = tmp_path / f"result-{int(warm_start)}.json"
        # Refuse an unnoticed cache miss or load failure on the second start.
        env["VLLM_FORCE_AOT_LOAD"] = str(int(warm_start))
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                STARTUP_SCRIPT,
                MODEL,
                str(result_path),
                json.dumps(enable_npugraph_ex),
                f"{__name__}.AotCacheWorkerExtension",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=STARTUP_TIMEOUT_SECONDS,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        run = json.loads(result_path.read_text())
        assert run["state"]
        for state in run["state"]:
            assert state["aot_enabled"] and not state["mega_enabled"]
            assert state["captured"] > 0
            assert state["loaded" if warm_start else "saved"] > 0
            if not warm_start:
                assert state["loaded"] == 0
        assert all(len(tokens) == 8 for batch in run["outputs"] for tokens in batch)
        runs.append(run)
    assert runs[0]["outputs"] == runs[1]["outputs"]

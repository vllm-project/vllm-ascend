# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
from pathlib import Path

import pytest
from vllm import SamplingParams
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.parallel_state import get_world_group
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import DPVllmRunner, VllmRunner, wait_until_npu_memory_free


def _static_kernel_capture_state(worker):
    # Load the installed backend in each worker, not the test driver.
    from npugraph_ex._acl_concrete_graph import static_kernel

    manager = worker.model_runner.cudagraph_manager
    install_path = static_kernel._current_install_path
    leases = getattr(static_kernel, "_uninstall_script_locks", None)
    compile_group = worker._static_kernel_compile_group
    return {
        "captured_sizes": sorted({desc.num_tokens for desc in manager.graphs}),
        "breakable": manager.use_breakable_cg,
        "install_path": str(install_path),
        "lease_supported": callable(getattr(static_kernel, "_acquire_uninstall_script_lock", None))
        and leases is not None,
        "holds_lease": any(pid == os.getpid() for pid, _ in (leases or {}).values()),
        "installed_packages": len(static_kernel._installed_run_pkgs),
        "dedicated_group": compile_group is not None and compile_group is not get_world_group().cpu_group,
    }


@wait_until_npu_memory_free(target_free_percentage=0.8)
@pytest.mark.parametrize("batch_enabled", [False, True])
def test_qwen3_tp2_static_kernel_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_enabled: bool):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    prompts = ["The capital of France is"] * 4
    with VllmRunner(
        "Qwen/Qwen3-0.6B",
        tensor_parallel_size=2,
        max_model_len=1024,
        enforce_eager=False,
        compilation_config={
            "mode": CompilationMode.NONE,
            "cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY,
            "cudagraph_capture_sizes": [1, 4, 32],
        },
        additional_config={
            "ascend_compilation_config": {
                "enable_npugraph_ex": False,
                "enable_static_kernel": True,
                "enable_static_kernel_batch": batch_enabled,
                "static_kernel_compile_port": get_open_port() if batch_enabled else None,
                "enable_super_kernel": True,
            }
        },
    ) as runner:
        states = runner.model.collective_rpc(_static_kernel_capture_state)
        assert len(states) == 2
        assert all(state["captured_sizes"] == [1, 4, 32] for state in states)
        assert all(not state["lease_supported"] or state["holds_lease"] for state in states)
        assert all(not state["breakable"] for state in states)
        assert all(state["dedicated_group"] == batch_enabled for state in states)
        install_paths = {Path(state["install_path"]) for state in states}
        assert all(path.is_dir() for path in install_paths)
        if batch_enabled:
            assert len(install_paths) == 1
            assert states[0]["installed_packages"] > 0
            assert states[1]["installed_packages"] == 0, "Only the compile group root should install packages"
        for size in (1, 4):
            outputs = runner.model.generate(prompts[:size], SamplingParams(max_tokens=16, temperature=0))
            assert len(outputs) == size
            assert all(output.outputs[0].text.startswith(" Paris") for output in outputs)
    assert all(not path.exists() for path in install_paths), "Release installations after workers release their graphs"
    package_dirs = {path.parent for path in (tmp_path / "static_kernel_compile_outputs").glob("*/*.run")}
    if batch_enabled:
        assert len(package_dirs) == 1, "All ranks and capture sizes should use one compiler submission"
    else:
        assert len(package_dirs) > 1, "Per-descriptor warmup should use multiple compiler submissions"


@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen3_dp2_static_kernel_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    with DPVllmRunner(
        "Qwen/Qwen3-0.6B",
        data_parallel_size=2,
        tensor_parallel_size=1,
        distributed_executor_backend="mp",
        max_model_len=1024,
        enforce_eager=False,
        compilation_config={
            "mode": CompilationMode.NONE,
            "cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY,
            "cudagraph_capture_sizes": [1, 4, 32],
        },
        additional_config={
            "ascend_compilation_config": {
                "enable_npugraph_ex": False,
                "enable_static_kernel": True,
                "enable_static_kernel_batch": True,
                "static_kernel_compile_port": get_open_port(),
                "enable_super_kernel": True,
            }
        },
    ) as runner:
        outputs = runner.generate(
            ["The capital of France is"] * 4,
            SamplingParams(max_tokens=16, temperature=0),
        )
        assert len(outputs) == 4
        assert all(" Paris" in texts[0] for _, texts in outputs)
    package_dirs = {path.parent for path in (tmp_path / "static_kernel_compile_outputs").glob("*/*.run")}
    assert len(package_dirs) == 1, "All DP replicas should share one compiler submission"

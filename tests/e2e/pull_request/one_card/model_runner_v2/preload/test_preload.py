# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Preload regression tests, grouped into PR and nightly CI targets."""

import gc
import json
import multiprocessing
import tempfile

import pytest
import torch
import torch_npu

from vllm_ascend.model_loader.preload import PRELOAD_REQUIREMENT, preload_supported

from .helpers import (
    MEMORY_DRIFT_LIMIT_BYTES,
    ZERO_COPY_MAX_WEIGHT_FRACTION,
    check_preload_result,
    check_rope_state,
    check_serve_api,
    check_tokens,
    expect_engine_failure,
    free_device_memory,
    ipc_storage_consumer,
    run_engine,
)

RESTART_COUNT = 5
requires_preload = pytest.mark.skipif(not preload_supported(), reason=f"Ascend preload requires {PRELOAD_REQUIREMENT}")


class TestPreloadPR:
    """Basic IPC, model loading, failure handling and public serve API."""

    def test_default_load_format_starts(self, npu_environment, preload_model, tmp_path):
        # Plain serving must start whether or not the installed vLLM supports preload.
        baseline = run_engine(tmp_path, preload_model, "disk-default")
        check_serve_api(tmp_path, preload_model, baseline)

    @pytest.mark.skipif(preload_supported(), reason="Checks the rejection on vLLM without vllm.preload")
    def test_ipc_cache_rejected_on_unsupported_vllm(self, npu_environment, preload_model, tmp_path):
        with tempfile.TemporaryDirectory(prefix="ap-", dir="/tmp") as socket_dir:
            expect_engine_failure(
                tmp_path,
                preload_model,
                "unsupported-vllm",
                "requires a vLLM build that provides vllm.preload",
                mode="zero_copy",
                socket_dir=socket_dir,
            )

    @requires_preload
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_npu_storage_ipc_repeated_consumers(self, dtype):
        from vllm_ascend.model_loader.preload.npu_ipc import NPUStorageEntry

        torch.npu.set_device(0)
        context = multiprocessing.get_context("spawn")
        for _ in range(3):
            tensor = torch.arange(256, dtype=torch.float32).to(dtype).npu()
            expected = tensor.cpu().view(torch.uint8).tolist()
            entry = NPUStorageEntry.from_storage(tensor.untyped_storage())
            parent, child = context.Pipe()
            process = context.Process(target=ipc_storage_consumer, args=(child,))
            process.start()
            child.close()
            try:
                parent.send((entry, expected))
                assert parent.poll(120), "NPU IPC storage consumer timed out"
                assert parent.recv() == "released"
                process.join(30)
                assert process.exitcode == 0
            finally:
                parent.close()
                if process.is_alive():
                    process.terminate()
                    process.join(30)
            torch.npu.synchronize()
            assert bool(torch.all(tensor == 0).item())
            del tensor
            gc.collect()
            torch.npu.empty_cache()

    @requires_preload
    def test_nz_storage_export_fails_explicitly(self):
        from vllm_ascend.model_loader.preload.npu_ipc import check_nd_tensors

        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = True
        layer = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16, device="npu")
        layer.weight.data = torch_npu.npu_format_cast(layer.weight.data, 29)
        with pytest.raises(ValueError, match="ND tensors"):
            check_nd_tensors(layer)

    @requires_preload
    def test_preload_loading(self, preload_baseline, preload_daemon, preload_run):
        baseline = preload_baseline()
        socket_dir = preload_daemon()
        check_preload_result(preload_run("zero_copy", mode="zero_copy", socket_dir=socket_dir), baseline)

    @requires_preload
    @pytest.mark.parametrize("scenario", ["missing_daemon", "dtype_mismatch"])
    @pytest.mark.parametrize("fallback", [False, True], ids=["strict", "fallback"])
    def test_preload_failure_modes(
        self,
        preload_baseline,
        preload_daemon,
        preload_run,
        preload_model,
        tmp_path,
        scenario,
        fallback,
    ):
        dtype = "float16" if scenario == "dtype_mismatch" else "bfloat16"
        baseline = preload_baseline(dtype=dtype) if fallback else None
        # Keep socket paths below AF_UNIX's limit, even with pytest's long node IDs.
        with tempfile.TemporaryDirectory(prefix="ap-", dir="/tmp") as unavailable:
            socket_dir = preload_daemon() if scenario == "dtype_mismatch" else unavailable
            kwargs = dict(mode="zero_copy", dtype=dtype, socket_dir=socket_dir, fallback=fallback)
            if fallback:
                check_tokens(preload_run(scenario, **kwargs), baseline)
            else:
                expected = "WeightCacheKey mismatch" if scenario == "dtype_mismatch" else "did not become ready within"
                expect_engine_failure(tmp_path, preload_model, scenario, expected, **kwargs)

    @requires_preload
    def test_preload_serve(self, preload_baseline, preload_daemon, preload_model, tmp_path):
        baseline = preload_baseline()
        socket_dir = preload_daemon()
        check_serve_api(tmp_path, preload_model, baseline, socket_dir)


@requires_preload
class TestPreloadNightly:
    """Representative graph/YaRN combinations, restarts and NZ compatibility."""

    @pytest.mark.parametrize(
        "dtype,graph",
        [
            pytest.param("bfloat16", True, id="bf16-graph"),
            pytest.param("float16", True, id="fp16-graph"),
        ],
    )
    def test_preload_matrix(self, preload_baseline, preload_daemon, preload_run, dtype, graph):
        baseline = preload_baseline(dtype=dtype, graph=graph)
        socket_dir = preload_daemon(dtype=dtype)
        actual = preload_run("zero_copy", mode="zero_copy", dtype=dtype, graph=graph, socket_dir=socket_dir)
        check_preload_result(actual, baseline)

    def test_preload_repeated_restarts(self, preload_baseline, preload_daemon, preload_run, tmp_path):
        baseline = preload_baseline()
        socket_dir = preload_daemon()
        free_after_restart = []
        for iteration in range(RESTART_COUNT):
            actual = preload_run(f"restart-{iteration}", mode="zero_copy", socket_dir=socket_dir)
            check_tokens(actual, baseline)
            assert actual["worker_memory"][0]["model_memory_usage"] < (
                baseline["worker_memory"][0]["model_memory_usage"] * ZERO_COPY_MAX_WEIGHT_FRACTION
            )
            free_after_restart.append(free_device_memory())
        (tmp_path / "restart-memory.json").write_text(json.dumps(free_after_restart) + "\n")
        assert max(free_after_restart) - min(free_after_restart) <= MEMORY_DRIFT_LIMIT_BYTES, free_after_restart

    def test_disk_nz_loading(self, npu_environment, preload_model, tmp_path):
        run_engine(tmp_path, preload_model, "disk-nz", nz=2)

    def test_preload_yarn(self, preload_baseline, preload_daemon, preload_run, yarn_overrides):
        common = dict(dtype="bfloat16", graph=False, hf_overrides=yarn_overrides)
        baseline = preload_baseline(**common)
        check_rope_state(baseline)
        socket_dir = preload_daemon(dtype="bfloat16", hf_overrides=yarn_overrides)
        actual = preload_run("zero_copy", mode="zero_copy", socket_dir=socket_dir, **common)
        check_rope_state(actual)
        check_tokens(actual, baseline)

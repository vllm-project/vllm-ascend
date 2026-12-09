# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""A5 MRV2 regression; named worker RPCs avoid callable serialization."""

import gc
import json
import os
import time
from functools import wraps
from pathlib import Path
from typing import Any
from weakref import ref

import pytest
import torch
from vllm import LLM, SamplingParams
from vllm.compilation.counter import compilation_counter

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device_allocator.camem import CaMemAllocator

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.SLEEP_GRAPH_REUSE),
    reason="Graph reuse regression requires an A5 NPU",
)


class SleepGraphReuseProbe:
    # vLLM mixes this extension into the actual worker in spawned processes.
    model_runner: Any

    def sleep_graph_reuse_install_probe(self):
        self._sleep_graph_calls = {"capture_model": 0, "run_fullgraph": 0}
        self._count_calls(self.model_runner, "capture_model")
        self._count_calls(self.model_runner.cudagraph_manager, "run_fullgraph")

    def _count_calls(self, owner, method_name):
        method = getattr(type(owner), method_name)
        owner_ref = ref(owner)
        counts = self._sleep_graph_calls

        @wraps(method)
        def count(*args, **kwargs):
            counts[method_name] += 1
            return method(owner_ref(), *args, **kwargs)

        setattr(owner, method_name, count)

    def sleep_graph_reuse_snapshot(self):
        manager = self.model_runner.cudagraph_manager
        graph_allocations = [
            data for data in CaMemAllocator.get_instance().pointer_to_data.values() if data.tag == "cudagraph"
        ]
        return {
            "graphs": [(desc.num_tokens, id(graph)) for desc, graph in manager.graphs.items()],
            "capture_calls": self._sleep_graph_calls["capture_model"],
            "lower_captures": compilation_counter.num_cudagraph_captured,
            "replays": self._sleep_graph_calls["run_fullgraph"],
            "pool_bytes": sum(data.handle[1] for data in graph_allocations),
            "pool_addresses": sorted(data.handle[2] for data in graph_allocations),
            "mapped_bytes": sum(data.handle[1] for data in graph_allocations if not data.is_asleep),
            "backup_bytes": sum(
                data.cpu_backup_tensor.nbytes for data in graph_allocations if data.cpu_backup_tensor is not None
            ),
            "free_bytes": torch.npu.mem_get_info()[0],
        }

    def sleep_graph_reuse_observe_shutdown(self, report_path: str) -> None:
        allocator = CaMemAllocator.get_instance()
        release_pools = type(allocator).release_pools
        allocator_ref = ref(allocator)

        def snapshot(instance):
            allocations = [data for data in instance.pointer_to_data.values() if data.tag == "cudagraph"]
            return {
                "allocations": len(allocations),
                "pool_bytes": sum(data.handle[1] for data in allocations),
                "free_bytes": torch.npu.mem_get_info()[0],
            }

        def observe_release():
            instance = allocator_ref()
            before = snapshot(instance)
            release_pools(instance)
            after = snapshot(instance)
            Path(report_path).write_text(json.dumps({"before": before, "after": after}), encoding="utf-8")

        allocator.release_pools = observe_release


def _generate(model: LLM, size: int, sampling: SamplingParams):
    results = model.generate(["Explain how a computer stores information."] * size, sampling, use_tqdm=False)
    return [tuple(result.outputs[0].token_ids) for result in results]


def _make_model(monkeypatch, *, capture_sizes=(1, 2, 4, 8)):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    # Spawned workers must resolve this module both in the repo and standalone.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return LLM(
        model=os.environ.get("VLLM_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
        dtype="bfloat16",
        enable_sleep_mode=True,
        sleep_mode_offload_cudagraph=True,
        enable_prefix_caching=False,
        max_model_len=4096,
        max_num_seqs=max(capture_sizes),
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.5,
        kv_cache_memory_bytes=512 << 20,
        seed=42,
        worker_extension_cls=f"{__name__}.SleepGraphReuseProbe",
        compilation_config={
            "mode": 3,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": list(capture_sizes),
        },
        additional_config={
            "enable_cpu_binding": False,
            "rl_config": {"enabled": True, "sleep_mode_extra_cleanup": True},
        },
    )


@pytest.mark.parametrize("level", [1, 2])
def test_mrv2_reuses_graphs_after_sleep(monkeypatch, tmp_path, level):
    model = _make_model(monkeypatch)
    sampling = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    engine_core = model.llm_engine.engine_core
    (process,) = engine_core.resources.engine_manager.processes
    report_path = tmp_path / "graph-pool-release.json"

    try:
        model.collective_rpc("sleep_graph_reuse_install_probe")
        baseline = {size: _generate(model, size, sampling) for size in (1, 2, 4, 8)}
        for cycle in range(10):
            before = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            assert sorted(size for size, _ in before["graphs"]) == [1, 2, 4, 8]
            assert before["pool_bytes"] > 0
            model.sleep(level=level)
            asleep = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            assert asleep["mapped_bytes"] == 0 and asleep["backup_bytes"] == before["pool_bytes"]
            assert asleep["free_bytes"] - before["free_bytes"] >= before["pool_bytes"]
            if level == 2:
                model.wake_up(tags=["weights"])
                model.collective_rpc("reload_weights")
                model.wake_up(tags=["kv_cache"])
            else:
                model.wake_up()
            assert {size: _generate(model, size, sampling) for size in baseline} == baseline
            after = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            assert after["graphs"] == before["graphs"]
            assert after["pool_addresses"] == before["pool_addresses"]
            assert after["capture_calls"] == before["capture_calls"]
            assert after["lower_captures"] == before["lower_captures"]
            assert after["replays"] > before["replays"]
            print(
                "SLEEP_GRAPH_REGRESSION", json.dumps({"level": level, "cycle": cycle, "before": before, "after": after})
            )
        model.collective_rpc("sleep_graph_reuse_observe_shutdown", args=(str(report_path),))
    finally:
        # Allow the NPU runtime to finish process teardown after releasing the pools.
        shutdown_start = time.monotonic()
        engine_core.shutdown(timeout=20)
        shutdown_seconds = time.monotonic() - shutdown_start
        del model
        gc.collect()

    release = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    print(
        "SLEEP_GRAPH_SHUTDOWN",
        json.dumps(
            {
                "pid": process.pid,
                "exitcode": process.exitcode,
                "seconds": shutdown_seconds,
                "release": release,
            }
        ),
    )
    assert process.exitcode == 0
    assert release is not None
    assert release["after"]["allocations"] == 0 and release["after"]["pool_bytes"] == 0


def test_mrv2_unsupported_capture_sizes_keep_graphs_resident(monkeypatch):
    model = _make_model(monkeypatch, capture_sizes=(1, 2, 4, 8, 16))
    sampling = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    try:
        model.collective_rpc("sleep_graph_reuse_install_probe")
        baseline = _generate(model, 4, sampling)
        for level in (1, 2):
            before = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            assert before["graphs"] and before["pool_bytes"] == 0
            model.sleep(level=level)
            asleep = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            assert asleep["graphs"] == before["graphs"]
            if level == 2:
                model.wake_up(tags=["weights"])
                model.collective_rpc("reload_weights")
                model.wake_up(tags=["kv_cache"])
            else:
                model.wake_up()
            restored = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            assert restored["graphs"] == before["graphs"]
            assert restored["capture_calls"] == before["capture_calls"]
            assert restored["lower_captures"] == before["lower_captures"]
            assert _generate(model, 4, sampling) == baseline
            assert model.collective_rpc("sleep_graph_reuse_snapshot")[0]["replays"] > before["replays"]
    finally:
        model.llm_engine.engine_core.shutdown()
        del model
        gc.collect()

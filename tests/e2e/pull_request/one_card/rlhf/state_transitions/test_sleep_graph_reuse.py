# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""A5 MRV2 regression; named worker RPCs avoid callable serialization."""

import gc
import json
import os
from functools import wraps
from pathlib import Path
from typing import Any
from weakref import ref

import pytest
import torch
from vllm import LLM, SamplingParams
from vllm.compilation.counter import compilation_counter
from vllm.config import CUDAGraphMode

from vllm_ascend.compilation.acl_graph import _acl_graph_wrappers
from vllm_ascend.device_allocator.camem import CaMemAllocator
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Graph reuse regression requires an A5 NPU",
)


class SleepGraphReuseProbe:
    # vLLM mixes this extension into the actual worker in spawned processes.
    model_runner: Any

    def sleep_graph_reuse_install_probe(self):
        manager = self.model_runner.cudagraph_manager
        manager_ref = ref(manager)
        manager.sleep_graph_replays = {"run_fullgraph": 0, "run_pw_graph": 0}

        def count_replays(method):
            run = getattr(type(manager), method)

            @wraps(run)
            def counted(*args, **kwargs):
                owner = manager_ref()
                assert owner is not None, "The graph manager must be alive during replay"
                result = run(owner, *args, **kwargs)
                owner.sleep_graph_replays[method] += 1
                return result

            return counted

        for method in manager.sleep_graph_replays:
            setattr(manager, method, count_replays(method))

    def sleep_graph_reuse_snapshot(self):
        manager = self.model_runner.cudagraph_manager
        allocator = CaMemAllocator.get_instance()
        graph_allocations = [data for data in allocator.pointer_to_data.values() if data.tag == "cudagraph"]
        pools = allocator.allocator_and_pools["cudagraph"]
        assert len(pools) == 1
        pool, _ = pools[0]
        if manager.use_breakable_cg:
            pieces = [
                replay.__self__
                for entry in manager.breakable_cg_runner.entries.values()
                for replay in entry.capture.segments[::2]
            ]
        else:
            pieces = [
                entry.aclgraph
                for wrapper in list(_acl_graph_wrappers)
                if wrapper.runtime_mode == CUDAGraphMode.PIECEWISE
                for entry in wrapper.concrete_aclgraph_entries.values()
            ]
        # A nonempty pool alone misses partial offload in FULL_AND_PIECEWISE.
        for graph in (*manager.graphs.values(), *pieces):
            assert graph.pool() == pool.id
        return {
            "mode": manager.cudagraph_mode.name,
            "breakable": manager.use_breakable_cg,
            "graphs": [(desc.num_tokens, id(graph)) for desc, graph in manager.graphs.items()],
            "pieces": sorted(id(graph) for graph in pieces),
            "addresses": sorted(ptr for ptr, data in allocator.pointer_to_data.items() if data.tag == "cudagraph"),
            "captures": compilation_counter.num_cudagraph_captured,
            "replays": manager.sleep_graph_replays.copy(),
            "pool_bytes": sum(data.handle[1] for data in graph_allocations),
            "mapped_bytes": sum(data.handle[1] for data in graph_allocations if not data.is_asleep),
            "backup_bytes": sum(
                data.cpu_backup_tensor.nbytes for data in graph_allocations if data.cpu_backup_tensor is not None
            ),
            "free_bytes": torch.npu.mem_get_info()[0],
        }


def _generate(model: LLM, size: int, sampling: SamplingParams):
    # A two-token prompt exercises mixed/prefill graphs even with small capture sizes.
    results = model.generate([{"prompt_token_ids": [123, 456]} for _ in range(size)], sampling, use_tqdm=False)
    return [tuple(result.outputs[0].token_ids) for result in results]


def _make_model(monkeypatch, *, mode="FULL_DECODE_ONLY", breakable=False, capture_sizes=(1, 2, 4, 8)):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1" if breakable else "0")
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
            "cudagraph_mode": mode,
            "cudagraph_capture_sizes": list(capture_sizes),
        },
        additional_config={
            "enable_cpu_binding": False,
            "rl_config": {"enabled": True, "sleep_mode_extra_cleanup": True},
        },
    )


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize(
    "mode,breakable",
    [
        ("FULL_DECODE_ONLY", False),
        ("FULL", False),
        ("PIECEWISE", False),
        ("FULL_AND_PIECEWISE", False),
        ("FULL_AND_PIECEWISE", True),
    ],
)
def test_mrv2_reuses_graphs_after_sleep(monkeypatch, level, mode, breakable):
    model = _make_model(monkeypatch, mode=mode, breakable=breakable)
    sampling = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    try:
        model.collective_rpc("sleep_graph_reuse_install_probe")
        baseline = {size: _generate(model, size, sampling) for size in (1, 2, 4, 8)}
        for cycle in range(2):
            before = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            assert before["mode"] == mode and before["breakable"] == breakable
            if CUDAGraphMode[mode].has_full_cudagraphs():
                assert sorted(size for size, _ in before["graphs"]) == [1, 2, 4, 8]
            if CUDAGraphMode[mode].has_piecewise_cudagraphs():
                assert before["pieces"]
            assert before["mapped_bytes"] == before["pool_bytes"] > 0
            model.sleep(level=level)
            asleep = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
            # Level 2 may discard inactive graph scratch without a host copy.
            assert asleep["pool_bytes"] == before["pool_bytes"]
            assert asleep["mapped_bytes"] == 0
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
            assert after["pieces"] == before["pieces"]
            assert after["addresses"] == before["addresses"]
            assert after["mapped_bytes"] == before["pool_bytes"]
            assert after["captures"] == before["captures"]
            if before["graphs"]:
                assert after["replays"]["run_fullgraph"] > before["replays"]["run_fullgraph"]
            if before["pieces"]:
                assert after["replays"]["run_pw_graph"] > before["replays"]["run_pw_graph"]
            print(
                "SLEEP_GRAPH_REGRESSION",
                json.dumps(
                    {
                        "mode": mode,
                        "breakable": breakable,
                        "level": level,
                        "cycle": cycle,
                        "pieces": len(after["pieces"]),
                        "mapped_bytes": [s["mapped_bytes"] for s in (before, asleep, after)],
                        "backup_bytes": asleep["backup_bytes"],
                        "replays": after["replays"],
                    }
                ),
            )
    finally:
        model.llm_engine.engine_core.shutdown(timeout=20)
        del model
        gc.collect()


def test_mrv2_extended_capture_sizes_use_camem_graph_pool(monkeypatch):
    model = _make_model(monkeypatch, capture_sizes=(1, 2, 4, 8, 16))
    try:
        model.collective_rpc("sleep_graph_reuse_install_probe")
        snapshot = model.collective_rpc("sleep_graph_reuse_snapshot")[0]
        assert sorted(size for size, _ in snapshot["graphs"]) == [1, 2, 4, 8, 16]
        assert snapshot["pool_bytes"] > 0
    finally:
        model.llm_engine.engine_core.shutdown(timeout=20)
        del model
        gc.collect()


@pytest.fixture
def camem_allocator():
    torch.npu.set_device(0)
    allocator = CaMemAllocator.get_instance()
    assert not allocator.pointer_to_data and not allocator.allocator_and_pools
    yield allocator
    if any(data.is_asleep for data in allocator.pointer_to_data.values()):
        allocator.wake_up()
    gc.collect()
    torch.npu.synchronize()
    allocator.release_pools()


@pytest.mark.parametrize("destroy_asleep", [False, True], ids=["awake", "asleep"])
def test_mixed_pools_graph_replay_and_release(camem_allocator, destroy_asleep):
    allocator = camem_allocator
    with allocator.use_memory_pool("weights"):
        x = torch.ones(1 << 20, device="npu")
    with allocator.use_memory_pool("weights"):
        other = torch.full_like(x, 7)
    assert len(allocator.allocator_and_pools["weights"]) == 2
    pointers = (x.data_ptr(), other.data_ptr())
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            warm = x * 2 + other
    torch.npu.current_stream().wait_stream(stream)
    del warm
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with allocator.cudagraph_pool() as pool_id, torch.npu.graph(graph, pool=pool_id, stream=stream):
        const = torch.empty_like(x)
        intermediate = x * 2
        output = intermediate + const
    assert len(allocator.allocator_and_pools["cudagraph"]) == 1
    graph_pointers = (const.data_ptr(), intermediate.data_ptr(), output.data_ptr())
    for cycle in range(10):
        x.fill_(cycle + 1)
        # Replay only reads this graph-pool tensor. A stale backup must fail on the next cycle.
        value = cycle + 3
        const.fill_(value)
        allocator.sleep(offload_tags=("weights", "cudagraph"))
        assert all(data.is_asleep for data in allocator.pointer_to_data.values())
        allocator.wake_up()
        graph.replay()
        torch.npu.synchronize()
        assert (x.data_ptr(), other.data_ptr()) == pointers
        assert (const.data_ptr(), intermediate.data_ptr(), output.data_ptr()) == graph_pointers
        assert torch.equal(output.cpu(), torch.full_like(output, 2 * (cycle + 1) + value, device="cpu"))

    if destroy_asleep:
        allocator.sleep(offload_tags=("weights", "cudagraph"))
    graph.reset()
    del graph, output, intermediate, const
    gc.collect()
    assert "cudagraph" in allocator.allocator_and_pools
    assert len(allocator.allocator_and_pools["weights"]) == 2
    allocator.wake_up(tags=["weights"])
    assert torch.equal(other.cpu(), torch.full_like(other.cpu(), 7))
    del x, other
    gc.collect()
    allocator.release_pools()
    torch.npu.synchronize()
    assert not allocator.pointer_to_data

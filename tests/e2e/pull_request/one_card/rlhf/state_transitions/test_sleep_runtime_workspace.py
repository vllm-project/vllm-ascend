# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Runtime and workspace pool behavior across offline sleep/wake."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from vllm import LLM, SamplingParams

from tests.e2e.common.rlhf.common import MODEL_NAME
from tests.e2e.pull_request.one_card.rlhf.state_transitions.c8_mxfp_camem_helper import (
    run_in_spawned_process,
)

# The offline engine starts a separate core process. Spawn is required for a
# clean process tree on Ascend and for the probe RPCs below.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def _allocator():
    """Return the sleep-mode allocator in the engine-core process."""
    from vllm_ascend.device_allocator.camem import CaMemAllocator

    return CaMemAllocator.get_instance()


def _allocation_for_tensor(allocator, tensor):
    """Find the CaMem allocation backing a tensor."""
    ptr = tensor.data_ptr()
    for allocation_ptr, data in allocator.pointer_to_data.items():
        if allocation_ptr <= ptr < allocation_ptr + data.handle[1]:
            return allocation_ptr, data
    raise AssertionError("tensor was not registered in the sleep-mode allocator")


def _runtime_state(worker):
    """Inspect the runner's own input buffer allocation in the runtime pool."""
    allocator = _allocator()
    tensor = worker.model_runner.input_buffers.input_ids
    ptr, data = _allocation_for_tensor(allocator, tensor)
    backup = data.cpu_backup_tensor
    return {
        "ptr": ptr,
        "tag": data.tag,
        "is_asleep": data.is_asleep,
        "has_backup": backup is not None,
        "backup_bytes": backup.numel() * backup.element_size() if backup is not None else 0,
    }


def _create_workspace_probe(worker):
    """Allocate scratch through the real WorkspaceManager and inspect its tag."""
    from vllm.v1.worker.workspace import current_workspace_manager

    allocator = _allocator()
    manager = current_workspace_manager()
    [view] = manager.get_simultaneous(((256,), torch.int64))
    worker._sleep_workspace_probe = view
    ptr, data = _allocation_for_tensor(allocator, view)
    return {
        "ptr": ptr,
        "tag": data.tag,
        "bytes": view.numel() * view.element_size(),
        "has_backup": data.cpu_backup_tensor is not None,
    }


def _workspace_state(worker):
    """Read the workspace probe's allocator policy."""
    allocator = _allocator()
    view = worker._sleep_workspace_probe
    ptr, data = _allocation_for_tensor(allocator, view)
    return {
        "ptr": ptr,
        "tag": data.tag,
        "is_asleep": data.is_asleep,
        "has_backup": data.cpu_backup_tensor is not None,
    }


def _touch_workspace(worker):
    """Run a device op on the remapped workspace to prove it is usable."""
    worker._sleep_workspace_probe.add_(1)
    return True


def _grow_workspace(worker):
    """Request a larger workspace after wake and verify its tag is preserved."""
    from vllm.v1.worker.workspace import current_workspace_manager

    allocator = _allocator()
    manager = current_workspace_manager()
    [view] = manager.get_simultaneous(((4 << 20,), torch.int64))
    worker._sleep_workspace_probe = view
    ptr, data = _allocation_for_tensor(allocator, view)
    return {
        "ptr": ptr,
        "tag": data.tag,
        "bytes": view.numel() * view.element_size(),
    }


def _check_expandable_pool_config():
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    allocator = _allocator()
    assert "vllm_ascend.patch.worker" not in sys.modules

    def check_settings(rounding_mb):
        settings = torch.npu.memory._snapshot()["allocator_settings"]
        assert settings["expandable_segments"]
        assert settings["max_non_split_rounding_size"] == rounding_mb * (1 << 20)

    check_settings(64)
    default = torch.empty(4 << 20, device="npu", dtype=torch.uint8)
    assert any(
        s["is_expandable"] and s["address"] <= default.data_ptr() < s["address"] + s["total_size"]
        for s in torch.npu.memory_snapshot()
    )

    # The live settings deliberately differ from the startup environment.
    torch.npu.memory._set_allocator_settings("max_non_split_rounding_mb:96")
    with allocator.use_memory_pool("runtime"):
        check_settings(96)
        tensor = torch.full((1 << 20,), 13, device="npu", dtype=torch.uint8)
        address, data = _allocation_for_tensor(allocator, tensor)
        assert data.tag == "runtime"
        pool, _ = allocator.allocator_and_pools["runtime"][-1]
        segment = next(s for s in pool.snapshot() if s["address"] == address)
        assert not segment["is_expandable"]
        with allocator.use_memory_pool("workspace"):
            check_settings(96)
        check_settings(96)
        torch.npu.memory._set_allocator_settings("max_non_split_rounding_mb:160")
    check_settings(160)
    allocator.sleep(offload_tags=("runtime",))
    allocator.wake_up()
    assert (tensor == 13).all().item()
    check_settings(160)


@pytest.mark.parametrize("key", ["PYTORCH_ALLOC_CONF", "PYTORCH_NPU_ALLOC_CONF"])
def test_expandable_pool_config(key, monkeypatch):
    # Start torch_npu with exactly one allocator variable in a fresh process.
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_NPU_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key, "expandable_segments:True,max_non_split_rounding_mb:64")
    run_in_spawned_process(_check_expandable_pool_config)


def test_runtime_and_workspace_pools_survive_sleep():
    """Runtime state is backed up while workspace scratch is discarded and remapped."""
    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        enable_sleep_mode=True,
        enforce_eager=True,
        additional_config={"weight_nz_mode": 0},
    )
    sampling = SamplingParams(temperature=0, max_tokens=8)
    prompt = "The capital of France is"
    golden = llm.generate([prompt], sampling)[0].outputs[0].text

    runtime_before = llm.collective_rpc(_runtime_state)[0]
    assert runtime_before["tag"] == "runtime"
    assert not runtime_before["is_asleep"]
    assert not runtime_before["has_backup"]

    workspace_before = llm.collective_rpc(_create_workspace_probe)[0]
    assert workspace_before["tag"] == "workspace"
    assert workspace_before["has_backup"] is False

    for _ in range(2):
        llm.sleep(level=1)
        runtime_sleeping = llm.collective_rpc(_runtime_state)[0]
        workspace_sleeping = llm.collective_rpc(_workspace_state)[0]
        assert runtime_sleeping["is_asleep"]
        assert runtime_sleeping["has_backup"]
        assert runtime_sleeping["backup_bytes"] > 0
        assert workspace_sleeping["is_asleep"]
        assert workspace_sleeping["has_backup"] is False

        llm.wake_up()
        runtime_after = llm.collective_rpc(_runtime_state)[0]
        workspace_after = llm.collective_rpc(_workspace_state)[0]
        assert runtime_after["ptr"] == runtime_before["ptr"]
        assert runtime_after["tag"] == "runtime"
        assert not runtime_after["is_asleep"]
        assert workspace_after["ptr"] == workspace_before["ptr"]
        assert workspace_after["tag"] == "workspace"
        assert not workspace_after["is_asleep"]
        assert workspace_after["has_backup"] is False
        assert llm.collective_rpc(_touch_workspace)[0]
        assert llm.generate([prompt], sampling)[0].outputs[0].text == golden

    grown = llm.collective_rpc(_grow_workspace)[0]
    assert grown["tag"] == "workspace"
    assert grown["bytes"] > workspace_before["bytes"]

    llm.sleep(level=1)
    grown_sleeping = llm.collective_rpc(_workspace_state)[0]
    assert grown_sleeping["tag"] == "workspace"
    assert grown_sleeping["is_asleep"]
    assert grown_sleeping["has_backup"] is False
    llm.wake_up()

    grown_after = llm.collective_rpc(_workspace_state)[0]
    assert grown_after["ptr"] == grown["ptr"]
    assert grown_after["tag"] == "workspace"
    assert not grown_after["is_asleep"]
    assert grown_after["has_backup"] is False
    assert llm.collective_rpc(_touch_workspace)[0]

    assert llm.generate([prompt], sampling)[0].outputs[0].text == golden

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Sleep lifecycle tests: level-2 reload, runtime backup/restore, and workspace discard/remap."""

from __future__ import annotations

import os

import torch
from vllm import LLM, SamplingParams

from tests.e2e.common.rlhf.common import MODEL_NAME
from tests.e2e.pull_request.one_card.rlhf.state_transitions.c8_mxfp_camem_helper import (
    run_in_spawned_process,
    run_level2_discard_and_refresh,
)

# The offline engine starts a separate core process. Spawn is required for a
# clean process tree on Ascend and for the reload/probe RPCs below.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def _embedding_weight(worker):
    """Return the preserved embedding weight from one worker."""
    parameters = dict(worker.model_runner.get_model().named_parameters())
    return parameters["model.embed_tokens.weight"].detach().cpu().clone()


def test_level2_preserved_parameter_survives_without_reload():
    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        enable_sleep_mode=True,
        enforce_eager=True,
        additional_config={"weight_nz_mode": 0},
        sleep_preserve_parameter_names=["model.embed_tokens.weight"],
    )
    before = llm.collective_rpc(_embedding_weight)[0]

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])

    after = llm.collective_rpc(_embedding_weight)[0]
    assert torch.equal(after, before)


def test_level2_discard_reload_restores_output():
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

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])

    # reload_weights is currently an engine RPC rather than a public HTTP
    # endpoint. This test exercises the level-2 discard + reload path.
    llm.llm_engine.engine_core.collective_rpc(
        "reload_weights",
        kwargs={"weights_path": MODEL_NAME},
    )
    llm.wake_up(tags=["kv_cache"])

    after = llm.generate([prompt], sampling)[0].outputs[0].text
    assert after == golden


def test_level2_discard_and_weight_refresh_restore_c8_v_scale():
    """Level-2 discard restores C8_MXFP kv_cache[3] before reload, and refresh updates subsequent wakes."""
    run_in_spawned_process(run_level2_discard_and_refresh)
# Runtime probe state is kept on the worker because each collective_rpc call
# runs in the engine-core process.
_PROBE_ATTR = "_sleep_runtime_probe"


def _allocator():
    """Return the sleep-mode allocator in the engine-core process."""
    from vllm_ascend.device_allocator.camem import CaMemAllocator

    return CaMemAllocator.get_instance()


def _create_runtime_probe(worker):
    """Create a runtime-pool probe and verify the model runner already has runtime allocations."""
    allocator = _allocator()
    runtime_allocations = [data for data in allocator.pointer_to_data.values() if data.tag == "runtime"]
    assert runtime_allocations, "model runner did not create any runtime-tagged allocations"

    values = torch.arange(64, dtype=torch.int64, device=worker.device)
    with allocator.use_memory_pool("runtime"):
        probe = values.clone()
    setattr(worker, _PROBE_ATTR, probe)

    probe_ptr = probe.data_ptr()
    for ptr, data in allocator.pointer_to_data.items():
        if ptr <= probe_ptr < ptr + data.handle[1]:
            return {"ptr": ptr, "runtime_allocations": len(runtime_allocations), "values": values.cpu().tolist()}
    raise AssertionError("runtime probe was not registered in the sleep-mode allocator")


def _read_runtime_probe(worker):
    """Read the runtime probe after wake-up, including its allocator policy."""
    allocator = _allocator()
    probe = getattr(worker, _PROBE_ATTR)
    probe_ptr = probe.data_ptr()
    for ptr, data in allocator.pointer_to_data.items():
        if ptr <= probe_ptr < ptr + data.handle[1]:
            return {
                "is_asleep": data.is_asleep,
                "has_backup": data.cpu_backup_tensor is not None,
                "values": probe.detach().cpu().tolist(),
            }
    raise AssertionError("runtime probe disappeared from the sleep-mode allocator")


def test_runtime_state_survives_level1_sleep():
    """Runtime state must be backed up on level-1 sleep and restored on wake."""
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

    before = llm.collective_rpc(_create_runtime_probe)[0]
    llm.sleep(level=1)
    llm.wake_up()

    after = llm.collective_rpc(_read_runtime_probe)[0]
    assert not after["is_asleep"]
    assert after["has_backup"]
    assert after["values"] == before["values"]
    assert before["runtime_allocations"] > 0


def _create_workspace_probe(worker):
    """Allocate scratch through the real WorkspaceManager and inspect its tag."""
    from vllm.v1.worker.workspace import current_workspace_manager

    allocator = _allocator()
    manager = current_workspace_manager()
    [view] = manager.get_simultaneous(((256,), torch.int64))
    worker._sleep_workspace_probe = view
    workspace_ptr = view.data_ptr()
    for ptr, data in allocator.pointer_to_data.items():
        if ptr <= workspace_ptr < ptr + data.handle[1]:
            return {
                "ptr": ptr,
                "tag": data.tag,
                "bytes": view.numel() * view.element_size(),
                "has_backup": data.cpu_backup_tensor is not None,
            }
    raise AssertionError("workspace probe was not registered in the sleep-mode allocator")


def _read_workspace_probe(worker):
    """Read the workspace probe after wake-up, including its allocator policy."""
    allocator = _allocator()
    view = worker._sleep_workspace_probe
    workspace_ptr = view.data_ptr()
    for ptr, data in allocator.pointer_to_data.items():
        if ptr <= workspace_ptr < ptr + data.handle[1]:
            return {
                "ptr": ptr,
                "tag": data.tag,
                "is_asleep": data.is_asleep,
                "has_backup": data.cpu_backup_tensor is not None,
            }
    raise AssertionError("workspace probe disappeared from the sleep-mode allocator")


def _grow_workspace(worker):
    """Request a larger workspace after wake and verify its tag is preserved."""
    from vllm.v1.worker.workspace import current_workspace_manager

    allocator = _allocator()
    manager = current_workspace_manager()
    [view] = manager.get_simultaneous(((4 << 20,), torch.int64))
    workspace_ptr = view.data_ptr()
    for ptr, data in allocator.pointer_to_data.items():
        if ptr <= workspace_ptr < ptr + data.handle[1]:
            return {
                "ptr": ptr,
                "tag": data.tag,
                "bytes": view.numel() * view.element_size(),
            }
    raise AssertionError("grown workspace was not registered in the sleep-mode allocator")


def test_workspace_scratch_is_discarded_and_remapped():
    """Workspace scratch is discarded on sleep and remapped empty on wake."""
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

    before = llm.collective_rpc(_create_workspace_probe)[0]
    assert before["tag"] == "workspace"
    assert before["has_backup"] is False

    llm.sleep(level=1)
    llm.wake_up()

    after = llm.collective_rpc(_read_workspace_probe)[0]
    assert after["ptr"] == before["ptr"]
    assert after["tag"] == "workspace"
    assert not after["is_asleep"]
    assert after["has_backup"] is False

    # The workspace manager must lazily grow after wake, still under workspace.
    grown = llm.collective_rpc(_grow_workspace)[0]
    assert grown["tag"] == "workspace"
    assert grown["bytes"] > before["bytes"]

    # Scratch contents are undefined, but the remapped workspace must still be usable.
    assert llm.generate([prompt], sampling)[0].outputs[0].text == golden

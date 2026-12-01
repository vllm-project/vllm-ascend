# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""TP2 IPC transactions with one trainer and rollout worker per NPU.

Each trainer generates the full checkpoint locally; Gloo merges both devices'
IPC handles. Full-target updates use level-2 sleep to free producer memory.
Draft updates retain both models and pause scheduling during transfer, then
compare D1 with a cold load and restored D0 with the initial startup state.
"""

import os
from contextlib import contextmanager
from copy import copy
from datetime import timedelta
from functools import partial
from typing import TypedDict

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401  # registers the NPU backend
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import (
    CONTROL_TIMEOUT,
    post_control,
    register_engines_once,
    server_visible_devices,
)
from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.draft import WeightUpdateClient, run_draft_weight_transfer
from tests.e2e.common.rlhf.weight_transfer.reference_check import (
    UPDATE_ROUNDS,
    assert_weight_update_matches_reference,
    reference_signature,
    server_signature,
    weight_transfer_servers,
)
from tests.e2e.common.rlhf.weight_transfer.weight_source import (
    FixedRandomWeightSource,
    make_weight_source,
    packed_buffer_size_for,
)

UPDATE_TIMEOUT = 300

INFERENCE_WORLD_SIZE = 2
# One trainer producer per inference card. This Gloo group aggregates IPC
# handles; it is distinct from the inference workers' communication groups.
TRAINER_WORLD_SIZE = INFERENCE_WORLD_SIZE
# The trainer is co-located with the server on the same chip, so both models
# have to fit; keep the budget low enough to leave room for the payload. Cases
# whose payload is much heavier than the default lanes raise it from the runner.
GPU_MEMORY_UTILIZATION = float(os.environ.get("VLLM_RL_TEST_GPU_MEM_UTIL", "0.45"))
# First parent-process logical device; child-server visibility is mapped to
# physical IDs through the parent's ASCEND_RT_VISIBLE_DEVICES, when present.
INFERENCE_DEVICE_INDEX = int(os.environ.get("VLLM_RL_TEST_DEVICE_INDEX", "0"))


class _IPCServerSettings(TypedDict):
    tensor_parallel_size: int
    device_index: int
    gpu_memory_utilization: float
    env_dict: dict[str, str]


def _ipc_trainer_peer(
    local_rank: int,
    case: WeightUpdateModelCase,
    packed: bool,
    server_url: str,
    rendezvous: str,
    seeds: tuple[int, ...],
):
    from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
    from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

    from vllm_ascend.distributed.weight_transfer.npu_ipc_engine import NPUIPCTrainerInitInfo

    rank = local_rank + 1  # Rank 0 runs in the parent; spawn supplies peer-local ranks.
    device_index = INFERENCE_DEVICE_INDEX + rank
    torch.npu.set_device(device_index)
    source = make_weight_source(case, torch.device("npu", device_index))
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=TRAINER_WORLD_SIZE,
        timeout=timedelta(seconds=UPDATE_TIMEOUT),
    )
    try:
        register_engines_once()
        engine = WeightTransferTrainerFactory.trainer_init(
            NPUIPCTrainerInitInfo(
                rank=rank,
                packed=packed,
                packed_buffer_size_bytes=packed_buffer_size_for(source),
            ),
            client=HTTPVLLMWeightSyncClient(base_url=server_url, timeout=UPDATE_TIMEOUT),
            source=source,
        )
        try:
            for seed in seeds:
                source.seed = seed
                # Rank 0 releases this barrier after both rollout workers wake.
                dist.barrier()
                engine.send_weights()
                # This rank materialised its own half of the payload, and the NPU
                # caching allocator keeps those blocks. The caller wakes the KV
                # cache on this chip after the barrier below, so hand the memory
                # back here as well, not only on rank 0, and wait there until rank 0
                # has released its own blocks.
                torch.npu.empty_cache()
                dist.barrier()
        finally:
            engine.shutdown()
    finally:
        dist.destroy_process_group()


def run_npu_ipc_weight_transfer_transaction(
    case: WeightUpdateModelCase,
    packed: bool,
    *,
    reload_mode: str | None = None,
    alternate_checkpoints: bool = False,
    check_packed: bool = False,
    distinct_updates: bool = False,
):
    if INFERENCE_DEVICE_INDEX < 0 or torch.npu.device_count() < INFERENCE_DEVICE_INDEX + INFERENCE_WORLD_SIZE:
        pytest.skip("NPU IPC weight transfer e2e test requires 2 consecutive NPUs for TP=2.")

    torch.npu.set_device(INFERENCE_DEVICE_INDEX)
    source = make_weight_source(case, torch.device("npu", INFERENCE_DEVICE_INDEX))
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    env_dict = {
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        "ASCEND_RT_VISIBLE_DEVICES": server_visible_devices(INFERENCE_DEVICE_INDEX, INFERENCE_WORLD_SIZE),
    }
    if reload_mode is not None:
        env_dict.update(VLLM_RELOAD_MODE=reload_mode, VLLM_USE_V2_MODEL_RUNNER="1")

    settings = _IPCServerSettings(
        tensor_parallel_size=INFERENCE_WORLD_SIZE,
        device_index=INFERENCE_DEVICE_INDEX,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        env_dict=env_dict,
    )
    seeds = (source.seed,) * UPDATE_ROUNDS
    second_reference = None
    if distinct_updates or alternate_checkpoints:
        # Load B first. The shared context loads A and then starts the live server.
        source_b = copy(source)
        source_b.seed += 1
        seeds = (source.seed, source_b.seed)
        second_reference = reference_signature(
            source_b, case, payload_seed=source_b.seed, port=get_open_port(), **settings
        )

    with weight_transfer_servers(source, case, backend="npu_ipc", **settings) as (server, reference, dummy_signature):
        cold_b = second_reference if alternate_checkpoints else None

        from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
        from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

        from vllm_ascend.distributed.weight_transfer.npu_ipc_engine import NPUIPCTrainerInitInfo

        if cold_b is not None:
            assert not reference.same_generation(cold_b), f"{case.id}: cold A and B produced identical signatures"
            assert not dummy_signature.same_generation(reference), f"{case.id}: dummy and cold A match"
        if check_packed:
            post_control(server, "collective_rpc", json={"method": "start_packed_ipc_capture"})
            previous_chunks = [0] * INFERENCE_WORLD_SIZE
        rendezvous = f"tcp://127.0.0.1:{get_open_port()}"
        peer = mp.spawn(
            _ipc_trainer_peer,
            args=(case, packed, server.url_root, rendezvous, seeds),
            nprocs=TRAINER_WORLD_SIZE - 1,
            join=False,
        )
        engine = None
        try:
            dist.init_process_group(
                "gloo",
                init_method=rendezvous,
                rank=0,
                world_size=TRAINER_WORLD_SIZE,
                timeout=timedelta(seconds=UPDATE_TIMEOUT),
            )
            register_engines_once()
            engine = WeightTransferTrainerFactory.trainer_init(
                NPUIPCTrainerInitInfo(
                    rank=0,
                    packed=packed,
                    packed_buffer_size_bytes=packed_buffer_size_for(source),
                ),
                client=HTTPVLLMWeightSyncClient(base_url=server.url_root, timeout=UPDATE_TIMEOUT),
                source=source,
            )

            signatures = []
            for seed in seeds:
                source.seed = seed
                post_control(server, "pause")
                # Same-chip RL: hand the engine's HBM to the co-located trainer
                # before generating the payload. Level 2 discards the weights and the
                # KV cache outright; `/sleep` reads its level from the query string,
                # a JSON body is ignored.
                post_control(server, "sleep", params={"level": 2})
                # Level 2 unmapped the weights pool and `send_weights`
                # reloads the payload into those buffers, so the
                # weights allocation has to be mapped again before the transaction.
                # The KV cache stays asleep until the update is finished.
                post_control(server, "wake_up", params={"tags": ["weights"]})
                # send_weights owns the complete START -> LOAD -> FINISH transaction.
                dist.barrier()
                engine.send_weights()
                # The trainer shares the chip with the rollout engine, and the NPU
                # caching allocator keeps the transient payload tensors this source
                # materialised. Device-wide "still in use" after the next sleep went
                # 1.10 -> 7.66 GiB across rounds and the engine's wake_up then died
                # in aclrtMallocPhysical with OOM, so hand the memory back
                # explicitly.
                torch.npu.empty_cache()
                # Wait for the peer's release before the engine allocates the KV cache.
                dist.barrier()
                # The KV cache is re-allocated last, from the updated weights' state.
                # That wake leaves nothing asleep, so the engine resumes scheduling on
                # its own and no explicit `/resume` is needed.
                post_control(server, "wake_up", params={"tags": ["kv_cache"]})
                if check_packed:
                    progress = post_control(server, "collective_rpc", json={"method": "packed_ipc_chunks"})
                    chunks = progress.json()["results"]
                    assert len(chunks) == INFERENCE_WORLD_SIZE
                    assert all(new > old for new, old in zip(chunks, previous_chunks)), (chunks, previous_chunks)
                    previous_chunks = chunks
                signatures.append(server_signature(server, case, INFERENCE_WORLD_SIZE))
            if not peer.join(timeout=CONTROL_TIMEOUT):
                raise TimeoutError("IPC trainer peer did not exit after the two updates")
        finally:
            if engine is not None:
                engine.shutdown()
            for process in peer.processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=CONTROL_TIMEOUT)
            if dist.is_initialized():
                dist.destroy_process_group()

    if cold_b is None:
        assert_weight_update_matches_reference(
            dummy_signature, reference, signatures, case, second_reference=second_reference
        )
    else:
        for index, (actual, expected) in enumerate(zip(signatures, (reference, cold_b), strict=True), start=1):
            assert actual.matches(expected), f"{case.id}: IPC update {index} differs from cold loading"


def _create_draft_ipc_trainer(client, source, *, rank: int):
    from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

    from vllm_ascend.distributed.weight_transfer.npu_ipc_engine import NPUIPCTrainerInitInfo

    register_engines_once()
    return WeightTransferTrainerFactory.trainer_init(
        NPUIPCTrainerInitInfo(rank=rank, packed=False), client=client, source=source
    )


def _send_draft_ipc_update(client, engine, role, source):
    client.is_draft = role == "draft"
    engine.source = source
    # Both producers export from their local NPU before generation resumes.
    dist.barrier()
    engine.send_weights()
    torch.npu.empty_cache()
    dist.barrier()


def _draft_ipc_trainer_peer(local_rank, speculative_case, update_plan, server_url, rendezvous):
    """Export matching payloads from the second rollout worker's physical NPU."""
    rank = local_rank + 1
    device_index = INFERENCE_DEVICE_INDEX + rank
    torch.npu.set_device(device_index)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=TRAINER_WORLD_SIZE,
        timeout=timedelta(seconds=UPDATE_TIMEOUT),
    )
    engine = None
    try:
        sources = [
            (
                role,
                FixedRandomWeightSource(
                    speculative_case.draft if role == "draft" else speculative_case.target,
                    torch.device("npu", device_index),
                    seed=seed,
                ),
            )
            for role, seed in update_plan
        ]
        client = WeightUpdateClient(server_url)
        engine = _create_draft_ipc_trainer(client, sources[0][1], rank=rank)
        for role, source in sources:
            _send_draft_ipc_update(client, engine, role, source)
    finally:
        try:
            if engine is not None:
                engine.shutdown()
        finally:
            dist.destroy_process_group()


@contextmanager
def _draft_ipc_transfer_context(server, updates, *, speculative_case):
    """Keep both producer ranks alive through all complete IPC transactions."""
    rendezvous = f"tcp://127.0.0.1:{get_open_port()}"
    update_plan = tuple((role, source.seed) for role, source, _ in updates)
    peer = mp.spawn(
        _draft_ipc_trainer_peer,
        args=(speculative_case, update_plan, server.url_root, rendezvous),
        nprocs=TRAINER_WORLD_SIZE - 1,
        join=False,
    )
    engine = None
    try:
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=0,
            world_size=TRAINER_WORLD_SIZE,
            timeout=timedelta(seconds=UPDATE_TIMEOUT),
        )
        client = WeightUpdateClient(server.url_root)
        engine = _create_draft_ipc_trainer(client, updates[0][1], rank=0)

        yield partial(_send_draft_ipc_update, client, engine)
        if not peer.join(timeout=CONTROL_TIMEOUT):
            raise TimeoutError("Draft IPC trainer peer did not exit after weight updates")
    finally:
        try:
            if engine is not None:
                engine.shutdown()
        finally:
            for process in peer.processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=CONTROL_TIMEOUT)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=CONTROL_TIMEOUT)
            if dist.is_initialized():
                dist.destroy_process_group()


def run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, speculative_case):
    if INFERENCE_DEVICE_INDEX < 0 or torch.npu.device_count() < INFERENCE_DEVICE_INDEX + INFERENCE_WORLD_SIZE:
        pytest.skip("Draft NPU IPC weight transfer requires 2 consecutive NPUs for TP=2.")
    # The HTTP client pickles IPC handles; the server inherits this opt-in.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # Unlike full-target IPC reload, a draft-only transaction must retain the
    # target (and vice versa). Keep both models mapped and use pause/resume;
    # the reduced cases and bounded KV budget leave room for same-chip exports.
    run_draft_weight_transfer(
        tmp_path,
        monkeypatch,
        speculative_case=speculative_case,
        backend="npu_ipc",
        tensor_parallel_size=INFERENCE_WORLD_SIZE,
        inference_device_index=INFERENCE_DEVICE_INDEX,
        trainer_device_index=INFERENCE_DEVICE_INDEX,
        transfer_context=partial(_draft_ipc_transfer_context, speculative_case=speculative_case),
    )

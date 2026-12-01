# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""TP2 IPC transactions with one trainer and rollout worker per NPU.

Each trainer generates the full checkpoint locally; Gloo merges both devices'
IPC handles. Before each update the server sleeps at level 2, wakes its weights,
receives the update, and wakes its KV cache. The shared server lifecycle supplies
an independent startup-load reference and the dummy pre-update signature.
"""

import os
from datetime import timedelta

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
from tests.e2e.common.rlhf.weight_transfer.reference_check import (
    UPDATE_ROUNDS,
    assert_weight_update_matches_reference,
    observe_packed_transfers,
    reference_signature,
    server_signature,
    weight_transfer_servers,
)
from tests.e2e.common.rlhf.weight_transfer.weight_source import (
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


def _ipc_trainer_peer(
    local_rank: int, case: WeightUpdateModelCase, packed: bool, server_url: str, rendezvous: str, seeds: tuple[int, ...]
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

    seed_a = source.seed
    seeds = (seed_a,) * UPDATE_ROUNDS
    cold_b = None
    if alternate_checkpoints:
        seed_b = seed_a + 1
        seeds = (seed_a, seed_b)
        source.seed = seed_b
        try:
            cold_b = reference_signature(
                source,
                case,
                payload_seed=seed_b,
                port=get_open_port(),
                tensor_parallel_size=INFERENCE_WORLD_SIZE,
                device_index=INFERENCE_DEVICE_INDEX,
                gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                env_dict=env_dict,
            )
        finally:
            source.seed = seed_a

    with weight_transfer_servers(
        source,
        case,
        backend="npu_ipc",
        tensor_parallel_size=INFERENCE_WORLD_SIZE,
        device_index=INFERENCE_DEVICE_INDEX,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        env_dict=env_dict,
    ) as (server, reference, dummy_signature):
        from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
        from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

        from vllm_ascend.distributed.weight_transfer.npu_ipc_engine import NPUIPCTrainerInitInfo

        if cold_b is not None:
            assert not reference.same_generation(cold_b), f"{case.id}: cold A and B produced identical signatures"
        check_round = observe_packed_transfers(server, "npu_ipc", INFERENCE_WORLD_SIZE) if check_packed else None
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
                if check_round is not None:
                    check_round()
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

    assert_weight_update_matches_reference(
        dummy_signature,
        reference,
        signatures,
        case,
        round_references=(reference, cold_b) if cold_b is not None else None,
    )

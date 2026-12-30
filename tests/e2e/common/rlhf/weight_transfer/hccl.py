# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""HCCL transactions with a TP1 rollout server and a separate trainer NPU.

Direct reload alternates two checkpoints and checks each round against cold loading.
Draft coverage updates D1 and restores the initial D0 weights.
"""

import os
from contextlib import ExitStack, contextmanager
from dataclasses import replace

import pytest
import torch
import torch_npu  # noqa: F401  # registers the NPU backend
from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory
from vllm.utils.network_utils import get_ip, get_open_port

from tests.e2e.common.rlhf.common import (
    post_control,
    register_engines_once,
    server_visible_devices,
)
from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.draft import (
    WeightUpdateClient,
    run_draft_weight_transfer,
)
from tests.e2e.common.rlhf.weight_transfer.reference_check import (
    UPDATE_ROUNDS,
    WORKER_EXTENSION_ARGS,
    _worker_results,
    assert_graph_execution_reused,
    generation_signature,
    reference_signature,
    weight_transfer_servers,
)
from tests.e2e.common.rlhf.weight_transfer.weight_source import (
    make_weight_source,
    packed_buffer_size_for,
)

UPDATE_TIMEOUT = 300

INFERENCE_WORLD_SIZE = 1
# Parent logical devices: inference on the first, trainer on the next.
# Child-server physical visibility is resolved from the parent environment.
INFERENCE_DEVICE_INDEX = int(os.environ.get("VLLM_RL_TEST_DEVICE_INDEX", "0"))
TRAINER_DEVICE_INDEX = INFERENCE_DEVICE_INDEX + 1
GPU_MEMORY_UTILIZATION = 0.75


def run_hccl_weight_transfer_transaction(
    case: WeightUpdateModelCase,
    packed: bool,
    *,
    reload_mode: str,
    use_load_plan: bool = False,
    packed_buffer_size_bytes: int | None = None,
    check_graph_reuse: bool = False,
    snapshot_method: str | None = None,
):
    if INFERENCE_DEVICE_INDEX < 0 or torch.npu.device_count() <= TRAINER_DEVICE_INDEX:
        pytest.skip("HCCL weight transfer e2e test requires at least 2 NPUs.")

    torch.npu.set_device(TRAINER_DEVICE_INDEX)
    source = make_weight_source(case, torch.device("npu", TRAINER_DEVICE_INDEX))
    env_dict = {
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_RELOAD_MODE": reload_mode,
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "ASCEND_RT_VISIBLE_DEVICES": server_visible_devices(INFERENCE_DEVICE_INDEX, INFERENCE_WORLD_SIZE),
    }

    if use_load_plan or check_graph_reuse or snapshot_method is not None:
        case = replace(case, extra_server_args=(*case.extra_server_args, *WORKER_EXTENSION_ARGS))

    seed_a = source.seed
    seeds = (seed_a,) * UPDATE_ROUNDS
    references = {}
    if reload_mode == "direct":
        seed_b = seed_a + 1
        seeds = (seed_a, seed_b, seed_a)
        source.seed = seed_b
        references[seed_b] = reference_signature(
            source,
            case,
            payload_seed=seed_b,
            port=get_open_port(),
            tensor_parallel_size=INFERENCE_WORLD_SIZE,
            device_index=INFERENCE_DEVICE_INDEX,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            env_dict=env_dict,
        )
        source.seed = seed_a

    with weight_transfer_servers(
        source,
        case,
        backend="hccl",
        tensor_parallel_size=INFERENCE_WORLD_SIZE,
        device_index=INFERENCE_DEVICE_INDEX,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        env_dict=env_dict,
    ) as (server, reference, dummy_signature):
        references[seed_a] = reference
        assert dummy_signature != reference, f"{case.id}: dummy and cold A produced identical signatures"
        if reload_mode == "direct":
            assert reference != references[seed_b], f"{case.id}: cold A and B produced identical signatures"
        client = server.get_client()

        engine = create_hccl_trainer(
            HTTPVLLMWeightSyncClient(base_url=server.url_root, timeout=UPDATE_TIMEOUT),
            source,
            packed,
            use_load_plan=use_load_plan,
            packed_buffer_size_bytes=packed_buffer_size_bytes,
        )
        with ExitStack() as cleanup:
            cleanup.callback(engine.shutdown)
            if check_graph_reuse:
                # The server has warmed up and captured graphs. Dummy scales are
                # uninitialized, so the first generation must follow update A.
                previous = _worker_results(server, "start_graph_execution_capture", INFERENCE_WORLD_SIZE)
                cleanup.callback(_worker_results, server, "finish_graph_execution_capture", INFERENCE_WORLD_SIZE)
            if snapshot_method is not None:
                initial_snapshot = _worker_results(server, snapshot_method, INFERENCE_WORLD_SIZE)

            for update_round, seed in enumerate(seeds, start=1):
                source.seed = seed
                print(f"[trainer] {case.id}: {reload_mode} update round={update_round} seed={seed}", flush=True)
                post_control(server, "pause")
                engine.send_weights()
                post_control(server, "resume")
                if use_load_plan:
                    _worker_results(server, "check_weight_update_load_plan", INFERENCE_WORLD_SIZE)
                signature = generation_signature(
                    client, case.model, prompts=case.prompts, image_prompt=case.image_prompt
                )
                assert signature == references[seed], (
                    f"{case.id}: {reload_mode} round {update_round} differs from cold loading seed {seed}"
                )
                if check_graph_reuse:
                    current = _worker_results(server, "snapshot_graph_execution", INFERENCE_WORLD_SIZE)
                    assert_graph_execution_reused(
                        previous, current, tensor_parallel_size=INFERENCE_WORLD_SIZE, roles=("target",)
                    )
                    previous = current
                if snapshot_method is not None:
                    assert _worker_results(server, snapshot_method, INFERENCE_WORLD_SIZE) == initial_snapshot, (
                        f"{case.id}: {snapshot_method} changed at round {update_round}"
                    )


def create_hccl_trainer(
    client, source, packed: bool, *, use_load_plan: bool = False, packed_buffer_size_bytes: int | None = None
):
    """Initialize HCCL for either a target or draft synchronization client."""
    from vllm_ascend.distributed.weight_transfer.hccl_engine import HCCLTrainerInitInfo

    register_engines_once()
    if packed_buffer_size_bytes is None:
        packed_buffer_size_bytes = packed_buffer_size_for(source)
    return WeightTransferTrainerFactory.trainer_init(
        HCCLTrainerInitInfo(
            rank=0,
            master_address=get_ip(),
            master_port=get_open_port(),
            world_size=INFERENCE_WORLD_SIZE + 1,
            packed=packed,
            use_load_plan=use_load_plan,
            packed_buffer_size_bytes=packed_buffer_size_bytes,
        ),
        client=client,
        source=source,
    )


def run_draft_hccl_weight_transfer(
    tmp_path,
    monkeypatch,
    packed: bool,
    speculative_case,
    *,
    reload_mode: str = "layerwise",
):
    """Run the shared draft transaction with a separate HCCL trainer NPU."""
    if INFERENCE_DEVICE_INDEX < 0 or torch.npu.device_count() <= TRAINER_DEVICE_INDEX:
        pytest.skip("HCCL weight transfer e2e test requires at least 2 NPUs.")

    @contextmanager
    def transfer_context(server, updates):
        client = WeightUpdateClient(server.url_root)
        engine = create_hccl_trainer(client, updates[0][1], packed)

        def send_update(role, source):
            client.is_draft = role == "draft"
            engine.source = source
            engine.send_weights()

        try:
            yield send_update
        finally:
            engine.shutdown()

    run_draft_weight_transfer(
        tmp_path,
        monkeypatch,
        speculative_case,
        backend="hccl",
        tensor_parallel_size=INFERENCE_WORLD_SIZE,
        inference_device_index=INFERENCE_DEVICE_INDEX,
        trainer_device_index=TRAINER_DEVICE_INDEX,
        transfer_context=transfer_context,
        reload_mode=reload_mode,
    )

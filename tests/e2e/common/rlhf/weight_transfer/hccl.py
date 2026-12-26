# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""HCCL transactions with a TP1 rollout server and a separate trainer NPU.

Target cases choose the sequence of payloads to compare against cold loading.
Draft coverage updates D1 and restores the initial D0 weights.
"""

import os
from contextlib import contextmanager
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
from tests.e2e.common.rlhf.weight_transfer.reference_check import WORKER_EXTENSION_ARGS, run_target_weight_transfer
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
    update_sequence: tuple[int, ...],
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
        "ASCEND_RT_VISIBLE_DEVICES": server_visible_devices(INFERENCE_DEVICE_INDEX, INFERENCE_WORLD_SIZE),
    }

    if check_graph_reuse or snapshot_method is not None:
        case = replace(case, extra_server_args=(*case.extra_server_args, *WORKER_EXTENSION_ARGS))

    @contextmanager
    def transfer_context(server, _seeds):
        engine = create_hccl_trainer(
            HTTPVLLMWeightSyncClient(base_url=server.url_root, timeout=UPDATE_TIMEOUT), source, packed
        )

        def send_update():
            engine.send_weights()
            post_control(server, "resume")

        try:
            yield send_update
        finally:
            engine.shutdown()

    run_target_weight_transfer(
        source,
        case,
        backend="hccl",
        packed=packed,
        reload_mode=reload_mode,
        update_sequence=update_sequence,
        check_graph_reuse=check_graph_reuse,
        snapshot_method=snapshot_method,
        tensor_parallel_size=INFERENCE_WORLD_SIZE,
        device_index=INFERENCE_DEVICE_INDEX,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        env_dict=env_dict,
        transfer_context=transfer_context,
    )


def create_hccl_trainer(client, source, packed: bool):
    """Initialize HCCL for either a target or draft synchronization client."""
    from vllm_ascend.distributed.weight_transfer.hccl_engine import HCCLTrainerInitInfo

    register_engines_once()
    return WeightTransferTrainerFactory.trainer_init(
        HCCLTrainerInitInfo(
            rank=0,
            master_address=get_ip(),
            master_port=get_open_port(),
            world_size=INFERENCE_WORLD_SIZE + 1,
            packed=packed,
            packed_buffer_size_bytes=packed_buffer_size_for(source),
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

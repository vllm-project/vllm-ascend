#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
"""End-to-end routing replay consistency tests for MoE models.

Only the V2 model runner is exercised: routed-experts capture (R3 / routing
replay) is owned by vLLM's AuxOutput connector, which is only integrated in the
V2 model runner, so the V1 model runner no longer serves R3.
"""

import os
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from vllm import SamplingParams
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import DPMetadata, create_forward_context, override_forward_context
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import RoutedExpertsCapturer
from vllm.sampling_params import RequestOutputKind
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import VllmRunner
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.routed_experts_capture import collect_local_routing_rows

MODEL_CASES = [
    ("Qwen/Qwen3.5-35B-A3B", "default"),
    ("Qwen/Qwen3-30B-A3B", "default"),
    ("Qwen/Qwen3.5-35B-A3B", "allgather"),
    ("Qwen/Qwen3-30B-A3B", "fused_mc2"),
]


@pytest.mark.parametrize("model,comm_case", MODEL_CASES)
@patch.dict(os.environ, {"OMP_NUM_THREADS": "1"})
def test_moe_routing_replay(model, comm_case):
    """Every forwarded token row carries a routing decision (regression for #15451).

    The default cases use short MC2 and long ALLTOALL prefills. Separate model
    configurations exercise ALLGATHER and FUSED_MC2. Exact expert IDs are
    checked with known inputs in the HCCL cases below.
    """
    prompts = ["Hello, please introduce yourself."]
    if comm_case == "default":
        prompts.append("Hello, please introduce yourself. " * 8)
    additional_config = {"enable_fused_mc2": 1} if comm_case == "fused_mc2" else {}
    with VllmRunner(
        model,
        tensor_parallel_size=2,
        enable_expert_parallel=comm_case != "allgather",
        additional_config=additional_config,
        cudagraph_capture_sizes=[1, 2, 4, 8],
        distributed_executor_backend="mp",
        enable_return_routed_experts=True,
        async_scheduling=False,
    ) as vllm_model:
        sampling_params = SamplingParams(
            max_tokens=5,
            temperature=0.8,
            top_p=0.95,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        for prompt in prompts:
            inputs = vllm_model.get_inputs(prompts=[prompt])
            outputs = vllm_model.model.generate(prompts=inputs, sampling_params=sampling_params)
            assert outputs[0].finished
            completion = outputs[0].outputs[0]
            assert completion.text
            routed_experts = completion.routed_experts
            assert routed_experts is not None
            # The last sampled token has not been forwarded yet, so it has no routing.
            expected_rows = len(outputs[0].prompt_token_ids) + len(completion.token_ids) - 1
            assert routed_experts.shape[0] == expected_rows
            empty_rows = [row for row in range(expected_rows) if not routed_experts[row].any()]
            assert not empty_rows, (
                f"rows {empty_rows} of {expected_rows} carry no routing data for a "
                f"{len(outputs[0].prompt_token_ids)}-token prompt"
            )


def _check_capture(rank, config, comm_type, expected, shards, *, sp=False, pre_mc2_rows=None, dp_counts=None):
    dp_metadata = DPMetadata(torch.tensor(dp_counts)) if dp_counts is not None else None
    context = create_forward_context(None, config, dp_metadata=dp_metadata)
    with override_forward_context(context):
        _EXTRA_CTX.moe_comm_type = comm_type
        _EXTRA_CTX.num_tokens = expected.shape[0]
        _EXTRA_CTX.padded_num_tokens = sum(shard.shape[0] for shard in shards)
        _EXTRA_CTX.moe_comm_method = SimpleNamespace(
            moe_config=SimpleNamespace(pcp_size=1),
            prepare_finalize=SimpleNamespace(
                replace_allreduce=sp,
                num_tokens=pre_mc2_rows if sp else expected.shape[0],
            ),
        )
        capturer = RoutedExpertsCapturer.__new__(RoutedExpertsCapturer)
        capturer.device_buffer = torch.full((16, 1, 2), -1, dtype=torch.int32, device="npu")
        capturer.output_dtype = torch.uint8
        capturer.restore_rows = partial(
            collect_local_routing_rows, dp_rank=rank if dp_counts is not None else 0, tp_size=2
        )
        capturer.capture(0, shards[rank])
        torch.testing.assert_close(capturer.device_buffer[: len(expected), 0], expected)
        assert torch.all(capturer.device_buffer[len(expected) :, 0] == -1)
        returned_ids = capturer.snapshot_routing_data(len(expected))
        assert returned_ids.shape == (len(expected), 1, expected.shape[1])
        torch.testing.assert_close(returned_ids[:, 0], expected.to(torch.uint8), rtol=0, atol=0)


def _capture_worker(rank, port, comm_type):
    torch.npu.set_device(rank)
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_ascend_config(config)
        init_distributed_environment(2, rank, f"tcp://127.0.0.1:{port}", rank, backend="hccl")
        try:
            initialize_model_parallel(tensor_model_parallel_size=2, backend="hccl")
            expected = (torch.arange(10, dtype=torch.int32, device="npu") + 1).reshape(5, 2)

            if comm_type == MoECommType.ALLTOALL:
                # Unequal TP shards and a batch smaller than the TP group.
                _check_capture(rank, config, comm_type, expected, torch.tensor_split(expected, 2))
                small = torch.cat((expected[:1], torch.zeros((1, 2), dtype=torch.int32, device="npu")))
                _check_capture(rank, config, comm_type, expected[:1], torch.tensor_split(small, 2))
            elif comm_type in (MoECommType.MC2, MoECommType.FUSED_MC2):
                # MC2 pads the full batch; SP may pad each TP shard again.
                padded = torch.cat((expected, torch.zeros((1, 2), dtype=torch.int32, device="npu")))
                if comm_type == MoECommType.MC2:
                    _check_capture(rank, config, comm_type, expected, torch.tensor_split(padded, 2))
                sp_shards = tuple(
                    torch.cat((shard, torch.zeros((1, 2), dtype=torch.int32, device="npu")))
                    for shard in torch.tensor_split(padded, 2)
                )
                _check_capture(rank, config, comm_type, expected, sp_shards, sp=True, pre_mc2_rows=3)
                if comm_type == MoECommType.MC2:
                    # Input padding before SP must survive per-shard unpadding.
                    input_padded = torch.cat((expected, torch.zeros((3, 2), dtype=torch.int32, device="npu")))
                    sp_shards = tuple(
                        torch.cat((shard, torch.zeros((3, 2), dtype=torch.int32, device="npu")))
                        for shard in torch.tensor_split(input_padded, 2)
                    )
                    _check_capture(rank, config, comm_type, expected, sp_shards, sp=True, pre_mc2_rows=4)
            elif comm_type == MoECommType.ALLGATHER:
                # The cross-DP batch must return only this DP rank's IDs.
                physical = torch.arange(24, dtype=torch.int32, device="npu").reshape(12, 2)
                local = physical[:5] if rank == 0 else physical[5:]
                _check_capture(rank, config, comm_type, local, (physical, physical), dp_counts=[5, 7])
            else:
                raise AssertionError(f"Unexpected communication type: {comm_type}")
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.parametrize(
    "comm_type",
    [MoECommType.ALLTOALL, MoECommType.MC2, MoECommType.FUSED_MC2, MoECommType.ALLGATHER],
    ids=["alltoall", "mc2", "fused_mc2", "allgather"],
)
def test_routed_experts_capture_rows_with_hccl(comm_type):
    """Check every returned expert ID against known inputs on both TP ranks."""
    mp.spawn(_capture_worker, args=(get_open_port(), comm_type), nprocs=2)

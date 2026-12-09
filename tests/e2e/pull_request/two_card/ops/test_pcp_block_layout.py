# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-NPU coverage of recurrent-block permutations and collective ordering."""

from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import get_pcp_group
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import create_forward_context, get_forward_context, override_forward_context
from vllm.utils.network_utils import get_open_port

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.ops import recurrent_pcp  # noqa: F401 - register PCP custom ops


def _check_layout(rank, live_rows, width):
    size = 2
    local_rows = (live_rows + size - 1) // size
    total = size * local_rows
    logical_idx = torch.arange(total, device="npu")
    restore = logical_idx.remainder(size) * local_rows + logical_idx.div(size, rounding_mode="floor")
    inverse = torch.argsort(restore)
    local_idx = torch.arange(local_rows, device="npu") * size + rank
    metadata = SimpleNamespace(
        pcp_restore_idx=restore,
        pcp_restore_mask=logical_idx < live_rows,
        pcp_local_idx=local_idx,
        pcp_local_mask=local_idx < live_rows,
    )
    get_forward_context().attn_metadata = {"gdn": metadata}
    logical = ((logical_idx[:, None] % 7) + torch.arange(width, device="npu")[None, :] % 13).to(torch.bfloat16)
    logical[live_rows:] = 0
    original = logical[inverse].chunk(size)[rank].contiguous()
    complete = torch.ops.vllm.pcp_block_gather_tokens(original, size, "gdn")[:live_rows]
    torch.testing.assert_close(complete, logical[:live_rows], rtol=0, atol=0)
    for _ in range(3):
        # Head contributions are summed without splitting the token dimension.
        complete = get_pcp_group().all_reduce(complete * 0.5)
        torch.testing.assert_close(complete, logical[:live_rows], rtol=0, atol=0)
    actual = torch.ops.vllm.pcp_block_scatter_tokens(complete, local_rows, "gdn")
    torch.testing.assert_close(actual, original, rtol=0, atol=0)


def _check_missing_metadata(rank):
    # Rank 1 lacks metadata, but must still join the same boundary all-gather.
    metadata = SimpleNamespace(
        pcp_restore_idx=torch.arange(2, device="npu"),
        pcp_restore_mask=torch.ones(2, dtype=torch.bool, device="npu"),
        pcp_local_idx=torch.tensor([rank], device="npu"),
        pcp_local_mask=torch.ones(1, dtype=torch.bool, device="npu"),
    )
    context = get_forward_context()
    context.additional_kwargs["in_profile_run"] = False
    context.attn_metadata = {"gdn": metadata} if rank == 0 else {}
    value = torch.ones(1, 8, device="npu")
    if rank == 1:
        with pytest.raises(ValueError, match="requires recurrent metadata outside profile runs"):
            torch.ops.vllm.pcp_block_gather_tokens(value, 2, "gdn")
    else:
        torch.ops.vllm.pcp_block_gather_tokens(value, 2, "gdn")
    actual = get_pcp_group().all_gather(value, dim=0)
    torch.testing.assert_close(actual, torch.ones(2, 8, device="npu"))


def _check_profile_without_metadata(rank):
    context = get_forward_context()
    context.attn_metadata = None
    context.additional_kwargs["in_profile_run"] = True
    value = torch.full((1, 8), float(rank), device="npu")
    try:
        gathered = torch.ops.vllm.pcp_block_gather_tokens(value, 2, "gdn")
        expected = torch.arange(2, device="npu", dtype=value.dtype)[:, None].expand(2, 8)
        torch.testing.assert_close(gathered, expected)
        actual = torch.ops.vllm.pcp_block_scatter_tokens(gathered, 1, "gdn")
        torch.testing.assert_close(actual, expected[:1])
    finally:
        context.additional_kwargs["in_profile_run"] = False


def _worker(rank, port):
    torch.npu.set_device(rank)
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_ascend_config(config)
        init_distributed_environment(2, rank, f"tcp://127.0.0.1:{port}", rank, backend="hccl")
        try:
            initialize_model_parallel(prefill_context_model_parallel_size=2, backend="hccl")
            with override_forward_context(create_forward_context(None, config)):
                for live_rows in (1, 7, 32):
                    for width in (2560, 10240):
                        _check_layout(rank, live_rows, width)
                _check_missing_metadata(rank)
                _check_profile_without_metadata(rank)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_recurrent_pcp_block_layout_on_two_npus():
    mp.spawn(_worker, args=(get_open_port(),), nprocs=2)

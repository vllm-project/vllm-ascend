# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.utils.network_utils import get_open_port

from vllm_ascend.ops.fused_moe import prepare_finalize as pf
from vllm_ascend.ops.fused_moe import token_dispatcher as td
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEMxfpParams, MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.quantization.quant_type import QuantType


def _gather(x, dim):
    assert dim == 0
    result = x.new_empty((2 * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(result, x)
    return result


@torch.inference_mode()
def _check_routing(rank, rows, hidden, sharded=False, *, packed=True):
    torch.manual_seed(1024 + rank)
    x = torch.randn(rows[rank], hidden, device="npu", dtype=torch.bfloat16)
    logits = torch.randn(rows[rank], 8, device="npu")
    group = SimpleNamespace(all_gather=_gather)
    prepare = pf.PrepareAndFinalizeWithAllGather(
        SimpleNamespace(is_sequence_parallel=False, dp_size=2, pcp_size=1, dp_group=group)
    )
    with patch.object(pf, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=max(rows))):
        baseline = prepare.prepare(x, logits)
        candidate = prepare.prepare(x, logits, quant_type=QuantType.W4A4MXFP)
    torch.testing.assert_close(candidate.router_logits, baseline.router_logits, rtol=0, atol=0)
    if not packed:
        assert candidate.pertoken_scale is None
        torch.testing.assert_close(candidate.hidden_states, baseline.hidden_states, rtol=0, atol=0)
        return
    assert candidate.pertoken_scale is not None
    weights, ids = baseline.router_logits.softmax(-1).topk(2)
    expert_map = None
    if sharded:
        expert_map = torch.full((8,), -1, dtype=torch.int32, device="npu")
        expert_map[rank * 4 : rank * 4 + 4] = torch.arange(4, device="npu", dtype=torch.int32)
    dispatcher = TokenDispatcherWithAllGather(top_k=2, num_local_experts=4 if sharded else 8)
    quant = MoEQuantParams(
        quant_type=QuantType.W4A4MXFP,
        mxfp=MoEMxfpParams(act_quant_type=torch_npu.float4_e2m1fn_x2),
    )

    def dispatch(prepared):
        return dispatcher.token_dispatch(
            MoETokenDispatchInput(
                hidden_states=prepared.hidden_states,
                topk_weights=weights,
                topk_ids=ids.to(torch.int32),
                routing=MoeRouterInput(expert_map, 0, None, False, prepared.pertoken_scale),
                quant=quant,
            )
        )

    with patch.object(td, "get_ep_group", return_value=SimpleNamespace(rank_in_group=rank)):
        expected, actual = dispatch(baseline), dispatch(candidate)
    # With an expert map only the local experts' prefix of the output is valid.
    torch.testing.assert_close(actual.group_list, expected.group_list, rtol=0, atol=0)
    count = int(expected.group_list.sum().item())
    assert count > 0
    assert expected.dynamic_scale is None
    expected_x, expected_scale = torch_npu.npu_dynamic_mx_quant(
        expected.hidden_states[:count], dst_type=torch_npu.float4_e2m1fn_x2
    )
    assert actual.dynamic_scale is not None
    torch.testing.assert_close(
        actual.hidden_states[:count].view(torch.uint8), expected_x.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        maybe_normalize_mxfp_scale_layout(actual.dynamic_scale[:count]).view(torch.uint8),
        maybe_normalize_mxfp_scale_layout(expected_scale).view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        actual.combine_metadata.expanded_row_idx, expected.combine_metadata.expanded_row_idx, rtol=0, atol=0
    )


def _worker(rank, port):
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        with set_current_vllm_config(VllmConfig()):
            with patch.object(pf, "_MXFP4_DP_MIN_ELEMENTS", 1):
                _check_routing(rank, (0, 1), 128)
                _check_routing(rank, (17, 13), 128)
                _check_routing(rank, (128, 128), 4096)
                _check_routing(rank, (128, 127), 4096, sharded=True)
            _check_routing(rank, (1535, 1534), 4096, packed=False)
            _check_routing(rank, (1536, 1535), 4096, sharded=True)
    finally:
        dist.destroy_process_group()


def test_mxfp4_dp_prequant_routing():
    if torch.npu.device_count() < 2 or not any(
        tag in torch.npu.get_device_name(0).lower() for tag in ("950", "910_95")
    ):
        pytest.skip("MXFP4 DP routing requires two Ascend A5 devices")
    mp.spawn(_worker, args=(get_open_port(),), nprocs=2)

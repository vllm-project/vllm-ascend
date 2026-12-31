# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch import nn
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.fused_moe import fused_moe as fused_moe_module
from vllm_ascend.ops.triton import eplb
from vllm_ascend.quantization.methods.base import QuantType


@pytest.fixture
def map_kernel(monkeypatch):
    wrapper = eplb.EplbMapKernel()
    definition = eplb.EplbMapKernel.kernel
    arg_names = list(inspect.signature(getattr(definition, "fn", definition)).parameters)
    jit_kernel = Mock(arg_names=arg_names)
    jit_kernel.__getitem__ = Mock(return_value=Mock())
    wrapper.kernel = jit_kernel
    monkeypatch.setattr(eplb, "_EPLB_MAP_KERNEL", wrapper)
    return wrapper


def test_runner_registers_eplb_map_in_active_window(monkeypatch, map_kernel):
    registry = make_registry()
    moe_config = SimpleNamespace(
        hidden_dim=16,
        ep_size=1,
        deepgemm_mega_moe=False,
        num_logical_experts=128,
        experts_per_token=8,
    )
    routed_experts = SimpleNamespace(
        quant_type=QuantType.NONE,
        quant_method=object(),
        return_with_event=False,
        router=None,
    )

    def init_base_runner(runner, layer_name, config, router, experts, *_args, **_kwargs):
        nn.Module.__init__(runner)
        runner.layer_name = layer_name
        runner.moe_config = config
        runner.router = router
        runner.routed_experts = experts
        runner.routed_output_transform = None
        runner.routed_scaling_factor = 1.0

    monkeypatch.setattr(fused_moe_module.MoERunner, "__init__", init_base_runner)
    monkeypatch.setattr(fused_moe_module, "get_tp_group", MagicMock(return_value=object()))
    monkeypatch.setattr(fused_moe_module, "get_dp_group", MagicMock(return_value=object()))
    monkeypatch.setattr(fused_moe_module, "setup_moe_comm_method", MagicMock())
    monkeypatch.setattr(fused_moe_module, "get_moe_comm_method", MagicMock(return_value=None))

    def build_runner(enable_eplb: bool):
        router = SimpleNamespace(eplb_state=object() if enable_eplb else None)
        fused_moe_module.AscendMoERunner("layer.0.mlp", moe_config, router=router, routed_experts=routed_experts)

    build_runner(enable_eplb=True)
    assert len(registry) == 0
    with registry.activate():
        build_runner(enable_eplb=False)
        assert len(registry) == 0
        build_runner(enable_eplb=True)
        build_runner(enable_eplb=True)

    assert registry._registrations[map_kernel] == [((128, 8), {})]
    map_kernel.kernel.warmup.assert_not_called()


def test_map_warmup_binds_all_variants_without_launching(map_kernel):
    keys = map_kernel.get_warmup_keys(128, 8)
    assert len(keys) == len(set(keys)) == 6
    assert {(key.block_size, key.ids_dtype) for key in keys} == {
        (tile, dtype) for tile in (64, 128, 1024) for dtype in (torch.int32, torch.int64)
    }
    for key in keys:
        map_kernel.compile(key)
        args = map_kernel.kernel.warmup.call_args.kwargs
        assert args["grid"] == (1,)
        assert args["TOPK"] == 8
        assert args["BLOCK_SIZE"] == key.block_size
        assert args["num_logical_experts"] == 128
        assert args["routing_table_rows"] == eplb.EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
        assert args["numel"] == key.block_size
        for ptr, dtype in (
            ("topk_ids_ptr", key.ids_dtype),
            ("routing_table_ptr", torch.int32),
            ("physical_ids_ptr", key.ids_dtype),
        ):
            assert isinstance(args[ptr], TritonWarmupTensor)
            assert args[ptr].dtype == dtype
            assert args[ptr].data_ptr() == 0
    map_kernel.kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("tokens,tile", [(0, None), (1, 64), (256, 64), (257, 128), (1024, 128), (1025, 1024)])
def test_map_runtime_dispatch_is_covered_by_warmup(map_kernel, tokens, tile, dtype):
    topk = 8
    experts = 128
    rows = eplb.EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
    ids = torch.empty((tokens, topk), dtype=dtype)
    table = torch.empty((rows, experts), dtype=torch.int32)

    out = eplb.map_to_physical_triton(ids, table)
    if tile is None:
        assert out is ids
        map_kernel.kernel.__getitem__.assert_not_called()
        return

    numel = tokens * topk
    map_kernel.kernel.__getitem__.assert_called_once_with(((numel + tile - 1) // tile,))
    map_kernel.kernel.__getitem__.return_value.assert_called_once_with(
        topk_ids_ptr=ids,
        routing_table_ptr=table,
        physical_ids_ptr=out,
        num_logical_experts=experts,
        numel=numel,
        routing_table_rows=rows,
        TOPK=topk,
        BLOCK_SIZE=tile,
    )
    key = map_kernel.dispatch(num_logical_experts=experts, topk=topk, block_size=tile, ids_dtype=dtype)
    assert key in map_kernel.get_warmup_keys(experts, topk)

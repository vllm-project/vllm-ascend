# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CacheConfig, CUDAGraphMode, ParallelConfig
from vllm.model_executor import custom_op, parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.mamba.gdn import base as gdn_base

import vllm_ascend.models.glm5next.kda as model_kda
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm5next.model import Glm5NextForCausalLM
from vllm_ascend.models.glm5next.recoverssm_config import validate_glm_recoverssm
from vllm_ascend.ops import agmm, head_parallel
from vllm_ascend.ops.triton.kda import chunked_verify
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


@pytest.mark.parametrize(
    ("device_type", "overrides", "expected_workspace"),
    [(AscendDeviceType.A3, {"num_spec": num_spec}, True) for num_spec in (2, 3, 4, 5)]
    + [
        (AscendDeviceType.A2, {}, False),
        (AscendDeviceType.A5, {}, False),
        (AscendDeviceType._310P, {}, False),
        (AscendDeviceType.A3, {"num_spec": 1}, False),
        (AscendDeviceType.A3, {"num_spec": 6}, False),
        (AscendDeviceType.A3, {"pcp_size": 2}, False),
        (AscendDeviceType.A3, {"state_dtype": torch.float32}, False),
        (AscendDeviceType.A3, {"max_num_seqs": 15}, False),
        (AscendDeviceType.A3, {"local_num_heads": 12}, False),
    ],
)
def test_chunked_verify_workspace_dispatch(monkeypatch, device_type, overrides, expected_workspace):
    monkeypatch.setattr(model_kda, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    workspace = object()
    manager = Mock()
    manager.get_persistent_resource.return_value = workspace
    monkeypatch.setattr(chunked_verify, "current_workspace_manager", lambda: manager)
    layer_config = {"num_spec": 3, "pcp_size": 1, "local_num_heads": 8, **overrides}
    state_dtype = layer_config.pop("state_dtype", torch.bfloat16)
    max_num_seqs = layer_config.pop("max_num_seqs", 16)
    layer = SimpleNamespace(
        A_log=SimpleNamespace(device=torch.device("cpu")),
        get_state_dtype=lambda: (torch.bfloat16, state_dtype),
        **layer_config,
    )

    result = model_kda.Glm5NextLinearAttention._init_chunked_verify_workspace(layer, max_num_seqs)

    if expected_workspace:
        assert result is workspace
        manager.get_persistent_resource.assert_called_once()
    else:
        assert result is None
        manager.get_persistent_resource.assert_not_called()


@pytest.fixture
def parallel_groups(monkeypatch):
    monkeypatch.setattr(
        model_kda,
        "get_ascend_config",
        lambda: SimpleNamespace(
            finegrained_tp_config=SimpleNamespace(qkv_iproj_tensor_parallel_size=1),
        ),
    )
    # Exercise inherited vLLM loaders without Ascend's OOT class replacement.
    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.delitem(custom_op.op_registry_oot, name, raising=False)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter, "get_tensor_model_parallel_world_size", lambda: linear.get_tensor_model_parallel_world_size()
    )
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: linear.get_tensor_model_parallel_rank())
    # Exercise shard loaders and collectives without platform GEMM setup.
    monkeypatch.setattr(
        linear,
        "dispatch_unquantized_gemm",
        lambda backend: lambda layer, x, weight, bias: torch.nn.functional.linear(x, weight, bias),
    )
    group = SimpleNamespace(world_size=4, rank_in_group=2, all_gather=Mock(), all_reduce=Mock())
    monkeypatch.setattr(model_kda, "get_pcp_group", lambda: group)
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: group)
    monkeypatch.setattr(
        head_parallel,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=linear.get_tensor_model_parallel_world_size(),
            rank_in_group=linear.get_tensor_model_parallel_rank(),
        ),
    )
    return group


def test_worker_serialization_resolves_lazy_projection_class():
    cls = model_kda._get_kda_projection_cls(True)
    assert ForkingPickler.loads(ForkingPickler.dumps(cls)) is cls


@pytest.mark.parametrize("loader_name", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
@pytest.mark.parametrize("group_kind", ["tp", "pcp", "explicit"])
def test_merged_projection_loads_heads_and_replicates_low_rank_shards(
    monkeypatch, parallel_groups, loader_name, rank, group_kind
):
    sizes = [8, 8, 8, 4, 2, 2]
    group = None
    if group_kind == "tp":
        parallel_groups.world_size = 1
        parallel_groups.rank_in_group = 0
        monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 4)
        monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: rank)
    elif group_kind == "explicit":
        # QKV IProj TP owns its shard rank and size independently of PCP.
        parallel_groups.world_size = 2
        parallel_groups.rank_in_group = 1
        group = SimpleNamespace(world_size=4, rank_in_group=rank)
    else:
        parallel_groups.rank_in_group = rank
    layer = model_kda._make_kda_input_projection(
        3, sizes, use_pcp_head_sharding=group_kind == "pcp", tp_group=group, bias=False, params_dtype=torch.float32
    )
    weights = [
        torch.arange(size * 3, dtype=torch.float32).reshape(size, 3) + 100 * sid for sid, size in enumerate(sizes)
    ]
    expected = []
    for sid, weight in enumerate(weights):
        getattr(layer, loader_name)(layer.weight, weight, sid)
        expected.append(weight if sid in (4, 5) else weight.chunk(4)[rank])
        assert layer.tp_rank == layer.weight.tp_rank == rank
    x = torch.tensor([[1.0, 2.0, 3.0]])
    torch.testing.assert_close(layer(x)[0], x @ torch.cat(expected).T)
    assert layer.tp_size == layer.weight.tp_size == 4
    assert sizes == [8, 8, 8, 4, 2, 2]
    parallel_groups.all_gather.assert_not_called()


@pytest.mark.parametrize("loader_name", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("gather_output", [False, True])
def test_pcp_column_projection_gathers_with_pcp_group(parallel_groups, loader_name, gather_output):
    layer = head_parallel.HeadParallelColumnLinear(
        3, 8, bias=False, gather_output=gather_output, params_dtype=torch.float32
    )
    weight = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    getattr(layer, loader_name)(layer.weight, weight)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    local = x @ weight[4:6].T
    gathered = x @ weight.T
    parallel_groups.all_gather.return_value = gathered
    torch.testing.assert_close(layer(x)[0], gathered if gather_output else local)
    if gather_output:
        torch.testing.assert_close(parallel_groups.all_gather.call_args.args[0], local)
        assert parallel_groups.all_gather.call_args.kwargs == {"dim": -1}
    else:
        parallel_groups.all_gather.assert_not_called()


@pytest.mark.parametrize("loader_name", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("input_is_parallel", [False, True])
def test_pcp_output_projection_loads_input_heads_and_reduces_over_pcp(parallel_groups, loader_name, input_is_parallel):
    layer = head_parallel.HeadParallelRowLinear(
        8, 3, bias=False, input_is_parallel=input_is_parallel, params_dtype=torch.float32
    )
    weight = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    getattr(layer, loader_name)(layer.weight, weight)
    torch.testing.assert_close(layer.weight, weight[:, 4:6])
    assert layer.tp_rank == layer.weight.tp_rank == 2
    assert layer.tp_size == layer.weight.tp_size == 4
    x = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    local = x[:, 4:6] @ weight[:, 4:6].T
    full = x @ weight.T
    parallel_groups.all_reduce.return_value = full
    output = layer(x[:, 4:6] if input_is_parallel else x)[0]
    torch.testing.assert_close(output, full)
    torch.testing.assert_close(parallel_groups.all_reduce.call_args.args[0], local)


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "input_proj_tp_size"),
    [(1, 1, 1), (1, 2, 1), (1, 4, 1), (2, 1, 1), (2, 4, 1), (4, 2, 1), (1, 1, 2), (1, 1, 4), (1, 1, 8)],
)
@pytest.mark.parametrize(
    ("cudagraph_mode", "needs_output_buffer"),
    [
        (CUDAGraphMode.NONE, False),
        (CUDAGraphMode.PIECEWISE, True),
        (CUDAGraphMode.FULL, False),
        (CUDAGraphMode.FULL_DECODE_ONLY, False),
        (CUDAGraphMode.FULL_AND_PIECEWISE, True),
    ],
)
@pytest.mark.parametrize("static_output_bias", [False, True])
def test_kda_projection_and_state_sharding_follow_tp_times_pcp(
    monkeypatch,
    parallel_groups,
    tp_size,
    pcp_size,
    input_proj_tp_size,
    cudagraph_mode,
    needs_output_buffer,
    static_output_bias,
    recover,
):
    # Construct the complete KDA layer to catch mismatched projection, gate,
    # convolution, and cache dimensions, including joint TP and PCP.
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: tp_size - 1)
    parallel_groups.world_size = pcp_size
    parallel_groups.rank_in_group = pcp_size - 1
    input_proj_tp_group = SimpleNamespace(world_size=input_proj_tp_size, rank_in_group=input_proj_tp_size - 1)
    monkeypatch.setattr(model_kda, "get_qkv_iproj_tp_group", lambda: input_proj_tp_group)
    monkeypatch.setattr(
        model_kda,
        "get_ascend_config",
        lambda: SimpleNamespace(
            finegrained_tp_config=SimpleNamespace(qkv_iproj_tensor_parallel_size=input_proj_tp_size),
        ),
    )
    config = SimpleNamespace(
        model_type="glm5_next",
        hidden_act="silu",
        rms_norm_eps=1e-6,
        hidden_size=16,
        linear_head_dim=128,
        linear_num_heads=8,
        linear_conv_kernel_dim=4,
        linear_lower_bound=-4,
    )
    vllm_config = SimpleNamespace(
        parallel_config=ParallelConfig(tensor_parallel_size=tp_size, prefill_context_parallel_size=pcp_size),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=config, hf_text_config=config),
        cache_config=CacheConfig(use_replayssm=recover, enable_prefix_caching=False),
        mamba_config=SimpleNamespace(enable_stochastic_rounding=False),
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer") if pcp_size > 1 else None,
        speculative_config=SimpleNamespace(num_speculative_tokens=3) if recover else None,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        quant_config=None,
        compilation_config=SimpleNamespace(static_forward_context={}, cudagraph_mode=cudagraph_mode),
    )
    if recover:
        validate_glm_recoverssm(vllm_config)

    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", head_parallel.get_tp_group)
    monkeypatch.setattr(model_kda, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(gdn_base, "get_tensor_model_parallel_world_size", linear.get_tensor_model_parallel_world_size)
    monkeypatch.setattr(gdn_base, "get_tensor_model_parallel_rank", linear.get_tensor_model_parallel_rank)
    monkeypatch.setattr(model_kda, "get_current_vllm_config", lambda: vllm_config)

    class _OutCapableNorm(torch.nn.Module):
        supports_out = True

        def __init__(self) -> None:
            super().__init__()
            self.last_out: torch.Tensor | None = None

        def forward(self, x, gate, *, out=None):
            self.last_out = out
            return torch.mul(x, gate, out=out)

    monkeypatch.setattr("vllm_ascend.utils.register_ascend_fla_customop", lambda: _OutCapableNorm)
    monkeypatch.setattr(
        "vllm.third_party.flash_linear_attention.ops.kda.FusedRMSNormGated",
        lambda *args, **kwargs: _OutCapableNorm(),
    )
    if static_output_bias:
        row_init = model_kda.RowParallelLinear.__init__

        def init_static_row(self, *args, **kwargs):
            row_init(self, *args, **kwargs)
            self.register_parameter(
                "quant_bias", torch.nn.Parameter(torch.zeros(self.output_size), requires_grad=False)
            )

        monkeypatch.setattr(model_kda.RowParallelLinear, "__init__", init_static_row)
    if not recover:

        def unexpected_workspace(*args, **kwargs):
            pytest.fail("Chunked Verify workspace initialization requires RecoverSSM")

        monkeypatch.setattr(model_kda.Glm5NextLinearAttention, "_init_chunked_verify_workspace", unexpected_workspace)
    layer = model_kda.Glm5NextLinearAttention(config, vllm_config, prefix="model.layers.0.linear_attn")
    assert layer.use_recoverssm is recover
    assert layer._needs_output_buffer is needs_output_buffer
    assert layer._reuse_norm_output is (not needs_output_buffer)
    if pcp_size == 1 and input_proj_tp_size == 1:
        with monkeypatch.context() as m, torch.inference_mode():
            gate = torch.full((2, layer.local_num_heads, layer.head_dim), 2.0, dtype=torch.bfloat16)
            core_states = torch.ones((2, layer.local_num_heads * layer.head_dim), dtype=torch.bfloat16)
            m.setattr(layer, "_input_projection", lambda _: (core_states, None, None, gate))
            core_mock = Mock(side_effect=lambda qkv, g1, beta, out: out.copy_(qkv.view_as(out)))
            m.setattr(layer, "_forward_core", core_mock)
            m.setattr(layer.o_proj, "forward", lambda x: (x, None))
            out = layer._forward_regular_tp(torch.ones((2, config.hidden_size), dtype=torch.bfloat16))
            core_buf = core_mock.call_args.args[3]
            assert (layer.o_norm.last_out is core_buf) is (not needs_output_buffer)
            assert (out.data_ptr() == core_buf.data_ptr()) is (not needs_output_buffer)
    assert layer.pcp_group is parallel_groups
    assert layer.pcp_size == pcp_size
    assert layer.pcp_rank == pcp_size - 1
    size = tp_size * pcp_size
    rank = size - 1
    assert layer.tp_size == size and layer.tp_rank == rank
    assert layer.local_num_heads == 8 // size
    if recover:
        assert layer.recoverssm_records is not None
        assert layer.recoverssm_records.correction.shape == (4, 8 // size, 4, 128)
        assert layer.recoverssm_records.key_gate.shape == (4, 8 // size, 4, 256)
        assert layer.recoverssm_records.correction.dtype == torch.float32
        assert layer.recoverssm_records.key_gate.dtype is torch.bfloat16
    else:
        assert layer.recoverssm_records is None
    assert layer.local_projection_size == 1024 // size
    assert layer.use_pcp_head_sharding == (pcp_size > 1)
    assert isinstance(layer.in_proj_qkvbfg_a, head_parallel.HeadParallelMergedColumnLinear) == (
        layer.use_pcp_head_sharding or input_proj_tp_size > 1
    )
    assert isinstance(layer.o_proj, head_parallel.HeadParallelRowLinear) == layer.use_pcp_head_sharding
    for name in ("f_b_proj", "g_b_proj", "conv1d"):
        projection = getattr(layer, name)
        assert isinstance(projection, head_parallel.HeadParallelColumnLinear) == layer.use_pcp_head_sharding
        assert projection.weight.shape[0] == (3 if name == "conv1d" else 1) * 1024 // size
    projection_size = input_proj_tp_size if input_proj_tp_size > 1 else size
    assert layer.in_proj_qkvbfg_a.weight.shape[0] == 3 * 1024 // projection_size + 8 // projection_size + 2 * 128
    assert layer.o_proj.weight.shape == (16, 1024 // size)
    if static_output_bias:
        assert layer.o_proj.quant_bias.shape == (16,)
    assert layer.get_state_shape() == Glm5NextForCausalLM.get_mamba_state_shape_from_config(vllm_config)
    assert layer.get_state_shape()[1] == (8 // size, 128, 128)

    dt_bias = torch.arange(1024, dtype=torch.float32)
    layer.dt_bias.weight_loader(layer.dt_bias, dt_bias)
    torch.testing.assert_close(layer.dt_bias, dt_bias.chunk(size)[rank])
    a_log = torch.arange(8, dtype=torch.float32)
    layer.A_log.weight_loader(layer.A_log, a_log)
    torch.testing.assert_close(layer.A_log.flatten(), a_log.chunk(size)[rank])


def test_pcp_head_count_must_be_divisible(monkeypatch, parallel_groups):
    with pytest.raises(AssertionError):
        head_parallel.HeadParallelColumnLinear(3, 6, bias=False)


@pytest.mark.parametrize("loader_name", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("gather_output", [False, True])
def test_explicit_column_projection_group_loads_and_gathers_independently(
    monkeypatch, parallel_groups, loader_name, gather_output
):
    tp_group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=Mock())
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: tp_group)
    group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=Mock())
    layer = head_parallel.HeadParallelColumnLinear(
        8, 8, tp_group=group, bias=False, gather_output=gather_output, params_dtype=torch.float32
    )
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    getattr(layer, loader_name)(layer.weight, weight)
    assert layer.tp_rank == layer.weight.tp_rank == 1
    assert layer.tp_size == layer.weight.tp_size == 2
    torch.testing.assert_close(layer.weight, weight[4:])
    x = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    local = x @ weight[4:].T
    full = x @ weight.T
    group.all_gather.return_value = full
    torch.testing.assert_close(layer(x)[0], full if gather_output else local)
    if gather_output:
        torch.testing.assert_close(group.all_gather.call_args.args[0], local)
        assert group.all_gather.call_args.kwargs == {"dim": -1}
    else:
        group.all_gather.assert_not_called()
    parallel_groups.all_gather.assert_not_called()
    tp_group.all_gather.assert_not_called()


@pytest.mark.parametrize("reduce_results", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_joint_output_projection_reduces_pcp_before_optional_tp(monkeypatch, parallel_groups, reduce_results, packed):
    tp_group = SimpleNamespace(world_size=2, rank_in_group=1, all_reduce=Mock())
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: tp_group)
    layer = head_parallel.HeadParallelRowLinear(
        16, 3, bias=False, reduce_results=reduce_results, params_dtype=torch.float32
    )
    weight = torch.arange(48, dtype=torch.float32).reshape(3, 16)
    layer.weight.weight_loader(layer.weight, weight)
    assert layer.tp_rank == 6
    torch.testing.assert_close(layer.weight, weight[:, 12:14])

    x = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
    local = x[:, 12:14] @ weight[:, 12:14].T
    pcp_sum = x[:, 8:] @ weight[:, 8:].T
    full = x @ weight.T
    indices = torch.tensor([0, 7, 1, 6, 2, 5, 3, 4]) if packed else None
    parallel_groups.reduce_scatter = Mock()
    if packed:
        local_rows = indices.chunk(parallel_groups.world_size)[parallel_groups.rank_in_group]
        pcp_sum, full = pcp_sum[local_rows], full[local_rows]
        parallel_groups.reduce_scatter.return_value = pcp_sum
    else:
        parallel_groups.all_reduce.return_value = pcp_sum
    tp_group.all_reduce.return_value = full

    torch.testing.assert_close(layer(x[:, 12:14], pcp_output_indices=indices)[0], full if reduce_results else pcp_sum)
    if packed:
        parallel_groups.all_reduce.assert_not_called()
        torch.testing.assert_close(parallel_groups.reduce_scatter.call_args.args[0], local[indices])
        assert parallel_groups.reduce_scatter.call_args.kwargs == {"dim": 0}
    else:
        parallel_groups.reduce_scatter.assert_not_called()
        torch.testing.assert_close(parallel_groups.all_reduce.call_args.args[0], local)
    if reduce_results:
        tp_group.all_reduce.assert_called_once_with(pcp_sum)
    else:
        tp_group.all_reduce.assert_not_called()


@torch.inference_mode()
def test_pcp_agmm_eligibility(monkeypatch):
    device = SimpleNamespace(type="npu")
    # TP x PCP weight shards can outnumber the ranks in the PCP collective.
    layer = Mock(
        spec=linear.ColumnParallelLinear,
        bias=None,
        gather_output=False,
        custom_op=None,
        quant_method=linear.UnquantizedLinearMethod(),
        tp_size=16,
    )
    ND, NZ = ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ
    group = Mock(rank_in_group=1)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "pcp"
    output = object()
    agmm_op = Mock(return_value=(output, None))
    monkeypatch.setattr(agmm.torch_npu, "npu_all_gather_base_mm", agmm_op, raising=False)
    monkeypatch.setattr(agmm.torch_npu, "get_npu_format", lambda t: t.npu_format, raising=False)

    def can_fuse(ranks=2, width=256, dtype=torch.bfloat16, formats=(ND, ND)):
        group.world_size = ranks
        x = Mock(device=device, dtype=dtype, ndim=2, shape=(4, width), npu_format=formats[0])
        layer.weight = Mock(device=device, dtype=dtype, ndim=2, shape=(16, width), npu_format=formats[1])
        x.numel.return_value = 4 * width
        layer.weight.numel.return_value = 16 * width
        layer.weight.is_contiguous.return_value = True
        return agmm.try_pcp_all_gather_matmul(layer, x, group) is output

    assert can_fuse()
    assert agmm_op.call_args.args[2:] == ("pcp", 2)
    assert agmm_op.call_args.kwargs == {"gather_output": True, "comm_mode": "aiv"}
    assert can_fuse(ranks=4, width=65534)
    assert can_fuse(ranks=8)
    for dtype in (torch.float16, torch.float32):
        assert not can_fuse(dtype=dtype)
    for formats in ((ND, NZ), (NZ, ND), (NZ, NZ)):
        assert not can_fuse(formats=formats)
    assert not can_fuse(width=255)
    assert not can_fuse(width=65535)
    assert not can_fuse(ranks=3)
    assert not can_fuse(ranks=16)
    layer.gather_output = True
    assert not can_fuse()
    layer.gather_output = False
    layer.bias = torch.zeros(16)
    assert not can_fuse()
    layer.bias, layer.quant_method = None, object()
    assert not can_fuse()


@pytest.mark.parametrize(
    "chip,can_fuse", [(AscendDeviceType.A3, True), (AscendDeviceType.A3, False), (AscendDeviceType.A2, True)]
)
def test_pcp_input_projection_restores_request_order(monkeypatch, parallel_groups, chip, can_fuse):
    monkeypatch.setattr(model_kda, "get_current_hardware_profile", lambda: get_hardware_profile(chip))
    projection = head_parallel.HeadParallelColumnLinear(
        2, 12, bias=False, gather_output=False, params_dtype=torch.float32
    )
    projection.weight_loader(projection.weight, torch.arange(24, dtype=torch.float32).reshape(12, 2))
    layer = SimpleNamespace(
        in_proj_qkvbfg_a=projection, pcp_group=parallel_groups, _finish_input_projection=lambda x: x
    )
    gathered = torch.arange(16, dtype=torch.float32).view(8, 2)
    restore = torch.tensor([6, 0, 3])
    local = gathered[4:6]
    expected = gathered[restore] @ projection.weight.t()
    fused = Mock(return_value=gathered @ projection.weight.t() if can_fuse else None)
    monkeypatch.setattr(agmm, "try_pcp_all_gather_matmul", fused)
    parallel_groups.all_gather.return_value = gathered

    output = model_kda.Glm5NextLinearAttention._pcp_input_projection(layer, local, restore)
    torch.testing.assert_close(output, expected)
    if chip == AscendDeviceType.A3:
        fused.assert_called_once_with(projection, local, parallel_groups)
    else:
        fused.assert_not_called()
    if chip == AscendDeviceType.A3 and can_fuse:
        parallel_groups.all_gather.assert_not_called()
    else:
        parallel_groups.all_gather.assert_called_once_with(local, dim=0)


@pytest.mark.parametrize("indexed_norm", [False, True])
def test_pcp_prefill_selects_rows_once_and_reduces_tp(monkeypatch, parallel_groups, indexed_norm):
    monkeypatch.setattr(model_kda, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    tp = SimpleNamespace(world_size=2, rank_in_group=1, all_reduce=lambda x: x * 2)
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: tp)
    projection = head_parallel.HeadParallelRowLinear(16, 3, bias=False, params_dtype=torch.float32)
    projection.weight.weight_loader(projection.weight, torch.arange(48, dtype=torch.float32).reshape(3, 16))
    mapping = torch.tensor([0, 6, 1, 5, 2, 4, 3, 0])
    context = SimpleNamespace(
        padded_gather_idx=mapping, global_batch=SimpleNamespace(is_prefilling_np=torch.tensor([True]))
    )
    x = torch.arange(14, dtype=torch.float32).view(1, 7, 1, 2)
    normalized = x[:, mapping] if indexed_norm else x
    norm = Mock(supports_token_indices=indexed_norm, return_value=normalized)
    layer = SimpleNamespace(pcp_size=4, is_pcp_decode_sharded=False, o_norm=norm, o_proj=projection)

    group = parallel_groups
    group.reduce_scatter = Mock(
        side_effect=lambda rows, dim: (rows * group.world_size).chunk(group.world_size, dim=dim)[group.rank_in_group]
    )
    local_indices = mapping.chunk(group.world_size)[group.rank_in_group]
    expected = x[0, local_indices, 0] @ projection.weight.t() * (group.world_size * tp.world_size)
    output = model_kda.Glm5NextLinearAttention._output_projection(layer, x, x, local_indices.numel(), None, context)
    torch.testing.assert_close(output, expected)
    assert norm.call_args.kwargs.get("token_indices") is (mapping if indexed_norm else None)
    group.reduce_scatter.assert_called_once()

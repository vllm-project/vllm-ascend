# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

agmm = pytest.importorskip(
    "vllm.model_executor.kernels.linear.agmm",
    reason="requires the upstream fused GEMM-comm framework",
)
mmrs = pytest.importorskip(
    "vllm.model_executor.kernels.linear.mmrs",
    reason="requires the upstream fused GEMM-comm framework",
)

from vllm.model_executor.layers import linear as upstream_linear  # noqa: E402

from tests.ut.ops.test_mmrs import make_config, make_layer  # noqa: E402
from vllm_ascend.ops import fused_gemm_comm, linear  # noqa: E402
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ  # noqa: E402

ATTENTION_LAYER_NAME = "model.layers.0.self_attn.attn"


@pytest.fixture
def harness():
    layer = make_layer()
    config = make_config()
    group = Mock(world_size=2, rank_in_group=0)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "original-tp"
    metadata = SimpleNamespace(num_prefills=1, num_decodes=0)
    context = SimpleNamespace(attn_metadata={ATTENTION_LAYER_NAME: metadata})
    profile = Mock()
    profile.supports.return_value = True
    with (
        patch.object(fused_gemm_comm, "get_tp_group", return_value=group),
        patch.object(fused_gemm_comm, "get_current_hardware_profile", return_value=profile),
        patch.object(
            fused_gemm_comm.torch_npu, "get_npu_format", return_value=fused_gemm_comm.ACL_FORMAT_FRACTAL_ND, create=True
        ) as weight_format,
        patch.object(fused_gemm_comm.torch_npu, "npu_mm_reduce_scatter_base", create=True),
        patch.object(fused_gemm_comm.DeviceOperator, "npu_mm_reduce_scatter_base") as fused,
    ):
        kernel = fused_gemm_comm.AscendMMReduceScatterMMRSKernel(
            min_tokens=1,
            max_tokens=65535,
            attention_layer_name=ATTENTION_LAYER_NAME,
        )
        assert kernel.initialize(layer, config)
        yield SimpleNamespace(
            layer=layer,
            config=config,
            kernel=kernel,
            group=group,
            metadata=metadata,
            context=context,
            profile=profile,
            fused=fused,
            weight_format=weight_format,
        )


def test_supported_layer_can_implement(harness):
    assert fused_gemm_comm.AscendMMReduceScatterMMRSKernel.can_implement(harness.layer, harness.config)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("reduce_results", True),
        ("input_is_parallel", False),
        ("disable_tp", True),
        ("bias", torch.ones(32)),
        ("tp_size", 16),
        ("quant_method", object()),
        ("weight", torch.ones(32, 256, dtype=torch.float16)),
        ("weight", torch.ones(16, 256, dtype=torch.bfloat16)),
        ("weight", torch.ones(32, 128, dtype=torch.bfloat16)),
    ],
)
def test_static_layer_gates(harness, attribute, value):
    setattr(harness.layer, attribute, value)
    assert not fused_gemm_comm.AscendMMReduceScatterMMRSKernel.can_implement(harness.layer, harness.config)


@pytest.mark.parametrize("gate", ["lora", "decode_node", "pcp", "dcp", "hardware", "native_op"])
def test_config_and_hardware_gates(harness, gate):
    if gate == "lora":
        harness.config.lora_config = object()
    elif gate == "decode_node":
        harness.config.kv_transfer_config = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    elif gate == "pcp":
        harness.config.parallel_config.prefill_context_parallel_size = 2
    elif gate == "dcp":
        harness.config.parallel_config.decode_context_parallel_size = 2
    elif gate == "hardware":
        harness.profile.supports.return_value = False

    if gate == "native_op":
        with patch.object(fused_gemm_comm.torch_npu, "npu_mm_reduce_scatter_base", None):
            assert not fused_gemm_comm.AscendMMReduceScatterMMRSKernel.can_implement(harness.layer, harness.config)
    else:
        assert not fused_gemm_comm.AscendMMReduceScatterMMRSKernel.can_implement(harness.layer, harness.config)


@pytest.mark.parametrize("tokens,expected", [(0, False), (255, False), (256, True), (16383, True), (16384, False)])
def test_default_token_window(harness, tokens, expected):
    kernel = fused_gemm_comm.AscendMMReduceScatterMMRSKernel(attention_layer_name=ATTENTION_LAYER_NAME)
    kernel.initialize(harness.layer, harness.config)
    x = torch.empty(tokens, 256, dtype=torch.bfloat16)
    assert kernel.should_run(x, harness.context) is expected


def test_empty_input_is_rejected_with_zero_minimum(harness):
    kernel = fused_gemm_comm.AscendMMReduceScatterMMRSKernel(
        min_tokens=0,
        max_tokens=65535,
        attention_layer_name=ATTENTION_LAYER_NAME,
    )
    kernel.initialize(harness.layer, harness.config)
    assert not kernel.should_run(torch.empty(0, 256, dtype=torch.bfloat16), harness.context)


@pytest.mark.parametrize("prefills,decodes,expected", [(1, 0, True), (0, 1, False), (1, 1, False)])
def test_only_pure_prefill_runs(harness, prefills, decodes, expected):
    harness.metadata.num_prefills = prefills
    harness.metadata.num_decodes = decodes
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    assert harness.kernel.should_run(x, harness.context) is expected


@pytest.mark.parametrize("metadata", [None, {}, {"another.attn": SimpleNamespace(num_prefills=1, num_decodes=0)}])
def test_missing_or_unrelated_metadata_does_not_run(harness, metadata):
    harness.context.attn_metadata = metadata
    assert not harness.kernel.should_run(torch.ones(2, 256, dtype=torch.bfloat16), harness.context)
    assert not harness.kernel.should_run(torch.ones(2, 256, dtype=torch.bfloat16), None)


def test_shared_metadata_does_not_require_layer_name(harness):
    kernel = fused_gemm_comm.AscendMMReduceScatterMMRSKernel(min_tokens=1, max_tokens=65535)
    kernel.initialize(harness.layer, harness.config)
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    assert not kernel.should_run(x, harness.context)
    harness.context.attn_metadata = harness.metadata
    assert kernel.should_run(x, harness.context)


def test_factory_resolves_o_proj_attention_metadata(harness):
    harness.config.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="test"))
    kernel = mmrs.MMRSFactory.create(harness.layer, harness.config)
    assert isinstance(kernel, fused_gemm_comm.AscendMMReduceScatterMMRSKernel)
    assert kernel.attention_layer_name == ATTENTION_LAYER_NAME
    assert kernel.should_run(torch.ones(256, 256, dtype=torch.bfloat16), harness.context)


@pytest.mark.parametrize("bad_case", ["input_dtype", "input_rank", "small_k", "weight_dtype", "weight_shape", "format"])
def test_runtime_layout_gates(harness, bad_case):
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    if bad_case == "input_dtype":
        x = x.float()
    elif bad_case == "input_rank":
        x = x[0]
    elif bad_case == "small_k":
        x = x[:, :128]
    elif bad_case == "weight_dtype":
        harness.layer.weight = harness.layer.weight.float()
    elif bad_case == "weight_shape":
        harness.layer.weight = harness.layer.weight.t().contiguous()
    elif bad_case == "format":
        harness.weight_format.return_value = ACL_FORMAT_FRACTAL_NZ
    assert not harness.kernel.should_run(x, harness.context)


def test_fused_call_pads_and_matches_gemm_plus_reduce_scatter(harness):
    h = harness
    x = torch.arange(3 * 256).remainder(4).reshape(3, 256).to(torch.bfloat16)
    assert h.kernel.should_run(x, h.context)

    def scatter(value):
        padded = torch.nn.functional.pad(value, (0, 0, 0, (-value.shape[0]) % h.group.world_size))
        return (padded * h.group.world_size).chunk(h.group.world_size, dim=0)[h.group.rank_in_group]

    def fused_projection(x1, x2, hcom, world_size, **kwargs):
        assert x1.shape[0] % world_size == 0
        return scatter(x1.float().matmul(x2.float()).to(x1.dtype))

    h.fused.side_effect = fused_projection
    expected = scatter(x.float().matmul(h.layer.weight.t().float()).to(x.dtype))
    actual = h.kernel(x, h.layer)

    # Three tokens on TP=2 produce the same two-row padded shard as the fallback.
    assert actual.shape == (2, h.layer.output_size)
    torch.testing.assert_close(actual, expected)
    args, kwargs = h.fused.call_args
    assert args[0].shape == (4, 256)
    assert torch.count_nonzero(args[0][3:]) == 0
    assert args[1].shape == (256, 32)
    assert args[1].untyped_storage().data_ptr() == h.layer.weight.untyped_storage().data_ptr()
    assert args[2:4] == ("original-tp", 2)
    assert kwargs == {"reduce_op": "sum"}
    h.group.device_group._get_backend.assert_called_once_with(torch.device("npu"))


LAYER_CASES = [
    (
        linear.AscendColumnParallelLinear,
        {"input_size": 256, "output_size": 64},
        "_agmm_kernel",
    ),
    (
        linear.AscendQKVParallelLinear,
        {"hidden_size": 256, "head_size": 64, "total_num_heads": 4},
        "_agmm_kernel",
    ),
    (
        linear.AscendMergedColumnParallelLinear,
        {"input_size": 256, "output_sizes": [64, 64]},
        "_agmm_kernel",
    ),
    (
        linear.AscendRowParallelLinear,
        {"input_size": 512, "output_size": 64, "reduce_results": False},
        "_mmrs_kernel",
    ),
]


def build_layer(layer_cls, kwargs, *, fused=True, custom_op=None):
    kernel = Mock()
    factory = mmrs.MMRSFactory if kwargs.get("reduce_results") is False else agmm.AGMMFactory
    config = SimpleNamespace(kernel_config=SimpleNamespace(linear_backend="auto"))
    with (
        patch.object(linear, "get_parallel_op", return_value=(custom_op, 0, 2)),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=0, world_size=2),
        ),
        patch.object(linear, "vllm_version_is", return_value=False),
        patch.object(upstream_linear, "get_current_vllm_config_or_none", return_value=config),
        patch.object(factory, "create", return_value=kernel) as create,
    ):
        layer = layer_cls(
            **kwargs,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix="model.layers.0.projection",
            fused_gemm_comms=fused,
        )
    return layer, kernel, create


@pytest.mark.parametrize("layer_cls,kwargs,kernel_attr", LAYER_CASES)
def test_linear_opt_in_binds_kernel(layer_cls, kwargs, kernel_attr):
    layer, kernel, create = build_layer(layer_cls, kwargs)
    assert layer.fused_gemm_comms
    assert getattr(layer, kernel_attr) is kernel
    create.assert_called_once()


@pytest.mark.parametrize("layer_cls,kwargs,kernel_attr", LAYER_CASES)
def test_linear_default_does_not_bind_kernel(layer_cls, kwargs, kernel_attr):
    layer, _, create = build_layer(layer_cls, kwargs, fused=False)
    assert not layer.fused_gemm_comms
    assert getattr(layer, kernel_attr) is None
    create.assert_not_called()


@pytest.mark.parametrize("layer_cls,kwargs,kernel_attr", LAYER_CASES)
def test_custom_op_disables_layer_fusion(layer_cls, kwargs, kernel_attr):
    custom_op = Mock()
    layer, _, create = build_layer(layer_cls, kwargs, custom_op=custom_op)
    assert layer.custom_op is custom_op
    assert not layer.fused_gemm_comms
    assert getattr(layer, kernel_attr) is None
    create.assert_not_called()


def test_row_all_reduce_mode_does_not_bind_mmrs():
    kwargs = {"input_size": 512, "output_size": 64, "reduce_results": True}
    with (
        patch.object(linear, "get_parallel_op", return_value=(None, 0, 2)),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=0, world_size=2),
        ),
        patch.object(
            upstream_linear,
            "get_current_vllm_config_or_none",
            return_value=SimpleNamespace(kernel_config=SimpleNamespace(linear_backend="auto")),
        ),
        patch.object(mmrs.MMRSFactory, "create") as create,
    ):
        layer = linear.AscendRowParallelLinear(
            **kwargs,
            bias=False,
            params_dtype=torch.bfloat16,
            fused_gemm_comms=True,
        )
    assert layer.fused_gemm_comms
    assert layer._mmrs_kernel is None
    create.assert_not_called()

# SPDX-License-Identifier: Apache-2.0

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.kimi_k3 import kimi_k3
from vllm_ascend.ops import linear_op


@pytest.mark.parametrize(
    "localtp,prefills,decodes,full_decode,expected",
    [
        (False, 0, 1, False, "native"),
        (True, 0, 0, True, "native"),
        (False, 1, 0, False, "cann"),
        (False, 1, 1, False, "default"),
        (True, 1, 0, False, "default"),
    ],
)
def test_kimi_projection_dispatch(monkeypatch, localtp, prefills, decodes, full_decode, expected):
    weight, activation, out = (torch.empty(1) for _ in range(3))
    projection = SimpleNamespace(weight=weight)
    native = Mock(return_value=out)
    cann = Mock(return_value=out)
    monkeypatch.setattr(kimi_k3, "_kimi_cann_prefill", cann)
    monkeypatch.setattr(torch.ops._C_ascend, "kimi_mm_reducescatter", native, raising=False)
    monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: True)
    metadata = SimpleNamespace(num_prefills=prefills, num_decodes=decodes)
    runtime_mode = kimi_k3.CUDAGraphMode.FULL if full_decode else kimi_k3.CUDAGraphMode.NONE
    context = SimpleNamespace(attn_metadata=metadata, cudagraph_runtime_mode=runtime_mode)
    monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: context)
    graph_config = SimpleNamespace(cudagraph_mode=kimi_k3.CUDAGraphMode.FULL_DECODE_ONLY)
    monkeypatch.setattr(kimi_k3, "get_current_vllm_config", lambda: SimpleNamespace(compilation_config=graph_config))
    monkeypatch.setattr(kimi_k3, "is_rl_weight_update_enabled", lambda config: False)
    all_reduce = Mock(side_effect=AssertionError("Python must not perform the setup collective"))
    monkeypatch.setattr(linear_op.dist, "all_reduce", all_reduce)

    result = kimi_k3._kimi_o_proj(
        projection,
        "hccl-name",
        activation,
        out,
        localtp=localtp,
        group_size=4,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False)),
    )

    if expected == "native":
        assert result is out
        native.assert_called_once_with(weight, "hccl-name", activation, out)
        cann.assert_not_called()
    elif expected == "cann":
        assert result is out
        native.assert_not_called()
        cann.assert_called_once_with(weight, "hccl-name", activation, out, 4)
    else:
        assert result is None
        native.assert_called_once_with(weight, "hccl-name")
        cann.assert_not_called()
    all_reduce.assert_not_called()


@pytest.mark.parametrize("sleep_mode,weight_update", [(True, False), (False, True)])
def test_kimi_native_skips_unsupported_weight_lifecycles(monkeypatch, sleep_mode, weight_update):
    native = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "kimi_mm_reducescatter", native, raising=False)
    monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(kimi_k3, "is_rl_weight_update_enabled", lambda config: weight_update)
    config = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=sleep_mode))

    assert kimi_k3._kimi_o_proj(None, "hccl", None, None, localtp=False, group_size=8, vllm_config=config) is None
    native.assert_not_called()


def layer():
    return SimpleNamespace(
        bias=None,
        skip_bias_add=False,
        return_bias=True,
        quant_method=Mock(),
        prefix="model.layers.0.self_attn.o_proj",
        input_is_parallel=True,
        reduce_results=False,
        input_size_per_partition=1536,
        output_size=7168,
    )


@pytest.mark.parametrize("a5", [False, True])
@pytest.mark.parametrize("localtp", [False, True])
@pytest.mark.parametrize("unquantized", [False, True])
def test_kimi_o_proj_binds_only_one_hccl_group(monkeypatch, a5, localtp, unquantized):
    projection = layer()
    projection.weight = torch.empty((7168, 1536), dtype=torch.bfloat16)
    if not unquantized:
        projection.quant_method = SimpleNamespace()
    backend = SimpleNamespace(get_hccl_comm_name=Mock(return_value="hccl"))
    group = SimpleNamespace(
        world_size=4, rank_in_group=2, device_group=SimpleNamespace(_get_backend=Mock(return_value=backend))
    )
    get_tp = Mock(return_value=group)
    get_otp = Mock(return_value=group)
    monkeypatch.setattr(kimi_k3, "get_tp_group", get_tp)
    monkeypatch.setattr(linear_op, "get_otp_group", get_otp)
    monkeypatch.setattr(kimi_k3, "is_950", lambda: a5)
    monkeypatch.setattr(kimi_k3, "UnquantizedLinearMethod", Mock)
    original = linear_op.OProjRowParallelOp(projection) if localtp else None
    projection.custom_op = original
    decoder = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=projection), use_sequence_parallel=True, use_attn_residuals=True
    )
    config = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False))

    route = Mock(return_value=None)
    monkeypatch.setattr(kimi_k3, "_kimi_o_proj", route)
    o_proj_owns_sp_rs = kimi_k3.AscendKimiDecoderLayer._configure_o_proj(decoder, config)

    enabled = a5 and unquantized
    assert o_proj_owns_sp_rs == (enabled and not localtp)
    if not enabled:
        assert projection.custom_op is original
        backend.get_hccl_comm_name.assert_not_called()
        get_tp.assert_not_called()
        get_otp.assert_not_called()
    else:
        assert isinstance(projection.custom_op, kimi_k3._KimiOProj)
        assert projection.custom_op.comm_group is group
        assert projection.custom_op.requires_input_exchange is localtp
        assert projection.custom_op.output_sp_shard is not localtp
        x = torch.empty(16, 256)
        assert projection.custom_op.project(x, None) is None
        route.assert_called_once_with(projection, "hccl", x, None, localtp=localtp, group_size=4, vllm_config=config)
        backend.get_hccl_comm_name.assert_called_once_with(2)
        (get_otp if localtp else get_tp).assert_called_once()
        (get_tp if localtp else get_otp).assert_not_called()


@pytest.mark.parametrize("native", [True, False])
def test_localtp_keeps_exchange_and_reduces_once(monkeypatch, native):
    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object(), reduce_scatter=Mock())

    def exchange(dst, src, *, group):
        dst.copy_(src)

    a2a = Mock(side_effect=exchange)
    monkeypatch.setattr(linear_op.dist, "all_to_all_single", a2a)
    x = torch.arange(2 * 8 * 1536, dtype=torch.float32).view(2, -1)
    expected = x.view(2, 8, 1536).transpose(0, 1).reshape(16, 1536)

    def dispatch(pre_exchange, out):
        torch.testing.assert_close(pre_exchange, expected)
        assert out is None
        return pre_exchange.new_full((2, 7168), 3) if native else None

    route = Mock(side_effect=dispatch)
    op = kimi_k3._KimiOProj(projection, group, route, exchange_input=True, output_sp_shard=False)
    projection.quant_method.apply.return_value = torch.empty(16, 7168)
    group.reduce_scatter.return_value = torch.full((2, 7168), 3.0)
    output, bias = op.apply_impl(x)

    assert bias is None
    a2a.assert_called_once()
    route.assert_called_once()
    assert projection.quant_method.apply.call_count == (0 if native else 1)
    assert group.reduce_scatter.call_count == (0 if native else 1)
    torch.testing.assert_close(output, torch.full_like(output, 3))


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("into", [True, False])
def test_sp_returns_its_token_shard(monkeypatch, native, into):
    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    x = torch.empty(16, 1536)
    out = torch.empty(2, 7168)

    shard = torch.full_like(out, 7)

    def dispatch(x, output):
        if not native:
            return None
        return shard if output is None else output.copy_(shard)

    route = Mock(side_effect=dispatch)
    op = kimi_k3._KimiOProj(projection, group, route, exchange_input=False, output_sp_shard=True)
    projection.quant_method.apply.return_value = torch.zeros(16, 7168)
    rs_into = Mock(side_effect=lambda dst, src, group: dst.copy_(shard))
    rs_ret = Mock(return_value=shard)
    monkeypatch.setattr(linear_op.dist, "reduce_scatter_tensor", rs_into)
    monkeypatch.setattr(kimi_k3, "sp_reduce_scatter", rs_ret)
    if into:
        result = op.apply_into(x, out)
        assert result is out
    else:
        result, bias = op.apply_impl(x)
        assert bias is None
    route.assert_called_once_with(x, out if into else None)
    assert rs_into.call_count == int(into and not native)
    assert rs_ret.call_count == int(not into and not native)
    torch.testing.assert_close(result, shard)


def test_sp_prefill_uses_cann_with_token_padding(monkeypatch):
    projection = layer()
    projection.weight = torch.zeros(7168, 1536, dtype=torch.bfloat16)
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    config = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False))
    project = partial(kimi_k3._kimi_o_proj, projection, "hccl", localtp=False, group_size=8, vllm_config=config)
    op = kimi_k3._KimiOProj(projection, group, project, exchange_input=False, output_sp_shard=True)
    x = torch.empty(10, 1536, dtype=torch.bfloat16)
    out = torch.empty(2, 7168)
    prefill = Mock(return_value=(out, None))
    monkeypatch.setattr(kimi_k3.torch_npu, "npu_quant_mm_reduce_scatter", prefill, raising=False)
    metadata = SimpleNamespace(num_prefills=1, num_decodes=0)
    monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))

    assert op.apply_impl(x)[0] is out
    args, kwargs = prefill.call_args
    assert args[0].shape == (16, 1536)
    assert torch.count_nonzero(args[0][10:]) == 0
    assert args[2:] == ("hccl", 8)
    assert kwargs == {"reduce_op": "sum", "comm_mode": "ai_cpu"}
    projection.quant_method.apply.assert_not_called()


@pytest.mark.parametrize("tp_size,internal_format", [(3, False), (8, True)])
def test_kimi_cann_prefill_rejects_unsupported_group_or_weight_format(monkeypatch, tp_size, internal_format):
    prefill = Mock()
    monkeypatch.setattr(kimi_k3.torch_npu, "npu_quant_mm_reduce_scatter", prefill, raising=False)
    monkeypatch.setattr(kimi_k3, "is_internal_npu_format", lambda weight: internal_format)
    weight = torch.empty(128, 256, dtype=torch.bfloat16)
    activation = torch.empty(8, 256, dtype=torch.bfloat16)

    assert kimi_k3._kimi_cann_prefill(weight, "hccl", activation, None, tp_size) is None
    prefill.assert_not_called()


def _sfa_layer():
    from vllm_ascend.ops.linear import AscendRowParallelLinear, AscendUnquantizedLinearMethod

    projection = AscendRowParallelLinear.__new__(AscendRowParallelLinear)
    torch.nn.Module.__init__(projection)
    for name, value in vars(layer()).items():
        setattr(projection, name, value)
    projection.quant_method = AscendUnquantizedLinearMethod()
    projection.out_dtype = None
    return projection


@pytest.mark.parametrize("localtp", [False, True])
def test_kimi_sfa_pads_only_the_projection_that_exchanges_input(monkeypatch, localtp):
    from vllm_ascend.attention import sfa_v1

    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    projection.custom_op = kimi_k3._KimiOProj(
        projection, group, Mock(), exchange_input=localtp, output_sp_shard=not localtp
    )
    hidden = torch.empty(2, 1536)
    output = torch.empty_like(hidden)
    dummy = Mock(return_value=output)
    impl = SimpleNamespace(o_proj=projection, enable_sparse_sfa_turboquant=False, _forward_dummy=dummy)
    monkeypatch.setattr(sfa_v1, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=4))

    assert sfa_v1.AscendSFAImpl._forward_impl(impl, "kda", hidden, (), None, output) is output
    dummy.assert_called_once_with(hidden, output, None, 4 if localtp else None)


@pytest.mark.parametrize("native", [True, False])
def test_kimi_sfa_localtp_writes_the_caller_output(monkeypatch, native):
    from vllm_ascend.attention import sfa_v1

    projection = _sfa_layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object(), reduce_scatter=Mock())
    exchange = Mock(side_effect=lambda dest, src, group: dest.copy_(src))
    monkeypatch.setattr(linear_op.dist, "all_to_all_single", exchange)
    out = torch.zeros(2, 7168)
    partial = torch.zeros(32, 7168)
    group.reduce_scatter.return_value = torch.full((4, 7168), 3.0)

    def project(x, output):
        assert x.shape == (32, 1536)
        assert output is out
        assert torch.all(x.reshape(8, 4, 1536)[:, 2:] == 0)
        if native:
            output.fill_(3)
            return output
        return None

    route = Mock(side_effect=project)
    op = projection.custom_op = kimi_k3._KimiOProj(projection, group, route, exchange_input=True, output_sp_shard=False)
    # The fallback still uses the same exchanged input.
    op.quant_method = Mock()
    op.quant_method.apply.return_value = partial
    with torch.inference_mode():
        sfa_v1.AscendSFAImpl._project_finegrained_o(SimpleNamespace(o_proj=projection), torch.ones(2, 8 * 1536), out, 4)
    assert torch.all(out == 3)
    exchange.assert_called_once()
    route.assert_called_once()
    assert group.reduce_scatter.call_count == (0 if native else 1)


def test_kimi_sfa_sp_uses_the_existing_output_shard(monkeypatch):
    from vllm_ascend.attention import sfa_v1

    projection = _sfa_layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    out = torch.zeros(2, 7168)

    def project(x, output):
        assert x.shape == (16, 1536)
        assert output is out
        output.fill_(7)
        return output

    route = Mock(side_effect=project)
    projection.custom_op = kimi_k3._KimiOProj(projection, group, route, exchange_input=False, output_sp_shard=True)
    with torch.inference_mode():
        result = sfa_v1.AscendSFAImpl._project_o_proj_full(
            SimpleNamespace(o_proj=projection), torch.ones(16, 1536), out
        )
    assert result is out
    assert torch.all(out == 7)
    route.assert_called_once()

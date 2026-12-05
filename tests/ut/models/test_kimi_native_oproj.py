# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.kimi_k3 import kimi_k3
from vllm_ascend.ops import linear_op


@pytest.mark.parametrize(
    "localtp,prefills,decodes,full_decode,run_fused",
    [
        (False, 0, 1, False, True),
        (True, 0, 0, True, True),
        (False, 1, 0, False, True),
        (False, 1, 1, False, False),
        (True, 1, 0, False, False),
    ],
)
def test_kimi_projection_dispatch(monkeypatch, localtp, prefills, decodes, full_decode, run_fused):
    weight, activation, out = (torch.empty(1) for _ in range(3))
    projection = SimpleNamespace(weight=weight)
    native = Mock(return_value=out)
    monkeypatch.setattr(torch.ops._C_ascend, "kimi_mm_reducescatter", native, raising=False)
    monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: True)
    metadata = {
        "prefill": SimpleNamespace(num_prefills=prefills, num_decodes=0),
        "decode": SimpleNamespace(num_prefills=0, num_decodes=decodes),
        "other": None,
    }
    runtime_mode = kimi_k3.CUDAGraphMode.FULL if full_decode else kimi_k3.CUDAGraphMode.NONE
    context = SimpleNamespace(attn_metadata=metadata, cudagraph_runtime_mode=runtime_mode)
    monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: context)
    graph_config = SimpleNamespace(cudagraph_mode=kimi_k3.CUDAGraphMode.FULL_DECODE_ONLY)
    monkeypatch.setattr(kimi_k3, "get_current_vllm_config", lambda: SimpleNamespace(compilation_config=graph_config))
    all_reduce = Mock(side_effect=AssertionError("Python must not perform the setup collective"))
    monkeypatch.setattr(linear_op.dist, "all_reduce", all_reduce)

    result = kimi_k3._kimi_o_proj(projection, "hccl-name", activation, out, localtp=localtp)

    if run_fused:
        assert result is out
        native.assert_called_once_with(weight, "hccl-name", activation, out)
    else:
        assert result is None
        native.assert_called_once_with(weight, "hccl-name")
    all_reduce.assert_not_called()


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
@pytest.mark.parametrize("group_size", [1, 2, 4, 8])
def test_kimi_o_proj_binds_only_one_hccl_group(monkeypatch, a5, localtp, unquantized, group_size):
    projection = layer()
    projection.weight = torch.empty((7168, 1536), dtype=torch.bfloat16)
    if not unquantized:
        projection.quant_method = SimpleNamespace()
    backend = SimpleNamespace(get_hccl_comm_name=Mock(return_value="hccl"))
    group = SimpleNamespace(
        world_size=group_size,
        rank_in_group=group_size - 1,
        device_group=SimpleNamespace(_get_backend=Mock(return_value=backend)),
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
    o_proj_owns_sp_rs = kimi_k3.AscendKimiDecoderLayer._configure_o_proj(decoder)

    enabled = a5 and unquantized and group_size != 1
    assert o_proj_owns_sp_rs == (enabled and not localtp)
    if a5 and unquantized and group_size == 1:
        assert projection.custom_op is None
        group.device_group._get_backend.assert_not_called()
        backend.get_hccl_comm_name.assert_not_called()
        (get_otp if localtp else get_tp).assert_called_once()
    elif not enabled:
        assert projection.custom_op is original
        backend.get_hccl_comm_name.assert_not_called()
        get_tp.assert_not_called()
        get_otp.assert_not_called()
    else:
        assert isinstance(projection.custom_op, kimi_k3._KimiOProj)
        assert projection.custom_op.comm_group is group
        assert projection.custom_op.hcom == "hccl"
        assert projection.custom_op.requires_input_exchange is localtp
        backend.get_hccl_comm_name.assert_called_once_with(group_size - 1)
        (get_otp if localtp else get_tp).assert_called_once()
        (get_tp if localtp else get_otp).assert_not_called()


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("group_size", [2, 4, 8])
def test_localtp_keeps_exchange_and_reduces_once(monkeypatch, native, group_size):
    projection = layer()
    group = SimpleNamespace(world_size=group_size, rank_in_group=0, device_group=object(), reduce_scatter=Mock())

    def exchange(dst, src, *, group):
        dst.copy_(src)

    a2a = Mock(side_effect=exchange)
    monkeypatch.setattr(linear_op.dist, "all_to_all_single", a2a)
    width = 12288 // group_size
    projection.input_size_per_partition = width
    x = torch.arange(2 * 12288, dtype=torch.float32).view(2, -1)
    expected = x.view(2, group_size, width).transpose(0, 1).reshape(2 * group_size, width)

    def dispatch(_layer, _hcom, pre_exchange, out, **_kwargs):
        torch.testing.assert_close(pre_exchange, expected)
        assert out is None
        return pre_exchange.new_full((2, 7168), 3) if native else None

    route = Mock(side_effect=dispatch)
    monkeypatch.setattr(kimi_k3, "_kimi_o_proj", route)
    op = kimi_k3._KimiOProj(projection, group, "hccl", exchange_input=True)
    projection.quant_method.apply.return_value = torch.empty(2 * group_size, 7168)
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
@pytest.mark.parametrize("group_size", [2, 4, 8])
def test_sp_returns_its_token_shard(monkeypatch, native, into, group_size):
    projection = layer()
    group = SimpleNamespace(world_size=group_size, rank_in_group=0, device_group=object())
    width = 12288 // group_size
    projection.input_size_per_partition = width
    x = torch.empty(2 * group_size, width)
    out = torch.empty(2, 7168)

    shard = torch.full_like(out, 7)

    def dispatch(_layer, _hcom, x, output, **_kwargs):
        if not native:
            return None
        return shard if output is None else output.copy_(shard)

    route = Mock(side_effect=dispatch)
    monkeypatch.setattr(kimi_k3, "_kimi_o_proj", route)
    op = kimi_k3._KimiOProj(projection, group, "hccl", exchange_input=False)
    projection.quant_method.apply.return_value = torch.zeros(2 * group_size, 7168)
    reduce_scatter = Mock(return_value=shard)
    monkeypatch.setattr(kimi_k3, "sp_reduce_scatter", reduce_scatter)
    result, bias = op.apply_impl(x, out if into else None)
    assert bias is None
    if into:
        assert result is out
    route.assert_called_once_with(projection, "hccl", x, out if into else None, localtp=False)
    assert reduce_scatter.call_count == int(not native)
    torch.testing.assert_close(result, shard)


@pytest.mark.parametrize("num_tokens,native_supported", [(16, True), (17, False)])
def test_sp_prefill_attempts_native_before_fallback(monkeypatch, num_tokens, native_supported):
    projection = layer()
    projection.weight = torch.empty(1, dtype=torch.bfloat16)
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    op = kimi_k3._KimiOProj(projection, group, "hccl", exchange_input=False)
    x = torch.empty(num_tokens, 1536, dtype=torch.bfloat16)
    partial_output = torch.empty(num_tokens, 7168, dtype=torch.bfloat16)
    out = torch.empty((num_tokens + 7) // 8, 7168, dtype=torch.bfloat16)
    projection.quant_method.apply.return_value = partial_output
    reduce_scatter = Mock(return_value=out)
    monkeypatch.setattr(kimi_k3, "sp_reduce_scatter", reduce_scatter)
    native = Mock(return_value=out if native_supported else None)
    monkeypatch.setattr(torch.ops._C_ascend, "kimi_mm_reducescatter", native, raising=False)
    metadata = SimpleNamespace(num_prefills=1, num_decodes=0)
    monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))

    assert op.apply_impl(x)[0] is out
    native.assert_called_once_with(projection.weight, "hccl", x, None)
    if native_supported:
        projection.quant_method.apply.assert_not_called()
        reduce_scatter.assert_not_called()
    else:
        projection.quant_method.apply.assert_called_once_with(projection, x, None)
        reduce_scatter.assert_called_once_with(partial_output)


def _sfa_layer():
    from vllm_ascend.ops.linear import AscendRowParallelLinear, AscendUnquantizedLinearMethod

    projection = AscendRowParallelLinear.__new__(AscendRowParallelLinear)
    torch.nn.Module.__init__(projection)
    for name, value in vars(layer()).items():
        setattr(projection, name, value)
    projection.quant_method = AscendUnquantizedLinearMethod()
    projection.out_dtype = None
    return projection


def test_row_parallel_direct_output_requires_adapter_support():
    projection = _sfa_layer()
    apply_impl = Mock()
    projection.custom_op = SimpleNamespace(apply_impl=apply_impl)
    with torch.inference_mode():
        assert not projection.try_forward_into(torch.empty(1, 1536), torch.empty(1, 7168))
    apply_impl.assert_not_called()


@pytest.mark.parametrize("localtp", [False, True])
def test_kimi_sfa_pads_only_the_projection_that_exchanges_input(monkeypatch, localtp):
    from vllm_ascend.attention import sfa_v1

    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    projection.custom_op = kimi_k3._KimiOProj(projection, group, "hccl", exchange_input=localtp)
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

    def project(_layer, _hcom, x, output, **_kwargs):
        assert x.shape == (32, 1536)
        assert output is out
        assert torch.all(x.reshape(8, 4, 1536)[:, 2:] == 0)
        if native:
            output.fill_(3)
            return output
        return None

    route = Mock(side_effect=project)
    monkeypatch.setattr(kimi_k3, "_kimi_o_proj", route)
    op = kimi_k3._KimiOProj(projection, group, "hccl", exchange_input=True)
    projection.custom_op = op
    # The fallback still uses the same exchanged input.
    op.quant_method = Mock()
    op.quant_method.apply.return_value = partial
    with torch.inference_mode():
        sfa_v1.AscendSFAImpl._project_finegrained_o(SimpleNamespace(o_proj=projection), torch.ones(2, 8 * 1536), out, 4)
    assert torch.all(out == 3)
    exchange.assert_called_once()
    route.assert_called_once()
    assert group.reduce_scatter.call_count == (0 if native else 1)


@pytest.mark.parametrize("native", [True, False])
def test_kimi_sfa_sp_uses_the_existing_output_shard(monkeypatch, native):
    from vllm_ascend.attention import sfa_v1
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    class WrappedLinearMethod(AscendUnquantizedLinearMethod):
        pass

    projection = _sfa_layer()
    quant_method = WrappedLinearMethod()
    quant_method.apply = Mock(return_value=torch.zeros(16, 7168))
    projection.quant_method = quant_method
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    out = torch.zeros(2, 7168)

    def project(_layer, _hcom, x, output, **_kwargs):
        assert x.shape == (16, 1536)
        assert output is out
        if not native:
            return None
        output.fill_(7)
        return output

    route = Mock(side_effect=project)
    monkeypatch.setattr(kimi_k3, "_kimi_o_proj", route)
    projection.custom_op = kimi_k3._KimiOProj(projection, group, "hccl", exchange_input=False)
    reduce_scatter = Mock(return_value=torch.full_like(out, 7))
    monkeypatch.setattr(kimi_k3, "sp_reduce_scatter", reduce_scatter)
    with torch.inference_mode():
        result = sfa_v1.AscendSFAImpl._project_o_proj_full(
            SimpleNamespace(o_proj=projection), torch.ones(16, 1536), out
        )
    assert result is out
    assert torch.all(out == 7)
    route.assert_called_once()
    assert quant_method.apply.call_count == int(not native)
    assert reduce_scatter.call_count == int(not native)

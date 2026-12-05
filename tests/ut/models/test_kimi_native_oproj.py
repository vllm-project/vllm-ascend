# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import linear_op


@pytest.mark.parametrize("decode", [False, True])
def test_kimi_projection_passes_hccl_name_without_python_collective(monkeypatch, decode):
    from vllm_ascend.models.kimi_k3 import kimi_k3

    weight, activation, out = (torch.empty(1) for _ in range(3))
    projection = SimpleNamespace(weight=weight)
    native = Mock(return_value=out if decode else None)
    monkeypatch.setattr(torch.ops._C_ascend, "kimi_mm_reducescatter", native, raising=False)
    monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: decode)
    metadata = SimpleNamespace(num_prefills=0, num_decodes=1)
    monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))
    all_reduce = Mock(side_effect=AssertionError("Python must not perform the setup collective"))
    monkeypatch.setattr(linear_op.dist, "all_reduce", all_reduce)

    result = kimi_k3._kimi_decode_projection(projection, "otp-hccl-name", activation, out, localtp=False)

    assert result is (out if decode else None)
    if decode:
        native.assert_called_once_with(weight, "otp-hccl-name", activation, out)
    else:
        native.assert_called_once_with(weight, "otp-hccl-name")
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


@pytest.mark.parametrize("native", [True, False])
def test_localtp_keeps_exchange_and_reduces_once(monkeypatch, native):
    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object(), reduce_scatter=Mock())
    monkeypatch.setattr(linear_op, "get_otp_group", lambda: group)

    def exchange(dst, src, *, group):
        dst.copy_(src)

    a2a = Mock(side_effect=exchange)
    monkeypatch.setattr(linear_op.dist, "all_to_all_single", a2a)
    op = linear_op.OProjRowParallelOp(projection)
    op.update_attrs()
    x = torch.arange(2 * 8 * 1536, dtype=torch.float32).view(2, -1)
    expected = x.view(2, 8, 1536).transpose(0, 1).reshape(16, 1536)

    def dispatch(pre_exchange, out):
        torch.testing.assert_close(pre_exchange, expected)
        assert out is None
        return pre_exchange.new_full((2, 7168), 3) if native else None

    op.kimi_decode = Mock(side_effect=dispatch)
    projection.quant_method.apply.return_value = torch.empty(16, 7168)
    group.reduce_scatter.return_value = torch.full((2, 7168), 3.0)
    output, bias = op.apply_impl(x)

    assert bias is None
    a2a.assert_called_once()
    op.kimi_decode.assert_called_once()
    assert projection.quant_method.apply.call_count == (0 if native else 1)
    assert group.reduce_scatter.call_count == (0 if native else 1)
    torch.testing.assert_close(output, torch.full_like(output, 3))


@pytest.mark.parametrize("native", [True, False])
def test_sp_writes_the_existing_token_shard(monkeypatch, native):
    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: group)
    op = linear_op.KimiOProjMMReduceScatterOp(projection, enable_prefill_fusion=False)
    x = torch.empty(16, 1536)
    out = torch.empty(2, 7168)

    def dispatch(x, out):
        if native:
            out.fill_(7)
            return out
        return None

    op.kimi_decode = Mock(side_effect=dispatch)
    projection.quant_method.apply.return_value = torch.zeros(16, 7168)
    rs = Mock(side_effect=lambda dst, src, group: dst.fill_(7))
    monkeypatch.setattr(linear_op.dist, "reduce_scatter_tensor", rs)
    assert op.apply_into(x, out) is out
    assert rs.call_count == (0 if native else 1)
    torch.testing.assert_close(out, torch.full_like(out, 7))


def test_sp_declined_native_uses_existing_prefill_fusion(monkeypatch):
    projection = layer()
    projection.weight = torch.zeros(7168, 1536)
    backend = SimpleNamespace(get_hccl_comm_name=lambda _: "hccl")
    device_group = SimpleNamespace(_get_backend=lambda _: backend)
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=device_group)
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: group)
    monkeypatch.setattr(linear_op.KimiOProjMMReduceScatterOp, "unsupported_reason", staticmethod(lambda _: None))
    op = linear_op.KimiOProjMMReduceScatterOp(projection)
    op.kimi_decode = Mock(return_value=None)
    op._can_fuse = Mock(return_value=True)
    x = torch.empty(16, 1536)
    out = torch.empty(2, 7168)
    prefill = Mock(return_value=(out, None))
    monkeypatch.setattr(linear_op.torch_npu, "npu_quant_mm_reduce_scatter", prefill, raising=False)
    assert op.apply_impl(x)[0] is out
    op.kimi_decode.assert_called_once_with(x, None)
    prefill.assert_called_once()
    projection.quant_method.apply.assert_not_called()


def _sfa_layer():
    from vllm_ascend.ops.linear import AscendRowParallelLinear, AscendUnquantizedLinearMethod

    projection = AscendRowParallelLinear.__new__(AscendRowParallelLinear)
    torch.nn.Module.__init__(projection)
    for name, value in vars(layer()).items():
        setattr(projection, name, value)
    projection.quant_method = AscendUnquantizedLinearMethod()
    projection.out_dtype = None
    return projection


@pytest.mark.parametrize("native", [True, False])
def test_kimi_sfa_localtp_writes_the_caller_output(monkeypatch, native):
    from vllm_ascend.attention import sfa_v1

    projection = _sfa_layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object(), reduce_scatter=Mock())
    monkeypatch.setattr(linear_op, "get_otp_group", lambda: group)
    exchange = Mock(side_effect=lambda dest, src, group: dest.copy_(src))
    monkeypatch.setattr(linear_op.dist, "all_to_all_single", exchange)
    out = torch.zeros(2, 7168)
    partial = torch.zeros(32, 7168)
    group.reduce_scatter.return_value = torch.full((4, 7168), 3.0)
    op = projection.custom_op = linear_op.OProjRowParallelOp(projection)
    op.update_attrs()
    # The fallback still uses the same exchanged input.
    op.quant_method = Mock()
    op.quant_method.apply.return_value = partial

    def project(x, output):
        assert x.shape == (32, 1536)
        assert output is out
        assert torch.all(x.reshape(8, 4, 1536)[:, 2:] == 0)
        if native:
            output.fill_(3)
            return output
        return None

    op.kimi_decode = Mock(side_effect=project)
    with torch.inference_mode():
        sfa_v1.AscendSFAImpl._project_finegrained_o(SimpleNamespace(o_proj=projection), torch.ones(2, 8 * 1536), out, 4)
    assert torch.all(out == 3)
    exchange.assert_called_once()
    op.kimi_decode.assert_called_once()
    assert group.reduce_scatter.call_count == (0 if native else 1)


def test_kimi_sfa_sp_uses_the_existing_output_shard(monkeypatch):
    from vllm_ascend.attention import sfa_v1

    projection = _sfa_layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: group)
    op = projection.custom_op = linear_op.KimiOProjMMReduceScatterOp(projection, enable_prefill_fusion=False)
    out = torch.zeros(2, 7168)

    def project(x, output):
        assert x.shape == (16, 1536)
        assert output is out
        output.fill_(7)
        return output

    op.kimi_decode = Mock(side_effect=project)
    with torch.inference_mode():
        result = sfa_v1.AscendSFAImpl._project_o_proj_full(
            SimpleNamespace(o_proj=projection), torch.ones(16, 1536), out
        )
    assert result is out
    assert torch.all(out == 7)
    op.kimi_decode.assert_called_once()

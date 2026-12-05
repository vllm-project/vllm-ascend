# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.kimi_k3 import oproj
from vllm_ascend.ops import linear_op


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
    monkeypatch.setattr(oproj.dist, "all_to_all_single", a2a)
    op = oproj.KimiDecodeLocalTPProjection(projection)
    monkeypatch.setattr(oproj, "_is_localtp_decode", lambda: True)
    x = torch.arange(2 * 8 * 1536, dtype=torch.float32).view(2, -1)
    expected = x.view(2, 8, 1536).transpose(0, 1).reshape(16, 1536)

    def dispatch(pre_exchange, out):
        torch.testing.assert_close(pre_exchange, expected)
        out.fill_(3)
        return native

    op.decode_op.prepare = Mock()
    op.decode_op.try_project = Mock(side_effect=dispatch)
    projection.quant_method.apply.return_value = torch.empty(16, 7168)
    group.reduce_scatter.return_value = torch.full((2, 7168), 3.0)
    output, bias = op.apply_impl(x)

    assert bias is None
    a2a.assert_called_once()
    op.decode_op.try_project.assert_called_once()
    assert projection.quant_method.apply.call_count == (0 if native else 1)
    assert group.reduce_scatter.call_count == (0 if native else 1)
    torch.testing.assert_close(output, torch.full_like(output, 3))


@pytest.mark.parametrize("native", [True, False])
def test_sp_writes_the_existing_token_shard(monkeypatch, native):
    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: group)
    op = oproj.KimiDecodeSPProjection(projection, None)
    monkeypatch.setattr(oproj, "_is_sp_decode", lambda: True)
    x = torch.empty(16, 1536)
    out = torch.empty(2, 7168)

    def dispatch(x, out):
        out.fill_(7)
        return native

    op.decode_op.prepare = Mock()
    op.decode_op.try_project = Mock(side_effect=dispatch)
    projection.quant_method.apply.return_value = torch.zeros(16, 7168)
    rs = Mock(side_effect=lambda dst, src, group: dst.fill_(7))
    monkeypatch.setattr(oproj.dist, "reduce_scatter_tensor", rs)
    assert op.apply_into(x, out) is out
    assert rs.call_count == (0 if native else 1)
    torch.testing.assert_close(out, torch.full_like(out, 7))


@pytest.mark.parametrize(
    ("configured_mode", "runtime_mode", "expected"),
    [
        (oproj.CUDAGraphMode.FULL_DECODE_ONLY, oproj.CUDAGraphMode.FULL, True),
        (oproj.CUDAGraphMode.FULL_AND_PIECEWISE, oproj.CUDAGraphMode.FULL, True),
        (oproj.CUDAGraphMode.FULL, oproj.CUDAGraphMode.FULL, False),
        (oproj.CUDAGraphMode.FULL_AND_PIECEWISE, oproj.CUDAGraphMode.PIECEWISE, False),
        (oproj.CUDAGraphMode.FULL_DECODE_ONLY, oproj.CUDAGraphMode.NONE, False),
    ],
)
def test_localtp_only_uses_dp_synchronized_decode_graph(monkeypatch, configured_mode, runtime_mode, expected):
    monkeypatch.setattr(oproj, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        oproj,
        "get_current_vllm_config",
        lambda: SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=configured_mode)),
    )
    monkeypatch.setattr(oproj, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=runtime_mode))
    assert oproj._is_localtp_decode() is expected


def test_sp_prefill_delegates_to_existing_path(monkeypatch):
    projection = layer()
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: group)
    monkeypatch.setattr(oproj, "_is_sp_decode", lambda: False)
    prefill = Mock()
    op = oproj.KimiDecodeSPProjection(projection, prefill)
    op.decode_op.prepare = Mock()
    op.decode_op.try_project = Mock()
    x = torch.empty(16, 1536)
    out = torch.empty(2, 7168)
    assert op.apply_impl(x) is prefill.apply_impl.return_value
    assert op.apply_into(x, out) is prefill.apply_into.return_value
    prefill.apply_impl.assert_called_once_with(x)
    prefill.apply_into.assert_called_once_with(x, out)
    op.decode_op.try_project.assert_not_called()


def test_direct_ub_declines_on_all_ranks_when_a_peer_cannot_load(monkeypatch):
    monkeypatch.setattr(oproj.Path, "read_text", lambda _: "node")
    monkeypatch.setattr(oproj, "_native_ops", lambda: object())
    gather = Mock(return_value=[("node", True)] * 7 + [("node", False)])
    monkeypatch.setattr(oproj, "_gather", gather)
    group = object()
    assert oproj._init_ub(torch.device("npu"), group, True) is None
    gather.assert_called_once_with(("node", True), group)


def test_dsa_localtp_writes_the_caller_output_after_padded_exchange(monkeypatch):
    from vllm_ascend.attention import dsa_v1

    group = SimpleNamespace(world_size=8, device_group=object())
    monkeypatch.setattr(dsa_v1, "get_otp_group", lambda: group)
    monkeypatch.setattr(dsa_v1, "oproj_tp_enable", lambda: True)
    monkeypatch.setattr(dsa_v1, "get_potential_max_tokens", lambda: 4)
    monkeypatch.setattr(dsa_v1.dist, "all_to_all_single", lambda dest, src, group: dest.copy_(src))
    reduce_scatter = Mock()
    monkeypatch.setattr(dsa_v1.dist, "reduce_scatter_tensor", reduce_scatter)
    output = torch.zeros(2, 7168)

    def project(x, out):
        assert x.shape == (32, 1536)
        assert out is output
        out.fill_(3)
        return True

    project_mock = Mock(side_effect=project)

    class NativeProjection:
        def try_project_localtp_into(self, x, out):
            return project_mock(x, out)

    layer = Mock()
    layer.custom_op = NativeProjection()
    exchange_shape = (8, 4, 1, 1536)
    impl = SimpleNamespace(
        n_local_groups=8,
        _oproj_send_buf=torch.zeros(exchange_shape),
        _oproj_recv_buf=torch.zeros(exchange_shape),
        _wo_a_bmm=lambda x: x,
        _can_bypass_module_call=lambda _: True,
        wo_b=layer,
    )
    result = dsa_v1.AscendDSAImpl._forward_o_proj(impl, torch.ones(2, 8, 1536), output)
    assert result is output
    assert torch.all(output == 3)
    project_mock.assert_called_once()
    layer.assert_not_called()
    reduce_scatter.assert_not_called()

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
    x = torch.arange(2 * 8 * 1536, dtype=torch.float32).view(2, -1)
    expected = x.view(2, 8, 1536).transpose(0, 1).reshape(16, 1536)

    def dispatch(pre_exchange, out):
        torch.testing.assert_close(pre_exchange, expected)
        out.fill_(3)
        return native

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
    x = torch.empty(16, 1536)
    out = torch.empty(2, 7168)

    def dispatch(x, out):
        out.fill_(7)
        return native

    op.decode_op.try_project = Mock(side_effect=dispatch)
    projection.quant_method.apply.return_value = torch.zeros(16, 7168)
    rs = Mock(side_effect=lambda dst, src, group: dst.fill_(7))
    monkeypatch.setattr(oproj.dist, "reduce_scatter_tensor", rs)
    assert op.apply_into(x, out) is out
    assert rs.call_count == (0 if native else 1)
    torch.testing.assert_close(out, torch.full_like(out, 7))


def test_strict_ccu_group_uses_the_parent_ranks_and_is_shared(monkeypatch):
    options = SimpleNamespace(hccl_config=None)
    npu_c = SimpleNamespace(
        _distributed_c10d=SimpleNamespace(ProcessGroupHCCL=SimpleNamespace(Options=lambda: options))
    )
    monkeypatch.setattr(oproj, "torch_npu", SimpleNamespace(_C=npu_c))
    parent = SimpleNamespace(device_group=object())
    ranks = [0, 2, 4, 6, 8, 10, 12, 14]
    monkeypatch.setattr(oproj.dist, "get_process_group_ranks", lambda group: ranks)
    make_group = Mock()
    monkeypatch.setattr(oproj.dist, "new_group", make_group)
    ops = SimpleNamespace(has_ccu_sched_only=lambda: True)

    assert oproj._decode_rs_group(parent, ops) is oproj._decode_rs_group(parent, ops)
    make_group.assert_called_once_with(ranks, backend="hccl", pg_options=options, use_local_synchronization=True)
    assert options.hccl_config == {"hccl_op_expansion_mode": 9}

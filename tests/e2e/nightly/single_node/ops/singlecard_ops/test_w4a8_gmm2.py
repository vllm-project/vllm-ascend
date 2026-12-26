# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check small-M W4A8 down projection on the A3 runner."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.methods.w4a8 import w4a8

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.W4A8_SMALL_M_GMM2),
    reason="requires the A3 W4A8 kernel",
)


@pytest.fixture
def nz_format():
    previous = getattr(torch.npu.config, "allow_internal_format", False)
    torch.npu.config.allow_internal_format = True
    yield
    torch.npu.config.allow_internal_format = previous


def _inputs(
    m: int, k: int, n: int, e: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(42)
    x = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=gen)
    packed = torch.randint(-128, 128, (e, k, n // 2), dtype=torch.int8, generator=gen)
    w = torch_npu.npu_format_cast(packed.npu(), 29).view(torch.int32).contiguous()
    scale = (torch.rand(e, 1, n, generator=gen) * 0.006 + 0.001).view(torch.int32).long()
    bias = torch.randn(e, n, generator=gen)
    token_scale = torch.rand(m, generator=gen) * 0.02
    return x.npu(), w, scale.npu(), bias.npu(), token_scale.npu()


def _native(x, weight, scale, bias, token_scale, counts):
    # Native MSD may overwrite X. Reset it on every replay.
    return torch_npu.npu_grouped_matmul(
        x=[x.clone()],
        weight=[weight],
        scale=[scale],
        bias=[bias],
        per_token_scale=[token_scale],
        group_type=0,
        group_list_type=1,
        split_item=2,
        group_list=counts,
        output_dtype=torch.bfloat16,
    )[0]


@pytest.mark.parametrize(
    "m,k,n,e",
    [
        (1, 512, 256, 4),
        (8, 512, 1024, 32),
        (17, 1024, 3072, 64),
        (32, 512, 2048, 128),
        (32, 1024, 4096, 32),
        (32, 512, 512, 256),
    ],
)
@torch.inference_mode()
def test_w4a8_gmm2_replay(nz_format, m, k, n, e):
    args = _inputs(m, k, n, e)
    counts = torch.zeros(e, dtype=torch.long, device="npu")
    counts[-1] = m
    op = torch.ops._C_ascend.w4a8_gmm2
    original = args[0].clone()
    torch.testing.assert_close(op(*args, counts).cpu(), _native(*args, counts).cpu(), rtol=0, atol=0)
    # Exercise the target MC2 dispatch with real compiler and stream state.
    x, weight, scale, bias, token_scale = args
    method = w4a8.AscendW4A8DynamicFusedMoEMethod.__new__(w4a8.AscendW4A8DynamicFusedMoEMethod)
    method.use_expert_weight_list = False
    layer = SimpleNamespace(
        w13_weight=None, w13_weight_scale=None, w2_weight=weight, w2_weight_scale=scale, w2_scale_bias=bias
    )
    inputs = SimpleNamespace(layer=layer, group_list=counts, group_list_type=1)
    context = SimpleNamespace(moe_comm_type=MoECommType.MC2, is_draft_model=False)
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with (
        patch.object(w4a8, "_EXTRA_CTX", context),
        patch.object(torch.ops._C_ascend, "w4a8_gmm2", wraps=op) as selected,
        torch.npu.graph(graph, stream=stream),
    ):
        out = method.apply_gmm2(inputs, x, token_scale)
    selected.assert_called_once()
    # Reuse the same graph as active expert IDs, valid rows and tile boundaries change.
    routes = [
        [e - 1] * m,
        [0] * min(9, m) + [e - 1] * max(0, m - 9),
        [i * e // m for i in range(m)],
        [0, e // 2, e - 1][:m],
        [],
    ]
    for ids in routes:
        counts.copy_(torch.bincount(torch.tensor(ids, dtype=torch.long), minlength=e))
        graph.replay()
        actual = out.cpu()
        if ids:
            expected = _native(*args, counts).cpu()
            torch.testing.assert_close(actual[: len(ids)], expected[: len(ids)], atol=0, rtol=0)
        assert actual[len(ids) :].count_nonzero().item() == 0
    torch.testing.assert_close(args[0].cpu(), original.cpu(), atol=0, rtol=0)


@torch.inference_mode()
def test_w4a8_gmm2_invalid_counts(nz_format):
    # A malformed count after a valid task invalidates the entire plan.
    args = _inputs(8, 512, 256, 4)
    for values in ([1, -1, 0, 0], [1, 0, 0, 8], [0, 0, 0, 2**32 + 1]):
        counts = torch.tensor(values, device="npu", dtype=torch.long)
        out = torch.ops._C_ascend.w4a8_gmm2(*args, counts)
        assert out.cpu().count_nonzero().item() == 0


@torch.inference_mode()
def test_w4a8_gmm2_contract(nz_format):
    args = _inputs(16, 512, 1024, 32)
    op = torch.ops._C_ascend.w4a8_gmm2
    counts = torch.zeros(32, dtype=torch.long, device="npu")
    with pytest.raises(RuntimeError, match="counts"):
        op(*args, counts.int())
    with pytest.raises(RuntimeError, match="FRACTAL_NZ"):
        op(args[0], torch.empty(args[1].shape, device="npu", dtype=torch.int32), *args[2:], counts)
    with pytest.raises(RuntimeError, match="scale"):
        op(args[0], args[1], args[2].squeeze(1), *args[3:], counts)
    meta = op(*(torch.empty(t.shape, dtype=t.dtype, device="meta") for t in (*args, counts)))
    assert meta.shape == (16, 1024) and meta.dtype == torch.bfloat16

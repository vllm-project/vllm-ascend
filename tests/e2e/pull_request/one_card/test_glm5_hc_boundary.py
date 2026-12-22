# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(not (is_950() and HAS_TILELANG), reason="requires TileLang on Ascend 950")


@pytest.mark.parametrize(
    ("rows", "apply_norm", "expected_backend"),
    [
        (1, True, "tilelang"),
        (1, False, "tilelang"),
        (5, False, "tilelang"),
        (6, False, "tilelang"),
        (8, True, "tilelang"),
        (9, False, "tilelang"),
        (16, False, "tilelang"),
        (17, True, "tilelang"),
        (31, True, "tilelang"),
        (64, True, "tilelang"),
        (65, True, "tilelang"),
        (65, False, "tilelang"),
        (66, False, "tilelang"),
        (67, True, "tilelang"),
        (73, True, "tilelang"),
        (80, False, "tilelang"),
        (81, False, "tilelang"),
        (112, False, "tilelang"),
        (113, False, "tilelang"),
        (113, True, "tilelang"),
        (128, False, "tilelang"),
        (129, False, "tilelang"),
        (257, False, "tilelang"),
        (360, False, "tilelang"),
        (512, True, "tilelang"),
        (512, False, "tilelang"),
        (513, True, "native"),
        (513, False, "native"),
        (769, True, "native"),
    ],
)
def test_glm5_hc_boundary_graph(rows, apply_norm, expected_backend):
    from vllm_ascend.ops.tilelang import glm5_hc_boundary as hc

    assert enable_custom_op()
    gen = torch.Generator().manual_seed(897)
    bf16 = torch.bfloat16

    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, generator=gen, dtype=dtype).npu()

    x = rand(rows, 4096, dtype=bf16)
    residual = rand(rows, 4, 4096, dtype=bf16)
    post = rand(rows, 4, 1).sigmoid() * 2
    comb = rand(rows, 4, 4).softmax(-1)
    weight = rand(24, 16384) * 0.005
    scale = torch.tensor([0.5, 0.6, 0.7], device=x.device)
    base = rand(24) * 0.1
    gamma = rand(4096, dtype=bf16)
    args = (x, residual, post, comb, weight, scale, base, gamma)
    assert hc.supports_boundary(*args)
    if rows == 17:
        offset_x = torch.empty(x.numel() + 1, dtype=bf16, device=x.device)[1:].view_as(x)
        x = offset_x.copy_(x)
        args = (x, *args[1:])

    def reference():
        updated = torch.ops._C_ascend.npu_hc_post(x[None], residual[None], post.squeeze(-1)[None], comb[None])[0]
        y, p, c = torch.ops._C_ascend.npu_hc_pre_v2(updated, weight, scale, base, 4, 20, 1e-5, 1e-6)
        if apply_norm:
            y = torch_npu.npu_rms_norm(y, gamma, epsilon=1e-5)[0]
        return updated, p.unsqueeze(-1), c, y

    def run():
        return torch.ops.vllm.glm5_tilelang_hc_boundary(*args, 20, 1e-5, 1e-6, 1e-5, apply_norm)

    use_tilelang = expected_backend == "tilelang"
    kernel = hc._device_kernel(x.device)
    with (
        patch.object(kernel, "executable", wraps=kernel.executable) as lookup,
        patch.object(torch.ops._C_ascend, "npu_hc_post", wraps=torch.ops._C_ascend.npu_hc_post) as native,
    ):
        eager = run()
    assert [call.args[0][0] for call in lookup.call_args_list] == (["project", "finish"] if use_tilelang else [])
    assert native.call_count == int(not use_tilelang)
    expected = reference()
    check_outputs(eager, expected)
    if not use_tilelang:
        assert all(torch.equal(got, ref) for got, ref in zip(eager, expected, strict=True))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run()
    x.neg_()
    graph.replay()
    check_outputs(actual, reference())
    assert not torch.equal(actual[0], eager[0])


def check_outputs(actual, expected):
    assert torch.equal(actual[0].view(torch.int16), expected[0].view(torch.int16))
    for got, golden in zip(actual, expected, strict=True):
        assert got.shape == golden.shape and got.dtype == golden.dtype
        bf = got.dtype == torch.bfloat16
        diff = (got.float() - golden.float()).abs()
        tolerance = 2**-6 if bf else 2**-16
        relative = 2**-6 if bf else 2**-10
        assert diff.max().item() <= (1.0 if bf else 0.01)
        assert (diff <= tolerance + relative * golden.float().abs()).float().mean().item() >= 0.99

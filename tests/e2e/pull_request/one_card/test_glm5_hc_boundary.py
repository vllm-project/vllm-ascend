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
        *((rows, True, "tilelang") for rows in (1, 8, 17, 31, 64, 65, 67, 73, 113, 512)),
        *((rows, False, "tilelang") for rows in (1, 5, 6, 9, 16, 65, 66, 80, 81, 112, 113, 128, 129, 257, 360, 512)),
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
    if rows == 17:
        storage = x.new_empty((x.numel() + 1,))
        x = storage[1:].view_as(x).copy_(x)
    residual = rand(rows, 4, 4096, dtype=bf16)
    post = rand(rows, 4, 1).sigmoid() * 2
    comb = rand(rows, 4, 4).softmax(-1)
    weight = rand(24, 16384) * 0.005
    scale = torch.tensor([0.5, 0.6, 0.7], device=x.device)
    base = rand(24) * 0.1
    gamma = rand(4096, dtype=bf16)
    args = (x, residual, post, comb, weight, scale, base, gamma)
    assert hc.supports_boundary(*args)

    def reference():
        updated = torch.ops._C_ascend.npu_hc_post(x[None], residual[None], post.squeeze(-1)[None], comb[None])[0]
        y, p, c = torch.ops._C_ascend.npu_hc_pre_v2(updated, weight, scale, base, 4, 20, 1e-5, 1e-6)
        if apply_norm:
            y = torch_npu.npu_rms_norm(y, gamma, epsilon=1e-5)[0]
        return updated, p.unsqueeze(-1), c, y

    run = torch.ops.vllm.glm5_tilelang_hc_boundary
    inputs = (*args, 20, 1e-5, 1e-6, 1e-5, apply_norm)
    use_tilelang = expected_backend == "tilelang"
    kernel = hc._device_kernel(x.device)
    with (
        patch.object(kernel, "kernel", wraps=kernel.kernel) as lookup,
        patch.object(torch.ops._C_ascend, "npu_hc_post", wraps=torch.ops._C_ascend.npu_hc_post) as native,
    ):
        eager = run(*inputs)
    assert [call.args[0].stage for call in lookup.call_args_list] == (["project", "finish"] if use_tilelang else [])
    assert native.call_count == int(not use_tilelang)
    expected = reference()
    check_outputs(eager, expected)
    if not use_tilelang:
        assert all(torch.equal(got, ref) for got, ref in zip(eager, expected, strict=True))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run(*inputs)
    x.neg_()
    graph.replay()
    check_outputs(actual, reference())
    assert not torch.equal(actual[0], eager[0])


def check_outputs(actual, expected):
    assert torch.equal(actual[0].view(torch.int16), expected[0].view(torch.int16))
    for got, golden in zip(actual, expected, strict=True):
        assert got.shape == golden.shape and got.dtype == golden.dtype
        diff = (got.float() - golden.float()).abs()
        atol, rtol, limit = (2**-6, 2**-6, 1.0) if got.dtype == torch.bfloat16 else (2**-16, 2**-10, 0.01)
        assert diff.max().item() <= limit
        assert (diff <= atol + rtol * golden.float().abs()).float().mean().item() >= 0.99

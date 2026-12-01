# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.fla.fused_gdn_prepare import fused_gdn_prepare, fused_gdn_prepare_kernel


def check_outputs(outputs, x, ba, width, heads):
    qkv, z, b, a, core = outputs
    for actual, expected in (
        (qkv, x[:, :width]),
        (z, x[:, width:].reshape(x.shape[0], heads, 128)),
        (b, ba[:, :heads]),
        (a, ba[:, heads:]),
        (core, torch.zeros_like(core)),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert z.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert all(t.is_contiguous() for t in (qkv, b, a, core))
    assert b.dtype == a.dtype == ba.dtype


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens,padding", [(0, 0), (1, 0), (17, 17), (1023, 0), (1024, 0), (1025, 17)])
def test_kernels_exact_copy_zero(tp, dtype, tokens, padding):
    width, heads = 8192 // tp, 32 // tp
    x = torch.randn(tokens + 1, width + heads * 128 + padding, dtype=dtype, device="npu")[1:, : width + heads * 128]
    ba = torch.randn(tokens + 1, heads * 2 + padding, dtype=torch.float32, device="npu")[1:, : heads * 2]
    before_x, before_ba = x.clone(), ba.clone()
    outputs = fused_gdn_prepare(x, ba, width, heads, 128)
    check_outputs(outputs, x, ba, width, heads)
    torch.testing.assert_close(x, before_x, rtol=0, atol=0)
    torch.testing.assert_close(ba, before_ba, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [17, 1025])
def test_aclgraph_replay_refreshes_outputs(tokens):
    x = torch.randn(tokens, 12288, dtype=torch.bfloat16, device="npu")
    ba = torch.randn(tokens, 64, dtype=torch.float32, device="npu")
    # Compile the Triton specialization before capture.
    fused_gdn_prepare(x, ba, 8192, 32, 128)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fused_gdn_prepare(x, ba, 8192, 32, 128)
    for _ in range(3):
        x.add_(1)
        ba.add_(1)
        outputs[-1].fill_(7)
        graph.replay()
        torch.npu.synchronize()
        check_outputs(outputs, x, ba, 8192, 32)


@pytest.mark.parametrize("width", [1023, 1024, 1025, 16385])
def test_column_tail_and_wide_projection(width):
    x = torch.randn(17, width + 4096, dtype=torch.bfloat16, device="npu")
    ba = torch.randn(17, 64, dtype=torch.float32, device="npu")
    check_outputs(fused_gdn_prepare(x, ba, width, 32, 128), x, ba, width, 32)


@pytest.mark.parametrize("tokens", [17, 1025])
@pytest.mark.parametrize(
    "dtype,ba_dtype", [(torch.float32, torch.float32), (torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)]
)
def test_dtype_and_prefill_column_tail(tokens, dtype, ba_dtype):
    width, heads = 6143, 32
    x = torch.randn(tokens, width + heads * 128, dtype=dtype, device="npu")
    ba = torch.randn(tokens, 2 * heads, dtype=ba_dtype, device="npu")
    check_outputs(fused_gdn_prepare(x, ba, width, heads, 128), x, ba, width, heads)


@pytest.mark.parametrize(
    "width,heads,dtype,counts,rows,cols",
    [
        (8192, 32, torch.bfloat16, (1, 4, 15), 1, 8192),
        (8192, 32, torch.bfloat16, (1024, 1025, 1031, 1040), 2, 8192),
        (1024, 4, torch.bfloat16, (8192, 8193, 8208), 4, 1024),
        (8192, 32, torch.float32, (1, 4, 16, 17), 1, 1024),
    ],
)
def test_token_counts_reuse_compiled_kernel(width, heads, dtype, counts, rows, cols):
    # Hold storage and metadata fixed while crossing runtime integer value and
    # divisibility classes. Each case remains within one row-tile configuration.
    maximum = max(counts)
    core_width = heads * 128
    x = torch.randn(maximum, width + core_width, dtype=dtype, device="npu")
    ba = torch.randn(maximum, heads * 2, dtype=torch.float32, device="npu")
    qkv = torch.empty(maximum, width, dtype=x.dtype, device=x.device)
    b = torch.empty(maximum, heads, dtype=ba.dtype, device=ba.device)
    a = torch.empty_like(b)
    core = torch.empty(maximum, heads, 128, dtype=x.dtype, device=x.device)
    compiled = []
    for tokens in counts:
        compiled.append(
            fused_gdn_prepare_kernel.warmup(
                qkv,
                b,
                a,
                core,
                x,
                ba,
                tokens,
                x.stride(0),
                ba.stride(0),
                width,
                heads,
                core_width,
                BLOCK_ROWS=rows,
                BLOCK_COLS=cols,
                BLOCK_CORE=min(cols, 1 << (core_width - 1).bit_length()),
                BLOCK_HEADS=1 << (heads - 1).bit_length(),
                grid=((tokens + rows - 1) // rows, (max(width, core_width) + cols - 1) // cols),
            )
        )
        check_outputs(
            fused_gdn_prepare(x[:tokens], ba[:tokens], width, heads, 128), x[:tokens], ba[:tokens], width, heads
        )
    assert compiled[0] is not None
    assert all(kernel is compiled[0] for kernel in compiled[1:])

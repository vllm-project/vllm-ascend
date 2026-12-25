# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare packet bytes and NT scales against torch_npu in eager and graph mode."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

HEADS, KV_HEADS, DIM, BLOCK, PAGES = 16, 2, 256, 128, 16
K_BYTES = KV_HEADS * BLOCK * DIM
KD_BYTES = KV_HEADS * BLOCK * 4
PITCH = 2 * K_BYTES + KD_BYTES + 32


def packet():
    raw = torch.full((PAGES * PITCH,), 17, dtype=torch.int8, device="npu")
    shape = (PAGES, KV_HEADS, DIM // 32, BLOCK, 32)
    strides = (PITCH, BLOCK * DIM, BLOCK * 32, 32, 1)
    k = raw.as_strided(shape, strides)
    kd = raw.view(torch.float32).as_strided((PAGES, KV_HEADS, BLOCK, 1), (PITCH // 4, BLOCK, 1, 1), K_BYTES // 4)
    v = raw.as_strided(shape, strides, K_BYTES + KD_BYTES)
    return raw, (k, kd, v)


def make_case(count):
    q, k, v = (
        torch.randn((count, heads, DIM), device="npu", dtype=torch.bfloat16) for heads in (HEADS, KV_HEADS, KV_HEADS)
    )
    q[0].zero_()
    k[0].zero_()
    scale = torch.tensor([0.03125, 0.045], dtype=torch.float32, device="npu")
    flat = torch.randperm(PAGES * BLOCK - 1)[:count].to("npu") + 1
    return q, k, v, scale, flat // BLOCK, flat % BLOCK


def reference(q, k, v, scale):
    q_int, q_descale = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
    k_int, k_descale = torch_npu.npu_dynamic_quant(k, dst_type=torch.int8)
    v_int = torch_npu.npu_quantize(v, scale, None, torch.int8, axis=1, div_mode=True)
    return q_int, q_descale.T.contiguous(), k_int, k_descale, v_int


def assert_parity(case, result, raw, caches):
    q, k, v, scale, pages, offsets = case
    q_int, q_descale, k_int, k_descale, v_int = reference(q, k, v, scale)
    expected_raw, (expected_k, expected_d, expected_v) = packet()
    count = q.shape[0]
    expected_k[pages, :, :, offsets, :] = k_int.reshape(count, KV_HEADS, DIM // 32, 32)
    expected_d[pages, :, offsets, 0] = k_descale
    expected_v[pages, :, :, offsets, :] = v_int.reshape(count, KV_HEADS, DIM // 32, 32)
    k_view, d_view, v_view = caches
    for _label, actual, expected in (
        ("q", result[0], q_int),
        ("q_scale", result[1], q_descale),
        ("k", k_view[pages, :, :, offsets, :], expected_k[pages, :, :, offsets, :]),
        ("k_scale", d_view[pages, :, offsets, 0], expected_d[pages, :, offsets, 0]),
        ("v", v_view[pages, :, :, offsets, :], expected_v[pages, :, :, offsets, :]),
    ):
        if actual.dtype.is_floating_point:
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-10)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Full byte comparison catches writes into page padding or other slots.
    # Floating descales may differ by one ULP, so normalize their target bytes.
    expected_d[pages, :, offsets, 0] = d_view[pages, :, offsets, 0]
    torch.testing.assert_close(raw, expected_raw, rtol=0, atol=0)


@torch.inference_mode()
def test_qfa_quant_cache_a3():
    pytest.importorskip("vllm_ascend.vllm_ascend_C")
    if not hasattr(torch.ops._C_ascend, "qfa_quant_cache_16q2kv"):
        pytest.skip("This build does not provide the A3 QFA kernel")
    op = torch.ops._C_ascend.qfa_quant_cache_16q2kv
    for count in (1, 31, 32, 33, 48, 49, 256, 378, 504, 512):
        case = make_case(count)
        raw, caches = packet()
        assert_parity(case, op(*case, *caches), raw, caches)
    count = 378
    case = make_case(count)
    raw, caches = packet()
    op(*case, *caches)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = op(*case, *caches)
    raw.fill_(17)
    for left, right in zip(case, make_case(count)):
        left.copy_(right)
    graph.replay()
    assert_parity(case, result, raw, caches)

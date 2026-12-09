# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Single-card A3 parity and native rejection checks for NoPE-512 C8."""

import pytest
import torch
import torch_npu

from vllm_ascend.attention.glm53_nope_cache_store import try_store_nope_packed_c8
from vllm_ascend.attention.sfa_nope512_a3 import preload_sfa_nope512_a3, try_sfa_nope512_a3
from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc

_SCALE = 512**-0.5


@pytest.fixture(scope="module")
def a3_device():
    if not torch_npu.npu.is_available():
        pytest.skip("Ascend NPU required")
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    if device_type_from_runtime_soc(int(torch_npu.npu.get_soc_version())) != AscendDeviceType.A3:
        pytest.skip("Ascend A3 required")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("VLLM_ASCEND_SFA_NOPE512", "1")
        assert preload_sfa_nope512_a3(device), "Expected registered NoPE-512 ops and usable A3 mixed-core groups"
    return device


def _inputs(device, tokens, cols):
    gen = torch.Generator().manual_seed(512)
    pages = (cols + 127) // 128
    context = pages * 128
    query = torch.randn((tokens, 16, 512), generator=gen).bfloat16()
    keys = torch.randint(-16, 16, (pages, 128, 1, 512), generator=gen, dtype=torch.int8)
    scales = (0.02 + 0.06 * torch.rand((pages, 128, 1, 4), generator=gen)).view(torch.int8)
    cache = torch.cat([keys, scales], dim=-1)
    indices = torch.randperm(context, generator=gen, dtype=torch.int32)[:cols]
    indices = indices.expand(tokens, 1, cols).contiguous()
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    seq_q = torch.tensor([tokens], dtype=torch.int32)
    seq_kv = torch.tensor([context], dtype=torch.int32)
    return tuple(t.to(device) for t in (query, cache, indices, table, seq_q, seq_kv))


def _stock(query, cache, indices, table, seq_q, seq_kv, mode):
    return torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=query,
        key=cache,
        value=cache,
        sparse_indices=indices,
        scale_value=_SCALE,
        key_quant_mode=2,
        value_quant_mode=2,
        block_table=table,
        actual_seq_lengths_query=seq_q,
        actual_seq_lengths_kv=seq_kv,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=mode,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=0,
        return_softmax_lse=False,
    )[0]


@pytest.fixture(scope="module")
def cold_capture(a3_device):
    # All tests that launch native SFA use this fixture, so the first capture
    # always follows preload directly, even when the parity cases are reordered.
    with torch.inference_mode():
        inputs = _inputs(a3_device, 1, 111)
        graph = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(graph):
            assert try_sfa_nope512_a3(*inputs, _SCALE, 3) is None
            captured = inputs[0].clone()
        graph.replay()
        torch_npu.npu.synchronize()
        return captured, inputs[0]


def test_preload_then_aclgraph_skips_cold_native_kernel(cold_capture):
    torch.testing.assert_close(*cold_capture)


@pytest.mark.parametrize(("tokens", "cols", "mode"), [(1, 111, 0), (4, 2048, 3), (48, 4096, 3)])
@pytest.mark.usefixtures("cold_capture")
@torch.inference_mode()
def test_eager_and_aclgraph_parity(a3_device, tokens, cols, mode):
    inputs = _inputs(a3_device, tokens, cols)
    eager = try_sfa_nope512_a3(*inputs, _SCALE, mode)
    assert eager is not None
    expected = _stock(*inputs, mode)
    torch.testing.assert_close(eager.float(), expected.float(), atol=4e-3, rtol=2e-2)
    torch_npu.npu.synchronize()

    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        captured = try_sfa_nope512_a3(*inputs, _SCALE, mode)
    assert captured is not None
    graph.replay()
    torch_npu.npu.synchronize()
    torch.testing.assert_close(captured, eager, atol=0, rtol=0)

    inputs[0].mul_(-1)
    graph.replay()
    torch_npu.npu.synchronize()
    torch.testing.assert_close(captured.float(), _stock(*inputs, mode).float(), atol=4e-3, rtol=2e-2)


@pytest.mark.parametrize("rows", [1, 65, 1024])
def test_triton_cache_store_parity(a3_device, rows):
    gen = torch.Generator().manual_seed(512)
    keys = torch.randint(-128, 128, (rows, 512), generator=gen, dtype=torch.int8)
    scales = torch.randint(-128, 128, (rows, 16), generator=gen, dtype=torch.int8)
    slots = torch.arange(rows, dtype=torch.int64) % 151
    slots[-1] = 0
    if rows > 1:
        slots[1] = -1
        slots[-2] = 256
    expected = torch.full((256, 528), 23, dtype=torch.int8)
    packed = torch.cat([keys, scales], dim=-1)
    for row, slot in enumerate(slots.tolist()):
        if 0 <= slot < 256:
            expected[slot] = packed[row]
    cache = torch.full_like(expected, 23, device=a3_device)
    assert try_store_nope_packed_c8(keys.to(a3_device), scales.to(a3_device), slots.to(a3_device), cache)
    torch.testing.assert_close(cache.cpu(), expected, atol=0, rtol=0)


@pytest.mark.usefixtures("cold_capture")
def test_cpp_rejects_unsupported_tensor_layouts(a3_device):
    query, cache, indices, table, seq_q, seq_kv = _inputs(a3_device, 2, 111)
    op = torch.ops._C_ascend.glm5next_sfa_nope512_forward
    assert op(query, cache, indices, table, seq_q, seq_kv, _SCALE, 3) is not None
    assert op(query.half(), cache, indices, table, seq_q, seq_kv, _SCALE, 3) is None
    assert op(query[..., :256], cache, indices, table, seq_q, seq_kv, _SCALE, 3) is None
    assert op(query, cache[:, :64].contiguous(), indices, table, seq_q, seq_kv, _SCALE, 3) is None
    assert op(query, cache, indices[..., :0], table, seq_q, seq_kv, _SCALE, 3) is None
    oversized_indices = torch.empty((2, 1, 4097), dtype=torch.int32, device=a3_device)
    assert op(query, cache, oversized_indices, table, seq_q, seq_kv, _SCALE, 3) is None
    oversized_query = query.new_empty((1025, 16, 512))
    assert op(oversized_query, cache, indices, table, seq_q, seq_kv, _SCALE, 3) is None
    assert op(query, cache, indices, table.cpu(), seq_q, seq_kv, _SCALE, 3) is None
    assert op(query, cache, indices, table, seq_q, seq_kv, _SCALE, 7) is None
    assert op(query, cache, indices, table, seq_q, seq_kv, float("inf"), 3) is None

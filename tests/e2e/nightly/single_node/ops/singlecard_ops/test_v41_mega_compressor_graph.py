# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


def test_decode_graph_reads_updated_c2_state():
    pytest.importorskip("torch_npu")
    flashinfer = pytest.importorskip("flashinfer")
    pytest.importorskip("flashinfer.catlass_dsl.compressor.mega_compressor.kernels")
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.triton.compressor.compressor_triton import _cube_core_num

    if not is_950() or _cube_core_num() != 32:
        pytest.skip("requires a 32-Cube Ascend 950")
    from vllm_ascend.models.deepseek_v41.pr23_compressor import PreparedSP

    torch.manual_seed(3512)
    kwargs = {"dtype": torch.bfloat16, "device": "npu"}
    x = torch.randn(256, 5120, **kwargs)
    wkv, wgate = torch.randn(2, 512, 5120, **kwargs).unbind()
    gamma = torch.ones(512, **kwargs)
    gamma_fp32 = gamma.float()
    initial = torch.randn(65, 32, 1024, dtype=torch.float32, device="npu")
    state = initial.clone()
    ids = torch.arange(64, device="npu", dtype=torch.int32)
    blocks = ids + 1
    blocks[-1] = 0
    cu = torch.arange(65, device="npu", dtype=torch.int32) * 4
    starts = 131071 + ids % 2
    used = torch.full_like(ids, 4)
    used[-1] = 0
    ring = torch.stack((starts, used, torch.zeros_like(ids), cu[:-1], blocks))
    adapter = PreparedSP(x, state, ring)
    adapter.run(x, wkv, wgate, state, gamma_fp32, ring, 1e-20)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = adapter.run(x, wkv, wgate, state, gamma_fp32, ring, 1e-20)

    ring[0].add_(3)
    ring[1].copy_(1 + ids % 4)
    ring[1, -1] = 0
    state.copy_(initial)
    graph.replay()
    torch.npu.synchronize()
    eager_state = initial.clone()
    expected = flashinfer.mega_compressor(
        x,
        wkv,
        wgate,
        eager_state,
        2,
        gamma,
        state_block_table=blocks,
        cu_seqlens=cu,
        seqused=ring[1],
        start_pos=ring[0],
        eps=1e-20,
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, eager_state, rtol=0, atol=0)
    torch.testing.assert_close(state[0], initial[0], rtol=0, atol=0)

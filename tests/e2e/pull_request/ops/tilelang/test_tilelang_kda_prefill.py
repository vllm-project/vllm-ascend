# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")


@pytest.fixture
def compilations():
    from tilelang.jit import JITImpl

    with patch.object(JITImpl, "compile", autospec=True, side_effect=JITImpl.compile) as compile_kernel:
        yield compile_kernel


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_kda_prefill_matches_cann_during_piecewise_replay(monkeypatch, compilations, state_dtype):
    """Replay the same ACL graphs around KDA with different compact batch metadata."""
    from vllm.compilation import breakable_cudagraph
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context

    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    from vllm_ascend.attention.kda_prefill import KdaPrefillBuffers
    from vllm_ascend.compilation.acl_graph import UpdatableGraph
    from vllm_ascend.models.glm5next.ops import kda as kda_ops
    from vllm_ascend.ops.tilelang.kda.prefill import register_kda_prefill_warmup
    from vllm_ascend.utils import weak_ref_tensor

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.manual_seed(15232)
    heads, dim = 8, 128
    width = heads * dim
    dtype = torch.bfloat16
    rows = 192
    stride = width * dim + dim
    qkv = torch.randn((rows, 3 * width), dtype=dtype, device=device)
    gate = torch.randn((1, rows, heads, dim), dtype=dtype, device=device)
    beta = torch.randn(gate.shape[:-1], dtype=dtype, device=device)
    a_log = torch.randn(heads, device=device) * 0.3
    dt_bias = torch.randn(width, device=device) * 0.4 - 9
    state = torch.randn((5, stride), dtype=state_dtype, device=device) * 0.125
    slab = state.clone()
    buffers = KdaPrefillBuffers(4, device)
    batches = (
        ((0, 65, 65, 192, 192), (3, 2, 1, 0), (True, True, False, False)),
        ((0, 0, 31, 96, 192), (3, 4, 1, 2), (False, True, False, True)),
        ((0, 33, 192, 192, 192), (2, 4, 1, 3), (True, True, False, False)),
        ((0, 0, 192, 192, 192), (2, 4, 1, 3), (True, True, False, False)),
    )

    registry = JitWarmupRegistry(None)
    with registry.activate():
        prefill = register_kda_prefill_warmup(device, heads, dim, stride, state_dtype)
    assert prefill is not None
    registry.warmup()
    assert compilations.call_count == 2

    def run(parts, dst, state_slab, metadata, tilelang_prefill):
        q, k, v = (part.view(1, rows, heads, dim) for part in parts)
        cache = state_slab[:, 32 : 32 + width * dim].view(5, heads, dim, dim)
        return kda_ops.paged_chunk_kda(
            q,
            k,
            v,
            gate,
            beta,
            cache,
            metadata,
            a_log,
            dt_bias,
            -5.0,
            tilelang_prefill=tilelang_prefill,
            output_buffer=dst,
        )

    layer_name = "kda_prefill_graph_test"
    visited = []

    @breakable_cudagraph.eager_break_during_capture
    def run_layer(projected, dst):
        assert not torch.npu.is_current_stream_capturing()
        metadata = get_forward_context().attn_metadata[layer_name]
        visited.append(metadata.state_indices.numel())
        assert run(projected.chunk(3, dim=-1), dst, slab, metadata, prefill).data_ptr() == dst.data_ptr()

    def forward(projected):
        dst = torch.empty_like(gate)
        run_layer(projected.clone(), dst)
        return dst.clone()

    monkeypatch.setattr(torch.cuda, "CUDAGraph", UpdatableGraph)
    monkeypatch.setattr(breakable_cudagraph, "weak_ref_tensor", weak_ref_tensor)
    context = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    capture = breakable_cudagraph.BreakableCUDAGraphCapture(pool=torch.npu.graph_pool_handle())
    stream = torch.npu.Stream()
    addresses = None
    for batch_idx, (starts, slots, flags) in enumerate(batches):
        offsets = torch.tensor(starts, dtype=torch.int32)
        chunk = _build_non_spec_chunked_prefill_metadata(
            SimpleNamespace(build_chunk32_host_metadata=False, use_prefill_row_indices=True),
            offsets,
            device,
            build_device_metadata=False,
        )
        metadata = buffers.prepare(
            SimpleNamespace(
                prefill_query_start_loc=offsets.to(device),
                prefill_state_indices=torch.tensor(slots, dtype=torch.int32, device=device),
                prefill_has_initial_state=torch.tensor(flags, device=device),
                non_spec_prefill_metadata=SimpleNamespace(chunk=chunk, causal_conv1d=None),
            )
        ).non_spec_prefill_metadata
        current_addresses = tuple(
            tensor.data_ptr()
            for tensor in (
                metadata.query_start_loc,
                metadata.state_indices,
                metadata.has_initial_state,
            )
        )
        if addresses is None:
            addresses = current_addresses
            assert chunk.chunk_indices_chunk64_host == (0, 0, 0, 1, 1, 0, 1, 1)
        assert current_addresses == addresses
        if batch_idx < 2:
            expected_state = state.clone()
            slab.copy_(state)
        parts = qkv.chunk(3, dim=-1)
        expected_output = run(parts, None, expected_state, metadata, None)
        if batch_idx == 0:
            # Contiguous projections keep a small batch on the CANN queue with raw BF16 beta.
            queued_state = state.clone()
            with patch.object(kda_ops, "run_chunk_kda", wraps=kda_ops.run_chunk_kda) as queued:
                queued_output = run(tuple(t.contiguous() for t in parts), None, queued_state, metadata, prefill)
            assert queued.call_args.kwargs["use_beta_sigmoid_in_kernel"]
            torch.testing.assert_close((queued_output, queued_state), (expected_output, expected_state), rtol=0, atol=0)
        context.attn_metadata[layer_name] = metadata
        with (
            patch.object(kda_ops, "run_chunk_kda", side_effect=AssertionError("TileLang fell back to CANN")),
            override_forward_context(context),
        ):
            if batch_idx == 0:
                torch.testing.assert_close((forward(qkv), slab), (expected_output, expected_state), rtol=0, atol=0)
                slab.copy_(state)
                context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream), capture:
                    actual_output = forward(qkv)
                torch.npu.current_stream().wait_stream(stream)
                assert (capture.num_graphs, capture.num_eager_breaks) == (2, 1)
            else:
                capture.replay()
        if batch_idx > 0:
            torch.testing.assert_close((actual_output, slab), (expected_output, expected_state), rtol=0, atol=0)
        active_rows = [row for row in range(len(slots)) if starts[row + 1] > starts[row]]
        assert metadata.query_start_loc.tolist() == [0, *(starts[row + 1] for row in active_rows)]
        assert metadata.state_indices.tolist() == [slots[row] for row in active_rows]
        assert metadata.has_initial_state.tolist() == [flags[row] for row in active_rows]

    assert visited == [2, 2, 3, 2, 1]
    assert compilations.call_count == 2


@torch.inference_mode()
def test_kda_prefill_conv_history(compilations):
    from vllm_ascend.ops.tilelang.kda.causal_conv1d import register_kda_conv_warmup

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        convolve = register_kda_conv_warmup(device, 8 * 128, 4)
    assert convolve is not None
    registry.warmup()
    assert compilations.call_count == 1

    channels = 3 * 8 * 128
    weight = torch.zeros((4, channels), dtype=torch.bfloat16, device=device)
    weight[0].fill_(1)
    slots = torch.tensor([1], dtype=torch.int32, device=device)
    flags = torch.tensor([True], device=device)
    reference = torch.full((3, 3, channels), -1, dtype=torch.bfloat16)
    state = reference.to(device)
    generator = torch.Generator().manual_seed(15232)
    for rows in (65, 2):
        packed = torch.rand((rows, channels + 16), dtype=torch.bfloat16, generator=generator)
        history = torch.cat((reference[1], packed[:, :channels]))
        offsets = torch.tensor([0, rows], dtype=torch.int32, device=device)
        output = convolve(packed.to(device)[:, :channels], weight, state, flags, offsets, slots)
        assert output is not None
        expected = torch.nn.functional.silu(history[:rows].float()).bfloat16()
        torch.testing.assert_close(output.cpu().transpose(0, 1).reshape(rows, channels), expected)
        reference[1].copy_(history[-3:])
        torch.testing.assert_close(state.cpu(), reference, rtol=0, atol=0)
    assert compilations.call_count == 1

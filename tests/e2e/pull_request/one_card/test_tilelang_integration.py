# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

pytestmark = pytest.mark.skipif(not is_950(), reason="TileLang requires Ascend 950")


class CopyKernel(AscendTileLangJitKernel[tuple[int, str]]):
    def __init__(self):
        super().__init__()
        self._jit_impls = {}

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        numel, dtype = compile_key
        tensor = make_tilelang_warmup_tensor(getattr(torch, dtype), numel)
        return {"source": tensor, "destination": tensor}

    @kernel_launcher
    def __call__(self, source, destination):
        key = source.shape[0], str(source.dtype).removeprefix("torch.")
        return (key,), (source, destination)

    def kernel(self, compile_key):
        if compile_key in self._jit_impls:
            return self._jit_impls[compile_key]
        import tilelang
        import tilelang.ascend.language as T

        numel, dtype = compile_key
        block_size = 128

        @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
        def copy(source: T.Tensor((numel,), dtype), destination: T.Tensor((numel,), dtype)):  # type: ignore[valid-type]
            with T.Kernel(T.ceildiv(numel, block_size)) as block, T.SimtVF(threads=128):
                for index in T.Parallel(block_size):
                    offset = block * block_size + index
                    if offset < numel:
                        destination[offset] = source[offset]

        self._jit_impls[compile_key] = copy
        return copy


class MatmulKernel(AscendTileLangJitKernel[int]):
    def __init__(self):
        super().__init__()
        self._jit_impls = {}

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, rows):
        return {
            "source": make_tilelang_warmup_tensor(torch.bfloat16, rows, 64),
            "weight": make_tilelang_warmup_tensor(torch.bfloat16, 64, 64),
            "output": make_tilelang_warmup_tensor(torch.float32, rows, 64),
        }

    @kernel_launcher
    def __call__(self, source, weight, output):
        return (source.shape[0],), (source, weight, output)

    def kernel(self, rows):
        if rows in self._jit_impls:
            return self._jit_impls[rows]
        import tilelang
        import tilelang.ascend.language as T

        hidden_size = 64

        @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
        def matmul(
            source: T.Tensor((rows, hidden_size), "bfloat16"),  # type: ignore[valid-type]
            weight: T.Tensor((hidden_size, hidden_size), "bfloat16"),  # type: ignore[valid-type]
            output: T.Tensor((rows, hidden_size), "float32"),  # type: ignore[valid-type]
        ):
            with T.Kernel(1):
                source_l1 = T.alloc_l1((rows, hidden_size), "bfloat16")
                weight_l1 = T.alloc_l1((hidden_size, hidden_size), "bfloat16")
                source_l0 = T.alloc_l0a((rows, hidden_size), "bfloat16")
                weight_l0 = T.alloc_l0b((hidden_size, hidden_size), "bfloat16")
                accumulator = T.alloc_l0c((rows, hidden_size), "float32")
                T.copy(source, source_l1)
                T.copy(weight, weight_l1)
                T.copy(source_l1, source_l0)
                T.copy(weight_l1, weight_l0)
                T.gemm(source_l0, weight_l0, accumulator, transpose_B=True, clear_accum=True)
                T.copy(accumulator, output)

        self._jit_impls[rows] = matmul
        return matmul


@pytest.fixture
def compilations(monkeypatch):
    from tilelang.jit import JITImpl

    compiled = []
    original_compile = JITImpl.compile

    def compile(jit_impl, *args, **kwargs):
        compiled.append(jit_impl)
        return original_compile(jit_impl, *args, **kwargs)

    monkeypatch.setattr(JITImpl, "compile", compile)
    return compiled


def test_matmul_with_persistent_workspace_and_graph(compilations):
    torch.npu.set_device(0)
    kernel = MatmulKernel()
    sizes = (15, 32)
    hidden_size = 64
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kernel.register_warmup(sizes)
    memory_before = torch.npu.memory_allocated()
    registry.warmup()
    assert len(compilations) == len(sizes)
    assert torch.npu.memory_allocated() == memory_before
    workspace = WorkspaceManager(torch.device("npu", 0))
    buffers = {
        rows: workspace.get_persistent(("tilelang_matmul", rows), (rows + 2, hidden_size), torch.float32)
        for rows in sizes
    }
    workspace.lock()
    generator = torch.Generator().manual_seed(0)
    for rows in sizes:
        # Binary fractions give an exact FP32 reference for the Cube calculation.
        source_cpu = torch.randint(-4, 5, (rows, hidden_size), generator=generator).to(torch.bfloat16) / 8
        weight_cpu = torch.randint(-4, 5, (hidden_size, hidden_size), generator=generator).to(torch.bfloat16) / 8
        source, weight = source_cpu.to("npu"), weight_cpu.to("npu")
        storage = buffers[rows]
        storage.fill_(-1234)
        output = storage[1:-1]
        output_address = output.data_ptr()
        torch.npu.synchronize()
        expected = source_cpu.float() @ weight_cpu.float().T
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            kernel(source, weight, output)
        for scale in (-1, 2):
            source.copy_(source_cpu * scale)
            output.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), expected * scale, rtol=0, atol=0)
            assert output.data_ptr() == output_address
            assert workspace.get_persistent(("tilelang_matmul", rows), storage.shape, storage.dtype) is storage
            assert torch.all(storage[0] == -1234) and torch.all(storage[-1] == -1234)
    assert len(compilations) == len(sizes)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_streams_and_graph_buckets(dtype, compilations):
    torch.npu.set_device(0)
    kernel = CopyKernel()
    dtype_name = str(dtype).removeprefix("torch.")
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kernel.register_warmup([(size, dtype_name) for size in (17, 128, 257)])
    registry.warmup()
    assert len(compilations) == 3
    unwarmed_source = torch.zeros(129, dtype=dtype, device="npu")
    unwarmed_destination = torch.full_like(unwarmed_source, -1)
    work = torch.randn((1024, 1024), dtype=dtype, device="npu")
    scratch = torch.empty_like(work)
    for size in (17, 128, 257):
        source = torch.zeros(size, dtype=dtype, device="npu")
        observed = torch.empty_like(source)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            # Delay the producer so a launch on the default stream sees stale input.
            for _ in range(64):
                torch.mm(work, work, out=scratch)
            source.fill_(7)
            kernel(source, observed)
        stream.synchronize()
        torch.testing.assert_close(observed, torch.full_like(source, 7), rtol=0, atol=0)

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            kernel(source, observed)
            with pytest.raises(RuntimeError, match="not warmed"):
                kernel(unwarmed_source, unwarmed_destination)
        for value in (3, 9):
            source.fill_(value)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(observed, torch.full_like(source, value), rtol=0, atol=0)
            assert torch.all(unwarmed_destination == -1)
    assert len(compilations) == 3


def test_custom_op_fake_tensor_and_compile(compilations):
    torch.npu.set_device(0)
    kernel = CopyKernel()
    kernel.compile((257, "bfloat16"))

    @torch.library.custom_op("vllm_ascend_test::tilelang_copy", mutates_args=())
    def copy(source: torch.Tensor) -> torch.Tensor:
        destination = torch.empty_like(source)
        kernel(source, destination)
        return destination

    @copy.register_fake
    def fake_copy(source):
        return torch.empty_like(source)

    source = torch.randn(257, dtype=torch.bfloat16, device="npu")
    compiled = torch.compile(copy, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(source), source, rtol=0, atol=0)
    assert len(compilations) == 1


@torch.inference_mode()
def test_kda_prefill_matches_cann_for_ragged_batch(monkeypatch):
    import tilelang

    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextKDAPrefillBuffers
    from vllm_ascend.models.glm5next.ops import kda
    from vllm_ascend.ops.tilelang.kda_prefill import register_kda_prefill_warmup

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.manual_seed(15232)
    heads, dim = 8, 128
    width = heads * dim
    dtype = torch.bfloat16
    offsets = torch.tensor([0, 65, 65, 192], dtype=torch.int32)
    rows = 192
    stride = width * dim + dim
    qkv = torch.randn((rows, 3 * width), dtype=dtype, device=device)
    q, k, v = (part.view(1, rows, heads, dim) for part in qkv.split(width, dim=-1))
    gate = torch.randn(q.shape, dtype=dtype, device=device)
    beta = torch.randn(q.shape[:-1], dtype=dtype, device=device)
    a_log = torch.randn(heads, device=device) * 0.3
    dt_bias = torch.randn(width, device=device) * 0.4 - 9
    state = torch.randn((5, stride), dtype=torch.float32, device=device) * 0.125
    state_indices = torch.tensor([3, 2, 1], dtype=torch.int32, device=device)
    has_initial = torch.tensor([True, True, False], device=device)
    metadata = _build_non_spec_chunked_prefill_metadata(
        SimpleNamespace(),
        offsets,
        device,
        build_device_metadata=False,
    )
    buffers = Glm5NextKDAPrefillBuffers(state_indices.numel(), device)
    batch_metadata = buffers.prepare(
        SimpleNamespace(
            prefill_query_start_loc=offsets.to(device),
            prefill_state_indices=state_indices,
            prefill_has_initial_state=has_initial,
            non_spec_prefill_metadata=SimpleNamespace(chunk=metadata),
        )
    )

    registry = JitWarmupRegistry(None)
    with registry.activate():
        prefill = register_kda_prefill_warmup(device, heads, dim, stride, dtype)
    assert prefill is not None
    registry.warmup()

    def run(tilelang_prefill):
        slab = state.clone()
        cache = slab[:, 32 : 32 + width * dim].view(5, heads, dim, dim)
        dst = q.new_empty(q.shape)
        output = kda.chunk_kda(
            q,
            k,
            v,
            gate,
            beta,
            cache,
            batch_metadata.kda_prefill_state_indices,
            batch_metadata.kda_prefill_has_initial_state,
            metadata,
            a_log,
            dt_bias,
            -5.0,
            tilelang_prefill=tilelang_prefill,
            prefill_query_start_loc=batch_metadata.kda_prefill_query_start_loc,
            output_buffer=dst,
        )
        if tilelang_prefill is not None:
            assert output.data_ptr() == dst.data_ptr()
        return output, slab

    expected_output, expected_state = run(None)
    with (
        patch.object(kda, "run_chunk_kda", side_effect=AssertionError("TileLang fell back to CANN")),
        patch.object(tilelang, "compile", side_effect=AssertionError("TileLang compiled after startup")),
    ):
        actual_output, actual_state = run(prefill)
    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)

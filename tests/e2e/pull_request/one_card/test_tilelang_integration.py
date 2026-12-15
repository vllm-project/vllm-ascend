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
def test_kda_prefill_matches_cann_during_piecewise_replay(monkeypatch, compilations):
    """Replay the same ACL graphs around KDA with different compact batch metadata."""
    from vllm.compilation.backends import split_graph
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, ForwardContext, get_forward_context, override_forward_context

    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    from vllm_ascend.compilation import acl_graph
    from vllm_ascend.models.glm5next import kda as glm_kda
    from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextKDAPrefillBuffers
    from vllm_ascend.models.glm5next.ops import kda
    from vllm_ascend.ops.tilelang.kda_prefill import register_kda_prefill_warmup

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
    state = torch.randn((5, stride), dtype=torch.float32, device=device) * 0.125
    slab = state.clone()
    buffers = Glm5NextKDAPrefillBuffers(4, device)
    batches = (
        ((0, 65, 65, 192, 192), (3, 2, 1, 0), (True, True, False, False)),
        ((0, 0, 31, 96, 192), (3, 4, 0, 2), (False, True, False, True)),
        ((0, 33, 192, 192, 192), (2, 0, 4, 3), (False, True, False, True)),
    )

    registry = JitWarmupRegistry(None)
    with registry.activate():
        prefill = register_kda_prefill_warmup(device, heads, dim, stride, dtype)
    assert prefill is not None
    registry.warmup()
    assert len(compilations) == 2

    def run(projected, dst, state_slab, metadata, tilelang_prefill):
        q, k, v = (part.view(1, rows, heads, dim) for part in projected.split(width, dim=-1))
        cache = state_slab[:, 32 : 32 + width * dim].view(5, heads, dim, dim)
        return kda.chunk_kda(
            q,
            k,
            v,
            gate,
            beta,
            cache,
            metadata.kda_prefill_state_indices,
            metadata.kda_prefill_has_initial_state,
            metadata.non_spec_prefill_metadata.chunk,
            a_log,
            dt_bias,
            -5.0,
            tilelang_prefill=tilelang_prefill,
            prefill_query_start_loc=metadata.kda_prefill_query_start_loc,
            output_buffer=dst,
        )

    layer_name = "kda_prefill_graph_test"
    visited = []

    def run_layer(projected, dst):
        assert not torch.npu.is_current_stream_capturing()
        metadata = get_forward_context().attn_metadata[layer_name]
        visited.append(metadata.kda_prefill_state_indices.numel())
        assert run(projected, dst, slab, metadata, prefill).data_ptr() == dst.data_ptr()

    def forward(projected):
        dst = torch.empty_like(gate)
        torch.ops.vllm.glm5next_kda_forward_with_output(projected.clone(), dst, layer_name)
        return dst.clone()

    monkeypatch.setattr(
        acl_graph,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False)),
    )
    descriptor = BatchDescriptor(num_tokens=rows)
    context = ForwardContext(
        no_compile_layers={layer_name: SimpleNamespace(_forward=run_layer)},
        attn_metadata={},
        slot_mapping={},
        batch_descriptor=descriptor,
    )
    graph_wrappers = []
    replays = []
    graph_replay = acl_graph.UpdatableGraph.replay

    def replay(graph):
        replays.append(graph)
        return graph_replay(graph)

    monkeypatch.setattr(acl_graph.UpdatableGraph, "replay", replay)

    def compile_piecewise(graph, example_inputs):
        graph, parts = split_graph(graph, [f"vllm::{glm_kda.glm5next_kda_forward_with_output.__name__}"])
        assert sum(part.is_splitting_graph for part in parts) == 1
        for part in parts:
            if not part.is_splitting_graph:
                wrapper = acl_graph.ACLGraphWrapper(
                    graph.get_submodule(part.submod_name),
                    SimpleNamespace(compilation_config=None),
                    CUDAGraphMode.PIECEWISE,
                )
                delattr(graph, part.submod_name)
                setattr(graph, part.submod_name, wrapper)
                graph_wrappers.append(wrapper)
        return graph

    compiled = torch.compile(forward, backend=compile_piecewise, fullgraph=True)
    addresses = None
    captured_graphs = None
    for batch_idx, (starts, slots, flags) in enumerate(batches):
        offsets = torch.tensor(starts, dtype=torch.int32)
        metadata = buffers.prepare(
            SimpleNamespace(
                num_decodes=0,
                num_spec_decodes=0,
                prefill_query_start_loc=offsets.to(device),
                prefill_state_indices=torch.tensor(slots, dtype=torch.int32, device=device),
                prefill_has_initial_state=torch.tensor(flags, device=device),
                non_spec_prefill_metadata=SimpleNamespace(
                    chunk=_build_non_spec_chunked_prefill_metadata(
                        SimpleNamespace(), offsets, device, build_device_metadata=False
                    ),
                ),
            )
        )
        current_addresses = tuple(
            tensor.data_ptr()
            for tensor in (
                metadata.kda_prefill_query_start_loc,
                metadata.kda_prefill_rows,
                metadata.kda_prefill_state_indices,
                metadata.kda_prefill_has_initial_state,
            )
        )
        if addresses is None:
            addresses = current_addresses
        assert current_addresses == addresses
        expected_state = state.clone()
        expected_output = run(qkv, torch.empty_like(gate), expected_state, metadata, None)
        context.attn_metadata[layer_name] = metadata
        slab.copy_(state)
        with (
            patch.object(kda, "run_chunk_kda", side_effect=AssertionError("TileLang fell back to CANN")),
            override_forward_context(context),
        ):
            if batch_idx == 0:
                torch.testing.assert_close(compiled(qkv), expected_output, rtol=0, atol=0)
                torch.testing.assert_close(slab, expected_state, rtol=0, atol=0)
                slab.copy_(state)
                context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
                torch.npu.synchronize()
            actual_output = compiled(qkv)
        graphs = [wrapper.concrete_aclgraph_entries[descriptor].aclgraph for wrapper in graph_wrappers]
        if captured_graphs is None:
            captured_graphs = graphs
        assert len(graphs) == 2 and all(graph is not None for graph in graphs)
        assert graphs == captured_graphs
        if batch_idx > 0:
            torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
            torch.testing.assert_close(slab, expected_state, rtol=0, atol=0)
        active_rows = [row for row in range(len(slots)) if starts[row + 1] > starts[row]]
        assert metadata.kda_prefill_query_start_loc.tolist() == [0, *(starts[row + 1] for row in active_rows)]
        assert metadata.kda_prefill_rows.tolist() == active_rows
        assert metadata.kda_prefill_state_indices.tolist() == [slots[row] for row in active_rows]
        assert metadata.kda_prefill_has_initial_state.tolist() == [flags[row] for row in active_rows]

    assert visited == [2, 2, 3, 2]
    assert captured_graphs is not None
    assert replays == captured_graphs * 2
    assert len(compilations) == 2

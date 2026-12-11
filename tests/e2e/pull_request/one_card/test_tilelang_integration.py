# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


@pytest.fixture(scope="module")
def kda_prefill():
    import tilelang

    from vllm_ascend.ops.tilelang.kda_prefill import chunk_kda_prefill, register_kda_prefill_warmup

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    registry = JitWarmupRegistry(None)
    dim = 128
    with registry.activate():
        for _ in range(2):
            for heads in (8, 16, 32):
                width = heads * dim
                assert register_kda_prefill_warmup(device, heads, dim, width * dim + dim, torch.bfloat16)
    with patch.object(tilelang, "compile", wraps=tilelang.compile) as compile_kernel:
        registry.warmup()
    cores = torch.npu.get_device_properties(device).cube_core_num
    assert compile_kernel.call_count == (4 if cores == 28 else 5)
    return chunk_kda_prefill


@pytest.mark.parametrize(
    ("heads", "lengths", "value_tile", "contiguous_qkv"),
    [
        (8, (1024,), 32, False),
        (8, (1151,), 32, True),
        (16, (1024,), 64, True),
        (16, (1151,), 64, False),
        (32, (1024,), 128, True),
        (32, (1151,), 128, False),
        (8, (65, 96, 97), 32, False),
        (8, (257, 191, 64, 79), 128, False),
        (16, (193, 127), 128, True),
        (16, (1, 32, 33, 63), 128, False),
        (8, (3072,) * 8, 128, True),
        (16, (3072,) * 8, 128, False),
        (16, (1152,), None, True),
    ],
)
@torch.inference_mode()
def test_kda_prefill_output_state_and_decode(heads, lengths, value_tile, contiguous_qkv, kda_prefill, monkeypatch):
    import tilelang

    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    from vllm_ascend.models.glm5next.ops import kda
    from vllm_ascend.ops.tilelang import kda_prefill as tilelang_kda

    device = torch.device("npu:0")
    if value_tile in (32, 64) and torch.npu.get_device_properties(device).cube_core_num == 28:
        value_tile *= 2
    dim = 128
    width = heads * dim
    dtype = torch.bfloat16
    offsets = (0, *accumulate(lengths))
    rows = offsets[-1]
    sequences = len(lengths)
    total_rows = rows + sequences
    torch.npu.manual_seed(15232)
    qkv = torch.randn((total_rows, 3 * width), dtype=dtype, device=device)
    if contiguous_qkv:
        qkv = qkv.unflatten(-1, (3, width)).transpose(0, 1).contiguous().unbind(0)
    else:
        qkv = qkv.split(width, dim=-1)
    q, k, v = (t.view(1, total_rows, heads, dim) for t in qkv)
    gate = torch.randn_like(q.contiguous())
    projected = torch.randn((total_rows, 3 * width + heads + 2 * dim), dtype=dtype, device=device)
    beta = projected[:, 3 * width : 3 * width + heads].unsqueeze(0)
    a_log = torch.randn(heads, device=device) * 0.3
    dt_bias = torch.randn(width, device=device) * 0.4 - 9
    state = torch.randn((2 * sequences + 1, width * dim + dim), device=device) * 0.125
    state_indices = torch.arange(2 * sequences - 1, 0, -2, dtype=torch.int32, device=device)
    has_initial = torch.tensor([i % 2 == 0 for i in range(sequences)], dtype=torch.bool, device=device)
    offsets_cpu = torch.tensor(offsets, dtype=torch.int32)
    metadata = _build_non_spec_chunked_prefill_metadata(
        SimpleNamespace(_kda_prefill_shape=(heads, dim)),
        offsets_cpu,
        device,
        build_device_metadata=False,
        kda_prefill_offsets=offsets_cpu.to(device),
    )
    assert metadata.tilelang_cu_tokens is not None

    def forbid_compile(*args, **kwargs):
        pytest.fail("TileLang compilation during prefill or decode")

    monkeypatch.setattr(tilelang, "compile", forbid_compile)
    native = kda.run_chunk_kda
    owner = tilelang_kda._kernel_for_device(device)
    decode_offsets = torch.arange(sequences + 1, dtype=torch.int32, device=device)

    prepare = tilelang_kda.npu_chunk_kda_fwd_prepare

    def check_prepare(*args, **kwargs):
        assert all(x.is_contiguous() for x in args[:5])
        assert kwargs["cu_seqlens"] == (None if sequences == 1 else list(offsets))
        assert kwargs["chunk_indices"] == (None if sequences == 1 else list(metadata.chunk_indices_chunk64_host))
        operands = prepare(*args, **kwargs)
        for index in (0, 3, 4, 6, 7):
            assert operands[index].shape == (1, heads, rows, dim)
            assert operands[index].dtype == (torch.float32 if index == 0 else dtype)
            assert operands[index].is_contiguous()
        assert operands[1].shape == (1, heads, rows, 64)
        assert operands[1].dtype == dtype and operands[1].is_contiguous()
        return operands

    prepare_call = Mock(side_effect=check_prepare)
    monkeypatch.setattr(tilelang_kda, "npu_chunk_kda_fwd_prepare", prepare_call)

    def run(prefill):
        slab = state.clone()
        cache = slab[:, 32 : 32 + width * dim].view(slab.shape[0], heads, dim, dim)
        dst = q.new_full((1, rows + 1, heads, dim), -97)
        with patch.object(kda, "run_chunk_kda", wraps=native) as native_call:
            with patch.object(owner, "kernel", wraps=owner.kernel if value_tile is not None else None) as lookup:
                if value_tile is None:
                    lookup.return_value = None
                output = kda.chunk_kda(
                    q[:, :rows],
                    k[:, :rows],
                    v[:, :rows],
                    gate[:, :rows],
                    beta[:, :rows],
                    cache,
                    state_indices,
                    has_initial,
                    metadata,
                    a_log,
                    dt_bias,
                    -5.0,
                    tilelang_prefill=prefill,
                    output_buffer=dst[:, :rows],
                )
            direct = prefill is not None and value_tile is not None
            assert native_call.call_count == int(not direct)
            if native_call.called:
                assert native_call.call_args.args[6:8] == (offsets, metadata.chunk_indices_chunk64_host)
            if direct:
                assert [call.args[0] for call in lookup.call_args_list] == [
                    tilelang_kda._RecurrenceKey(heads, value_tile, slab.stride(0))
                ]
                assert output.data_ptr() == dst.data_ptr()
        assert torch.all(dst[:, rows:] == -97)
        final_state = slab.clone()
        torch.testing.assert_close(final_state[::2], state[::2], rtol=0, atol=0)
        decode = kda.recurrent_kda(
            q[:, rows:],
            k[:, rows:],
            v[:, rows:],
            gate[:, rows:],
            beta[:, rows:],
            cache,
            decode_offsets,
            state_indices,
            a_log,
            dt_bias,
            -5.0,
        )
        return output, final_state, decode, slab

    expected = run(None)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        actual = run(kda_prefill)
    stream.synchronize()
    assert prepare_call.call_count == int(value_tile is not None)
    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)

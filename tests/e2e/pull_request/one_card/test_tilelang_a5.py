# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from statistics import median
from types import SimpleNamespace
from unittest.mock import Mock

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
def test_whole_kda_matches_native_with_distinct_cache_pages():
    from tests.kda_verify_utils import KDAConfig, NativeKDAReference, check_errors, make_inputs, relative_error
    from vllm_ascend.ops.tilelang.megaKda.kda import WholeKDA

    torch.npu.set_device(0)
    config = KDAConfig(batch=10, tokens=6)
    inputs = make_inputs(config, device="npu", seed=2026)
    native = NativeKDAReference(config, inputs)
    native.accepted.copy_(torch.arange(config.batch, device="npu") % config.tokens + 1)
    native.cs_base[1:, 3:] = torch.randn_like(native.cs_base[1:, 3:]) * 0.25
    native.reset()
    checkpoint = native.state.clone()
    projection = native.project()
    expected = native()

    # The convolution and ReplaySSM pages need not have the same physical IDs.
    # Reverse convolution page order for the fused run while preserving the same
    # logical history and reference outputs for each request.
    conv_ids = native.indices.flip((0,))
    conv = torch.zeros_like(native.cs_base)
    conv.index_copy_(0, conv_ids.long(), native.cs_base[1:])
    correction = torch.full_like(native.correction, float("nan"))
    kg = torch.full_like(native.kg, float("nan"))
    q_conv, k_conv, v_conv = inputs["conv_w"].unbind(0)
    layer = SimpleNamespace(
        kv_cache=(conv, checkpoint.clone(), correction, kg),
        _conv_state_dim_first=False,
        kda_lower_bound=config.lower_bound,
        in_proj_qkvbfg_a=SimpleNamespace(weight=inputs["w_in"]),
        f_b_proj=SimpleNamespace(weight=inputs["w_f"]),
        g_b_proj=SimpleNamespace(weight=inputs["w_g"]),
        o_proj=SimpleNamespace(weight=inputs["w_o"]),
        q_conv1d=SimpleNamespace(weight=q_conv),
        k_conv1d=SimpleNamespace(weight=k_conv),
        v_conv1d=SimpleNamespace(weight=v_conv),
        A_log=inputs["a_log"],
        dt_bias=inputs["dt_bias"],
        o_norm=SimpleNamespace(weight=inputs["norm_w"], eps=config.eps),
    )
    metadata = torch.stack((conv_ids, native.indices, native.accepted))
    fused = WholeKDA(layer)
    workspace = fused.allocate(native.x)
    for scratch in workspace:
        scratch.fill_(float("nan"))
    output = fused(native.x, metadata, workspace)
    torch.npu.synchronize()

    check_errors(
        {
            "in_proj": relative_error(workspace[0][: len(projection)], projection),
            "gated_norm": relative_error(workspace[1], native.normalized.reshape_as(workspace[1])),
            "o_proj": relative_error(output, expected),
            "conv": relative_error(conv.index_select(0, conv_ids.long()), native.cs[1:]),
            "correction": relative_error(correction[1:], native.correction[1:]),
            "kg": relative_error(kg[1:], native.kg[1:]),
        }
    )
    torch.testing.assert_close(layer.kv_cache[1], checkpoint, rtol=0, atol=0)
    assert conv[0].count_nonzero().item() == 0
    assert correction[0].isnan().all().item() and kg[0].isnan().all().item()


@pytest.mark.parametrize("batch", [6, 7, 8])
@torch.inference_mode()
def test_kda_verify_projection_latency(batch, monkeypatch, record_property):
    """850E: pytest -qs tests/e2e/pull_request/one_card/test_tilelang_a5.py -k kda_verify_projection_latency.

    Compare only the serving merged BF16 GEMM, including its input padding and output slice.
    Each sample times eight forwards in one graph replay. Fail for a slowdown above 5% in
    at least nine of eleven alternating pairs in each of two measurement windows.
    """
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention
    from vllm_ascend.ops.linear import unquantized_gemm
    from vllm_ascend.utils import maybe_trans_nz

    torch.npu.set_device(0)
    device = torch.npu.get_device_name(0)
    if device != "Ascend950DT_9581":
        pytest.skip(f"The six-token projection optimization targets Ascend950DT_9581, found {device}")
    rows, hidden_size, heads, head_dim = batch * 6, 4096, 64, 128
    width = 3 * heads * head_dim + heads + 2 * head_dim
    generator = torch.Generator(device="npu").manual_seed(2026)
    hidden = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="npu", generator=generator)
    weight = torch.randn(width, hidden_size, dtype=torch.bfloat16, device="npu", generator=generator)
    weight = maybe_trans_nz(weight.mul_(hidden_size**-0.5))
    metadata = Mock(
        spec=GDNAttentionMetadata, num_actual_tokens=rows, num_spec_decodes=batch, num_prefills=0, num_decodes=0
    )
    layer = Glm5NextLinearAttention.__new__(Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    expected_rows = rows

    def project(x):
        assert x.size(0) == expected_rows
        return unquantized_gemm(x, weight, None), None

    monkeypatch.setattr(layer, "in_proj_qkvbfg_a", project, raising=False)
    repeats = 8
    graphs, outputs = [], []
    for padded in (False, True):
        expected_rows = 54 if padded else rows
        layer._pad_verify_projection = padded
        for _ in range(5):
            layer._project_qkvbfg_a(hidden, metadata)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(repeats):
                output = layer._project_qkvbfg_a(hidden, metadata)
        graphs.append(graph)
        outputs.append(output)
    for _ in range(5):
        for graph in graphs:
            graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0.016, atol=0.002)

    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    pairs = []
    for sample in range(22):
        durations = [0.0, 0.0]
        for index in (0, 1) if sample % 2 == 0 else (1, 0):
            start.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            durations[index] = start.elapsed_time(end) * 1000 / repeats
        pairs.append(durations)
    assert all(duration > 0 for pair in pairs for duration in pair)
    baseline, padded_us = (median(pair[i] for pair in pairs) for i in range(2))
    report = json.dumps(
        {
            "device": device,
            "batch": batch,
            "baseline_us": baseline,
            "padded_us": padded_us,
            "delta_pct": 100 * (padded_us / baseline - 1),
            "pairs_us": pairs,
        }
    )
    record_property("projection_timings", report)
    print(report)
    assert not all(sum(p > 1.05 * b for b, p in window) >= 9 for window in (pairs[:11], pairs[11:])), report

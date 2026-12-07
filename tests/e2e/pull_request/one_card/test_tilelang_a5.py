# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor
from vllm.v1.worker.workspace import WorkspaceManager

from tests.ut.ops.test_tilelang_kda import check_bf16_output, check_errors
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


@dataclass(frozen=True)
class KDAConfig:
    batch: int = 1
    tokens: int = 6
    hidden: int = 4096
    heads: int = 64
    dim: int = 128
    lower_bound: float = -5.0
    eps: float = 1e-5


def make_inputs(c: KDAConfig, device: str = "cpu", seed: int = 7) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    b, tokens, h, d, k = c.batch, c.tokens, c.heads, c.dim, c.hidden

    def rand(shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, device=device) * scale).to(dtype)

    return {
        "x": rand((b, tokens, k), 0.3),
        "w_in": rand((3 * h * d + h + 2 * d, k), k**-0.5),
        "w_f": rand((h * d, d), d**-0.5),
        "w_g": rand((h * d, d), d**-0.5),
        "w_o": rand((k, h * d), (h * d) ** -0.5),
        "conv_w": rand((3, h, d, 4), 0.3),
        "history": rand((b, 3, h, d, 3), 0.2),
        "state": rand((b, h, d, d), 0.02, torch.float32),
        "a_log": rand((h,), 0.2, torch.float32),
        "dt_bias": rand((h, d), 0.2, torch.float32),
        "norm_w": rand((d,), 0.2) + 1,
    }


class NativeKDAReference:
    """Run each native stage independently and retain its output and cache state."""

    def __init__(self, c: KDAConfig, inputs: dict[str, torch.Tensor]):
        from fla_npu.ops.ascendc import causal_conv1d_update

        from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
        from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify

        self.c, self.i = c, inputs
        self.conv, self.verify, self.norm = causal_conv1d_update, kda_recoverssm_verify, rms_norm_gated
        b, tokens, h, d = c.batch, c.tokens, c.heads, c.dim
        self.x = inputs["x"].reshape(b * tokens, c.hidden)
        self.cw = inputs["conv_w"].permute(3, 0, 1, 2).reshape(4, 3 * h * d).contiguous()
        self.cs = torch.zeros((b + 1, 3 + tokens - 1, 3 * h * d), device="npu", dtype=torch.bfloat16)
        self.cs[1:, :3] = inputs["history"].permute(0, 4, 1, 2, 3).reshape(b, 3, 3 * h * d)
        self.cs_base = self.cs.clone()
        self.state = torch.zeros((b + 1, h, d, d), device="npu", dtype=torch.float32)
        self.state[1:] = inputs["state"]
        self.correction = torch.empty((b + 1, h, tokens, d), device="npu", dtype=torch.float32)
        self.kg = torch.empty((b + 1, h, tokens, 2 * d), device="npu", dtype=torch.bfloat16)
        self.starts = torch.arange(b + 1, device="npu", dtype=torch.int32) * tokens
        self.indices = torch.arange(1, b + 1, device="npu", dtype=torch.int32)
        self.accepted = torch.ones((b,), device="npu", dtype=torch.int32)
        self.conv_out = torch.empty((b * tokens, 3 * h * d), device="npu", dtype=torch.bfloat16)
        self.core = torch.empty((1, b * tokens, h, d), device="npu", dtype=torch.bfloat16)
        self.normalized = torch.empty_like(self.core)

    def reset(self) -> None:
        self.cs.copy_(self.cs_base)

    def project(self) -> torch.Tensor:
        return F.linear(self.x, self.i["w_in"])

    def __call__(self) -> torch.Tensor:
        c, i = self.c, self.i
        b, tokens, h, d = c.batch, c.tokens, c.heads, c.dim
        projected = self.project()
        qkv, beta, fa, ga = projected.split([3 * h * d, h, d, d], -1)
        gate = F.linear(fa, i["w_f"]).reshape(1, b * tokens, h, d)
        g2 = F.linear(ga, i["w_g"]).reshape(b * tokens, h, d)
        convolved = self.conv(
            qkv,
            self.cs,
            self.cw,
            bias=None,
            activation="silu",
            conv_state_indices=self.indices,
            num_accepted_tokens=self.accepted,
            query_start_loc=self.starts,
            null_block_id=0,
            out=self.conv_out,
        )
        q, k, v = [t.reshape(1, b * tokens, h, d) for t in convolved.split(h * d, -1)]
        core = self.verify(
            q,
            k,
            v,
            gate,
            beta.unsqueeze(0),
            i["a_log"],
            i["dt_bias"],
            c.lower_bound,
            self.state,
            self.correction,
            self.kg,
            self.starts,
            self.indices,
            tokens,
            out=self.core,
        )
        norm = self.norm(core, g2, i["norm_w"], None, activation="sigmoid", eps=c.eps, out=self.normalized)
        output = F.linear(norm.reshape(b * tokens, h * d), i["w_o"])
        return output


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20)).item()


@pytest.mark.parametrize(
    ("batch", "tokens"),
    [
        (1, 1),
        (2, 1),
        (2, 5),
        (3, 2),
        (4, 4),
        (4, 5),
        (4, 6),
        (5, 2),
        (7, 6),
        (10, 6),
        (2, 9),
        (10, 9),
        (8, 10),
        (32, 10),
        (1, 16),
        (10, 16),
    ],
)
@torch.inference_mode()
def test_fused_kda_matches_native_with_distinct_cache_pages(batch, tokens):
    from vllm_ascend.ops.tilelang.fused_kda import FusedKDAVerify

    torch.npu.set_device(0)
    config = KDAConfig(batch=batch, tokens=tokens)
    inputs = make_inputs(config, device="npu", seed=2026)
    native = NativeKDAReference(config, inputs)
    native.accepted.copy_(torch.arange(config.batch, device="npu") % config.tokens + 1)
    native.cs_base[1:, 3:] = torch.randn_like(native.cs_base[1:, 3:]) * 0.25
    native.reset()
    checkpoint = native.state.clone()
    native()

    def project_inputs():
        projected = native.project()
        fa, ga = projected[:, -2 * config.dim :].split(config.dim, -1)
        return projected, F.linear(fa, inputs["w_f"]), F.linear(ga, inputs["w_g"])

    projected, f_gate, g_gate = project_inputs()
    # The convolution and ReplaySSM pages need not have the same physical IDs.
    # Reverse convolution page order for FusedKDAVerify while preserving the same
    # logical history and reference outputs for each request.
    conv_ids = native.indices.flip((0,))
    conv = torch.zeros_like(native.cs_base)
    padded_storage = None
    padding = None
    if (batch, tokens) in ((4, 6), (8, 10)):
        # Exercise both history DMA schedules with gaps between rows and between pages.
        pages, rows, channels = conv.shape
        row_stride = channels + 5 * config.dim
        page_stride = rows * row_stride + 3 * config.dim
        padded_storage = conv.new_full((pages * page_stride,), float("nan"))
        conv = padded_storage.as_strided(conv.shape, (page_stride, row_stride, 1))
        conv.zero_()
        padding = padded_storage.isnan()
    conv.index_copy_(0, conv_ids.long(), native.cs_base[1:])
    # A shorter call may reuse records allocated for a longer verify window.
    capacity = max(6, tokens)
    correction = native.correction.new_full((batch + 1, config.heads, capacity, config.dim), float("nan"))
    kg = native.kg.new_full((batch + 1, config.heads, capacity, 2 * config.dim), float("nan"))
    q_conv, k_conv, v_conv = inputs["conv_w"].unbind(0)
    layer = SimpleNamespace(
        kv_cache=(conv, checkpoint.clone(), correction, kg),
        _conv_state_dim_first=False,
        kda_lower_bound=config.lower_bound,
        q_conv1d=SimpleNamespace(weight=q_conv),
        k_conv1d=SimpleNamespace(weight=k_conv),
        v_conv1d=SimpleNamespace(weight=v_conv),
        A_log=inputs["a_log"],
        dt_bias=inputs["dt_bias"],
        o_norm=SimpleNamespace(weight=inputs["norm_w"], eps=config.eps),
    )
    metadata = torch.stack((conv_ids, native.indices, native.accepted))
    verify = FusedKDAVerify(layer)
    out = torch.full_like(f_gate, float("nan"))

    def check_result(output):
        torch.npu.synchronize()
        assert output.data_ptr() == out.data_ptr()
        expected = native.normalized.reshape_as(output)
        check_bf16_output(output, expected)
        check_errors(
            {
                "gated_norm": relative_error(output, expected),
                "conv": relative_error(conv.index_select(0, conv_ids.long()), native.cs[1:]),
                # The native reference stores records in request order. FusedKDAVerify
                # stores the same records on the explicitly supplied checkpoint pages.
                "correction": relative_error(correction[1:, :, :tokens], native.correction[:batch]),
                "kg": relative_error(kg[1:, :, :tokens], native.kg[:batch]),
            }
        )
        torch.testing.assert_close(layer.kv_cache[1], checkpoint, rtol=0, atol=0)
        assert conv[0].count_nonzero().item() == 0
        if padded_storage is not None and padding is not None:
            assert padded_storage[padding].isnan().all().item()
        assert correction[0].isnan().all().item() and kg[0].isnan().all().item()
        assert correction[:, :, tokens:].isnan().all().item() and kg[:, :, tokens:].isnan().all().item()

    check_result(verify(projected, f_gate, g_gate, metadata, out))
    conv.index_copy_(0, conv_ids.long(), native.cs_base[1:])
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = verify(projected, f_gate, g_gate, metadata, out)

    def check_replay():
        conv.index_copy_(0, conv_ids.long(), native.cs_base[1:])
        correction.fill_(float("nan"))
        kg.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()
        check_result(output)

    check_replay()
    if (batch, tokens) == (4, 5):
        native.x.mul_(0.5)
        native.accepted.copy_(native.accepted.remainder(tokens) + 1)
        metadata[2].copy_(native.accepted)
        native.reset()
        for target, value in zip((projected, f_gate, g_gate), project_inputs()):
            target.copy_(value)
        native()
        check_replay()


@pytest.mark.parametrize(("batch", "tokens"), [(1, 2), (3, 2), (2, 6), (8, 6), (10, 8)])
@torch.inference_mode()
def test_glm53_flash_fused_kda_serving_layout(monkeypatch, batch, tokens):
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    import vllm_ascend.models.glm5next.kda as model_kda
    from vllm_ascend.ops.tilelang import fused_kda

    torch.npu.set_device(0)
    config = KDAConfig(batch=batch, tokens=tokens)
    inputs = make_inputs(config, device="npu", seed=2026)
    native = NativeKDAReference(config, inputs)
    native.accepted.copy_(torch.arange(batch, device="npu") % tokens + 1)
    expected = native()
    conv_ids = native.indices.flip((0,))
    conv = torch.zeros_like(native.cs)
    conv.index_copy_(0, conv_ids.long(), native.cs_base[1:])
    checkpoint = native.state.clone()
    # Reserve an unused request and token slot to check the commit-cache stride.
    record_shape = (batch + 1, config.heads, tokens + 1, config.dim)
    records = SimpleNamespace(
        correction=native.correction.new_full(record_shape, float("nan")),
        key_gate=native.kg.new_full((*record_shape[:-1], 2 * config.dim), float("nan")),
        decay_cache=native.kg.new_full(record_shape, float("nan")),
        normalized_key_cache=native.kg.new_full(record_shape, float("nan")),
    )
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "kda"
    layer._enable_fused_kda = True
    layer._fused_kda_binding = None
    layer._merged_conv_weight = native.cw
    layer._conv_state_dim_first = False
    layer.projection_tp = None
    layer.head_dim = config.dim
    layer.local_num_heads = config.heads
    layer.local_projection_size = config.heads * config.dim
    layer.num_spec = config.tokens - 1
    layer.kda_lower_bound = config.lower_bound
    layer.kv_cache = (conv, checkpoint)
    layer.recoverssm_records = records
    layer.A_log, layer.dt_bias = inputs["a_log"], inputs["dt_bias"]
    layer.o_norm = SimpleNamespace(weight=inputs["norm_w"], eps=config.eps)
    for name, key in (
        ("in_proj_qkvbfg_a", "w_in"),
        ("o_proj", "w_o"),
        ("f_b_proj", "w_f"),
        ("g_b_proj", "w_g"),
    ):
        setattr(layer, name, lambda x, weight=inputs[key]: (F.linear(x, weight), None))
    metadata = object.__new__(GDNAttentionMetadata)
    for name, value in dict(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=config.batch,
        num_spec_decode_tokens=config.batch * config.tokens,
        num_actual_tokens=config.batch * config.tokens,
        spec_state_indices_tensor=native.indices.unsqueeze(1),
        spec_query_start_loc=native.starts,
    ).items():
        setattr(metadata, name, value)
    metadata.spec_decode_metadata = SimpleNamespace(
        spec_causal_conv1d=SimpleNamespace(cache_indices=conv_ids, num_accepted_tokens=native.accepted)
    )
    context = SimpleNamespace(
        attn_metadata={layer.prefix: metadata},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        additional_kwargs={},
    )
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: context)
    monkeypatch.setattr(fused_kda, "wait_for_kv_layer_from_connector", lambda *_: None)
    monkeypatch.setattr(fused_kda, "maybe_save_kv_layer_to_connector", lambda *_: None)
    output = torch.empty_like(expected)
    assert layer._forward(native.x, output) is None
    assert layer._fused_kda_binding is not None

    torch.npu.synchronize()
    check_bf16_output(output, expected)
    assert relative_error(output, expected) < 0.012
    assert relative_error(conv.index_select(0, conv_ids.long()), native.cs[1:]) < 0.003
    assert relative_error(records.correction[:batch, :, :tokens], native.correction[:batch]) < 0.003
    assert relative_error(records.key_gate[:batch, :, :tokens], native.kg[:batch]) < 0.003
    torch.testing.assert_close(checkpoint, native.state, rtol=0, atol=0)
    key, raw_gate = records.key_gate[:batch, :, :tokens].float().chunk(2, dim=-1)
    norm_squared = (key * key).sum(dim=-1, keepdim=True)
    key = key * torch.rsqrt(torch.where(norm_squared > 0, norm_squared, 1.0))
    a = inputs["a_log"].exp().view(1, -1, 1, 1)
    bias = inputs["dt_bias"].view(1, config.heads, 1, config.dim)
    decay = (config.lower_bound * torch.sigmoid(a * (raw_gate + bias))).exp()
    torch.testing.assert_close(records.normalized_key_cache[:batch, :, :tokens], key.bfloat16(), rtol=0.01, atol=0.0001)
    torch.testing.assert_close(records.decay_cache[:batch, :, :tokens], decay.bfloat16(), rtol=0.01, atol=0.0001)
    for cache in (records.correction, records.key_gate, records.normalized_key_cache, records.decay_cache):
        assert cache[batch:].isnan().all().item()
        assert cache[:batch, :, tokens:].isnan().all().item()

    table = torch.zeros((batch + 1, 8), device="npu", dtype=torch.int32)
    fused_kda.stage_kda_sequences(table, metadata)
    layer._fused_kda_binding[3].prepare_uniform_graph(batch, tokens)
    context.batch_descriptor = SimpleNamespace(uniform=True, num_reqs=batch)
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        layer._forward(native.x, output)
    conv.index_copy_(0, conv_ids.long(), native.cs_base[1:])
    output.fill_(float("nan"))
    graph.replay()
    torch.npu.synchronize()
    check_bf16_output(output, expected)
    assert relative_error(output, expected) < 0.012
    assert relative_error(records.correction[:batch, :, :tokens], native.correction[:batch]) < 0.003
    torch.testing.assert_close(checkpoint, native.state, rtol=0, atol=0)

    live = batch - 1
    table[0, 0] = live
    table[0, 1] = live * tokens
    conv.index_copy_(0, conv_ids.long(), native.cs_base[1:])
    output.fill_(float("nan"))
    records.correction.fill_(float("nan"))
    graph.replay()
    torch.npu.synchronize()
    if live:
        check_bf16_output(output[: live * tokens], expected[: live * tokens])
    assert output[live * tokens :].count_nonzero().item() == 0
    assert records.correction[live:].isnan().all().item()
    torch.testing.assert_close(conv.index_select(0, conv_ids[live:].long()), native.cs_base[1 + live :], rtol=0, atol=0)


@pytest.mark.parametrize("length", [3, 17, 63, 64, 65, 129, 257, 1024])
@torch.inference_mode()
def test_fused_kda_sequence_replay(monkeypatch, length):
    """Replay a captured serving dispatch with new offsets, pages and cache ownership."""
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
    from vllm_ascend.models.glm5next.ops.kda import chunk_kda, recurrent_kda
    from vllm_ascend.ops.tilelang import fused_kda
    from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
    from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify

    torch.npu.set_device(0)
    torch.manual_seed(length)
    rows, h, d, capacity = length + 5, 64, 128, 4

    def rand(*shape, dtype=torch.bfloat16):
        return (torch.randn(shape, device="npu") * 0.25).to(dtype)

    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    p, f, g = rand(rows, 24896), rand(1, rows, h, d), rand(rows, h, d)
    out = torch.empty_like(f)
    conv = rand(4, capacity + 2, 3 * h * d)
    state = rand(4, h, d, d, dtype=torch.float32)
    cw = rand(4, 3 * h * d)
    record_shape = (3, h, capacity, d)
    records = SimpleNamespace(
        correction=rand(*record_shape, dtype=torch.float32),
        key_gate=rand(3, h, capacity, 2 * d),
        decay_cache=rand(*record_shape),
        normalized_key_cache=rand(*record_shape),
    )
    layer = SimpleNamespace(
        prefix="kda",
        kv_cache=(conv, state),
        recoverssm_records=records,
        _fused_kda_binding=None,
        _merged_conv_weight=cw,
        _conv_state_dim_first=False,
        kda_lower_bound=-5.0,
        A_log=rand(h, dtype=torch.float32),
        dt_bias=rand(h * d, dtype=torch.float32),
        o_norm=SimpleNamespace(weight=rand(d) + 1, eps=1e-5),
    )
    monkeypatch.setattr(fused_kda, "wait_for_kv_layer_from_connector", lambda *_: None)
    monkeypatch.setattr(fused_kda, "maybe_save_kv_layer_to_connector", lambda *_: None)
    table = torch.zeros(4, 8, device="npu", dtype=torch.int32)
    metadata = object.__new__(GDNAttentionMetadata)
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    before = [cache.clone() for cache in (conv, state, *vars(records).values())]

    def stage(prefill_len, verify_len, prefill_first, initial, cp, sp):
        prefill_tokens = list(range(prefill_len))
        spec_tokens = list(range(prefill_len, prefill_len + verify_len))
        if not prefill_first:
            spec_tokens = list(range(verify_len))
            prefill_tokens = list(range(verify_len, verify_len + prefill_len))
        metadata.num_prefills = int(prefill_len > 1)
        metadata.num_prefill_tokens = prefill_len if prefill_len > 1 else 0
        metadata.num_decodes = int(prefill_len == 1)
        metadata.num_decode_tokens = int(prefill_len == 1)
        metadata.num_spec_decodes = int(verify_len > 0)
        metadata.num_spec_decode_tokens = verify_len
        metadata.num_actual_tokens = prefill_len + verify_len
        metadata.has_initial_state = ids([initial]).bool()
        metadata.non_spec_token_indx, metadata.spec_token_indx = ids(prefill_tokens), ids(spec_tokens)
        metadata.non_spec_state_indices_tensor = ids([sp])
        ordinary = SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=ids([0, prefill_len]), cache_indices=ids([cp]))
        )
        metadata.non_spec_prefill_metadata = metadata.non_spec_decode_metadata = ordinary
        metadata.spec_state_indices_tensor = ids([[cp]])
        metadata.spec_query_start_loc = ids([0, verify_len])
        metadata.spec_decode_metadata = SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(cache_indices=ids([sp]), num_accepted_tokens=ids([2]))
        )
        fused_kda.stage_kda_sequences(table, metadata)
        return prefill_tokens, spec_tokens

    def launch():
        assert fused_kda.try_fused_kda(layer, p, f, g, out, metadata, context)

    def check(prefill_len, verify_len, prefill_first, initial, cp, sp, replay=None):
        for cache, src in zip((conv, state, *vars(records).values()), before):
            cache.copy_(src)
        ordinary, speculative = stage(prefill_len, verify_len, prefill_first, initial, cp, sp)
        expected_conv, expected_state = before[0].clone(), before[1].clone()
        correction, kg, decay, key = [x.clone() for x in before[2:]]
        expected = torch.zeros_like(out)
        for tokens, conv_id, state_id, spec in ((ordinary, cp, sp, False), (speculative, sp, cp, True)):
            if not tokens:
                continue
            sl = slice(tokens[0], tokens[-1] + 1)
            n = len(tokens)
            starts = ids([0, n])
            qkv = causal_conv1d(
                p[sl, : 3 * h * d],
                cw,
                expected_conv,
                starts,
                ids([conv_id]),
                run_mode=int(spec or n == 1),
                initial_state_mode=ids([initial]).bool() if not spec else None,
                num_accepted_tokens=ids([2]) if spec else None,
            )
            q, k, v = (x.reshape(1, n, h, d) for x in qkv.split(h * d, dim=-1))
            beta = p[sl, 3 * h * d : 3 * h * d + h].unsqueeze(0)
            if spec:
                core = kda_recoverssm_verify(
                    q,
                    k,
                    v,
                    f[:, sl],
                    beta,
                    layer.A_log,
                    layer.dt_bias,
                    -5.0,
                    expected_state,
                    correction,
                    kg,
                    starts,
                    ids([state_id]),
                    capacity,
                    decay_cache=decay,
                    normalized_key_cache=key,
                )
            elif n == 1:
                core = recurrent_kda(
                    q, k, v, f[:, sl], beta, expected_state, starts, ids([state_id]), layer.A_log, layer.dt_bias, -5.0
                )
            else:
                chunks = tuple(i for block in range((n + 63) // 64) for i in (0, block))
                chunk = SimpleNamespace(
                    keep_meta=None, cu_seqlens_host=(0, n), cu_seqlens_kern=None, chunk_indices_chunk64_host=chunks
                )
                core = chunk_kda(
                    q,
                    k,
                    v,
                    f[:, sl],
                    beta,
                    expected_state,
                    ids([state_id]),
                    ids([initial]).bool(),
                    chunk,
                    layer.A_log,
                    layer.dt_bias,
                    -5.0,
                )
            expected[:, sl] = rms_norm_gated(core, g[sl], layer.o_norm.weight, None, activation="sigmoid", eps=1e-5)
        out.fill_(float("nan"))
        (replay or launch)()
        torch.npu.synchronize()
        check_bf16_output(out, expected)
        assert relative_error(out, expected) < 0.012
        torch.testing.assert_close(
            out[:, prefill_len + verify_len :], expected[:, prefill_len + verify_len :], rtol=0, atol=0
        )
        torch.testing.assert_close(conv, expected_conv, rtol=0, atol=0)
        torch.testing.assert_close(state[sp], expected_state[sp], rtol=0.035, atol=0.003)
        assert relative_error(state[sp], expected_state[sp]) < 0.015
        untouched = [i for i in range(4) if i != sp]
        torch.testing.assert_close(state[untouched], before[1][untouched], rtol=0, atol=0)
        for actual, reference, saved in zip(vars(records).values(), (correction, kg, decay, key), before[2:]):
            torch.testing.assert_close(actual[1:], saved[1:], rtol=0, atol=0)
            torch.testing.assert_close(actual[0, :, verify_len:], saved[0, :, verify_len:], rtol=0, atol=0)
            if verify_len:
                assert relative_error(actual[0, :, :verify_len], reference[0, :, :verify_len]) < 0.004

    check(length, 2, True, False, 1, 3)
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch()
    check(length, 3, False, True, 3, 2, graph.replay)
    check(1, 0, True, True, 2, 1, graph.replay)
    check(2, 0, True, False, 1, 2, graph.replay)
    # Continue from the just-committed prefill pages on the next decode step.
    before = [cache.clone() for cache in (conv, state, *vars(records).values())]
    check(1, 0, True, True, 1, 2, graph.replay)
    before = [cache.clone() for cache in (conv, state, *vars(records).values())]
    stage(0, 0, True, False, 1, 2)
    out.fill_(float("nan"))
    graph.replay()
    torch.npu.synchronize()
    assert out.count_nonzero().item() == 0
    for cache, saved in zip((conv, state, *vars(records).values()), before):
        torch.testing.assert_close(cache, saved, rtol=0, atol=0)

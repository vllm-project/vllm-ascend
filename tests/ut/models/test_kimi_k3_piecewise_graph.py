# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for Kimi K3/K3.1 FULL_AND_PIECEWISE / PIECEWISE ACLGraph support."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from vllm.compilation.backends import split_graph
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.compilation.piecewise_backend import get_fake_args_from_graph
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule

import vllm_ascend.attention.sfa_v1 as sfa_module
import vllm_ascend.models.common.ops.sequence_parallel as sp_ops
import vllm_ascend.models.kimi_k3.kimi_k3 as kimi_k3
import vllm_ascend.ops.fused_moe.fused_moe as fused_moe_module
import vllm_ascend.ops.kimi_kda as kimi_kda
import vllm_ascend.ops.mla as mla_ops
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadata, PreprocessType
from vllm_ascend.compilation.compiler_interface import compile_fx
from vllm_ascend.models.kimi_k3.kimi_k3 import (
    AscendKimiDecoderLayer,
    AscendKimiK3DeltaAttention,
    AscendKimiLinearModel,
    AscendKimiMLAAttention,
)
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.shared_experts import SharedExpertParallelMode
from vllm_ascend.ops.linear_op import CustomRowParallelOp


def _accelerator_stream_is_usable() -> bool:
    """Return whether Dynamo can read the current accelerator stream.

    Since torch 2.10, every Dynamo trace seeds its stream tracking with
    torch.accelerator.current_stream() whenever torch.accelerator.is_available()
    is truthy. CPU UT renames the privateuse1 backend to "npu" without a device
    guard, and other UT modules may leave torch.npu as a bare MagicMock whose
    is_available() is truthy, so that stream query raises "PyTorch is not
    linked with support for npu devices". With real torch_npu the query works.
    """
    try:
        if not torch.accelerator.is_available():
            return True
        torch.accelerator.current_stream()
    except (AttributeError, RuntimeError):
        return False
    return True


@pytest.fixture(autouse=True)
def _hide_unusable_accelerator_from_dynamo(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Trace on CPU when the mocked NPU backend cannot provide a stream."""
    if _accelerator_stream_is_usable():
        yield
        return
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    yield
    # torch.get_device_module is functools.cache'd, and the probe above cached
    # the mocked torch.npu. Drop it so later tests in this worker that patch
    # torch.npu themselves are not served the stale mock.
    torch.get_device_module.cache_clear()


def _attn_res_fwd_cpu(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor | None,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    res_norm_weight: torch.Tensor,
    res_norm_eps: float,
    valid_blocks: int,
    output_norm_weight: torch.Tensor | None = None,
    output_norm_eps: float = 1e-5,
    block_write_idx: int = -1,
    return_materialized: bool = False,
    mix: bool = True,
    optimize_prefill: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference matching csrc/torch_binding.cpp::_C_ascend::attn_res_fwd."""
    del optimize_prefill
    raw = prefix_sum if addend is None else prefix_sum + addend
    materialized = raw.clone()
    if mix and valid_blocks > 0:
        values = torch.cat((block_residual[:, :valid_blocks], raw.unsqueeze(1)), dim=1).float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + res_norm_eps)
        logits = (normalized * res_norm_weight.float() * proj_weight.float()).sum(-1)
        materialized = (logits.softmax(-1).unsqueeze(-1) * values).sum(1).to(raw.dtype)
    if output_norm_weight is not None:
        val = materialized.float()
        output = (val * torch.rsqrt(val.square().mean(-1, keepdim=True) + output_norm_eps) * output_norm_weight).to(
            raw.dtype
        )
    else:
        output = materialized.clone()
    if block_write_idx >= 0:
        block_residual[:, block_write_idx].copy_(raw)
    return output, raw, materialized if return_materialized else output


def _attn_res_fwd_meta(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor | None,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    res_norm_weight: torch.Tensor,
    res_norm_eps: float,
    valid_blocks: int,
    output_norm_weight: torch.Tensor | None = None,
    output_norm_eps: float = 1e-5,
    block_write_idx: int = -1,
    return_materialized: bool = False,
    mix: bool = True,
    optimize_prefill: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        block_residual,
        proj_weight,
        res_norm_weight,
        res_norm_eps,
        valid_blocks,
        output_norm_weight,
        output_norm_eps,
        block_write_idx,
        mix,
        optimize_prefill,
    )
    output = torch.empty_like(prefix_sum)
    raw_prefix = torch.empty_like(prefix_sum) if addend is not None else prefix_sum
    materialized = torch.empty_like(prefix_sum) if return_materialized else output
    return output, raw_prefix, materialized


@contextmanager
def _cpu_custom_ops_scope(
    *,
    register_attn_res: bool = False,
    register_mla: bool = False,
    register_sp: bool = False,
    register_moe_sp: bool = False,
    mla_impl: Callable[[torch.Tensor, torch.Tensor, str], None] | None = None,
    attn_res_impl: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
):
    """Temporarily bind CPU kernels for Ascend/vLLM custom ops under test."""
    libs: list[torch.library.Library] = []
    try:
        vllm_cpu_lib = torch.library.Library("vllm", "IMPL", "CPU")
        libs.append(vllm_cpu_lib)
        for op_name, impl in (
            ("kimi_kda_forward_with_output", kimi_kda.kimi_kda_forward_with_output),
            ("kimi_kda_forward", kimi_kda.kimi_kda_forward),
        ):
            if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op_name}", "CPU"):
                vllm_cpu_lib.impl(op_name, impl)

        if register_mla:
            fn = mla_impl if mla_impl is not None else mla_ops.mla_forward
            if not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::mla_forward", "CPU"):
                vllm_cpu_lib.impl("mla_forward", fn)

        if register_sp:
            for op_name, impl in (
                ("ascend_sp_shard_impl", sp_ops._ascend_sp_shard_impl),
                ("ascend_sp_reduce_scatter_impl", sp_ops._ascend_sp_reduce_scatter_impl),
                ("ascend_sp_padding_mask_impl", sp_ops._ascend_sp_padding_mask_impl),
            ):
                if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op_name}", "CPU"):
                    vllm_cpu_lib.impl(op_name, impl)

        if register_moe_sp:
            for op_name, impl in (
                (
                    "ascend_moe_routed_input_transform_sp",
                    fused_moe_module._ascend_moe_routed_input_transform_sp,
                ),
                (
                    "ascend_moe_routed_output_transform_sp",
                    fused_moe_module._ascend_moe_routed_output_transform_sp,
                ),
                (
                    "ascend_moe_forward_shared_sp",
                    fused_moe_module._moe_forward_shared,
                ),
            ):
                if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op_name}", "CPU"):
                    vllm_cpu_lib.impl(op_name, impl)

        if register_attn_res:
            if not hasattr(torch.ops._C_ascend, "attn_res_fwd"):
                def_lib = torch.library.Library("_C_ascend", "DEF")
                def_lib.define(
                    "attn_res_fwd(Tensor(b) prefix_sum, Tensor? addend, Tensor(a!) block_residual, "
                    "Tensor proj_weight, Tensor res_norm_weight, float res_norm_eps, int valid_blocks, "
                    "Tensor? output_norm_weight=None, float output_norm_eps=1e-5, int block_write_idx=-1, "
                    "bool return_materialized=False, bool mix=True, bool optimize_prefill=False) "
                    "-> (Tensor(c), Tensor(b), Tensor(c))"
                )
                libs.append(def_lib)
                meta_lib = torch.library.Library("_C_ascend", "IMPL", "Meta")
                meta_lib.impl("attn_res_fwd", _attn_res_fwd_meta)
                libs.append(meta_lib)
            if not torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::attn_res_fwd", "CPU"):
                cpu_lib = torch.library.Library("_C_ascend", "IMPL", "CPU")
                cpu_lib.impl("attn_res_fwd", attn_res_impl if attn_res_impl is not None else _attn_res_fwd_cpu)
                libs.append(cpu_lib)
            for op_name, impl in (
                ("ascend_kimi_attn_res_fwd", kimi_k3._ascend_kimi_attn_res_fwd),
                ("ascend_kimi_attn_res_fwd_write", kimi_k3._ascend_kimi_attn_res_fwd_write),
                ("ascend_kimi_attn_res_fwd_add", kimi_k3._ascend_kimi_attn_res_fwd_add),
                ("ascend_kimi_attn_res_fwd_add_write", kimi_k3._ascend_kimi_attn_res_fwd_add_write),
                ("ascend_kimi_attn_res_fwd_materialized", kimi_k3._ascend_kimi_attn_res_fwd_materialized),
            ):
                if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op_name}", "CPU"):
                    vllm_cpu_lib.impl(op_name, impl)

        yield
    finally:
        for lib in reversed(libs):
            lib._destroy()


@pytest.mark.parametrize("shard_size", [1, 2, 4, 8])
@pytest.mark.parametrize("num_tokens", [1, 3, 4, 7, 16])
def test_kimi_kda_custom_ops_registered_and_fake_shape_inference(shard_size: int, num_tokens: int) -> None:
    """Both KDA custom ops must expose exact schema and concrete/symbolic fake inference."""
    with_out_schema = torch.ops.vllm.kimi_kda_forward_with_output.default._schema
    assert with_out_schema.arguments[1].alias_info is not None
    assert with_out_schema.arguments[1].alias_info.is_write

    returning_schema = torch.ops.vllm.kimi_kda_forward.default._schema
    assert all(arg.alias_info is None for arg in returning_schema.arguments)

    hidden_size = 16
    expected_rows = (num_tokens + shard_size - 1) // shard_size
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env) as fake_mode:
        hidden = fake_mode.from_tensor(torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16))
        out_buf = fake_mode.from_tensor(torch.empty((expected_rows, hidden_size), dtype=torch.bfloat16))
        res_with_out = torch.ops.vllm.kimi_kda_forward_with_output(hidden, out_buf, "layer.0")
        assert res_with_out is None
        assert tuple(out_buf.shape) == (expected_rows, hidden_size)

        res_returning = torch.ops.vllm.kimi_kda_forward(hidden, "layer.0", shard_size)
        assert tuple(res_returning.shape) == (expected_rows, hidden_size)
        assert res_returning.dtype == hidden.dtype

        # Symbolic token dimension (SymInt) must infer cdiv(s0, shard_size) without specializing.
        sym_t = shape_env.create_unbacked_symint()
        sym_hidden = torch.empty((sym_t, hidden_size), dtype=torch.bfloat16)
        sym_res = torch.ops.vllm.kimi_kda_forward(sym_hidden, "layer.0", shard_size)
        assert sym_res.shape[1] == hidden_size
        assert sym_res.shape[0] == (sym_t + shard_size - 1) // shard_size


def test_kimi_kda_eager_break_decorator_only_on_with_output(monkeypatch) -> None:
    """Only kimi_kda_forward_with_output may break breakable-graph capture."""
    layer = SimpleNamespace(
        _forward_kda=MagicMock(
            side_effect=lambda hidden, output_buffer=None: (
                output_buffer.copy_(hidden * 2) if output_buffer is not None else hidden * 2
            )
        )
    )
    context = SimpleNamespace(
        no_compile_layers={"kda.0": layer},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
    )
    monkeypatch.setattr(kimi_kda, "get_forward_context", lambda: context)
    monkeypatch.setattr("vllm.compilation.breakable_cudagraph.is_forward_context_available", lambda: True)
    monkeypatch.setattr("vllm.compilation.breakable_cudagraph.get_forward_context", lambda: context)
    monkeypatch.setattr("vllm.compilation.breakable_cudagraph.weak_ref_tensor", lambda t: t)

    eager_callbacks: list[Callable[[], None]] = []

    class FakeCapture:
        _capturing = True

        def add_eager(self, fn):
            eager_callbacks.append(fn)
            self._capturing = False
            try:
                return fn()
            finally:
                self._capturing = True

    monkeypatch.setattr(BreakableCUDAGraphCapture, "current", classmethod(lambda cls: FakeCapture()))

    hidden = torch.ones((4, 8))
    output = torch.zeros_like(hidden)
    kimi_kda.kimi_kda_forward_with_output(hidden, output, "kda.0")
    assert len(eager_callbacks) == 1
    torch.testing.assert_close(output, hidden * 2)

    eager_callbacks.clear()
    returned = kimi_kda.kimi_kda_forward(hidden, "kda.0", 1)
    assert eager_callbacks == []
    torch.testing.assert_close(returned, hidden * 2)


@pytest.mark.parametrize(
    "cudagraph_mode,expected_needs_buffer",
    [
        (CUDAGraphMode.PIECEWISE, True),
        (CUDAGraphMode.FULL_AND_PIECEWISE, True),
        (CUDAGraphMode.FULL, False),
        (CUDAGraphMode.FULL_DECODE_ONLY, False),
        (CUDAGraphMode.NONE, False),
    ],
)
@pytest.mark.parametrize("shard_size", [1, 4])
def test_kimi_kda_forward_dispatch_and_compiled_boundary(
    monkeypatch, cudagraph_mode: CUDAGraphMode, expected_needs_buffer: bool, shard_size: int
) -> None:
    """AscendKimiK3DeltaAttention routes through the right custom op across graph modes and shard sizes."""
    torch._dynamo.reset()

    def fake_upstream_init(attention, _config, _vllm_config, prefix):
        nn.Module.__init__(attention)
        attention.prefix = prefix
        attention.hidden_size = 8
        attention.recoverssm_records = None
        attention.o_norm = SimpleNamespace(eps=1e-5)
        attention.conv_size = 4
        attention.local_projection_size = 2
        attention.model_config = SimpleNamespace(dtype=torch.float32)
        attention.conv1d = nn.Module()
        attention.conv1d.weight = nn.Parameter(torch.empty(6, 1, 4))
        attention.conv1d.quant_method = SimpleNamespace(process_weights_after_loading=lambda: None)

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(multimodal_config=None, enable_prompt_embeds=False),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=cudagraph_mode,
        ),
    )
    with patch("vllm_ascend.ops.kimi_kda.KimiK3DeltaAttention.__init__", new=fake_upstream_init):
        layer = AscendKimiK3DeltaAttention(SimpleNamespace(rms_norm_eps=1e-6), vllm_config, prefix="layers.0.self_attn")

    assert layer._needs_output_buffer is expected_needs_buffer
    assert layer._use_compiled_custom_op is True
    assert layer.output_token_shard_size == 1
    layer.output_token_shard_size = shard_size
    layer.qkv_layout = None
    layer.pcp_size = 1

    context = SimpleNamespace(attn_metadata=None, no_compile_layers={layer.prefix: layer})
    seen_metadata: list[object] = []

    def fake_projections(hidden_states: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        del positions
        seen_metadata.append(context.attn_metadata)
        out_rows = (hidden_states.shape[0] + shard_size - 1) // shard_size
        if context.attn_metadata is None:
            return torch.zeros((out_rows, hidden_states.shape[1]), dtype=hidden_states.dtype)
        # Deterministic shard-0 slice after zero-padding to TP multiple.
        padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, (-hidden_states.shape[0]) % shard_size))
        return padded[:out_rows] * 3.0

    layer._forward_projections = fake_projections  # type: ignore[method-assign]
    monkeypatch.setattr(kimi_kda, "get_forward_context", lambda: context)

    captured_targets: list[str] = []

    def inspect_backend(gm: torch.fx.GraphModule, example_inputs):
        del example_inputs
        captured_targets.extend(str(node.target) for node in gm.graph.nodes if node.op == "call_function")
        return gm.forward

    with _cpu_custom_ops_scope(), torch.inference_mode():
        compiled = torch.compile(layer, backend=inspect_backend, fullgraph=True, dynamic=True)
        for num_tokens in (16, 7, 5):
            hidden = torch.arange(num_tokens * 8, dtype=torch.float32).view(num_tokens, 8)
            positions = torch.arange(num_tokens)
            expected_rows = (num_tokens + shard_size - 1) // shard_size

            context.attn_metadata = None
            zero_out = compiled(hidden, positions)
            assert zero_out.shape == (expected_rows, 8)
            torch.testing.assert_close(zero_out, torch.zeros_like(zero_out))

            context.attn_metadata = {"live": num_tokens}
            live_out = compiled(hidden, positions)
            assert live_out.shape == (expected_rows, 8)
            padded = torch.nn.functional.pad(hidden, (0, 0, 0, (-num_tokens) % shard_size))
            torch.testing.assert_close(live_out, padded[:expected_rows] * 3.0)

    expected_op = "vllm.kimi_kda_forward_with_output" if expected_needs_buffer else "vllm.kimi_kda_forward"
    unexpected_op = "vllm.kimi_kda_forward" if expected_needs_buffer else "vllm.kimi_kda_forward_with_output"
    assert any(t == expected_op or t.startswith(f"{expected_op}.") for t in captured_targets)
    assert not any(t == unexpected_op or t.startswith(f"{unexpected_op}.") for t in captured_targets)
    assert seen_metadata == [None, {"live": 16}, None, {"live": 7}, None, {"live": 5}]


@pytest.mark.parametrize("attn_kind", ["mla", "kda"])
def test_enable_o_proj_mm_reduce_scatter_sets_shard_size_for_kda_and_mla(monkeypatch, attn_kind: str) -> None:
    """Fused O-projection ReduceScatter must propagate TP shard size to both MLA and KDA layers."""
    layer = AscendKimiDecoderLayer.__new__(AscendKimiDecoderLayer)
    nn.Module.__init__(layer)
    layer.use_sequence_parallel = True
    layer.use_attn_residuals = True

    o_proj = SimpleNamespace(tp_size=4, custom_op=None)
    if attn_kind == "mla":
        attn = AscendKimiMLAAttention.__new__(AscendKimiMLAAttention)
        nn.Module.__init__(attn)
        attn.o_proj = o_proj
        attn.mla_attn = SimpleNamespace(output_token_shard_size=1)
    else:
        attn = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
        nn.Module.__init__(attn)
        attn.o_proj = o_proj
        attn.output_token_shard_size = 1
    layer.self_attn = attn

    monkeypatch.setattr(
        kimi_k3,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: True),
    )
    monkeypatch.setattr(kimi_k3, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=0))
    sentinel_op = object()

    class _StubFusedOp:
        @staticmethod
        def unsupported_reason(_proj):
            return None

        def __new__(cls, _proj):
            return sentinel_op

    monkeypatch.setattr(kimi_k3, "KimiOProjMMReduceScatterOp", _StubFusedOp)

    enabled = layer._enable_o_proj_mm_reduce_scatter(SimpleNamespace(lora_config=None))
    assert enabled is True
    assert o_proj.custom_op is sentinel_op
    if attn_kind == "mla":
        assert attn.mla_attn.output_token_shard_size == 4
    else:
        assert attn.output_token_shard_size == 4


@pytest.mark.parametrize("requested_mode", [CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.PIECEWISE])
def test_ascend_kimi_linear_model_enables_piecewise_cudagraph_mode(requested_mode: CUDAGraphMode) -> None:
    """@support_torch_compile makes has_compiled_submodule True and preserves piecewise graph modes."""
    assert issubclass(AscendKimiLinearModel, TorchCompileWithNoGuardsWrapper)
    # __new__-constructed fixtures keep do_not_compile=True for legacy unit tests.
    bare = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(bare)
    assert bare.do_not_compile is True
    assert has_compiled_submodule(bare) is False

    # Simulate normal decorated initialization with VLLM_COMPILE active.
    compiled_model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(compiled_model)
    compiled_model.do_not_compile = False
    assert has_compiled_submodule(compiled_model) is True

    # With piecewise_capture_available=True (provided by has_compiled_submodule),
    # FULL_AND_PIECEWISE and PIECEWISE survive resolve_cudagraph_mode_and_sizes.
    cfg_enabled = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=requested_mode,
        cudagraph_capture_sizes=[4, 8, 16],
    )
    resolved_enabled = cfg_enabled.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport.UNIFORM_BATCH,
        "AscendSFABackend",
        1,
        max_num_reqs=16,
        piecewise_capture_available=has_compiled_submodule(compiled_model),
    )
    assert resolved_enabled == requested_mode

    # Without @support_torch_compile (piecewise_capture_available=False),
    # upstream downgrades FULL_AND_PIECEWISE -> FULL_DECODE_ONLY and PIECEWISE -> NONE.
    cfg_disabled = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=requested_mode,
        cudagraph_capture_sizes=[4, 8, 16],
    )
    resolved_disabled = cfg_disabled.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport.UNIFORM_BATCH,
        "AscendSFABackend",
        1,
        max_num_reqs=16,
        piecewise_capture_available=False,
    )
    expected_downgrade = (
        CUDAGraphMode.FULL_DECODE_ONLY if requested_mode == CUDAGraphMode.FULL_AND_PIECEWISE else CUDAGraphMode.NONE
    )
    assert resolved_disabled == expected_downgrade


class _MockLinearAttnBase(nn.Module):
    """Minimal MLA wrapper calling vllm::mla_forward for CPU split_graph tests."""

    def __init__(self, prefix: str, hidden_size: int, output_token_shard_size: int) -> None:
        super().__init__()
        self.prefix = prefix
        self.hidden_size = hidden_size
        self.output_token_shard_size = output_token_shard_size

    def forward(self, *, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        del positions
        num_output_tokens = (hidden_states.shape[0] + self.output_token_shard_size - 1) // self.output_token_shard_size
        output = torch.empty(
            (num_output_tokens, self.hidden_size), dtype=hidden_states.dtype, device=hidden_states.device
        )
        torch.ops.vllm.mla_forward(hidden_states, output, self.prefix)
        return output


class _MockDenseMLP(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.scale + 0.05


class _StubNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.variance_epsilon = eps


class _StubProj(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)


def _build_kimi_stage_for_compile_test(
    *,
    num_layers: int,
    start_layer: int,
    end_layer: int,
    hidden_size: int,
    attn_res_block_size: int,
    use_sequence_parallel: bool,
    fuse_o_proj_mm_reduce_scatter: bool,
    tp_size: int,
    aux_layers: list[int],
    is_first_rank: bool,
    is_last_rank: bool,
    no_compile_layers: dict[str, object],
    state_box: dict[str, int | None],
) -> AscendKimiLinearModel:
    """Build a real AscendKimiLinearModel stage exercising real forward_attn_residual and split ops."""
    model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.do_not_compile = True
    model.config = SimpleNamespace(
        attn_res_block_size=attn_res_block_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        rms_norm_eps=1e-5,
    )
    model.start_layer = start_layer
    model.end_layer = end_layer
    model.use_sequence_parallel = use_sequence_parallel
    model.dspark_aux_capture_materialized = False
    model.aux_hidden_state_layers = list(aux_layers)
    model._is_vllm_0_34_0 = True
    model._aux_slot_base_cached = sum(1 for idx in aux_layers if idx <= start_layer) if not is_first_rank else 0
    model._aux_upstream_total_cached = model._aux_slot_base_cached if is_last_rank else 0

    def pack_local_aux(aux_list: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        base = model._aux_slot_base_cached
        return {f"{model.AUX_HIDDEN_STATE_KEY}{base + i}": t for i, t in enumerate(aux_list)}

    def collect_remote_aux(intermediate: IntermediateTensors) -> list[torch.Tensor]:
        if model._aux_upstream_total_cached == 0:
            return []
        return [intermediate[f"{model.AUX_HIDDEN_STATE_KEY}{i}"] for i in range(model._aux_upstream_total_cached)]

    model.pack_local_aux_hidden_states = pack_local_aux  # type: ignore[method-assign]
    model.collect_remote_aux_hidden_states = collect_remote_aux  # type: ignore[method-assign]

    layers: list[nn.Module] = []
    shard_size = tp_size if (use_sequence_parallel and fuse_o_proj_mm_reduce_scatter) else 1

    for layer_idx in range(num_layers):
        if not (start_layer <= layer_idx < end_layer):
            layers.append(nn.Identity())
            continue
        dec = AscendKimiDecoderLayer.__new__(AscendKimiDecoderLayer)
        nn.Module.__init__(dec)
        dec.layer_idx = layer_idx
        dec.hidden_size = hidden_size
        dec.use_sequence_parallel = use_sequence_parallel
        dec.use_attn_residuals = True
        dec.fuse_o_proj_mm_reduce_scatter = fuse_o_proj_mm_reduce_scatter
        dec.is_block_write_layer = layer_idx % attn_res_block_size == 0
        dec.block_write_idx = layer_idx // attn_res_block_size
        dec.prev_valid_blocks = (layer_idx + attn_res_block_size - 1) // attn_res_block_size

        dec.input_layernorm = _StubNorm(hidden_size)
        dec.post_attention_layernorm = _StubNorm(hidden_size)
        dec.self_attention_res_norm = _StubNorm(hidden_size)
        dec.mlp_res_norm = _StubNorm(hidden_size)
        torch.manual_seed(100 + layer_idx)
        dec.self_attention_res_proj = _StubProj(torch.randn(1, hidden_size) * 0.1)
        dec.mlp_res_proj = _StubProj(torch.randn(1, hidden_size) * 0.1)

        prefix = f"model.layers.{layer_idx}.self_attn"
        weight_scale = 0.5 + 0.1 * layer_idx
        is_mla_layer = (layer_idx % 3) == 1

        def make_active_attn_fn(scale: float, sharded: bool):
            def compute(hidden: torch.Tensor, output_buffer: torch.Tensor) -> None:
                # Deliberately poison output_buffer first to prove the split op overwrites it cleanly.
                output_buffer.fill_(float("nan"))
                active = state_box["num_actual_tokens"]
                full_t = hidden.shape[0]
                live_t = full_t if active is None else min(active, full_t)
                out_full = torch.zeros_like(hidden)
                # Causal-like deterministic per-token transform depending on token position & values.
                out_full[:live_t] = hidden[:live_t] * scale + 0.01 * torch.arange(
                    live_t, dtype=hidden.dtype, device=hidden.device
                ).unsqueeze(-1)
                if sharded:
                    result = sp_ops._ascend_sp_reduce_scatter_impl(out_full)
                else:
                    result = out_full
                output_buffer.copy_(result)

            return compute

        attn_compute = make_active_attn_fn(weight_scale, fuse_o_proj_mm_reduce_scatter and use_sequence_parallel)

        if is_mla_layer:
            dec.self_attn = _MockLinearAttnBase(prefix, hidden_size, shard_size)
            no_compile_layers[prefix] = SimpleNamespace(
                mla_attn=SimpleNamespace(
                    layer_name=prefix,
                    kv_cache=None,
                    impl=SimpleNamespace(
                        forward=lambda _ln, h, _kv, _meta, out, fn=attn_compute: fn(h, out),
                    ),
                )
            )
        else:
            kda = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
            nn.Module.__init__(kda)
            kda.prefix = prefix
            kda.hidden_size = hidden_size
            kda._needs_output_buffer = True
            kda._use_compiled_custom_op = True
            kda.output_token_shard_size = shard_size

            def _fake_forward_kda(
                hidden_states: torch.Tensor,
                positions: torch.Tensor | None = None,
                output_buffer: torch.Tensor | None = None,
                fn: Callable[[torch.Tensor, torch.Tensor | None], None] = attn_compute,
            ) -> None:
                del positions
                fn(hidden_states, output_buffer)

            kda._forward_kda = _fake_forward_kda  # type: ignore[method-assign]
            dec.self_attn = kda
            no_compile_layers[prefix] = kda

        dec.mlp = _MockDenseMLP(scale=0.3 + 0.05 * layer_idx)
        layers.append(dec)

    model.layers = nn.ModuleList(layers)
    if is_last_rank:
        torch.manual_seed(999)
        model.output_attn_res_norm = _StubNorm(hidden_size)
        model.output_attn_res_proj = _StubProj(torch.randn(1, hidden_size) * 0.1)
    return model


def _make_piecewise_split_backend(splitting_ops: list[str], record: dict[str, Any]):
    """Real vLLM split_graph + get_fake_args_from_graph + Ascend compile_fx (aot_autograd)."""

    def backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        del example_inputs
        record["compile_count"] = int(record.get("compile_count", 0)) + 1
        split_gm, split_items = split_graph(gm, splitting_ops)
        compiled_piece_names: list[str] = []
        compiled_piece_graphs: dict[str, torch.fx.GraphModule] = {}
        split_op_names: list[str] = []
        split_op_targets: list[str] = []
        for item in split_items:
            if item.is_splitting_graph:
                split_op_names.append(item.submod_name)
                for node in item.graph.graph.nodes:
                    if node.op == "call_function":
                        split_op_targets.append(str(node.target))
            else:
                compiled_piece_names.append(item.submod_name)
                fake_args = get_fake_args_from_graph(item.graph)

                def _capture_inner(g: torch.fx.GraphModule, _inp, name=item.submod_name):
                    compiled_piece_graphs[name] = g
                    return g

                with torch._guards.tracing(None):
                    compiled = compile_fx(
                        graph=item.graph,
                        example_inputs=fake_args,
                        inner_compile=_capture_inner,
                        decompositions={},
                    )
                split_gm.__dict__[item.submod_name] = compiled

        record["compiled_piece_names"] = compiled_piece_names
        record["compiled_piece_graphs"] = compiled_piece_graphs
        record["split_op_names"] = split_op_names
        record["split_op_targets"] = split_op_targets
        return split_gm

    return backend


class _StubForwardContext:
    """Plain Python stand-in for vLLM ForwardContext (traceable by Dynamo setattr)."""

    def __init__(self, no_compile_layers: dict[str, object]) -> None:
        self.attn_metadata: dict[str, object] = {}
        self.no_compile_layers = no_compile_layers
        self.is_padding: torch.Tensor | None = None
        self.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        self.additional_kwargs: dict[str, Any] = {}


@pytest.mark.parametrize("fuse_o_proj_mm_reduce_scatter", [False, True])
def test_kimi_model_split_graph_and_aot_piecewise_matches_eager_for_sp_attnres(
    monkeypatch, fuse_o_proj_mm_reduce_scatter: bool
) -> None:
    """Real Dynamo + vLLM split_graph + aot_autograd on AscendKimiLinearModel (SP + AttnRes).

    Compiles once at TP-aligned capture size (T=16), then validates:
    1. Split boundaries occur at every vllm::kimi_kda_forward_with_output and vllm::mla_forward.
    2. Padded piecewise short prefills (T_padded=16, actual=3 and 7) produce exact active outputs
       with zero truncation and zero NaN leakage.
    3. Unaligned eager sizes (T=5, 7, 13 where T % TP != 0) execute without recompilation or
       trailing-token truncation (proving ascend_sp_* avoids upstream modulo shape-baking).
    """
    torch._dynamo.reset()
    tp_size = 4
    hidden_size = 8
    num_layers = 3
    no_compile_layers: dict[str, object] = {}
    state_box: dict[str, int | None] = {"num_actual_tokens": None}
    rank_box = {"tp_rank": 0}

    def fake_all_gather(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        # Simulate TP all_gather across 4 identical-layout ranks by repeating along dim 0
        # when testing single-rank execution, or collecting across all ranks in the loop below.
        assert dim == 0
        return x.repeat(tp_size, *([1] * (x.ndim - 1)))

    def fake_reduce_scatter(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        chunks = x.chunk(tp_size, dim=0)
        return chunks[rank_box["tp_rank"]].clone()

    forward_ctx = _StubForwardContext(no_compile_layers)
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    tp_group = SimpleNamespace(device_communicator=None)

    model = _build_kimi_stage_for_compile_test(
        num_layers=num_layers,
        start_layer=0,
        end_layer=num_layers,
        hidden_size=hidden_size,
        attn_res_block_size=2,
        use_sequence_parallel=True,
        fuse_o_proj_mm_reduce_scatter=fuse_o_proj_mm_reduce_scatter,
        tp_size=tp_size,
        aux_layers=[],
        is_first_rank=True,
        is_last_rank=True,
        no_compile_layers=no_compile_layers,
        state_box=state_box,
    )

    # Full multi-rank collective simulator for true TP=4 parity check on rank 0..3.
    # For single-process compile validation we run with tp_size=4 and deterministic per-rank
    # gather/reduce_scatter that preserves exact token-shard slicing across ranks.
    with ExitStack() as stack:
        stack.enter_context(_cpu_custom_ops_scope(register_attn_res=True, register_mla=True, register_sp=True))
        monkeypatch.setattr(kimi_k3, "get_pp_group", lambda: pp_group)
        monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(kimi_kda, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(mla_ops, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_rank", lambda: rank_box["tp_rank"])
        monkeypatch.setattr(sp_ops, "get_tp_group", lambda: tp_group)
        monkeypatch.setattr(sp_ops, "tensor_model_parallel_all_gather", fake_all_gather)
        monkeypatch.setattr(sp_ops, "tensor_model_parallel_reduce_scatter", fake_reduce_scatter)

        split_record: dict[str, Any] = {}
        splitting_ops = ["vllm::kimi_kda_forward_with_output", "vllm::mla_forward"]
        backend = _make_piecewise_split_backend(splitting_ops, split_record)

        with torch.inference_mode():
            compiled_fn = torch.compile(model.forward, backend=backend, fullgraph=True)

            # 1) Compile at TP-aligned PIECEWISE bucket size T=16, then test padded short prefills
            #    and unaligned eager token lengths without recompiling.
            for num_tokens, actual_tokens in [(16, 16), (16, 3), (16, 7), (5, 5), (7, 7), (13, 13)]:
                state_box["num_actual_tokens"] = actual_tokens
                torch.manual_seed(42 + num_tokens * 10 + actual_tokens)
                inputs_embeds = torch.randn(num_tokens, hidden_size, dtype=torch.float32)
                positions = torch.arange(num_tokens)

                # Mark dim 0 dynamic on first call (mirroring @support_torch_compile dynamic_arg_dims).
                if num_tokens == 16 and actual_tokens == 16:
                    torch._dynamo.mark_dynamic(inputs_embeds, 0)
                    torch._dynamo.mark_dynamic(positions, 0)

                # Each forward step starts with a fresh per-step ForwardContext.is_padding.
                forward_ctx.is_padding = None
                eager_out = model.forward(None, positions, None, inputs_embeds=inputs_embeds)
                forward_ctx.is_padding = None
                compiled_out = compiled_fn(None, positions, None, inputs_embeds=inputs_embeds)

                assert compiled_out.shape == (num_tokens, hidden_size)
                assert torch.isfinite(compiled_out[:actual_tokens]).all()
                torch.testing.assert_close(
                    compiled_out[:actual_tokens], eager_out[:actual_tokens], rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(compiled_out, eager_out, rtol=1e-5, atol=1e-5)

        # Exactly one compilation across all aligned + unaligned dynamic shapes.
        assert split_record["compile_count"] == 1
        # 3 layers (2 KDA + 1 MLA) split the FX graph into 4 compiled piecewise pieces + 3 split ops.
        assert len(split_record["compiled_piece_names"]) == num_layers + 1
        assert len(split_record["split_op_names"]) == num_layers
        assert sum("kimi_kda_forward_with_output" in t for t in split_record["split_op_targets"]) == 2
        assert sum("mla_forward" in t for t in split_record["split_op_targets"]) == 1


def test_kimi_model_pp_stages_piecewise_split_graph_with_intermediate_tensors_and_aux(monkeypatch) -> None:
    """Multi-stage PP (first/middle/last) with IntermediateTensors, AttnRes, SP, and aux relays."""
    torch._dynamo.reset()
    tp_size = 4
    hidden_size = 8
    num_layers = 6
    attn_res_block_size = 2
    aux_layers = [2, 4]
    stage_ranges = [(0, 2), (2, 4), (4, 6)]

    state_box: dict[str, int | None] = {"num_actual_tokens": None}
    pp_state = {"group": SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)}
    no_compile_layers: dict[str, object] = {}
    forward_ctx = _StubForwardContext(no_compile_layers)
    tp_group = SimpleNamespace(device_communicator=None)

    def fake_all_gather(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return x.repeat(tp_size, *([1] * (x.ndim - 1)))

    def fake_reduce_scatter(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return x.chunk(tp_size, dim=0)[0].clone()

    # Build unsplit PP=1 reference model and 3 PP stages with identical seeded weights.
    ref_model = _build_kimi_stage_for_compile_test(
        num_layers=num_layers,
        start_layer=0,
        end_layer=num_layers,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=True,
        fuse_o_proj_mm_reduce_scatter=True,
        tp_size=tp_size,
        aux_layers=aux_layers,
        is_first_rank=True,
        is_last_rank=True,
        no_compile_layers=no_compile_layers,
        state_box=state_box,
    )

    stages: list[tuple[AscendKimiLinearModel, SimpleNamespace, dict[str, Any]]] = []
    for stage_idx, (start_l, end_l) in enumerate(stage_ranges):
        is_first = stage_idx == 0
        is_last = stage_idx == len(stage_ranges) - 1
        stage_group = SimpleNamespace(is_first_rank=is_first, is_last_rank=is_last, world_size=len(stage_ranges))
        stage_model = _build_kimi_stage_for_compile_test(
            num_layers=num_layers,
            start_layer=start_l,
            end_layer=end_l,
            hidden_size=hidden_size,
            attn_res_block_size=attn_res_block_size,
            use_sequence_parallel=True,
            fuse_o_proj_mm_reduce_scatter=True,
            tp_size=tp_size,
            aux_layers=aux_layers,
            is_first_rank=is_first,
            is_last_rank=is_last,
            no_compile_layers=no_compile_layers,
            state_box=state_box,
        )
        stages.append((stage_model, stage_group, {}))

    splitting_ops = ["vllm::kimi_kda_forward_with_output", "vllm::mla_forward"]
    with ExitStack() as stack:
        stack.enter_context(_cpu_custom_ops_scope(register_attn_res=True, register_mla=True, register_sp=True))
        monkeypatch.setattr(kimi_k3, "get_pp_group", lambda: pp_state["group"])
        monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(kimi_kda, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(mla_ops, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(sp_ops, "get_tp_group", lambda: tp_group)
        monkeypatch.setattr(sp_ops, "tensor_model_parallel_all_gather", fake_all_gather)
        monkeypatch.setattr(sp_ops, "tensor_model_parallel_reduce_scatter", fake_reduce_scatter)

        compiled_stages = [
            (
                torch.compile(
                    stage_model.forward,
                    backend=_make_piecewise_split_backend(splitting_ops, record),
                    fullgraph=True,
                ),
                stage_group,
                record,
            )
            for stage_model, stage_group, record in stages
        ]

        with torch.inference_mode():
            for call_idx, (num_tokens, actual_tokens) in enumerate([(16, 16), (16, 5), (7, 7), (5, 5)]):
                state_box["num_actual_tokens"] = actual_tokens
                torch.manual_seed(2026 + num_tokens + actual_tokens)
                inputs_embeds = torch.randn(num_tokens, hidden_size, dtype=torch.float32)
                positions = torch.arange(num_tokens)

                # Reference PP=1 eager pass
                pp_state["group"] = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
                forward_ctx.is_padding = None
                ref_hidden, ref_aux = ref_model.forward(None, positions, None, inputs_embeds=inputs_embeds)

                # Compiled PP=3 piecewise pass with IntermediateTensors handoff
                intermediate: IntermediateTensors | None = None
                stage_out = None
                for stage_idx, (compiled_fn, stage_group, _rec) in enumerate(compiled_stages):
                    pp_state["group"] = stage_group
                    forward_ctx.is_padding = None
                    stage_positions = positions.clone()
                    stage_embeds = inputs_embeds.clone() if stage_idx == 0 else None
                    if call_idx == 0:
                        torch._dynamo.mark_dynamic(stage_positions, 0)
                        if stage_embeds is not None:
                            torch._dynamo.mark_dynamic(stage_embeds, 0)
                        if intermediate is not None:
                            for t in intermediate.tensors.values():
                                torch._dynamo.mark_dynamic(t, 0)
                    stage_out = compiled_fn(
                        None,
                        stage_positions,
                        intermediate,
                        inputs_embeds=stage_embeds,
                    )
                    if stage_idx < len(compiled_stages) - 1:
                        assert isinstance(stage_out, IntermediateTensors)
                        # Carry upstream aux slots forward just like vLLM's PP runner relay.
                        relayed = dict(stage_out.tensors)
                        if intermediate is not None:
                            for key, val in intermediate.tensors.items():
                                if key.startswith(AscendKimiLinearModel.AUX_HIDDEN_STATE_KEY):
                                    relayed.setdefault(key, val)
                        intermediate = IntermediateTensors(relayed)

                assert isinstance(stage_out, tuple)
                pp_hidden, pp_aux = stage_out
                assert pp_hidden.shape == (num_tokens, hidden_size)
                assert len(pp_aux) == len(ref_aux) == len(aux_layers)
                torch.testing.assert_close(pp_hidden, ref_hidden, rtol=1e-5, atol=1e-5)
                for got_aux, exp_aux in zip(pp_aux, ref_aux):
                    torch.testing.assert_close(got_aux, exp_aux, rtol=1e-5, atol=1e-5)

        expected_stage_split_counts = [
            # is_mla_layer = (layer_idx % 3) == 1:
            # Stage 0 (layers 0, 1) -> 1 KDA, 1 MLA
            # Stage 1 (layers 2, 3) -> 2 KDA, 0 MLA
            # Stage 2 (layers 4, 5) -> 1 KDA, 1 MLA
            (1, 1),
            (2, 0),
            (1, 1),
        ]
        for (_stage_model, _stage_group, record), (exp_kda, exp_mla) in zip(stages, expected_stage_split_counts):
            assert record["compile_count"] == 1
            # Each stage has 2 layers -> 3 compiled pieces + 2 split ops.
            assert len(record["compiled_piece_names"]) == 3
            assert len(record["split_op_names"]) == 2
            assert sum("kimi_kda_forward_with_output" in t for t in record["split_op_targets"]) == exp_kda
            assert sum("mla_forward" in t for t in record["split_op_targets"]) == exp_mla


@pytest.mark.parametrize("num_actual_tokens", [3, 5, 10])
@pytest.mark.parametrize("o_proj_layout", ["no_custom_op", "default_custom_op", "token_sharded_custom_op"])
def test_sfa_nope_piecewise_short_prefill_sharded_and_unsharded_o_proj(
    monkeypatch, num_actual_tokens: int, o_proj_layout: str
) -> None:
    """NoPE SFA under PIECEWISE follows the O-projection's declared token layout.

    A projection whose custom op declares output_token_shard_size > 1 must get
    the full graph bucket and the TP-sharded destination. Projections without a
    custom op, or with a custom op that keeps the default layout, keep the plain
    output[:num_input_tokens] slice.
    """
    fused_o_proj = o_proj_layout == "token_sharded_custom_op"
    full_num_tokens = 16
    tp_size = 4
    hidden_dim = 8
    latent_dim = 8
    num_heads = 2
    v_head_dim = 2
    o_in_dim = num_heads * v_head_dim

    torch.manual_seed(77 + num_actual_tokens)
    hidden_states = torch.randn(full_num_tokens, hidden_dim, dtype=torch.float32)
    o_weight = torch.randn(o_in_dim, hidden_dim, dtype=torch.float32)

    class _TokenShardedRowParallelOp(CustomRowParallelOp):
        """Non-Kimi op: SFA must rely only on the declared token layout."""

        @property
        def output_token_shard_size(self) -> int:
            return tp_size

    class _FakeShardedOProj:
        def __init__(self, tp_rank: int) -> None:
            self.tp_rank = tp_rank
            self.custom_op = _TokenShardedRowParallelOp(self)
            self.seen_input_rows: list[int] = []

        def __call__(self, x: torch.Tensor):
            self.seen_input_rows.append(x.shape[0])
            projected = x @ o_weight
            sp_pad = (-projected.shape[0]) % tp_size
            if sp_pad:
                projected = torch.nn.functional.pad(projected, (0, 0, 0, sp_pad))
            chunk = projected.shape[0] // tp_size
            return (projected[self.tp_rank * chunk : (self.tp_rank + 1) * chunk], None)

    class _FakePlainOProj:
        def __init__(self, with_default_custom_op: bool) -> None:
            # CustomRowParallelOp keeps the default one-row-per-token layout.
            self.custom_op = CustomRowParallelOp(self) if with_default_custom_op else None
            self.seen_input_rows: list[int] = []

        def __call__(self, x: torch.Tensor):
            self.seen_input_rows.append(x.shape[0])
            return (x @ o_weight, None)

    ranks_to_check = range(tp_size) if fused_o_proj else (0,)
    for tp_rank in ranks_to_check:
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl._parallel_o_proj = None
        impl.enable_sparse_sfa_turboquant = False
        impl.enable_sparse_sfa_c8 = False
        impl.qk_rope_head_dim = 0
        impl.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
        impl.is_pcp_decode_sharded = False
        impl.pcp_enabled = False
        impl.q_lora_rank = latent_dim
        impl.kv_lora_rank = latent_dim
        impl.local_num_heads = num_heads
        impl.v_head_dim = v_head_dim
        impl.preprocess_type = PreprocessType.NATIVE
        impl.g_proj = None
        impl.layerwise_kv_cache_hook = None
        impl.has_indexer = False
        impl._is_mtp_layer = False
        impl.skip_topk = True
        impl.use_index_cache = False
        impl._decode_o_proj_out = False
        impl.layer_name = "model.layers.1.self_attn"
        impl.fused_qkv_a_proj = lambda h: (torch.cat([h, h], dim=-1),)
        impl.q_a_layernorm = lambda q: q
        impl.exec_kv = lambda kv, *args, **kwargs: (None, kv)  # type: ignore[method-assign]
        impl._start_o_proj_weight_gather = lambda: None  # type: ignore[method-assign]
        impl._q_proj_and_k_up_proj = (  # type: ignore[method-assign]
            lambda q_c: (q_c.unsqueeze(1).expand(-1, num_heads, -1), None)
        )
        impl._on_query_ready = lambda *args: None  # type: ignore[method-assign]
        impl._on_kv_cache_written = lambda *args: None  # type: ignore[method-assign]
        impl._get_indexcache_topk_indices = (  # type: ignore[method-assign]
            lambda num_tokens: torch.zeros((num_tokens, 1, 1), dtype=torch.int32)
        )
        impl._execute_sparse_flash_attention_process = (  # type: ignore[method-assign]
            lambda ql_nope, *args: ql_nope[..., :v_head_dim]
        )
        impl._v_up_proj = lambda attn_out: attn_out.reshape(attn_out.shape[0], o_in_dim)  # type: ignore[method-assign]

        o_proj: _FakeShardedOProj | _FakePlainOProj = (
            _FakeShardedOProj(tp_rank)
            if fused_o_proj
            else _FakePlainOProj(with_default_custom_op=o_proj_layout == "default_custom_op")
        )
        impl.o_proj = o_proj

        metadata = AscendSFAMetadata(
            num_input_tokens=full_num_tokens,
            cos=None,
            sin=None,
            seq_lens_cpu=torch.tensor([num_actual_tokens], dtype=torch.int32),
            cum_query_lens=torch.tensor([num_actual_tokens], dtype=torch.int32),
            num_actual_tokens=num_actual_tokens,
            num_prefills=1,
            max_query_len=num_actual_tokens,
            max_seq_len=num_actual_tokens,
            seq_lens=torch.tensor([num_actual_tokens], dtype=torch.int32),
            query_start_loc=torch.tensor([0, num_actual_tokens], dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            block_size=1,
            slot_mapping=torch.arange(full_num_tokens, dtype=torch.int64),
            positions=torch.arange(full_num_tokens, dtype=torch.int64),
        )
        kv_cache = (torch.zeros((full_num_tokens, 1, 1, latent_dim), dtype=torch.float32),)
        out_rows = full_num_tokens // tp_size if fused_o_proj else full_num_tokens
        # Pre-fill output with a sentinel (NaN for sharded, 123.0 for plain) to
        # verify fused O-projection overwrites every sharded slot cleanly while
        # unsharded O-projection preserves AscendSFAImpl's untouched tail contract.
        sentinel = float("nan") if fused_o_proj else 123.0
        output = torch.full((out_rows, hidden_dim), sentinel, dtype=torch.float32)

        with (
            patch.object(
                sfa_module,
                "get_forward_context",
                return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE, attn_metadata={}),
            ),
            patch.object(sfa_module, "wait_for_kv_layer_from_connector"),
            patch.object(sfa_module, "notify_kv_cache_written"),
            patch.object(sfa_module, "maybe_save_kv_layer_to_connector"),
            patch.object(sfa_module, "attention_transfer_window"),
        ):
            actual = impl.forward("model.layers.1.self_attn", hidden_states, kv_cache, metadata, output=output)

        assert actual is output

        # Expected full-sequence attention output: active rows projected, padded rows zero.
        expected_active_o_in = (
            hidden_states[:num_actual_tokens, :v_head_dim]
            .unsqueeze(1)
            .expand(-1, num_heads, -1)
            .reshape(num_actual_tokens, o_in_dim)
        )
        expected_full = torch.zeros((full_num_tokens, hidden_dim), dtype=torch.float32)
        expected_full[:num_actual_tokens] = expected_active_o_in @ o_weight

        if fused_o_proj:
            # Must pad trimmed attn_output back to full_num_tokens=16 before reduce-scatter!
            assert torch.isfinite(actual).all()
            assert o_proj.seen_input_rows == [full_num_tokens]
            chunk = full_num_tokens // tp_size
            expected_shard = expected_full[tp_rank * chunk : (tp_rank + 1) * chunk]
            torch.testing.assert_close(actual, expected_shard, rtol=1e-5, atol=1e-5)
        else:
            assert o_proj.seen_input_rows == [num_actual_tokens]
            torch.testing.assert_close(
                actual[:num_actual_tokens], expected_full[:num_actual_tokens], rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(
                actual[num_actual_tokens:], torch.full_like(actual[num_actual_tokens:], sentinel)
            )


@pytest.mark.parametrize("is_vllm_0_34_0", [True, False])
@pytest.mark.parametrize("aux_layers", [[], [0, 1]])
def test_kimi_model_maybe_add_hidden_state_fullgraph_skips_dynamo_disable(
    monkeypatch, is_vllm_0_34_0: bool, aux_layers: list[int]
) -> None:
    """Cached _is_vllm_0_34_0 avoids tracing @torch._dynamo.disable vllm_version_is in fullgraph=True."""
    torch._dynamo.reset()

    @torch._dynamo.disable
    def forbidden_version_check(_target: str) -> bool:
        raise AssertionError("vllm_version_is must not be invoked inside compiled forward()")

    monkeypatch.setattr(kimi_k3, "vllm_version_is", forbidden_version_check)

    model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(attn_res_block_size=2)
    model.aux_hidden_state_layers = tuple(aux_layers)
    model._is_vllm_0_34_0 = is_vllm_0_34_0

    def step(x: torch.Tensor) -> torch.Tensor:
        aux: list[torch.Tensor] = []
        aux = model._maybe_add_hidden_state(aux, 0, x, None)
        return aux[0] + 1.0 if aux else x * 2.0

    with torch.inference_mode():
        compiled = torch.compile(step, backend="eager", fullgraph=True, dynamic=True)
        x = torch.arange(16, dtype=torch.float32).view(4, 4)
        out = compiled(x)
        expected = x + 1.0 if 0 in aux_layers else x * 2.0
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "parallel_mode",
    [
        SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
        SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
    ],
)
def test_ascend_moe_runner_sp_overlap_piecewise_split_graph_has_no_stream_nodes(
    monkeypatch, parallel_mode: SharedExpertParallelMode
) -> None:
    """SP shared-expert overlap transforms compile as opaque ops and split cleanly across layers.

    Regression for real NPU piecewise capture failure:
    `split_module` -> `record_cross_partition_use` -> `free_symbols(<Stream>)`
    when `prepare_input_async` / `wait_for_output` emitted Stream FX nodes across
    multiple layers separated by `vllm::kimi_kda_forward_with_output`.
    """
    torch._dynamo.reset()
    tp_size = 4
    hidden_dim = 8
    latent_dim = 4
    no_compile_layers: dict[str, object] = {}
    forward_ctx = _StubForwardContext(no_compile_layers)
    events_log: list[str] = []

    class _FakeNPUEvent(torch.Event):
        def __new__(cls, *args, **kwargs):
            return super().__new__(cls, device="cpu")

    class _FakeNPUStream(torch.Stream):
        def __new__(cls, *args, **kwargs):
            return super().__new__(cls, device="cpu")

        def record_event(self, event=None):
            return _FakeNPUEvent()

        def wait_event(self, event):
            events_log.append("wait_event")

        def wait_stream(self, other):
            events_log.append("wait_stream")

    main_stream = _FakeNPUStream()
    aux_stream = _FakeNPUStream()
    monkeypatch.setattr(fused_moe_module.torch.npu, "current_stream", lambda: main_stream, raising=False)

    def _build_runner(layer_idx: int) -> AscendMoERunner:
        layer_name = f"model.layers.{layer_idx}.mlp.experts"
        runner = AscendMoERunner.__new__(AscendMoERunner)
        nn.Module.__init__(runner)
        runner.layer_name = layer_name
        runner.routed_scaling_factor = 1.0
        runner._plain_tail_add = True
        runner._shared_experts = object()
        runner.gate = None
        runner.router = SimpleNamespace()
        runner.routed_experts = SimpleNamespace(
            quant_method=SimpleNamespace(has_unpadded_output=False, skip_forward_padding=True)
        )
        tp_group = SimpleNamespace(world_size=tp_size)
        fg_group = (
            SimpleNamespace(world_size=tp_size)
            if parallel_mode is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL
            else None
        )
        runner.moe_config = SimpleNamespace(
            hidden_dim=latent_dim,
            hidden_dim_unpadded=latent_dim,
            is_sequence_parallel=True,
            tp_size=1,
            ep_size=tp_size,
            tp_group=tp_group,
        )

        torch.manual_seed(300 + layer_idx)
        w_down = torch.randn(hidden_dim, latent_dim, dtype=torch.float32) * 0.2
        w_up = torch.randn(latent_dim, hidden_dim, dtype=torch.float32) * 0.2

        class _DownProj(nn.Module):
            output_size = latent_dim

            def forward(self, x: torch.Tensor):
                events_log.append(f"L{layer_idx}:down")
                return x @ w_down, None

        class _UpProj(nn.Module):
            output_size = hidden_dim

            def forward(self, x: torch.Tensor):
                return x @ w_up, None

        class _OutTransform(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.up_proj = _UpProj()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                events_log.append(f"L{layer_idx}:up")
                return self.up_proj(x)[0]

        def _prepare_async(x: torch.Tensor) -> PreparedSharedExpertInput:
            events_log.append(f"L{layer_idx}:prepare_async")
            # Simulate TP all_gather along dim 0.
            gathered = x.repeat(tp_size, 1)
            return PreparedSharedExpertInput(
                hidden_states=gathered,
                is_gathered=True,
                ready_event=main_stream.record_event(),
            )

        def _wait_output() -> None:
            events_log.append(f"L{layer_idx}:wait_output")
            main_stream.wait_stream(aux_stream)

        runner.routed_input_transform = _DownProj()
        runner.routed_output_transform = _OutTransform()
        runner.ascend_shared_experts = SimpleNamespace(
            multistream_overlap=True,
            finegrained_tp_group=fg_group,
            parallel_mode=lambda: parallel_mode,
            prepare_input_async=_prepare_async,
            wait_for_output=_wait_output,
            megamoe_shared_weights_ready=False,
            _megamoe_shared_fusion_disabled=True,
        )
        runner._forward_entry = torch.ops.vllm.ascend_moe_forward_shared_sp
        runner._encode_layer_name = lambda ln=layer_name: ln  # type: ignore[method-assign]

        def _fake_forward_impl(
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            shared_experts_input: torch.Tensor | None,
            input_ids: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del router_logits, input_ids
            assert shared_experts_input is not None
            assert shared_experts_input.shape == (hidden_states.shape[0] * tp_size, hidden_dim)
            events_log.append(f"L{layer_idx}:moe_impl")
            shared_local = shared_experts_input[: hidden_states.shape[0]] * 0.5
            routed_local = hidden_states * 1.25
            return shared_local, routed_local

        runner._forward_impl = _fake_forward_impl  # type: ignore[method-assign]
        no_compile_layers[layer_name] = runner
        return runner

    class _TwoLayerKdaAndMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kdas = nn.ModuleList()
            self.moes = nn.ModuleList()
            for idx in range(2):
                kda_prefix = f"model.layers.{idx}.self_attn"
                kda = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
                nn.Module.__init__(kda)
                kda.prefix = kda_prefix
                kda.hidden_size = hidden_dim
                kda._needs_output_buffer = True
                kda._use_compiled_custom_op = True
                kda.output_token_shard_size = 1

                def _make_kda_stub(scale: float):
                    def _stub(
                        hidden_states: torch.Tensor,
                        positions: torch.Tensor | None = None,
                        output_buffer: torch.Tensor | None = None,
                    ) -> None:
                        del positions
                        assert output_buffer is not None
                        output_buffer.copy_(hidden_states * scale)

                    return _stub

                kda._forward_kda = _make_kda_stub(0.5 + idx)  # type: ignore[method-assign]
                no_compile_layers[kda_prefix] = kda
                self.kdas.append(kda)
                self.moes.append(_build_runner(idx))

        def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            h = hidden_states
            for kda, moe in zip(self.kdas, self.moes):
                h = kda(h, positions)
                h = moe(h, h)
            return h

    net = _TwoLayerKdaAndMoE()
    captured_targets: list[str] = []
    captured_example_types: list[type] = []
    split_record: dict[str, Any] = {}

    def _inspect_and_split_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        for node in gm.graph.nodes:
            if node.op == "call_function":
                captured_targets.append(str(node.target))
            ex = node.meta.get("example_value")
            if ex is not None:
                captured_example_types.append(type(ex))
        return _make_piecewise_split_backend(["vllm::kimi_kda_forward_with_output"], split_record)(gm, example_inputs)

    import vllm.forward_context as vllm_forward_context
    import vllm.model_executor.layers.fused_moe.runner.moe_runner as upstream_moe_runner

    forward_ctx.additional_kwargs = {"moe_comm_type": fused_moe_module.MoECommType.MC2}
    with ExitStack() as stack:
        stack.enter_context(_cpu_custom_ops_scope(register_moe_sp=True))
        monkeypatch.setattr(vllm_forward_context, "_forward_context", forward_ctx)
        monkeypatch.setattr(kimi_kda, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(fused_moe_module, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(upstream_moe_runner, "get_forward_context", lambda: forward_ctx)

        with torch.inference_mode():
            compiled = torch.compile(net, backend=_inspect_and_split_backend, fullgraph=True)
            for idx, num_tokens in enumerate((4, 8, 12)):
                torch.manual_seed(900 + idx)
                h = torch.randn(num_tokens, hidden_dim, dtype=torch.float32)
                pos = torch.arange(num_tokens)
                if idx == 0:
                    torch._dynamo.mark_dynamic(h, 0)
                    torch._dynamo.mark_dynamic(pos, 0)

                events_log.clear()
                eager_out = net(h, pos)
                eager_events = list(events_log)

                events_log.clear()
                compiled_out = compiled(h, pos)
                compiled_events = list(events_log)

                torch.testing.assert_close(compiled_out, eager_out, rtol=1e-5, atol=1e-5)
                assert compiled_events == eager_events
                assert compiled_events == [
                    "L0:prepare_async",
                    "L0:down",
                    "wait_event",
                    "L0:moe_impl",
                    "L0:up",
                    "L0:wait_output",
                    "wait_stream",
                    "L1:prepare_async",
                    "L1:down",
                    "wait_event",
                    "L1:moe_impl",
                    "L1:up",
                    "L1:wait_output",
                    "wait_stream",
                ]

    assert split_record["compile_count"] == 1
    assert len(split_record["split_op_names"]) == 2
    assert len(split_record["compiled_piece_names"]) == 3
    assert not any(issubclass(t, torch.Stream) for t in captured_example_types)
    assert sum("ascend_moe_routed_input_transform_sp" in t for t in captured_targets) == 2
    assert sum("ascend_moe_routed_output_transform_sp" in t for t in captured_targets) == 2


def test_kimi_attn_res_compiled_wrappers_avoid_output_alias_annotations() -> None:
    """Verify AOTAutograd rejects raw _C_ascend::attn_res_fwd output aliases while vllm wrappers pass."""
    torch._dynamo.reset()
    with _cpu_custom_ops_scope(register_attn_res=True):
        # 1. Confirm all 5 compiled wrappers expose zero output alias annotations,
        #    read-only wrappers have zero mutated inputs, and write wrappers mutate only block_residual.
        ro_ops = (
            "ascend_kimi_attn_res_fwd",
            "ascend_kimi_attn_res_fwd_add",
            "ascend_kimi_attn_res_fwd_materialized",
        )
        write_ops = (
            "ascend_kimi_attn_res_fwd_write",
            "ascend_kimi_attn_res_fwd_add_write",
        )
        for op_name in (*ro_ops, *write_ops):
            schema = getattr(torch.ops.vllm, op_name).default._schema
            for ret in schema.returns:
                assert ret.alias_info is None, f"{op_name} return must not have alias annotations: {schema}"
            mutated = [arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write]
            if op_name in ro_ops:
                assert mutated == [], f"{op_name} must be read-only, got mutated args {mutated}"
            else:
                assert mutated == ["block_residual"], f"{op_name} must mutate only block_residual, got {mutated}"

        # 2. Prove raw _C_ascend::attn_res_fwd (with real C++ output alias schema) fails compile_fx,
        #    confirming the test harness catches the exact NPU AOTAutograd failure.
        prefix = torch.randn(4, 8, dtype=torch.float32)
        addend = torch.randn(4, 8, dtype=torch.float32)
        bank = torch.zeros(4, 2, 8, dtype=torch.float32)
        proj = torch.randn(1, 8, dtype=torch.float32) * 0.1
        norm = torch.ones(8, dtype=torch.float32)
        out_norm = torch.ones(8, dtype=torch.float32)

        # Write wrappers must reject negative block_write_idx eagerly.
        with pytest.raises(ValueError, match="block_write_idx >= 0"):
            torch.ops.vllm.ascend_kimi_attn_res_fwd_write(
                prefix, bank.clone(), proj, norm, 1e-5, 0, out_norm, 1e-5, -1, True, False
            )
        with pytest.raises(ValueError, match="block_write_idx >= 0"):
            torch.ops.vllm.ascend_kimi_attn_res_fwd_add_write(
                prefix, addend, bank.clone(), proj, norm, 1e-5, 0, out_norm, 1e-5, -1, True, False
            )

        def raw_fn(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out, _, _ = torch.ops._C_ascend.attn_res_fwd(p, None, b, proj, norm, 1e-5, 0, out_norm, 1e-5, 0)
            return out

        def raw_compile_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
            fake_args = get_fake_args_from_graph(gm)
            with torch._guards.tracing(None):
                return compile_fx(graph=gm, example_inputs=fake_args, inner_compile=lambda g, _i: g, decompositions={})

        with pytest.raises(RuntimeError, match="output has alias annotations"):
            torch.compile(raw_fn, backend=raw_compile_backend, fullgraph=True)(prefix, bank.clone())

        # 3. Verify all 5 compiled wrappers pass compile_fx and match eager _C_ascend::attn_res_fwd bit-for-bit.
        def wrapped_fn(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
            o_w = torch.ops.vllm.ascend_kimi_attn_res_fwd_write(
                p, b, proj, norm, 1e-5, 0, out_norm, 1e-5, 0, True, False
            )
            o_ro = torch.ops.vllm.ascend_kimi_attn_res_fwd(p, b, proj, norm, 1e-5, 1, None, 1e-5, True, False)
            o_add_ro, raw_ro = torch.ops.vllm.ascend_kimi_attn_res_fwd_add(
                p, a, b, proj, norm, 1e-5, 1, out_norm, 1e-5, True, False
            )
            o_add_w, raw_w = torch.ops.vllm.ascend_kimi_attn_res_fwd_add_write(
                p, a, b, proj, norm, 1e-5, 1, out_norm, 1e-5, 1, True, False
            )
            mat = torch.ops.vllm.ascend_kimi_attn_res_fwd_materialized(raw_w, b, proj, norm, 1e-5, 2)
            return o_w, o_ro, o_add_ro, raw_ro, o_add_w, raw_w, mat

        with torch.inference_mode():
            b_eager = bank.clone()
            e_ow, _, _ = torch.ops._C_ascend.attn_res_fwd(prefix, None, b_eager, proj, norm, 1e-5, 0, out_norm, 1e-5, 0)
            e_oro, _, _ = torch.ops._C_ascend.attn_res_fwd(prefix, None, b_eager, proj, norm, 1e-5, 1, None, 1e-5, -1)
            e_oadd_ro, e_raw_ro, _ = torch.ops._C_ascend.attn_res_fwd(
                prefix, addend, b_eager, proj, norm, 1e-5, 1, out_norm, 1e-5, -1
            )
            e_oadd_w, e_raw_w, _ = torch.ops._C_ascend.attn_res_fwd(
                prefix, addend, b_eager, proj, norm, 1e-5, 1, out_norm, 1e-5, 1
            )
            e_mat = torch.ops._C_ascend.attn_res_fwd(
                e_raw_w, None, b_eager, proj, norm, 1e-5, 2, return_materialized=True
            )[2]

            b_comp = bank.clone()
            c_ow, c_oro, c_oadd_ro, c_raw_ro, c_oadd_w, c_raw_w, c_mat = torch.compile(
                wrapped_fn, backend=raw_compile_backend, fullgraph=True
            )(prefix, addend, b_comp)
            torch.testing.assert_close(c_ow, e_ow, rtol=0, atol=0)
            torch.testing.assert_close(c_oro, e_oro, rtol=0, atol=0)
            torch.testing.assert_close(c_oadd_ro, e_oadd_ro, rtol=0, atol=0)
            torch.testing.assert_close(c_raw_ro, e_raw_ro, rtol=0, atol=0)
            torch.testing.assert_close(c_oadd_w, e_oadd_w, rtol=0, atol=0)
            torch.testing.assert_close(c_raw_w, e_raw_w, rtol=0, atol=0)
            torch.testing.assert_close(c_mat, e_mat, rtol=0, atol=0)
            torch.testing.assert_close(b_comp, b_eager, rtol=0, atol=0)


def test_kimi_attn_res_readonly_calls_zero_auto_functionalized_and_zero_bank_clone(monkeypatch) -> None:
    """R1 regression: read-only attn_res calls emit zero auto_functionalized_v2 and never clone block_residual."""
    torch._dynamo.reset()
    hidden_size = 8
    num_layers = 4
    attn_res_block_size = 2
    no_compile_layers: dict[str, object] = {}
    state_box: dict[str, int | None] = {"num_actual_tokens": None}

    # Middle/last PP stage (layers 1..3 of 4, block_size=2):
    # - layer 1 (non-write): pre-attn RO, pre-MLP RO
    # - layer 2 (write, block_write_idx=1): pre-attn WRITE, pre-MLP RO
    # - layer 3 (non-write): pre-attn RO, pre-MLP RO
    # - final output_attn_res: RO
    # Total = 1 write call + 6 read-only calls; caller supplies block_residual via IntermediateTensors
    # so we can assert exact block_residual.data_ptr() on every read-only call at runtime.
    model = _build_kimi_stage_for_compile_test(
        num_layers=num_layers,
        start_layer=1,
        end_layer=4,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=False,
        fuse_o_proj_mm_reduce_scatter=False,
        tp_size=1,
        aux_layers=[],
        is_first_rank=False,
        is_last_rank=True,
        no_compile_layers=no_compile_layers,
        state_box=state_box,
    )
    pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)
    forward_ctx = _StubForwardContext(no_compile_layers)
    split_record: dict[str, Any] = {}
    splitting_ops = ["vllm::kimi_kda_forward_with_output", "vllm::mla_forward"]
    backend = _make_piecewise_split_backend(splitting_ops, split_record)

    observed_calls: list[tuple[int, int]] = []
    orig_cpu_impl = _attn_res_fwd_cpu

    def _recording_attn_res_cpu(*args, **kwargs):
        block_residual = args[2]
        block_write_idx = args[9] if len(args) > 9 else kwargs.get("block_write_idx", -1)
        observed_calls.append((int(block_write_idx), int(block_residual.data_ptr())))
        return orig_cpu_impl(*args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(
            _cpu_custom_ops_scope(register_attn_res=True, register_mla=True, attn_res_impl=_recording_attn_res_cpu)
        )

        monkeypatch.setattr(kimi_k3, "get_pp_group", lambda: pp_group)
        monkeypatch.setattr(kimi_kda, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(mla_ops, "get_forward_context", lambda: forward_ctx)

        with torch.inference_mode():
            compiled = torch.compile(model, backend=backend, fullgraph=True)
            torch.manual_seed(777)
            num_tokens = 8
            pos = torch.arange(num_tokens, dtype=torch.long)
            h_in = torch.randn(num_tokens, hidden_size, dtype=torch.float32)
            bank_in = torch.randn(num_tokens, 2, hidden_size, dtype=torch.float32)

            eager_bank = bank_in.clone()
            observed_calls.clear()
            eager_out = model(
                input_ids=None,
                positions=pos,
                intermediate_tensors=IntermediateTensors({"hidden_states": h_in.clone(), "residual": eager_bank}),
            )

            comp_bank = bank_in.clone()
            observed_calls.clear()
            comp_out = compiled(
                input_ids=None,
                positions=pos,
                intermediate_tensors=IntermediateTensors({"hidden_states": h_in.clone(), "residual": comp_bank}),
            )

            torch.testing.assert_close(comp_out, eager_out, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(comp_bank, eager_bank, rtol=1e-5, atol=1e-5)

    # 1. Inspect every lowered FX subgraph from compile_fx:
    #    - Total auto_functionalized_v2 nodes across all pieces must equal write-layer count (1).
    #    - Every read-only subgraph (subgraphs without a write op) must have 0 auto_functionalized_v2 nodes.
    compiled_piece_graphs: dict[str, torch.fx.GraphModule] = split_record["compiled_piece_graphs"]
    assert len(compiled_piece_graphs) == 4
    total_auto_func = 0
    readonly_subgraphs_checked = 0
    for submod_name, piece_gm in compiled_piece_graphs.items():
        auto_func_nodes = [
            n for n in piece_gm.graph.nodes if n.op == "call_function" and "auto_functionalized" in str(n.target)
        ]
        has_write_op = any("_write" in str(arg) for n in auto_func_nodes for arg in n.args) or any(
            n.op == "call_function" and "ascend_kimi_attn_res_fwd" in str(n.target) and "_write" in str(n.target)
            for n in piece_gm.graph.nodes
        )
        total_auto_func += len(auto_func_nodes)
        if not has_write_op:
            readonly_subgraphs_checked += 1
            assert len(auto_func_nodes) == 0, (
                f"Read-only subgraph {submod_name} unexpectedly emitted auto_functionalized nodes: {auto_func_nodes}"
            )
    expected_write_layers = sum(1 for layer in model.layers[1:4] if layer.is_block_write_layer)
    assert expected_write_layers == 1
    assert total_auto_func == expected_write_layers
    assert readonly_subgraphs_checked == len(compiled_piece_graphs) - expected_write_layers

    # 2. Verify runtime pointers: all 6 read-only calls received the single stage-entry block_residual directly
    #    (zero per-call bank clones before or after the single write layer).
    ro_calls = [(widx, ptr) for widx, ptr in observed_calls if widx == -1]
    write_calls = [(widx, ptr) for widx, ptr in observed_calls if widx >= 0]
    assert len(write_calls) == 1
    assert len(ro_calls) == 6
    assert len({ptr for _, ptr in ro_calls}) == 1, (
        f"Read-only attn_res calls unexpectedly cloned block_residual across calls: seen={ro_calls}"
    )

    # 3. Direct caller-bank compile_fx probes:
    #    (a) Mixed write + 2 read-only calls: emits exactly 1 auto_functionalized_v2 node and both
    #        read-only calls share the single functionalized output buffer (0 extra clones).
    #    (b) Pure read-only subgraph (2 read-only calls, matching ~94% of Kimi K3 calls):
    #        emits 0 auto_functionalized_v2 nodes and passes the caller's exact `bank.data_ptr()` unchanged.
    torch._dynamo.reset()
    direct_observed: list[tuple[int, int]] = []
    direct_gms: list[torch.fx.GraphModule] = []

    def _direct_recording_cpu(*args, **kwargs):
        block_residual = args[2]
        block_write_idx = args[9] if len(args) > 9 else kwargs.get("block_write_idx", -1)
        direct_observed.append((int(block_write_idx), int(block_residual.data_ptr())))
        return orig_cpu_impl(*args, **kwargs)

    def _capture_direct_gm(g: torch.fx.GraphModule, _i: Any) -> torch.fx.GraphModule:
        direct_gms.append(g)
        return g

    def _direct_compile_fx_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        fake_args = get_fake_args_from_graph(gm)
        with torch._guards.tracing(None):
            return compile_fx(
                graph=gm,
                example_inputs=fake_args,
                inner_compile=_capture_direct_gm,
                decompositions={},
            )

    proj = torch.randn(1, hidden_size, dtype=torch.float32)
    norm = torch.ones(hidden_size, dtype=torch.float32)
    prefix = torch.randn(8, hidden_size, dtype=torch.float32)
    direct_bank = torch.randn(8, 2, hidden_size, dtype=torch.float32)
    direct_orig_ptr = direct_bank.data_ptr()

    def _direct_mixed_fn(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h = torch.ops.vllm.ascend_kimi_attn_res_fwd_write(p, b, proj, norm, 1e-5, 0, None, 1e-5, 0, True, False)
        h = torch.ops.vllm.ascend_kimi_attn_res_fwd(h, b, proj, norm, 1e-5, 1, None, 1e-5, True, False)
        return torch.ops.vllm.ascend_kimi_attn_res_fwd(h, b, proj, norm, 1e-5, 1, None, 1e-5, True, False)

    def _direct_ro_only_fn(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h = torch.ops.vllm.ascend_kimi_attn_res_fwd(p, b, proj, norm, 1e-5, 1, None, 1e-5, True, False)
        h, _ = torch.ops.vllm.ascend_kimi_attn_res_fwd_add(h, p, b, proj, norm, 1e-5, 1, None, 1e-5, True, False)
        return h

    with (
        _cpu_custom_ops_scope(register_attn_res=True, attn_res_impl=_direct_recording_cpu),
        torch.inference_mode(),
    ):
        _ = torch.compile(_direct_mixed_fn, backend=_direct_compile_fx_backend, fullgraph=True)(prefix, direct_bank)
        assert len(direct_gms) == 1
        mixed_auto_func = [
            n for n in direct_gms[0].graph.nodes if n.op == "call_function" and "auto_functionalized" in str(n.target)
        ]
        assert len(mixed_auto_func) == 1
        mixed_ro = [(widx, ptr) for widx, ptr in direct_observed if widx == -1]
        assert len(mixed_ro) == 2
        assert len({ptr for _, ptr in mixed_ro}) == 1

        direct_observed.clear()
        direct_gms.clear()
        _ = torch.compile(_direct_ro_only_fn, backend=_direct_compile_fx_backend, fullgraph=True)(prefix, direct_bank)
        assert len(direct_gms) == 1
        ro_only_auto_func = [
            n for n in direct_gms[0].graph.nodes if n.op == "call_function" and "auto_functionalized" in str(n.target)
        ]
        assert len(ro_only_auto_func) == 0
        ro_only_calls = [(widx, ptr) for widx, ptr in direct_observed if widx == -1]
        assert len(ro_only_calls) == 2
        assert all(ptr == direct_orig_ptr for _, ptr in ro_only_calls), (
            f"Read-only subgraph cloned caller bank: orig={hex(direct_orig_ptr)}, seen={ro_only_calls}"
        )


def test_kimi_kda_forward_local_tp_capacity_and_shard_guard(monkeypatch) -> None:
    """R2 regression: _forward_local_tp handles capacity==0, capacity>T slicing, and rejects shard_size!=1."""
    kda = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    nn.Module.__init__(kda)
    kda.num_heads = 2
    kda.local_num_heads = 2
    kda.head_dim = 4
    kda.hidden_size = 8
    kda.output_token_shard_size = 1

    o_proj_calls: list[int] = []

    def _fake_o_proj(x: torch.Tensor) -> tuple[torch.Tensor, None]:
        o_proj_calls.append(x.shape[0])
        return x * 2.0 + 1.0, None

    kda.o_proj = _fake_o_proj  # type: ignore[assignment]
    kda.f_a_proj = lambda x: (x, None)  # type: ignore[assignment]
    kda.f_b_proj = lambda x: (x, None)  # type: ignore[assignment]
    kda.b_proj = lambda x: (torch.ones(x.shape[0], 2, dtype=x.dtype), None)  # type: ignore[assignment]
    kda.g_proj = lambda x: (torch.ones(x.shape[0], 8, dtype=x.dtype), None)  # type: ignore[assignment]
    kda._quantize_fused_qkv = lambda x: x  # type: ignore[method-assign,assignment]
    kda._matmul_fused_qkv = lambda x: x  # type: ignore[method-assign,assignment]
    kda.o_norm = SimpleNamespace(forward_oot=lambda norm_in, gate, out: out.copy_(norm_in))

    def _fake_core(qkv, forget, beta, core_out, launch_gate=None):
        del qkv, forget, beta, launch_gate
        vals = torch.arange(core_out.numel(), dtype=core_out.dtype).reshape_as(core_out)
        core_out.copy_(vals)
        return None

    kda._forward_core = _fake_core  # type: ignore[method-assign,assignment]
    kda.gate_layout = SimpleNamespace(group=None)

    monkeypatch.setattr(kimi_kda, "_kda_bfg_stream", lambda: SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: SimpleNamespace()), raising=False)

    # 1. capacity == 0 -> returns empty (0, H) without invoking o_proj.
    kda.qkv_layout = SimpleNamespace(group=None, prepare_input=lambda h: (h, 0))
    empty_in = torch.zeros(0, 8, dtype=torch.float32)
    empty_out = kda._forward_local_tp(empty_in)
    assert empty_out.shape == (0, 8)
    assert empty_out.dtype == empty_in.dtype
    assert o_proj_calls == []

    # 2. capacity > hidden.shape[0] (DP padded batch: T=3, capacity=8) -> slices projected[:3].
    def _pad_prepare(h: torch.Tensor):
        padded = torch.zeros(8, h.shape[1], dtype=h.dtype)
        padded[: h.shape[0]] = h
        return padded, 8

    kda.qkv_layout = SimpleNamespace(group=None, prepare_input=_pad_prepare)
    hidden = torch.randn(3, 8, dtype=torch.float32)
    out = kda._forward_local_tp(hidden)
    assert o_proj_calls == [8]
    assert out.shape == (3, 8)
    expected_full = torch.arange(64, dtype=torch.float32).reshape(8, 8) * 2.0 + 1.0
    torch.testing.assert_close(out, expected_full[:3], rtol=0, atol=0)

    # 3. output_token_shard_size != 1 -> fails fast with ValueError (both capacity==0 and capacity>0).
    for shard_size in (2, 4):
        kda.output_token_shard_size = shard_size
        kda.qkv_layout = SimpleNamespace(group=None, prepare_input=lambda h: (h, 0))
        with pytest.raises(ValueError, match="output_token_shard_size > 1"):
            kda._forward_local_tp(empty_in)
        kda.qkv_layout = SimpleNamespace(group=None, prepare_input=_pad_prepare)
        with pytest.raises(ValueError, match="output_token_shard_size > 1"):
            kda._forward_local_tp(hidden)


def test_ascend_moe_sp_transform_decouples_ready_event_alias_views_and_linear_out_dim(monkeypatch) -> None:
    """N1 & N2 regressions: decoupled is_gathered/ready_event, view alias cloning, nn.Linear out_features fallback."""
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.layer_name = "model.layers.0.mlp.experts"
    runner.routed_input_transform = nn.Linear(8, 4, bias=False)
    runner.routed_output_transform = nn.Linear(4, 8, bias=False)
    runner.moe_config = None
    runner.ascend_shared_experts = None

    # N2: plain nn.Linear out_features fallback on both input and output transform dim helpers.
    assert runner._routed_input_transform_out_dim() == 4
    assert runner._routed_output_transform_out_dim() == 8

    # N1: is_gathered=True with ready_event=None must still deliver prepared_input.hidden_states;
    #     is_gathered=False with ready_event!=None must wait on event without overwriting shared_input.
    waited_events: list[object] = []
    fake_stream = SimpleNamespace(wait_event=lambda ev: waited_events.append(ev))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: fake_stream), raising=False)

    x = torch.randn(4, 8, dtype=torch.float32)
    gathered_x = torch.randn(16, 8, dtype=torch.float32)
    runner.ascend_shared_experts = SimpleNamespace(
        prepare_input_async=lambda h: PreparedSharedExpertInput(
            hidden_states=gathered_x, is_gathered=True, ready_event=None
        ),
        wait_for_output=lambda: None,
    )
    routed, shared = runner._apply_routed_input_transform_sp_impl(x)
    assert waited_events == []
    assert shared is gathered_x
    assert routed.shape == (4, 4)

    sentinel_ev = object()
    runner.ascend_shared_experts = SimpleNamespace(
        prepare_input_async=lambda h: PreparedSharedExpertInput(
            hidden_states=gathered_x, is_gathered=False, ready_event=sentinel_ev
        ),
        wait_for_output=lambda: None,
    )
    routed2, shared2 = runner._apply_routed_input_transform_sp_impl(x)
    assert waited_events == [sentinel_ev]
    assert shared2 is x
    assert routed2.shape == (4, 4)

    # N2: custom ops must clone view aliases on routed_input, shared_input, and output.
    view_runner = SimpleNamespace(
        _apply_routed_input_transform_sp_impl=lambda h: (h[:, :4], h.view(4, 8)),
        _apply_routed_output_transform_sp_impl=lambda h: h.view(4, 8),
    )
    forward_ctx = _StubForwardContext({"layer0": view_runner})
    monkeypatch.setattr(fused_moe_module, "get_forward_context", lambda: forward_ctx)
    r_out, s_out = fused_moe_module._ascend_moe_routed_input_transform_sp(x, "layer0", 4, 1)
    assert r_out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    assert s_out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    assert s_out.untyped_storage().data_ptr() != r_out.untyped_storage().data_ptr()
    o_out = fused_moe_module._ascend_moe_routed_output_transform_sp(x, "layer0", 8)
    assert o_out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()


def test_upstream_sp_modulo_shape_baking_truncates_while_ascend_sp_preserves(monkeypatch) -> None:
    """N4 regression: upstream SP bakes sp_pad==0 at T=16 and truncates T=7, while ascend_sp preserves all."""
    import vllm.models.common.ops.sequence_parallel as upstream_sp

    torch._dynamo.reset()
    tp_size = 4
    hidden_size = 6
    rank_box = {"tp_rank": 0}
    fake_tp_group_obj = SimpleNamespace(device_communicator=None)

    def fake_all_gather(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        return x.repeat(tp_size, *([1] * (x.ndim - 1)))

    class _UpstreamSPModule(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            sharded = upstream_sp.sp_shard(x)
            return upstream_sp.sp_all_gather(sharded)[: x.shape[0]]

    class _AscendSPModule(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            sharded = kimi_k3.sp_shard(x)
            return kimi_k3.sp_all_gather(sharded)[: x.shape[0]]

    with ExitStack() as stack:
        stack.enter_context(_cpu_custom_ops_scope(register_sp=True))
        monkeypatch.setattr(upstream_sp, "get_tp_group", lambda: fake_tp_group_obj)
        monkeypatch.setattr(upstream_sp, "_custom_collective", lambda name, x: None)
        monkeypatch.setattr(upstream_sp, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(upstream_sp, "get_tensor_model_parallel_rank", lambda: rank_box["tp_rank"])
        monkeypatch.setattr(upstream_sp, "tensor_model_parallel_all_gather", fake_all_gather)
        monkeypatch.setattr(sp_ops, "get_tp_group", lambda: fake_tp_group_obj)
        monkeypatch.setattr(sp_ops, "_custom_collective", lambda name, x: None)
        monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_rank", lambda: rank_box["tp_rank"])
        monkeypatch.setattr(sp_ops, "tensor_model_parallel_all_gather", fake_all_gather)
        monkeypatch.setattr(kimi_k3, "tensor_model_parallel_all_gather", fake_all_gather, raising=False)

        x_aligned = torch.randn(16, hidden_size, dtype=torch.float32)
        x_unaligned = torch.randn(7, hidden_size, dtype=torch.float32)

        # 1. Upstream SP compiled once at TP-aligned T=16 bakes the no-pad branch (sp_pad==0):
        #    replaying the captured FX graph on T=7 computes chunk = 7 // 4 = 1 per rank (only 4 rows survive),
        #    and calling through Dynamo forces a recompilation due to the baked T % 4 == 0 guard.
        upstream_gms: list[torch.fx.GraphModule] = []

        def _capture_upstream(gm: torch.fx.GraphModule, example_inputs: list[object]):
            upstream_gms.append(gm)
            return gm

        def _replay_gm(gm: torch.fx.GraphModule, x: torch.Tensor) -> torch.Tensor:
            placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
            res = gm(x.shape[0], x) if len(placeholders) == 2 else gm(x)
            return res[0] if isinstance(res, tuple) else res

        rank_box["tp_rank"] = 0
        up_compiled = torch.compile(_UpstreamSPModule(), backend=_capture_upstream, fullgraph=True)
        torch._dynamo.mark_dynamic(x_aligned, 0)
        up_aligned = up_compiled(x_aligned)
        assert up_aligned.shape == (16, hidden_size)
        assert len(upstream_gms) == 1
        # Direct replay of the T=16 captured FX graph (matching vLLM cached graph replay) truncates T=7 -> 4 rows.
        up_replayed_unaligned = _replay_gm(upstream_gms[0], x_unaligned)
        assert up_replayed_unaligned.shape == (4, hidden_size)
        assert up_replayed_unaligned.shape[0] < x_unaligned.shape[0]
        # Invoking via Dynamo also proves the baked modulo guard forces recompilation.
        _ = up_compiled(x_unaligned)
        assert len(upstream_gms) > 1

        # 2. Ascend custom-op SP (used by kimi_k3.py) compiles ONCE at T=16 with zero modulo specialization:
        #    both Dynamo dispatch and direct FX graph replay preserve all T=5, 7, 13 tokens across all TP ranks.
        ascend_gms: list[torch.fx.GraphModule] = []

        def _capture_ascend(gm: torch.fx.GraphModule, example_inputs: list[object]):
            ascend_gms.append(gm)
            return gm

        ascend_mod = _AscendSPModule()
        ascend_compiled = torch.compile(ascend_mod, backend=_capture_ascend, fullgraph=True)
        x_dyn = torch.randn(16, hidden_size, dtype=torch.float32)
        torch._dynamo.mark_dynamic(x_dyn, 0)
        assert ascend_compiled(x_dyn).shape == (16, hidden_size)
        assert len(ascend_gms) == 1

        for t_unaligned in (5, 7, 13):
            x_u = torch.randn(t_unaligned, hidden_size, dtype=torch.float32)
            # Direct replay of the single T=16 captured graph must preserve full length (no truncation).
            rank_box["tp_rank"] = 0
            assert _replay_gm(ascend_gms[0], x_u).shape == (t_unaligned, hidden_size)
            # Dynamo execution must NOT recompile for any TP-unaligned length, and shards must reconstruct x_u exactly.
            rank_shards = []
            for r in range(tp_size):
                rank_box["tp_rank"] = r
                out_r = ascend_compiled(x_u)
                assert out_r.shape == (t_unaligned, hidden_size)
                rank_shards.append(kimi_k3.sp_shard(x_u))
            assert len(ascend_gms) == 1
            reconstructed = torch.cat(rank_shards, dim=0)[:t_unaligned]
            torch.testing.assert_close(reconstructed, x_u, rtol=0, atol=0)

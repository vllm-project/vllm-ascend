# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for AscendMoERunner SP shared-expert overlap transforms under torch.compile."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from vllm.compilation.backends import split_graph
from vllm.compilation.piecewise_backend import get_fake_args_from_graph
from vllm.config import CUDAGraphMode
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_ascend.ops.fused_moe.fused_moe as fused_moe_module
from vllm_ascend.compilation.compiler_interface import compile_fx
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.shared_experts import SharedExpertParallelMode


def _accelerator_stream_is_usable() -> bool:
    """Return whether Dynamo can read the current accelerator stream."""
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
    torch.get_device_module.cache_clear()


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
        self.dp_metadata = None
        self.no_compile_layers = no_compile_layers
        self.is_padding: torch.Tensor | None = None
        self.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        self.additional_kwargs: dict[str, Any] = {}


def _test_moe_sp_dummy_split(hidden_states: torch.Tensor, output: torch.Tensor, scale: float) -> None:
    output.copy_(hidden_states * scale)


def _test_moe_sp_dummy_split_fake(hidden_states: torch.Tensor, output: torch.Tensor, scale: float) -> None:
    del hidden_states, output, scale


if not hasattr(torch.ops.vllm, "_test_moe_sp_dummy_split"):
    direct_register_custom_op(
        op_name="_test_moe_sp_dummy_split",
        op_func=_test_moe_sp_dummy_split,
        mutates_args=["output"],
        fake_impl=_test_moe_sp_dummy_split_fake,
    )


@contextmanager
def _moe_sp_cpu_ops_scope() -> Iterator[None]:
    """Bind CPU kernels for AscendMoERunner SP custom ops and the dummy split boundary."""
    lib = torch.library.Library("vllm", "IMPL", "CPU")
    try:
        for op_name, impl in (
            ("ascend_moe_routed_input_transform_sp", fused_moe_module._ascend_moe_routed_input_transform_sp),
            ("ascend_moe_routed_output_transform_sp", fused_moe_module._ascend_moe_routed_output_transform_sp),
            ("ascend_moe_forward_shared_sp", fused_moe_module._moe_forward_shared),
            ("_test_moe_sp_dummy_split", _test_moe_sp_dummy_split),
        ):
            if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op_name}", "CPU"):
                lib.impl(op_name, impl)
        yield
    finally:
        lib._destroy()


@pytest.mark.parametrize("accumulate", [False, True], ids=["plain", "residual"])
@pytest.mark.parametrize(
    "parallel_mode",
    [
        SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
        SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL,
    ],
)
def test_ascend_moe_runner_sp_overlap_piecewise_split_graph_has_no_stream_nodes(
    monkeypatch, parallel_mode: SharedExpertParallelMode, accumulate: bool
) -> None:
    """SP shared-expert overlap transforms compile as opaque ops and split cleanly across layers.

    Regression for real NPU piecewise capture failure:
    `split_module` -> `record_cross_partition_use` -> `free_symbols(<Stream>)`
    when `prepare_input_async` / `wait_for_output` emitted Stream FX nodes across
    multiple layers separated by a piecewise splitting op.

    A residual-accumulating transform writes into the shared output. It needs
    that output ready before addmm_, unlike an independent up projection.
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
    monkeypatch.setattr(fused_moe_module, "maybe_record_event", main_stream.record_event)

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
            accumulates_residual = accumulate

            def __init__(self) -> None:
                super().__init__()
                self.up_proj = _UpProj()

            def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
                if accumulate:
                    assert residual is not None
                    out = residual.addmm_(x, w_up)
                    return (out, None) if layer_idx == 0 else out
                events_log.append(f"L{layer_idx}:up")
                return self.up_proj(x)[0]

        def _prepare_async(x: torch.Tensor) -> PreparedSharedExpertInput:
            events_log.append(f"L{layer_idx}:prepare_async")
            gathered = x.repeat(tp_size, 1)
            return PreparedSharedExpertInput(
                hidden_states=gathered,
                is_gathered=True,
                ready_event=main_stream.record_event(),
            )

        def _wait_output() -> None:
            events_log.append(f"L{layer_idx}:wait_output")
            main_stream.wait_stream(aux_stream)

        def _route(hidden_states: torch.Tensor, **kwargs):
            events_log.append(f"L{layer_idx}:moe_impl")
            return hidden_states * 1.25, RoutedMoEMilestones()

        def _shared(prepared: PreparedSharedExpertInput, milestones, *, defer_output_wait: bool):
            assert prepared.is_gathered
            shared = prepared.hidden_states
            assert shared.shape == (num_tokens * tp_size, hidden_dim)
            if not defer_output_wait:
                _wait_output()
            return shared[: shared.shape[0] // tp_size] * 0.5

        runner.routed_experts = SimpleNamespace(
            quant_method=SimpleNamespace(has_unpadded_output=False, skip_forward_padding=True),
            forward_impl=_route,
        )
        runner.routed_input_transform = _DownProj()
        runner.routed_output_transform = _OutTransform()
        runner.ascend_shared_experts = SimpleNamespace(
            multistream_overlap=True,
            finegrained_tp_group=fg_group,
            parallel_mode=lambda: parallel_mode,
            prepare_input_async=_prepare_async,
            prepare_for_router_overlap=lambda *args: None,
            forward=_shared,
            wait_for_output=_wait_output,
            megamoe_shared_weights_ready=False,
            _megamoe_shared_fusion_disabled=True,
        )
        runner._forward_entry = torch.ops.vllm.ascend_moe_forward_shared_sp
        runner._encode_layer_name = lambda ln=layer_name: ln  # type: ignore[method-assign]

        no_compile_layers[layer_name] = runner
        return runner

    class _TwoLayerSplitAndMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moes = nn.ModuleList([_build_runner(0), _build_runner(1)])

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            h = hidden_states
            for idx, moe in enumerate(self.moes):
                buf = torch.empty_like(h)
                torch.ops.vllm._test_moe_sp_dummy_split(h, buf, 0.5 + idx)
                h = moe(buf, buf)
            return h

    net = _TwoLayerSplitAndMoE()
    captured_targets: list[str] = []
    captured_example_types: list[type] = []
    split_record: dict[str, Any] = {}

    def _inspect_and_split_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method"):
                captured_targets.append(str(node.target))
            ex = node.meta.get("example_value")
            if ex is not None:
                captured_example_types.append(type(ex))
        return _make_piecewise_split_backend(["vllm::_test_moe_sp_dummy_split"], split_record)(gm, example_inputs)

    import vllm.forward_context as vllm_forward_context
    import vllm.model_executor.layers.fused_moe.runner.moe_runner as upstream_moe_runner

    forward_ctx.additional_kwargs = {"moe_comm_type": fused_moe_module.MoECommType.MC2}
    with ExitStack() as stack:
        stack.enter_context(_moe_sp_cpu_ops_scope())
        monkeypatch.setattr(vllm_forward_context, "_forward_context", forward_ctx)
        monkeypatch.setattr(fused_moe_module, "get_forward_context", lambda: forward_ctx)
        monkeypatch.setattr(upstream_moe_runner, "get_forward_context", lambda: forward_ctx)

        with torch.inference_mode():
            compiled = torch.compile(net, backend=_inspect_and_split_backend, fullgraph=True)
            for idx, num_tokens in enumerate((4, 8, 12)):
                torch.manual_seed(900 + idx)
                h = torch.randn(num_tokens, hidden_dim, dtype=torch.float32)
                if idx == 0:
                    torch._dynamo.mark_dynamic(h, 0)

                events_log.clear()
                eager_out = net(h)
                eager_events = list(events_log)

                events_log.clear()
                compiled_out = compiled(h)
                compiled_events = list(events_log)

                torch.testing.assert_close(compiled_out, eager_out, rtol=1e-5, atol=1e-5)
                assert compiled_events == eager_events
                expected_events = []
                for layer in range(2):
                    expected_events.extend(
                        [f"L{layer}:prepare_async", f"L{layer}:down", "wait_event", f"L{layer}:moe_impl"]
                    )
                    if not accumulate:
                        expected_events.append(f"L{layer}:up")
                    expected_events.extend([f"L{layer}:wait_output", "wait_stream"])
                assert compiled_events == expected_events

    assert split_record["compile_count"] == 1
    assert len(split_record["split_op_names"]) == 2
    assert len(split_record["compiled_piece_names"]) == 3
    assert not any(issubclass(t, torch.Stream) for t in captured_example_types)
    assert sum("ascend_moe_routed_input_transform_sp" in t for t in captured_targets) == 2
    if accumulate:
        assert sum("addmm_" in t for t in captured_targets) == 2
    else:
        assert sum("ascend_moe_routed_output_transform_sp" in t for t in captured_targets) == 2


def test_ascend_moe_sp_transform_decouples_ready_event_alias_views_and_linear_out_dim(monkeypatch) -> None:
    """Verify decoupled is_gathered/ready_event, view alias cloning, and nn.Linear out_features fallback."""
    runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(runner)
    runner.layer_name = "model.layers.0.mlp.experts"
    runner.routed_input_transform = nn.Linear(8, 4, bias=False)
    runner.routed_output_transform = nn.Linear(4, 8, bias=False)
    runner.moe_config = None
    runner.ascend_shared_experts = None

    assert runner._routed_input_transform_out_dim() == 4
    assert runner._routed_output_transform_out_dim() == 8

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

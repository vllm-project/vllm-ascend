# SPDX-License-Identifier: Apache-2.0
"""CPU tests; optional FlashInfer and the NPU runtime are never imported."""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Literal
from unittest.mock import Mock, patch

import torch
from pydantic import ConfigDict


def load_adapter():
    # Load the leaf module with scoped collaborators so these CPU tests can
    # also run without importing the accelerator plugin/worker package.
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/fused_moe/qwen_add_rms_norm_moe.py"
    spec = importlib.util.spec_from_file_location("qwen_adapter_test_target", path)
    module = importlib.util.module_from_spec(spec)
    library = torch.library.Library("vllm", "FRAGMENT")

    def register(op_name, op_func, fake_impl, dispatch_key, mutates_args=()):
        # Use the production schema/fake with a CPU dispatch implementation.
        # Repository fixtures may have registered the real PrivateUse1 op.
        if not hasattr(torch.ops.vllm, op_name):
            library.define(op_name + torch.library.infer_schema(op_func, mutates_args=mutates_args))
            library._register_fake(op_name, fake_impl)
        library.impl(op_name, op_func, "CPU")

    quant_type = NS(W4A8="W4A8")
    config = ModuleType("vllm_ascend.ascend_config")
    config.get_ascend_config = Mock()
    config_path = path.parents[2] / "ascend_config.py"
    role_node = next(
        n
        for n in ast.parse(config_path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "is_qwen_moe_prefill_node"
    )
    exec(compile(ast.Module(body=[role_node], type_ignores=[]), str(config_path), "exec"), config.__dict__)

    envs = NS(TASK_QUEUE_ENABLE="0")
    with patch.dict(
        sys.modules,
        {
            "vllm.logger": NS(logger=Mock()),
            "vllm.forward_context": NS(get_forward_context=Mock()),
            "vllm.utils.torch_utils": NS(direct_register_custom_op=register),
            "vllm_ascend": NS(envs=envs),
            "vllm_ascend.ascend_config": config,
            "vllm_ascend.quantization.quant_type": NS(QuantType=quant_type),
        },
    ):
        spec.loader.exec_module(module)
    module._test_library = library
    return module


def make_config():
    return NS(
        parallel_config=NS(
            enable_expert_parallel=False, enable_eplb=False, use_sequence_parallel_moe=False, enable_dbo=False
        ),
        model_config=NS(enforce_eager=True, hf_text_config=NS(model_type="qwen3_5_moe_text", num_hidden_layers=40)),
        kv_transfer_config=NS(kv_role="kv_producer", is_kv_producer=True, is_kv_consumer=False),
        lora_config=None,
        compilation_config=NS(static_forward_context={}),
    )


def make_decoder():
    def tensor(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    carriers = NS(
        w13=tensor((256, 16, 128, 16, 8), torch.int32),
        w2=tensor((256, 32, 32, 16, 8), torch.int32),
        is_current=lambda: True,
    )
    routed = NS(
        _qwen_moe_carriers=carriers,
        quant_type="W4A8",
        activation="silu",
        apply_router_weight_on_input=False,
        w13_weight_scale=tensor((256, 1024), torch.int64),
        w13_scale_bias=tensor((256, 1024), torch.float32),
        w2_weight_scale=tensor((256, 1, 2048), torch.int64),
        w2_scale_bias=tensor((256, 2048), torch.float32),
    )
    shared = NS(
        gate_up_proj=NS(weight=tensor((1024, 2048))),
        down_proj=NS(weight=tensor((2048, 512))),
        act_fn=type("SiluAndMul", (), {})(),
    )
    router = NS(scoring_func="softmax", renormalize=True, top_k=8)
    runner = NS(
        routed_experts=routed,
        router=router,
        routed_scaling_factor=1.0,
        routed_input_transform=None,
        routed_output_transform=None,
        moe_config=NS(),
    )
    mlp = NS(
        forward=Mock(),
        experts=runner,
        shared_expert=shared,
        gate=NS(weight=tensor((256, 2048))),
        shared_expert_gate=NS(weight=tensor((1, 2048))),
        is_sequence_parallel=False,
        enable_eplb=False,
        is_fused_shared_expert_enabled=False,
    )
    return NS(
        mlp=mlp, layer_idx=0, post_attention_layernorm=NS(forward=Mock(), weight=tensor((2048,)), variance_epsilon=1e-6)
    )


class TestQwenMoEAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = load_adapter()

    def test_parallel_and_graph_policies(self):
        self.assertIsNone(self.op.configuration_reason(make_config()))
        for flag in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "data_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        ):
            with self.subTest(flag=flag):
                config = make_config()
                setattr(config.parallel_config, flag, 2)
                self.assertEqual(self.op.configuration_reason(config), "parallel_collective_required")
        for flag in ("enable_expert_parallel", "enable_eplb", "use_sequence_parallel_moe"):
            config = make_config()
            setattr(config.parallel_config, flag, True)
            self.assertEqual(self.op.configuration_reason(config), "parallel_collective_required")
        config = make_config()
        config.model_config.enforce_eager = False
        self.assertIsNone(self.op.configuration_reason(config))
        config.model_config.enforce_eager = True
        config.lora_config = object()
        self.assertEqual(self.op.configuration_reason(config), "lora")

    def test_piecewise_configuration_only_changes_dedicated_p(self):
        root = Path(__file__).resolve().parents[4]
        path = root / "vllm_ascend/platform.py"
        node = next(
            n
            for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, ast.FunctionDef) and n.name == "_configure_qwen_moe_piecewise"
        )
        symbols = {"logger": Mock(), "is_qwen_moe_prefill_node": self.op.is_qwen_moe_prefill_node}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), symbols)
        graph_modes = NS(NONE="NONE", PIECEWISE="PIECEWISE")
        compilation_modes = NS(VLLM_COMPILE=3)
        with patch.dict(
            sys.modules,
            {
                "vllm.config": NS(CompilationMode=compilation_modes),
                "vllm.config.compilation": NS(CUDAGraphMode=graph_modes),
            },
        ):
            for role, producer, consumer in (
                ("kv_producer", True, False),
                ("kv_consumer", False, True),
                ("kv_both", True, True),
                (None, False, False),
                ("MultiConnector", True, False),
                ("MultiConnector", True, True),
            ):
                for mode in ("off", "auto", "required"):
                    for graph in ("NONE", "FULL_DECODE_ONLY", "PIECEWISE"):
                        for eager in (False, True):
                            with self.subTest(role=role, mode=mode, graph=graph, eager=eager):
                                config = make_config()
                                config.kv_transfer_config = (
                                    NS(kv_role=role, is_kv_producer=producer, is_kv_consumer=consumer)
                                    if role is not None
                                    else None
                                )
                                config.model_config.enforce_eager = eager
                                config.compilation_config.cudagraph_mode = graph
                                config.compilation_config.mode = 0
                                ascend = NS(ascend_fusion_config=NS(qwen_add_rms_norm_moe=mode))
                                symbols[node.name](config, ascend)
                                enabled = producer and not consumer and mode != "off" and graph != "NONE" and not eager
                                self.assertEqual(
                                    config.compilation_config.cudagraph_mode, "PIECEWISE" if enabled else graph
                                )
                                self.assertEqual(config.compilation_config.mode, 3 if enabled else 0)
                                if enabled:
                                    self.assertFalse(config.compilation_config.use_breakable_cudagraph)

    def test_non_p_skips_weights_backend_and_adapters_even_when_required(self):
        for producer, consumer in ((False, True), (True, True), (False, False)):
            for mode in ("auto", "required"):
                with self.subTest(producer=producer, consumer=consumer, mode=mode):
                    config = make_config()
                    config.kv_transfer_config = NS(is_kv_producer=producer, is_kv_consumer=consumer)
                    # The D path must not be rejected by P-only parallel restrictions.
                    config.parallel_config.data_parallel_size = 2
                    self.op.get_ascend_config.return_value = NS(ascend_fusion_config=NS(qwen_add_rms_norm_moe=mode))
                    model, layer = Mock(), NS()
                    with patch.object(self.op, "load_backend") as backend:
                        self.op.prepare_expert_carriers(layer, config)
                        self.op.initialize_qwen_moe_adapters(model, config)
                    self.assertEqual(self.op.configuration_reason(config), "not_prefill_node")
                    self.assertFalse(hasattr(layer, "_qwen_moe_layouts"))
                    self.assertEqual(config.compilation_config.static_forward_context, {})
                    model.named_modules.assert_not_called()
                    backend.assert_not_called()
        config.kv_transfer_config = None
        self.assertEqual(self.op.configuration_reason(config), "not_prefill_node")

    def test_eager_boundary_rechecks_fallback_and_propagates_failure(self):
        x, residual = torch.ones(4, 8), torch.full((4, 8), 2.0)
        adapter = Mock(return_value=(x * 7, residual * 9))
        layer = NS(_qwen_moe_adapter=adapter)
        adapter.original_norm = Mock(side_effect=lambda x, r: (x + 1, r + 1))
        adapter.original_mlp = Mock(side_effect=lambda x: x * 5)
        self.op.get_forward_context.return_value = NS(no_compile_layers={"layer": layer})
        op = torch.ops.vllm.ascend_qwen_moe_eager
        y, r = torch.empty_like(x), torch.empty_like(x)
        adapter.supports_out = False
        adapter.can_run.return_value = True
        op(x, residual, "layer", y, r)
        torch.testing.assert_close(y, x * 7)
        torch.testing.assert_close(r, residual * 9)
        adapter.original_mlp.assert_not_called()
        adapter.can_run.return_value = False
        op(x, residual, "layer", y, r)
        torch.testing.assert_close(y, (x + 1) * 5)
        torch.testing.assert_close(r, residual + 1)
        adapter.original_mlp.assert_called_once()
        adapter.original_norm.assert_called_once()
        adapter.can_run.return_value = True
        adapter.side_effect = RuntimeError("submitted")
        with self.assertRaisesRegex(RuntimeError, "submitted"):
            op(x, residual, "layer", y, r)
        self.assertEqual(adapter.original_mlp.call_count, 1)
        # A misconfigured full capture must fail before reaching FlashInfer.
        with (
            patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: True), create=True),
            self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "outside capture"),
        ):
            self.op.qwen_moe_eager(NS(device=NS(type="npu")), residual, "layer", y, r)

    def test_eager_writes_to_caller_buffers(self):
        def backend(x, r, *args, out=None, **kwargs):
            self.assertIsNotNone(out)
            out[0].copy_(x * 3)
            out[1].copy_(r + 2)
            return out

        adapter = self.op.QwenMoEAdapter(make_decoder(), "auto", backend)
        adapter.can_run = Mock(return_value=True)
        layer = NS(_qwen_moe_adapter=adapter)
        self.op.get_forward_context.return_value = NS(no_compile_layers={"layer": layer})
        y, r = torch.empty(4, 2048), torch.empty(4, 2048)
        for value in (1.0, 3.0):
            x = torch.full_like(y, value)
            torch.ops.vllm.ascend_qwen_moe_eager(x, x, "layer", y, r)
            torch.testing.assert_close(y, x * 3)
            torch.testing.assert_close(r, x + 2)

    def test_compilation_keeps_one_opaque_moe_boundary_and_rechecks_each_call(self):
        graphs = []
        adapter = Mock(supports_out=False, side_effect=lambda x, r: (x * 3, r + 2))
        layer = NS(_qwen_moe_adapter=adapter)
        adapter.can_run.return_value = True
        self.op.get_forward_context.return_value = NS(no_compile_layers={"layer": layer})

        def model(x, residual):
            y, r = torch.empty_like(x), torch.empty_like(x)
            torch.ops.vllm.ascend_qwen_moe_eager(x + 1, residual, "layer", y, r)
            return y * 2, r

        def backend(gm, inputs):
            graphs.append(gm)
            return gm.forward

        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)
        for tokens in (4, 7):
            value = torch.full((tokens, 8), 2.0)
            y, r = compiled(value, torch.ones_like(value))
            torch.testing.assert_close(y, torch.full_like(value, 18))
            torch.testing.assert_close(r, torch.full_like(value, 3))
        self.assertEqual(adapter.can_run.call_count, 2)
        self.assertEqual(len(graphs), 1)
        boundary = torch.ops.vllm.ascend_qwen_moe_eager
        self.assertEqual(sum(n.target == boundary for n in graphs[0].graph.nodes), 1)

    def test_backend_capture_declaration_pins_only_safe_implementation(self):
        backend = Mock(return_value="fused")
        registry = Mock()
        capability = NS(CAPTURE_SAFE="capture_safe")
        with patch.dict(
            sys.modules,
            {
                "vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: "A3"),
                "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A3="A3")),
                "flashinfer.fused_moe": NS(add_rms_norm_moe=backend),
                "flashinfer.runtime": NS(GraphCapability=capability, get_global_registry=lambda: registry),
            },
        ):
            for declaration, updates, safe in (
                ("capture_safe", (), True),
                ("not_capturable", (), False),
                ("capture_safe", ("workspace",), False),
            ):
                with self.subTest(declaration=declaration, updates=updates):
                    registry.graph_requirements.return_value = (declaration, updates)
                    loaded = self.op.load_backend()
                    self.assertEqual(getattr(loaded, "graph_capture_safe", False) is True, safe)
                    if safe:
                        self.assertEqual(loaded("input"), "fused")
                        backend.assert_called_with("input", kernel_id=self.op.QWEN_A3_KERNEL)
                    else:
                        self.assertIs(loaded, backend)
            registry.graph_requirements.side_effect = KeyError("old registry")
            self.assertIs(self.op.load_backend(), backend)

    def test_capture_boundary_selects_fusion_or_original_and_rejects_unsafe_backend(self):
        x, residual = torch.ones(4, 8), torch.full((4, 8), 2.0)
        adapter = Mock(graph_capture_safe=True, return_value=(x * 7, residual * 9))
        layer = NS(_qwen_moe_adapter=adapter)
        adapter.original_norm = Mock(side_effect=lambda x, r: (x + 1, r + 1))
        adapter.original_mlp = Mock(side_effect=lambda x: x * 5)
        self.op.get_forward_context.return_value = NS(no_compile_layers={"layer": layer})
        op = torch.ops.vllm.ascend_qwen_moe_capture
        adapter.can_run.return_value = True
        y, r = op(x, residual, "layer")
        out = adapter.call_args.kwargs["out"]
        self.assertEqual(len(out), 2)
        self.assertNotEqual(out[0].data_ptr(), out[1].data_ptr())
        torch.testing.assert_close(y, x * 7)
        torch.testing.assert_close(r, residual * 9)
        adapter.can_run.return_value = False
        y, r = op(x, residual, "layer")
        torch.testing.assert_close(y, (x + 1) * 5)
        torch.testing.assert_close(r, residual + 1)
        adapter.graph_capture_safe = False
        with (
            patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: True), create=True),
            self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "CAPTURE_SAFE"),
        ):
            self.op.qwen_moe_capture(NS(device=NS(type="npu")), residual, "layer")
        self.assertEqual(adapter.original_mlp.call_count, 1)

    def test_adapter_traces_capture_or_legacy_op_from_fixed_capability(self):
        for safe in (True, False):
            with self.subTest(safe=safe):
                adapter = self.op.QwenMoEAdapter(make_decoder(), "auto", Mock(graph_capture_safe=safe))
                adapter.layer_name = "layer"
                adapter.can_run = Mock(return_value=True)
                adapter.backend = Mock(side_effect=lambda x, r, *args, **kwargs: (x * 3, r + 2))
                self.op.get_forward_context.return_value = NS(
                    no_compile_layers={"layer": NS(_qwen_moe_adapter=adapter)}
                )
                graphs = []

                def compiler(gm, inputs, graphs=graphs):
                    graphs.append(gm)
                    return gm.forward

                compiled = torch.compile(adapter.run, backend=compiler, fullgraph=True, dynamic=True)
                for tokens in (4, 7):
                    x = torch.ones(tokens, 2048)
                    y, r = compiled(x, x)
                    torch.testing.assert_close(y, x * 3)
                    torch.testing.assert_close(r, x + 2)
                op = torch.ops.vllm.ascend_qwen_moe_capture if safe else torch.ops.vllm.ascend_qwen_moe_eager
                self.assertEqual(len(graphs), 1)
                self.assertEqual(sum(n.target == op for n in graphs[0].graph.nodes), 1)

    def test_nz_round_trip_including_signed_nibbles(self):
        # Multiple E/K/N blocks detect permutations a uniform tensor cannot.
        packed = torch.arange(2 * 32 * 64).to(torch.int8).reshape(2, 32, 64)
        original = packed.clone()
        carrier = self.op.pack_nz(packed)
        self.assertEqual(carrier.shape, (2, 2, 2, 16, 8))
        recovered = carrier.view(torch.int8).permute(0, 2, 3, 1, 4).contiguous().reshape_as(packed)
        torch.testing.assert_close(recovered, packed, rtol=0, atol=0)
        torch.testing.assert_close(packed, original, rtol=0, atol=0)

    def shared_storage_layer(self):
        layer = torch.nn.Module()
        for stem, k, n in (("w13", 32, 128), ("w2", 16, 64)):
            signed = (torch.arange(2 * k * n).reshape(2, k, n) % 16 - 8).to(torch.int8)
            packed = (signed[..., ::2] & 15) | (signed[..., 1::2] << 4)
            scale = torch.full((2, n), 0.125).view(torch.int32).to(torch.int64)
            assist = signed.sum(1).float()
            layer.register_parameter(stem + "_weight", torch.nn.Parameter(packed, requires_grad=False))
            setattr(layer, stem + "_weight_scale", scale)
            setattr(layer, stem + "_scale_bias", assist)
        layouts = self.op.capture_expert_layouts(layer)
        # Emulate the GMM's final physical bytes using CPU tensors. The NPU
        # descriptor reconstruction itself is exercised by the A3 test.
        for stem in ("w13", "w2"):
            parameter = getattr(layer, stem + "_weight")
            parameter.data = self.op.pack_nz(parameter.data).flatten()
        return layer, layouts

    def test_carriers_share_original_allocation_and_keep_it_alive(self):
        layer, layouts = self.shared_storage_layer()
        with patch.object(self.op, "alias_nz_storage", side_effect=lambda owner, shape: owner.view(shape)):
            carriers = self.op.ExpertCarriers(layer, layouts)
        self.assertTrue(carriers.is_current())
        for stem in ("w13", "w2"):
            original, alias = getattr(layer, stem + "_weight"), getattr(carriers, stem)
            self.assertEqual(original.data_ptr(), alias.data_ptr())
            self.assertEqual(original.untyped_storage().nbytes(), alias.untyped_storage().nbytes())
        self.assertEqual(carriers.state_dict(), {})
        original_bytes = carriers.w13.clone()
        # Changing a source parameter's storage must force call-time fallback,
        # while the old alias remains safe (its detached owner is retained).
        layer.w13_weight.data = layer.w13_weight.data.clone()
        self.assertFalse(carriers.is_current())
        torch.testing.assert_close(carriers.w13, original_bytes, rtol=0, atol=0)

    def test_last_expert_mismatch_disables_aliases_without_touching_original(self):
        layer, layouts = self.shared_storage_layer()
        layer.w2_weight.data[-1] ^= 1
        before = layer.w2_weight.clone()
        pointer = layer.w2_weight.data_ptr()
        layer._qwen_moe_layouts = layouts
        with patch.object(self.op, "alias_nz_storage", side_effect=lambda owner, shape: owner.view(shape)):
            self.op.finalize_expert_carriers(layer)
        self.assertFalse(hasattr(layer, "_qwen_moe_carriers"))
        self.assertFalse(hasattr(layer, "_qwen_moe_layouts"))
        self.assertIn("nz_physical_bytes_mismatch", layer._qwen_moe_prepare_error)
        self.assertEqual(layer.w2_weight.data_ptr(), pointer)
        torch.testing.assert_close(layer.w2_weight, before, rtol=0, atol=0)

    def test_alias_api_unavailable_falls_back_without_weight_copy(self):
        layer, layouts = self.shared_storage_layer()
        layer._qwen_moe_layouts = layouts
        with patch.dict(sys.modules, {"torch_npu": NS(_C=NS())}):
            with self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "raw_storage_alias_api_unavailable"):
                self.op.raw_view_api()
            self.op.finalize_expert_carriers(layer)
        self.assertFalse(hasattr(layer, "_qwen_moe_carriers"))
        self.assertFalse(hasattr(layer, "_qwen_moe_layouts"))

    def test_changed_weight_storage_uses_original_path(self):
        decoder = make_decoder()
        decoder.mlp.experts.routed_experts._qwen_moe_carriers.is_current = lambda: False
        adapter = self.op.QwenMoEAdapter(decoder, "auto", Mock())
        x = torch.empty((4, 2048), device="meta", dtype=torch.bfloat16)
        self.assertFalse(adapter.can_run(x, x))
        adapter.backend.assert_not_called()
        adapter.mode = "required"
        with self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "weight_storage_changed"):
            adapter.can_run(x, x)

    def test_invalid_weight_layout(self):
        for tensor in (torch.empty(2, 16, 32), torch.empty(2, 15, 32, dtype=torch.int8)):
            with self.assertRaises(self.op.UnsupportedQwenMoE):
                self.op.pack_nz(tensor)

    def test_assist_checks_signed_int4_and_scale_bits(self):
        packed = torch.tensor([[[0x78, -15]]], dtype=torch.int8)  # [-8,7,1,-1]
        scale = torch.full((1, 4), 0.125).view(torch.int32).to(torch.int64)
        assist = torch.tensor([[-8, 7, 1, -1]], dtype=torch.float32)
        self.op.validate_assist(packed, scale, assist)
        for bad_scale, bad_assist in ((scale | (1 << 32), assist), (scale, assist + 1)):
            with self.assertRaises(self.op.UnsupportedQwenMoE):
                self.op.validate_assist(packed, bad_scale, bad_assist)

    def test_gemma_gamma_matches_bf16_expression(self):
        norm = NS(weight=torch.tensor([-1.0, -0.2, 0.0, 0.7], dtype=torch.bfloat16))
        before = norm.weight.clone()
        torch.testing.assert_close(self.op.norm_gamma(norm), 1.0 + norm.weight, rtol=0, atol=0)
        torch.testing.assert_close(norm.weight, before, rtol=0, atol=0)

    def test_argument_order_shapes_and_nonpersistent_buffers(self):
        decoder = make_decoder()
        backend = Mock(return_value=("y", "residual"))
        adapter = self.op.QwenMoEAdapter(decoder, "auto", backend)
        attention = torch.empty((112, 2048), device="meta", dtype=torch.bfloat16)
        residual = torch.empty_like(attention)
        self.assertEqual(adapter(attention, residual), ("y", "residual"))
        args, kwargs = backend.call_args
        self.assertEqual(len(args), 13)
        self.assertIs(args[0], attention)
        self.assertIs(args[1], residual)
        self.assertEqual(args[8].shape, (256, 2048))  # down scale, not assist
        self.assertEqual(args[9].dtype, torch.float32)
        carriers = decoder.mlp.experts.routed_experts._qwen_moe_carriers
        self.assertEqual(args[4].untyped_storage()._cdata, carriers.w13.untyped_storage()._cdata)
        self.assertEqual(args[7].untyped_storage()._cdata, carriers.w2.untyped_storage()._cdata)
        self.assertEqual(kwargs, {"top_k": 8, "epsilon": 1e-6})
        self.assertEqual(adapter.state_dict(), {})

    def test_d_local_i256_is_rejected(self):
        decoder = make_decoder()
        decoder.mlp.experts.routed_experts._qwen_moe_carriers.w13 = torch.empty(
            (256, 8, 128, 16, 8), dtype=torch.int32, device="meta"
        )
        with self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "parameter_2"):
            self.op.QwenMoEAdapter(decoder, "auto", Mock())

    def test_instance_binding_preserves_fallback_and_sibling_modules(self):
        class Norm(torch.nn.Module):
            def forward(self, x, residual):
                return x + 1, residual + 2

        class MLP(torch.nn.Module):
            def forward(self, x):
                return x * 3

        layer = NS(post_attention_layernorm=Norm(), mlp=MLP())
        sibling = NS(post_attention_layernorm=Norm(), mlp=MLP())
        adapter = self.op.QwenMoEAdapter(make_decoder(), "auto", Mock(graph_capture_safe=True))
        adapter.layer_name = "test"
        adapter.can_run = Mock(return_value=True)
        adapter.backend = Mock(side_effect=lambda x, r, *args, **kwargs: (x * 7, r * 9))
        self.op.get_forward_context.return_value = NS(no_compile_layers={"test": layer})
        self.op.bind_qwen_moe_adapter(layer, adapter)

        def block(x, residual):
            y, r = layer.post_attention_layernorm(x, residual)
            return layer.mlp(y), r

        x = torch.ones(4, 8)
        r = x * 2
        with patch.dict(sys.modules, {self.op.__name__: self.op}):
            compiled = torch.compile(block, backend="eager", fullgraph=True)
            torch.testing.assert_close(compiled(x, r), (x * 7, r * 9))
            adapter.can_run.return_value = False
            torch.testing.assert_close(compiled(x, r), ((x + 1) * 3, r + 2))
        torch.testing.assert_close(sibling.post_attention_layernorm(x, r), (x + 1, r + 2))
        torch.testing.assert_close(sibling.mlp(x), x * 3)

    def test_router_and_shared_semantics(self):
        self.assertIsNone(self.op.layer_reason(make_decoder()))
        hooked = make_decoder()
        hooked.mlp._forward_hooks = {1: Mock()}
        self.assertEqual(self.op.layer_reason(hooked), "forward_hooks")
        decoder = make_decoder()
        decoder.mlp.shared_expert.act_fn = type("AscendSiluAndMul", (), {})()
        self.assertIsNone(self.op.layer_reason(decoder))
        for attribute, value in (
            ("scoring_func", "sigmoid"),
            ("renormalize", False),
            ("use_grouped_topk", True),
            ("top_k", 4),
            ("tid2eid", object()),
        ):
            decoder = make_decoder()
            setattr(decoder.mlp.experts.router, attribute, value)
            self.assertEqual(self.op.layer_reason(decoder), "router_semantics")
        decoder = make_decoder()
        decoder.mlp.shared_expert = None
        self.assertEqual(self.op.layer_reason(decoder), "shared_layout")
        decoder = make_decoder()
        decoder.mlp.experts.routed_experts.quant_type = "W8A8"
        self.assertEqual(self.op.layer_reason(decoder), "quant_scheme")

    def test_dynamic_guards_and_required(self):
        adapter = self.op.QwenMoEAdapter(make_decoder(), "auto", Mock())
        context = NS(_EXTRA_CTX=NS(in_profile_run=False), get_mrv2_in_profile_run=lambda: False)
        with patch.dict(sys.modules, {"vllm_ascend.ascend_forward_context": context}):
            for t in (1, 4, 112, 120, 128, 32768):
                x = torch.empty((t, 2048), dtype=torch.bfloat16, device="meta")
                self.assertTrue(adapter.can_run(x, x.clone()))
            for t in (0, 32769):
                x = torch.empty((t, 2048), dtype=torch.bfloat16, device="meta")
                self.assertFalse(adapter.can_run(x, x.clone()))
            x = torch.empty((112, 2048), dtype=torch.bfloat16, device="meta")
            self.assertFalse(adapter.can_run(x, None))
            self.assertFalse(adapter.can_run(x.float(), x))
            context._EXTRA_CTX.in_profile_run = True
            self.assertFalse(adapter.can_run(x, x.clone()))
            adapter.mode = "required"
            self.assertFalse(adapter.can_run(x, x.clone()))
            context._EXTRA_CTX.in_profile_run = False
            context._EXTRA_CTX.capturing = True
            self.assertTrue(adapter.can_run(x, x.clone()))
            with self.assertRaises(self.op.UnsupportedQwenMoE):
                adapter.can_run(x, None)

    def test_execution_failure_is_not_retried(self):
        backend = Mock(side_effect=RuntimeError("device failure"))
        adapter = self.op.QwenMoEAdapter(make_decoder(), "auto", backend)
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            adapter(torch.empty(0), torch.empty(0))
        backend.assert_called_once()

    def test_workspace_probe_covers_fused_path_and_deduplicates_layers(self):
        first = self.op.QwenMoEAdapter(make_decoder(), "auto", Mock(return_value=("y", "r")))
        second = self.op.QwenMoEAdapter(make_decoder(), "auto", Mock(return_value=("y", "r")))
        model = NS(modules=lambda: iter((first, second)))
        runtime = NS(synchronize=Mock(), max_memory_allocated=lambda: 400, memory_allocated=lambda: 100)
        with (
            patch.object(torch, "npu", runtime, create=True),
            patch.object(torch, "empty", wraps=torch.empty) as allocate,
        ):
            self.op.profile_qwen_moe_workspace(model, 40000)
        allocate.assert_any_call(300, dtype=torch.uint8, device=first.arg_0.device)
        first.backend.assert_called_once()
        second.backend.assert_not_called()
        self.assertEqual(first.backend.call_args.args[0].shape, (32768, 2048))
        self.assertEqual(runtime.synchronize.call_count, 2)

    def test_off_does_not_load_backend(self):
        self.op.get_ascend_config.return_value = NS(ascend_fusion_config=NS(qwen_add_rms_norm_moe="off"))
        with patch.object(self.op, "load_backend") as backend:
            self.op.prepare_expert_carriers(NS(), None)
            self.op.initialize_qwen_moe_adapters(NS(), None)
        backend.assert_not_called()

    def test_standalone_weight_conversion_does_not_require_worker_config(self):
        with (
            patch.object(self.op, "get_ascend_config", side_effect=RuntimeError("not initialized")),
            patch.object(self.op, "load_backend") as backend,
        ):
            self.op.prepare_expert_carriers(NS(), None)
            self.op.prepare_expert_carriers(NS(), make_config())
        backend.assert_not_called()

    def test_initialization_auto_fallback_and_required_error(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        layer = layer_type(**make_decoder().__dict__)
        model = NS(named_modules=lambda: [("layers.0", layer)])
        ascend = NS(ascend_fusion_config=NS(qwen_add_rms_norm_moe="auto"), enable_force_eplb=False, enable_fused_mc2=0)
        self.op.get_ascend_config.return_value = ascend
        config = make_config()
        config.parallel_config.data_parallel_size = 2
        with (
            patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}),
            patch.object(self.op, "load_backend") as backend,
        ):
            self.op.initialize_qwen_moe_adapters(model, config)
            self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))
            backend.assert_not_called()
            ascend.ascend_fusion_config.qwen_add_rms_norm_moe = "required"
            with self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "parallel_collective_required"):
                self.op.initialize_qwen_moe_adapters(model, config)

    def test_initialization_does_not_prepare_mtp(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        layer = layer_type(**make_decoder().__dict__)
        layer.layer_idx = 40
        model = NS(named_modules=lambda: [("mtp.layers.40", layer)])
        self.op.get_ascend_config.return_value = NS(
            ascend_fusion_config=NS(qwen_add_rms_norm_moe="required"),
            enable_force_eplb=False,
            enable_fused_mc2=0,
        )
        with (
            patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}),
            patch.object(self.op, "load_backend") as backend,
        ):
            self.op.initialize_qwen_moe_adapters(model, make_config())
            backend.assert_not_called()

    def test_ready_layer_and_missing_backend(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        self.op.get_ascend_config.return_value = NS(
            ascend_fusion_config=NS(qwen_add_rms_norm_moe="auto"),
            enable_force_eplb=False,
            enable_fused_mc2=0,
        )
        with patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}):
            layer = layer_type(**make_decoder().__dict__)
            model = NS(named_modules=lambda: [("layers.0", layer)])
            with patch.object(self.op, "load_backend", return_value=Mock()):
                config = make_config()
                config.model_config.enforce_eager = False
                self.op.initialize_qwen_moe_adapters(model, config)
            self.assertIsInstance(layer._qwen_moe_adapter, self.op.QwenMoEAdapter)
            self.assertIs(config.compilation_config.static_forward_context[layer._qwen_moe_adapter.layer_name], layer)
            layer = layer_type(**make_decoder().__dict__)
            model = NS(named_modules=lambda: [("layers.0", layer)])
            with patch.object(self.op, "load_backend", side_effect=ImportError("missing optional wheel")):
                self.op.initialize_qwen_moe_adapters(model, make_config())
            self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))
            self.assertFalse(hasattr(layer.mlp.experts.routed_experts, "_qwen_moe_carriers"))

    def test_typed_config_without_loading_worker_dependencies(self):
        root = Path(__file__).resolve().parents[4]
        spec = importlib.util.spec_from_file_location("qwen_config_utils", root / "vllm_ascend/config_utils.py")
        utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(utils)
        path = root / "vllm_ascend/ascend_config.py"
        node = next(
            n
            for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, ast.ClassDef) and n.name == "AscendFusionConfig"
        )
        symbols = dict(globals(), config=utils.config, ConfigDict=ConfigDict, Literal=Literal)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), symbols)
        config_type = symbols["AscendFusionConfig"]
        self.assertEqual(config_type().qwen_add_rms_norm_moe, "off")
        for mode in ("off", "auto", "required"):
            self.assertEqual(config_type(qwen_add_rms_norm_moe=mode).qwen_add_rms_norm_moe, mode)
        for invalid in (True, "on", "false", 1):
            with self.assertRaises(ValueError):
                config_type(qwen_add_rms_norm_moe=invalid)


if __name__ == "__main__":
    unittest.main()

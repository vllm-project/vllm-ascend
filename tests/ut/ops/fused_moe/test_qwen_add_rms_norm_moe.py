# SPDX-License-Identifier: Apache-2.0
"""CPU tests; optional FlashInfer and the NPU runtime are never imported."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch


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
    config = NS(get_ascend_config=Mock())
    with patch.dict(
        sys.modules,
        {
            "vllm.logger": NS(logger=Mock()),
            "vllm.forward_context": NS(get_forward_context=Mock()),
            "vllm.utils.torch_utils": NS(direct_register_custom_op=register),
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
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            use_sequence_parallel_moe=False,
            enable_dbo=False,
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
        moe_config=NS(
            tp_size=1,
            dp_size=1,
            ep_size=1,
            pcp_size=1,
            sp_size=1,
            use_ep=False,
            tp_group=NS(world_size=1),
            dp_group=NS(world_size=1),
            num_local_experts=256,
            num_experts=256,
        ),
    )
    mlp = NS(
        forward=Mock(),
        experts=runner,
        tp_size=1,
        ep_size=1,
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

    def setUp(self):
        self.op.get_ascend_config.return_value = NS(
            enable_force_eplb=False, enable_fused_mc2=0, expert_offload_config=NS(enabled=False)
        )

    def test_non_target_models_and_lora_skip_fusion(self):
        config = make_config()
        config.model_config.hf_text_config.model_type = "qwen3_5_text"
        self.assert_skips_fusion(config)
        config = make_config()
        config.lora_config = object()
        self.assert_skips_fusion(config)

    def test_ineligible_workers_do_not_prepare_weights_or_bind(self):
        for field, value in (
            ("tensor_parallel_size", 2),
            ("data_parallel_size", 2),
            ("pipeline_parallel_size", 2),
            ("prefill_context_parallel_size", 2),
            ("decode_context_parallel_size", 2),
            ("enable_expert_parallel", True),
            ("enable_eplb", True),
            ("use_sequence_parallel_moe", True),
            ("enable_dbo", True),
        ):
            config = make_config()
            setattr(config.parallel_config, field, value)
            with self.subTest(field=field):
                self.assert_skips_fusion(config)
        for transfer in (
            None,
            NS(is_kv_producer=False, is_kv_consumer=True),
            NS(is_kv_producer=True, is_kv_consumer=True),
        ):
            config = make_config()
            config.kv_transfer_config = transfer
            with self.subTest(transfer=transfer):
                self.assert_skips_fusion(config)
        for policy in ("enable_fused_mc2", "enable_force_eplb", "expert_offload_config"):
            value = NS(enabled=True) if policy == "expert_offload_config" else True
            with self.subTest(policy=policy), patch.object(self.op.get_ascend_config.return_value, policy, value):
                self.assert_skips_fusion(make_config())

    def assert_skips_fusion(self, config):
        model = Mock()
        layer = NS(moe_config=make_decoder().mlp.experts.moe_config)
        with patch.object(self.op, "load_backend") as backend:
            self.op.prepare_expert_carriers(layer, config)
            self.op.initialize_qwen_moe_adapters(model, config)
        self.assertFalse(hasattr(layer, "_qwen_moe_layouts"))
        self.assertEqual(config.compilation_config.static_forward_context, {})
        model.named_modules.assert_not_called()
        backend.assert_not_called()

    def test_resolved_parallel_layer_preserves_original_forward(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        for target, field, value in (
            ("mlp", "tp_size", 2),
            ("mlp", "ep_size", 2),
            ("mlp", "is_sequence_parallel", True),
            ("decoder", "use_attn_reduce_scatter_for_moe", True),
            ("moe", "tp_size", 2),
            ("moe", "dp_size", 2),
            ("moe", "pcp_size", 2),
            ("moe", "ep_size", 2),
            ("moe", "sp_size", 2),
            ("moe", "use_ep", True),
            ("moe", "num_local_experts", 128),
            ("moe", "tp_group", NS(world_size=2)),
            ("moe", "dp_group", NS(world_size=2)),
            ("moe", "ep_group", NS(world_size=2)),
        ):
            with self.subTest(target=target, field=field):
                layer = layer_type(**make_decoder().__dict__)
                moe = layer.mlp.experts.moe_config
                setattr({"mlp": layer.mlp, "moe": moe, "decoder": layer}[target], field, value)
                model = NS(named_modules=Mock(return_value=[("layers.0", layer)]))
                norm, mlp = layer.post_attention_layernorm.forward, layer.mlp.forward
                config = make_config()
                with (
                    patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}),
                    patch.object(self.op, "load_backend") as backend,
                ):
                    if target == "moe":
                        self.op.prepare_expert_carriers(NS(moe_config=moe), config)
                    self.op.initialize_qwen_moe_adapters(model, config)
                backend.assert_not_called()
                self.assertIs(layer.post_attention_layernorm.forward, norm)
                self.assertIs(layer.mlp.forward, mlp)
                self.assertEqual(config.compilation_config.static_forward_context, {})
                self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))

    def test_backend_capture_declaration_pins_only_safe_implementation(self):
        backend = Mock(return_value="fused")
        registry = Mock()
        capability = NS(CAPTURE_SAFE="capture_safe")
        with (
            patch.object(torch, "npu", NS(get_task_queue_enable=lambda: 1), create=True),
            patch.dict(
                sys.modules,
                {
                    "vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: "A3"),
                    "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A3="A3")),
                    "flashinfer.fused_moe": NS(add_rms_norm_moe=backend),
                    "flashinfer.runtime": NS(GraphCapability=capability, get_global_registry=lambda: registry),
                },
            ),
        ):
            for declaration, updates, safe in (
                ("capture_safe", (), True),
                ("not_capturable", (), False),
                ("capture_safe", ("workspace",), False),
            ):
                with self.subTest(declaration=declaration, updates=updates):
                    registry.graph_requirements.return_value = (declaration, updates)
                    if safe:
                        self.assertEqual(self.op.load_backend()(1), "fused")
                        backend.assert_called_once_with(1, kernel_id=self.op.QWEN_A3_KERNEL)
                    else:
                        with self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "CAPTURE_SAFE"):
                            self.op.load_backend()
            for error in (KeyError("unknown kernel"), AttributeError("missing graph_requirements")):
                registry.graph_requirements.side_effect = error
                with self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "graph requirements"):
                    self.op.load_backend()

    def test_capture_boundary_selects_fusion_or_original(self):
        x, residual = torch.ones(4, 8), torch.full((4, 8), 2.0)
        adapter = Mock(return_value=(x * 7, residual * 9))
        layer = NS(_qwen_moe_adapter=adapter)
        adapter.original_norm = Mock(side_effect=lambda x, r: (x + 1, r + 1))
        adapter.original_mlp = Mock(side_effect=lambda x: x * 5)
        self.op.get_forward_context.return_value = NS(no_compile_layers={"layer": layer})
        op = torch.ops.vllm.ascend_qwen_moe_capture
        adapter.can_run.return_value = True
        y, r = op(x, residual, "layer")
        torch.testing.assert_close(y, x * 7)
        torch.testing.assert_close(r, residual * 9)
        adapter.can_run.return_value = False
        y, r = op(x, residual, "layer")
        torch.testing.assert_close(y, (x + 1) * 5)
        torch.testing.assert_close(r, residual + 1)
        self.assertEqual(adapter.original_mlp.call_count, 1)

    def test_adapter_traces_capture_op_for_dynamic_shapes(self):
        adapter = self.op.QwenMoEAdapter(make_decoder(), Mock())
        adapter.layer_name = "layer"
        adapter.can_run = Mock(return_value=True)
        adapter.backend = Mock(side_effect=lambda x, r, *args, **kwargs: (x * 3, r + 2))
        self.op.get_forward_context.return_value = NS(no_compile_layers={"layer": NS(_qwen_moe_adapter=adapter)})
        graphs = []

        def compiler(gm, inputs):
            graphs.append(gm)
            return gm.forward

        compiled = torch.compile(adapter.run, backend=compiler, fullgraph=True, dynamic=True)
        for tokens in (4, 7):
            x = torch.ones(tokens, 2048)
            y, r = compiled(x, x)
            torch.testing.assert_close(y, x * 3)
            torch.testing.assert_close(r, x + 2)
        op = torch.ops.vllm.ascend_qwen_moe_capture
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

    def test_weights_are_copied_once_per_tensor(self):
        copies = []
        original_cpu = torch.Tensor.cpu

        def record_copy(tensor):
            if tensor.dtype in (torch.int8, torch.int32):
                copies.append(tuple(tensor.shape))
            return original_cpu(tensor)

        with (
            patch.object(torch.Tensor, "cpu", record_copy),
            patch.object(self.op, "alias_nz_storage", side_effect=lambda owner, shape: owner.view(shape)),
        ):
            layer, layouts = self.shared_storage_layer()
            self.op.ExpertCarriers(layer, layouts)
        self.assertEqual(copies, [(2, 32, 64), (2, 16, 32), layouts["w13"].shape, layouts["w2"].shape])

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
        adapter = self.op.QwenMoEAdapter(decoder, Mock())
        x = torch.empty((4, 2048), device="meta", dtype=torch.bfloat16)
        self.assertFalse(adapter.can_run(x, x))
        adapter.backend.assert_not_called()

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
        adapter = self.op.QwenMoEAdapter(decoder, backend)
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
        y, r = kwargs.pop("out")
        self.assertIsNot(y, r)
        for output in (y, r):
            self.assertEqual(output.shape, attention.shape)
            self.assertEqual(output.dtype, attention.dtype)
            self.assertEqual(output.device, attention.device)
        self.assertEqual(kwargs, {"top_k": 8, "epsilon": 1e-6})
        self.assertEqual(adapter.state_dict(), {})

    def test_d_local_i256_is_rejected(self):
        decoder = make_decoder()
        decoder.mlp.experts.routed_experts._qwen_moe_carriers.w13 = torch.empty(
            (256, 8, 128, 16, 8), dtype=torch.int32, device="meta"
        )
        with self.assertRaisesRegex(self.op.UnsupportedQwenMoE, "parameter_2"):
            self.op.QwenMoEAdapter(decoder, Mock())

    def test_instance_binding_preserves_fallback_and_sibling_modules(self):
        class Norm(torch.nn.Module):
            def forward(self, x, residual):
                return x + 1, residual + 2

        class MLP(torch.nn.Module):
            def forward(self, x):
                return x * 3

        layer = NS(post_attention_layernorm=Norm(), mlp=MLP())
        sibling = NS(post_attention_layernorm=Norm(), mlp=MLP())
        adapter = self.op.QwenMoEAdapter(make_decoder(), Mock())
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

    def test_dynamic_guards(self):
        adapter = self.op.QwenMoEAdapter(make_decoder(), Mock())
        for t in (1, 4, 112, 120, 128, 32768):
            x = torch.empty((t, 2048), dtype=torch.bfloat16, device="meta")
            self.assertTrue(adapter.can_run(x, x.clone()))
        for t in (0, 32769):
            x = torch.empty((t, 2048), dtype=torch.bfloat16, device="meta")
            self.assertFalse(adapter.can_run(x, x.clone()))
        x = torch.empty((112, 2048), dtype=torch.bfloat16, device="meta")
        self.assertFalse(adapter.can_run(x, None))
        self.assertFalse(adapter.can_run(x.float(), x))

    def test_missing_residual_uses_single_output_norm(self):
        decoder = make_decoder()
        adapter = self.op.QwenMoEAdapter(decoder, Mock())
        self.op.bind_qwen_moe_adapter(decoder, adapter)
        x = torch.ones(2, 8)
        adapter.original_norm.return_value = x * 2
        adapter.original_mlp.side_effect = lambda t: t + 1
        torch.testing.assert_close(decoder.mlp.forward(decoder.post_attention_layernorm.forward(x)), x * 2 + 1)
        adapter.backend.assert_not_called()

    def test_profile_includes_fused_workspace(self):
        adapter = self.op.QwenMoEAdapter(make_decoder(), Mock(return_value=("y", "r")))
        context = NS(_EXTRA_CTX=NS(in_profile_run=True), get_mrv2_in_profile_run=lambda: True)
        self.op.get_forward_context.return_value = NS(no_compile_layers={"layer": NS(_qwen_moe_adapter=adapter)})
        x = torch.empty((32768, 2048), dtype=torch.bfloat16, device="meta")
        with patch.dict(sys.modules, {"vllm_ascend.ascend_forward_context": context}):
            self.assertEqual(self.op.qwen_moe_capture(x, x.clone(), "layer"), ("y", "r"))
        adapter.backend.assert_called_once()

    def test_execution_failure_is_not_retried(self):
        backend = Mock(side_effect=RuntimeError("device failure"))
        adapter = self.op.QwenMoEAdapter(make_decoder(), backend)
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            adapter(torch.empty(0), torch.empty(0))
        backend.assert_called_once()

    def test_standalone_weight_conversion_does_not_require_worker_config(self):
        with (
            patch.object(self.op, "get_ascend_config", side_effect=RuntimeError("not initialized")),
            patch.object(self.op, "load_backend") as backend,
        ):
            self.op.prepare_expert_carriers(NS(), None)
            self.op.prepare_expert_carriers(NS(), make_config())
        backend.assert_not_called()

    def test_initialization_does_not_prepare_mtp(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        layer = layer_type(**make_decoder().__dict__)
        layer.layer_idx = 40
        model = NS(named_modules=lambda: [("mtp.layers.40", layer)])
        with (
            patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}),
            patch.object(self.op, "load_backend") as backend,
        ):
            self.op.initialize_qwen_moe_adapters(model, make_config())
            backend.assert_not_called()

    def test_reload_refreshes_weights_and_restores_forward_on_failure(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        layer = layer_type(**make_decoder().__dict__)
        model = NS(named_modules=lambda: [("language_model.model.layers.0", layer)])
        config = make_config()
        context = config.compilation_config.static_forward_context
        norm, mlp = layer.post_attention_layernorm.forward, layer.mlp.forward
        routed = layer.mlp.experts.routed_experts
        routed.moe_config = layer.mlp.experts.moe_config
        with (
            patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}),
            patch.object(self.op, "load_backend", return_value=Mock()) as backend,
        ):
            self.op.initialize_qwen_moe_adapters(model, config)
            name = layer._qwen_moe_adapter.layer_name
            routed._qwen_moe_carriers = make_decoder().mlp.experts.routed_experts._qwen_moe_carriers
            self.op.initialize_qwen_moe_adapters(model, config)
            adapter = layer._qwen_moe_adapter
            self.assertIs(adapter._carrier_storage, routed._qwen_moe_carriers)
            self.assertIs(adapter.original_norm, norm)
            self.assertIs(adapter.original_mlp, mlp)
            self.assertEqual(context, {name: layer})

            backend.side_effect = self.op.UnsupportedQwenMoE("missing CAPTURE_SAFE")
            self.op.prepare_expert_carriers(routed, config)
            self.assertFalse(hasattr(routed, "_qwen_moe_carriers"))
            self.op.initialize_qwen_moe_adapters(model, config)
            self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))
            self.assertIs(layer.post_attention_layernorm.forward, norm)
            self.assertIs(layer.mlp.forward, mlp)
            self.assertNotIn(name, context)

    def test_automatic_binding_and_missing_backend(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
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
            with patch.object(self.op, "load_backend", side_effect=self.op.UnsupportedQwenMoE("missing CAPTURE_SAFE")):
                self.op.initialize_qwen_moe_adapters(model, make_config())
                self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))
                self.assertFalse(hasattr(layer.mlp.experts.routed_experts, "_qwen_moe_carriers"))


if __name__ == "__main__":
    unittest.main()

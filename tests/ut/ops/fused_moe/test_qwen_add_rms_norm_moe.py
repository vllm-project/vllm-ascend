# SPDX-License-Identifier: Apache-2.0
"""CPU tests; optional FlashInfer and the NPU runtime are never imported."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import ClassVar
from unittest.mock import Mock, patch

import torch


def load_third_party_flashinfer() -> ModuleType:
    # Load the third-party wrapper package without importing vllm_ascend.ops.
    third_party_dir = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/third_party_ops"
    package_name = "vllm_ascend.ops.third_party_ops"
    package = ModuleType(package_name)
    package.__path__ = [str(third_party_dir)]
    base_name = f"{package_name}._base"
    base_spec = importlib.util.spec_from_file_location(base_name, third_party_dir / "_base.py")
    assert base_spec is not None and base_spec.loader is not None
    base = importlib.util.module_from_spec(base_spec)
    flashinfer_dir = third_party_dir / "flashinfer"
    flashinfer_name = f"{package_name}.flashinfer"
    flashinfer_spec = importlib.util.spec_from_file_location(
        flashinfer_name,
        flashinfer_dir / "__init__.py",
        submodule_search_locations=[str(flashinfer_dir)],
    )
    assert flashinfer_spec is not None and flashinfer_spec.loader is not None
    flashinfer = importlib.util.module_from_spec(flashinfer_spec)
    with patch.dict(
        sys.modules,
        {
            package_name: package,
            base_name: base,
            flashinfer_name: flashinfer,
            "vllm_ascend.logger": NS(init_logger_ascend=lambda name: Mock()),
        },
    ):
        base_spec.loader.exec_module(base)
        flashinfer_spec.loader.exec_module(flashinfer)
    return flashinfer


def load_adapter() -> tuple[ModuleType, torch.library.Library, ModuleType]:
    # Load the leaf module with scoped collaborators so these CPU tests can
    # also run without importing the accelerator plugin/worker package.
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/fused_moe/qwen_add_rms_norm_moe.py"
    spec = importlib.util.spec_from_file_location("qwen_adapter_test_target", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    library = torch.library.Library("vllm", "FRAGMENT")
    flashinfer_ops = load_third_party_flashinfer()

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
            "vllm_ascend.ops.third_party_ops": NS(flashinfer=flashinfer_ops),
            "vllm_ascend.quantization.quant_type": NS(QuantType=quant_type),
        },
    ):
        spec.loader.exec_module(module)
    return module, library, flashinfer_ops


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


def make_decoder(device="meta"):
    def tensor(shape, dtype=torch.bfloat16):
        if device == "cpu" and dtype == torch.int32:
            # The gamma test only needs the geometry of the large expert weights.
            return torch.empty((), dtype=dtype).expand(shape)
        return torch.empty(shape, dtype=dtype, device=device)

    routed = NS(
        w13_weight=tensor((256, 2048, 128), torch.int32),
        w2_weight=tensor((256, 512, 256), torch.int32),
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
    op: ClassVar[ModuleType]
    # Retain the CPU registrations for the lifetime of the test class.
    _test_library: ClassVar[torch.library.Library]
    flashinfer_ops: ClassVar[ModuleType]

    @classmethod
    def setUpClass(cls):
        cls.op, cls._test_library, cls.flashinfer_ops = load_adapter()

    def setUp(self):
        # CPU and meta tensors emulate the physical allocation with a regular view.
        self.alias_nz_storage = self.op.alias_nz_storage
        alias = patch.object(self.op, "alias_nz_storage", side_effect=lambda owner, shape: owner.view(shape))
        self.alias = alias.start()
        self.addCleanup(alias.stop)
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
            setting = NS(enabled=True) if policy == "expert_offload_config" else True
            with (
                self.subTest(policy=policy),
                patch.object(self.op.get_ascend_config.return_value, policy, setting),
            ):
                self.assert_skips_fusion(make_config())

    def assert_skips_fusion(self, config):
        model = Mock()
        with patch.object(self.op, "load_backend") as backend:
            self.op.initialize_qwen_moe_adapters(model, config)
        self.alias.assert_not_called()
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
                    self.op.initialize_qwen_moe_adapters(model, config)
                backend.assert_not_called()
                self.assertIs(layer.post_attention_layernorm.forward, norm)
                self.assertIs(layer.mlp.forward, mlp)
                self.assertEqual(config.compilation_config.static_forward_context, {})
                self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))

    def test_backend_capture_declaration_pins_only_safe_implementation(self):
        backend = Mock(return_value="fused")
        registry = Mock()
        runtime = NS(
            Backend=NS(ASCENDC="ascendc"),
            GraphCapability=NS(CAPTURE_SAFE="capture_safe"),
            current_hardware=lambda: NS(soc_model="Ascend910C"),
            get_global_registry=lambda: registry,
        )

        def kernel(kernel_id, backend="ascendc", soc="Ascend910C", capability="capture_safe", updates=()):
            return NS(
                kernel_id=kernel_id,
                backend=backend,
                target_soc=soc,
                graph_capability=capability,
                graph_param_updates=updates,
            )

        rejected = (
            kernel("other_soc", soc="Ascend910B"),
            kernel("other_backend", backend="custom"),
            kernel("eager_only", capability="not_capturable"),
            kernel("updates", updates=("workspace",)),
        )
        with patch.dict(
            sys.modules,
            {
                "vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: "A3"),
                "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A3="A3")),
                "vllm_ascend.ops.third_party_ops": NS(flashinfer=self.flashinfer_ops),
                "flashinfer.fused_moe": NS(add_rms_norm_moe=backend),
                "flashinfer.runtime": runtime,
            },
        ):
            registry.descriptors.return_value = (*rejected, kernel("renamed"))
            self.assertEqual(self.op.load_backend()(1), "fused")
            registry.descriptors.assert_called_once_with("fused_moe.add_rms_norm_moe")
            backend.assert_called_once_with(1, kernel_id="renamed")
            for candidates in ((), rejected, (kernel("first"), kernel("second")), (NS(),)):
                registry.descriptors.return_value = candidates
                with self.subTest(candidates=candidates), self.assertRaises(ValueError):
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

    def test_packed_nz_views_preserve_signed_values_and_scale_bias(self):
        # Reference layout for two experts with multiple K and N tiles.
        layer = torch.nn.Module()
        expected = {}
        for stem, k, n in (("w13", 32, 128), ("w2", 64, 64)):
            signed = torch.randint(-8, 8, (2, k, n), dtype=torch.int8, generator=torch.Generator().manual_seed(k))
            packed = (signed[..., ::2] & 15) | (signed[..., 1::2] << 4)
            physical = packed.reshape(2, k // 16, 16, n // 64, 32).permute(0, 3, 1, 2, 4)
            weight = physical.contiguous().view(torch.int32).reshape(2, k, n // 8)
            layer.register_parameter(stem + "_weight", torch.nn.Parameter(weight, requires_grad=False))
            scale = torch.linspace(0.125, 1.0, n).repeat(2, 1)
            setattr(layer, stem + "_weight_scale", scale.view(torch.int32).to(torch.int64))
            setattr(layer, stem + "_scale_bias", 8 * (signed.float() * scale[:, None, :]).sum(1))
            expected[stem] = signed

        carriers = self.op.ExpertCarriers(layer)
        self.assertTrue(carriers.is_current())
        for stem, signed in expected.items():
            original, alias = getattr(layer, stem + "_weight"), getattr(carriers, stem)
            self.assertEqual(original.data_ptr(), alias.data_ptr())
            e, k, n = signed.shape
            self.assertEqual(alias.shape, (e, n // 64, k // 16, 16, 8))
            packed = alias.view(torch.int8).permute(0, 2, 3, 1, 4).reshape(e, k, n // 2)
            unpacked = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
            unpacked = torch.where(unpacked >= 8, unpacked - 16, unpacked)
            torch.testing.assert_close(unpacked, signed)
            scale = getattr(layer, stem + "_weight_scale").to(torch.int32).view(torch.float32)
            torch.testing.assert_close(
                8 * unpacked.sum(1) * scale, getattr(layer, stem + "_scale_bias"), atol=1e-4, rtol=1e-5
            )

        original_bytes = carriers.w13.clone()
        layer.w13_weight.data = layer.w13_weight.data.clone()
        self.assertFalse(carriers.is_current())
        torch.testing.assert_close(carriers.w13, original_bytes, rtol=0, atol=0)

    def test_no_host_transfer_during_binding(self):
        decoder = make_decoder()
        with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected host copy")):
            self.op.QwenMoEAdapter(decoder, Mock())
        self.assertEqual(self.alias.call_count, 2)

    def test_missing_alias_api(self):
        with (
            patch.dict(sys.modules, {"torch_npu": NS(_C=NS())}),
            self.assertRaisesRegex(ValueError, "raw_storage_alias_api_unavailable"),
        ):
            self.alias_nz_storage(torch.empty(1, dtype=torch.int32), (1,))

    def test_failed_second_alias_preserves_original_layer(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        layer = layer_type(**make_decoder().__dict__)
        model = NS(named_modules=lambda: [("layers.0", layer)])
        config = make_config()
        norm, mlp = layer.post_attention_layernorm.forward, layer.mlp.forward
        self.alias.side_effect = [Mock(), ValueError("nz_storage_geometry")]
        with (
            patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}),
            patch.object(self.op, "load_backend", return_value=Mock()),
        ):
            self.op.initialize_qwen_moe_adapters(model, config)
        self.assertEqual(self.alias.call_count, 2)
        self.assertIs(layer.post_attention_layernorm.forward, norm)
        self.assertIs(layer.mlp.forward, mlp)
        self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))
        self.assertEqual(config.compilation_config.static_forward_context, {})

    def test_changed_weight_storage_uses_original_path(self):
        decoder = make_decoder()
        adapter = self.op.QwenMoEAdapter(decoder, Mock())
        decoder.mlp.experts.routed_experts.w2_weight = torch.empty(0, dtype=torch.int32, device="meta")
        x = torch.empty((4, 2048), device="meta", dtype=torch.bfloat16)
        self.assertFalse(adapter.can_run(x, x))
        adapter.backend.assert_not_called()

    def test_invalid_weight_layout(self):
        for shape in ((256, 2047, 128), (256, 2048, 127)):
            layer = make_decoder().mlp.experts.routed_experts
            layer.w13_weight = torch.empty(shape, dtype=torch.int32, device="meta")
            with self.assertRaisesRegex(ValueError, "weight_alignment"):
                self.op.ExpertCarriers(layer)
        self.alias.assert_not_called()

    def test_invalid_epsilon_skips_weight_binding(self):
        decoder = make_decoder()
        for epsilon in (0.0, -1.0, float("inf"), float("nan"), 2.0**-150, 2.0**128):
            decoder.post_attention_layernorm.variance_epsilon = epsilon
            with self.subTest(epsilon=epsilon), self.assertRaisesRegex(ValueError, "epsilon"):
                self.op.QwenMoEAdapter(decoder, Mock())
        self.alias.assert_not_called()

    def test_invalid_quantization_metadata(self):
        for attr, dtype in (("w13_weight_scale", torch.float32), ("w2_scale_bias", torch.int32)):
            decoder = make_decoder()
            routed = decoder.mlp.experts.routed_experts
            setattr(routed, attr, getattr(routed, attr).to(dtype))
            with self.assertRaisesRegex(ValueError, "shape_dtype_device"):
                self.op.QwenMoEAdapter(decoder, Mock())

    def test_gemma_gamma_matches_bf16_expression(self):
        decoder = make_decoder(device="cpu")
        norm = decoder.post_attention_layernorm
        norm.weight = torch.tensor([-1.0, -0.2, 0.0, 0.7], dtype=torch.bfloat16).repeat(512)
        before = norm.weight.clone()
        adapter = self.op.QwenMoEAdapter(decoder, Mock())
        torch.testing.assert_close(adapter.arg_0, 1.0 + before, rtol=0, atol=0)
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
        routed = decoder.mlp.experts.routed_experts
        for start, stem in ((4, "w13"), (7, "w2")):
            for offset, suffix in enumerate(("_weight", "_weight_scale", "_scale_bias")):
                source = getattr(routed, stem + suffix)
                self.assertEqual(args[start + offset].untyped_storage()._cdata, source.untyped_storage()._cdata)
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
        decoder.mlp.experts.routed_experts.w13_weight = torch.empty((256, 2048, 64), dtype=torch.int32, device="meta")
        with self.assertRaisesRegex(ValueError, "parameter_2"):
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
            ("custom_routing_function", Mock()),
            ("e_score_correction_bias", torch.zeros(3)),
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
        decoder = make_decoder()
        adapter = self.op.QwenMoEAdapter(decoder, Mock())
        for t in (1, 4, 112, 120, 128, 32768):
            x = torch.empty((t, 2048), dtype=torch.bfloat16, device="meta")
            self.assertTrue(adapter.can_run(x, x.clone()))
        for t in (0, 32769):
            x = torch.empty((t, 2048), dtype=torch.bfloat16, device="meta")
            self.assertFalse(adapter.can_run(x, x.clone()))
        x = torch.empty((112, 2048), dtype=torch.bfloat16, device="meta")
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
        decoder = make_decoder()
        adapter = self.op.QwenMoEAdapter(decoder, Mock(return_value=("y", "r")))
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

    def test_missing_worker_config_skips_binding(self):
        with patch.object(self.op, "get_ascend_config", side_effect=RuntimeError("not initialized")):
            self.assert_skips_fusion(make_config())
            self.assertEqual(self.op.configuration_reason(None), "not_prefill_node")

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

    def test_backend_is_resolved_once_per_load(self):
        layer_type = type("Qwen3_5DecoderLayer", (NS,), {})
        layers = [layer_type(**make_decoder().__dict__) for _ in range(2)]
        layers[1].layer_idx = 1
        model = NS(named_modules=lambda: [(f"layers.{layer.layer_idx}", layer) for layer in layers])
        config = make_config()
        config.model_config.enforce_eager = False
        context = config.compilation_config.static_forward_context
        originals = [(layer.post_attention_layernorm.forward, layer.mlp.forward) for layer in layers]
        with (
            patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": NS(Qwen3_5DecoderLayer=layer_type)}),
            patch.object(self.op, "load_backend") as load,
        ):
            self.op.initialize_qwen_moe_adapters(model, config)
            load.assert_called_once()
            for layer in layers:
                adapter = layer._qwen_moe_adapter
                self.assertIs(adapter.backend, load.return_value)
                self.assertIs(context[adapter.layer_name], layer)

            load.reset_mock()
            old = layers[0]._qwen_moe_adapter
            routed = layers[0].mlp.experts.routed_experts
            routed.w13_weight = torch.empty_like(routed.w13_weight)
            self.op.initialize_qwen_moe_adapters(model, config)
            load.assert_called_once()
            adapter = layers[0]._qwen_moe_adapter
            self.assertIsNot(adapter, old)
            self.assertEqual(adapter.arg_2.untyped_storage()._cdata, routed.w13_weight.untyped_storage()._cdata)
            self.assertNotEqual(adapter.arg_2.untyped_storage()._cdata, old.arg_2.untyped_storage()._cdata)
            self.assertIs(adapter.original_norm, originals[0][0])
            self.assertIs(adapter.original_mlp, originals[0][1])

            load.reset_mock()
            load.side_effect = ValueError("missing CAPTURE_SAFE")
            self.op.initialize_qwen_moe_adapters(model, config)
            load.assert_called_once()
            self.assertEqual(context, {})
            for layer, (norm, mlp) in zip(layers, originals):
                self.assertFalse(hasattr(layer, "_qwen_moe_adapter"))
                self.assertIs(layer.post_attention_layernorm.forward, norm)
                self.assertIs(layer.mlp.forward, mlp)


if __name__ == "__main__":
    unittest.main()

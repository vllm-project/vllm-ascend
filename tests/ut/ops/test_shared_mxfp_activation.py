# SPDX-License-Identifier: Apache-2.0
"""Dependency-free contract tests; kernel accuracy requires Ascend hardware.

Load the shared-expert methods from their AST so these tests also run without
torch_npu/vLLM. Tensor metadata and device calls are mocked.
"""

import ast
import math
import unittest
from collections import namedtuple
from contextlib import nullcontext
from enum import Enum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

QuantType = Enum("QuantType", "W8A8MXFP W8A8 W4A8 W4A8MXFP W8A8FP W4A4MXFP NONE")
PreparedLinearInput = namedtuple("PreparedLinearInput", "quantized scale output_dtype")


class TestSharedMXFPActivation(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[3]
        source = self.root / "vllm_ascend/ops/fused_moe/shared_experts.py"
        tree = ast.parse(source.read_text())
        paths = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SharedExpertMLPPath")
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSharedExperts")
        names = {
            "_apply_output_gate",
            "_block_fp8_down_mx_scheme",
            "_can_fuse_w8a8_mxfp_activation",
            "_prepare_w8a8_mxfp_down_input",
            "_prepare_gate_up_input",
            "_prepare_linear_input_for_overlap",
            "_supports_a8_int_fused_activation",
            "enqueue_gate_up_after_router",
            "_finish_linear_wrapped_mlp",
            "_finish_shared_mlp",
            "_select_mlp_path",
            "part2",
            "validate_consistency",
        }
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        helper_names = {"can_fuse_clipped_swiglu_mxfp8", "prepare_clipped_swiglu_mxfp8_input"}
        helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in helper_names]
        constant_names = {
            "BLOCK_FP8_SWIGLU_MX_MAX_TOKENS",
            "MXFP8_ACTIVATION_GROUP_SIZE",
            "SWIGLU_MX_INPUT_ALIGNMENT",
            "SWIGLU_MX_QUANT_MODE",
            "DEQUANT_SWIGLU_QUANT_DSK_ALIGNMENT",
            "DEQUANT_SWIGLU_QUANT_DSK_MIN_WIDTH",
        }
        constants = [
            n
            for n in tree.body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constant_names for t in n.targets)
        ]
        self.quant = QuantType
        self.activation_cls = type("AscendSiluAndMul", (), {})
        self.clamped_activation_cls = type("AscendSiluAndMulWithClamp", (), {})
        self.scheme_cls = type("AscendW8A8MXFP8DynamicLinearMethod", (), {"input_quant_key": lambda self: None})
        self.ds_scheme_cls = type("AscendW8A8MXFP8DSDynamicLinearMethod", (self.scheme_cls,), {})
        self.block_scheme_cls = type("AscendFp8BlockLinearMethod", (), {})
        scheme_module = ModuleType("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8")
        setattr(scheme_module, self.scheme_cls.__name__, self.scheme_cls)
        setattr(scheme_module, self.ds_scheme_cls.__name__, self.ds_scheme_cls)
        block_module = ModuleType("vllm_ascend.quantization.methods.w8a8.fp8_block")
        setattr(block_module, self.block_scheme_cls.__name__, self.block_scheme_cls)
        patcher = patch.dict(
            "sys.modules", {scheme_module.__name__: scheme_module, block_module.__name__: block_module}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.prepared_cls = PreparedLinearInput
        self.quantized = SimpleNamespace(shape=(36, 2048))
        self.fused = Mock(return_value=(self.quantized, "scale", None))
        self.fused_block = Mock(return_value=(self.quantized, "scale"))
        self.torch = SimpleNamespace(
            Tensor=object,
            bfloat16="bf16",
            float8_e4m3fn="fp8",
            ops=SimpleNamespace(_C_ascend=SimpleNamespace(npu_swiglu_group_quant=self.fused)),
        )
        self.namespace: dict[str, Any] = {
            "math": math,
            "torch": self.torch,
            "torch_npu": SimpleNamespace(npu_swiglu_mx_quant=self.fused_block),
            "QuantType": self.quant,
            "Enum": Enum,
            "auto": auto,
            "SubmittedSharedExpertGateUp": lambda **kwargs: SimpleNamespace(routed_output=None, **kwargs),
            "npu_stream_switch": lambda *args, **kwargs: nullcontext(),
            "shared_experts_calculation_stream": lambda: None,
            "PreparedLinearInput": self.prepared_cls,
            "has_lora": bool,
            "AscendSiluAndMul": self.activation_cls,
            "AscendSiluAndMulWithClamp": self.clamped_activation_cls,
            "maybe_normalize_mxfp_scale_layout": lambda s: f"normalized:{s}",
            "F": SimpleNamespace(sigmoid=lambda x: x),
            "logger": Mock(),
            "as_quantized_activation": lambda x, key, expected_layout=None: None,
            "kMxfp8Dynamic": object(),
        }
        self.load_ast(source, [paths, *constants, *helpers, *methods])
        self.paths = self.namespace["SharedExpertMLPPath"]
        executor_cls = type("Executor", (), {name: self.namespace[name] for name in names})
        self.executor = executor_cls()
        scheme = self.scheme_cls()
        scheme.dynamic_mx_quant_scale_alg = 0
        scheme.group_size = 32
        down = Mock(return_value=(7, None))
        down.quant_method = SimpleNamespace(quant_method=scheme)
        down.mxfp8_tp_padding = (0, 0)
        down.input_is_parallel = True
        down.requires_unquantized_input = False
        down.weight_scale = object()
        self.executor.layer = SimpleNamespace(
            down_proj=down,
            gate_up_proj=SimpleNamespace(output_size_per_partition=704, weight_scale=object()),
            act_fn=self.activation_cls(),
            expert_gate=None,
        )
        self.executor.quant_type = self.quant.W8A8MXFP
        self.executor.lora_context = None
        self.executor.multistream_overlap = True
        self.executor.enable_block_fp8_swiglu_mx = False
        self.executor.situ_activation = None
        self.executor._a8_int_fused_activation_supported = None
        self.executor.swiglu_limit = 0.0
        self.gate_up = SimpleNamespace(dtype="bf16", ndim=2, shape=(36, 4096))
        self.executor.part1 = Mock(return_value=self.gate_up)
        self.executor.apply_activation = Mock(return_value="original_activation")
        self.executor._prepare_linear_input_for_overlap = Mock(side_effect=lambda layer, x: x)
        self.executor._wait_for_routed_stage = Mock()
        self.executor._wait_for_milestone = Mock()
        self.events = SimpleNamespace(shared_activation_overlap_start="activation", routed_combine_start="combine")
        self.submitted = SimpleNamespace(hidden_states="input", gate_up=self.gate_up, routed_output=None)

    def load_ast(self, source, nodes):
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
            type_ignores=[],
        )
        ast.fix_missing_locations(module)
        exec(compile(module, str(source), "exec"), self.namespace)

    def run_mlp(self):
        self.submitted.path = self.executor._select_mlp_path()
        return self.executor._finish_shared_mlp(self.submitted, self.events)

    def test_mxfp_path_preserves_gate_up_preparation_and_linear(self):
        prepared_input = self.prepared_cls("quantized_hidden", "input_scale", "bf16")
        self.executor._prepare_linear_input_for_overlap.side_effect = None
        self.executor._prepare_linear_input_for_overlap.return_value = prepared_input
        result = self.executor._prepare_gate_up_input("input")
        self.assertIs(result, prepared_input)
        self.executor._prepare_linear_input_for_overlap.assert_called_once_with(
            self.executor.layer.gate_up_proj, "input"
        )
        prepared_execution = SimpleNamespace(hidden_states="input", gate_up_input=result, local_dp_metadata=None)
        submitted = self.executor.enqueue_gate_up_after_router(prepared_execution, "router")
        self.executor._wait_for_milestone.assert_called_once_with("router", "router_output_ready")
        self.executor.part1.assert_called_once_with(prepared_input)
        self.assertIs(submitted.path, self.paths.W8A8_MXFP_LINEAR)
        self.assertIs(submitted.gate_up, self.gate_up)
        self.fused.assert_not_called()

    def test_fused_input_reaches_down_and_preserves_expert_gate(self):
        self.executor.layer.expert_gate = Mock(return_value=(2, None))
        self.assertEqual(self.run_mlp(), 14)
        self.fused.assert_called_once_with(
            self.gate_up, topk_weight=None, group_index=None, dst_type="fp8", quant_mode=2, clamp_value=0.0
        )
        self.executor.apply_activation.assert_not_called()
        self.executor._prepare_linear_input_for_overlap.assert_not_called()
        self.executor.layer.down_proj.assert_called_once_with(self.prepared_cls(self.quantized, "scale", "bf16"))
        self.executor.layer.expert_gate.assert_called_once_with("input")

    def test_unsupported_inputs_keep_original_preparation(self):
        down = self.executor.layer.down_proj
        scheme = down.quant_method.quant_method
        cases = [
            (self.executor, "lora_context", object()),
            (self.executor, "swiglu_limit", 7.0),
            (self.executor.layer, "act_fn", object()),
            (scheme, "dynamic_mx_quant_scale_alg", 1),
            (scheme, "group_size", 64),
            (down, "mxfp8_tp_padding", (0, 16)),
            (down, "input_is_parallel", False),
            (self.gate_up, "dtype", "fp16"),
            (self.gate_up, "ndim", 3),
            (self.gate_up, "shape", (5, 250)),
            (down.quant_method, "quant_method", object()),
        ]
        for target, name, value in cases:
            with self.subTest(name=name, value=value), patch.object(target, name, value):
                self.fused.reset_mock()
                self.executor.apply_activation.reset_mock()
                self.executor._prepare_linear_input_for_overlap.reset_mock()
                down.reset_mock()
                self.assertEqual(self.run_mlp(), 7)
                self.fused.assert_not_called()
                self.executor.apply_activation.assert_called_once_with(self.gate_up)
                self.executor._prepare_linear_input_for_overlap.assert_called_once_with(down, "original_activation")
                down.assert_called_once_with("original_activation")

    def test_mx_scale_pair_alignment_falls_back(self):
        for width in (0, 64, 192, 320):
            with self.subTest(width=width):
                self.gate_up.shape = (36, width)
                self.fused.reset_mock()
                self.executor.apply_activation.reset_mock()
                self.assertEqual(self.run_mlp(), 7)
                self.fused.assert_not_called()
                self.executor.apply_activation.assert_called_once_with(self.gate_up)

    def test_aligned_profile_shapes_fuse(self):
        for shape in ((1, 128), (30, 4096), (36, 4096)):
            with self.subTest(shape=shape):
                self.gate_up.shape = shape
                self.fused.reset_mock()
                self.executor.apply_activation.reset_mock()
                self.assertEqual(self.run_mlp(), 7)
                self.fused.assert_called_once()
                self.executor.apply_activation.assert_not_called()

    def test_existing_quantization_dispatch_is_preserved(self):
        expected = {
            "W8A8": "A8_INT_FUSED",
            "W4A8": "A8_INT_FUSED",
            "W4A8MXFP": "A8_MXFP_FUSED",
            "W8A8MXFP": "W8A8_MXFP_LINEAR",
        }
        for quant in self.quant:
            with self.subTest(quant=quant):
                self.executor.quant_type = quant
                self.assertEqual(self.executor._select_mlp_path().name, expected.get(quant.name, "LINEAR_WRAPPER"))
                self.assertEqual(
                    self.executor._can_fuse_w8a8_mxfp_activation(self.gate_up), quant is self.quant.W8A8MXFP
                )

    def test_lora_selects_generic_wrapper_for_every_quantization(self):
        self.executor.lora_context = object()
        for quant in self.quant:
            with self.subTest(quant=quant):
                self.executor.quant_type = quant
                self.assertIs(self.executor._select_mlp_path(), self.paths.LINEAR_WRAPPER)
                self.assertEqual(self.run_mlp(), 7)
        self.fused.assert_not_called()

    def test_mixed_shared_quantization_selects_its_own_path(self):
        scheme = self.executor.layer.down_proj.quant_method.quant_method
        scheme.quant_type = self.quant.W8A8MXFP
        self.executor.layer.gate_up_proj.quant_method = SimpleNamespace(quant_method=scheme)
        self.executor.quant_type = self.quant.W4A8MXFP
        self.executor.swiglu_limit = 10.0
        self.assertIs(self.executor._select_mlp_path(), self.paths.W8A8_MXFP_LINEAR)
        self.assertEqual(self.run_mlp(), 7)
        self.fused.assert_not_called()
        self.executor.apply_activation.assert_called_once_with(self.gate_up)
        self.executor.layer.down_proj.assert_called_once_with("original_activation")
        self.assertIs(self.executor.quant_type, self.quant.W4A8MXFP)

    def test_opted_in_block_fp8_keeps_shared_activation_fusion(self):
        self.executor.quant_type = self.quant.W8A8FP
        self.executor.enable_block_fp8_swiglu_mx = True
        down = self.executor.layer.down_proj
        block = self.block_scheme_cls()
        block.use_mxfp8 = True
        block.mxfp8_method = down.quant_method.quant_method
        down.quant_method.quant_method = block

        self.gate_up.shape = (8, self.gate_up.shape[1])
        self.assertIs(self.executor._select_mlp_path(), self.paths.W8A8_MXFP_LINEAR)
        self.assertTrue(self.executor._can_fuse_w8a8_mxfp_activation(self.gate_up))

        self.executor.enable_block_fp8_swiglu_mx = False
        self.assertIs(self.executor._select_mlp_path(), self.paths.LINEAR_WRAPPER)
        self.assertFalse(self.executor._can_fuse_w8a8_mxfp_activation(self.gate_up))

    def test_mixed_gate_up_and_down_schemes_keep_linear_wrappers(self):
        scheme = self.executor.layer.down_proj.quant_method.quant_method
        scheme.quant_type = self.quant.W8A8MXFP
        self.executor.layer.gate_up_proj.quant_method = SimpleNamespace(
            quant_method=SimpleNamespace(quant_type=self.quant.W4A8MXFP)
        )
        self.assertIs(self.executor._select_mlp_path(), self.paths.LINEAR_WRAPPER)
        self.assertEqual(self.run_mlp(), 7)
        self.fused.assert_not_called()

    def test_other_fused_paths_keep_their_finishers(self):
        self.executor._run_a8_int_mlp = Mock(return_value="int_output")
        self.executor._run_a8_mxfp_mlp = Mock(return_value="mxfp_output")
        for quant, expected in (
            (self.quant.W8A8, "int_output"),
            (self.quant.W4A8, "int_output"),
            (self.quant.W4A8MXFP, "mxfp_output"),
        ):
            with self.subTest(quant=quant):
                self.executor.quant_type = quant
                self.assertEqual(self.run_mlp(), expected)
        self.executor.apply_activation.assert_not_called()
        self.fused.assert_not_called()

    def test_unaligned_int_path_falls_back_to_registered_linears(self):
        for quant in (self.quant.W8A8, self.quant.W4A8):
            self.executor.quant_type = quant
            for width in (352, 176, 64, 0):
                with self.subTest(quant=quant, width=width):
                    self.executor.part1.reset_mock()
                    self.executor.apply_activation.reset_mock()
                    self.executor.layer.down_proj.reset_mock()
                    self.executor._a8_int_fused_activation_supported = None
                    self.executor.layer.gate_up_proj.output_size_per_partition = width
                    self.gate_up.shape = (36, width)
                    self.assertIs(self.executor._select_mlp_path(), self.paths.LINEAR_WRAPPER)

                    gate_up_input = self.executor._prepare_gate_up_input("input")
                    prepared = SimpleNamespace(
                        hidden_states="input", gate_up_input=gate_up_input, local_dp_metadata=None
                    )
                    submitted = self.executor.enqueue_gate_up_after_router(prepared, "router")
                    self.assertEqual(self.executor._finish_shared_mlp(submitted, self.events), 7)

                    self.executor.part1.assert_called_once_with("input")
                    self.executor.apply_activation.assert_called_once_with(self.gate_up)
                    self.executor.layer.down_proj.assert_called_once_with("original_activation")

    def test_invalid_or_missing_int_width_fails_closed_without_caching(self):
        self.executor.quant_type = self.quant.W8A8
        for gate_up_proj in (
            SimpleNamespace(weight_scale=SimpleNamespace(shape=(704,))),
            SimpleNamespace(output_size_per_partition=None, weight_scale=object()),
            SimpleNamespace(output_size_per_partition=0, weight_scale=object()),
            SimpleNamespace(output_size_per_partition=True, weight_scale=object()),
            SimpleNamespace(output_partition_sizes=[], weight_scale=object()),
            SimpleNamespace(output_partition_sizes=[352, True], weight_scale=object()),
        ):
            with self.subTest(gate_up_proj=gate_up_proj):
                self.namespace["logger"].info_once.reset_mock()
                self.executor._a8_int_fused_activation_supported = None
                self.executor.layer.gate_up_proj = gate_up_proj
                self.assertIs(self.executor._select_mlp_path(), self.paths.LINEAR_WRAPPER)
                self.assertIsNone(self.executor._a8_int_fused_activation_supported)
                self.namespace["logger"].info_once.assert_called_once()

    def test_replicated_linear_output_partition_sizes_resolves_width(self):
        self.executor.quant_type = self.quant.W8A8
        for partition_sizes, expected_path in (
            ([352, 352], self.paths.A8_INT_FUSED),
            ([176, 176], self.paths.LINEAR_WRAPPER),
        ):
            with self.subTest(partition_sizes=partition_sizes):
                self.executor._a8_int_fused_activation_supported = None
                self.executor.layer.gate_up_proj = SimpleNamespace(
                    output_partition_sizes=partition_sizes,
                    weight_scale=object(),
                )
                self.assertIs(self.executor._select_mlp_path(), expected_path)

    def test_cached_int_swiglu_support_reuses_resolved_decision(self):
        self.executor.quant_type = self.quant.W8A8
        for width, expected_supported, expected_path in (
            (704, True, self.paths.A8_INT_FUSED),
            (352, False, self.paths.LINEAR_WRAPPER),
        ):
            with self.subTest(width=width):
                self.namespace["logger"].info_once.reset_mock()
                self.executor._a8_int_fused_activation_supported = None
                self.executor.layer.gate_up_proj = SimpleNamespace(
                    output_size_per_partition=width,
                    weight_scale=object(),
                )
                self.assertIs(self.executor._select_mlp_path(), expected_path)
                self.assertIs(self.executor._a8_int_fused_activation_supported, expected_supported)
                self.assertIs(self.executor._select_mlp_path(), expected_path)
                self.assertEqual(self.namespace["logger"].info_once.call_count, int(not expected_supported))

    def test_generic_wrapper_does_not_try_mxfp_fusion(self):
        for quant in (self.quant.W8A8FP, self.quant.W4A4MXFP, self.quant.NONE):
            with self.subTest(quant=quant):
                self.executor.quant_type = quant
                with patch.object(self.executor, "_prepare_w8a8_mxfp_down_input") as prepare_mxfp:
                    self.assertEqual(self.run_mlp(), 7)
                    prepare_mxfp.assert_not_called()

    def test_fusion_precedes_combine_wait_and_down_follows_it(self):
        order = Mock()
        order.attach_mock(self.executor._wait_for_routed_stage, "wait_stage")
        order.attach_mock(self.fused, "fused_activation")
        order.attach_mock(self.executor.layer.down_proj, "down")
        self.run_mlp()
        self.assertEqual(
            order.mock_calls,
            [
                call.wait_stage(self.events, "activation", "shared_activation_overlap_start"),
                call.fused_activation(
                    self.gate_up, topk_weight=None, group_index=None, dst_type="fp8", quant_mode=2, clamp_value=0.0
                ),
                call.wait_stage(self.events, "combine", "routed_combine_start"),
                call.down(self.prepared_cls(self.quantized, "scale", "bf16")),
            ],
        )

    def test_consistency_validation_uses_runtime_activation_path(self):
        self.executor.layer = Mock(return_value=7, **vars(self.executor.layer))
        self.executor.shared_expert_input_size = 6144
        self.executor.in_dtype = "bf16"
        self.torch.rand = Mock(return_value=0.75)
        self.torch.allclose = Mock(return_value=True)
        for width, should_fuse in ((4096, True), (192, False)):
            with self.subTest(width=width):
                self.gate_up.shape = (36, width)
                self.fused.reset_mock()
                self.executor.apply_activation.reset_mock()
                self.torch.allclose.reset_mock()
                self.executor.validate_consistency()
                self.torch.allclose.assert_called_once_with(7, 7)
                self.assertEqual(self.fused.call_count, int(should_fuse))
                self.assertEqual(self.executor.apply_activation.call_count, int(not should_fuse))

    def test_fallback_keeps_preparation_before_combine_and_down_after_it(self):
        self.gate_up.shape = (36, 192)
        order = Mock()
        order.attach_mock(self.executor._wait_for_routed_stage, "wait_stage")
        order.attach_mock(self.executor.apply_activation, "activation")
        order.attach_mock(self.executor._prepare_linear_input_for_overlap, "prepare")
        order.attach_mock(self.executor.layer.down_proj, "down")
        self.assertEqual(self.run_mlp(), 7)
        self.assertIs(self.submitted.path, self.paths.W8A8_MXFP_LINEAR)
        self.fused.assert_not_called()
        self.assertEqual(
            order.mock_calls,
            [
                call.wait_stage(self.events, "activation", "shared_activation_overlap_start"),
                call.activation(self.gate_up),
                call.prepare(self.executor.layer.down_proj, "original_activation"),
                call.wait_stage(self.events, "combine", "routed_combine_start"),
                call.down("original_activation"),
            ],
        )

    def test_missing_operator_falls_back(self):
        del self.torch.ops._C_ascend.npu_swiglu_group_quant
        self.assertEqual(self.run_mlp(), 7)
        self.executor.apply_activation.assert_called_once_with(self.gate_up)

    def test_linear_consumes_fused_input_without_requantizing(self):
        source = self.root / "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py"
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == self.scheme_cls.__name__)
        apply = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "apply")
        qmm = Mock(return_value="output")
        self.namespace["torch_npu"] = SimpleNamespace(float8_e8m0fnu="e8m0", npu_quant_matmul=qmm)
        self.load_ast(source, [apply])
        scheme = self.executor.layer.down_proj.quant_method.quant_method
        scheme._quantize_input = Mock()
        self.executor.layer.down_proj.weight = "weight"
        prepared = self.executor._prepare_w8a8_mxfp_down_input(self.gate_up)
        result = self.namespace["apply"](scheme, self.executor.layer.down_proj, prepared)
        self.assertEqual(result, "output")
        scheme._quantize_input.assert_not_called()
        self.assertIs(qmm.call_args.args[0], self.quantized)
        self.assertEqual(qmm.call_args.kwargs["pertoken_scale"], "scale")
        self.assertEqual(qmm.call_args.kwargs["output_dtype"], "bf16")
        self.assertEqual(qmm.call_args.kwargs["group_sizes"], [1, 1, 32])

    def _make_clamped_setup(self, *, scale_alg: int = 0, limit: float = 7.0, alpha: float = 1.0, beta: float = 0.0):
        scheme = self.ds_scheme_cls()
        scheme.quant_type = self.quant.W8A8MXFP
        scheme.dynamic_mx_quant_scale_alg = scale_alg
        scheme.group_size = 32
        act = self.clamped_activation_cls()
        act.swiglu_limit = limit
        act.alpha = alpha
        act.beta = beta
        self.executor.layer.down_proj.quant_method = SimpleNamespace(quant_method=scheme)
        self.executor.layer.gate_up_proj.quant_method = SimpleNamespace(quant_method=scheme)
        self.executor.layer.gate_up_proj.requires_unquantized_input = False
        self.executor.layer.act_fn = act
        self.executor.swiglu_limit = limit
        self.gate_up.shape = (18, 4608)
        self.quantized.shape = (18, 2304)
        self.gate_up.is_contiguous = lambda: True

    def test_clipped_swiglu_mxfp_fuses_ds_scheme(self):
        for scale_alg in (0, 1):
            with self.subTest(scale_alg=scale_alg):
                self._make_clamped_setup(scale_alg=scale_alg, limit=7.0, alpha=1.5, beta=0.5)
                self.fused_block.reset_mock()
                self.fused.reset_mock()
                self.executor.apply_activation.reset_mock()
                self.executor.layer.down_proj.reset_mock()
                self.assertEqual(self.run_mlp(), 7)
                self.fused_block.assert_called_once_with(
                    self.gate_up,
                    activate_left=True,
                    swiglu_mode=2,
                    clamp_limit=7.0,
                    glu_alpha=1.5,
                    glu_bias=0.5,
                    dst_type="fp8",
                    scale_alg=scale_alg,
                )
                self.fused.assert_not_called()
                self.executor.apply_activation.assert_not_called()
                self.executor.layer.down_proj.assert_called_once_with(
                    self.prepared_cls(self.quantized, "normalized:scale", "bf16")
                )

    def test_clipped_swiglu_mxfp_rejects_invalid_inputs(self):
        self._make_clamped_setup(limit=7.0)
        down = self.executor.layer.down_proj
        down.quant_method.quant_method.prepare_input_for_overlap = Mock(return_value="prequantized")
        cases = [
            (self.executor.layer.act_fn, "swiglu_limit", 0.0),
            (self.gate_up, "is_contiguous", lambda: False),
            (self.gate_up, "shape", (18, 250)),
            (down, "mxfp8_tp_padding", (0, 16)),
            (down, "requires_unquantized_input", True),
            (self.executor.layer.gate_up_proj, "requires_unquantized_input", True),
            (self.executor, "lora_context", object()),
        ]
        for target, attr, value in cases:
            with self.subTest(attr=attr, value=value), patch.object(target, attr, value):
                self.fused_block.reset_mock()
                self.executor.apply_activation.reset_mock()
                self.assertEqual(self.run_mlp(), 7)
                self.fused_block.assert_not_called()
                self.executor.apply_activation.assert_called_once_with(self.gate_up)

        # Real overlap helper prequantizes normal linears but preserves raw input for LoRA wrappers.
        overlap_prep = self.namespace["_prepare_linear_input_for_overlap"]
        self.assertEqual(overlap_prep(self.executor, down, "raw_act"), "prequantized")
        down.quant_method.quant_method.prepare_input_for_overlap.reset_mock()
        with patch.object(down, "requires_unquantized_input", True):
            self.assertEqual(overlap_prep(self.executor, down, "raw_act"), "raw_act")
            down.quant_method.quant_method.prepare_input_for_overlap.assert_not_called()

    def test_deepseek_v41_mlp_integrated_forward_matches_eligibility(self):
        self._make_clamped_setup(scale_alg=1, limit=7.0, alpha=1.0, beta=0.0)
        v41_src = self.root / "vllm_ascend/models/deepseek_v41/model.py"
        v41_tree = ast.parse(v41_src.read_text(encoding="utf-8"))
        mlp_cls = next(n for n in v41_tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41MLP")
        forward_fn = next(n for n in mlp_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        self.load_ast(v41_src, [forward_fn])

        act_fn = self.executor.layer.act_fn
        act_call = Mock(return_value="eager_act")
        down = self.executor.layer.down_proj
        gate_up_proj = Mock(return_value=(self.gate_up, None))
        gate_up_proj.quant_method = self.executor.layer.gate_up_proj.quant_method
        gate_up_proj.requires_unquantized_input = False
        mlp = SimpleNamespace(gate_up_proj=gate_up_proj, act_fn=act_fn, down_proj=down)

        with patch.object(self.clamped_activation_cls, "__call__", lambda _self, x: act_call(x), create=True):
            self.assertEqual(self.namespace["forward"](mlp, "x"), 7)
            down.assert_called_once_with(self.prepared_cls(self.quantized, "normalized:scale", "bf16"))
            act_call.assert_not_called()

            for target, attr, value in (
                (down, "requires_unquantized_input", True),
                (gate_up_proj, "requires_unquantized_input", True),
                (
                    gate_up_proj,
                    "quant_method",
                    SimpleNamespace(quant_method=SimpleNamespace(quant_type=self.quant.W4A8MXFP)),
                ),
            ):
                with self.subTest(attr=attr), patch.object(target, attr, value):
                    self.fused_block.reset_mock()
                    down.reset_mock()
                    act_call.reset_mock()
                    self.assertEqual(self.namespace["forward"](mlp, "x"), 7)
                    self.fused_block.assert_not_called()
                    act_call.assert_called_once_with(self.gate_up)
                    down.assert_called_once_with("eager_act")


if __name__ == "__main__":
    unittest.main()

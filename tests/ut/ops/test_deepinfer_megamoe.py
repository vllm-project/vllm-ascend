# SPDX-License-Identifier: Apache-2.0
"""CPU checks for rejecting unsupported calls before launching device kernels."""

import ast
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch


class TestDeepInferMegaMoEGuards(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location(
            "deepinfer_adapter_under_test", root / "vllm_ascend/ops/fused_moe/deepinfer_megamoe.py"
        )
        assert spec is not None and spec.loader is not None
        self.deep_gemm = MagicMock()
        self.torch = MagicMock()
        self.hardware = MagicMock()
        self.hardware.supports.return_value = True
        dependencies = {
            "torch": self.torch,
            "torch_npu": MagicMock(),
            "vllm_ascend.device.hardware_profile": SimpleNamespace(
                HardwareCapability=SimpleNamespace(CANN_MEGAMOE_MXFP=object()),
                get_current_hardware_profile=lambda: self.hardware,
            ),
            "vllm_ascend.distributed.parallel_state": MagicMock(),
            "vllm_ascend.third_party.deepgemm": SimpleNamespace(
                load_deepgemm_for_megamoe=MagicMock(return_value=self.deep_gemm)
            ),
        }
        self.adapter: Any = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", dependencies):
            spec.loader.exec_module(self.adapter)
        self.dispatcher = SimpleNamespace(max_num_tokens_per_rank=16, ep_world_size=8)
        self.weights = SimpleNamespace(shared_w1=None)
        self.inp = SimpleNamespace(
            layer=SimpleNamespace(deepinfer_moe_shape=(2, 1024, 1024)),
            dynamic_eplb=False,
            activation="silu",
            routing=SimpleNamespace(apply_router_weight_on_input=False),
            hidden_states=SimpleNamespace(dtype=self.torch.bfloat16, shape=(17, 1024)),
            topk_ids=SimpleNamespace(shape=(17, 2)),
        )

    def run_rejected(self, exception, message):
        with self.assertRaisesRegex(exception, message):
            self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.deep_gemm.fp8_fp4_mega_moe.assert_not_called()

    def test_dynamic_eplb_cannot_use_contiguous_expert_layout(self):
        self.inp.dynamic_eplb = True
        self.run_rejected(ValueError, "dynamic EPLB")

    def test_input_router_weighting_is_not_silently_reinterpreted(self):
        self.inp.routing.apply_router_weight_on_input = True
        self.run_rejected(ValueError, "output router weighting")

    def test_untransformed_weights_never_reach_kernel(self):
        del self.inp.layer.deepinfer_moe_shape
        self.run_rejected(RuntimeError, "transformed before inference")

    def test_capacity_overflow_never_launches_kernel(self):
        self.run_rejected(ValueError, "17 tokens; registered capacity is 16")

    def test_cross_layer_configuration_change_is_rejected(self):
        self.dispatcher.deepinfer_symm_buffer = object()
        self.dispatcher.deepinfer_buffer_shape = (16, 16, 2, 1024, 2048, 0)
        self.run_rejected(ValueError, "same registered buffer configuration")

    def test_fp4_routed_weights_cannot_enter_w8a8_transformation(self):
        layer = SimpleNamespace(
            w13_weight=SimpleNamespace(data=SimpleNamespace(dtype=object(), ndim=3)),
            w13_weight_scale=SimpleNamespace(data=object()),
        )
        with self.assertRaisesRegex(ValueError, "MXFP8 routed weights"):
            self.adapter.prepare_weights(layer)
        self.deep_gemm.transform_weights_for_mega_moe.assert_not_called()

    def test_empty_rank_still_participates_in_collective_and_reads_counts(self):
        self.inp.hidden_states.shape = (0, 1024)
        self.inp.topk_ids.shape = (0, 2)
        self.inp.topk_weights = object()
        for name in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
            setattr(self.inp.layer, "deepinfer_" + name, object())
        buffer = self.deep_gemm.SymmBuffer.return_value
        # Counts can be nonzero even though this rank has no local input.
        remote_counts = object()
        buffer.expert_recv_count.sum.return_value = remote_counts
        output, counts = self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.adapter.torch_npu.npu_dynamic_mx_quant.assert_not_called()
        self.deep_gemm.fp8_fp4_mega_moe.assert_called_once()
        self.assertIs(self.deep_gemm.fp8_fp4_mega_moe.call_args.args[3], buffer)
        self.assertIs(output, self.torch.empty_like.return_value)
        self.assertIs(counts, remote_counts)
        buffer.expert_recv_count.sum.assert_called_once_with(dim=0, dtype=self.torch.int64)


class TestLoadDeepGemmForMegaMoE(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location(
            "deepgemm_loader_under_test", root / "vllm_ascend/third_party/deepgemm.py"
        )
        assert spec is not None and spec.loader is not None
        self.loader: Any = importlib.util.module_from_spec(spec)
        dependencies = {
            "torch": MagicMock(),
            "torch_npu": MagicMock(),
            "vllm": SimpleNamespace(envs=SimpleNamespace(VLLM_CACHE_ROOT="/tmp/vllm-cache")),
            "vllm.logger": SimpleNamespace(logger=MagicMock()),
            "vllm_ascend.device.hardware_profile": SimpleNamespace(
                HardwareCapability=MagicMock(),
                get_current_hardware_profile=MagicMock(),
            ),
        }
        with patch.dict("sys.modules", dependencies):
            spec.loader.exec_module(self.loader)
        self.deps = dependencies

    def test_rejects_unpatched_deepgemm_without_cann_compatible(self):
        unpatched = SimpleNamespace(
            __version__="0.1",
            __file__="/opt/deep_gemm/__init__.py",
            fp8_fp4_mega_moe=lambda output, w1, w2, buf: None,
            _C=SimpleNamespace(fp8_fp4_mega_moe=SimpleNamespace(__doc__="fp8_fp4_mega_moe(output, w1, w2, buf)")),
        )
        with (
            patch.dict("sys.modules", self.deps),
            patch.object(self.loader, "_deepgemm_module_name", return_value="deep_gemm"),
            patch.object(self.loader, "_import_deepgemm", return_value=unpatched),
            self.assertRaisesRegex(RuntimeError, "cann_compatible"),
        ):
            self.loader.load_deepgemm_for_megamoe()

    def test_rejects_python_only_patch_with_old_native_extension(self):
        python_only = SimpleNamespace(
            fp8_fp4_mega_moe=lambda *args, cann_compatible=False: None,
            _C=SimpleNamespace(fp8_fp4_mega_moe=SimpleNamespace(__doc__="fp8_fp4_mega_moe(output, w1, w2, buf)")),
        )
        with (
            patch.dict("sys.modules", self.deps),
            patch.object(self.loader, "_deepgemm_module_name", return_value="deep_gemm"),
            patch.object(self.loader, "_import_deepgemm", return_value=python_only),
            self.assertRaisesRegex(RuntimeError, "cann_compatible"),
        ):
            self.loader.load_deepgemm_for_megamoe()

    def test_loads_patched_deepgemm_with_cann_compatible(self):
        patched = SimpleNamespace(
            __version__="0.1+w8a8",
            __file__="/opt/deep_gemm/__init__.py",
            fp8_fp4_mega_moe=lambda output, w1, w2, buf, *, cann_compatible=False: None,
            _C=SimpleNamespace(
                fp8_fp4_mega_moe=SimpleNamespace(__doc__="fp8_fp4_mega_moe(..., cann_compatible: bool = False)")
            ),
        )
        with (
            patch.dict("sys.modules", self.deps),
            patch.dict("os.environ", {"DG_JIT_CACHE_DIR": "/tmp/dg-cache"}),
            patch.object(self.loader, "_deepgemm_module_name", return_value=None),
            patch.object(self.loader, "find_spec", return_value=object()),
            patch.object(self.loader, "_import_deepgemm", return_value=patched) as mock_import,
        ):
            loaded = self.loader.load_deepgemm_for_megamoe()
        self.assertIs(loaded, patched)
        mock_import.assert_called_once_with("deep_gemm")

    def test_installed_cache_is_appended_without_replacing_writable_path(self):
        module = SimpleNamespace(
            __file__="/opt/deep_gemm/__init__.py",
            fp8_fp4_mega_moe=lambda *args, cann_compatible=False: None,
            _C=SimpleNamespace(fp8_fp4_mega_moe=SimpleNamespace(__doc__="cann_compatible: bool = False")),
        )
        with tempfile.TemporaryDirectory() as packaged_cache:
            dependencies = {**self.deps, "deep_jit_cache_a5": SimpleNamespace(DG_JIT_DIR=Path(packaged_cache))}
            for cache_variable in ("DG_JIT_CACHE_DIR", "DJ_JIT_CACHE_DIR"):
                with (
                    self.subTest(cache_variable=cache_variable),
                    patch.dict("sys.modules", dependencies),
                    patch.dict("os.environ", {cache_variable: "/tmp/writable"}, clear=True),
                    patch.object(self.loader, "_deepgemm_module_name", return_value="deep_gemm"),
                    patch.object(self.loader, "_import_deepgemm", return_value=module),
                ):
                    self.loader.load_deepgemm_for_megamoe.cache_clear()
                    self.assertIs(self.loader.load_deepgemm_for_megamoe(), module)
                    expected = f"/tmp/writable{os.pathsep}{packaged_cache}"
                    self.assertEqual(os.environ["DG_JIT_CACHE_DIR"], expected)
                    self.loader.load_deepgemm_for_megamoe.cache_clear()
                    self.loader.load_deepgemm_for_megamoe()
                    self.assertEqual(os.environ["DG_JIT_CACHE_DIR"], expected)


class TestDeepInferWeightPreparationIntegration(unittest.TestCase):
    def setUp(self):
        # Execute the real entry point without importing the NPU quantization stack.
        source = Path(__file__).resolve().parents[3] / "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AscendW8A8MXFP8DynamicFusedMoEMethod"
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "process_weights_after_loading"
        )
        self.vllm_config = object()
        self.deepgemm_requested = True
        self.dependencies: dict[str, Any] = {
            "get_current_vllm_config": MagicMock(return_value=self.vllm_config),
            "is_deepgemm_mega_moe_requested": lambda vc=None: self.deepgemm_requested,
            "use_cann_megamoe": MagicMock(return_value=True),
            "is_internal_npu_format": MagicMock(return_value=True),
            "can_use_gmm_swiglu_oai_mx_quant": MagicMock(return_value=True),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), self.dependencies)
        self.process_weights = self.dependencies["process_weights_after_loading"]
        self.method = SimpleNamespace(use_expert_weight_list=False, _process_batched_weights=MagicMock())
        self.layer = SimpleNamespace(
            **{
                name: SimpleNamespace(data=SimpleNamespace(shape=(2, 1024, 1024)), shape=(2, 1024, 1024))
                for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
            }
        )

    def test_deepinfer_weights_are_prepared_once_before_other_paths(self):
        adapter = MagicMock()
        with patch.dict("sys.modules", {"vllm_ascend.ops.fused_moe.deepinfer_megamoe": adapter}):
            self.process_weights(self.method, self.layer)
            self.process_weights(self.method, self.layer)
        adapter.prepare_weights.assert_called_once_with(self.layer, self.vllm_config)
        self.method._process_batched_weights.assert_not_called()
        self.dependencies["can_use_gmm_swiglu_oai_mx_quant"].assert_not_called()
        self.assertTrue(self.layer._mxfp8_transformed)

    def test_non_megamoe_path_retains_upstream_swiglu_config(self):
        self.deepgemm_requested = False
        self.dependencies["use_cann_megamoe"].return_value = False
        self.process_weights(self.method, self.layer)
        self.method._process_batched_weights.assert_called_once_with(self.layer)
        self.dependencies["can_use_gmm_swiglu_oai_mx_quant"].assert_called_once_with(self.vllm_config, n=1024, k=1024)
        self.assertTrue(self.method._swiglu_oai_weight_ready)
        self.assertTrue(self.layer._mxfp8_transformed)


if __name__ == "__main__":
    unittest.main()

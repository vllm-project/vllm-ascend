# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import ast
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

from vllm_ascend.worker.signal_utils import preserve_termination_handlers

ROOT = Path(__file__).resolve().parents[3]


def _load_function(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class TestFLALazyImports(unittest.TestCase):
    def _module(self, name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        self.modules[name] = module
        return module

    def setUp(self):
        self.registry: dict[str, type] = {}
        self.registrations: list[type] = []
        registry, registrations = self.registry, self.registrations

        class CustomOp:
            @classmethod
            def register_oot(cls, *, name):
                def register(op):
                    if name in registry:
                        raise AssertionError(f"duplicate registration: {name}")
                    registry[name] = op
                    registrations.append(op)
                    return op

                return register

        class FusedRMSNormGated:
            def __new__(cls, *args, **kwargs):
                return object.__new__(registry.get("FusedRMSNormGated", cls))

            def __init__(self, hidden_size, eps=1e-5, activation="swish"):
                self.weight, self.bias = object(), None
                self.eps, self.activation = eps, activation

        self.modules: dict[str, ModuleType] = {}
        for name in ["vllm", "vllm.model_executor", "vllm.third_party", "vllm.third_party.flash_linear_attention"]:
            self._module(name, __path__=[])
        self._module("vllm.third_party.flash_linear_attention.ops", __path__=[])
        self._module("vllm.third_party.flash_linear_attention.ops.kda", FusedRMSNormGated=FusedRMSNormGated)
        self._module("vllm.model_executor.custom_op", CustomOp=CustomOp)
        self._module("vllm_ascend", __path__=[str(ROOT / "vllm_ascend")])
        self._module("vllm_ascend.ops", __path__=[str(ROOT / "vllm_ascend/ops")])
        self._module("vllm_ascend.ops.triton", __path__=[])
        self._module("vllm_ascend.ops.triton.kda", __path__=[])
        self.kernel = Mock(return_value=object())
        self._module("vllm_ascend.ops.triton.kda.kda", rms_norm_gated=self.kernel)
        utils = self._module("vllm_ascend.utils", REGISTERED_ASCEND_OPS={})
        self.register = _load_function("vllm_ascend/utils.py", "register_ascend_fla_customop", utils.__dict__)
        self.layernorm = self._module("vllm_ascend.ops.layernorm")
        _load_function("vllm_ascend/ops/layernorm.py", "__getattr__", self.layernorm.__dict__)
        context = patch.dict(sys.modules, self.modules)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        sys.modules.pop("vllm_ascend.ops.fused_rms_norm_gated", None)
        self.upstream_class = FusedRMSNormGated

    def test_registration_is_deferred_until_requested(self):
        self.assertEqual(self.registry, {})
        self.assertNotIn("vllm_ascend.ops.fused_rms_norm_gated", sys.modules)
        cls = self.register()
        self.assertTrue(issubclass(cls, self.upstream_class))
        self.assertIs(self.registry["FusedRMSNormGated"], cls)
        self.assertIs(self.modules["vllm_ascend.utils"].REGISTERED_ASCEND_OPS["FusedRMSNormGated"], cls)

    def test_existing_class_export_and_repeated_registration_keep_identity(self):
        cls = self.layernorm.AscendFusedRMSNormGated
        self.assertIs(self.register(), cls)
        self.assertIs(self.layernorm.AscendFusedRMSNormGated, cls)
        self.assertEqual(self.registrations, [cls])

    def test_unknown_attribute_does_not_load_fla(self):
        with self.assertRaises(AttributeError):
            _ = self.layernorm.nonexistent_attribute
        self.assertEqual(self.registrations, [])

    def test_concurrent_registration_uses_one_class(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            classes = list(pool.map(lambda _: self.register(), range(32)))
        self.assertTrue(all(cls is classes[0] for cls in classes))
        self.assertEqual(self.registrations, [classes[0]])

    def test_upstream_dispatch_preserves_kernel_arguments(self):
        cls = self.register()
        layer = cast(Any, self.upstream_class(8, eps=1e-6, activation="sigmoid"))
        self.assertIsInstance(layer, cls)
        x, gate, residual, out = object(), object(), object(), object()
        result = layer.forward_oot(x, gate, residual=residual, prenorm=True, residual_in_fp32=True, out=out)
        self.assertIs(result, self.kernel.return_value)
        self.kernel.assert_called_once_with(
            x,
            gate,
            layer.weight,
            layer.bias,
            "sigmoid",
            residual=residual,
            eps=1e-6,
            prenorm=True,
            residual_in_fp32=True,
            out=out,
            token_indices=None,
        )

    def test_worker_registers_after_device_selection_before_model_runner(self):
        events: list[str] = []

        def select_device():
            events.append("device")
            return object()

        # `init_device` builds the runner through the
        # `_init_workspace_and_model_runner` / `_make_model_runner` hooks; the
        # runner module they import through has to be faked instead of the bound class.
        runner_module = ModuleType("vllm_ascend.worker.v2.model_runner")
        runner_module.__dict__.update(NPUModelRunner=lambda *args: events.append("model_runner"))
        namespace = {
            "preserve_termination_handlers": preserve_termination_handlers,
            "register_ascend_fla_customop": lambda: events.append("register"),
            "get_ascend_config": lambda: SimpleNamespace(
                ascend_compilation_config=SimpleNamespace(
                    enable_static_kernel=False, enable_super_kernel=False, enable_npugraph_ex=False
                )
            ),
            "logger": Mock(),
            # init_device arms an atexit reporter after device selection; stub it so
            # the function can be introspected in isolation here.
            "atexit": Mock(),
        }
        init_device = _load_function("vllm_ascend/worker/worker.py", "init_device", namespace)
        make_model_runner = _load_function("vllm_ascend/worker/worker.py", "_make_model_runner", namespace)
        worker: SimpleNamespace = SimpleNamespace(
            _init_device=select_device,
            _init_workspace_and_model_runner=lambda: setattr(worker, "model_runner", worker._make_model_runner()),
            _make_model_runner=lambda: make_model_runner(worker),
            _describe_worker_device=lambda: "npu:0",
            _report_unclean_exit=lambda: None,
            vllm_config=SimpleNamespace(is_mm_encoder_only=False),
            rank=1,
            _unclean_exit_reporter_armed=False,
        )
        with patch.dict(sys.modules, {"vllm_ascend.worker.v2.model_runner": runner_module}):
            init_device(worker)
        self.assertEqual(events, ["device", "register", "model_runner"])


class TestFLAImportBoundaries(unittest.TestCase):
    def test_discovery_paths_have_no_eager_fla_imports(self):
        paths = [
            "device/device_op.py",
            "ops/head_parallel.py",
            "ops/kda.py",
            "ops/layernorm.py",
            "models/glm5next/model.py",
            "models/glm5next/kda.py",
            "models/glm5next/ops/kda.py",
        ]

        class CheckImports(ast.NodeVisitor):
            def visit_FunctionDef(self, node):
                # Function bodies execute at use time, not module discovery.
                return

            def visit_If(self, node):
                if isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
                    for statement in node.orelse:
                        self.visit(statement)
                else:
                    self.generic_visit(node)

            def check_module(self, node, module):
                # Importing a Kimi or GLM5Next submodule also loads its model package and FLA.
                if module.startswith(
                    (
                        "vllm.third_party.flash_linear_attention",
                        "vllm.models.kimi_k3",
                        "vllm.models.glm5next",
                    )
                ):
                    raise AssertionError(f"eager FLA import at line {node.lineno}: {module}")

            def visit_Import(self, node):
                for alias in node.names:
                    self.check_module(node, alias.name)

            def visit_ImportFrom(self, node):
                self.check_module(node, node.module or "")
                for alias in node.names:
                    self.check_module(node, f"{node.module or ''}.{alias.name}")

        for path in paths:
            with self.subTest(path=path):
                CheckImports().visit(ast.parse((ROOT / "vllm_ascend" / path).read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Run configuration predicates without importing the NPU/vLLM runtime."""

import __future__

import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "vllm_ascend/ascend_config.py"


def load_guard():
    tree = ast.parse(CONFIG.read_text())
    name = "_glm53_domain_ep_prequantized_allowed"
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(functions) != 1:
        raise AssertionError("Domain EP prequantization configuration guard is missing")
    scope = {}
    code = compile(
        ast.Module(body=functions, type_ignores=[]),
        str(CONFIG),
        "exec",
        flags=__future__.annotations.compiler_flag,
    )
    exec(code, scope)
    return scope[name]


def make_config(**overrides):
    parallel = dict(
        tensor_parallel_size=4,
        data_parallel_size=2,
        data_parallel_size_local=2,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        pipeline_parallel_size=1,
        nnodes_within_dp=1,
        assigned_physical_gpu_ids=None,
        data_parallel_backend="mp",
        distributed_executor_backend="mp",
        enable_elastic_ep=False,
    )
    parallel.update(overrides)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**parallel),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
    )


class TestPrequantizedConfig(unittest.TestCase):
    def test_local_ep8_and_ep16_launches_accept_parent_and_engine_shards(self):
        allowed = load_guard()
        for tp, dp in ((4, 2), (8, 1), (2, 4), (1, 8), (4, 4), (16, 1), (2, 8)):
            for assigned in (None, list(range(tp * dp)), list(range(tp)), list(range((dp - 1) * tp, dp * tp))):
                with self.subTest(tp=tp, dp=dp, assigned=assigned):
                    self.assertTrue(
                        allowed(
                            make_config(
                                tensor_parallel_size=tp,
                                data_parallel_size=dp,
                                data_parallel_size_local=dp,
                                assigned_physical_gpu_ids=assigned,
                            )
                        )
                    )

    def test_different_parallel_layouts_are_rejected(self):
        allowed = load_guard()
        for field, value in (
            ("tensor_parallel_size", 2),
            ("data_parallel_size", 4),
            ("data_parallel_size_local", 1),
            ("prefill_context_parallel_size", 2),
            ("decode_context_parallel_size", 2),
            ("pipeline_parallel_size", 2),
            ("nnodes_within_dp", 2),
            ("data_parallel_backend", "ray"),
            ("distributed_executor_backend", "ray"),
            ("distributed_executor_backend", "external_launcher"),
            ("enable_elastic_ep", True),
        ):
            with self.subTest(field=field, value=value):
                self.assertFalse(allowed(make_config(**{field: value})))

    def test_malformed_engine_shards_are_rejected(self):
        allowed = load_guard()
        for assigned in (
            [0, 1],
            [],
            [0, 1, 2, 2],
            list(range(12)),
            [0, 1, 2, 3] * 2,
        ):
            with self.subTest(assigned=assigned):
                self.assertFalse(allowed(make_config(assigned_physical_gpu_ids=assigned)))

    def test_only_decode_consumers_are_allowed(self):
        allowed = load_guard()
        for transfer in (
            None,
            SimpleNamespace(is_kv_consumer=False, is_kv_producer=True),
            SimpleNamespace(is_kv_consumer=True, is_kv_producer=True),
        ):
            cfg = make_config()
            cfg.kv_transfer_config = transfer
            with self.subTest(transfer=transfer):
                self.assertFalse(allowed(cfg))

    def test_feature_defaults_to_disabled_and_requires_domain_transport(self):
        tree = ast.parse(CONFIG.read_text())
        (config,) = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendConfig"]
        field = [
            node
            for node in config.body
            if isinstance(node, ast.AnnAssign)
            and getattr(node.target, "id", "") == "enable_glm53_ep8_prequantized_dispatch"
        ]
        self.assertEqual(len(field), 1, "prequantization opt-in is missing")
        self.assertIs(field[0].value.value, False)
        checks = [
            node
            for node in ast.walk(config)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.BoolOp)
            and any(
                isinstance(n, ast.Attribute) and n.attr == "enable_glm53_ep8_prequantized_dispatch"
                for n in ast.walk(node.test)
            )
        ]
        self.assertEqual(len(checks), 1, "configuration must reject invalid prequantization before runtime")
        check = checks[0]
        scope = {"_glm53_domain_ep_prequantized_allowed": load_guard()}
        for enabled, domain, cfg, valid in (
            (False, False, make_config(), True),
            (True, True, make_config(), True),
            (True, False, make_config(), False),
            (True, True, make_config(tensor_parallel_size=2, data_parallel_size=4), False),
        ):
            scope.update(
                self=SimpleNamespace(
                    enable_glm53_ep8_prequantized_dispatch=enabled, enable_glm53_ep16_transport=domain
                ),
                vc=cfg,
            )
            code = compile(ast.Module(body=[check], type_ignores=[]), str(CONFIG), "exec")
            if valid:
                exec(code, scope)
            else:
                with self.assertRaisesRegex(ValueError, "single-node Decode"):
                    exec(code, scope)

    def test_example_overlay_uses_supported_ascend_config_fields(self):
        overlay = ROOT / "examples/glm53_dp2_tp4_prequant/config-overlay.json"
        options = json.loads(overlay.read_text())["additional-config"]
        (config,) = [
            node
            for node in ast.parse(CONFIG.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "AscendConfig"
        ]
        fields = {node.target.id for node in config.body if isinstance(node, ast.AnnAssign)}
        self.assertEqual(options.keys() - fields, set())
        self.assertIs(options["enable_glm53_ep8_prequantized_dispatch"], True)


if __name__ == "__main__":
    unittest.main()

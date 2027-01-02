# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise dispatch decisions on CPU without importing the NPU runtime."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock


class TestStageProjection(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/qwen_pp_mmrs.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]

        class Base:
            unsupported_reason = Mock(return_value=None)
            world_size = 2
            apply_impl = Mock(return_value=("shard", None))
            _can_fuse = Mock(return_value=True)

            def __init__(self, layer):
                self.layer = layer
                self.quant_method = layer.quant_method

        self.base = Base
        self.env = dict(KimiOProjMMReduceScatterOp=Base, is_950=lambda: True, os=NS(getenv=lambda *a: ""))
        exec(compile("from __future__ import annotations\n" + ast.unparse(tree), str(path), "exec"), self.env)
        self.cfg = NS(
            parallel_config=NS(
                tensor_parallel_size=2,
                pipeline_parallel_size=4,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            model_config=NS(enforce_eager=True),
            lora_config=None,
        )
        self.layer = NS(
            quant_method=Mock(),
            input_is_parallel=True,
            reduce_results=False,
            disable_tp=False,
            weight=NS(shape=(4096, 4096)),
            custom_op=None,
        )

    def test_single_token_stays_full_and_other_steps_are_sharded(self):
        self.assertTrue(self.env["install_pp_mmrs"](self.layer, self.cfg))
        op = self.layer.custom_op
        x = NS(shape=(1, 4096))
        self.layer.quant_method.apply.return_value = "full"
        self.assertEqual(op.apply_impl(x), ("full", None))
        self.layer.quant_method.apply.assert_called_once_with(self.layer, x, None)
        self.base.apply_impl.assert_not_called()
        for rows in (2, 2047, 2048, 2049):
            x.shape = (rows, 4096)
            self.assertEqual(op.apply_impl(x), ("shard", None))
            self.assertEqual(op._can_fuse(x, self.layer.weight), rows >= 2048)
        self.base._can_fuse.return_value = False
        self.assertFalse(op._can_fuse(x, self.layer.weight))

    def test_unsupported_layers_keep_decoder_collective(self):
        install = self.env["install_pp_mmrs"]
        for obj, field, value in (
            (self.cfg, "lora_config", object()),
            (self.cfg.model_config, "enforce_eager", False),
            (self.cfg.parallel_config, "tensor_parallel_size", 8),
            (self.layer, "reduce_results", True),
            (self.layer, "disable_tp", True),
            (self.layer.weight, "shape", (4096, 2048)),
        ):
            old = getattr(obj, field)
            setattr(obj, field, value)
            self.assertFalse(install(self.layer, self.cfg))
            setattr(obj, field, old)
        self.base.unsupported_reason.return_value = "quantized"
        self.assertFalse(install(self.layer, self.cfg))
        self.assertIsNone(self.layer.custom_op)


if __name__ == "__main__":
    unittest.main()

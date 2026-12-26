# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise dispatch decisions on CPU without importing the NPU runtime."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock


class TestGdnGather(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/qwen_pp_agmm.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.meta = NS(num_prefills=1, num_decodes=0)
        self.group = Mock(world_size=2, rank_in_group=1)
        self.group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "tp"
        self.op = Mock(return_value=("qkvz", "full", None))
        self.proj = NS(
            quant_method=NS(),
            bias=None,
            weight=Mock(dtype="bf16", shape=(10240, 4096)),
            _forward_hooks={},
            _forward_pre_hooks={},
        )
        self.layer = NS(
            vllm_config=NS(
                parallel_config=NS(
                    tensor_parallel_size=2,
                    pipeline_parallel_size=4,
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                ),
                model_config=NS(enforce_eager=True),
                lora_config=None,
            ),
            use_packed_gdn=False,
            gqa_interleaved_layout=False,
            prefix="gdn",
            out_proj=NS(),
            in_proj_qkvz=self.proj,
            _forward_hooks={},
            _forward_pre_hooks={},
        )
        self.x = Mock(shape=(2048, 4096), dtype="bf16")
        self.env = dict(
            torch=NS(
                bfloat16="bf16",
                device=str,
                nn=NS(modules=NS(module=NS(_global_forward_hooks={}, _global_forward_pre_hooks={}))),
            ),
            is_forward_context_available=lambda: True,
            is_950=lambda: True,
            torch_npu=NS(npu_all_gather_quant_mm=self.op),
            UnquantizedLinearMethod=NS,
            get_tp_group=lambda: self.group,
            os=NS(getenv=lambda *a: ""),
            get_forward_context=lambda: NS(attn_metadata={"gdn": self.meta}),
        )
        exec(compile("from __future__ import annotations\n" + ast.unparse(tree), str(path), "exec"), self.env)
        self.run_op = self.env["try_gdn_agmm"]

    def test_upstream_layer_needs_no_private_bound_method(self):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/gdn.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendGatedDeltaNetAttention")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        backend = Mock()
        env = dict(AscendGatedDeltaNetAttention=backend)
        exec(compile("from __future__ import annotations\n" + ast.unparse(fn), str(path), "exec"), env)
        env["forward"](self.layer, self.x)
        backend._forward_with_qkvz.assert_called_once_with(self.layer, self.x, None)

    def test_reuses_gathered_input_for_ba(self):
        self.assertEqual(self.run_op(self.layer, self.x, 4096), ("qkvz", "full"))
        self.op.assert_called_once_with(
            self.x.contiguous(), self.proj.weight.t(), "tp", 2, gather_output=True, comm_mode="ai_cpu"
        )

    def test_fallback_before_collective(self):
        for n in (1, 4095, 4097, 8192):
            self.assertIsNone(self.run_op(self.layer, self.x, n))
        for obj, field, value in (
            (self.meta, "num_decodes", 1),
            (self.group, "world_size", 8),
            (self.proj, "quant_method", object()),
            (self.proj, "bias", 1),
            (self.layer, "_forward_hooks", {0: Mock()}),
            (self.layer, "gqa_interleaved_layout", True),
            (self.layer.vllm_config.parallel_config, "pipeline_parallel_size", 1),
            (self.layer.vllm_config.model_config, "enforce_eager", False),
            (self.x, "dtype", "fp16"),
            (self.proj.weight, "shape", (8192, 4096)),
        ):
            old = getattr(obj, field)
            setattr(obj, field, value)
            self.assertIsNone(self.run_op(self.layer, self.x, 4096))
            setattr(obj, field, old)
        self.op.assert_not_called()


if __name__ == "__main__":
    unittest.main()

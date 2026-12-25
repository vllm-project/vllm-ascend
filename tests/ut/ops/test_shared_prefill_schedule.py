# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise dispatch decisions on CPU without importing the NPU runtime."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock


class TestSharedPrefillSchedule(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/fused_moe/fused_moe.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendMoERunner")
        cls.bases = []
        cls.body = [
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_defer_shared_gate_up", "_prepare_shared_for_router_overlap")
        ]
        self.ctx = NS(is_draft_model=False, comm="ag")
        env = dict(
            torch=NS(bfloat16="bf16"),
            get_pp_group=lambda: NS(world_size=4),
            get_ascend_device_type=lambda: "a5",
            AscendDeviceType=NS(A5="a5"),
            _EXTRA_CTX=self.ctx,
            get_moe_comm_type_for_layer=lambda ctx, name: ctx.comm,
            MoECommType=NS(ALLGATHER="ag"),
            SharedExpertParallelMode=NS(SEQUENCE_PARALLEL_SEDP="sedp"),
            SharedExpertMLPPath=NS(LINEAR_WRAPPER="linear"),
            has_lora=bool,
        )
        exec(compile("from __future__ import annotations\n" + ast.unparse(cls), str(path), "exec"), env)
        self.runner = env["AscendMoERunner"]()
        self.runner.moe_config = NS(is_sequence_parallel=True, tp_group=NS(world_size=2))
        self.shared = NS(
            multistream_overlap=True,
            parallel_mode=lambda: "sedp",
            _select_mlp_path=lambda: "linear",
            layer=NS(expert_gate=object()),
            lora_context=None,
            prepare_for_router_overlap=Mock(),
        )
        self.runner.ascend_shared_experts = self.shared
        self.x = NS(shape=(2048, 4096), ndim=2, dtype="bf16")
        self.prepared = NS(hidden_states=self.x, is_gathered=False)

    def test_deferred_input_is_not_prepared_twice(self):
        self.assertTrue(self.runner._defer_shared_gate_up(self.prepared))
        self.assertIsNone(self.runner._prepare_shared_for_router_overlap(self.prepared, object()))
        self.shared.prepare_for_router_overlap.assert_not_called()

    def test_other_modes_retain_router_overlap(self):
        for obj, field, value in (
            (self.x, "shape", (2047, 4096)),
            (self.prepared, "is_gathered", True),
            (self.ctx, "is_draft_model", True),
            (self.ctx, "comm", "mc2"),
            (self.shared, "lora_context", True),
            (self.shared, "_select_mlp_path", lambda: "int8"),
            (self.runner.moe_config.tp_group, "world_size", 8),
        ):
            old = getattr(obj, field)
            setattr(obj, field, value)
            event = object()
            self.runner._prepare_shared_for_router_overlap(self.prepared, event)
            self.shared.prepare_for_router_overlap.assert_called_once_with(self.prepared, event)
            self.shared.prepare_for_router_overlap.reset_mock()
            setattr(obj, field, old)


if __name__ == "__main__":
    unittest.main()

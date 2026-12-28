# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU policy and arithmetic tests without importing the NPU runtime."""

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "shared_progress_cpu", _ROOT / "vllm_ascend/ops/fused_moe/shared_progress.py"
)
module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(module)


class TestSharedProgress(unittest.TestCase):
    def test_decode_authority_and_fallback(self):
        for tokens in (1, 2, 3, 4):
            meta = types.SimpleNamespace(num_prefills=0, num_decode_tokens=tokens)
            nested = {"layer": meta}
            nested["cycle"] = nested
            self.assertTrue(module.is_small_pure_decode(nested))
        for meta in (
            None,
            {},
            types.SimpleNamespace(num_prefills=1, num_decode_tokens=0),
            types.SimpleNamespace(num_prefills=1, num_decode_tokens=1),
            types.SimpleNamespace(num_prefills=0, num_decode_tokens=0),
            types.SimpleNamespace(num_prefills=0, num_decode_tokens=5),
            types.SimpleNamespace(num_prefills=False, num_decode_tokens=1),
        ):
            self.assertFalse(module.is_small_pure_decode(meta))

    def test_optional_stage_event_keeps_mlp_arithmetic(self):
        source = (_ROOT / "vllm_ascend/ops/fused_moe/moe_mlp.py").read_text(encoding="utf-8")
        function = next(
            item
            for item in ast.parse(source).body
            if isinstance(item, ast.FunctionDef) and item.name == "apply_moe_mlp"
        )
        tree = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
            type_ignores=[],
        )
        ast.fix_missing_locations(tree)
        events = []
        namespace = {
            "maybe_record_event": lambda: events.append("stage") or "event",
            "_unified_apply_activation": lambda value, hidden, method: hidden + 3,
        }
        exec(compile(tree, "apply_moe_mlp", "exec"), namespace)
        value = types.SimpleNamespace(
            hidden_states=7, activation="test", quant=types.SimpleNamespace(is_quant=False), lora_context=None
        )
        for fused in (False, True):
            method = types.SimpleNamespace(
                supports_fused_activation=lambda activation, result=fused: result,
                apply_gmm1=lambda value: value.hidden_states * 2,
                apply_gmm1_act_quant=lambda value: (value.hidden_states * 2 + 3, None),
                apply_act_quant=lambda value, hidden: (hidden, None),
                apply_gmm2=lambda value, hidden, scale: hidden * 5,
            )
            events.clear()
            default = namespace["apply_moe_mlp"](value, method)
            independent = namespace["apply_moe_mlp"](value, method, record_stage_event=False)
            self.assertEqual(default, (85, "event"))
            self.assertEqual(independent, (85, None))
            self.assertEqual(events, ["stage"])

    def test_policy_rejects_unqualified_modes(self):
        ascend = types.SimpleNamespace(
            enable_independent_shared_expert=True, multistream_overlap_shared_expert=True, enable_shared_expert_dp=True
        )
        parallel = types.SimpleNamespace(
            tensor_parallel_size=4,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
        )
        config = types.SimpleNamespace(
            parallel_config=parallel, quant_config=None, speculative_config=None, lora_config=None
        )
        config.model_config = types.SimpleNamespace(hf_text_config=types.SimpleNamespace(model_type="qwen4_exp_text"))
        extra = types.SimpleNamespace(in_profile_run=False, is_draft_model=False)
        metadata = types.SimpleNamespace(num_prefills=0, num_decode_tokens=1)
        group = types.SimpleNamespace(world_size=4)
        method = type("MC2CommImpl", (), {})()
        method.moe_config = types.SimpleNamespace(is_sequence_parallel=True, ep_group=group, tp_group=group)
        method.lora_context = None
        quant_method = type("AscendUnquantizedFusedMoEMethod", (), {})()
        value = types.SimpleNamespace(
            lora_context=None,
            quant=types.SimpleNamespace(is_quant=False, dispatch_with_quant=False),
            hidden_states=types.SimpleNamespace(shape=(1, 64), dtype="torch.bfloat16"),
        )
        modules = {}

        def add(name, **attributes):
            item = types.ModuleType(name)
            item.__dict__.update(attributes)
            modules[name] = item

        add("vllm.config", get_current_vllm_config=lambda: config)
        add("vllm.forward_context", get_forward_context=lambda: types.SimpleNamespace(attn_metadata=metadata))
        add("vllm_ascend.ascend_config", get_ascend_config=lambda: ascend)
        add("vllm_ascend.ascend_forward_context", _EXTRA_CTX=extra)
        hardware = types.SimpleNamespace(A3="a3")
        add("vllm_ascend.device.device_config", get_ascend_device_type=lambda: hardware.A3)
        add("vllm_ascend.device.hardware", AscendDeviceType=hardware)
        with patch.dict(sys.modules, modules):
            self.assertTrue(module.can_advance_shared_independently(method, value, quant_method))
            for owner, name, replacement in (
                (ascend, "enable_independent_shared_expert", False),
                (ascend, "multistream_overlap_shared_expert", False),
                (ascend, "enable_shared_expert_dp", False),
                (parallel, "tensor_parallel_size", 2),
                (parallel, "data_parallel_size", 2),
                (parallel, "enable_eplb", True),
                (config, "speculative_config", object()),
                (config, "lora_config", object()),
                (value.quant, "is_quant", True),
                (config.model_config.hf_text_config, "model_type", "other_latent_moe"),
                (extra, "is_draft_model", True),
                (extra, "in_profile_run", True),
            ):
                previous = getattr(owner, name)
                setattr(owner, name, replacement)
                self.assertFalse(module.can_advance_shared_independently(method, value, quant_method), name)
                setattr(owner, name, previous)
            self.assertFalse(module.can_advance_shared_independently(method, value, None))


if __name__ == "__main__":
    unittest.main()

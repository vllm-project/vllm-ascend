# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Next target binding, routing and profiling ownership."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm_ascend.models.qwen4_exp.gdn import NextGDNPrefill, bind_fused_gdn_prefill
from vllm_ascend.ops.tilelang.gdn.specification import Specification

MODULE = "vllm_ascend.models.qwen4_exp.gdn."


def layer():
    return SimpleNamespace(
        num_k_heads=16,
        num_v_heads=48,
        tp_size=2,
        head_k_dim=128,
        head_v_dim=128,
        prefix="target.linear_attn",
        model_config=SimpleNamespace(enforce_eager=True),
        norm=SimpleNamespace(eps=1e-6, norm_before_gate=True, group_size=None, activation="sigmoid", weight="weight"),
    )


def public_function(name, namespace):
    # Run the real hook without importing the attention module's device kernels.
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/attention/gdn.py"
    tree = ast.parse(source.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


class TestNextGDNPrefill(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(backend="tilelang_fused", artifact_dir="bundle", fuse_norm=True)
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
        )

    def test_bind_only_eligible_target_instances(self):
        target, other, unsupported = layer(), layer(), layer()
        unsupported.num_v_heads = 32
        with patch(MODULE + "get_current_hardware_profile") as hardware, patch(MODULE + "NextGDNPrefill") as factory:
            hardware.return_value.supports.return_value = True
            bind_fused_gdn_prefill(
                [SimpleNamespace(linear_attn=target), SimpleNamespace(), SimpleNamespace(linear_attn=unsupported)],
                self.config,
                self.vllm_config,
            )
            factory.assert_called_once_with("bundle", True)
            self.assertIs(target._prefill_adapter, factory.return_value)
            self.assertFalse(hasattr(other, "_prefill_adapter"))
            self.assertFalse(hasattr(unsupported, "_prefill_adapter"))

    def test_disabled_modes_do_not_load_bundle(self):
        for mode in ("default", "graph", "pcp", "ubatch", "hardware"):
            self.setUp()
            target = layer()
            if mode == "default":
                self.config.backend = "auto"
            if mode == "graph":
                self.vllm_config.model_config.enforce_eager = False
            if mode == "pcp":
                self.vllm_config.parallel_config.prefill_context_parallel_size = 2
            if mode == "ubatch":
                self.vllm_config.parallel_config.use_ubatching = True
            with (
                patch(MODULE + "get_current_hardware_profile") as hardware,
                patch(MODULE + "NextGDNPrefill") as factory,
            ):
                hardware.return_value.supports.return_value = mode != "hardware"
                bind_fused_gdn_prefill([SimpleNamespace(linear_attn=target)], self.config, self.vllm_config)
                factory.assert_not_called()
                self.assertFalse(hasattr(target, "_prefill_adapter"))

    def test_same_stage_shares_adapter(self):
        a, b = layer(), layer()
        with patch(MODULE + "get_current_hardware_profile"), patch(MODULE + "NextGDNPrefill") as factory:
            bind_fused_gdn_prefill(
                [SimpleNamespace(linear_attn=a), SimpleNamespace(linear_attn=b)], self.config, self.vllm_config
            )
            factory.assert_called_once()
            self.assertIs(a._prefill_adapter, b._prefill_adapter)

    def adapter(self):
        with patch(MODULE + "load_specification", return_value=Specification()):
            return NextGDNPrefill("bundle", True)

    def test_pure_prefill_only(self):
        adapter, target = self.adapter(), layer()
        meta = SimpleNamespace(num_decodes=0, num_spec_decodes=0)
        self.assertTrue(adapter.can_run(target, {target.prefix: meta}, None))
        self.assertFalse(adapter.can_run(target, None, None))
        self.assertFalse(adapter.can_run(target, {target.prefix: meta}, object()))
        for field in ("num_decodes", "num_spec_decodes"):
            setattr(meta, field, 1)
            self.assertFalse(adapter.can_run(target, {target.prefix: meta}, None))
            setattr(meta, field, 0)
        target._ascend_internal_checkpoint_enabled = True
        self.assertFalse(adapter.can_run(target, {target.prefix: meta}, None))

    def test_norm_result_and_same_stream_launch(self):
        adapter, target = self.adapter(), layer()
        tensors = [SimpleNamespace(shape=(1, 65, 8, 128))] * 6
        with (
            patch(MODULE + "is_supported", return_value=(True, "supported")),
            patch(MODULE + "get_runtime", return_value=Mock(return_value=("out", "state"))) as runtime,
        ):
            for activation, fused in (("sigmoid", True), ("swish", False)):
                target.norm.activation = activation
                self.assertEqual(adapter.try_prefill(target, *tensors, "meta", "output", "z"), ("out", "state", fused))
                runtime.assert_called_with(fused, "bundle")
                self.assertTrue(runtime.return_value.call_args.kwargs["stream_ordered"])
                self.assertEqual(runtime.return_value.call_args.kwargs["weight"], "weight" if fused else None)

    def test_unsupported_inputs_do_not_launch(self):
        adapter = self.adapter()
        tensors = [SimpleNamespace(shape=(1, 65, 8, 128))] * 6
        with (
            patch(MODULE + "is_supported", return_value=(False, "state_contract")),
            patch(MODULE + "get_runtime") as rt,
        ):
            self.assertIsNone(adapter.try_prefill(layer(), *tensors, "meta", "output", "z"))
            rt.assert_not_called()

    def test_corrupt_bundle_is_not_silently_fallback(self):
        with (
            patch(MODULE + "load_specification", side_effect=ValueError("bad manifest")),
            self.assertRaisesRegex(ValueError, "bad manifest"),
        ):
            NextGDNPrefill("bad", True)

    def test_profile_uses_current_stream_and_public_dedup(self):
        adapter = self.adapter()
        with (
            patch(MODULE + "get_runtime") as rt,
            patch(
                "torch.npu", SimpleNamespace(current_stream=lambda device: SimpleNamespace(stream_id=7)), create=True
            ),
        ):
            hook = public_function("prepare_gdn_prefill_workspaces", {})
            hook(
                {
                    "a": SimpleNamespace(_prefill_adapter=adapter),
                    "b": SimpleNamespace(_prefill_adapter=adapter),
                    "default": SimpleNamespace(),
                },
                "npu:0",
            )
            rt.return_value.prepare_workspace.assert_called_once_with("npu:0", 7)

    def test_worker_profiles_both_budget_paths_inside_context(self):
        import sys
        import types
        from contextlib import contextmanager, nullcontext

        import torch

        source = Path(__file__).resolve().parents[4] / "vllm_ascend/worker/worker.py"
        tree = ast.parse(source.read_text())
        node = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "determine_available_memory"
        )
        node.decorator_list = []
        events = []
        profile = SimpleNamespace(
            before_profile=SimpleNamespace(torch_peak=0),
            after_profile=SimpleNamespace(free_memory=900),
            non_torch_increase=0,
            weights_memory=100,
            non_kv_cache_memory=170,
        )

        @contextmanager
        def memory_profile(*args, **kwargs):
            events.append("enter_memory")
            yield profile
            events.append("exit_memory")

        def prepare(layers, device):
            events.append("prepare")
            self.assertEqual(layers, {"layer": "sentinel"})
            self.assertEqual(device, "npu:0")

        fake_gdn = types.ModuleType("vllm_ascend.attention.gdn")
        fake_gdn.__dict__["prepare_gdn_prefill_workspaces"] = prepare
        namespace = dict(
            GiB_bytes=2**30,
            GiB=lambda n: n / 2**30,
            torch=torch,
            logger=Mock(),
            maybe_apply_startup_plan=lambda worker: None,
            set_current_vllm_config=lambda config: nullcontext(),
            envs=SimpleNamespace(VLLM_RANDOMIZE_DP_DUMMY_INPUTS=False),
            memory_profiling=memory_profile,
        )
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        worker = SimpleNamespace(
            device="npu:0",
            init_snapshot=SimpleNamespace(free_memory=1000),
            requested_memory=1000,
            cache_config=SimpleNamespace(kv_cache_memory_bytes=0),
            vllm_config=SimpleNamespace(
                attention_config=SimpleNamespace(hisparse_config=None),
                compilation_config=SimpleNamespace(static_forward_context={"layer": "sentinel"}),
            ),
            model_runner=SimpleNamespace(model_memory_usage=100, profile_run=lambda **kw: events.append("profile_run")),
            _scale_kv_cache_memory_for_multi_group=lambda n: n,
            _apply_kv_offload_decode_memory_constraints=lambda n: n,
            _apply_kvpp_memory_budget=lambda n: n,
        )
        with (
            patch.dict(sys.modules, {"vllm_ascend.attention.gdn": fake_gdn}),
            patch(
                "torch.npu", SimpleNamespace(memory_stats=lambda device: {"allocated_bytes.all.peak": 40}), create=True
            ),
        ):
            self.assertEqual(namespace["determine_available_memory"](worker), 830)
            self.assertEqual(worker._profiled_non_kv_memory, 170)
            self.assertEqual(events, ["enter_memory", "prepare", "profile_run", "exit_memory"])
            events.clear()
            worker.cache_config.kv_cache_memory_bytes = 123
            self.assertEqual(namespace["determine_available_memory"](worker), 123)
            self.assertEqual(events, ["prepare", "profile_run"])

    def test_profile_early_return_prepares_without_connector_or_kernel(self):
        import torch

        adapter = Mock()
        namespace = {
            "torch": torch,
            "AttentionMetadata": object,
            "get_forward_context": lambda: SimpleNamespace(attn_metadata=None),
        }
        core = public_function("_forward_core", namespace)
        core(SimpleNamespace(_prefill_adapter=adapter), SimpleNamespace(device="npu:0"), None, None, None)
        adapter.prepare_workspace.assert_called_once_with("npu:0")
        adapter.try_prefill.assert_not_called()
        core(SimpleNamespace(), SimpleNamespace(device="npu:0"), None, None, None)


if __name__ == "__main__":
    unittest.main()

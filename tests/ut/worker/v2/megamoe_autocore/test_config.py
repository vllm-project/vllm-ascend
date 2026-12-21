# SPDX-License-Identifier: Apache-2.0
"""Configuration and runner contract tests without importing vLLM or torch."""

import unittest
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

from vllm_ascend.worker.v2.megamoe_autocore.config import Config
from vllm_ascend.worker.v2.megamoe_autocore.controller import Controller


def make_runner():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=16,
            enable_expert_parallel=True,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            use_ubatching=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=True,
            eplb_config=SimpleNamespace(num_redundant_experts=32),
        ),
        vllm_config=SimpleNamespace(speculative_config=SimpleNamespace(method="dspark")),
        num_speculative_steps=3,
        adaptive_verification=None,
        lora_config=None,
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
        compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY")),
        ascend_config=SimpleNamespace(enable_force_eplb=False),
    )


class TestConfig(unittest.TestCase):
    def test_modes_and_starting_tier(self):
        self.assertEqual(Config.parse({}).mode, "off")
        for mode in ("off", "fixed", "shadow", "adaptive"):
            for fixed in (20, 24, 28):
                with self.subTest(mode=mode, fixed=fixed):
                    cfg = Config.parse(dict(mode=mode, fixed_cores=fixed))
                    self.assertEqual(cfg.mode, mode)
                    self.assertEqual(cfg.candidates, (20, 24, 28))
                    if mode != "off":
                        self.assertEqual(Controller(cfg).propose(), fixed if mode == "fixed" else 20)
        for raw in (False, None, "off", [], {"mode": False}, {"mode": True}, {"mode": "auto"}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                Config.parse(raw)

    def test_subset_and_input_ownership(self):
        for tiers in ([20], [20, 24], [20, 28], [20, 24, 28]):
            raw = dict(mode="fixed", candidates=list(tiers), fixed_cores=tiers[-1])
            cfg = Config.parse(raw)
            self.assertIsInstance(raw["candidates"], list)
            raw["candidates"].clear()
            self.assertEqual(cfg.candidates, tuple(tiers))
            with self.assertRaises(FrozenInstanceError):
                cfg.mode = "adaptive"

    def test_invalid_tiers_and_shape(self):
        cases = [dict(candidates=c) for c in ([], [24], [20, 22], [20, 24, 24], [20, 28, 24], [20, 24.0])] + [
            dict(fixed_cores=24, candidates=[20]),
            dict(initial_cores=28),
            dict(safe_cores=24),
            dict(fixed_cores=20.0),
            dict(scope="draft"),
            dict(require_low_latency=False),
            dict(ep_size=8),
            dict(requests_per_rank=48),
            dict(require_actual_rows=232),
            dict(verified_drafts_per_request=2),
            dict(requests_per_rank=32, verified_drafts_per_request=7),
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                Config.parse(dict(mode="adaptive", **overrides))

    def test_window_boundaries(self):
        # Two complete A/B/A passes consume exactly 60 slots with the default arms.
        cfg = Config.parse(dict(mode="adaptive", trial_budget_steps=60, min_kv_blocks=0))
        self.assertEqual(cfg.trial_budget_steps, 60)
        cases = [
            dict(trial_budget_steps=59),
            dict(trial_budget_period_steps=63),
            dict(confirmations=1),
            dict(confirmations=3),
            dict(commit_lead_steps=1),
            dict(commit_lead_steps=10),
            dict(slow_window_steps=7),
            dict(fast_window_steps=0),
            dict(transition_steps=-1),
            dict(min_residence_steps=False),
            dict(event_ring_size=5, lag=5),
            dict(lag=0),
            dict(min_relative_gain=0),
            dict(min_relative_gain=float("nan")),
            dict(max_aba_drift=1),
            dict(max_aba_drift=-0.1),
            dict(group_epoch=0),
            dict(min_free_mib=0),
            dict(min_kv_blocks=-1),
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                Config.parse(dict(mode="adaptive", **overrides))

    def test_calibration_json_and_evidence(self):
        calibration = dict(
            bucket="run:0",
            kv_mean=130000,
            route_skew=1.1,
            horizon=128,
            baseline_us={"20": 50000, "24": 48000, "28": 49000},
            wall20_us=51000,
            noise_p95=0.012,
            control_us=40,
            switch_us=75,
            trial_us=100,
        )
        cfg = Config.parse(dict(mode="adaptive", calibration=calibration))
        self.assertEqual(cfg.calibration.baseline_us[24], 48000)
        self.assertEqual(calibration["baseline_us"]["24"], 48000)
        for override in (
            dict(baseline_us={"20": 50000, "28": 49000}),
            dict(route_skew=0.9),
            dict(horizon=0),
            dict(control_us=-1),
            dict(noise_p95=float("inf")),
            dict(bucket=""),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                Config.parse(dict(mode="adaptive", calibration=calibration | override))

    def test_runner_contract(self):
        cfg = Config.parse(dict(mode="fixed"))
        cfg.check_runner(make_runner())
        for path, value in (
            ("parallel_config.data_parallel_size", 8),
            ("parallel_config.enable_expert_parallel", False),
            ("parallel_config.tensor_parallel_size", 2),
            ("parallel_config.pipeline_parallel_size", 2),
            ("parallel_config.prefill_context_parallel_size", 2),
            ("parallel_config.decode_context_parallel_size", 2),
            ("parallel_config.use_ubatching", True),
            ("parallel_config.enable_fault_tolerance", True),
            ("parallel_config.enable_eplb", False),
            ("parallel_config.eplb_config.num_redundant_experts", 0),
            ("ascend_config.enable_force_eplb", True),
            ("lora_config", object()),
            ("adaptive_verification", object()),
            ("compilation_config.cudagraph_mode.name", "FULL"),
            ("vllm_config.speculative_config", None),
            ("vllm_config.speculative_config.method", "eagle"),
            ("num_speculative_steps", 2),
            ("model_config.architecture", "DeepseekV3ForCausalLM"),
        ):
            with self.subTest(path=path):
                runner = make_runner()
                obj = runner
                *parents, leaf = path.split(".")
                for name in parents:
                    obj = getattr(obj, name)
                setattr(obj, leaf, value)
                with self.assertRaises(ValueError):
                    cfg.check_runner(runner)

    def test_forced_routing_requires_shared_prefix_recompute(self):
        cfg = Config.parse({"mode": "adaptive"})
        runner = make_runner()
        runner.ascend_config.enable_force_eplb = True
        runner.ascend_config.scheduler_config = SimpleNamespace(recompute_scheduler_enable=True)
        runner.vllm_config.cache_config = SimpleNamespace(enable_prefix_caching=True)
        runner.parallel_config.eplb_config.step_interval = 100000
        runner.parallel_config.eplb_config.use_async = True
        extra = {}
        runner.vllm_config.kv_transfer_config = SimpleNamespace(
            kv_role="kv_consumer", kv_connector="MooncakeConnectorV2", get_from_extra_config=extra.get
        )
        cfg.check_runner(runner)
        self.assertTrue(cfg.shared_prefix_benchmark(runner))
        extra["local_decode_benchmark"] = True
        with self.assertRaises(ValueError):
            cfg.check_runner(runner)
        runner.ascend_config.enable_force_eplb = False
        cfg.check_runner(runner)
        self.assertFalse(cfg.shared_prefix_benchmark(runner))
        extra["use_layerwise"] = True
        with self.assertRaises(ValueError):
            cfg.check_runner(runner)

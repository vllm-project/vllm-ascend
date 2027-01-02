# SPDX-License-Identifier: Apache-2.0
"""CPU-only DSpark registration and compile-argument checks."""

import importlib
import inspect
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from vllm.triton_utils import HAS_TRITON

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile

if HAS_TRITON:
    from vllm_ascend.ops.triton import dspark_request_warmup as ops

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


@skipUnless(HAS_TRITON, "Triton is required to inspect the kernel signatures")
class TestDSparkRequestWarmup(TestCase):
    def setUp(self):
        self.registry = make_registry()
        self.runner = SimpleNamespace(
            jit_warmup_registry=self.registry,
            supports_v2_triton_warmup=lambda: False,
            device=torch.device("cpu"),
            vocab_size=129280,
            dtype=torch.bfloat16,
            max_num_reqs=64,
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4")),
            speculative_config=SimpleNamespace(
                method="dspark", num_speculative_tokens=15, enable_adaptive_verification=True
            ),
            kv_block_zeroer=SimpleNamespace(
                _zeroers=[
                    SimpleNamespace(_meta=(None, None, None, 5, 1024, 46)),
                    SimpleNamespace(_meta=(None, None, None, 1, 32, 21)),
                    SimpleNamespace(_meta=None),
                ],
            ),
            block_tables=SimpleNamespace(num_kv_cache_groups=6),
            rejection_sampler=object(),
        )
        self.worker = SimpleNamespace(model_runner=self.runner)

    def register(self, device_type=AscendDeviceType.A5, auto=True):
        with (
            patch.object(kw, "get_current_hardware_profile", return_value=get_hardware_profile(device_type)),
            patch.object(kw, "find_spec", return_value=object() if auto else None),
        ):
            kw._register_dspark_request_warmup(self.worker)

    def test_scope(self):
        ops.register_dspark_request_kernels(self.runner)
        self.assertEqual(len(self.registry), 0)
        for device_type in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P):
            with self.subTest(device_type=device_type):
                self.register(device_type=device_type)
                self.assertEqual(len(self.registry), 0)
        self.runner.speculative_config.method = "ngram"
        self.register()
        self.assertEqual(len(self.registry), 0)

    def test_defer_to_generic_warmup(self):
        self.runner.supports_v2_triton_warmup = lambda: True
        self.register()
        self.assertEqual(len(self.registry), 0)

    def test_missing_runner_capability(self):
        del self.runner.supports_v2_triton_warmup
        self.register()
        self.assertEqual(len(self.registry), 0)

    def test_backend_without_block_auto(self):
        self.register(auto=False)
        self.assertEqual(len(self.registry), 0)

    def test_missing_block_tables(self):
        self.runner.block_tables = None
        self.register()
        self.assertEqual(len(self.registry), 0)

    def test_block_table_capacity(self):
        self.runner.max_num_reqs = 16
        self.register()
        entries = self.registry._registrations[ops._GATHER]
        self.assertEqual([args[0].grid for args, _ in entries], [(6, 16)])

    def test_block_table_too_small(self):
        self.runner.max_num_reqs = 15
        self.register()
        self.assertNotIn(ops._GATHER, self.registry._registrations)

    def test_gather_sliding_window(self):
        self.runner.block_tables.has_sliding_window_groups = True
        self.register()
        entries = self.registry._registrations[ops._GATHER]
        self.assertEqual(len(entries), 1)
        for args, _ in entries:
            inputs = ops._GATHER.warmup_inputs(args[0])
            self.assertTrue(inputs["MASK_SLIDING_WINDOW"])
            self.assertEqual(inputs["num_computed_tokens_ptr"].shape, (self.runner.max_num_reqs,))
            self.assertEqual(inputs["sliding_window_reach_ptr"].shape, (6,))

    def test_gather_without_sliding_window(self):
        self.runner.block_tables.has_sliding_window_groups = False
        self.register()
        entries = self.registry._registrations[ops._GATHER]
        self.assertEqual(len(entries), 1)
        for args, _ in entries:
            inputs = ops._GATHER.warmup_inputs(args[0])
            self.assertFalse(inputs["MASK_SLIDING_WINDOW"])
            self.assertIs(inputs["num_computed_tokens_ptr"], inputs["sliding_window_reach_ptr"])

    def test_disable(self):
        self.worker.vllm_config = SimpleNamespace(kernel_config=SimpleNamespace(enable_jit_warmup=False))
        kw.kernel_warmup(self.worker)
        self.assertEqual(len(self.registry), 0)

    def test_static(self):
        self.runner.speculative_config.enable_adaptive_verification = False
        self.register()
        self.assertEqual(len(self.registry), 4)
        self.assertNotIn(ops._GATHER, self.registry._registrations)

    def test_missing_components(self):
        self.runner.kv_block_zeroer = None
        self.runner.rejection_sampler = None
        self.register()
        self.assertEqual(len(self.registry), 1)

    def test_no_draft_sampler_signatures(self):
        self.register()
        entries = self.registry._registrations[ops._LOGITS]
        key = entries[0][0][0]
        for names in ([], ["draft_vocab_size", "draft_temp_ptr"]):
            with self.subTest(names=names), patch.object(ops._LOGITS.kernel, "arg_names", names):
                inputs = ops._LOGITS.warmup_inputs(key)
                self.assertFalse(inputs["HAS_DRAFT_LOGITS"])
                if names:
                    self.assertEqual(inputs["draft_vocab_size"], self.runner.vocab_size)
                    self.assertIs(inputs["draft_temp_ptr"], inputs["temp_ptr"])
                else:
                    self.assertNotIn("draft_vocab_size", inputs)
                    self.assertNotIn("draft_temp_ptr", inputs)

    def test_keys_and_compile_only(self):
        self.register()
        self.register()
        self.assertEqual(len(self.registry), 5)
        kv_grids = {args[0].grid for args, _ in self.registry._registrations[ops._KV]}
        self.assertEqual(kv_grids, {(2955, 46, 5), (2955, 21, 1)})
        keys = [args[0] for args, _ in self.registry._registrations[ops._LOGITS]]
        self.assertEqual({key.dtype for key in keys}, {torch.bfloat16, torch.float32})
        self.assertEqual({key.grid for key in keys}, {(16, 16)})
        with patch.object(kw, "HAS_TRITON", True):
            self.assertEqual(kw._prune_unlaunchable_registrations(self.registry), 0)
        for wrapper, count in [(ops._KV, 2), (ops._LOGITS, 2), (ops._GATHER, 1)]:
            self.assertFalse(wrapper.supports_parallel_compile)
            entries = self.registry._registrations[wrapper]
            self.assertEqual(len(entries), count)
            for args, kwargs in entries:
                (key,) = wrapper.get_warmup_keys(*args, **kwargs)
                with patch.object(wrapper.kernel, "warmup", return_value=None) as compile_only:
                    wrapper.compile(key)
                compile_only.assert_called_once()
                inputs = dict(compile_only.call_args.kwargs)
                self.assertEqual(inputs.pop("grid"), key.grid)
                self.assertGreater(key.grid[0], 1)
                self.assertEqual(inputs["BLOCK_SIZE"], key.tile)
                inputs.pop("has_auto_blockify_blacklist_op", None)
                inspect.signature(wrapper.kernel.fn).bind(**inputs)

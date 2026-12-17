# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.mtp_prefill import cache_only, prefill_scope


class TestMTPPrefill(unittest.TestCase):
    def setUp(self):
        self.batch = SimpleNamespace(
            num_reqs=2,
            num_draft_tokens=0,
            has_prefill=True,
            seq_lens_cpu_upper_bound=[4096, 127, 0],
            prefill_len_np=[8192, 128, 0],
            is_prefilling_np=[True, True, False],
        )
        self.config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
        )
        self.runner = SimpleNamespace(
            vllm_config=self.config,
            input_batch=self.batch,
            _eplb_dummy_run=False,
            dp_size=1,
            pcp_manager=None,
            use_dcp=False,
        )

    def test_intermediate_ignores_padding_and_restores_nested_scope(self):
        with prefill_scope(self.runner, eager=True, skip_sample=True):
            self.assertTrue(cache_only.get())
            with (
                self.assertRaisesRegex(RuntimeError, "sample"),
                prefill_scope(self.runner, eager=True, skip_sample=False),
            ):
                self.assertFalse(cache_only.get())
                raise RuntimeError("sample")
            self.assertTrue(cache_only.get())
        self.assertFalse(cache_only.get())

    def test_whole_batch_must_be_intermediate(self):
        for changes in (
            dict(num_reqs=0),
            dict(num_draft_tokens=1),
            dict(has_prefill=False),
            dict(is_prefilling_np=[True, False]),
            dict(prefill_len_np=[8192]),
            dict(seq_lens_cpu_upper_bound=[4096, 128]),
            dict(seq_lens_cpu_upper_bound=[4096, 129]),
            dict(seq_lens_cpu_upper_bound=[0, 127]),
        ):
            with (
                self.subTest(changes=changes),
                patch.multiple(self.batch, **changes),
                prefill_scope(self.runner, True, True),
            ):
                self.assertFalse(cache_only.get())

    def test_unsupported_execution(self):
        with prefill_scope(self.runner, eager=False, skip_sample=True):
            self.assertFalse(cache_only.get())
        for obj, field, value in (
            (self.runner, "input_batch", None),
            (self.runner, "_eplb_dummy_run", True),
            (self.runner, "dp_size", 2),
            (self.runner, "use_dcp", True),
            (self.runner, "pcp_manager", object()),
            (self.config, "kv_transfer_config", None),
            (self.config.parallel_config, "tensor_parallel_size", 2),
            (self.config.kv_transfer_config, "kv_role", "kv_consumer"),
            (self.config.kv_transfer_config, "kv_role", "kv_both"),
        ):
            with (
                self.subTest(field=field, value=value),
                patch.object(obj, field, value),
                prefill_scope(self.runner, True, True),
            ):
                self.assertFalse(cache_only.get())

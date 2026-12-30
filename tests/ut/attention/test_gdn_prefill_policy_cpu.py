# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location(
    "gdn_prefill_policy", Path(__file__).parents[3] / "vllm_ascend/attention/gdn_prefill_policy.py"
)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class TestPrefillPolicy(unittest.TestCase):
    def metadata(self, **kwargs):
        return SimpleNamespace(**dict(num_prefills=1, num_decode_tokens=0, num_actual_tokens=13080) | kwargs)

    def test_exact_prefill(self):
        self.assertTrue(policy.is_exact_prefill({"a": self.metadata(), "b": self.metadata()}, 13080))
        self.assertTrue(policy.is_exact_prefill(SimpleNamespace(common_metadata=self.metadata()), 13080))

    def test_fallback(self):
        for value in (
            None,
            {},
            self.metadata(num_decode_tokens=1),
            self.metadata(num_prefills=0),
            self.metadata(num_actual_tokens=13079),
            self.metadata(num_prefills=True),
        ):
            self.assertFalse(policy.is_exact_prefill(value, 13080))
        self.assertFalse(policy.is_exact_prefill([self.metadata(), self.metadata(num_prefills=2)], 13080))

    def test_cycles(self):
        value = [self.metadata()]
        value.append(value)
        self.assertTrue(policy.is_exact_prefill(value, 13080))


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/dflash_pd.py"
SPEC = importlib.util.spec_from_file_location("qwen4_dflash_pd_contract", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DFlashPDContractTest(unittest.TestCase):
    def config(self, target="qwen4_exp", consumer=True):
        return NS(
            model_config=NS(hf_config=NS(model_type=target)),
            speculative_config=NS(method="dflash"),
            kv_transfer_config=NS(is_kv_consumer=consumer),
        )

    def cache(self, transfer=False, zeroing=True, names=("draft.0", "draft.1")):
        return NS(
            kv_cache_groups=[
                NS(layer_names=["target.0"], enable_kv_transfer=True),
                NS(layer_names=names, enable_kv_transfer=transfer),
            ],
            needs_kv_cache_zeroing=zeroing,
        )

    def test_cold_private_groups_require_zeroing(self):
        MODULE.validate_qwen4_dflash_pd_cache(self.config(), self.cache(), {"draft.0", "draft.1"})
        with self.assertRaisesRegex(ValueError, "zeroing"):
            MODULE.validate_qwen4_dflash_pd_cache(self.config(), self.cache(zeroing=False), {"draft.0", "draft.1"})

    def test_rejects_unloaded_groups_claimed_as_transferable(self):
        with self.assertRaisesRegex(ValueError, "non-transferable"):
            MODULE.validate_qwen4_dflash_pd_cache(self.config(), self.cache(transfer=True), {"draft.0", "draft.1"})

    def test_requires_complete_independent_ownership(self):
        for names in ((), {"draft.2"}):
            with self.assertRaises(ValueError):
                MODULE.validate_qwen4_dflash_pd_cache(self.config(), self.cache(), names)
        with self.assertRaisesRegex(ValueError, "mix target"):
            MODULE.validate_qwen4_dflash_pd_cache(self.config(), self.cache(names=("draft.0", "target.1")), {"draft.0"})

    def test_other_models_and_prefill_roles_are_unchanged(self):
        MODULE.validate_qwen4_dflash_pd_cache(self.config(target="qwen3"), self.cache(transfer=True), ())
        MODULE.validate_qwen4_dflash_pd_cache(self.config(consumer=False), self.cache(transfer=True), ())
        config = self.config()
        config.kv_transfer_config = None
        MODULE.validate_qwen4_dflash_pd_cache(config, self.cache(transfer=True), ())


if __name__ == "__main__":
    unittest.main()

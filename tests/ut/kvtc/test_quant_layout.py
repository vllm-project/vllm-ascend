# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

from vllm_ascend.kvtc.quant_layout import PoolGeometry, checkpoint_layouts


class TestKVTCQuantLayout(unittest.TestCase):
    def setUp(self):
        # TP workers may retain different groups at the same target ratio.
        self.params = {"version": "v3-worker-quant"}
        for kind in ("keys", "values"):
            self.params[kind] = {
                f"tp_{rank}_pp_0": {
                    "mu": SimpleNamespace(shape=(64,)),
                    "basis": SimpleNamespace(shape=(64, 32)),
                    "quant": {"4": [(width, "int4")]},
                }
                for rank, width in enumerate((8, 24))
            }

    def layouts(self):
        return checkpoint_layouts(self.params, tp_size=2, k=64, block_size=16, kcr=4, vcr=4)

    def test_pool_budgets_for_largest_worker_including_quantization_metadata(self):
        layouts = self.layouts()
        geometry = PoolGeometry.calculate(
            capacity=8192,
            raw_block_bytes=4096,
            block_size=16,
            kcr=4,
            vcr=4,
            raw_ratio=0.5,
            quantized=True,
            layouts=layouts,
        )
        # Largest worker has 12 int4 payload bytes and 4 metadata bytes per token, per K/V.
        self.assertEqual(geometry.compressed_block_bytes, 16 * (12 + 4) * 2)
        self.assertEqual((geometry.max_comp_blocks, geometry.max_sink_blocks), (8, 1))

    def test_rejects_missing_rank_or_invalid_packing_before_allocating(self):
        item = self.params["values"].pop("tp_1_pp_0")
        with self.assertRaisesRegex(ValueError, "values/tp_1_pp_0"):
            self.layouts()
        self.params["values"]["tp_1_pp_0"] = item
        item["quant"]["4"] = [(10, "int4")]
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            self.layouts()

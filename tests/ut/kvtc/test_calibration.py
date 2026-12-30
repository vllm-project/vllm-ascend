# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.kvtc.calibration import KVCacheDumper
from vllm_ascend.kvtc.kvtc_calibration_data import fit_pca, load_tensor
from vllm_ascend.kvtc.kvtc_calibration_quant import assign_quantizations
from vllm_ascend.kvtc.quant_layout import build_quant_layout


class TestCalibration(unittest.TestCase):
    def test_dump_uses_live_slots_and_only_confirmed_tokens(self):
        tensor = torch.arange(16, dtype=torch.bfloat16).view(4, 2, 1, 2)
        expected = tensor[[2, 3, 0]].reshape(-1, 1, 2)[:5].clone()
        states = SimpleNamespace(
            req_id_to_index={"../request": 0}, num_computed_tokens=SimpleNamespace(gpu=torch.tensor([5]))
        )
        tables = SimpleNamespace(
            block_tables=[SimpleNamespace(gpu=torch.tensor([[1, 0]]))],
            num_blocks=SimpleNamespace(np=torch.tensor([[2]])),
        )
        group = SimpleNamespace(
            layer_names=["model.layers.0"], kv_cache_spec=SimpleNamespace(block_size=4, num_kv_heads=1, head_size=2)
        )
        config = SimpleNamespace(num_blocks=2, kv_cache_groups=[group])
        with tempfile.TemporaryDirectory() as path:
            dumper = KVCacheDumper(path)
            self.addCleanup(dumper.close)
            with (
                patch("vllm_ascend.kvtc.calibration.get_tensor_model_parallel_rank", return_value=1),
                patch("vllm_ascend.kvtc.calibration.get_pp_group", return_value=SimpleNamespace(rank_in_group=0)),
            ):
                dumper.dump_finished(
                    {"gone", "../request"}, states, tables, config, {"model.layers.0": (tensor, -tensor)}
                )
            tensor.zero_()
            dumper.close()
            for kind, ref in (("K", expected), ("V", -expected)):
                loaded, count = load_tensor(tuple(Path(path).glob(f"tp_1_pp_0/*-{kind}-layer_0.bin")))
                self.assertEqual(count, 5)
                torch.testing.assert_close(loaded[:, 0], ref)

    def test_fitted_basis_and_grouped_schema_stay_within_budget(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            samples = torch.randn(96, 4) @ torch.randn(4, 64)
            mean, basis = fit_pca(samples, 16, 2)
            projected = (samples - mean) @ basis
            torch.testing.assert_close(projected @ basis.T + mean, samples, atol=1e-4, rtol=1e-4)
            for ratio, schema in assign_quantizations(projected, 64, [4, 8]).items():
                layout = build_quant_layout(schema, block_size=16, basis_rank=16)
                self.assertLessEqual(layout.block_bytes, 16 * 64 * 2 // ratio)

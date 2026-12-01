# SPDX-License-Identifier: Apache-2.0
"""Numerical regression for the precision-gated indexer dequantization expression."""

import ast
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
CONVERTER = ROOT / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_heterogeneous.py"


def dequantize(quant, scale):
    tree = ast.parse(CONVERTER.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "canonical"
        and node.func.attr == "copy_"
    ]
    assert len(calls) == 1, "Update the test when indexer dequantization is moved"
    code = compile(ast.Expression(calls[0]), str(CONVERTER), "eval")
    canonical = torch.empty_like(quant, dtype=torch.bfloat16)
    eval(code, {"torch": torch, "quant": quant, "scale": scale, "canonical": canonical})
    return canonical


class TestIndexerDequantization(unittest.TestCase):
    def test_scale_rounding_matches_the_verified_pd_baseline(self):
        quant = torch.tensor([1, 3, 17, 63, 127, -127], dtype=torch.int8).view(1, 1, -1)
        scale = torch.tensor([1.00390625], dtype=torch.float16).view(1, 1, 1)
        expected = (quant.to(torch.bfloat16) * scale.to(torch.bfloat16)).to(torch.bfloat16)
        torch.testing.assert_close(dequantize(quant, scale).flatten(), expected, rtol=0, atol=0)

    def test_all_int8_values_and_fp16_scale_ranges(self):
        scale = torch.tensor(
            [0, 2**-24, 2**-14, 0.001003265380859375, 0.0313720703125, 1.00390625, 255.5, 65504],
            dtype=torch.float16,
        ).view(-1, 1, 1)
        quant = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8).view(1, 2, 128)
        quant = quant.expand(scale.shape[0], -1, -1).contiguous()
        original_quant, original_scale = quant.clone(), scale.clone()
        expected = (quant.to(torch.bfloat16) * scale.to(torch.bfloat16)).to(torch.bfloat16)
        actual = dequantize(quant, scale)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(quant, original_quant, rtol=0, atol=0)
        torch.testing.assert_close(scale, original_scale, rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()

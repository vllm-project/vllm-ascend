from unittest.mock import patch

import torch
import torch_npu

from tests.ut.base import TestBase
from vllm_ascend.quantization.quant_parser import (
    get_rollback_quant_type,
    parse_quant_moe_down_proj_params,
)


class TestGetRollbackQuantType(TestBase):
    def test_returns_down_proj_quant_type(self):
        config = {
            "model.layers.0.mlp.gate_proj": "W8A8_MXFP8",
            "model.layers.0.mlp.down_proj": "W4A4_MXFP4",
        }
        result = get_rollback_quant_type(config)
        self.assertEqual(result, "W4A4_MXFP4")

    def test_returns_default_when_no_down_proj(self):
        config = {"model.layers.0.mlp.gate_proj": "W4A8_MXFP"}
        result = get_rollback_quant_type(config)
        self.assertEqual(result, "W8A8_MXFP8")


class TestParseQuantMoeDownProjParams(TestBase):
    def test_w8a8_mxfp8_uses_rint_round_mode(self):
        act, weight, scale, per_token, round_mode = parse_quant_moe_down_proj_params("W8A8_MXFP8", "round")
        self.assertEqual(round_mode, "rint")

    def test_w4a4_quant_types_respect_parsed_round_mode(self):
        with (
            patch.object(torch_npu, "hifloat4_x2", torch.uint8, create=True),
            patch.object(torch_npu, "hifloat4_scale", torch.float32, create=True),
        ):
            for quant_type in ("W4A4_MXFP4", "W4A4_HIFP4"):
                with self.subTest(quant_type=quant_type):
                    act, weight, scale, per_token, round_mode = parse_quant_moe_down_proj_params(quant_type, "round")
                    self.assertEqual(round_mode, "round")
                    if quant_type != "W4A4_MXFP4":
                        self.assertIs(act, torch.uint8)
                        self.assertIs(weight, torch.uint8)
                        self.assertIs(scale, torch.float32)
                        self.assertIs(per_token, torch.float32)
            with self.assertRaises(KeyError):
                parse_quant_moe_down_proj_params("W4A4_HIF4", "round")

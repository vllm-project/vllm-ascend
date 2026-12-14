# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual decoder method without importing the NPU worker stack."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch


def decoder_forward():
    # Compile the production class node, not a copy of its control flow. Only
    # collaborators are stubbed; this keeps the test runnable on a CPU host.
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_qwen3_5.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendQwen3_5DecoderLayer")
    symbols = {
        "torch": torch,
        "Qwen3_5DecoderLayer": object,
        "Qwen3NextSparseMoeBlock": Mock,
        "sp_all_gather": Mock(side_effect=lambda x: x),
        "sp_reduce_scatter": Mock(side_effect=lambda x: x),
        "_sequence_parallel_dense_mlp_forward": Mock(),
        "maybe_fused_add_norm_quant": lambda x, r, norm, projection: norm(x, r),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), symbols)
    return symbols["AscendQwen3_5DecoderLayer"].forward


class TestDecoderFusedMoE(unittest.TestCase):
    def setUp(self):
        self.forward = decoder_forward()
        self.x = torch.ones(4, 8)
        self.residual = torch.full_like(self.x, 2)
        self.layer = NS(
            layer_type="linear_attention",
            layer_scale=False,
            use_attn_reduce_scatter_for_moe=False,
            input_layernorm=Mock(side_effect=lambda x, r: (x, r)),
            linear_attn=Mock(side_effect=lambda hidden_states: hidden_states * 3),
            self_attn=Mock(side_effect=lambda hidden_states, positions: hidden_states * 3),
            post_attention_layernorm=Mock(side_effect=lambda x, r: (x + 1, r + 1)),
            mlp=Mock(side_effect=lambda x, **kwargs: x * 5),
        )

    def run_layer(self):
        return self.forward(self.layer, self.x, self.residual, torch.arange(4))

    def test_both_attention_kinds_bypass_original_norm_and_moe(self):
        for kind in ("linear_attention", "full_attention"):
            with self.subTest(kind=kind):
                self.layer.layer_type = kind
                adapter = Mock(return_value=(self.x * 7, self.residual * 9))
                adapter.can_run.return_value = True
                self.layer._qwen_moe_adapter = adapter
                y, residual = self.run_layer()
                torch.testing.assert_close(y, self.x * 7)
                torch.testing.assert_close(residual, self.residual * 9)
                self.layer.post_attention_layernorm.assert_not_called()
                self.layer.mlp.assert_not_called()
                adapter.assert_called_once()
                torch.testing.assert_close(adapter.call_args.args[0], self.x * 3)

    def test_auto_fallback_runs_original_chain_once(self):
        adapter = Mock()
        adapter.can_run.return_value = False
        self.layer._qwen_moe_adapter = adapter
        y, residual = self.run_layer()
        torch.testing.assert_close(y, (self.x * 3 + 1) * 5)
        torch.testing.assert_close(residual, self.residual + 1)
        self.layer.post_attention_layernorm.assert_called_once()
        self.layer.mlp.assert_called_once()
        adapter.assert_not_called()

    def test_no_adapter_keeps_sp_keyword(self):
        self.layer.use_attn_reduce_scatter_for_moe = True
        self.run_layer()
        self.assertTrue(self.layer.mlp.call_args.kwargs["already_sequence_parallel"])

    def test_layer_scales_surround_fused_boundary(self):
        self.layer.layer_scale = True
        self.layer.attn_layer_scale = torch.ones(8)
        self.layer.ffn_layer_scale = torch.ones(8)
        adapter = Mock(return_value=(self.x * 7, self.residual))
        adapter.can_run.return_value = True
        self.layer._qwen_moe_adapter = adapter
        y, _ = self.run_layer()
        torch.testing.assert_close(adapter.call_args.args[0], self.x * 6)
        torch.testing.assert_close(y, self.x * 14)

    def test_submitted_fused_failure_does_not_execute_fallback(self):
        adapter = Mock(side_effect=RuntimeError("submitted"))
        adapter.can_run.return_value = True
        self.layer._qwen_moe_adapter = adapter
        with self.assertRaisesRegex(RuntimeError, "submitted"):
            self.run_layer()
        self.layer.post_attention_layernorm.assert_not_called()
        self.layer.mlp.assert_not_called()


if __name__ == "__main__":
    unittest.main()

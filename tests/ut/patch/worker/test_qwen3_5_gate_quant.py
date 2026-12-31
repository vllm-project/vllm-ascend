# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kInt8StaticTensorSym

from vllm_ascend.ops.triton.activation import sigmoid_mul_dynamic_quant as gate_quant
from vllm_ascend.patch.worker import patch_qwen3_5 as qwen
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


class TestQwenGateQuant(TestCase):
    def setUp(self):
        runtime = patch.multiple(
            qwen, HAS_TRITON=True, gate_quant=gate_quant, envs=SimpleNamespace(VLLM_BATCH_INVARIANT=False), create=True
        )
        runtime.start()
        self.addCleanup(runtime.stop)
        self.proj = object.__new__(qwen.AscendRowParallelLinear)
        torch.nn.Module.__init__(self.proj)
        self.proj.custom_op = None
        self.proj.input_is_parallel = True
        self.proj.input_size_per_partition = 4096
        self.proj.params_dtype = torch.bfloat16
        self.scheme = SimpleNamespace(input_quant_key=lambda: kInt8DynamicTokenSym)
        self.proj.quant_method = SimpleNamespace(quant_method=self.scheme)

    def _init_layer(self, attn):
        with (
            patch.object(qwen, "_QWEN3_5_LAYER_ORIGINAL_INIT"),
            patch.object(qwen, "enable_dense_sp", return_value=False),
            patch.object(gate_quant, "register_sigmoid_mul_dynamic_quant_warmup") as register,
        ):
            qwen._qwen3_5_decoder_layer_init_with_dense_sp(SimpleNamespace(self_attn=attn), None, "full_attention")
        return register

    def test_incompatible_projections(self):
        for owner, field, value in (
            (self.proj, "custom_op", object()),
            (self.proj, "input_is_parallel", False),
            (self.proj, "requires_unquantized_input", True),
            (self.proj, "input_size_per_partition", 8192),
            (self.proj, "params_dtype", torch.float16),
            (self.scheme, "input_quant_key", lambda: kInt8StaticTensorSym),
            (qwen.envs, "VLLM_BATCH_INVARIANT", True),
            (qwen, "HAS_TRITON", False),
        ):
            with self.subTest(field=field), patch.object(owner, field, value, create=True):
                attn = SimpleNamespace(o_proj=self.proj, attn_output_gate=True)
                self._init_layer(attn).assert_not_called()
                self.assertFalse(hasattr(attn, "_ascend_gate_quant_width"))

    def test_full_attention_projects_prequantized_or_eager_input(self):
        x = torch.randn(2, 4096, dtype=torch.bfloat16)
        gate = torch.randn_like(x)
        qkv = torch.empty(2, 8704, dtype=x.dtype)
        attn = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen3_5_text", rms_norm_eps=1e-6),
            rotary_emb=SimpleNamespace(
                cos_sin_cache=x, rotary_dim=64, mrope_section=[11, 11, 10], mrope_interleaved=True
            ),
            qkv_proj=lambda _: (qkv, None),
            q_norm=SimpleNamespace(weight=x[0, :256]),
            k_norm=SimpleNamespace(weight=x[0, :256]),
            num_heads=16,
            num_kv_heads=1,
            head_dim=256,
            attn_output_gate=True,
            attn=Mock(layer_name="model.layers.3", return_value=x),
            o_proj=self.proj,
        )
        codes, scales = torch.ones_like(x, dtype=torch.int8), torch.ones(2)
        with (
            patch.object(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", create=True) as split,
            patch.object(torch.ops.vllm, "triton_sigmoid_mul_dynamic_quant", create=True) as fused,
            patch.object(gate_quant, "supports_sigmoid_mul_dynamic_quant", return_value=True) as supported,
            patch.object(self.proj, "forward", side_effect=lambda value: (value, None)),
        ):
            split.return_value = (None, None, None, gate)
            fused.return_value = (codes, scales)
            forward = qwen.AscendQwen3NextAttention.forward
            # A shared forward without registered warmup must keep the eager path.
            torch.testing.assert_close(forward(attn, torch.arange(2), x), x * torch.sigmoid(gate))
            fused.assert_not_called()

            self._init_layer(attn).assert_called_once_with(4096)
            prepared = forward(attn, torch.arange(2), x)
            self.assertIsInstance(prepared, PreparedLinearInput)
            self.assertIs(prepared.quantized, codes)
            self.assertIs(prepared.scale, scales)
            self.assertEqual(prepared.output_dtype, x.dtype)
            with patch.object(self.proj, "requires_unquantized_input", True, create=True):
                torch.testing.assert_close(forward(attn, torch.arange(2), x), x * torch.sigmoid(gate))
            supported.return_value = False
            torch.testing.assert_close(forward(attn, torch.arange(2), x), x * torch.sigmoid(gate))
            fused.assert_called_once_with(x, gate)

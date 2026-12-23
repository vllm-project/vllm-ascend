#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from unittest.mock import MagicMock, Mock, patch

import torch
import torch.nn as nn
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from tests.ut.base import TestBase
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEMxfpParams, MoEQuantParams
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.quantization.methods.w4a4.w4a4_hif4 import (
    AscendW4A4HiF4DynamicFusedMoEMethod,
    AscendW4A4HiF4DynamicLinearMethod,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import HIFLOAT4_SCALE_DTYPE, HIFLOAT4_X2_DTYPE

MOE_MLP = "vllm_ascend.ops.fused_moe.moe_mlp"
HIF4_MODULE = "vllm_ascend.quantization.methods.w4a4.w4a4_hif4"
# npu_swiglu_hi_f4_quant / the delivered quant op both use a fixed 64-element
# block, which is what the scheme requires of the checkpoint group size.
HIF4_MOE_GROUP_SIZE = 64


class TestAscendW4A4HiF4LinearMethod(TestBase):
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_hif4.ensure_hif4_linear_available")
    def setUp(self, mock_ensure):
        mock_ensure.return_value = None
        self.scheme = AscendW4A4HiF4DynamicLinearMethod()

    def test_get_weight_various_input_sizes(self):
        for input_size in [64, 128, 256, 512]:
            result = self.scheme.get_weight(input_size, 128, torch.bfloat16)
            self.assertEqual(result["weight"].shape, (128, input_size // 2))
            self.assertEqual(result["weight"].dtype, torch.uint8)

    def test_get_pergroup_param_based_on_group_size(self):
        group_sizes = [32, 64]
        for gs in group_sizes:
            self.scheme.group_size = gs
            result = self.scheme.get_pergroup_param(256, 128, torch.bfloat16)
            self.assertEqual(result["weight_scale"].shape, (128, 256 // gs))
            # HiFloat4 scale is float32, unlike the MXFP4 uint8 (e8m0) scale.
            self.assertEqual(result["weight_scale"].dtype, torch.float32)

    def test_process_weights_after_loading_transposes_without_align_dim(self):
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randint(0, 255, (128, 64), dtype=torch.uint8), requires_grad=False)
        layer.weight_scale = nn.Parameter(torch.rand(128, 2, dtype=torch.float32), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        # weight: (output_size, input_size // 2) -> (input_size // 2, output_size)
        self.assertEqual(layer.weight.shape, (64, 128))
        # scale: (n, k_blocks) -> (k_blocks, n, 1). Both stay transposed views so
        # aclnnQuantMatmulV5 reads x2's last dim as the logical n and the stride
        # check sees the same transposed layout on the scale (no MXFP4 ALIGN 2).
        self.assertEqual(layer.weight_scale.shape, (2, 128, 1))
        self.assertEqual(layer.weight_scale.dtype, torch.float32)

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_hif4.torch_npu")
    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_hif4.hif4_dynamic_quant")
    def test_apply_3d_input(self, mock_hif4_quant, mock_npu):
        mock_hif4_quant.return_value = (
            torch.randint(0, 255, (32, 128), dtype=torch.uint8),
            torch.rand(32, 8, 1, dtype=torch.float32),
        )
        mock_npu.npu_quant_matmul.return_value = torch.randn(32, 1, 128)
        layer = MagicMock()
        layer.weight = MagicMock(data=torch.randint(0, 255, (64, 128), dtype=torch.uint8))
        layer.weight_scale = MagicMock(data=torch.rand(8, 128, dtype=torch.float32))
        x = torch.randn(32, 1, 256, dtype=torch.bfloat16)
        with patch.object(self.scheme, "group_size", 32):
            output = self.scheme.apply(layer, x)
        self.assertEqual(output.shape[0], 32)

        # activation is dynamically quantized by the delivered cann_ops_nn op
        # (torch_npu's npu_dynamic_hi_f4_quant cannot allocate its hifloat4 /
        # hifloat4_scale outputs in this torch build); it returns the trailing-1
        # float32 scale directly
        quant_args, quant_kwargs = mock_hif4_quant.call_args
        self.assertEqual(quant_args[0].shape, (32, 256))
        self.assertEqual(quant_args[0].dtype, torch.bfloat16)
        self.assertEqual(quant_kwargs["axis"], -1)
        # quantized matmul is dispatched with the hi_f4 dtype labels, the
        # float32 scale dtype and the trailing-1 per-token scale
        _, matmul_kwargs = mock_npu.npu_quant_matmul.call_args
        self.assertEqual(matmul_kwargs["x1_dtype"], HIFLOAT4_X2_DTYPE)
        self.assertEqual(matmul_kwargs["x2_dtype"], HIFLOAT4_X2_DTYPE)
        self.assertEqual(matmul_kwargs["scale_dtype"], HIFLOAT4_SCALE_DTYPE)
        self.assertEqual(matmul_kwargs["pertoken_scale_dtype"], HIFLOAT4_SCALE_DTYPE)
        self.assertEqual(tuple(matmul_kwargs["pertoken_scale"].shape), (32, 8, 1))
        self.assertEqual(matmul_kwargs["group_sizes"], [1, 1, 32])
        self.assertEqual(matmul_kwargs["output_dtype"], torch.bfloat16)


class TestAscendW4A4HiF4MoEMethod(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 256

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_hif4.ensure_hif4_moe_available")
    def setUp(self, mock_ensure):
        mock_ensure.return_value = None
        self.scheme = AscendW4A4HiF4DynamicFusedMoEMethod()

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_hif4.ensure_hif4_moe_available")
    def test_init_ignores_checkpoint_group_size(self, mock_ensure):
        # npu_swiglu_hi_f4_quant quantizes with a fixed 64 block, so the scheme
        # pins 64 even when a mixed checkpoint (HiFloat4 main model + MXFP MTP)
        # carries the MXFP value in the checkpoint-wide "group_size".
        self.assertEqual(AscendW4A4HiF4DynamicFusedMoEMethod().group_size, 64)

    def test_get_weight_static_method(self):
        result = self.scheme.get_weight(self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16)
        self.assertEqual(result["w13_weight"].dtype, torch.uint8)
        self.assertEqual(result["w2_weight"].dtype, torch.uint8)
        self.assertEqual(
            result["w13_weight"].shape, (self.num_experts, 2 * self.intermediate_size, self.hidden_size // 2)
        )
        self.assertEqual(result["w2_weight"].shape, (self.num_experts, self.hidden_size, self.intermediate_size // 2))

    def test_get_dynamic_quant_param_uses_float32_scale(self):
        result = self.scheme.get_dynamic_quant_param(
            self.num_experts, self.intermediate_size, self.hidden_size, torch.bfloat16
        )
        # HiFloat4 scale is float32 (vs the MXFP4 uint8 e8m0 scale) with
        # group_size fixed at 64.
        self.assertEqual(
            result["w13_weight_scale"].shape,
            (self.num_experts, 2 * self.intermediate_size, self.hidden_size // 64),
        )
        self.assertEqual(
            result["w2_weight_scale"].shape, (self.num_experts, self.hidden_size, self.intermediate_size // 64)
        )
        self.assertEqual(result["w13_weight_scale"].dtype, torch.float32)
        self.assertEqual(result["w2_weight_scale"].dtype, torch.float32)

    def test_process_weights_repacks_weights_and_appends_tail_dim(self):
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 512, 64), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(torch.rand(8, 512, 2, dtype=torch.float32), requires_grad=False)
        layer.w2_weight_scale = nn.Parameter(torch.rand(8, 128, 4, dtype=torch.float32), requires_grad=False)
        self.scheme.process_weights_after_loading(layer)
        # weight: (E, N, K/2) is repacked to (E, K, N/2) for the grouped-matmul
        # layout: one code per byte along K, N packed (logical n = 2 * dim2)
        self.assertEqual(layer.w13_weight.shape, (8, 128, 256))
        self.assertEqual(layer.w2_weight.shape, (8, 256, 64))
        # scale: (E, N, K/64) -> (E, K/64, N, 1); unlike MXFP4 there is no
        # ALIGN trailing dim of 2, only the trailing 1 expected by the kernel.
        self.assertEqual(layer.w13_weight_scale.shape, (8, 2, 512, 1))
        self.assertEqual(layer.w2_weight_scale.shape, (8, 4, 128, 1))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)

    def test_repack_moves_packing_axis_from_k_to_n(self):
        from vllm_ascend.quantization.methods.w4a4.w4a4_hif4 import _repack_hif4_moe_weight

        # (E=1, N=2, K/2=2); each byte packs a k pair, low nibble = even k.
        # n0 row codes: k=[1,2,3,4]; n1 row codes: k=[7,8,5,6]
        weight = torch.tensor([[[0x21, 0x43], [0x87, 0x65]]], dtype=torch.uint8)
        repacked = _repack_hif4_moe_weight(weight)
        # K-major (1, K=4, N/2): each byte packs the n pair (n0 low, n1 high)
        self.assertEqual(repacked.shape, (1, 4, 1))
        self.assertEqual(repacked[0, :, 0].tolist(), [0x71, 0x82, 0x53, 0x64])

    def test_repack_matches_the_shift_reference_on_random_bytes(self):
        """The nibble arithmetic must reproduce the shifted reference exactly.

        The reference below is the original formulation (``>> 4`` / ``<< 4``).
        CANN 9.3.0 on the simulated SoC ships no ``aclnnLeftShifts`` kernel, so
        the shipped code spells the same bits as ``/ 16`` and ``* 16``; this
        test is what keeps the two spellings from drifting apart.
        """
        from vllm_ascend.quantization.methods.w4a4.w4a4_hif4 import _repack_hif4_moe_weight

        torch.manual_seed(0)
        e_num, n_size, k_half = 3, 6, 4
        weight = torch.randint(0, 256, (e_num, n_size, k_half), dtype=torch.uint8)

        expected = torch.empty(e_num, k_half * 2, n_size // 2, dtype=torch.uint8)
        for e in range(e_num):
            w = weight[e]
            codes = torch.stack((w & 0x0F, w >> 4), dim=-1).reshape(n_size, k_half * 2)
            codes = codes.transpose(0, 1)
            expected[e] = codes[..., 0::2] | (codes[..., 1::2] << 4)

        repacked = _repack_hif4_moe_weight(weight)
        torch.testing.assert_close(repacked, expected, rtol=0, atol=0)

    @patch("vllm_ascend.quantization.methods.w4a4.w4a4_hif4._EXTRA_CTX")
    def test_apply_full_params(self, mock_ctx):
        tokens = 4
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.randint(0, 255, (8, 64, 512), dtype=torch.uint8), requires_grad=False)
        layer.w2_weight = nn.Parameter(torch.randint(0, 255, (8, 128, 128), dtype=torch.uint8), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(torch.rand(8, 2, 512, 1, dtype=torch.float32), requires_grad=False)
        layer.w2_weight_scale = nn.Parameter(torch.rand(8, 4, 128, 1, dtype=torch.float32), requires_grad=False)
        layer.activation = "silu"
        layer.ascend_pertoken_scale = torch.randn(tokens)
        layer.apply_router_weight_on_input = True
        layer.ascend_expert_map = None
        layer.global_redundant_expert_num = 0
        layer.log2phy = None
        layer.ascend_mc2_mask = None
        x = torch.randn(tokens, self.hidden_size, dtype=torch.bfloat16)
        topk_weights = torch.randn(tokens, 2)
        topk_ids = torch.randint(0, self.num_experts, (tokens, 2))
        mock_comm = Mock()
        mock_comm.fused_experts.return_value = torch.randn(tokens, self.hidden_size)
        mock_ctx.moe_comm_method = mock_comm
        mock_ctx.moe_comm_type = Mock()
        self.scheme.apply(
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        mock_comm.fused_experts.assert_called_once()
        # regression: the scheme must hand itself over as quant_method; without
        # it the MLP stage falls back to MoECommMethod._apply_mlp, which only
        # legacy 310P comm methods override (NotImplementedError on forward)
        self.assertIs(mock_comm.fused_experts.call_args.kwargs["quant_method"], self.scheme)
        # the fused-experts input carries the HiFloat4 dtypes so the MLP path
        # runs the explicit quant -> gmm1 -> swiglu -> gmm2
        fused_experts_input = mock_comm.fused_experts.call_args.kwargs["fused_experts_input"]
        self.assertEqual(fused_experts_input.quant.quant_type.name, "W4A4HIF4")
        self.assertTrue(fused_experts_input.quant.is_mxfp)
        self.assertEqual(fused_experts_input.quant.mxfp.act_quant_type, HIFLOAT4_X2_DTYPE)
        self.assertEqual(fused_experts_input.quant.mxfp.weight_quant_type, HIFLOAT4_X2_DTYPE)
        self.assertEqual(fused_experts_input.quant.mxfp.scale_dtype, HIFLOAT4_SCALE_DTYPE)
        self.assertEqual(fused_experts_input.quant.mxfp.per_token_scale_dtype, HIFLOAT4_SCALE_DTYPE)


def _hif4_mlp_compute_input(
    *,
    hidden_states: torch.Tensor,
    dynamic_scale: torch.Tensor | None = None,
    use_bf16: bool = True,
    activation: MoEActivation = MoEActivation.SILU,
    activation_situ_beta: float | None = None,
    activation_situ_linear_beta: float | None = None,
) -> MoEMlpComputeInput:
    """Build the MLP-stage input the hif4 gmm hooks read.

    Mirrors what ``build_mlp_compute_input`` hands the hooks: the packed
    weights with their float32 scales, the HiFloat4 dtype labels and one group
    per expert.
    """
    experts, hidden, inter = 8, 128, 256
    return MoEMlpComputeInput(
        hidden_states=hidden_states,
        group_list=torch.arange(experts + 1, dtype=torch.int64),
        group_list_type=1,
        dynamic_scale=dynamic_scale,
        topk_scales=None,
        weights=MoEWeights(
            w1=torch.randint(0, 255, (experts, hidden, inter), dtype=torch.uint8),
            w2=torch.randint(0, 255, (experts, inter, hidden // 2), dtype=torch.uint8),
            w1_scale=torch.rand(experts, hidden // HIF4_MOE_GROUP_SIZE, 2 * inter, 1, dtype=torch.float32),
            w2_scale=torch.rand(experts, inter // HIF4_MOE_GROUP_SIZE, hidden, 1, dtype=torch.float32),
        ),
        quant=MoEQuantParams(
            quant_type=QuantType.W4A4HIF4,
            mxfp=MoEMxfpParams(
                act_quant_type=HIFLOAT4_X2_DTYPE,
                weight_quant_type=HIFLOAT4_X2_DTYPE,
                scale_dtype=HIFLOAT4_SCALE_DTYPE,
                per_token_scale_dtype=HIFLOAT4_SCALE_DTYPE,
                use_bf16=use_bf16,
            ),
        ),
        fusion=False,
        activation=activation,
        activation_situ_beta=activation_situ_beta,
        activation_situ_linear_beta=activation_situ_linear_beta,
    )


class TestAscendW4A4HiF4MoEMlpHooks(TestBase):
    """The MLP stage drives quant methods through gmm hooks.

    HiFloat4 re-expresses the monolithic hif4 MLP as ``apply_gmm1_act_quant`` +
    ``apply_gmm2``, so these cases pin what the fused-experts caller depends
    on: the MLP stage hands back the ``(hidden_states, before_gmm2_evt)`` pair
    (a bare tensor would raise "too many values to unpack" at the call site),
    and a uint8 payload coming from a comm-quantizing dispatcher never leaks
    into the grouped-matmul output dtype (aclnnGroupedMatmulV4 rejects a uint8
    output for hifloat4 inputs).
    """

    def setUp(self):
        # The hooks read only the payload, the weights and the class-level
        # activation/group settings, so the scheme is built without the vLLM
        # config plumbing that __init__ needs.
        self.scheme = AscendW4A4HiF4DynamicFusedMoEMethod.__new__(AscendW4A4HiF4DynamicFusedMoEMethod)
        self.scheme.group_size = HIF4_MOE_GROUP_SIZE

    @patch(f"{HIF4_MODULE}.torch_npu")
    def test_gmm2_rejects_missing_requant_scale(self, mock_npu):
        payload = torch.zeros(4, 64, dtype=torch.uint8)
        mlp_compute_input = _hif4_mlp_compute_input(hidden_states=payload)
        with self.assertRaisesRegex(ValueError, "requires the swiglu requant scale"):
            self.scheme.apply_gmm2(mlp_compute_input, payload, None)
        mock_npu.npu_grouped_matmul.assert_not_called()

    def test_silu_is_the_fused_activation(self):
        # silu must take apply_gmm1_act_quant: the split route would run SwiGLU
        # twice, once generically and once inside npu_swiglu_hi_f4_quant.
        self.assertTrue(self.scheme.supports_fused_activation(MoEActivation.SILU))
        self.assertFalse(self.scheme.supports_fused_activation(MoEActivation.GELU))

    def test_situ_takes_the_generic_activation_path(self):
        # The delivered situ ops quantize to MXFP only, so no hifloat4 variant
        # exists: SiTU must split into apply_gmm1 -> generic activation ->
        # apply_act_quant instead of the SwiGLU fused hook.
        self.assertFalse(self.scheme.supports_fused_activation(MoEActivation.SITU))

    @patch(f"{HIF4_MODULE}.hif4_swiglu_quant")
    @patch(f"{MOE_MLP}._apply_situ")
    @patch(f"{HIF4_MODULE}.torch_npu")
    @patch(f"{HIF4_MODULE}.hif4_dynamic_quant")
    @patch(f"{HIF4_MODULE}.dispose_tensor")
    def test_generic_situ_path_activates_then_requantizes(
        self, mock_dispose, mock_hif4_quant, mock_npu, mock_situ, mock_swiglu
    ):
        tokens, hidden, inter = 4, 128, 256
        gmm1_out = torch.randn(tokens, 2 * inter, dtype=torch.bfloat16)
        activated = torch.randn(tokens, inter, dtype=torch.bfloat16)
        gmm2_out = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        mock_npu.npu_grouped_matmul.side_effect = [[gmm1_out], [gmm2_out]]
        mock_situ.return_value = activated
        input_scale = torch.rand(tokens, hidden // HIF4_MOE_GROUP_SIZE, 1, dtype=torch.float32)
        act_scale = torch.rand(tokens, inter // HIF4_MOE_GROUP_SIZE, 1, dtype=torch.float32)
        mock_hif4_quant.side_effect = [
            (torch.randint(0, 255, (tokens, hidden // 2), dtype=torch.uint8), input_scale),
            (torch.randint(0, 255, (tokens, inter // 2), dtype=torch.uint8), act_scale),
        ]
        mlp_compute_input = _hif4_mlp_compute_input(
            hidden_states=torch.randn(tokens, hidden, dtype=torch.bfloat16),
            activation=MoEActivation.SITU,
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
        )

        with patch(f"{MOE_MLP}.maybe_record_event", return_value="before_gmm2_evt"):
            hidden_states, before_gmm2_evt = apply_moe_mlp(mlp_compute_input, self.scheme)

        self.assertEqual(before_gmm2_evt, "before_gmm2_evt")
        self.assertIs(hidden_states, gmm2_out)
        # the checkpoint's SiTU parameters reach the activation, applied to the
        # gate/up gmm output
        situ_args, situ_kwargs = mock_situ.call_args
        self.assertIs(situ_args[0], gmm1_out)
        self.assertEqual(situ_kwargs["beta"], 4.0)
        self.assertEqual(situ_kwargs["linear_beta"], 25.0)
        # SwiGLU must not run: the generic path owns the activation
        mock_swiglu.assert_not_called()
        # two distinct HiFloat4 requants: the MLP input and the SiTU output
        self.assertEqual(mock_hif4_quant.call_count, 2)
        self.assertIs(mock_hif4_quant.call_args_list[1].args[0], activated)
        self.assertEqual(mock_hif4_quant.call_args_list[1].kwargs["axis"], -1)
        self.assertIs(mock_npu.npu_grouped_matmul.call_args_list[1].kwargs["per_token_scale"][0], act_scale)
        mock_dispose.assert_called_once()

    @patch(f"{HIF4_MODULE}.hif4_dynamic_quant")
    def test_act_quant_rejects_width_misaligned_with_the_block(self, mock_hif4_quant):
        mlp_compute_input = _hif4_mlp_compute_input(hidden_states=torch.randn(4, 128, dtype=torch.bfloat16))
        # 100 is not a multiple of the 64-element block the w2 weight scale was
        # grouped by; failing here beats a misaligned gmm2
        with self.assertRaisesRegex(ValueError, "multiple of the 64-element HiFloat4 block"):
            self.scheme.apply_act_quant(mlp_compute_input, torch.randn(4, 100, dtype=torch.bfloat16))
        mock_hif4_quant.assert_not_called()

    @patch(f"{HIF4_MODULE}.hif4_swiglu_quant")
    @patch(f"{HIF4_MODULE}.torch_npu")
    @patch(f"{HIF4_MODULE}.hif4_dynamic_quant")
    @patch(f"{HIF4_MODULE}.dispose_tensor")
    def test_fused_silu_path_returns_output_event_pair(self, mock_dispose, mock_hif4_quant, mock_npu, mock_swiglu):
        tokens, hidden, inter = 4, 128, 256
        quantized_scale = torch.rand(tokens, hidden // HIF4_MOE_GROUP_SIZE, 1, dtype=torch.float32)
        mock_hif4_quant.return_value = (
            torch.randint(0, 255, (tokens, hidden // 2), dtype=torch.uint8),
            quantized_scale,
        )
        swiglu_scale = torch.rand(tokens, inter // HIF4_MOE_GROUP_SIZE, 1, dtype=torch.float32)
        gmm1_out = torch.randn(tokens, 2 * inter, dtype=torch.bfloat16)
        gmm2_out = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        mock_npu.npu_grouped_matmul.side_effect = [[gmm1_out], [gmm2_out]]
        mock_swiglu.return_value = (
            torch.randint(0, 255, (tokens, inter // 2), dtype=torch.uint8),
            swiglu_scale,
        )
        mlp_compute_input = _hif4_mlp_compute_input(hidden_states=torch.randn(tokens, hidden, dtype=torch.bfloat16))

        with patch(f"{MOE_MLP}.maybe_record_event", return_value="before_gmm2_evt"):
            hidden_states, before_gmm2_evt = apply_moe_mlp(mlp_compute_input, self.scheme)

        # every path returns the pair fused_experts unpacks
        self.assertEqual(before_gmm2_evt, "before_gmm2_evt")
        self.assertIs(hidden_states, gmm2_out)
        # the bf16 source is released once the packed activations exist
        mock_dispose.assert_called_once()
        # gmm1 consumes the delivered-op payload with the hifloat4 labels, the
        # trailing-1 block scale and a float output dtype
        gmm1_kwargs = mock_npu.npu_grouped_matmul.call_args_list[0].kwargs
        self.assertIs(gmm1_kwargs["weight"][0], mlp_compute_input.weights.w1)
        self.assertIs(gmm1_kwargs["per_token_scale"][0], quantized_scale)
        self.assertEqual(gmm1_kwargs["x_dtype"], HIFLOAT4_X2_DTYPE)
        self.assertEqual(gmm1_kwargs["weight_dtype"], HIFLOAT4_X2_DTYPE)
        self.assertEqual(gmm1_kwargs["scale_dtype"], HIFLOAT4_SCALE_DTYPE)
        self.assertEqual(gmm1_kwargs["per_token_scale_dtype"], HIFLOAT4_SCALE_DTYPE)
        self.assertEqual(gmm1_kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(gmm1_kwargs["group_list"].shape, (9,))
        # SwiGLU + requant runs in the dedicated op, gate half on the left and
        # the no-clamp sentinel while swiglu_limit <= 0
        swiglu_args, swiglu_kwargs = mock_swiglu.call_args
        self.assertIs(swiglu_args[0], gmm1_out)
        self.assertTrue(swiglu_kwargs["activate_left"])
        self.assertEqual(swiglu_kwargs["swiglu_mode"], 0)
        self.assertEqual(swiglu_kwargs["clamp_limit"], 65504.0)
        # gmm2 consumes the swiglu requant scale
        gmm2_kwargs = mock_npu.npu_grouped_matmul.call_args_list[1].kwargs
        self.assertIs(gmm2_kwargs["per_token_scale"][0], swiglu_scale)
        self.assertEqual(gmm2_kwargs["output_dtype"], torch.bfloat16)

    @patch(f"{HIF4_MODULE}.hif4_swiglu_quant")
    @patch(f"{HIF4_MODULE}.torch_npu")
    @patch(f"{HIF4_MODULE}.DeviceOperator")
    @patch(f"{HIF4_MODULE}.hif4_dynamic_quant")
    @patch(f"{HIF4_MODULE}.dispose_tensor")
    def test_comm_quantized_payload_keeps_float_gmm_output(
        self, mock_dispose, mock_hif4_quant, mock_device, mock_npu, mock_swiglu
    ):
        tokens, hidden, inter = 4, 128, 256
        # an MC2 dispatch hands over a 2D (M, Kb) float32 scale; normalize
        # appends the trailing 1 the kernel expects
        dispatch_scale = torch.rand(tokens, hidden // HIF4_MOE_GROUP_SIZE, dtype=torch.float32)
        normalized_scale = dispatch_scale.unsqueeze(-1)
        mock_device.maybe_normalize_mxfp_scale_layout.return_value = normalized_scale
        gmm1_out = torch.randn(tokens, 2 * inter, dtype=torch.bfloat16)
        gmm2_out = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        mock_npu.npu_grouped_matmul.side_effect = [[gmm1_out], [gmm2_out]]
        mock_swiglu.return_value = (
            torch.randint(0, 255, (tokens, inter // 2), dtype=torch.uint8),
            torch.rand(tokens, inter // HIF4_MOE_GROUP_SIZE, 1, dtype=torch.float32),
        )
        payload = torch.randint(0, 255, (tokens, hidden // 2), dtype=torch.uint8)
        mlp_compute_input = _hif4_mlp_compute_input(hidden_states=payload, dynamic_scale=dispatch_scale)

        with patch(f"{MOE_MLP}.maybe_record_event", return_value="before_gmm2_evt"):
            hidden_states, _ = apply_moe_mlp(mlp_compute_input, self.scheme)

        self.assertIs(hidden_states, gmm2_out)
        # dispatch already quantized: neither the local quant nor the bf16
        # release may run
        mock_hif4_quant.assert_not_called()
        mock_dispose.assert_not_called()
        mock_device.maybe_normalize_mxfp_scale_layout.assert_called_once_with(dispatch_scale)
        # the uint8 payload dtype must not become the gmm output dtype
        gmm1_kwargs = mock_npu.npu_grouped_matmul.call_args_list[0].kwargs
        self.assertIs(gmm1_kwargs["x"][0], payload)
        self.assertIs(gmm1_kwargs["per_token_scale"][0], normalized_scale)
        self.assertEqual(gmm1_kwargs["output_dtype"], torch.bfloat16)
        self.assertEqual(mock_npu.npu_grouped_matmul.call_args_list[1].kwargs["output_dtype"], torch.bfloat16)

    @patch(f"{HIF4_MODULE}.torch_npu")
    def test_gmm2_output_dtype_follows_quant_params(self, mock_npu):
        tokens, hidden = 4, 128
        gmm2_out = torch.randn(tokens, hidden, dtype=torch.float16)
        mock_npu.npu_grouped_matmul.return_value = [gmm2_out]
        mlp_compute_input = _hif4_mlp_compute_input(
            hidden_states=torch.randint(0, 255, (tokens, hidden // 2), dtype=torch.uint8),
            use_bf16=False,
        )
        act_out_scale = torch.rand(tokens, hidden // HIF4_MOE_GROUP_SIZE, 1, dtype=torch.float32)

        out = self.scheme.apply_gmm2(
            mlp_compute_input,
            torch.randint(0, 255, (tokens, hidden // 2), dtype=torch.uint8),
            act_out_scale,
        )

        self.assertIs(out, gmm2_out)
        gmm2_kwargs = mock_npu.npu_grouped_matmul.call_args.kwargs
        self.assertIs(gmm2_kwargs["weight"][0], mlp_compute_input.weights.w2)
        self.assertIs(gmm2_kwargs["per_token_scale"][0], act_out_scale)
        self.assertEqual(gmm2_kwargs["output_dtype"], torch.float16)

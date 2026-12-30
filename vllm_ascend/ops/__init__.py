#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

import torch
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.triton_utils import HAS_TRITON

import vllm_ascend.ops.fused_moe.fused_moe  # noqa
import vllm_ascend.ops.layernorm  # noqa
import vllm_ascend.ops.register_custom_ops  # noqa

# Keep releases without the upstream fused GEMM-comm framework importable.
if hasattr(RowParallelLinear, "init_fused_gemm_comms"):
    import vllm_ascend.ops.fused_gemm_comm  # noqa: F401

if HAS_TRITON:
    from vllm.model_executor.layers.rotary_embedding import mrope_vit_setup

    # vLLM v0.32.0 has only the legacy function; its fix lives on the release branch.
    if hasattr(mrope_vit_setup, "VitMropeSetup"):
        import vllm_ascend.ops.mrope_vit_setup  # noqa: F401

    import vllm_ascend.ops.triton.linearnorm.qsa_rmsnorm_mrope
    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope
    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope  # noqa
    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope_simt
    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope_vnorm
    import vllm_ascend.ops.triton.linearnorm.split_qkv_tp_rmsnorm_rope

import vllm_ascend.ops.vocab_parallel_embedding  # noqa
from vllm_ascend.ops.activation import AscendQuickGELU, AscendSiluAndMul
from vllm_ascend.ops.rotary_embedding import AscendDeepseekScalingRotaryEmbedding, AscendRotaryEmbedding


class dummyFusionOp:
    default = None

    def __init__(self, name=""):
        self.name = name


def register_dummy_fusion_op() -> None:
    torch.ops._C_ascend.rms_norm = dummyFusionOp(name="rms_norm")
    torch.ops._C_ascend.fused_add_rms_norm = dummyFusionOp(name="fused_add_rms_norm")
    torch.ops._C_ascend.static_scaled_fp8_quant = dummyFusionOp(name="static_scaled_fp8_quant")
    torch.ops._C_ascend.dynamic_scaled_fp8_quant = dummyFusionOp(name="dynamic_scaled_fp8_quant")
    torch.ops._C_ascend.dynamic_per_token_scaled_fp8_quant = dummyFusionOp(name="dynamic_per_token_scaled_fp8_quant")
    torch.ops._C_ascend.rms_norm_static_fp8_quant = dummyFusionOp(name="rms_norm_static_fp8_quant")
    torch.ops._C_ascend.fused_add_rms_norm_static_fp8_quant = dummyFusionOp(name="fused_add_rms_norm_static_fp8_quant")
    torch.ops._C_ascend.rms_norm_dynamic_per_token_quant = dummyFusionOp(name="rms_norm_dynamic_per_token_quant")


__all__ = ["AscendQuickGELU", "AscendSiluAndMul", "AscendRotaryEmbedding", "AscendDeepseekScalingRotaryEmbedding"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.models.ergo.configs import ErgoConfig
from vllm.models.ergo.nvidia import model as ergo_model
from vllm.models.ergo.nvidia.attention import ErgoAttention
from vllm.models.ergo.nvidia.moe import ErgoMoE

from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


class AscendErgoAttention(ErgoAttention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Our forward passes K/V to the attention layer for cache insertion.
        self.fuse_kv_insert = False
        self.attn.kv_cache_update_bypass = False

    def forward(self, positions: torch.Tensor, x: torch.Tensor, sequence_parallel: bool = False) -> torch.Tensor:
        if sequence_parallel:
            raise NotImplementedError("Ascend Ergo does not support sequence-parallel attention.")
        qkv, _ = self.wqkv(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.reshape(-1, self.wqkv.num_heads, self.head_dim).float())
        k = self.k_norm(k.reshape(-1, self.wqkv.num_kv_heads, self.head_dim).float())
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        q = q.flatten(1).to(qkv.dtype)
        k = k.flatten(1).to(qkv.dtype)
        output, _ = self.wo(self.attn(q, k, v.contiguous()))
        return output


class AscendErgoMoE(ErgoMoE):
    def __init__(self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str) -> None:
        super().__init__(vllm_config, config, prefix)
        self.experts.routed_experts.expert_output_norm_eps = self.eps

    def process_weights_after_loading(self) -> None:
        method = self.experts.routed_experts.quant_method
        if not isinstance(method, AscendFusedMoEMethod) or not isinstance(
            method.quant_method, AscendW8A8MXFP8DynamicFusedMoEMethod
        ):
            raise RuntimeError("Ergo requires the Ascend MXFP8 MoE backend for per-expert output normalization.")


def _residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_shape = (branch.size(-1),)
    if shared is not None:
        shared = F.rms_norm(shared.float(), hidden_shape, shared_scale, eps).to(branch.dtype)
        branch = branch + shared
    branch_norm = F.rms_norm(branch.float(), hidden_shape, post_weight, eps)
    residual = branch_coef * branch_norm + residual_coef * residual
    next_input = F.rms_norm(residual, hidden_shape, next_weight, eps).to(branch.dtype)
    return residual, next_input


# Upstream's decoder resolves these components from its module. Reuse its
# checkpoint mapping, layer construction and forward with the Ascend implementations.
ergo_model.ErgoAttention = AscendErgoAttention
ergo_model.ErgoMoE = AscendErgoMoE
ergo_model.residual_norm = _residual_norm
if hasattr(ergo_model, "allreduce_residual_norm"):
    from vllm.models.ergo.nvidia.ops import allreduce_norm

    allreduce_norm.residual_norm = _residual_norm


class AscendErgoForCausalLM(ergo_model.ErgoForCausalLM):
    # Each expert's projected rows are normalized before the router-weighted combine.
    requires_per_route_post_gemm2 = True
    dynamic_mx_quant_scale_alg = DynamicMXQuantScaleAlg.CEIL

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if not isinstance(vllm_config.quant_config, AscendModelOptMxFp8Config):
            raise NotImplementedError("Ascend Ergo requires the Ergo-mxfp8 checkpoint.")
        parallel = vllm_config.parallel_config
        if parallel.world_size_across_dp > 1 and not parallel.enable_expert_parallel:
            raise ValueError("Use --enable-expert-parallel for multi-rank Ascend Ergo.")
        if parallel.enable_eplb:
            raise NotImplementedError("Ascend Ergo currently requires fixed expert placement.")
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def get_model_state_cls(self):
        from vllm_ascend.worker.v2.model_states.default import AscendModelState

        return AscendModelState

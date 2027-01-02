# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NPU overrides for the upstream mHC CustomOps.

The torch mHC pre path ignores ``norm_weight``/``norm_eps`` while the
CUDA/ROCm kernels fuse the layer input RMSNorm. Reapply it on top of the
torch fallbacks and register the subclasses as out-of-tree ops.
"""

# TODO: Remove once vllm-project/vllm#56856 lands in a supported vLLM pin.

import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch
from vllm.model_executor.layers.mhc import MHCFusedPostPreOp, MHCPreOp


def _mhc_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.square().mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


def _mhc_pre(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_weight,
    norm_eps,
):
    post_mix, comb_mix, layer_input = mhc_pre_torch(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    if norm_weight is not None:
        layer_input = _mhc_rms_norm(layer_input, norm_weight, norm_eps)
    return post_mix, comb_mix, layer_input


@CustomOp.register_oot(name="MHCPreOp")
class NPUMHCPreOp(MHCPreOp):
    def forward_oot(
        self,
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=1,
        norm_weight=None,
        norm_eps=0.0,
    ):
        return _mhc_pre(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
        )

    forward_native = forward_oot


@CustomOp.register_oot(name="MHCFusedPostPreOp")
class NPUMHCFusedPostPreOp(MHCFusedPostPreOp):
    def forward_oot(
        self,
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=1,
        tile_n=1,
        norm_weight=None,
        norm_eps=0.0,
    ):
        residual_cur = mhc_post_torch(x, residual, post_layer_mix, comb_res_mix)
        post_mix_cur, comb_mix_cur, layer_input_cur = _mhc_pre(
            residual_cur,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
        )
        return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur

    forward_native = forward_oot

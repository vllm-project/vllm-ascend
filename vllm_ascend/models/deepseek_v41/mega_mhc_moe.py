# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


@torch.library.custom_op("vllm_ascend::dsv41_mega_mhc_moe", mutates_args=())
def mega_mhc_moe(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
    layer_name: str,
    input_ids: torch.Tensor | None,
    image_token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import get_layer_from_name

    from vllm_ascend.models.deepseek_v41.mega_mhc import mega_mhc_into

    runner = get_layer_from_name(layer_name)
    mx = runner.mega_mhc_mx_output(x, image_token_mask)
    fp8, mx_scale = mx[:2] if mx is not None else (None, None)
    fp4, fp4_scale = mx[2:] if mx is not None and len(mx) == 4 else (None, None)
    backend = getattr(getattr(runner, "routed_experts", None), "_deepgemm_mega_moe", None)
    fp8_scale_alg = getattr(backend, "mega_mhc_fp8_scale_alg", None)
    scale_kwargs = {"fp8_scale_alg": fp8_scale_alg} if fp8 is not None and isinstance(fp8_scale_alg, int) else {}
    # MegaMHC still emits BF16 for the gate. The same op owns both the
    # scratch write and the consumer, which run on the caller's stream.
    new_residual, hidden, new_post, new_comb, new_pre = mega_mhc_into(
        x,
        residual,
        pre,
        post,
        comb,
        projection,
        scale,
        base,
        gamma,
        norm_eps,
        hc_eps,
        iterations,
        out_fp8=fp8,
        out_scale=mx_scale,
        out_fp4=fp4,
        out_fp4_scale=fp4_scale,
        **scale_kwargs,
    )
    output = runner(hidden, hidden, input_ids=input_ids, prequantized_mx=mx, image_token_mask=image_token_mask)
    return new_residual, output, new_post, new_comb, new_pre


@mega_mhc_moe.register_fake
def _mega_mhc_moe_fake(
    x,
    residual,
    pre,
    post,
    comb,
    projection,
    scale,
    base,
    gamma,
    norm_eps,
    hc_eps,
    iterations,
    layer_name,
    input_ids,
    image_token_mask=None,
):
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in (residual, x, post, comb, pre))

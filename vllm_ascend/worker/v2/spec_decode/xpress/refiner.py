# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""NPU XPress refinement with upstream top-C selection and fused SwiGLU."""

from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.model_executor.layers.logits_processor import _topk
from vllm.v1.worker.gpu.spec_decode.xpress.kernels import fused_topc_argmax_to_blk

if TYPE_CHECKING:
    from vllm.model_executor.models.qwen3_xpress import XPressRefinerHead


@torch.no_grad()
def jacobi_refine_greedy(
    head: "XPressRefinerHead",
    base_logits_full: torch.Tensor,
    h_full: torch.Tensor,
    anchor_ids: torch.Tensor,
    tok_am1_ids: torch.Tensor,
    num_passes: int,
    return_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Resolve a block using the upstream head's loaded/folded weights.

    Return draft IDs [requests, block_size - 1] and optionally the final
    pass's logits [requests * (block_size - 1), candidates or vocabulary].
    The candidate set is fixed from the base logits for all Jacobi passes.
    Shorter blocks use the leading positions of the checkpoint's mixer without
    modifying the loaded weights. Backbone attention and hidden-state pooling
    operate on the shorter block, so outputs need not match a full block's prefix.
    """
    if base_logits_full.ndim != 3:
        raise ValueError("XPress logits must have [requests, block, vocabulary] layout.")
    num_reqs, block_size, vocab_size = base_logits_full.shape
    if not 2 <= block_size <= head.block_size:
        raise ValueError("XPress requires an anchor and draft positions within the checkpoint block size.")
    if vocab_size != head.vocab_size:
        raise ValueError("XPress requires the full target vocabulary.")
    if h_full.shape != (num_reqs, block_size, head.hidden_size):
        raise ValueError("XPress hidden-state shape does not match the checkpoint and logits.")
    if anchor_ids.shape != (num_reqs,) or tok_am1_ids.shape != (num_reqs,):
        raise ValueError("XPress requires one anchor and predecessor token per request.")
    if num_passes < 1:
        raise ValueError("XPress requires at least one Jacobi pass.")
    if not 0 <= head.topc <= vocab_size:
        raise ValueError("xpress_topc must be between 0 and the full vocabulary size.")
    if num_reqs > head.max_num_reqs:
        raise ValueError("XPress request count exceeds the configured max_num_seqs.")
    buffers = head._fused_buf
    if buffers is None:
        raise RuntimeError("XPress refiner weights must be processed before drafting.")

    if num_reqs == 0:
        draft = anchor_ids.new_empty((0, block_size - 1))
        logits = base_logits_full.new_empty((0, head.topc or vocab_size)) if return_logits else None
        return draft, logits

    rows = num_reqs * (block_size - 1)
    # The checkpoint mixer is already folded with its causal mask and identity.
    # Materialize its active prefix once, before the Jacobi passes. Keep the
    # checkpoint-sized parameter and upstream derived buffers intact for reloads.
    mixer = head.mix_L[:, :block_size, :block_size].float().contiguous()
    hidden_cache = head.hidden_cache(h_full)
    hidden_latent = torch.mm(hidden_cache.reshape(num_reqs * block_size, -1), buffers["whc_t"])
    hidden_latent = hidden_latent.view(num_reqs, block_size, head.rank).float()
    # Reuse the upstream processed weights; prepare fp32 operands once per
    # refinement call, not once per pass. Avoid persistent copies so reloads
    # keep using the current weights.
    wlat = buffers["wlat_t"].float()
    gate_weight = buffers["wg_t"].float()
    up_weight = buffers["wu_t"].float()
    down = buffers["wd_t"].float()
    block = torch.empty(num_reqs, block_size, dtype=torch.long, device=h_full.device)
    block[:, 0] = anchor_ids
    base = base_logits_full[:, 1:, :].reshape(rows, vocab_size)
    block[:, 1:] = base.argmax(dim=-1).view(num_reqs, block_size - 1)

    candidates = None
    if head.topc:
        base, candidates = _topk(base, head.topc)
        readout = head.w2.weight[candidates]
        base_by_slot = base.view(num_reqs, block_size - 1, head.topc)
        candidates_by_slot = candidates.view(num_reqs, block_size - 1, head.topc)

    logits = None
    for _ in range(num_passes):
        previous_ids = torch.cat((tok_am1_ids[:, None], block[:, :-1]), dim=1)
        latent = hidden_latent + torch.matmul(head.w1(previous_ids).float(), wlat)
        mixed = torch.bmm(mixer, latent.permute(2, 1, 0)).permute(2, 1, 0)
        # Preserve the fp32 intermediates and rounding points of upstream's
        # serving kernel. _refine_latent rounds after every linear instead.
        # Keep the GEMM shapes: dropping slot 0 or combining gate/up weights
        # can change bf16 ties through a different accumulation order.
        mlp_input = mixed.to(buffers["wg_t"].dtype).float()
        gate = torch.matmul(mlp_input, gate_weight)
        up = torch.matmul(mlp_input, up_weight)
        product = torch_npu.npu_swiglu(torch.cat((gate, up), dim=-1)).to(buffers["wd_t"].dtype)
        refined = mixed + torch.matmul(product.float(), down)
        latent = refined[:, 1:, :].to(h_full.dtype).reshape(rows, head.rank)
        if candidates is None:
            bias = torch.mm(latent, buffers["w2_t"])
            # Keep the full-vocabulary epilogue: the upstream fused reduction
            # does not preserve bf16 ties on the current Ascend Triton backend.
            logits = bias.to(base.dtype).add_(base)
            block[:, 1:] = logits.argmax(dim=-1).view(num_reqs, block_size - 1)
        else:
            bias = torch.bmm(readout, latent.unsqueeze(-1)).squeeze(-1)
            # Reuse upstream's dtype-rounded add/argmax/gather/write kernel.
            # All positions have consumed the previous pass before this write.
            fused_topc_argmax_to_blk(
                base_by_slot,
                bias.view(num_reqs, block_size - 1, head.topc),
                candidates_by_slot,
                block,
            )
    if return_logits and candidates is not None:
        logits = bias.to(base.dtype).add_(base)

    return block[:, 1:], logits if return_logits else None

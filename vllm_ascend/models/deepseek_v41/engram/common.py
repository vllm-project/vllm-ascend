# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gating and token-eligibility helpers for the Ascend Engram port.

The bucket layout and the hashing itself come from upstream, so a checkpoint
lands on the same rows here as it does on the accelerators upstream supports;
the Ascend token history lives in ``hash_state`` next to the SWA slot cache,
which is where upstream keeps it too.
"""

from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

_ROTATION_BLOCK_SIZE = 32


@lru_cache(maxsize=1)
@torch.inference_mode()
def warmup_shared_engram_aicpu() -> None:
    """Bind the model's AICPU scheduler before importing remote BM mappings.

    On the tested A3 stack, lazy sibling binding after BM imports fails with
    halMemBindSibling/ioctl errors and stalls decode graph capture. Use the
    same metadata operator as the model, without touching model weights/RNG.
    """
    from vllm_ascend.attention.mixed_quant_sparse_flash_mla import _get_mixed_quant_sparse_flash_mla_ops

    metadata = _get_mixed_quant_sparse_flash_mla_ops()[1]
    lengths = torch.tensor([128], dtype=torch.int32, device="npu")
    cu = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    metadata(
        64,
        1,
        512,
        3,
        cu_seqlens_q=cu,
        seqused_ori_kv=lengths,
        seqused_cmp_kv=lengths // 4,
        cmp_residual_kv=lengths % 4,
        batch_size=1,
        max_seqlen_q=1,
        max_seqlen_ori_kv=128,
        max_seqlen_cmp_kv=32,
        ori_topk=0,
        cmp_topk=0,
        rope_head_dim=64,
        cmp_ratio=4,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    )
    torch.npu.synchronize()


def load_engram_rotation_block(model_root: str, hidden_size: int, rotation_path: Path | None = None) -> torch.Tensor:
    """Use the A3 Quarot basis, or the native A5 identity basis."""
    declared = rotation_path is not None
    rotation_path = rotation_path or Path(model_root) / "optional/quarot.safetensors"
    if not rotation_path.is_file():
        if declared:
            raise FileNotFoundError(
                "The checkpoint declares a QuaRot global rotation "
                "(optional.quarot.rotation_map.global_rotation), but the referenced file is "
                f"missing: {rotation_path}. Copy optional/quarot.safetensors from the "
                "checkpoint repository into the model directory before serving. Falling "
                "back to an identity rotation corrupts Engram gating silently: the trunk "
                "still generates fluent text while the n-gram branch contributes wrong "
                "values."
            )
        return torch.eye(_ROTATION_BLOCK_SIZE)
    with safe_open(rotation_path, framework="pt") as checkpoint:
        rotation = checkpoint.get_tensor("global_rotation")
    if rotation.shape != (hidden_size, hidden_size):
        raise ValueError(f"Expected global_rotation shape {(hidden_size, hidden_size)}, but got {rotation.shape}")
    if hidden_size % _ROTATION_BLOCK_SIZE != 0:
        raise ValueError("Engram gate requires hidden_size divisible by block32")

    num_blocks = hidden_size // _ROTATION_BLOCK_SIZE
    blocks = rotation.reshape(
        num_blocks,
        _ROTATION_BLOCK_SIZE,
        num_blocks,
        _ROTATION_BLOCK_SIZE,
    ).permute(0, 2, 1, 3)
    diag_blocks = blocks[torch.arange(num_blocks), torch.arange(num_blocks)].contiguous()
    expected_blocks = torch.zeros_like(blocks)
    expected_blocks[torch.arange(num_blocks), torch.arange(num_blocks)] = diag_blocks
    if not torch.equal(blocks, expected_blocks):
        raise ValueError("Engram gate requires block-diagonal global rotation")
    if torch.equal(diag_blocks, diag_blocks[:1].expand_as(diag_blocks)):
        return diag_blocks[0]
    return diag_blocks


def engram_enabled(text_config) -> bool:
    """Whether the checkpoint declares Engram n-gram layers."""

    return bool(getattr(text_config, "engram_layer_ids", None))


def valid_engram_token_mask(
    input_ids: torch.Tensor,
    image_token_id: int,
    image_pad_token_id: int,
) -> torch.Tensor:
    """Exclude the complete V4.1 image region from n-gram history."""
    return (input_ids != image_token_id) & (input_ids != image_pad_token_id)


def engram_gate(
    hidden: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    channel_weight: torch.Tensor,
    rotation_block: torch.Tensor | None,
    token_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Apply original-basis gating, undoing checkpoint rotation when present.

    ``hidden`` and ``key`` have shape [tokens, hc_mult, hidden_size].
    The saved rotation consists of identical diagonal blocks. Restore hidden
    in FP32; the value projection already includes the forward rotation.
    """
    dim = hidden.shape[-1]
    original = hidden.float()
    if rotation_block is not None:
        if rotation_block.ndim == 2:
            block_size = rotation_block.shape[0]
            if block_size <= 0 or rotation_block.shape[1] != block_size or dim % block_size != 0:
                raise ValueError(f"Invalid 2D rotation_block shape {tuple(rotation_block.shape)} for hidden_size={dim}")
            original = (original.reshape(*original.shape[:-1], -1, block_size) @ rotation_block.float().T).flatten(-2)
        elif rotation_block.ndim == 3:
            num_blocks, block_rows, block_size = rotation_block.shape
            if block_size <= 0 or block_rows != block_size or num_blocks * block_size != dim:
                raise ValueError(f"Invalid 3D rotation_block shape {tuple(rotation_block.shape)} for hidden_size={dim}")
            original = (
                torch.matmul(
                    original.reshape(*original.shape[:-1], num_blocks, block_size).unsqueeze(-2),
                    rotation_block.float().transpose(-1, -2),
                )
                .squeeze(-2)
                .flatten(-2)
            )
        else:
            raise ValueError(f"Expected 2D or 3D rotation_block, got shape {tuple(rotation_block.shape)}")
    key = key.float()
    rstd = torch.rsqrt(original.square().mean(-1) + eps)
    rstd *= torch.rsqrt(key.square().mean(-1) + eps)
    dot = (original * channel_weight.float() * key).sum(-1) * rstd * dim**-0.5
    magnitude = dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(torch.where(torch.signbit(dot), -magnitude, magnitude))
    gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (hidden.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)

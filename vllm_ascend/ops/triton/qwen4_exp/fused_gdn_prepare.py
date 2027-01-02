# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import GdnPrepareWarmupDescriptor
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["tokens", "total_tasks", "zero_from_token"])
def fused_gdn_projection_prepare_kernel(
    mixed_qkv,
    b,
    a,
    core_attn_out,
    mixed_qkvz,
    mixed_ba,
    restore_idx,
    tokens,
    total_tasks,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    FEATURE_BLOCKS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
    zero_from_token=0,
):
    """Copy and initialize packed GDN projections with balanced per-core work."""
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    tasks_per_program = total_tasks // programs
    remainder = total_tasks % programs
    first_task = program * tasks_per_program + tl.minimum(program, remainder)
    last_task = first_task + tasks_per_program + (program < remainder)
    token_offsets = tl.arange(0, BLOCK_TOKENS)
    columns = tl.arange(0, BLOCK_FEATURES)
    heads = tl.arange(0, triton.next_power_of_2(BA_WIDTH))
    CORE_BLOCKS: tl.constexpr = (CORE_WIDTH + BLOCK_FEATURES - 1) // BLOCK_FEATURES

    for task in tl.range(first_task, last_task):
        token_base = (task // FEATURE_BLOCKS) * BLOCK_TOKENS
        token = token_base.to(tl.int64) + token_offsets
        block = task % FEATURE_BLOCKS
        offsets = block * BLOCK_FEATURES + columns
        valid_token = token < tokens
        src_token = (
            token if restore_idx is None else tl.load(restore_idx + token, mask=valid_token, other=0).to(tl.int64)
        )
        valid = valid_token[:, None]
        qkv_mask = valid & (offsets[None, :] < QKV_WIDTH)
        values = tl.load(mixed_qkvz + src_token[:, None] * QKVZ_ROW_STRIDE + offsets[None, :], mask=qkv_mask, other=0)
        tl.store(mixed_qkv + token[:, None] * QKV_WIDTH + offsets[None, :], values, mask=qkv_mask)
        if block < CORE_BLOCKS:
            if token_base + BLOCK_TOKENS > zero_from_token:
                zero_mask = valid & (token[:, None] >= zero_from_token) & (offsets[None, :] < CORE_WIDTH)
                tl.store(
                    core_attn_out + token[:, None] * CORE_WIDTH + offsets[None, :],
                    0.0,
                    mask=zero_mask,
                )

        if block == 0:
            ba_mask = valid & (heads[None, :] < BA_WIDTH)
            ba_offsets = src_token[:, None] * BA_ROW_STRIDE + heads[None, :]
            b_values = tl.load(mixed_ba + ba_offsets, mask=ba_mask, other=0)
            a_values = tl.load(mixed_ba + ba_offsets + BA_WIDTH, mask=ba_mask, other=0)
            dense_ba_offsets = token[:, None] * BA_WIDTH + heads[None, :]
            tl.store(b + dense_ba_offsets, b_values, mask=ba_mask)
            tl.store(a + dense_ba_offsets, a_values, mask=ba_mask)


class PackedGdnPrepareKernel(AscendTritonJitKernel["PackedGdnPrepareKernel.CompileKey"]):
    kernel = fused_gdn_projection_prepare_kernel

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        heads: int
        dim: int
        dtype: torch.dtype
        ba_dtype: torch.dtype
        use_restore_idx: bool = False

    def get_warmup_keys(
        self, descriptor: GdnPrepareWarmupDescriptor, *, pcp: bool = False
    ) -> list["PackedGdnPrepareKernel.CompileKey"]:
        if min(descriptor.width, descriptor.heads, descriptor.dim, descriptor.max_tokens) <= 0:
            return []
        return [
            self.CompileKey(
                descriptor.width,
                descriptor.heads,
                descriptor.dim,
                descriptor.dtype,
                descriptor.ba_dtype,
                use_restore_idx,
            )
            for use_restore_idx in ((False, True) if pcp else (False,))
        ]

    def warmup_inputs(self, key: "PackedGdnPrepareKernel.CompileKey") -> dict[str, TritonWarmupTensor | None]:
        # Token and task counts are runtime values. One token is enough to compile the layout.
        tokens = 1
        return dict(
            qkv=TritonWarmupTensor(key.dtype, shape=(tokens, key.width)),
            b=TritonWarmupTensor(key.ba_dtype, shape=(tokens, key.heads)),
            a=TritonWarmupTensor(key.ba_dtype, shape=(tokens, key.heads)),
            core=TritonWarmupTensor(key.dtype, shape=(tokens, key.heads, key.dim)),
            packed=TritonWarmupTensor(key.dtype, shape=(tokens, key.width + key.heads * key.dim)),
            ba=TritonWarmupTensor(key.ba_dtype, shape=(tokens, 2 * key.heads)),
            restore_idx=TritonWarmupTensor(torch.int64, shape=(tokens,)) if key.use_restore_idx else None,
        )

    def __call__(self, qkv, b, a, core, packed, ba, restore_idx=None, *, zero_from_token: int = 0) -> None:
        tokens, width = qkv.shape
        _, heads, dim = core.shape
        core_width = heads * dim
        block_tokens = 8
        block_features = 2048 if width >= 2048 and width % 2048 == 0 else 1024
        feature_blocks = triton.cdiv(max(width, core_width), block_features)
        total_tasks = triton.cdiv(tokens, block_tokens) * feature_blocks
        init_device_properties_triton()
        grid = (min(get_vectorcore_num(), total_tasks),)
        args = (
            tokens,
            total_tasks,
            packed.stride(0),
            ba.stride(0),
            width,
            heads,
            core_width,
            feature_blocks,
            block_tokens,
            block_features,
        )
        if self._warming:
            self.kernel.warmup(qkv, b, a, core, packed, ba, restore_idx, *args, zero_from_token=0, grid=grid)
        else:
            self.kernel[grid](qkv, b, a, core, packed, ba, restore_idx, *args, zero_from_token=zero_from_token)


_PACKED_GDN_PREPARE_KERNEL = PackedGdnPrepareKernel()


def register_packed_gdn_prepare_warmup(descriptor: GdnPrepareWarmupDescriptor, *, pcp: bool = False) -> None:
    _PACKED_GDN_PREPARE_KERNEL.register_warmup(descriptor, pcp=pcp)


def fused_gdn_prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
    core_attn_out: torch.Tensor | None = None,
    restore_idx: torch.Tensor | None = None,
    *,
    zero_from_token: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed QKVZ/BA projections and zero the padded GDN output.

    QKV, B, and A are materialized because their consumers require dense rows.
    When ``restore_idx`` is provided for PCP inputs, QKV, B, and A are gathered
    into logical token order during the split while Z remains a zero-copy view
    in the gathered rank-major order for downstream gated RMSNorm indexing. The
    output buffer is fully initialized so graph-padding rows remain
    deterministic when the GDN core only writes ``num_actual_tokens`` rows.
    """
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError("GDN projections must be rank-2 tensors")
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError("QKVZ and BA projections must have the same token count")
    if mixed_qkvz.device != mixed_ba.device:
        raise ValueError("QKVZ and BA projections must be on the same device")
    if mixed_qkvz.stride(-1) != 1 or mixed_ba.stride(-1) != 1:
        raise ValueError("QKVZ and BA projection feature dimensions must be contiguous")
    if mixed_ba.shape[1] != 2 * num_v_heads:
        raise ValueError("BA projection width must be twice the local V-head count")
    if mixed_qkvz.shape[1] != qkv_width + num_v_heads * head_v_dim:
        raise ValueError("QKVZ projection width is inconsistent with the GDN dimensions")

    num_tokens = mixed_qkvz.shape[0]
    if restore_idx is not None and (
        restore_idx.shape != (num_tokens,)
        or restore_idx.dtype != torch.int64
        or restore_idx.device != mixed_qkvz.device
        or not restore_idx.is_contiguous()
    ):
        raise ValueError("PCP restore indices must be a contiguous int64 vector on the projection device, one per row")
    mixed_qkv = torch.empty(
        (num_tokens, qkv_width),
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    b = torch.empty(
        (num_tokens, num_v_heads),
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )
    a = torch.empty_like(b)
    expected_core_shape = (num_tokens, num_v_heads, head_v_dim)
    if core_attn_out is None:
        core_attn_out = torch.empty(
            expected_core_shape,
            dtype=mixed_qkvz.dtype,
            device=mixed_qkvz.device,
        )
    elif (
        core_attn_out.shape != expected_core_shape
        or core_attn_out.dtype != mixed_qkvz.dtype
        or core_attn_out.device != mixed_qkvz.device
        or not core_attn_out.is_contiguous()
    ):
        raise ValueError("core_attn_out must be contiguous and match the expected shape, dtype, and device")

    if num_tokens > 0:
        _PACKED_GDN_PREPARE_KERNEL(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            mixed_qkvz,
            mixed_ba,
            restore_idx,
            zero_from_token=max(0, min(int(zero_from_token), num_tokens)),
        )

    z = mixed_qkvz[:, qkv_width:].reshape(num_tokens, num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core_attn_out

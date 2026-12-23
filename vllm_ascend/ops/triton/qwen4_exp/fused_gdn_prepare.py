# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import os

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import GdnPrepareWarmupDescriptor
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["tokens", "total_tasks"])
def fused_gdn_projection_prepare_kernel(
    mixed_qkv,
    b,
    a,
    core_attn_out,
    mixed_qkvz,
    mixed_ba,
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

    for task in tl.range(first_task, last_task):
        token = (task // FEATURE_BLOCKS).to(tl.int64) * BLOCK_TOKENS + token_offsets
        block = task % FEATURE_BLOCKS
        offsets = block * BLOCK_FEATURES + columns
        valid = token[:, None] < tokens
        qkv_mask = valid & (offsets[None, :] < QKV_WIDTH)
        values = tl.load(mixed_qkvz + token[:, None] * QKVZ_ROW_STRIDE + offsets[None, :], mask=qkv_mask, other=0)
        tl.store(mixed_qkv + token[:, None] * QKV_WIDTH + offsets[None, :], values, mask=qkv_mask)
        tl.store(
            core_attn_out + token[:, None] * CORE_WIDTH + offsets[None, :],
            0.0,
            mask=valid & (offsets[None, :] < CORE_WIDTH),
        )

        if block == 0:
            ba_mask = valid & (heads[None, :] < BA_WIDTH)
            ba_offsets = token[:, None] * BA_ROW_STRIDE + heads[None, :]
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

    def get_warmup_keys(self, descriptor: GdnPrepareWarmupDescriptor) -> list["PackedGdnPrepareKernel.CompileKey"]:
        if min(descriptor.width, descriptor.heads, descriptor.dim, descriptor.max_tokens) <= 0:
            return []
        return [
            self.CompileKey(descriptor.width, descriptor.heads, descriptor.dim, descriptor.dtype, descriptor.ba_dtype)
        ]

    def warmup_inputs(self, key: "PackedGdnPrepareKernel.CompileKey") -> dict[str, TritonWarmupTensor]:
        # Token and task counts are runtime values. One token is enough to compile the layout.
        tokens = 1
        return dict(
            qkv=TritonWarmupTensor(key.dtype, shape=(tokens, key.width)),
            b=TritonWarmupTensor(key.ba_dtype, shape=(tokens, key.heads)),
            a=TritonWarmupTensor(key.ba_dtype, shape=(tokens, key.heads)),
            core=TritonWarmupTensor(key.dtype, shape=(tokens, key.heads, key.dim)),
            packed=TritonWarmupTensor(key.dtype, shape=(tokens, key.width + key.heads * key.dim)),
            ba=TritonWarmupTensor(key.ba_dtype, shape=(tokens, 2 * key.heads)),
        )

    def __call__(self, qkv, b, a, core, packed, ba) -> None:
        tokens, width = qkv.shape
        _, heads, dim = core.shape
        core_width = heads * dim
        block_tokens, block_features = 8, 1024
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
            self.kernel.warmup(qkv, b, a, core, packed, ba, *args, grid=grid)
        else:
            self.kernel[grid](qkv, b, a, core, packed, ba, *args)


_PACKED_GDN_PREPARE_KERNEL = PackedGdnPrepareKernel()


def register_packed_gdn_prepare_warmup(descriptor: GdnPrepareWarmupDescriptor) -> None:
    _PACKED_GDN_PREPARE_KERNEL.register_warmup(descriptor)


def fused_gdn_prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
    core_attn_out: torch.Tensor | None = None,
    *, overwrite_all: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed QKVZ/BA projections and zero the padded GDN output.

    QKV, B, and A are materialized because their consumers require dense rows.
    Z remains a view over the packed projection. The output buffer is fully
    initialized so graph-padding rows remain deterministic when the GDN core
    only writes ``num_actual_tokens`` rows.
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
        _q4_tile = os.getenv("Q4_GDN_ROWS")
        if (
            _q4_tile in ("1", "2") and num_tokens in (8191, 8192)
            and (qkv_width, num_v_heads, head_v_dim) == (8192, 32, 128)
            and mixed_qkvz.dtype == mixed_ba.dtype == torch.bfloat16
            and mixed_qkvz.stride(1) == mixed_ba.stride(1) == 1
            and 12288 <= mixed_qkvz.stride(0) <= 65536 and 64 <= mixed_ba.stride(0) <= 65536
        ):
            _m = 4 if os.getenv("Q4_GDN_M4") == "1" else int(_q4_tile)
            _w = os.getenv("Q4_GDN_WARPS", "1")
            _warps = int(_w) if _w in ("1", "2", "4") else 1
            _q4_gdn_full_rows[(triton.cdiv(num_tokens, _m),)](
                mixed_qkv, b, a, core_attn_out, mixed_qkvz, mixed_ba,
                mixed_qkvz.stride(0), mixed_ba.stride(0), num_tokens, _m, not overwrite_all, num_warps=_warps,
            )
        else:
            _PACKED_GDN_PREPARE_KERNEL(mixed_qkv, b, a, core_attn_out, mixed_qkvz, mixed_ba)

    z = mixed_qkvz[:, qkv_width:].reshape(num_tokens, num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core_attn_out


@triton.jit
def _q4_gdn_full_rows(qkv, b, a, core, packed, ba, ps: tl.constexpr, bs: tl.constexpr,
                      N: tl.constexpr, M: tl.constexpr, CLEAR: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    live = row[:, None] < N
    col = tl.arange(0, 8192)[None, :]
    head = tl.arange(0, 32)[None, :]
    out = tl.arange(0, 4096)[None, :]
    data = tl.load(packed + row[:, None] * ps + col, live & (col < 8192), 0)
    bv = tl.load(ba + row[:, None] * bs + head, live & (head < 32), 0)
    av = tl.load(ba + row[:, None] * bs + head + 32, live & (head < 32), 0)
    tl.store(qkv + row[:, None] * 8192 + col, data, live & (col < 8192))
    if CLEAR:
        tl.store(core + row[:, None] * 4096 + out, 0.0, live & (out < 4096))
    tl.store(b + row[:, None] * 32 + head, bv, live & (head < 32))
    tl.store(a + row[:, None] * 32 + head, av, live & (head < 32))

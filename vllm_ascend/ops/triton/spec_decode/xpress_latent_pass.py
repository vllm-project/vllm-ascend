# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Latent projection, position mixing and SwiGLU for one XPress Jacobi pass."""

from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_MIN_PROJECTION_SLOTS = 16
_PROJECTION_K_TILE = 256
_PROJECTION_CHANNEL_TILE = 32
_MLP_ROW_TILE = 64
_MLP_K_TILE = 128
_MLP_CHANNEL_TILE = 64


class XPressJitKernel(AscendTritonJitKernel[tuple[Any, ...]]):
    bind_launch_inputs = False

    def __init__(self, kernel, **options):
        self.kernel = kernel
        self.options = options
        super().__init__()

    def get_warmup_keys(self, cases):
        # Expand device-dependent layouts only when the worker runs warmup.
        return list(cases() if callable(cases) else cases)

    def warmup_inputs(self, compile_key):
        return {"args": compile_key}

    @kernel_launcher
    def __call__(self, args, grid=(1,)):
        kwargs = dict(zip(self._kernel_arg_names, args, strict=True))
        return grid, kwargs | self.options


@triton.jit
def _project_and_mix_kernel(
    blk_ptr,
    am1_ptr,
    xh_ptr,
    w1_ptr,
    wlat_ptr,
    mix_ptr,
    mixed_ptr,
    B: tl.constexpr,
    R: tl.constexpr,
    MIX_STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BC: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, BM)
    ch = tl.program_id(1) * BC + tl.arange(0, BC)
    # Every lane used by the embedding gather must point into the current block.
    prev_slot = tl.minimum(tl.maximum(slot - 1, 0), B - 1)
    prev = tl.load(blk_ptr + req * B + prev_slot)
    prev = tl.where(slot == 0, tl.load(am1_ptr + req), prev)
    proj = tl.full((BM, BC), 0, tl.float32)
    for tile in range(triton.cdiv(R, BK)):
        k = tile * BK + tl.arange(0, BK)
        emb = tl.load(w1_ptr + prev[:, None] * R + k[None, :], mask=k[None, :] < R, other=0)
        weight = tl.load(wlat_ptr + k[:, None] * R + ch[None, :], mask=(k[:, None] < R) & (ch[None, :] < R), other=0)
        proj = tl.dot(emb, weight, proj)
    offsets = (req * B + slot[:, None]) * R + ch[None, :]
    valid = (slot[:, None] < B) & (ch[None, :] < R)
    x = proj + tl.load(xh_ptr + offsets, mask=valid, other=0).to(tl.float32)
    # All positions supply inputs to the mixer. Only rows 1..B-1 feed the MLP.
    mixer = tl.load(
        mix_ptr + (slot[:, None, None] + 1) * MIX_STRIDE + slot[None, :, None] * R + ch[None, None, :],
        mask=(slot[:, None, None] < B - 1) & (slot[None, :, None] < B) & (ch[None, None, :] < R),
        other=0,
    ).to(tl.float32)
    # A masked mixer coefficient alone cannot cancel a NaN in a padded source lane.
    x = tl.where(slot[:, None] < B, x, 0.0)
    mixed = tl.sum(mixer * x[None, :, :], axis=1)
    draft_offsets = (req * (B - 1) + slot[:, None]) * R + ch[None, :]
    tl.store(mixed_ptr + draft_offsets, mixed, mask=(slot[:, None] < B - 1) & (ch[None, :] < R))


@triton.jit(do_not_specialize=["rows"])
def _swiglu_kernel(
    mixed_ptr,
    wg_ptr,
    wu_ptr,
    product_ptr,
    rows,
    R: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    gate = tl.full((BM, BC), 0, tl.float32)
    up = tl.full((BM, BC), 0, tl.float32)
    for tile in range(triton.cdiv(R, BK)):
        k = tile * BK + tl.arange(0, BK)
        x = tl.load(mixed_ptr + row[:, None] * R + k[None, :], mask=(row[:, None] < rows) & (k[None, :] < R), other=0)
        x = x.to(wg_ptr.dtype.element_ty)
        offset = k[:, None] * H + col[None, :]
        valid = (k[:, None] < R) & (col[None, :] < H)
        gate = tl.dot(x, tl.load(wg_ptr + offset, mask=valid, other=0), gate)
        up = tl.dot(x, tl.load(wu_ptr + offset, mask=valid, other=0), up)
    product = gate * tl.sigmoid(gate) * up
    tl.store(product_ptr + row[:, None] * H + col[None, :], product, mask=(row[:, None] < rows) & (col[None, :] < H))


@triton.jit(do_not_specialize=["rows"])
def _down_residual_kernel(
    product_ptr,
    wd_ptr,
    mixed_ptr,
    out_ptr,
    rows,
    R: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    acc = tl.full((BM, BC), 0, tl.float32)
    for tile in range(triton.cdiv(H, BK)):
        k = tile * BK + tl.arange(0, BK)
        x = tl.load(product_ptr + row[:, None] * H + k[None, :], mask=(row[:, None] < rows) & (k[None, :] < H), other=0)
        w = tl.load(wd_ptr + k[:, None] * R + col[None, :], mask=(k[:, None] < H) & (col[None, :] < R), other=0)
        acc = tl.dot(x, w, acc)
    valid = (row[:, None] < rows) & (col[None, :] < R)
    residual = tl.load(mixed_ptr + row[:, None] * R + col[None, :], mask=valid, other=0)
    tl.store(out_ptr + row[:, None] * R + col[None, :], acc + residual, mask=valid)


_PROJECT = XPressJitKernel(_project_and_mix_kernel)
_SWIGLU = XPressJitKernel(_swiglu_kernel)
_DOWN = XPressJitKernel(_down_residual_kernel)


def _projection_meta(block, rank, mix_stride):
    slots = max(_MIN_PROJECTION_SLOTS, triton.next_power_of_2(block))
    return block, rank, mix_stride, slots, _PROJECTION_K_TILE, _PROJECTION_CHANNEL_TILE


def _mlp_meta(rows, rank, hidden):
    return rows, rank, hidden, _MLP_ROW_TILE, _MLP_K_TILE, _MLP_CHANNEL_TILE


def register_latent_warmup(head, steps):
    weight = TritonWarmupTensor(head.w1.weight.dtype)
    mixed = TritonWarmupTensor(torch.float32)
    ids = TritonWarmupTensor(torch.int64), TritonWarmupTensor(torch.int32)
    # The folded mixer retains the checkpoint stride even for short blocks.
    projection = _projection_meta(steps + 1, head.rank, head.block_size * head.rank)
    mlp = _mlp_meta(steps, head.rank, head.mlp_gate.out_features)
    _PROJECT.register_warmup([(*ids, weight, weight, weight, weight, mixed, *projection)])
    _SWIGLU.register_warmup([(mixed, weight, weight, weight, *mlp)])
    _DOWN.register_warmup([(weight, weight, mixed, weight, *mlp)])


def xpress_latent_pass(
    blk,
    tok_am1,
    xh,
    lat_out,
    w1_weight,
    wlat_t,
    mix_kjc,
    wg_t,
    wu_t,
    wd_t,
    wgu_t=None,
    do_mlp=None,
    kc=None,
    rc=None,
    ht=64,
    num_stages=None,
) -> None:
    """Write [N,B-1,R] draft latents from [N,B] IDs, [N] predecessors and [N,B,R] hidden projections.

    The upstream head supplies contiguous transposed weights and a folded [capacity,capacity,R] mixer.
    GPU tuning arguments are accepted for call compatibility. Ascend selects its own three-stage tiling.
    Three tiled launches bound on-chip storage while retaining the FP32 mixer residual across the SwiGLU MLP.
    """
    n, block = blk.shape
    rank, hidden = wg_t.shape
    if not 2 <= block <= mix_kjc.shape[0] or lat_out.shape != (n, block - 1, rank):
        raise ValueError("Invalid XPress active block or latent scratch shape")
    if n == 0:
        return
    rows = n * (block - 1)
    mixed = torch.empty((rows, rank), dtype=torch.float32, device=xh.device)
    product = wd_t.new_empty((rows, hidden))
    # Narrow output tiles bound the position-by-position mixer in on-chip memory.
    projection = _projection_meta(block, rank, mix_kjc.stride(0))
    _PROJECT(
        (blk, tok_am1, xh, w1_weight, wlat_t, mix_kjc, mixed, *projection),
        (n, triton.cdiv(rank, _PROJECTION_CHANNEL_TILE)),
    )
    # Both dense projections operate on contiguous draft rows.
    mlp = _mlp_meta(rows, rank, hidden)
    tiles = triton.cdiv(rows, _MLP_ROW_TILE)
    _SWIGLU((mixed, wg_t, wu_t, product, *mlp), (tiles, triton.cdiv(hidden, _MLP_CHANNEL_TILE)))
    _DOWN((product, wd_t, mixed, lat_out, *mlp), (tiles, triton.cdiv(rank, _MLP_CHANNEL_TILE)))

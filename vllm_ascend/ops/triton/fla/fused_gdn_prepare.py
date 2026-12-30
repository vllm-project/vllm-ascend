# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_BLOCK_SIZE = 1024
# Bound the full-row tile to the measured A3 UB budget. FP32 and widths above
# 16384 keep the bounded column tile; wider FP16/BF16 projections use the
# capability-gated wide tile below. Thresholds are documented with the
# baseline comparison in docs/fused_gdn_prepare.md.
_MAX_FULL_ROW_WIDTH = 8192
# Wide FP16/BF16 projections (e.g. Qwen3.8 packed GDN QKV width 10240) use a
# 16x1024 tile on profiles with GDN_PREPARE_WIDE_TILE. The QKV tile is 16K
# elements and core initialization can add up to 16K elements (64 KiB total in
# BF16); A2/A3 keep the 1x1024 fallback until that footprint is validated.
_MAX_WIDE_FULL_ROW_WIDTH = 16384
_WIDE_FULL_ROW_ROWS = 16
_WIDE_FULL_ROW_COLS = 1024
_MIN_MULTI_ROW_TOKENS = 16
_NARROW_MULTI_ROW_TOKENS = 1024
_LONG_PREFILL_TOKENS = 8192
_LONG_PREFILL_WIDTH = 2048


@triton.jit(do_not_specialize=["num_tokens"])
def fused_gdn_prepare_kernel(
    mixed_qkv_ptr,
    b_ptr,
    a_ptr,
    core_attn_out_ptr,
    mixed_qkvz_ptr,
    mixed_ba_ptr,
    num_tokens,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_CORE: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    MAX_INT32: tl.constexpr = 2**31 - 1
    row_start = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
    local_rows = tl.arange(0, BLOCK_ROWS)
    if BLOCK_ROWS * max(QKVZ_ROW_STRIDE, BA_ROW_STRIDE, QKV_WIDTH, CORE_WIDTH, 2 * BA_WIDTH) > MAX_INT32:
        local_rows = local_rows.to(tl.int64)
    block = tl.program_id(1)
    cols = block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    # Reuse the int64 row base so the tail mask cannot wrap at 2**31.
    valid_rows = local_rows[:, None] < num_tokens - row_start
    qkv_mask = valid_rows & (cols[None, :] < QKV_WIDTH)
    qkv = tl.load(
        mixed_qkvz_ptr + row_start * QKVZ_ROW_STRIDE + local_rows[:, None] * QKVZ_ROW_STRIDE + cols[None, :],
        qkv_mask,
    )
    tl.store(mixed_qkv_ptr + row_start * QKV_WIDTH + local_rows[:, None] * QKV_WIDTH + cols[None, :], qkv, qkv_mask)
    core_cols = block * BLOCK_COLS + tl.arange(0, BLOCK_CORE)
    core_mask = valid_rows & (core_cols[None, :] < CORE_WIDTH)
    tl.store(
        core_attn_out_ptr + row_start * CORE_WIDTH + local_rows[:, None] * CORE_WIDTH + core_cols[None, :],
        0.0,
        core_mask,
    )
    heads = tl.arange(0, BLOCK_HEADS)
    ba_mask = valid_rows & (heads[None, :] < BA_WIDTH) & (block == 0)
    b_data = tl.load(
        mixed_ba_ptr + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + heads[None, :], ba_mask
    )
    tl.store(b_ptr + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], b_data, ba_mask)
    a_data = tl.load(
        mixed_ba_ptr + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + BA_WIDTH + heads[None, :],
        ba_mask,
    )
    tl.store(a_ptr + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], a_data, ba_mask)


def _wide_prepare_tile_supported():
    return get_current_hardware_profile().supports(HardwareCapability.GDN_PREPARE_WIDE_TILE)


def _prepare_config(tokens, width, core_width, dtype, allow_wide_tile=False):
    # Full rows avoid redundant BA work and improve intermediate-batch packing.
    # FP32 inputs, widths above 16384, and wide projections without the
    # hardware capability stay on the bounded 1x1024 column tile.
    tile_width = max(width, core_width)
    if dtype in (torch.float16, torch.bfloat16):
        if tile_width <= _MAX_FULL_ROW_WIDTH:
            rows = (
                1
                if tokens < _MIN_MULTI_ROW_TOKENS or (tile_width <= _BLOCK_SIZE and tokens < _NARROW_MULTI_ROW_TOKENS)
                else 2
            )
            # Measured long, narrow prefills regress with two-row tiles;
            # retain four-row packing in this regime.
            if tokens >= _LONG_PREFILL_TOKENS and tile_width <= _LONG_PREFILL_WIDTH:
                rows = 4
            return rows, 1 << (tile_width - 1).bit_length()
        if allow_wide_tile and tile_width <= _MAX_WIDE_FULL_ROW_WIDTH and _wide_prepare_tile_supported():
            rows = 1 if tokens < _MIN_MULTI_ROW_TOKENS else _WIDE_FULL_ROW_ROWS
            return rows, _WIDE_FULL_ROW_COLS
    return 1, _BLOCK_SIZE


@dataclass(frozen=True)
class GdnPrepareWarmupDescriptor:
    """Model-provided metadata for dense, packed GDN projection warmup."""

    width: int
    heads: int
    dim: int
    dtype: torch.dtype
    ba_dtype: torch.dtype
    max_tokens: int
    allow_wide_tile: bool = False


class GdnPrepareKernel(AscendTritonJitKernel["GdnPrepareKernel.CompileKey"]):
    kernel = fused_gdn_prepare_kernel

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        heads: int
        dim: int
        dtype: torch.dtype
        ba_dtype: torch.dtype
        tokens: int
        allow_wide_tile: bool = False

    def get_warmup_keys(self, descriptor: GdnPrepareWarmupDescriptor) -> list["GdnPrepareKernel.CompileKey"]:
        # The model produces aligned dense projections. Generic strided inputs
        # remain supported at runtime but are outside this model warmup scope.
        width, heads, dim = descriptor.width, descriptor.heads, descriptor.dim
        dtype, ba_dtype = descriptor.dtype, descriptor.ba_dtype
        if (
            width <= 0
            or not 0 < heads <= _BLOCK_SIZE
            or dim <= 0
            or descriptor.max_tokens <= 0
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or ba_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return []
        # Only the thresholds in _prepare_config can introduce row-tile variants.
        # Keep one runtime token representative for each reachable configuration.
        representatives = (1, _MIN_MULTI_ROW_TOKENS, _NARROW_MULTI_ROW_TOKENS, _LONG_PREFILL_TOKENS)
        configs: dict[tuple[int, int], GdnPrepareKernel.CompileKey] = {}
        for tokens in representatives:
            if tokens <= descriptor.max_tokens:
                tile = _prepare_config(tokens, width, heads * dim, dtype, descriptor.allow_wide_tile)
                configs.setdefault(
                    tile, self.CompileKey(width, heads, dim, dtype, ba_dtype, tokens, descriptor.allow_wide_tile)
                )
        return list(configs.values())

    def warmup_inputs(self, key: "GdnPrepareKernel.CompileKey") -> dict[str, Any]:
        core_width = key.heads * key.dim
        return dict(
            mixed_qkv=TritonWarmupTensor(key.dtype, shape=(key.tokens, key.width)),
            b=TritonWarmupTensor(key.ba_dtype, shape=(key.tokens, key.heads)),
            a=TritonWarmupTensor(key.ba_dtype, shape=(key.tokens, key.heads)),
            core_attn_out=TritonWarmupTensor(key.dtype, shape=(key.tokens, key.heads, key.dim)),
            mixed_qkvz=TritonWarmupTensor(key.dtype, shape=(key.tokens, key.width + core_width)),
            mixed_ba=TritonWarmupTensor(key.ba_dtype, shape=(key.tokens, 2 * key.heads)),
            num_tokens=key.tokens,
            qkv_width=key.width,
            num_v_heads=key.heads,
            core_width=core_width,
            allow_wide_tile=key.allow_wide_tile,
        )

    def __call__(
        self,
        mixed_qkv,
        b,
        a,
        core_attn_out,
        mixed_qkvz,
        mixed_ba,
        num_tokens,
        qkv_width,
        num_v_heads,
        core_width,
        allow_wide_tile=False,
    ) -> None:
        rows, cols = _prepare_config(num_tokens, qkv_width, core_width, mixed_qkvz.dtype, allow_wide_tile)
        grid = ((num_tokens + rows - 1) // rows, (max(qkv_width, core_width) + cols - 1) // cols)
        # Keep one positional launch for runtime and metadata-only warmup. The
        # generic LaunchSpec binding adds measurable overhead to this copy-only
        # operator; only the compile/execute entry point differs here.
        if self._warming:

            def launch(*args, **kwargs):
                return self.kernel.warmup(*args, grid=grid, **kwargs)
        else:
            launch = self.kernel[grid]
        launch(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            mixed_qkvz,
            mixed_ba,
            num_tokens,
            mixed_qkvz.stride(0),
            mixed_ba.stride(0),
            qkv_width,
            num_v_heads,
            core_width,
            BLOCK_ROWS=rows,
            BLOCK_COLS=cols,
            BLOCK_CORE=min(cols, 1 << (core_width - 1).bit_length()),
            BLOCK_HEADS=1 << (num_v_heads - 1).bit_length(),
        )


_GDN_PREPARE_KERNEL = GdnPrepareKernel()


def register_gdn_prepare_warmup(descriptor: GdnPrepareWarmupDescriptor) -> None:
    """Collect final projection metadata in the builder's active registry window."""
    _GDN_PREPARE_KERNEL.register_warmup(descriptor)


def supports_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    """Accept packed, TP-local projections with unit column strides."""
    return (
        mixed_qkvz.ndim == 2
        and mixed_ba.ndim == 2
        and mixed_qkvz.shape[0] == mixed_ba.shape[0]
        and mixed_qkvz.device == mixed_ba.device
        and mixed_qkvz.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_ba.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_qkvz.stride(1) == mixed_ba.stride(1) == 1
        and qkv_width > 0
        and head_v_dim > 0
        and 0 < num_v_heads <= _BLOCK_SIZE
        and mixed_qkvz.shape[1] == qkv_width + num_v_heads * head_v_dim
        and mixed_ba.shape[1] == 2 * num_v_heads
    )


def _prepare_fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim, allow_wide_tile=False):
    tokens = mixed_qkvz.shape[0]
    return (
        mixed_qkvz.new_empty((tokens, qkv_width)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_qkvz.new_empty((tokens, num_v_heads, head_v_dim)),
    )


def _prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
    allow_wide_tile: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not supports_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
        raise ValueError("Unsupported packed GDN projection shape, dtype or stride")
    # Keep fresh allocation and writes inside one functional custom op, avoiding
    # AOT clones of empty output buffers before the Triton launch.
    mixed_qkv, b, a, core_attn_out = _prepare_fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim)
    tokens = mixed_qkvz.shape[0]
    core_width = num_v_heads * head_v_dim
    if tokens > 0:
        _GDN_PREPARE_KERNEL(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            mixed_qkvz,
            mixed_ba,
            tokens,
            qkv_width,
            num_v_heads,
            core_width,
            allow_wide_tile,
        )
    return mixed_qkv, b, a, core_attn_out


direct_register_custom_op(
    op_name="ascend_fused_gdn_prepare",
    op_func=_prepare,
    fake_impl=_prepare_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def fused_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim, allow_wide_tile=False):
    """Copy QKV/B/A and zero the full output in one Triton launch.

    Z remains a view. No normalization, gate activation or state update occurs.
    Callers must keep their existing path when the support predicate is false.
    """
    mixed_qkv, b, a, core = torch.ops.vllm.ascend_fused_gdn_prepare(
        mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim, allow_wide_tile
    )
    z = mixed_qkvz[:, qkv_width:].reshape(mixed_qkvz.shape[0], num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core

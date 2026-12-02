# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_BLOCK_SIZE = 1024
# Bound the full-row tile to the measured A3 UB budget. Wider/FP32
# projections keep the bounded column tile; thresholds are documented with
# the baseline comparison in docs/fused_gdn_prepare.md.
_MAX_FULL_ROW_WIDTH = 8192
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
    if BLOCK_ROWS == 1:
        row = tl.program_id(0).to(tl.int64)
        block = tl.program_id(1)
        offsets = block.to(tl.int64) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        qkv_mask = offsets < QKV_WIDTH
        qkv = tl.load(mixed_qkvz_ptr + row * QKVZ_ROW_STRIDE + offsets, mask=qkv_mask)
        tl.store(mixed_qkv_ptr + row * QKV_WIDTH + offsets, qkv, mask=qkv_mask)
        core_offsets = block.to(tl.int64) * BLOCK_COLS + tl.arange(0, BLOCK_CORE)
        core_mask = core_offsets < CORE_WIDTH
        tl.store(core_attn_out_ptr + row * CORE_WIDTH + core_offsets, 0.0, mask=core_mask)
        ba_offsets = tl.arange(0, BLOCK_HEADS)
        ba_mask = (block == 0) & (ba_offsets < BA_WIDTH)
        b_data = tl.load(mixed_ba_ptr + row * BA_ROW_STRIDE + ba_offsets, mask=ba_mask)
        a_data = tl.load(mixed_ba_ptr + row * BA_ROW_STRIDE + BA_WIDTH + ba_offsets, mask=ba_mask)
        tl.store(b_ptr + row * BA_WIDTH + ba_offsets, b_data, mask=ba_mask)
        tl.store(a_ptr + row * BA_WIDTH + ba_offsets, a_data, mask=ba_mask)
    else:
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


def _prepare_config(tokens, width, core_width, dtype):
    # Full rows avoid redundant BA work and improve intermediate-batch packing.
    # Keep wide / FP32 inputs on the bounded original column tiling.
    tile_width = max(width, core_width)
    if tile_width <= _MAX_FULL_ROW_WIDTH and dtype in (torch.float16, torch.bfloat16):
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
    return 1, _BLOCK_SIZE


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

    def get_warmup_keys(self, layer: Any) -> list["GdnPrepareKernel.CompileKey"]:
        # The model produces aligned dense projections. Generic strided inputs
        # remain supported at runtime but are outside this model warmup scope.
        if (
            hasattr(layer, "in_proj_qkv")
            or layer.gqa_interleaved_layout
            or (getattr(layer, "disable_tp_for_ba_proj", False) and layer.tp_size > 1)
        ):
            return []
        config = layer.vllm_config
        width = (2 * layer.key_dim + layer.value_dim) // layer.tp_size
        heads, dim = layer.num_v_heads // layer.tp_size, layer.head_v_dim
        dtype = config.model_config.dtype
        ba_dtype = getattr(layer.in_proj_ba, "params_dtype", dtype)
        if (
            width <= 0
            or not 0 < heads <= _BLOCK_SIZE
            or dim <= 0
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or ba_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return []
        maximum = config.scheduler_config.max_num_batched_tokens
        capture_sizes = getattr(config.compilation_config, "cudagraph_capture_sizes", None) or []
        maximum = max(maximum, max(capture_sizes, default=0))
        pcp = getattr(layer.out_proj, "pcp_group", None)
        if pcp is not None:
            maximum *= pcp.world_size
        # Only the thresholds in _prepare_config can introduce row-tile variants.
        # Keep one runtime token representative for each reachable configuration.
        representatives = (1, _MIN_MULTI_ROW_TOKENS, _NARROW_MULTI_ROW_TOKENS, _LONG_PREFILL_TOKENS)
        configs: dict[tuple[int, int], GdnPrepareKernel.CompileKey] = {}
        for tokens in representatives:
            if tokens <= maximum:
                tile = _prepare_config(tokens, width, heads * dim, dtype)
                configs.setdefault(tile, self.CompileKey(width, heads, dim, dtype, ba_dtype, tokens))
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
        )

    def __call__(
        self, mixed_qkv, b, a, core_attn_out, mixed_qkvz, mixed_ba, num_tokens, qkv_width, num_v_heads, core_width
    ) -> None:
        rows, cols = _prepare_config(num_tokens, qkv_width, core_width, mixed_qkvz.dtype)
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


def register_gdn_prepare_warmup(layer: Any) -> None:
    """Collect model metadata in the runner's active model-load window."""
    if not hasattr(layer, "in_proj_qkv") and not layer.gqa_interleaved_layout:
        _GDN_PREPARE_KERNEL.register_warmup(layer)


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


def _prepare_fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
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
            mixed_qkv, b, a, core_attn_out, mixed_qkvz, mixed_ba, tokens, qkv_width, num_v_heads, core_width
        )
    return mixed_qkv, b, a, core_attn_out


direct_register_custom_op(
    op_name="ascend_fused_gdn_prepare",
    op_func=_prepare,
    fake_impl=_prepare_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def fused_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    """Copy QKV/B/A and zero the full output in one Triton launch.

    Z remains a view. No normalization, gate activation or state update occurs.
    Callers must keep their existing path when the support predicate is false.
    """
    mixed_qkv, b, a, core = torch.ops.vllm.ascend_fused_gdn_prepare(
        mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim
    )
    z = mixed_qkvz[:, qkv_width:].reshape(mixed_qkvz.shape[0], num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core

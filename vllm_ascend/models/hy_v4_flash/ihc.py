# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash ihc."""

from functools import cache
from typing import cast

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import is_forward_context_available
from vllm.models.hy_v4.nvidia.hc import HYV4HCHeadLayer, HYV4HCLayer, HYV4HCPostLayer, HYV4HCPreLayer
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import is_decode_batch, is_prefill_batch
from vllm_ascend.ops.triton.hy_v4_flash.ihc import (
    DECODE_CHANNELS,
    DECODE_HIDDEN_SIZE,
    fused_ihc_pre_tail,
)

from .attention_backend import get_flash_attention_metadata

logger = init_logger_ascend(__name__)


# CANN 9.3 FP32 width-12288 means use the single-row reduction order at
# these outer-row tile sizes. Decompose precise request spans without changing
# their arithmetic; general batch reductions can change speculative decisions.
_PRECISE_MEAN_TILE_ROWS = (126, 84, 63, 28, 18, 9, 6, 2, 1)


@cache
def decode_mean_workers(device_index: int) -> tuple[torch_npu.npu.Stream, ...]:
    """Reuse three streams per worker device; they outlive all captured graphs."""
    return tuple(torch_npu.npu.Stream(device=device_index) for _ in range(3))


def precise_row_mean(
    squares: torch.Tensor, means: torch.Tensor | None, rows: list[int], workers: tuple[torch_npu.npu.Stream, ...]
) -> torch.Tensor:
    """Keep each original single-row CANN mean, using independent output rows."""
    if means is None:
        means = torch.empty((squares.shape[0], 1), dtype=squares.dtype, device=squares.device)
    if squares.is_contiguous():
        # Keep single-row FP32 reduction order, including mixed/padded batches.
        # Only consecutive precise rows may share a CANN operation.
        at = 0
        while at < len(rows):
            end = at + 1
            while end < len(rows) and rows[end] == rows[end - 1] + 1:
                end += 1
            start, limit = rows[at], rows[end - 1] + 1
            for size in _PRECISE_MEAN_TILE_ROWS:
                while start + size <= limit:
                    stop = start + size
                    torch.mean(squares[start:stop], dim=-1, keepdim=True, out=means[start:stop])
                    start = stop
            at = end
        return means

    main = torch_npu.npu.current_stream()
    workers = workers[:1] if len(rows) < 18 else workers
    for stream in workers:
        stream.wait_stream(main)
    streams = (main, *workers)
    for offset, stream in enumerate(streams):
        with torch_npu.npu.stream(stream):
            for row in rows[offset :: len(streams)]:
                torch.mean(squares[row : row + 1], dim=-1, keepdim=True, out=means[row : row + 1])
    for stream in workers:
        main.wait_stream(stream)
    return means


def _inverse_rms(
    x: torch.Tensor,
    eps: float,
    row_offset: int = 0,
    mean_workers: tuple[torch.npu.Stream, ...] = (),
    *,
    layer_name: str | None = None,
) -> torch.Tensor:
    squares = x.square()
    if x.shape[0] <= 1:
        return (squares.mean(-1, keepdim=True) + eps).rsqrt()
    batch = get_flash_attention_metadata(layer_name)
    if batch is None or not any(batch.precise_decode_reqs):
        return (squares.mean(-1, keepdim=True) + eps).rsqrt()

    # CANN's multi-row ReduceMean can use a different reduction order than
    # the single-row decode. Reduce decode rows separately and keep the
    # original batch reduction for any prefill rows.
    row_end = row_offset + x.shape[0]
    has_padding = row_end > batch.query_start_loc[-1]
    default = None if all(batch.precise_decode_reqs) and not has_padding else squares.mean(-1, keepdim=True)
    # Colocated eager decode has no auxiliary mean streams. On 32-Cube
    # Ascend 950, power-of-two tiles preserve the single-row FP32 reduction
    # order for width 12288. Arbitrary row counts can change DFly decisions.
    if (
        not mean_workers
        and default is None
        and getattr(batch, "eager_prompt_tokens_cpu", None) is not None
        and is_decode_batch(batch)
        and squares.device.type == "npu"
        and squares.dtype == torch.float32
        and squares.ndim == 2
        and squares.shape[1] == 12288
        and squares.is_contiguous()
        and is_950()
        and torch.npu.get_device_properties(squares.device).cube_core_num == 32
    ):
        means = torch.empty((squares.shape[0], 1), dtype=squares.dtype, device=squares.device)
        start = 0
        while start < squares.shape[0]:
            remaining = squares.shape[0] - start
            stop = start + min(64, 1 << (remaining.bit_length() - 1))
            torch.mean(squares[start:stop], dim=-1, keepdim=True, out=means[start:stop])
            start = stop
        return (means + eps).rsqrt()

    if (
        mean_workers
        and x.device.type == "npu"
        and x.dtype == torch.float32
        and x.ndim == 2
        and x.shape[1] == 12288
        and batch.query_start_loc[0] <= row_offset
        and len(batch.query_start_loc) == len(batch.precise_decode_reqs) + 1
    ):
        precise_rows = [
            row
            for start, stop, precise in zip(batch.query_start_loc, batch.query_start_loc[1:], batch.precise_decode_reqs)
            if precise
            for row in range(max(0, start - row_offset), min(x.shape[0], stop - row_offset))
        ]
        if len(precise_rows) >= 6:
            logger.info_once("HYV4 Decode runs precise iHC row means on parallel NPU streams")
            means = precise_row_mean(squares, default, precise_rows, mean_workers)
            return (means + eps).rsqrt()

    means = []
    for start, stop, precise in zip(batch.query_start_loc, batch.query_start_loc[1:], batch.precise_decode_reqs):
        start = max(0, start - row_offset)
        stop = min(x.shape[0], stop - row_offset)
        if start >= stop:
            continue
        if precise:
            means.extend(row.mean(-1, keepdim=True) for row in squares[start:stop].split(1, dim=0))
        else:
            means.append(cast(torch.Tensor, default)[start:stop])
    if has_padding:
        means.append(cast(torch.Tensor, default)[max(0, batch.query_start_loc[-1] - row_offset) :])
    return (torch.cat(means, dim=0) + eps).rsqrt()


class FlashHCPreLayer(HYV4HCPreLayer):
    metadata_layer_name: str | None = None

    sequence_parallel_input = False
    use_cann_inverse_rms = False
    cann_pre_op = None
    inverse_rms_workers: tuple[torch.npu.Stream, ...] = ()

    fuse_decode_tail = False

    def _can_fuse_decode_tail(self, x: torch.Tensor) -> bool:
        if (
            not self.fuse_decode_tail
            or not HAS_TRITON
            or not is_950()
            or self.sequence_parallel_input
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.ndim != 3
            or not x.is_contiguous()
            or x.shape[1:] != (DECODE_CHANNELS, DECODE_HIDDEN_SIZE)
            or x.shape[0] == 0
            or self.hc_mult != DECODE_CHANNELS
        ):
            return False
        # HYV4HCPreLayer owns FP32, bias-free gate parameters with these
        # dimensions. Their construction contract need not be rechecked per step.
        batch = get_flash_attention_metadata(self.metadata_layer_name)
        return (
            is_decode_batch(batch)
            and bool(batch.precise_decode_reqs)
            and all(batch.precise_decode_reqs)
            and bool(batch.query_start_loc)
            and batch.query_start_loc[0] == 0
            and batch.query_start_loc[-1] == x.shape[0]
        )

    def forward(self, x):
        # MHC pre normalizes and mixes each token independently on its owning rank.
        if (
            self.cann_pre_op is not None
            and self.magnitude == 2.0
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and x.ndim == 3
            and x.is_contiguous()
        ):
            tokens, channels, width = x.shape
            weight, scale, bias = self.hc_fn.weight, self.hc_scale, self.hc_base
            batch = get_flash_attention_metadata(self.metadata_layer_name)
            if (
                tokens >= 128
                and channels == self.hc_mult
                and channels in (4, 6, 8)
                and 0 < width <= 16384
                and width % 16 == 0
                and weight.shape == (2 * channels, channels * width)
                and scale.shape == (2,)
                and bias.shape == (2 * channels,)
                and weight.dtype == scale.dtype == bias.dtype == torch.float32
                and weight.device == scale.device == bias.device == x.device
                and weight.is_contiguous()
                and scale.is_contiguous()
                and bias.is_contiguous()
                and is_prefill_batch(batch)
            ):
                hidden, post, *_ = self.cann_pre_op(
                    x,
                    weight,
                    scale,
                    bias,
                    norm_eps=self.layernorm_epsilon,
                    hc_eps=self.hc_eps,
                    out_flag=0,
                    inner_precise=0,
                )
                return hidden, post
        if self._can_fuse_decode_tail(x):
            flat = x.flatten(1).float()
            inverse = self._inverse_rms(flat)
            mixes = self.hc_fn(flat)[0]
            return fused_ihc_pre_tail(x, mixes, inverse, self.hc_scale, self.hc_base, self.magnitude, self.hc_eps)
        return self._eager_forward(x)

    def _eager_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce the iHC channels and emit the post gates.

        Args:
            x: Input of shape ``[num_tokens, hc, d]``.

        Returns:
            A tuple of the pre-gated reduction ``[num_tokens, d]`` and the post
            gates ``[num_tokens, hc]`` consumed by `HYV4HCPostLayer`.

        """
        if self.hpc_op is not None:
            return self.hpc_op(x)
        shape = x.size()  # [num_tokens, hc, d]
        hc = self.hc_mult
        hc_eps = self.hc_eps

        x_flat = x.flatten(1).float()  # [num_tokens, hc*d]

        rsqrt = self._inverse_rms(x_flat)
        mixes = self.hc_fn(x_flat)[0] * rsqrt  # [num_tokens, 2*hc]

        pre_raw = mixes[..., :hc]
        post_raw = mixes[..., hc : 2 * hc]

        pre = torch.sigmoid(pre_raw * self.hc_scale[0].float() + self.hc_base[:hc].float()) + hc_eps
        post = (
            self.magnitude * torch.sigmoid(post_raw * self.hc_scale[1].float() + self.hc_base[hc : 2 * hc].float())
            + hc_eps
        )

        y = torch.sum(pre.unsqueeze(-1) * x.reshape(shape), dim=1)  # [num_tokens, d]
        return y.to(x.dtype), post

    def _inverse_rms(self, x: torch.Tensor) -> torch.Tensor:
        row_offset = get_tensor_model_parallel_rank() * x.shape[0] if self.sequence_parallel_input else 0
        if (
            self.use_cann_inverse_rms
            and not self.sequence_parallel_input
            and x.device.type == "npu"
            and x.dtype == torch.float32
            and x.ndim == 2
            and x.shape[0] > 1
            and x.is_contiguous()
            and 0 < x.shape[1] <= 16384
            and x.shape[1] % 128 == 0
        ):
            batch = get_flash_attention_metadata(self.metadata_layer_name)
            weight = self.hc_fn.weight
            if (
                batch is not None
                and not any(batch.precise_decode_reqs)
                and weight.device == x.device
                and weight.dtype == x.dtype
                and weight.ndim == 2
                and weight.shape[1] == x.shape[1]
                and weight.is_contiguous()
            ):
                # CANN computes rstd independently of gamma. Reuse one existing
                # row for its unused normalized output.
                _, inverse = torch_npu.npu_rms_norm(x, weight[0], self.layernorm_epsilon)
                return inverse
        return _inverse_rms(
            x, self.layernorm_epsilon, row_offset, self.inverse_rms_workers, layer_name=self.metadata_layer_name
        )


class FlashHCLayer(HYV4HCLayer):
    metadata_layer_name: str | None = None

    def __init__(
        self,
        config,
        layer_idx: int,
        init_std: float = 6e-3,
        base_noise_std: float = 0.0,
        prefix: str = "",
    ):
        torch.nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.enable_ihc = getattr(config, "enable_ihc", False)
        if self.enable_ihc:
            self.hc_pre = FlashHCPreLayer(
                config,
                config.hidden_size,
                config.hc_mult,
                config.hc_magnitude,
                init_std,
                base_noise_std,
                config.hc_eps,
                config.rms_norm_eps,
                prefix=f"{prefix}.hc_pre",
            )
            self.hc_post = HYV4HCPostLayer(config)

    use_cann_prefill = False
    cann_post_op = None
    fuse_decode_post = True

    def configure_prefill_post(self):
        self.use_cann_prefill = True
        if self.enable_ihc:
            self.hc_pre.use_cann_inverse_rms = is_950() and hasattr(torch_npu, "npu_rms_norm")
            if is_950() and get_current_vllm_config().model_config.enforce_eager:
                self.hc_pre.cann_pre_op = getattr(torch_npu, "npu_mhc_pre", None)
        if self.enable_ihc and is_950():
            self.cann_post_op = getattr(torch_npu, "npu_mhc_post", None)

    def configure_decode_post(self):
        if not self.enable_ihc:
            return
        self.hc_pre.fuse_decode_tail = True
        if is_950():
            self.fuse_decode_post = True
            self.cann_post_op = getattr(torch_npu, "npu_mhc_post", None)
            self.hc_pre.inverse_rms_workers = decode_mean_workers(torch.npu.current_device())

    def post(self, output_with_bias, residual, post_gates):
        if (
            (self.use_cann_prefill or HAS_TRITON)
            and self.enable_ihc
            and output_with_bias.device.type == "npu"
            and output_with_bias.dtype == residual.dtype == torch.bfloat16
            and post_gates is not None
            and post_gates.dtype == torch.float32
            and output_with_bias.shape[0] > 0
            and output_with_bias.is_contiguous()
            and residual.is_contiguous()
            and post_gates.is_contiguous()
        ):
            if not self.fuse_decode_post:
                scaled = output_with_bias.float().unsqueeze(1) * post_gates.unsqueeze(-1)
                return (residual.float() + scaled).to(residual.dtype)
            if self.cann_post_op is not None and is_950():
                tokens, width = output_with_bias.shape if output_with_bias.ndim == 2 else (0, 0)
                if (
                    tokens > 0
                    and 0 < width <= 100_000
                    and width % 128 == 0
                    and residual.shape == (tokens, 4, width)
                    and post_gates.shape == (tokens, 4)
                    and residual.device == post_gates.device == output_with_bias.device
                ):
                    return self.cann_post_op(residual, None, output_with_bias, post_gates)
            scaled = output_with_bias.float().unsqueeze(1) * post_gates.unsqueeze(-1)
            return (residual.float() + scaled).to(residual.dtype)
        return super().post(output_with_bias, residual, post_gates)


class FlashHCHeadLayer(HYV4HCHeadLayer):
    _native_head_phi: torch.Tensor | None
    metadata_layer_name: str | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("_native_head_phi", None, persistent=False)
        self.register_buffer("_native_head_alpha", None, persistent=False)
        self.register_buffer("_native_head_bias", None, persistent=False)

    def forward(self, x):
        if (
            is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
            and is_950()
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and x.ndim == 3
            and x.shape[1:] == (4, 3072)
            and x.is_contiguous()
            and hasattr(torch_npu, "npu_mhc_pre")
            and self._native_head_phi is not None
        ):
            return torch_npu.npu_mhc_pre(
                x,
                self._native_head_phi,
                self._native_head_alpha,
                self._native_head_bias,
                norm_eps=self.config.rms_norm_eps,
                hc_eps=self.hc_eps,
                inner_precise=0,
            )[0]
        return self._eager_forward(x)

    def pack_native_head_weights(self):
        weight = self.hc_head_fn.weight.detach().float()
        alpha = self.hc_head_scale.detach().float()
        bias = self.hc_head_base.detach().float()
        # The head is exactly the pre half of iHC. Supply a zero post
        # projection to reuse the native 2*n interface; post is unused.
        self._native_head_phi = torch.cat((weight, torch.zeros_like(weight)), 0).contiguous()
        self._native_head_alpha = torch.cat((alpha, torch.zeros_like(alpha)), 0).contiguous()
        self._native_head_bias = torch.cat((bias, torch.zeros_like(bias)), 0).contiguous()

    def _eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge the iHC channels into a single hidden state.

        Args:
            x: Input of shape ``[num_tokens, hc, d]``.

        Returns:
            The merged hidden state ``[num_tokens, d]``.

        """
        if self.hpc_op is not None:
            return self.hpc_op(x)

        shape, x_dtype = x.size(), x.dtype

        x = x.flatten(1).float()  # [num_tokens, hc*d]
        rsqrt = self._inverse_rms(x)
        mixes = self.hc_head_fn(x)[0] * rsqrt  # [num_tokens, hc]
        pre = torch.sigmoid(mixes * self.hc_head_scale.float() + self.hc_head_base.float()) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.reshape(shape), dim=1)  # [num_tokens, d]
        return y.to(x_dtype)

    def _inverse_rms(self, x: torch.Tensor) -> torch.Tensor:
        if not is_forward_context_available():
            # Deferred eager Prefill runs the head on selected rows in sampling.
            return (x.square().mean(-1, keepdim=True) + self.config.rms_norm_eps).rsqrt()
        return _inverse_rms(x, self.config.rms_norm_eps, layer_name=self.metadata_layer_name)

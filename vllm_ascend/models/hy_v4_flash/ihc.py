# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash ihc."""

from typing import cast

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.hy_v4.nvidia.hc import HYV4HCHeadLayer, HYV4HCLayer, HYV4HCPostLayer, HYV4HCPreLayer
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import is_decode_batch, is_prefill_batch
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _FUSED_PRE_CHANNELS as _FUSED_PRE_CHANNELS
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _FUSED_PRE_GATE_BLOCK as _FUSED_PRE_GATE_BLOCK
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _FUSED_PRE_HIDDEN_SIZE as _FUSED_PRE_HIDDEN_SIZE
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _FUSED_PRE_WEIGHT_BLOCK as _FUSED_PRE_WEIGHT_BLOCK
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _PRECISE_MEAN_TILE_ROWS as _PRECISE_MEAN_TILE_ROWS
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _decode_mean_workers as _decode_mean_workers
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _hy4_first_ihc_post as _hy4_first_ihc_post
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _hy4_first_ihc_pre as _hy4_first_ihc_pre
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _ihc_post_kernel as _ihc_post_kernel
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _ihc_pre_gate_logits_kernel as _ihc_pre_gate_logits_kernel
from vllm_ascend.ops.triton.hy_v4_flash.ihc import (
    _ihc_pre_weighted_channels_kernel as _ihc_pre_weighted_channels_kernel,
)
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _parallel_precise_mean as _parallel_precise_mean
from vllm_ascend.ops.triton.hy_v4_flash.ihc import first_ihc_post as first_ihc_post
from vllm_ascend.ops.triton.hy_v4_flash.ihc import first_ihc_pre as first_ihc_pre
from vllm_ascend.ops.triton.hy_v4_flash.ihc import fused_ihc_post as fused_ihc_post
from vllm_ascend.ops.triton.hy_v4_flash.ihc import fused_ihc_pre_tail as fused_ihc_pre_tail

from .attention_metadata import get_flash_attention_metadata

logger = init_logger_ascend(__name__)

# CANN 9.3 ReduceMean on contiguous FP32 width 12288 changes reduction
# order with the number of outer rows. These tile sizes reproduce one row
# bit for bit on 950DT. Any request count can be composed from them.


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
            means = _parallel_precise_mean(squares, default, precise_rows, mean_workers)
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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.broadcast_gate_buffers: dict[int, str] = {}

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
            or x.shape[1:] != (_FUSED_PRE_CHANNELS, _FUSED_PRE_HIDDEN_SIZE)
            or x.shape[0] == 0
            or self.hc_mult != _FUSED_PRE_CHANNELS
        ):
            return False
        weight, scales, bias = self.hc_fn.weight, self.hc_scale, self.hc_base
        if (
            weight.shape != (2 * _FUSED_PRE_CHANNELS, _FUSED_PRE_CHANNELS * _FUSED_PRE_HIDDEN_SIZE)
            or scales.shape != (2,)
            or bias.shape != (2 * _FUSED_PRE_CHANNELS,)
            or weight.dtype != scales.dtype
            or scales.dtype != bias.dtype
            or bias.dtype != torch.float32
            or weight.device != x.device
            or scales.device != x.device
            or bias.device != x.device
            or not weight.is_contiguous()
            or not scales.is_contiguous()
            or not bias.is_contiguous()
            or getattr(self.hc_fn, "bias", None) is not None
        ):
            return False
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
        if x.ndim == 2 and x.shape[0] in self.broadcast_gate_buffers:
            token_ids = get_forward_context().additional_kwargs["hy4_first_ihc_token_ids"]
            gates = getattr(self, self.broadcast_gate_buffers[x.shape[0]])
            return first_ihc_pre(x, token_ids, gates)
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

    def configure_prefill_broadcast(self, embedding, token_budget):
        if not self.enable_ihc or self.hc_pre.cann_pre_op is None or self.hc_pre.magnitude != 2.0:
            return
        pre = self.hc_pre
        width, channels = self.config.hidden_size, pre.hc_mult
        weight = pre.hc_fn.weight
        shard = embedding.sharded_lookup.shard_parameters(embedding)
        if (
            channels != 4
            or not 0 < width <= 4096
            or width % 16
            or weight.shape != (2 * channels, channels * width)
            or weight.dtype != torch.float32
            or pre.hc_scale.shape != (2,)
            or pre.hc_scale.dtype != torch.float32
            or pre.hc_base.shape != (2 * channels,)
            or pre.hc_base.dtype != torch.float32
            or shard is None
            or embedding.weight.shape[1] != width
            or embedding.weight.dtype != torch.bfloat16
        ):
            return
        org_start, org_end, added_start, added_end, added_local, _ = shard
        vocab_size = embedding.num_embeddings
        ranges = [(org_start, org_end, 0), (added_start, added_end, added_local)]
        # CANN changes FP32 accumulation across batch shapes. Use the exact
        # native shape for each table and keep its original path for other
        # shapes. The scheduler budget and its halves cover full and
        # partially filled batches without depending on input lengths.
        rows = token_budget
        while rows > 4096:
            rows //= 2
        with torch.inference_mode():
            while 128 <= rows <= 4096:
                table = torch.zeros((vocab_size + 1, 2 * channels), dtype=torch.float32, device=weight.device)
                scratch = embedding.weight.new_zeros((rows, width))
                for first, last, local in ranges:
                    for start in range(first, last, rows):
                        count = min(rows, last - start)
                        offset = local + start - first
                        scratch[:count].copy_(embedding.weight[offset : offset + count])
                        self._write_broadcast_gates(pre, scratch, table[start : start + count])
                if embedding.tp_rank == 0:
                    scratch.zero_()
                    self._write_broadcast_gates(pre, scratch, table[vocab_size : vocab_size + 1])
                table = embedding._reduce_standard_embedding(table)
                name = f"_broadcast_gates_{rows}"
                pre.register_buffer(name, table, persistent=False)
                pre.broadcast_gate_buffers[rows] = name
                rows //= 2
        if pre.broadcast_gate_buffers:
            logger.info_once(
                "HY4 Prefill first iHC uses native vocab gates for row counts %s", tuple(pre.broadcast_gate_buffers)
            )

    @staticmethod
    def _write_broadcast_gates(pre, scratch, destination):
        repeated = scratch.unsqueeze(1).repeat(1, pre.hc_mult, 1)
        _, post, _, _, _, gates = pre.cann_pre_op(
            repeated,
            pre.hc_fn.weight,
            pre.hc_scale,
            pre.hc_base,
            norm_eps=pre.layernorm_epsilon,
            hc_eps=pre.hc_eps,
            out_flag=1,
            inner_precise=0,
        )
        count = destination.shape[0]
        destination[:, : pre.hc_mult].copy_(gates[:count])
        destination[:, pre.hc_mult :].copy_(post[:count])

    def prepare_input(self, hidden_states):
        if (
            self.enable_ihc
            and hidden_states.ndim == 2
            and hidden_states.shape[0] in self.hc_pre.broadcast_gate_buffers
            and hidden_states.shape[-1] == self.config.hidden_size
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and is_forward_context_available()
        ):
            batch = get_flash_attention_metadata(self.metadata_layer_name)
            token_ids = get_forward_context().additional_kwargs.get("hy4_first_ihc_token_ids")
            if (
                token_ids is not None
                and token_ids.ndim == 1
                and token_ids.is_contiguous()
                and token_ids.device == hidden_states.device
                and token_ids.numel() == hidden_states.shape[0]
                and is_prefill_batch(batch)
            ):
                return hidden_states
        return super().prepare_input(hidden_states)

    def configure_decode_post(self):
        if not self.enable_ihc:
            return
        self.hc_pre.fuse_decode_tail = True
        if self.enable_ihc and is_950():
            self.fuse_decode_post = True
            self.cann_post_op = getattr(torch_npu, "npu_mhc_post", None)
            self.hc_pre.inverse_rms_workers = _decode_mean_workers(torch.npu.current_device())

    def post(self, output_with_bias, residual, post_gates):
        if self.enable_ihc and residual.ndim == 2 and residual.shape[0] in self.hc_pre.broadcast_gate_buffers:
            return first_ihc_post(output_with_bias, residual, post_gates)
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
            if self.use_cann_prefill:
                scaled = output_with_bias.float().unsqueeze(1) * post_gates.unsqueeze(-1)
                return (residual.float() + scaled).to(residual.dtype)
            return fused_ihc_post(output_with_bias, residual, post_gates)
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
        ):
            if self._native_head_phi is None:
                weight = self.hc_head_fn.weight.detach().float()
                alpha = self.hc_head_scale.detach().float()
                bias = self.hc_head_base.detach().float()
                # The head is exactly the pre half of iHC. Supply a zero post
                # projection to reuse the native 2*n interface; post is unused.
                self._native_head_phi = torch.cat((weight, torch.zeros_like(weight)), 0).contiguous()
                self._native_head_alpha = torch.cat((alpha, torch.zeros_like(alpha)), 0).contiguous()
                self._native_head_bias = torch.cat((bias, torch.zeros_like(bias)), 0).contiguous()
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

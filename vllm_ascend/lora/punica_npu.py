# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
from vllm.lora.ops import torch_ops
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS, lora_linear
from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_ASCEND_LORA_EXPAND_RANKS = frozenset({8, 16, 32, 64})
_ASCEND_LORA_ALIGN = 16
_ASCEND_LORA_CUSTOM_OPS = ("bgmv_shrink", "bgmv_expand", "sgmv_shrink", "sgmv_expand")


def _has_ascend_lora_custom_ops() -> bool:
    ascend_ops = getattr(torch.ops, "_C_ascend", None)
    return ascend_ops is not None and all(hasattr(ascend_ops, op_name) for op_name in _ASCEND_LORA_CUSTOM_OPS)


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    _token_offset: int = 0
    _token_sharded: bool = False
    _shrink_rank_align: int = 1

    def __init__(self, max_num_batched_tokens: int, max_batches: int, device: torch.device | str, **kwargs):
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches, device)
        refresh_all_lora_classes()
        # Graph buckets can include padding rows that have never held a request.
        self._token_lora_indices.fill_(-1)
        self._sampler_indices.fill_(-1)
        self._seq_lengths.zero_()
        self._lora_indices_per_batch.fill_(-1)
        self._token_offset = 0
        self._token_sharded = False
        self._max_num_batched_tokens = max_num_batched_tokens
        self._lora_shrink_buffers: dict[tuple[int, int], torch.Tensor] = {}
        self._lora_delta_buffers: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        self._lora_triton_workspaces: dict[int, torch.Tensor] = {}
        self.lora_config = kwargs.get("lora_config")
        ascend_device_type = get_ascend_device_type()
        # Atlas 300I DUO direct shrink kernels write FP32 output via 32-byte DataCopy.
        self._shrink_rank_align = 8 if ascend_device_type == AscendDeviceType._310P else 1
        self._use_torch_ops = (
            not get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS)
            or not _has_ascend_lora_custom_ops()
            or (self.lora_config is not None and self.lora_config.max_lora_rank >= 128)
        )
        ops = torch_ops if self._use_torch_ops else lora_ops
        self.bgmv_expand = ops.bgmv_expand
        self.bgmv_expand_slice = ops.bgmv_expand_slice
        self.bgmv_shrink = ops.bgmv_shrink
        self.sgmv_expand = ops.sgmv_expand
        self.sgmv_expand_slice = ops.sgmv_expand_slice
        self.sgmv_shrink = ops.sgmv_shrink
        single_lora_slot = (
            self.lora_config is not None
            and self.lora_config.max_loras == 1
            and not self.lora_config.fully_sharded_loras
        )
        # The Triton / packed-matmul fast paths stay A2/A3-only. The mask is
        # device-agnostic and also backs the matmul fallback for shapes the
        # direct LoRA kernels reject on other SoCs (e.g. 310P with TP).
        self._single_lora_slot = ascend_device_type in {AscendDeviceType.A2, AscendDeviceType.A3} and single_lora_slot
        self._single_lora_mask = None
        self._wrapper_id = next(_LORA_WRAPPER_IDS)
        _LORA_WRAPPERS[self._wrapper_id] = self
        if single_lora_slot:
            assert self.lora_config is not None
            lora_dtype = self.lora_config.lora_dtype
            if not isinstance(lora_dtype, torch.dtype):
                raise ValueError(f"LoRA dtype must be resolved before creating the Punica wrapper, got {lora_dtype!r}")
            self._single_lora_mask = torch.zeros(
                (max_num_batched_tokens, 1),
                dtype=lora_dtype,
                device=device,
            )

    @contextmanager
    def sharded_token_context(self, token_offset: int) -> Iterator[None]:
        """Scope LoRA token indexing to a rank-local SP slice [token_offset : token_offset + chunk]."""
        prev_offset = self._token_offset
        prev_sharded = self._token_sharded
        self._token_offset = token_offset
        self._token_sharded = True
        try:
            yield
        finally:
            self._token_offset = prev_offset
            self._token_sharded = prev_sharded

    def update_metadata(
        self,
        mapping,
        lora_index_to_id,
        max_loras,
        vocab_size,
        **kwargs,
    ) -> None:
        indices_len = getattr(self, "indices_len", None)
        old_tokens = indices_len[0] if indices_len is not None else None
        old_samples = indices_len[1] if indices_len is not None else None
        old_batch_size = getattr(self, "batch_size", None)
        super().update_metadata(
            mapping,
            lora_index_to_id,
            max_loras,
            vocab_size,
            **kwargs,
        )
        indices_len = getattr(self, "indices_len", None)
        if indices_len is not None:
            tokens, samples = indices_len[:2]
            if tokens is not None:
                # Upstream updates only the live prefix. Invalidate retired
                # padding rows in place so static graph replay never reads stale slots.
                if old_tokens is not None and tokens < old_tokens:
                    self._token_lora_indices[tokens:old_tokens].fill_(-1)
                    if self._single_lora_mask is not None:
                        self._single_lora_mask[tokens:old_tokens].zero_()
                if self._single_lora_mask is not None:
                    self._single_lora_mask[:tokens].copy_(self._token_lora_indices[:tokens].eq(0).unsqueeze(1))
            if samples is not None and old_samples is not None and samples < old_samples:
                self._sampler_indices[samples:old_samples].fill_(-1)
        new_batch_size = getattr(self, "batch_size", None)
        if hasattr(self, "_seq_lengths") and hasattr(self, "_lora_indices_per_batch"):
            if not getattr(mapping, "is_prefill", False):
                if old_batch_size:
                    self._seq_lengths[:old_batch_size].zero_()
                    self._lora_indices_per_batch[:old_batch_size].fill_(-1)
            elif old_batch_size is not None and new_batch_size is not None and new_batch_size < old_batch_size:
                self._seq_lengths[new_batch_size:old_batch_size].zero_()
                self._lora_indices_per_batch[new_batch_size:old_batch_size].fill_(-1)
        # PunicaWrapperBase computes this only for prefill. Decode must also
        # choose between the active-LoRA and base-only quantized MoE paths.
        self.no_lora = not any(lora_id > 0 for lora_id in mapping.index_mapping)

    def _shrink_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        if self.sgmv_shrink is torch_ops.sgmv_shrink:
            self._shrink_slice_fallback(y, x, w_t_all, scale)
            return
        self.sgmv_shrink(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            scale,
        )

    def _shrink_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        if self.bgmv_shrink is torch_ops.bgmv_shrink:
            self._shrink_slice_fallback(y, x, w_t_all, scale)
            return
        self.bgmv_shrink(x, w_t_all, y, self._get_token_lora_indices(x), scale)

    def _expand_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            add_inputs,
        )

    def _expand_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        self.bgmv_expand(x, w_t_all, y, self._get_token_lora_indices(x), add_inputs)

    def _expand_slice_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        if self.sgmv_expand_slice is torch_ops.sgmv_expand_slice:
            self._expand_slice_fallback(y, x, w_t_all, y_offset, y_slice_size, add_inputs)
            return
        self.sgmv_expand_slice(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        if self.bgmv_expand_slice is torch_ops.bgmv_expand_slice:
            self._expand_slice_fallback(y, x, w_t_all, y_offset, y_slice_size, add_inputs)
            return
        self.bgmv_expand_slice(
            x,
            w_t_all,
            y,
            self._get_token_lora_indices(x),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        return lora_ops.slice_token_lora_indices(self._token_lora_indices, x.size(0), self._token_offset)

    def _get_single_lora_mask(self, num_tokens: int) -> torch.Tensor:
        assert self._single_lora_mask is not None
        offset = self._token_offset
        if offset == 0:
            return torch.narrow(self._single_lora_mask, 0, 0, num_tokens)
        buf_len = self._single_lora_mask.size(0)
        if offset + num_tokens <= buf_len:
            return torch.narrow(self._single_lora_mask, 0, offset, num_tokens)
        out = self._single_lora_mask.new_zeros((num_tokens, 1))
        if offset < buf_len:
            valid = buf_len - offset
            out[:valid].copy_(self._single_lora_mask[offset:buf_len])
        return out

    def _in_graph_mode(self) -> bool:
        try:
            return torch.npu.is_current_stream_capturing()
        except Exception:
            return False

    def _use_sgmv(self) -> bool:
        if not self.is_prefill or self._token_sharded or torch.compiler.is_compiling():
            return False
        # SGMV bakes segment counts into captured graphs (and Torch SGMV uses
        # repeat_interleave), so replay with changed segment counts can read
        # retired segments or miss new ones. Use per-token BGMV during capture/compile.
        return not self._in_graph_mode()

    @staticmethod
    def _can_use_ascend_shrink(
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        rank_align: int = 1,
    ) -> bool:
        return (
            x.dtype in (torch.float16, torch.bfloat16)
            and w_t_all.dtype == x.dtype
            and y.dtype == torch.float32
            and x.ndim == 2
            and y.ndim == 2
            and (w_t_all.ndim == 3 or (w_t_all.ndim == 4 and w_t_all.size(1) == 1))
            and x.is_contiguous()
            and y.is_contiguous()
            and w_t_all.is_contiguous()
            and w_t_all.size(-2) == y.size(1)
            and w_t_all.size(-1) == x.size(1)
            and x.size(1) > y.size(1)
            and x.size(1) % _ASCEND_LORA_ALIGN == 0
            and y.size(1) % rank_align == 0
        )

    @staticmethod
    def _can_use_ascend_expand(
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ) -> bool:
        rank = x.size(1)
        return (
            add_inputs
            and y.dtype in (torch.float16, torch.bfloat16)
            and x.dtype == torch.float32
            and w_t_all.dtype == y.dtype
            and x.is_contiguous()
            and y.is_contiguous()
            and w_t_all.is_contiguous()
            and (w_t_all.ndim == 3 or (w_t_all.ndim == 4 and w_t_all.size(1) == 1))
            and w_t_all.size(-2) == y_slice_size
            and w_t_all.size(-1) == rank
            and rank in _ASCEND_LORA_EXPAND_RANKS
            and rank <= y_slice_size
            and y_slice_size % _ASCEND_LORA_ALIGN == 0
            and y_offset % _ASCEND_LORA_ALIGN == 0
            and y.size(1) % _ASCEND_LORA_ALIGN == 0
        )

    # Target per-chunk weight budget (~60 MiB combined gather + FP32 cast
    # for typical shapes; single-token chunks may exceed this for extreme rank x width).
    _EXPAND_FALLBACK_MAX_WEIGHT_ELEMS = 10 * 1024 * 1024

    def _shrink_slice_fallback(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ) -> None:
        lora_ops.lora_shrink_fallback(
            y,
            x,
            w_t_all,
            self._token_lora_indices,
            self._token_offset,
            scale,
            self._EXPAND_FALLBACK_MAX_WEIGHT_ELEMS,
        )

    def _expand_slice_fallback(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ) -> None:
        lora_ops.lora_expand_slice_fallback(
            y,
            x,
            w_t_all,
            self._token_lora_indices,
            self._token_offset,
            y_offset,
            y_slice_size,
            add_inputs,
            self._EXPAND_FALLBACK_MAX_WEIGHT_ELEMS,
        )

    def _apply_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool = True,
    ):
        """
        Perform the ` y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all`
        computation, which is suitable for the
        GEMM of lora'b.
        """
        use_sgmv = self._use_sgmv()
        is_ascend_expand = (
            self.sgmv_expand_slice is lora_ops.sgmv_expand_slice
            if use_sgmv
            else self.bgmv_expand_slice is lora_ops.bgmv_expand_slice
        )
        use_fp32_fallback = (
            is_ascend_expand and not self._can_use_ascend_expand(y, x, w_t_all, y_offset, y_slice_size, add_inputs)
        ) or (self._use_torch_ops and y.dtype == torch.float16 and x.dtype == torch.float32)
        if use_fp32_fallback:
            if use_sgmv and self.no_lora:
                return
            # Use token-indexed per-row fallback for both prefill and decode:
            # unlike torch_ops.{bgmv,sgmv}_expand_slice, it avoids repeat_interleave,
            # preserves static ACLGraph shapes, and keeps FP32 matmul precision
            # (preventing FP16 cast overflow on high-rank FP32 shrink activations).
            self._expand_slice_fallback(y, x, w_t_all, y_offset, y_slice_size, add_inputs)
            return

        expand_slice_fun: Callable = self._expand_slice_prefill if use_sgmv else self._expand_slice_decode
        expand_slice_fun(y, x, w_t_all, y_offset, y_slice_size, add_inputs)

    def _apply_shrink(self, y: torch.Tensor, x: torch.Tensor, w_t_all: torch.Tensor, scale: float):
        """
        Perform the ` y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        use_sgmv = self._use_sgmv()
        is_ascend_shrink = (
            self.sgmv_shrink is lora_ops.sgmv_shrink if use_sgmv else self.bgmv_shrink is lora_ops.bgmv_shrink
        )
        if is_ascend_shrink and not self._can_use_ascend_shrink(y, x, w_t_all, self._shrink_rank_align):
            if not (use_sgmv and self.no_lora):
                self._shrink_slice_fallback(y, x, w_t_all, scale)
            y = y.view_as(y_org)
            return
        shrink_fun: Callable = self._shrink_prefill if use_sgmv else self._shrink_decode
        shrink_fun(y, x, w_t_all, scale)
        y = y.view_as(y_org)

    def add_shrink(
        self,
        y: tuple[torch.Tensor, ...] | torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs,
    ):
        """
        Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.

        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale

        Args:
            y (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Output tensors
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
        """

        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] == 0:
            return
        # TODO fuse these kernels
        for slice_idx in range(len(lora_a_stacked)):
            self._apply_shrink(y[slice_idx], x, lora_a_stacked[slice_idx], scale)

    def add_expand(
        self,
        y: torch.Tensor,
        x: tuple[torch.Tensor, ...] | torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs,
    ) -> None:
        """
        Performs GEMM and bias addition for multiple slices of lora_b.

        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i]
                offset += slice

        Args:
            y (torch.Tensor): Output tensor.
            x (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Input tensors
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight
            output_slices (Tuple[int, ...]): Every slice's size
            offset_start (int): The starting position of y, defaults to 0
            add_inputs (bool):  Defaults to True.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        if y.shape[0] == 0:
            return
        offset_left = offset_start
        for slice_idx in range(len(lora_b_stacked)):
            self._apply_expand(
                y,
                x[slice_idx],
                lora_b_stacked[slice_idx],
                offset_left,
                output_slices[slice_idx],
                add_inputs=add_inputs,
            )
            offset_left += output_slices[slice_idx]
        y = y.view_as(y_org)

    def add_lora_embedding(
        self, y: torch.Tensor, x: torch.Tensor, lora_b_stacked: torch.Tensor, add_inputs: bool = True, **kwargs
    ) -> None:
        """
        Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_b_stacked (torch.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
        """

        # Embedding layer only need expand op
        expand_fun: Callable = self._expand_prefill if self._use_sgmv() else self._expand_decode
        x = x.to(torch.float32)
        expand_fun(y, x, lora_b_stacked, add_inputs)

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> None:
        """
        Applicable to linear-related lora.

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0) @ lora_a_stacked[
                    indices[i], layer_idx, :, :] @ lora_b_stacked[
                    indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)+lora_bias_stacked[i]

        Args:
            y (torch.Tensor): Output tensor. Will be changed in-place.
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weight.
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight.
            lora_bias_stacked (Optional[Tuple[torch.Tensor, ...]]): lora's bias.
            scale (float): Scaling factor.
            output_slices (Tuple[int, ...]): Every slice's size.
            buffer (Optional[Tuple[torch.Tensor, ...]]): Defaults to None.
        """

        if self.no_lora:
            return

        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)

        if buffer is not None:
            self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
            self.add_expand(y, buffer, lora_b_stacked, output_slices, **kwargs)
            return

        lora_linear(
            self._wrapper_id,
            y,
            x,
            list(lora_a_stacked),
            list(lora_b_stacked),
            scale,
            list(output_slices),
            kwargs.get("packed_lora_a"),
            kwargs.get("packed_lora_b"),
            kwargs.get("add_inputs", True),
            self._token_offset,
            self._token_sharded,
        )

    def _lora_linear_kernel(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        add_inputs: bool = True,
    ) -> None:
        lora_a = tuple(lora_a_stacked)
        lora_b = tuple(lora_b_stacked)
        slices = tuple(output_slices)

        r = lora_b[0].size(-1)
        buffer = self._get_shrink_buffer(len(slices), x.size(0), r, x.device)
        self.add_shrink(buffer, x, lora_a, scale)
        self.add_expand(y, buffer, lora_b, slices, add_inputs=add_inputs)

    def get_lora_delta_buffer(
        self,
        num_tokens: int,
        output_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return zeroed scratch for serial projection calls on this wrapper.

        The caller must consume the delta before the next request on the same
        stream. DSA disables compressor stream overlap for LoRA. Sharing by
        output width avoids retaining a full token buffer for every layer;
        reserving the token capacity keeps storage stable across graph sizes.
        """
        key = (output_size, dtype, device)
        buffer = self._lora_delta_buffers.get(key)
        if buffer is None or buffer.shape[0] < num_tokens:
            buffer = torch.empty(
                (max(num_tokens, self._max_num_batched_tokens), output_size),
                dtype=dtype,
                device=device,
            )
            self._lora_delta_buffers[key] = buffer
        return buffer[:num_tokens].zero_()

    def _get_shrink_buffer(
        self,
        n_slices: int,
        num_tokens: int,
        rank: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        key = (n_slices, rank)
        buf = self._lora_shrink_buffers.get(key)
        if buf is None or buf.shape[1] < num_tokens:
            alloc_rows = max(num_tokens, self._max_num_batched_tokens)
            buf = torch.zeros(
                (n_slices, alloc_rows, rank),
                dtype=torch.float32,
                device=device,
            )
            self._lora_shrink_buffers[key] = buf
        return tuple(buf[i][:num_tokens] for i in range(n_slices))

    @staticmethod
    def _apply_matmul_delta(
        target: torch.Tensor,
        x: torch.Tensor,
        a_mat: torch.Tensor,
        b_mat: torch.Tensor,
        inactive_mask: torch.Tensor,
        scale: float,
        add_inputs: bool,
    ) -> None:
        # Accumulate FP16 (or mixed-dtype, e.g. FP32 router x/y) in FP32 so active
        # rows whose intermediate shrink exceeds FP16 max (65504) stay finite when
        # the final delta fits in FP16, and zero inactive rows via masked_fill_.
        use_fp32 = torch.float16 in (x.dtype, a_mat.dtype, b_mat.dtype) or not (x.dtype == a_mat.dtype == b_mat.dtype)
        dtype = torch.float32 if use_fp32 else x.dtype
        shrink = torch.matmul(x.to(dtype), a_mat.to(dtype).transpose(0, 1))
        shrink.masked_fill_(inactive_mask, 0.0)
        if scale != 1.0:
            shrink.mul_(scale)
        delta = torch.matmul(shrink, b_mat.to(torch.float32) if use_fp32 else b_mat)
        if not add_inputs:
            target.copy_(delta.to(target.dtype))
        elif use_fp32:
            target.copy_((target.to(torch.float32) + delta).to(target.dtype))
        else:
            target.add_(delta.to(target.dtype))

    def _lora_linear_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        packed_lora_a: torch.Tensor | None,
        packed_lora_b: torch.Tensor | None,
        add_inputs: bool,
    ) -> None:
        x = x.reshape(-1, x.shape[-1])
        y = y.view(-1, y.shape[-1])
        adapter_mask = self._get_single_lora_mask(x.size(0))
        # Zero inactive rows via masked_fill_ instead of multiplying by 0 so
        # shrink overflows on non-LoRA tokens cannot yield inf * 0 = NaN.
        inactive_mask = adapter_mask == 0

        if len(lora_b_stacked) == 1:
            a_mat = lora_a_stacked[0][0, 0]
            b_mat = lora_b_stacked[0][0, 0, : output_slices[0]].transpose(0, 1)
            self._apply_matmul_delta(y, x, a_mat, b_mat, inactive_mask, scale, add_inputs)
            return

        if packed_lora_a is not None and packed_lora_b is not None:
            self._apply_matmul_delta(y, x, packed_lora_a[0, 0], packed_lora_b[0, 0], inactive_mask, scale, add_inputs)
            return

        offset = 0
        for slice_idx, out_size in enumerate(output_slices):
            a_mat = lora_a_stacked[slice_idx][0, 0]
            b_mat = lora_b_stacked[slice_idx][0, 0, :out_size].transpose(0, 1)
            y_slice = y[:, offset : offset + out_size]
            self._apply_matmul_delta(y_slice, x, a_mat, b_mat, inactive_mask, scale, add_inputs)
            offset += out_size

    def add_lora_fused_moe(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        *,
        topk_weights: torch.Tensor | None = None,
        sorted_token_ids: torch.Tensor | None = None,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor | None = None,
        max_lora_rank: int = 0,
        top_k_num: int = 1,
        shrink_config=None,
        expand_config=None,
        adapter_enabled: torch.Tensor,
        mul_routed_weight: bool = False,
        fully_sharded: bool = False,
        offset: int = 0,
        token_lora_mapping: torch.Tensor | None = None,
    ) -> None:
        """
        Ascend-native fused MoE LoRA (v2): static-shape per-row gather via the
        same bgmv_shrink/bgmv_expand AscendC kernels (csrc/kernels/bgmv_*.cpp)
        used by the dense Linear LoRA layers, instead of grouping rows by a
        data-dependent ``torch.unique`` over active LoRA ids. The previous
        ``torch.unique``/``nonzero`` version produced output whose *shape*
        depended on tensor values, which ACL Graph capture cannot record
        (it failed with an `aclnnUnique2` error as soon as `enforce_eager`
        was turned off) -- every tensor below has a shape that depends only
        on input shapes, never on values, so this stays graph-capturable.

        Rows are already one-token-per-row (top_k_num=1). Each row needs the
        LoRA slot for (lora_id, expert_id), so we fold both into a single
        gather index into a ``[max_loras * num_experts, ...]`` view of the
        existing per-(lora, expert) weight stacks:
            combined_idx[row] = lora_id[row] * num_experts + expert_id[row]
        or -1 when the row has no active adapter, mirroring the -1 sentinel
        ``PunicaWrapperBase.token_lora_indices`` already uses. bgmv_shrink/
        bgmv_expand skip any row whose index is negative (leaving the
        zero-initialized shrink buffer / unmodified ``y`` in place), so
        inactive rows get a zero delta for free -- no Python-level branching
        needed.
        """
        del sorted_token_ids, num_tokens_post_padded, max_lora_rank
        del shrink_config, expand_config, fully_sharded
        assert top_k_num == 1, "Ascend MoE LoRA v1 expects pre-expanded rows (top_k_num=1)."
        if token_lora_mapping is None:
            token_lora_mapping = self.token_lora_indices

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        expert_idx = expert_ids.view(-1).to(torch.long)
        num_experts = lora_a_stacked[0].shape[1]

        lora_idx_safe = token_lora_mapping.clamp(min=0)
        enabled = (token_lora_mapping >= 0) & adapter_enabled[lora_idx_safe].bool()
        combined_idx = torch.where(
            enabled,
            lora_idx_safe * num_experts + expert_idx,
            torch.full_like(token_lora_mapping, -1),
        ).contiguous()

        # bgmv_shrink writes fp32 (its Y_T); bgmv_expand reads fp32 (its X_T),
        # so the shrink buffer is fp32.
        rank = lora_a_stacked[0].shape[-2]
        shrink_out = torch.zeros((x2d.shape[0], rank), dtype=torch.float32, device=x2d.device)

        cur_offset = offset
        for slice_idx in range(len(lora_a_stacked)):
            # lora_a_stacked[s]/lora_b_stacked[s]: [max_loras, num_experts, rank, *].
            # Flattening the leading two dims turns "gather by (lora, expert)"
            # into "the plain per-row gather" to reuse bgmv_shrink/bgmv_expand.
            a = lora_a_stacked[slice_idx]
            b = lora_b_stacked[slice_idx]
            out_size = b.shape[-2]
            a_flat = a.view(-1, rank, a.shape[-1])
            b_flat = b.view(-1, out_size, rank)

            self.bgmv_shrink(x2d, a_flat, shrink_out, combined_idx, 1.0)

            delta = shrink_out
            if mul_routed_weight and topk_weights is not None:
                delta = shrink_out * topk_weights.view(-1, 1)

            self.bgmv_expand_slice(delta, b_flat, y2d, combined_idx, cur_offset, out_size, add_inputs=True)
            cur_offset += out_size

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """
        Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_a_stacked (torch.Tensor): lora_a's weights.
            lora_b_stacked (torch.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[torch.Tensor]):Default to None.
        """
        if self.no_lora:
            return
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)

        indices = torch.narrow(self._sampler_indices, 0, 0, x.size(0))

        if y.size(1) < r:
            # Ascend bgmv_expand requires hidden_out >= hidden_in (LoRA rank).
            # The sequence-classification LoRA head (#53555) can have
            # num_labels < rank, so use the matmul fallback.
            self._add_lora_logits_matmul(y, x, lora_a_stacked, lora_b_stacked, scale, indices)
            y = y.view_as(y_org)
            return

        if buffer is None:
            buffer = torch.zeros((x.size(0), r), dtype=torch.float32, device=x.device)

        self.bgmv_shrink(x, lora_a_stacked, buffer, indices, scale)
        if y.dtype in (torch.half, torch.bfloat16):
            self.bgmv_expand(buffer, lora_b_stacked, y, indices, add_inputs=True)
        else:
            # Ascend bgmv_expand only writes half/bf16 outputs. Compute
            # the LoRA delta into a workspace of the weight dtype (matching
            # the kernel's output dtype) and merge it back, so fp32
            # classification outputs (classifier LoRA, #53555) work on
            # vLLM main without quantizing the base logits.
            op_dtype = lora_b_stacked.dtype
            delta = torch.zeros(y.shape, dtype=op_dtype, device=y.device)
            self.bgmv_expand(buffer, lora_b_stacked, delta, indices, add_inputs=True)
            y.add_(delta.to(y.dtype))

        y = y.view_as(y_org)

    def _add_lora_logits_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale: float,
        indices: torch.Tensor,
    ) -> None:
        """Per-adapter matmul fallback for add_lora_logits (see call site)."""
        active = indices >= 0
        idx = indices.clamp(min=0)
        lora_a = lora_a_stacked[idx]
        lora_b = lora_b_stacked[idx]
        if lora_a.ndim == 4:
            lora_a = lora_a[:, 0]
        if lora_b.ndim == 4:
            lora_b = lora_b[:, 0]

        delta = torch.bmm(x.to(torch.float32).unsqueeze(1), lora_a.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta = torch.bmm(delta.unsqueeze(1), lora_b.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta.mul_(scale)
        delta.masked_fill_(~active.unsqueeze(1), 0)
        y.add_(delta.to(y.dtype))

    def apply_lora_full_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight_stacked: torch.Tensor,
        bias_stacked: torch.Tensor,
        module_enabled: torch.Tensor,
    ) -> None:
        """Apply request-routed full linear weights to selected rows.

        Mirrors vLLM's CPU implementation (the stacked weight carries the full
        linear weight, so rank == out_features). The Ascend BGMV shrink kernel
        is intentionally avoided here: it requires half/bf16 inputs and
        ``hidden_in > hidden_out``, neither of which holds for a classification
        head, and it writes in the input dtype rather than fp32.
        """
        indices = self.sampler_indices
        selected = weight_stacked[indices.clamp_min(0)]
        if selected.dim() == 4:
            selected = selected.squeeze(1)
        adapter_y = torch.einsum("bi,boi->bo", x.to(torch.float32), selected.to(torch.float32))
        result = self._select_full_linear_output(y, adapter_y, bias_stacked, module_enabled)
        y.copy_(result)

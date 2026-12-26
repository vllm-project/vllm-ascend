# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from types import ModuleType

import torch
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS, _lora_is_capturing, lora_linear
from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_CSRC_ALIGN_BYTES = 32
_CSRC_EXPAND_TILE_Y = 4096
_CSRC_EXPAND_REPEAT_ELEMS = 64
_CSRC_SUPPORTED_EXPAND_RANKS = (8, 16, 32, 64)


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    _use_triton_lora = False

    def __init__(self, max_num_batched_tokens: int, max_batches: int, device: torch.device | str, **kwargs):
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches, device)
        refresh_all_lora_classes()
        self._max_num_batched_tokens = max_num_batched_tokens
        self._lora_shrink_buffers: dict[tuple[int, int], torch.Tensor] = {}
        self._lora_delta_buffers: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        self._lora_triton_workspaces: dict[int, torch.Tensor] = {}
        self.lora_config = kwargs.get("lora_config")
        ascend_device_type = get_ascend_device_type()
        self.ascend_device_type = ascend_device_type
        self._use_triton_lora = ascend_device_type in (AscendDeviceType.A3, AscendDeviceType.A5)
        self._use_torch_ops = not self._use_triton_lora and (
            not get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS)
            or (self.lora_config is not None and self.lora_config.max_lora_rank >= 128)
        )
        ops: ModuleType
        if self._use_triton_lora:
            from vllm_ascend.lora import triton_ops

            ops = triton_ops
            self._profiled_lora_shapes: set[tuple] = set()
            # Graph buckets can include rows that have never held a request.
            self._token_lora_indices.fill_(-1)
            self._sampler_indices.fill_(-1)
        elif self._use_torch_ops:
            from vllm.lora.ops import torch_ops

            ops = torch_ops
        else:
            from vllm_ascend.lora import lora_ops

            ops = lora_ops
        self._use_csrc_lora_ops = not self._use_triton_lora and not self._use_torch_ops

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
        # The existing single-slot packed optimization is separate from
        # the general BGMV / SGMV backend.
        self._single_lora_slot = ascend_device_type in {AscendDeviceType.A2, AscendDeviceType.A3} and single_lora_slot
        self._single_lora_mask = None
        self.active_lora_slots: set[int] | None = None
        self._wrapper_id = next(_LORA_WRAPPER_IDS)
        _LORA_WRAPPERS[self._wrapper_id] = self
        if single_lora_slot:
            assert self.lora_config is not None
            lora_dtype = self.lora_config.lora_dtype
            if not isinstance(lora_dtype, torch.dtype):
                raise ValueError(f"LoRA dtype must be resolved before creating the Punica wrapper, got {lora_dtype!r}")
            self._single_lora_mask = torch.empty(
                (max_num_batched_tokens, 1),
                dtype=lora_dtype,
                device=device,
            )

            if self._use_triton_lora:
                self._single_lora_mask.zero_()

    def update_metadata(
        self,
        mapping,
        lora_index_to_id,
        max_loras,
        vocab_size,
        **kwargs,
    ) -> None:
        old_tokens, old_samples = self.indices_len[:2]
        super().update_metadata(
            mapping,
            lora_index_to_id,
            max_loras,
            vocab_size,
            **kwargs,
        )
        if self._use_triton_lora:
            # Upstream updates only the live prefixes. Invalidate retired rows
            # before replaying a graph whose bucket includes padding.
            tokens, samples = self.indices_len[:2]
            assert tokens is not None and samples is not None
            if old_tokens and tokens < old_tokens:
                self._token_lora_indices[tokens:old_tokens].fill_(-1)
                if self._single_lora_mask is not None:
                    self._single_lora_mask[tokens:old_tokens].zero_()
            if old_samples and samples < old_samples:
                self._sampler_indices[samples:old_samples].fill_(-1)
        if self._single_lora_mask is not None:
            token_count = self.indices_len[0]
            assert token_count is not None
            self._single_lora_mask[:token_count].copy_(self._token_lora_indices[:token_count].eq(0).unsqueeze(1))
        # PunicaWrapperBase computes no_lora only for prefill. Decode and zero-logit
        # chunked-prefill chunks (where prompt_mapping is empty) must read index_mapping.
        request_ids = {lora_id for lora_id in set(mapping.index_mapping) if lora_id > 0}
        self.no_lora = not request_ids
        self.active_lora_slots = (
            {slot for slot, lora_id in enumerate(lora_index_to_id) if lora_id in request_ids} if request_ids else set()
        )

    def _bgmv_shrink_fallback(
        self,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y: torch.Tensor,
        indices: torch.Tensor,
        scale: float,
    ) -> None:
        if x.size(0) == 0:
            return
        active = (indices >= 0).unsqueeze(1)
        w = w_t_all[indices.clamp(min=0)]
        if w.ndim == 4:
            w = w[:, 0]
        x_safe = torch.where(active, x.to(torch.float32), 0.0)
        out = torch.bmm(x_safe.unsqueeze(1), w.to(torch.float32).transpose(1, 2)).squeeze(1)
        if scale != 1.0:
            out.mul_(scale)
        y[:, : out.size(1)].copy_(torch.where(active, out, 0.0).to(y.dtype))

    def _bgmv_expand_fallback(
        self,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y: torch.Tensor,
        indices: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ) -> None:
        if x.size(0) == 0:
            return
        active = (indices >= 0).unsqueeze(1)
        w = w_t_all[indices.clamp(min=0)]
        if w.ndim == 4:
            w = w[:, 0]
        w = w[:, :y_slice_size, :]
        x_safe = torch.where(active, x.to(torch.float32), 0.0)
        delta = torch.bmm(x_safe.unsqueeze(1), w.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta = torch.where(active, delta, 0.0).to(y.dtype)
        target = y[:, y_offset : y_offset + delta.size(1)]
        if add_inputs:
            target.add_(delta)
        else:
            target.copy_(torch.where(active, delta, target))

    def _csrc_tensors_ready(
        self,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y: torch.Tensor,
        dtype: torch.dtype,
        *,
        y_contig: bool | None = None,
    ) -> bool:
        dtype_ok = dtype is torch.float16 or (
            dtype is torch.bfloat16 and getattr(self, "ascend_device_type", None) is not AscendDeviceType._310P
        )
        return (
            dtype_ok
            and x.ndim == y.ndim == 2
            and x.size(0) > 0
            and y.size(0) > 0
            and (w_t_all.ndim == 3 or (w_t_all.ndim == 4 and w_t_all.size(1) == 1))
            and w_t_all.dtype == dtype
            and x.is_contiguous()
            and w_t_all.is_contiguous()
            and (y.is_contiguous() if y_contig is None else y_contig)
        )

    def _can_use_csrc_shrink(
        self, x: torch.Tensor, w_t_all: torch.Tensor, y: torch.Tensor, *, allow_cast: bool = False
    ) -> bool:
        if not getattr(self, "_use_csrc_lora_ops", False):
            return True
        eff_dtype = w_t_all.dtype if (allow_cast and w_t_all.is_floating_point()) else x.dtype
        hidden_in, rank = (x.size(1), y.size(1)) if (x.ndim == 2 and y.ndim == 2) else (0, 0)
        return (
            y.dtype == torch.float32
            and not (w_t_all.dtype == torch.float16 and x.dtype != torch.float16)
            and self._csrc_tensors_ready(x, w_t_all, y, eff_dtype)
            and hidden_in > rank > 0
            and w_t_all.shape[-2:] == (rank, hidden_in)
            and (hidden_in * w_t_all.element_size()) % _CSRC_ALIGN_BYTES == 0
            and (rank * y.element_size()) % _CSRC_ALIGN_BYTES == 0
        )

    def _can_use_csrc_expand(
        self,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
        *,
        y_dtype: torch.dtype | None = None,
        y_full_dim: int | None = None,
        y_contig: bool | None = None,
    ) -> bool:
        if not getattr(self, "_use_csrc_lora_ops", False):
            return True
        eff_dtype = y.dtype if y_dtype is None else y_dtype
        rank = x.size(1) if x.ndim == 2 else 0
        full_dim = (y.size(1) if y_full_dim is None else y_full_dim) if y.ndim == 2 else 0
        elem_size = w_t_all.element_size()
        return (
            add_inputs
            and x.dtype == torch.float32
            and self._csrc_tensors_ready(x, w_t_all, y, eff_dtype, y_contig=y_contig)
            and rank in _CSRC_SUPPORTED_EXPAND_RANKS
            and rank <= y_slice_size
            and 0 <= y_offset <= full_dim - y_slice_size
            and w_t_all.shape[-2:] == (y_slice_size, rank)
            and all((d * elem_size) % _CSRC_ALIGN_BYTES == 0 for d in (y_slice_size, full_dim, y_offset))
            and ((y_slice_size % _CSRC_EXPAND_TILE_Y) * rank) % _CSRC_EXPAND_REPEAT_ELEMS == 0
        )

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
        if not self._can_use_csrc_shrink(x, w_t_all, y, allow_cast=True):
            self._bgmv_shrink_fallback(x, w_t_all, y, self._get_token_lora_indices(x), scale)
            return
        x = self._cast_for_shrink(x, w_t_all)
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
        indices: torch.Tensor | None = None,
    ):
        idx = self._get_token_lora_indices(x) if indices is None else indices
        if not self._can_use_csrc_shrink(x, w_t_all, y, allow_cast=True):
            self._bgmv_shrink_fallback(x, w_t_all, y, idx, scale)
            return
        x = self._cast_for_shrink(x, w_t_all)
        self.bgmv_shrink(x, w_t_all, y, idx, scale)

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
        if not self._can_use_csrc_expand(x, w_t_all, y, 0, y.size(1), add_inputs):
            self._bgmv_expand_fallback(x, w_t_all, y, self._get_token_lora_indices(x), 0, y.size(1), add_inputs)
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
        indices: torch.Tensor | None = None,
    ):
        idx = self._get_token_lora_indices(x) if indices is None else indices
        if not self._can_use_csrc_expand(x, w_t_all, y, 0, y.size(1), add_inputs):
            self._bgmv_expand_fallback(x, w_t_all, y, idx, 0, y.size(1), add_inputs)
            return
        self.bgmv_expand(x, w_t_all, y, idx, add_inputs)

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
        if not self._can_use_csrc_expand(x, w_t_all, y, y_offset, y_slice_size, add_inputs):
            self._bgmv_expand_fallback(
                x, w_t_all, y, self._get_token_lora_indices(x), y_offset, y_slice_size, add_inputs
            )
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
        if not self._can_use_csrc_expand(x, w_t_all, y, y_offset, y_slice_size, add_inputs):
            self._bgmv_expand_fallback(
                x, w_t_all, y, self._get_token_lora_indices(x), y_offset, y_slice_size, add_inputs
            )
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
        return torch.narrow(self._token_lora_indices, 0, 0, x.size(0))

    def _in_graph_mode(self) -> bool:
        try:
            return torch.npu.is_current_stream_capturing() is True
        except Exception:
            return False

    def _use_sgmv(self) -> bool:
        if not self.is_prefill:
            return False
        if self._use_triton_lora:
            # Standalone TP projections and embeddings may be traced before
            # capture. A fixed segment count can miss new segments on replay.
            return not (torch.compiler.is_compiling() or _lora_is_capturing())
        # Torch SGMV uses repeat_interleave without output_size, which needs
        # synchronization to determine the output shape. During capture, use
        # Torch BGMV with the existing per-token indices. Eager still uses SGMV.
        return not (self._use_torch_ops and self._in_graph_mode())

    def _cast_for_shrink(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self._use_triton_lora or not weight.is_floating_point() or x.dtype == weight.dtype:
            return x
        return x.to(weight.dtype)

    def _expand_with_dtype_guard(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        run_expand: Callable[[torch.Tensor, torch.Tensor, int, bool], object],
        *,
        y_offset: int = 0,
        y_slice_size: int | None = None,
        add_inputs: bool = True,
        token_indices: torch.Tensor | None = None,
    ) -> None:
        """Invoke a LoRA expand kernel with strict weight-to-output dtype parity."""
        x_fp32 = x if x.dtype == torch.float32 else x.to(torch.float32)
        if self._use_triton_lora or (
            y.dtype == weight.dtype and (add_inputs or not getattr(self, "_use_csrc_lora_ops", False))
        ):
            run_expand(y, x_fp32, y_offset, add_inputs)
            return
        slice_size = y.size(1) if y_slice_size is None else y_slice_size
        op_dtype = weight.dtype if weight.dtype in (torch.half, torch.bfloat16) else torch.bfloat16
        if (y.dtype == torch.float32 and weight.dtype == torch.float16) or (
            getattr(self, "_use_csrc_lora_ops", False)
            and not self._can_use_csrc_expand(
                x_fp32,
                weight,
                y,
                0,
                slice_size,
                True,
                y_dtype=op_dtype,
                y_full_dim=slice_size,
                y_contig=True,
            )
        ):
            indices = self._get_token_lora_indices(x) if token_indices is None else token_indices
            self._bgmv_expand_fallback(x_fp32, weight, y, indices, y_offset, slice_size, add_inputs)
            return
        delta = torch.zeros((y.size(0), slice_size), dtype=op_dtype, device=y.device)
        run_expand(delta, x_fp32, 0, True)
        target = y[:, y_offset : y_offset + slice_size]
        if add_inputs:
            target.add_(delta.to(y.dtype))
        else:
            indices = self._get_token_lora_indices(x) if token_indices is None else token_indices
            target.copy_(torch.where((indices >= 0).unsqueeze(-1), delta.to(y.dtype), target))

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
        if use_sgmv and self.no_lora:
            return
        expand_fn: Callable = self._expand_slice_prefill if use_sgmv else self._expand_slice_decode
        run = lambda out, inp, off, add_in: expand_fn(out, inp, w_t_all, off, y_slice_size, add_in)
        self._expand_with_dtype_guard(
            y, x, w_t_all, run, y_offset=y_offset, y_slice_size=y_slice_size, add_inputs=add_inputs
        )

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
        if self._use_sgmv():
            self._shrink_prefill(y, x, w_t_all, scale)
        else:
            self._shrink_decode(y, x, w_t_all, scale)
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

        x = x.view(-1, x.shape[-1])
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
        use_sgmv = self._use_sgmv()
        if use_sgmv and self.no_lora:
            return
        run = lambda out, inp, _off, add_in: (
            self._expand_prefill(out, inp, lora_b_stacked, add_in)
            if use_sgmv
            else self._expand_decode(out, inp, lora_b_stacked, add_in)
        )
        self._expand_with_dtype_guard(y, x, lora_b_stacked, run, add_inputs=add_inputs)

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

        if self._use_triton_lora:
            from vllm_ascend.lora import triton_ops

            return triton_ops.lora_linear(self, x, y, lora_a, lora_b, slices, scale, add_inputs)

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
        if self._use_triton_lora:
            return buf[:, :num_tokens].unbind(0)
        return tuple(buf[i][:num_tokens] for i in range(n_slices))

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
        x = x.view(-1, x.shape[-1])
        y = y.view(-1, y.shape[-1])
        assert self._single_lora_mask is not None
        active_mask = self._single_lora_mask[: x.size(0)].bool()
        # Zero inactive rows before any cross-dtype cast and mask the full delta
        # with boolean torch.where so overflowed/large base rows never form inf * 0 = NaN.
        x_masked = torch.where(active_mask, x, x.new_zeros(()))

        def _apply_matmul_slice(target: torch.Tensor, a_mat: torch.Tensor, b_mat: torch.Tensor) -> None:
            has_fp16_w = a_mat.dtype == torch.float16 or b_mat.dtype == torch.float16
            compute_dtype = (
                torch.float32
                if has_fp16_w and (target.dtype == torch.float32 or x_masked.dtype != torch.float16)
                else a_mat.dtype
            )
            x_in = x_masked if x_masked.dtype == compute_dtype else x_masked.to(compute_dtype)
            a_in = a_mat if a_mat.dtype == compute_dtype else a_mat.to(compute_dtype)
            b_in = b_mat if b_mat.dtype == compute_dtype else b_mat.to(compute_dtype)
            shrink = torch.matmul(x_in, a_in.transpose(0, 1))
            if scale != 1.0:
                shrink.mul_(scale)
            delta = torch.where(active_mask, torch.matmul(shrink, b_in), x_in.new_zeros(()))
            if delta.dtype != target.dtype:
                delta = delta.to(target.dtype)
            target.add_(delta) if add_inputs else target.copy_(delta)

        if len(lora_b_stacked) == 1:
            a_mat = lora_a_stacked[0][0, 0]
            b_mat = lora_b_stacked[0][0, 0, : output_slices[0]].transpose(0, 1)
            _apply_matmul_slice(y, a_mat, b_mat)
            return

        if packed_lora_a is not None and packed_lora_b is not None:
            _apply_matmul_slice(y, packed_lora_a[0, 0], packed_lora_b[0, 0])
            return

        offset = 0
        for slice_idx, out_size in enumerate(output_slices):
            a_mat = lora_a_stacked[slice_idx][0, 0]
            b_mat = lora_b_stacked[slice_idx][0, 0, :out_size].transpose(0, 1)
            _apply_matmul_slice(y[:, offset : offset + out_size], a_mat, b_mat)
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
        same bgmv_shrink/bgmv_expand pair selected by the wrapper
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
        del shrink_config, expand_config
        if fully_sharded:
            raise NotImplementedError("Ascend fused MoE LoRA does not support fully_sharded_loras with tp_size > 1.")
        assert top_k_num == 1, "Ascend MoE LoRA v1 expects pre-expanded rows (top_k_num=1)."
        if not lora_a_stacked or not lora_b_stacked:
            return
        assert len(lora_a_stacked) == len(lora_b_stacked)
        if token_lora_mapping is None:
            token_lora_mapping = self.token_lora_indices

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        expert_idx = expert_ids.view(-1).to(torch.long)
        num_experts = max(max(a.shape[1], b.shape[1]) for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True))
        for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True):
            assert a.shape[1] in (1, num_experts) and b.shape[1] in (1, num_experts), (
                f"Unexpected MoE LoRA expert dimension: a.shape[1]={a.shape[1]}, "
                f"b.shape[1]={b.shape[1]}, num_experts={num_experts}."
            )

        num_slots = adapter_enabled.numel()
        if num_slots == 0:
            return

        lora_mapping = token_lora_mapping.to(torch.long)
        lora_idx_safe = lora_mapping.clamp(min=0, max=num_slots - 1)
        valid_slot = (lora_mapping >= 0) & (lora_mapping < num_slots)
        valid_expert = (expert_idx >= 0) & (expert_idx < num_experts)
        enabled = valid_slot & valid_expert & adapter_enabled[lora_idx_safe].bool()
        inactive = torch.full_like(lora_mapping, -1)
        per_expert_idx = torch.where(enabled, lora_idx_safe * num_experts + expert_idx, inactive).contiguous()
        has_shared_factor = num_experts > 1 and any(
            a.shape[1] == 1 or b.shape[1] == 1 for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True)
        )
        shared_idx = torch.where(enabled, lora_idx_safe, inactive).contiguous() if has_shared_factor else per_expert_idx

        # bgmv_shrink writes fp32 (its Y_T); bgmv_expand reads fp32 (its X_T),
        # so the shrink buffer is fp32.
        rank = lora_a_stacked[0].shape[-2]
        shrink_out = torch.zeros((x2d.shape[0], rank), dtype=torch.float32, device=x2d.device)

        cur_offset = offset
        for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True):
            # lora_a_stacked[s]/lora_b_stacked[s]: [max_loras, num_experts_or_1, rank/*, *].
            # Flattening the leading two dims turns "gather by (lora, expert)"
            # into "the plain per-row gather" to reuse bgmv_shrink/bgmv_expand.
            out_size = b.shape[-2]
            a_flat = a.view(-1, a.shape[-2], a.shape[-1])
            b_flat = b.view(-1, out_size, b.shape[-1])
            shrink_idx = shared_idx if a.shape[1] == 1 else per_expert_idx
            expand_idx = shared_idx if b.shape[1] == 1 else per_expert_idx

            self._shrink_decode(shrink_out, x2d, a_flat, 1.0, indices=shrink_idx)
            delta = (
                shrink_out * topk_weights.view(-1, 1)
                if (mul_routed_weight and topk_weights is not None)
                else shrink_out
            )
            run = lambda out, inp, off, add_in, bw=b_flat, ei=expand_idx, sl=out_size: (
                self._bgmv_expand_fallback(inp, bw, out, ei, off, sl, add_in)
                if not self._can_use_csrc_expand(inp, bw, out, off, sl, add_in)
                else self.bgmv_expand_slice(inp, bw, out, ei, off, sl, add_inputs=add_in)
            )
            self._expand_with_dtype_guard(
                y2d, delta, b_flat, run, y_offset=cur_offset, y_slice_size=out_size, token_indices=expand_idx
            )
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

        if not self._use_triton_lora and y.size(1) < r:
            # Ascend bgmv_expand requires hidden_out >= hidden_in (LoRA rank).
            # The sequence-classification LoRA head (#53555) can have
            # num_labels < rank, so use the matmul fallback.
            self._add_lora_logits_matmul(y, x, lora_a_stacked, lora_b_stacked, scale, indices)
            y = y.view_as(y_org)
            return

        if buffer is None:
            buffer = torch.zeros((x.size(0), r), dtype=torch.float32, device=x.device)

        if self._use_triton_lora and not torch.compiler.is_compiling() and get_mrv2_in_profile_run() and x.size(0) > 1:
            from vllm_ascend.lora.triton_ops import warmup_logits

            warmup_logits(x, lora_a_stacked, buffer, lora_b_stacked, y, scale)
        self._shrink_decode(buffer, x, lora_a_stacked, scale, indices=indices)
        run = lambda out, inp, _off, add_in: self._expand_decode(out, inp, lora_b_stacked, add_in, indices=indices)
        self._expand_with_dtype_guard(y, buffer, lora_b_stacked, run, token_indices=indices)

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
        y[:, : delta.size(1)].add_(delta.to(y.dtype))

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

# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from types import ModuleType

import torch
from vllm.lora.ops import torch_ops
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.lora_ops import (
    _ASCEND_LORA_CUSTOM_IO_DTYPES,
    _ASCEND_LORA_SUPPORTED_RANKS,
    _LORA_WRAPPER_IDS,
    _LORA_WRAPPERS,
    _can_use_ascend_expand_kernel,
    _can_use_ascend_shrink_kernel,
    _can_use_non_triton_lora_linear_kernel,
    _is_ascend_expand_slice_aligned,
    _lora_is_capturing,
    lora_linear,
)
from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


def _get_triton_ops() -> ModuleType:
    # Lazy import prevents `import vllm_ascend.lora.punica_npu` from preloading `vllm_ascend.ops`.
    from vllm_ascend.lora import triton_ops

    return triton_ops


def _slice_lora_ab(
    a_stack: torch.Tensor, b_stack: torch.Tensor, slot: int, out_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    a_mat = a_stack[slot, 0] if a_stack.ndim == 4 else a_stack[slot]
    b_mat = (b_stack[slot, 0] if b_stack.ndim == 4 else b_stack[slot])[:out_size]
    return a_mat, b_mat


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
        self._use_triton_lora = ascend_device_type in (AscendDeviceType.A3, AscendDeviceType.A5)
        self._use_torch_ops = not self._use_triton_lora and (
            not get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS)
            or (self.lora_config is not None and self.lora_config.max_lora_rank not in _ASCEND_LORA_SUPPORTED_RANKS)
        )
        ops: ModuleType
        if self._use_triton_lora:
            ops = _get_triton_ops()
            self._profiled_lora_shapes: set[tuple] = set()
            # Graph buckets can include rows that have never held a request.
            self._token_lora_indices.fill_(-1)
            self._sampler_indices.fill_(-1)
        elif self._use_torch_ops:
            ops = torch_ops
        else:
            ops = lora_ops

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
        self._slot_to_lora_id: torch.Tensor | None = (
            torch.full((self.lora_config.max_loras,), -1, dtype=torch.long, device=device)
            if self.lora_config is not None and getattr(self.lora_config, "max_loras", 0) > 0
            else None
        )
        self._last_slot_ids: tuple[int, ...] | None = (
            (-1,) * self.lora_config.max_loras
            if self._slot_to_lora_id is not None and self.lora_config is not None
            else None
        )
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
        super().update_metadata(
            mapping,
            lora_index_to_id,
            max_loras,
            vocab_size,
            **kwargs,
        )
        indices_len = getattr(self, "indices_len", None)
        token_count = indices_len[0] if indices_len else None
        sample_count = indices_len[1] if indices_len and len(indices_len) > 1 else None
        if token_count is not None:
            if hasattr(self, "_token_lora_indices") and token_count < self._token_lora_indices.size(0):
                self._token_lora_indices[token_count:].fill_(-1)
            single_lora_mask = getattr(self, "_single_lora_mask", None)
            if single_lora_mask is not None:
                single_lora_mask[:token_count].copy_(self._token_lora_indices[:token_count].eq(0).unsqueeze(1))
                if token_count < single_lora_mask.size(0):
                    single_lora_mask[token_count:].zero_()
        if (
            sample_count is not None
            and hasattr(self, "_sampler_indices")
            and sample_count < self._sampler_indices.size(0)
        ):
            self._sampler_indices[sample_count:].fill_(-1)
        slot_ids = tuple(-1 if lid is None else int(lid) for lid in lora_index_to_id)
        slot_to_lora_id = getattr(self, "_slot_to_lora_id", None)
        if slot_ids != getattr(self, "_last_slot_ids", None) or (
            bool(slot_ids) and (slot_to_lora_id is None or slot_to_lora_id.size(0) < len(slot_ids))
        ):
            if slot_ids:
                if slot_to_lora_id is None or slot_to_lora_id.size(0) < len(slot_ids):
                    token_indices = getattr(self, "_token_lora_indices", None)
                    slot_device = (
                        token_indices.device if isinstance(token_indices, torch.Tensor) else torch.device("cpu")
                    )
                    slot_to_lora_id = torch.full((len(slot_ids),), -1, dtype=torch.long, device=slot_device)
                    self._slot_to_lora_id = slot_to_lora_id
                padded_ids = list(slot_ids) + [-1] * (slot_to_lora_id.size(0) - len(slot_ids))
                async_tensor_h2d(padded_ids, out=slot_to_lora_id)
            elif slot_to_lora_id is not None:
                slot_to_lora_id.fill_(-1)
            self._last_slot_ids = slot_ids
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

        expand_slice_fun: Callable = self._expand_slice_prefill if self._use_sgmv() else self._expand_slice_decode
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
        shrink_fun: Callable = self._shrink_prefill if self._use_sgmv() else self._shrink_decode
        shrink_fun(y, x, w_t_all, scale)
        y = y.view_as(y_org)

    def _project_lora(
        self, x2d: torch.Tensor, weight_stacked: torch.Tensor, y2d: torch.Tensor, *, scale: float = 1.0, add_inputs=True
    ) -> None:
        weight = weight_stacked.squeeze(1) if weight_stacked.ndim == 4 else weight_stacked
        if x2d.size(1) < weight.size(2):
            raise ValueError(
                f"LoRA projection input width {x2d.size(1)} is smaller than required width {weight.size(2)}"
            )
        in_width = weight.size(2)
        width = min(weight.size(1), y2d.size(1))
        indices = self._get_token_lora_indices(x2d)
        if not add_inputs and width < y2d.size(1):
            y2d[:, width:].masked_fill_(((indices >= 0) & (indices < weight.size(0))).unsqueeze(1), 0)
        _get_triton_ops()._torch_project(
            x2d[:, :in_width], weight[:, :width], y2d[:, :width], indices, None, scale, add_inputs
        )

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

        if self.no_lora:
            return
        x2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
        # TODO fuse these kernels
        for slice_idx, a_stack in enumerate(lora_a_stacked):
            y_slice = y[slice_idx]
            y2d = y_slice if y_slice.ndim == 2 else y_slice.view(-1, y_slice.shape[-1])
            rank = a_stack.size(-2)
            if y2d.size(1) < rank:
                raise ValueError(f"LoRA shrink buffer width {y2d.size(1)} is smaller than rank {rank}")
            custom_ok = (
                x.is_contiguous()
                and y2d.is_contiguous()
                and y2d.size(1) == rank
                and _can_use_ascend_shrink_kernel(x2d, a_stack, rank)
            )
            if not self._use_triton_lora and (self._use_torch_ops or y2d.dtype != torch.float32 or not custom_ok):
                self._project_lora(x2d, a_stack, y2d, scale=scale, add_inputs=False)
                continue
            self._apply_shrink(y_slice, x2d, a_stack, scale)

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
        if self.no_lora:
            return
        y2d = y if y.ndim == 2 else y.view(-1, y.shape[-1])
        offset_left = offset_start
        for slice_idx, b_stack in enumerate(lora_b_stacked):
            slice_size = output_slices[slice_idx]
            x_slice = x[slice_idx]
            x2d = x_slice if x_slice.ndim == 2 else x_slice.reshape(-1, x_slice.shape[-1])
            rank = b_stack.size(-1)
            custom_ok = (
                add_inputs
                and x_slice.is_contiguous()
                and x2d.is_contiguous()
                and x2d.size(1) == rank
                and _can_use_ascend_expand_kernel(y2d, b_stack, slice_size, rank, slice_offset=offset_left)
            )
            if not self._use_triton_lora and (self._use_torch_ops or x2d.dtype != torch.float32 or not custom_ok):
                self._project_lora(x2d, b_stack, y2d[:, offset_left : offset_left + slice_size], add_inputs=add_inputs)
            else:
                self._apply_expand(y2d, x2d, b_stack, offset_left, slice_size, add_inputs=add_inputs)
            offset_left += slice_size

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
        x_fp32 = x.to(torch.float32)
        if not self._use_triton_lora:
            x2d = x_fp32 if x_fp32.ndim == 2 else x_fp32.reshape(-1, x_fp32.shape[-1])
            y2d = y if y.ndim == 2 else y.view(-1, y.shape[-1])
            rank = lora_b_stacked.size(-1)
            use_bounded_torch = (
                self._use_torch_ops and (y2d.dtype == torch.float16 or self.bgmv_expand is torch_ops.bgmv_expand)
            ) or (
                not self._use_torch_ops
                and (
                    not add_inputs
                    or not x.is_contiguous()
                    or not x2d.is_contiguous()
                    or x2d.size(1) != rank
                    or not _can_use_ascend_expand_kernel(y2d, lora_b_stacked, y2d.size(1), rank)
                )
            )
            if use_bounded_torch:
                self._project_lora(x2d, lora_b_stacked, y2d, add_inputs=add_inputs)
                return
        expand_fun(y, x_fp32, lora_b_stacked, add_inputs)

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

        add_inputs = kwargs.pop("add_inputs", True)
        if buffer is not None:
            if not self._use_triton_lora and not (
                all(buf.dtype == torch.float32 for buf in buffer)
                and _can_use_non_triton_lora_linear_kernel(
                    use_torch_ops=self._use_torch_ops,
                    x=x,
                    y=y,
                    lora_a_stacked=lora_a_stacked,
                    lora_b_stacked=lora_b_stacked,
                    output_slices=output_slices,
                    add_inputs=add_inputs,
                )
            ):
                self._lora_linear_multi_matmul(
                    y if y.ndim == 2 else y.view(-1, y.shape[-1]),
                    x if x.ndim == 2 else x.reshape(-1, x.shape[-1]),
                    lora_a_stacked,
                    lora_b_stacked,
                    scale,
                    output_slices,
                    add_inputs=add_inputs,
                )
                return
            self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
            self.add_expand(y, buffer, lora_b_stacked, output_slices, add_inputs=add_inputs, **kwargs)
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
            add_inputs,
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
            return _get_triton_ops().lora_linear(self, x, y, lora_a, lora_b, slices, scale, add_inputs)

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        r = lora_b[0].size(-1)
        buffer = self._get_shrink_buffer(len(slices), x2d.size(0), r, x2d.device)
        self.add_shrink(buffer, x2d, lora_a, scale)
        self.add_expand(y2d, buffer, lora_b, slices, add_inputs=add_inputs)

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

    @staticmethod
    def _apply_lora_pair_matmul(
        y_target: torch.Tensor,
        x: torch.Tensor,
        a_mat: torch.Tensor,
        b_mat: torch.Tensor,
        adapter_mask: torch.Tensor,
        scale: float,
        *,
        b_transposed: bool,
        add_inputs: bool,
    ) -> None:
        # Always compute shrink and expand in FP32 so intermediate dot products
        # neither overflow FP16 nor round BF16 shrink intermediates before
        # expansion, and apply boolean torch.where so inactive rows never
        # multiply non-finite values by 0 (which produces NaN).
        active = adapter_mask.bool() if adapter_mask.dtype == torch.bool else adapter_mask.ne(0)
        x_in = x if x.dtype == torch.float32 else x.to(torch.float32)
        a_in = a_mat if a_mat.dtype == torch.float32 else a_mat.to(torch.float32)
        b_in = b_mat if b_mat.dtype == torch.float32 else b_mat.to(torch.float32)
        shrink = torch.matmul(x_in, a_in.transpose(0, 1))
        if scale != 1.0:
            shrink = shrink * scale
        delta = torch.matmul(shrink, b_in if b_transposed else b_in.transpose(0, 1))
        if add_inputs:
            zero = torch.zeros((), dtype=delta.dtype, device=delta.device)
            delta = torch.where(active, delta, zero)
            if y_target.dtype != torch.float32:
                y_target.copy_((y_target.to(torch.float32) + delta).to(y_target.dtype))
            else:
                y_target.add_(delta)
        else:
            replacement = delta if y_target.dtype == torch.float32 else delta.to(y_target.dtype)
            y_target.copy_(torch.where(active, replacement, y_target))

    def _lora_linear_multi_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        add_inputs: bool,
        *,
        indices: torch.Tensor | None = None,
    ) -> None:
        """Graph-safe per-slot matmul fallback for multi-LoRA, narrow slices, logits, or mixed dtypes."""
        if x.size(0) == 0:
            return
        if indices is None:
            indices = self._get_token_lora_indices(x)
        num_slots = lora_a_stacked[0].shape[0]
        offset = 0
        for slice_idx, out_size in enumerate(output_slices):
            if out_size == 0:
                continue
            a_stack, b_stack = lora_a_stacked[slice_idx], lora_b_stacked[slice_idx]
            y_slice = y[:, offset : offset + out_size]
            if not add_inputs:
                active_any = (indices >= 0) & (indices < num_slots)
                zero = torch.zeros((), dtype=y_slice.dtype, device=y_slice.device)
                y_slice.copy_(torch.where(active_any.unsqueeze(1), zero, y_slice))
            for slot in range(num_slots):
                a_mat, b_mat = _slice_lora_ab(a_stack, b_stack, slot, out_size)
                self._apply_lora_pair_matmul(
                    y_slice[:, : b_mat.size(0)],
                    x,
                    a_mat,
                    b_mat,
                    indices.eq(slot).unsqueeze(1),
                    scale,
                    b_transposed=False,
                    add_inputs=True,
                )
            offset += out_size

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
        x = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
        y = y if y.ndim == 2 else y.view(-1, y.shape[-1])
        if x.size(0) == 0:
            return
        if self._single_lora_mask is None:
            self._lora_linear_multi_matmul(y, x, lora_a_stacked, lora_b_stacked, scale, output_slices, add_inputs)
            return
        adapter_mask = self._single_lora_mask[: x.size(0)]
        if packed_lora_a is not None and packed_lora_b is not None and packed_lora_b.size(-1) == y.size(1):
            self._apply_lora_pair_matmul(
                y,
                x,
                packed_lora_a[0, 0],
                packed_lora_b[0, 0],
                adapter_mask,
                scale,
                b_transposed=True,
                add_inputs=add_inputs,
            )
            return

        offset = 0
        for slice_idx, out_size in enumerate(output_slices):
            if out_size == 0:
                continue
            a_mat, b_mat = _slice_lora_ab(lora_a_stacked[slice_idx], lora_b_stacked[slice_idx], 0, out_size)
            y_slice = y[:, offset : offset + out_size]
            if not add_inputs and b_mat.size(0) < out_size:
                y_slice[:, b_mat.size(0) :].masked_fill_(adapter_mask.ne(0), 0)
            self._apply_lora_pair_matmul(
                y_slice[:, : b_mat.size(0)],
                x,
                a_mat,
                b_mat,
                adapter_mask,
                scale,
                b_transposed=False,
                add_inputs=add_inputs,
            )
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
        assert top_k_num == 1, "Ascend MoE LoRA v1 expects pre-expanded rows (top_k_num=1)."
        if fully_sharded or any(a.shape[-2] != b.shape[-1] for a, b in zip(lora_a_stacked, lora_b_stacked)):
            raise NotImplementedError(
                "Ascend add_lora_fused_moe does not support fully-sharded routed MoE LoRA "
                "(TP-sharded A/B ranks and output offsets are not implemented)."
            )
        if token_lora_mapping is None:
            token_lora_mapping = self.token_lora_indices

        x2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
        y2d = y if y.ndim == 2 else y.view(-1, y.shape[-1])
        expert_idx = expert_ids.reshape(-1).to(torch.long)
        lora_idx_safe = token_lora_mapping.clamp(min=0)
        enabled = (token_lora_mapping >= 0) & adapter_enabled[lora_idx_safe].bool()
        neg_one = torch.full_like(token_lora_mapping, -1)

        # bgmv_shrink writes fp32 (its Y_T); bgmv_expand reads fp32 (its X_T),
        # so the shrink buffer is fp32.
        rank = lora_a_stacked[0].shape[-2]
        shrink_out = torch.zeros((x2d.shape[0], rank), dtype=torch.float32, device=x2d.device)

        cur_offset = offset
        for slice_idx in range(len(lora_a_stacked)):
            # lora_a_stacked[s]/lora_b_stacked[s]: [max_loras, num_experts, rank, *].
            # With --enable-moe-shared-loras, W13's A factor or W2's B factor has
            # num_experts == 1 while the paired factor has local_num_experts, so
            # index A and B independently by their own expert dimension.
            a = lora_a_stacked[slice_idx]
            b = lora_b_stacked[slice_idx]
            a_num_experts = a.shape[1]
            b_num_experts = b.shape[1]
            a_expert_offset = 0 if a_num_experts == 1 else expert_idx
            a_combined_idx = torch.where(enabled, lora_idx_safe * a_num_experts + a_expert_offset, neg_one).contiguous()
            if b_num_experts == a_num_experts:
                b_combined_idx = a_combined_idx
            else:
                b_expert_offset = 0 if b_num_experts == 1 else expert_idx
                b_combined_idx = torch.where(
                    enabled, lora_idx_safe * b_num_experts + b_expert_offset, neg_one
                ).contiguous()

            out_size = b.shape[-2]
            a_flat = a.reshape(-1, rank, a.shape[-1])
            b_flat = b.reshape(-1, out_size, rank)

            use_custom_shrink = self._use_triton_lora or (
                not self._use_torch_ops
                and x.is_contiguous()
                and a.is_contiguous()
                and _can_use_ascend_shrink_kernel(x2d, a_flat, rank)
            )
            if use_custom_shrink:
                self.bgmv_shrink(x2d, a_flat, shrink_out, a_combined_idx, 1.0)
            else:
                _get_triton_ops()._torch_project(x2d, a_flat, shrink_out, a_combined_idx, None, 1.0, False)

            delta = shrink_out
            if mul_routed_weight and topk_weights is not None:
                delta = shrink_out * topk_weights.reshape(-1, 1)

            use_custom_expand = self._use_triton_lora or (
                not self._use_torch_ops
                and delta.is_contiguous()
                and delta.dtype == torch.float32
                and b.is_contiguous()
                and _can_use_ascend_expand_kernel(y2d, b_flat, out_size, rank, slice_offset=cur_offset)
            )
            if use_custom_expand:
                self.bgmv_expand_slice(delta, b_flat, y2d, b_combined_idx, cur_offset, out_size, add_inputs=True)
            else:
                _get_triton_ops()._torch_project(
                    delta, b_flat, y2d[:, cur_offset : cur_offset + out_size], b_combined_idx, None, 1.0, True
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
        y2d = y if y.ndim == 2 else y.view(-1, y.shape[-1])
        x2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)
        b_out_size = lora_b_stacked.size(-2)

        indices = torch.narrow(self._sampler_indices, 0, 0, x2d.size(0))

        custom_expand_ok = (
            _can_use_ascend_expand_kernel(y2d, lora_b_stacked, y2d.size(1), r)
            if y2d.dtype in _ASCEND_LORA_CUSTOM_IO_DTYPES
            else (
                y2d.is_contiguous()
                and lora_b_stacked.is_contiguous()
                and b_out_size == y2d.size(1)
                and lora_b_stacked.size(-1) == r
                and lora_b_stacked.dtype == torch.bfloat16
                and _is_ascend_expand_slice_aligned(y2d.size(1), r, slice_offset=0, row_stride=y2d.size(1))
            )
        )
        buffer_ok = buffer is None or (
            buffer.dtype == torch.float32 and buffer.is_contiguous() and buffer.shape == (x2d.size(0), r)
        )
        if not self._use_triton_lora and (
            self._use_torch_ops
            or not x.is_contiguous()
            or not _can_use_ascend_shrink_kernel(x2d, lora_a_stacked, r)
            or not buffer_ok
            or not custom_expand_ok
        ):
            # Route non-Triton backends through the FP32-promoting per-slot matmul path whenever
            # padded logits width, caller buffer layout/dtype, or AscendC rank/shape/dtype contracts mismatch.
            self._lora_linear_multi_matmul(
                y2d,
                x2d,
                (lora_a_stacked,),
                (lora_b_stacked,),
                scale,
                (min(b_out_size, y2d.size(1)),),
                True,
                indices=indices,
            )
            return

        if buffer is None:
            buffer = torch.zeros((x2d.size(0), r), dtype=torch.float32, device=x2d.device)

        if (
            self._use_triton_lora
            and not torch.compiler.is_compiling()
            and get_mrv2_in_profile_run()
            and x2d.size(0) > 1
        ):
            _get_triton_ops().warmup_logits(x2d, lora_a_stacked, buffer, lora_b_stacked, y2d, scale)
        self.bgmv_shrink(x2d, lora_a_stacked, buffer, indices, scale)
        if self._use_triton_lora or y2d.dtype in (torch.half, torch.bfloat16):
            self.bgmv_expand(buffer, lora_b_stacked, y2d, indices, add_inputs=True)
        else:
            # Ascend bgmv_expand only writes half/bf16 outputs. Compute
            # the LoRA delta into a workspace of the weight dtype (matching
            # the kernel's output dtype) and merge it back, so fp32
            # classification outputs (classifier LoRA, #53555) work on
            # vLLM main without quantizing the base logits.
            op_dtype = lora_b_stacked.dtype
            delta = torch.zeros(y2d.shape, dtype=op_dtype, device=y2d.device)
            self.bgmv_expand(buffer, lora_b_stacked, delta, indices, add_inputs=True)
            y2d.add_(delta.to(y2d.dtype))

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

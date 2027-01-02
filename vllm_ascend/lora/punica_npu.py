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

# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class


@torch.library.custom_op("vllm_ascend::lora_bmm_expand_slice", mutates_args={"y"})
def _lora_bmm_expand_slice_op(
    y: torch.Tensor,
    x: torch.Tensor,
    w_t_all: torch.Tensor,
    indices: torch.Tensor,
    y_offset: int,
    y_slice_size: int,
    add_inputs: bool,
) -> None:
    # Equivalent to sgmv_expand_slice/bgmv_expand_slice: active rows get
    # y[:, y_offset : y_offset + y_slice_size] = x @ w_t_all[indices] (+ y when
    # add_inputs); rows whose adapter index is negative are left untouched,
    # exactly like the fused kernels, which `continue` before any destination
    # write (csrc/kernels/{bgmv,sgmv}_expand.cpp).
    # The fused Ascend expand kernels reject this shape family, so compute
    # it with a batched matmul fallback.
    rows = x.shape[0]
    # Mirror the TORCH_CHECKs the fused kernels apply to these mismatches
    # (csrc/torch_binding.cpp): failing loudly beats silently truncating.
    assert indices.shape[0] == rows, f"lora_bmm_expand_slice: indices has {indices.shape[0]} rows but x has {rows}"
    assert w_t_all.shape[1] == 1, (
        "lora_bmm_expand_slice expects a single-layer weight view [num_adapters, 1, slice, rank], "
        f"got {tuple(w_t_all.shape)}"
    )
    active_rank = w_t_all.shape[-1]
    assert x.shape[-1] == active_rank, (
        f"lora_bmm_expand_slice: x rank {x.shape[-1]} does not match weight rank {active_rank}"
    )
    y_slice = y.narrow(1, y_offset, y_slice_size)
    assert y_slice.shape[0] == rows, f"lora_bmm_expand_slice: y has {y_slice.shape[0]} rows but x has {rows}"
    if rows == 0 or y_slice_size == 0:
        return
    safe_indices = indices.clamp(min=0).to(torch.long)
    gathered = w_t_all[safe_indices, 0]
    # Accumulate in fp32 and cast once, like _lora_linear_matmul and the
    # Triton expand kernels, instead of rounding the shrink buffer to bf16
    # before the matmul.
    delta = torch.bmm(
        x.to(torch.float32).unsqueeze(1),
        gathered.to(torch.float32).transpose(1, 2),
    ).squeeze(1)
    if add_inputs:
        # Adding a zeroed delta leaves inactive rows bit-identical.
        delta.masked_fill_((indices < 0).unsqueeze(-1), 0)
        y_slice.add_(delta.to(y.dtype))
    else:
        # Overwrite must not clear inactive rows: seed the delta with the
        # destination's own values on those rows (the fused kernel never
        # writes them at all), then copy in one pass.
        delta = torch.where((indices >= 0).unsqueeze(-1), delta, y_slice.to(torch.float32))
        y_slice.copy_(delta.to(y.dtype))


@_lora_bmm_expand_slice_op.register_fake
def _lora_bmm_expand_slice_fake(
    y,
    x,
    w_t_all,
    indices,
    y_offset,
    y_slice_size,
    add_inputs,
) -> None:
    return None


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
            # Match the ranks supported by the BGMV and SGMV expand kernels.
            or (self.lora_config is not None and self.lora_config.max_lora_rank not in (8, 16, 32, 64))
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
        self._single_lora_slot = (
            ascend_device_type
            in {
                AscendDeviceType.A2,
                AscendDeviceType.A3,
                AscendDeviceType._310P,
            }
            and single_lora_slot
        )
        self._single_lora_mask = None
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
        self._force_lora_bmm_expand_slice = False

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
        if not self._use_triton_lora and not self._use_torch_ops:
            # Narrow expand gathers weights for every row in the graph bucket.
            self._token_lora_indices[self.indices_len[0] :].fill_(-1)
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
        if self._requires_bmm_expand_slice(x, y_slice_size):
            self._bmm_expand_slice(y, x, w_t_all, y_offset, y_slice_size, add_inputs)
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
        if self._requires_bmm_expand_slice(x, y_slice_size):
            self._bmm_expand_slice(y, x, w_t_all, y_offset, y_slice_size, add_inputs)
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

    def _requires_bmm_expand_slice(self, x: torch.Tensor, y_slice_size: int) -> bool:
        # The fused Ascend expand kernels assert rank <= output slice width.
        # Narrow TP-sharded projections (e.g. the Qwen3.5 GDN in_proj_ba with
        # output_sizes=[num_v_heads] * 2) can slice below the rank, so fall
        # back to the matmul path by static shape.
        return self._force_lora_bmm_expand_slice or x.shape[-1] > y_slice_size

    def _bmm_expand_slice(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        _lora_bmm_expand_slice_op(
            y,
            x,
            w_t_all,
            self._get_token_lora_indices(x),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        return torch.narrow(self._token_lora_indices, 0, 0, x.size(0))

    def _in_graph_mode(self) -> bool:
        try:
            return torch.npu.is_current_stream_capturing()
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

        # TP can split a projection below the rank accepted by the direct
        # expand op. Keep slot selection on device during graph replay.
        if y_slice_size < x.size(-1) and not self._use_torch_ops and not self._use_triton_lora:
            if self.is_prefill and self.no_lora:
                return
            from vllm.lora.ops import torch_ops

            torch_ops.bgmv_expand_slice(
                x,
                w_t_all[:, :, :y_slice_size, :],
                y,
                self._get_token_lora_indices(x),
                y_offset,
                y_slice_size,
                add_inputs,
            )
            return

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
        adapter_mask = self._single_lora_mask[: x.size(0)]
        # Leave trailing padding untouched for both single and packed projections.
        output_width = sum(output_slices)
        if y.size(-1) > output_width:
            y = y[:, :output_width]

        if len(lora_b_stacked) == 1:
            a_mat = lora_a_stacked[0][0, 0]
            b_mat = lora_b_stacked[0][0, 0, : output_slices[0]].transpose(0, 1)
            shrink = torch.matmul(x, a_mat.transpose(0, 1)).mul_(adapter_mask)
            if scale != 1.0:
                shrink.mul_(scale)
            delta = torch.matmul(shrink, b_mat)
            if add_inputs:
                y.add_(delta)
            else:
                y.copy_(delta)
            return

        if packed_lora_a is not None and packed_lora_b is not None:
            shrink = torch.matmul(x, packed_lora_a[0, 0].transpose(0, 1)).mul_(adapter_mask)
            if scale != 1.0:
                shrink.mul_(scale)
            delta = torch.matmul(shrink, packed_lora_b[0, 0])
            if add_inputs:
                y.add_(delta)
            else:
                y.copy_(delta)
            return

        offset = 0
        for slice_idx, out_size in enumerate(output_slices):
            a_mat = lora_a_stacked[slice_idx][0, 0]
            b_mat = lora_b_stacked[slice_idx][0, 0, :out_size].transpose(0, 1)
            shrink = torch.matmul(x, a_mat.transpose(0, 1)).mul_(adapter_mask)
            if scale != 1.0:
                shrink.mul_(scale)
            delta = torch.matmul(shrink, b_mat)
            y_slice = y[:, offset : offset + out_size]
            if add_inputs:
                y_slice.add_(delta)
            else:
                y_slice.copy_(delta)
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
        del shrink_config, expand_config, fully_sharded
        assert top_k_num == 1, "Ascend MoE LoRA v1 expects pre-expanded rows (top_k_num=1)."
        if token_lora_mapping is None:
            token_lora_mapping = self.token_lora_indices

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        expert_idx = expert_ids.view(-1).to(torch.long)
        experts_a = lora_a_stacked[0].shape[1]
        experts_b = lora_b_stacked[0].shape[1]
        num_experts = max(experts_a, experts_b)

        lora_idx_safe = token_lora_mapping.clamp(min=0)
        enabled = (token_lora_mapping >= 0) & adapter_enabled[lora_idx_safe].bool()
        combined_idx = torch.where(
            enabled,
            lora_idx_safe * num_experts + expert_idx,
            torch.full_like(token_lora_mapping, -1),
        ).contiguous()
        shrink_idx = expand_idx = combined_idx
        if experts_a != experts_b:
            # Shared W13 A or W2 B stores one matrix per adapter, while
            # the other factor still uses the flattened expert index.
            shared_idx = torch.where(enabled, lora_idx_safe, -1).contiguous()
            if experts_a == 1:
                shrink_idx = shared_idx
            else:
                expand_idx = shared_idx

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

            self.bgmv_shrink(x2d, a_flat, shrink_out, shrink_idx, 1.0)

            delta = shrink_out
            if mul_routed_weight and topk_weights is not None:
                delta = shrink_out * topk_weights.view(-1, 1)

            self.bgmv_expand_slice(delta, b_flat, y2d, expand_idx, cur_offset, out_size, add_inputs=True)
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
        self.bgmv_shrink(x, lora_a_stacked, buffer, indices, scale)
        if self._use_triton_lora or y.dtype in (torch.half, torch.bfloat16):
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

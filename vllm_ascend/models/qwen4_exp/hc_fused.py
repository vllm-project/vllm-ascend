# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. Eager-only models
retain the stock ND weights and CANN operator. Graph-enabled A3 models replace
the ND weights in-place with a single FRACTAL_NZ copy (zero extra HBM), execute
through custom ops so TorchDynamo/npugraph_ex full-graph compilation preserves
runtime shape dispatch, and tile batches larger than 256 rows in 256-row chunks
to bound scratch memory.
"""

import gc
import itertools
import os
import weakref
from typing import Any

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_combine_final_norm_segmented,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    combine_final,
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


def _in_aclgraph_capture_or_warmup() -> bool:
    """Return True during ACLGraph warmup/capture, False in plain eager steps."""
    if torch.compiler.is_compiling():
        return is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
    if _ACTIVE_GRAPH.get() is not None:
        return True
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(callable(is_capturing) and is_capturing())


_HC_DECOMPOSED_MAX_ROWS = 256
_NEXT_HC_MODULE_ID = itertools.count(1)
_HC_MODULES: dict[int, weakref.ReferenceType["AscendTextGatedResidual"]] = {}


def _padded_nz_matmul_rows(rows: int) -> int:
    """Round M > 16 up to a multiple of 16 to avoid aclnnMatmulWeightNz K=10240 scalar tail stalls."""
    rows = int(rows)
    if 16 < rows <= _HC_DECOMPOSED_MAX_ROWS and (rows & 15):
        return (rows + 15) & ~15
    return rows


def _hc_decomposed_scope_active() -> bool:
    return _in_aclgraph_capture_or_warmup()


def _capture_vllm_config_snapshot() -> Any | None:
    try:
        from vllm.config import get_current_vllm_config

        return get_current_vllm_config()
    except Exception:
        return None


def _should_prepare_model_nz(model: torch.nn.Module, vllm_config: Any | None = None) -> bool:
    if vllm_config is None:
        vllm_config = _capture_vllm_config_snapshot()
    if vllm_config is None:
        return True
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is not None and bool(getattr(model_config, "enforce_eager", False)):
        return False
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is not None and getattr(compilation_config, "cudagraph_mode", None) == CUDAGraphMode.NONE:
        return False
    is_mtp = any("MTP" in cls.__name__ or "MultiTokenPredictor" in cls.__name__ for cls in type(model).__mro__)
    spec_config = getattr(vllm_config, "speculative_config", None)
    return not (is_mtp and spec_config is not None and bool(getattr(spec_config, "enforce_eager", False)))


def _register_hc_module(module: "AscendTextGatedResidual") -> int:
    module_id = next(_NEXT_HC_MODULE_ID)
    _HC_MODULES[module_id] = weakref.ref(module)
    return module_id


def _resolve_hc_module(module_id: int) -> "AscendTextGatedResidual":
    ref = _HC_MODULES.get(int(module_id))
    module = None if ref is None else ref()
    if module is None:
        raise RuntimeError(f"Unknown or finalized AscendTextGatedResidual module id: {module_id}")
    return module


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    *,
    fuse_down_activation: bool = False,
    valid_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    actual_rows = normalized.shape[0] if valid_rows is None else int(valid_rows)
    direct_npu = normalized.device.type == "npu" and not torch.compiler.is_compiling()
    down_output = F.linear(normalized, down)
    if actual_rows != down_output.shape[0]:
        down_output = down_output[:actual_rows]
        normalized = normalized[:actual_rows]
    injection = None
    if use_combine and fuse_down_activation:
        activated, injection = _hc_down_silu_inject(down_output, lowrank, hc_count)
    else:
        silu_fn = _hc_silu if direct_npu else hc_silu
        activated = silu_fn(down_output[:, :lowrank], hc_count)
    gate = F.linear(activated, up)
    mix_fn = _hc_gate_mix if direct_npu else hc_gate_mix
    mixed = mix_fn(normalized, gate, hc_count)
    if use_combine and not fuse_down_activation:
        logits = down_output[:, lowrank : lowrank + hc_count]
        injection = (2.0 * torch.sigmoid(logits.float() / hc_count)).to(normalized.dtype)
    return mixed, injection


class AscendTextGatedResidual(GatedResidual):
    """Preserve upstream checkpoint loading and execute HC via NZ or stock ABI."""

    _SINGLE_OP_NZ_ENABLED: bool = True
    _SINGLE_OP_NZ_MIN_ROWS: int = 36

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hc_module_id = _register_hc_module(self)
        self._vllm_config_snapshot = _capture_vllm_config_snapshot()
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        self.register_buffer("_textgr_gamma", None, persistent=False)
        self.register_buffer("_textgr_down", None, persistent=False)
        self.register_buffer("_textgr_up", None, persistent=False)
        self.register_buffer("_textgr_gate", None, persistent=False)
        self.register_buffer("_textgr_nz_down", None, persistent=False)
        self.register_buffer("_textgr_nz_up", None, persistent=False)

    def _down_linear(self) -> torch.nn.Module:
        return self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down

    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        if self._textgr_nz_down is not None and self._textgr_nz_up is not None:
            return
        if not getattr(self, "_textgr_enabled", True):
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32).contiguous()
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        self._textgr_gamma = gamma
        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight.detach()
            self._textgr_down = merged[: self.config.hc_lowrank].contiguous()
            self._textgr_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count].contiguous()
        else:
            self._textgr_down = self.input_mix_weight_down.weight.detach().contiguous()
            self._textgr_gate = None
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()

    def _merged_textgr_down(self) -> torch.Tensor:
        return self._down_linear().weight.detach()

    def _release_nd_weights(self) -> None:
        self._textgr_down = None
        self._textgr_gate = None
        self._textgr_up = None
        for linear in (self._down_linear(), self.input_mix_weight_up):
            weight = getattr(linear, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.numel() > 0:
                linear.weight = torch.nn.Parameter(
                    torch.empty(0, dtype=weight.dtype, device=weight.device),
                    requires_grad=False,
                )

    def prepare_textgr_nz_weights(self, *, release_nd: bool = True) -> bool:
        """Build an immutable BF16 FRACTAL_NZ pair and optionally release ND weights."""
        if self._textgr_nz_down is not None and self._textgr_nz_up is not None:
            if release_nd:
                self._release_nd_weights()
            return True
        if not self._textgr_enabled or self._textgr_up is None:
            return False
        down, up = self._merged_textgr_down(), self._textgr_up
        if any(
            weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
            or weight.ndim != 2
            or any(dim == 0 or dim % 16 for dim in weight.shape)
            for weight in (down, up)
        ) or not get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_TEXTGR_DECOMPOSED_NZ):
            return False
        import torch_npu

        try:
            down_src = down.contiguous()
            if self.use_combine:
                valid_cols = int(self.config.hc_lowrank) + int(self.hc_count)
                if down_src.shape[0] > valid_cols:
                    down_src = down_src.clone()
                    down_src[valid_cols:].zero_()
            nz_down = torch_npu.npu_format_cast(down_src, ACL_FORMAT_FRACTAL_NZ)
            nz_up = torch_npu.npu_format_cast(up.contiguous(), ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            return False
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            return False
        self._textgr_nz_down, self._textgr_nz_up = nz_down, nz_up
        if release_nd:
            self._release_nd_weights()
        return True

    def _has_valid_nz_inputs(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
            and hidden_states.stride(-1) == 1
        )

    def _can_mix_textgr_nz(self, hidden_states: torch.Tensor) -> bool:
        if not self._has_valid_nz_inputs(hidden_states) or hidden_states.shape[0] <= 0:
            return False
        # When ND weights have been released in single-NZ mode, NZ handles all
        # batch sizes (chunked at _HC_DECOMPOSED_MAX_ROWS when rows > 256).
        if getattr(self, "_textgr_down", "present") is None:
            return True
        return hidden_states.shape[0] <= _HC_DECOMPOSED_MAX_ROWS and _hc_decomposed_scope_active()

    def mix_textgr_decomposed(
        self,
        hidden_states: torch.Tensor,
        *,
        use_nz: bool,
        normalized: torch.Tensor | None = None,
        fuse_down_activation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run decomposed TextGR projections on normalized or raw hidden states."""
        if (
            not self._textgr_enabled
            or self._textgr_gamma is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self._textgr_gamma.device
        ):
            return self._mix_stock(hidden_states)
        if use_nz:
            down, up = self._textgr_nz_down, self._textgr_nz_up
            if down is None or up is None:
                return self._mix_stock(hidden_states)
        else:
            down, up = self._merged_textgr_down(), self._textgr_up
        rows = hidden_states.shape[0]
        group_dim = hidden_states.shape[1] // self.hc_count
        if rows == 0:
            empty_inj = hidden_states.new_empty((0, self.hc_count)) if self.use_combine else None
            return hidden_states, hidden_states.new_empty((0, group_dim)), empty_inj
        if normalized is None and rows > _HC_DECOMPOSED_MAX_ROWS:
            return self._mix_textgr_decomposed_chunked(
                hidden_states, down, up, fuse_down_activation=fuse_down_activation
            )
        if normalized is None:
            pad_rows = _padded_nz_matmul_rows(rows) if use_nz else rows
            if hidden_states.device.type == "npu" and not torch.compiler.is_compiling():
                normalized = _grouped_gemma_rmsnorm(
                    hidden_states,
                    self._textgr_gamma,
                    self.config.rms_norm_eps,
                    self.hc_count,
                    padded_rows=pad_rows,
                )
            else:
                normalized = grouped_gemma_rmsnorm(
                    hidden_states, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count
                )
        elif (
            normalized.ndim != 2
            or normalized.shape[1] != hidden_states.shape[1]
            or normalized.shape[0] < rows
            or normalized.dtype != hidden_states.dtype
            or normalized.device != hidden_states.device
        ):
            raise ValueError("TextGR normalized input must match the residual width, dtype, and device")
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            self.config.hc_lowrank,
            self.hc_count,
            self.use_combine,
            fuse_down_activation=fuse_down_activation,
            valid_rows=rows,
        )
        return hidden_states, mixed, injection

    def _mix_textgr_decomposed_chunked(
        self,
        hidden_states: torch.Tensor,
        down: torch.Tensor,
        up: torch.Tensor,
        *,
        fuse_down_activation: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        rows, dim = hidden_states.shape
        group_dim = dim // self.hc_count
        mixed_out = hidden_states.new_empty((rows, group_dim))
        injection_out = hidden_states.new_empty((rows, self.hc_count)) if self.use_combine else None
        direct_npu = hidden_states.device.type == "npu" and not torch.compiler.is_compiling()
        for start in range(0, rows, _HC_DECOMPOSED_MAX_ROWS):
            end = min(start + _HC_DECOMPOSED_MAX_ROWS, rows)
            chunk_rows = end - start
            pad_rows = _padded_nz_matmul_rows(chunk_rows)
            if direct_npu:
                norm_chunk = _grouped_gemma_rmsnorm(
                    hidden_states[start:end],
                    self._textgr_gamma,
                    self.config.rms_norm_eps,
                    self.hc_count,
                    padded_rows=pad_rows,
                )
            else:
                norm_chunk = grouped_gemma_rmsnorm(
                    hidden_states[start:end], self._textgr_gamma, self.config.rms_norm_eps, self.hc_count
                )
            mixed_chunk, inj_chunk = _textgr_decomposed_mix(
                norm_chunk,
                down,
                up,
                self.config.hc_lowrank,
                self.hc_count,
                self.use_combine,
                fuse_down_activation=fuse_down_activation,
                valid_rows=chunk_rows,
            )
            mixed_out[start:end].copy_(mixed_chunk)
            if injection_out is not None and inj_chunk is not None:
                injection_out[start:end].copy_(inj_chunk)
        return hidden_states, mixed_out, injection_out

    def _combine_and_mix_nz_chunked(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert self._textgr_nz_down is not None and self._textgr_nz_up is not None and self._textgr_gamma is not None
        rows, dim = hidden_states.shape
        group_dim = dim // self.hc_count
        combined_out = hidden_states.new_empty(hidden_states.shape)
        mixed_out = hidden_states.new_empty((rows, group_dim))
        injection_out = hidden_states.new_empty((rows, self.hc_count)) if self.use_combine else None
        norm_scratch = hidden_states.new_empty((_HC_DECOMPOSED_MAX_ROWS, dim))
        for start in range(0, rows, _HC_DECOMPOSED_MAX_ROWS):
            end = min(start + _HC_DECOMPOSED_MAX_ROWS, rows)
            chunk_rows = end - start
            pad_rows = _padded_nz_matmul_rows(chunk_rows)
            combine_norm = _hc_combine_final_norm_segmented if chunk_rows >= 80 else _hc_combine_final_norm
            norm_view = norm_scratch[:pad_rows]
            combine_norm(
                hidden_states[start:end],
                prev_block_output[start:end],
                None if prev_injection is None else prev_injection[start:end],
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
                combined_out=combined_out[start:end],
                normalized_out=norm_view,
                padded_normalized_rows=pad_rows,
            )
            mixed_chunk, inj_chunk = _textgr_decomposed_mix(
                norm_view,
                self._textgr_nz_down,
                self._textgr_nz_up,
                self.config.hc_lowrank,
                self.hc_count,
                self.use_combine,
                fuse_down_activation=True,
                valid_rows=chunk_rows,
            )
            mixed_out[start:end].copy_(mixed_chunk)
            if injection_out is not None and inj_chunk is not None:
                injection_out[start:end].copy_(inj_chunk)
        return combined_out, mixed_out, injection_out

    def _mix_stock(self, hidden_states: torch.Tensor):
        if self._textgr_down is None or self._textgr_up is None:
            raise RuntimeError("Stock TextGatedResidual ND weights were released; expected FRACTAL_NZ execution")
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            self._textgr_down,
            self._textgr_up,
            w_gate=self._textgr_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )
        mixed = outputs[0]
        injection = outputs[1].squeeze(0) if self.use_combine else None
        return hidden_states, mixed.squeeze(0), injection

    def _can_mix_single_op_nz(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None = None,
        prev_injection: torch.Tensor | None = None,
    ) -> bool:
        if not getattr(self, "_SINGLE_OP_NZ_ENABLED", AscendTextGatedResidual._SINGLE_OP_NZ_ENABLED):
            return False
        min_rows = int(getattr(self, "_SINGLE_OP_NZ_MIN_ROWS", AscendTextGatedResidual._SINGLE_OP_NZ_MIN_ROWS))
        if (
            hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or hidden_states.shape[0] < min_rows
            or hidden_states.shape[1] != 10240
            or not hidden_states.is_contiguous()
            or int(self.hc_count) != 4
            or int(self.config.hc_lowrank) != 320
        ):
            return False
        if prev_block_output is not None:
            rows = hidden_states.shape[0]
            group_dim = hidden_states.shape[1] // 4
            if (
                prev_block_output.device != hidden_states.device
                or prev_block_output.dtype != torch.bfloat16
                or prev_block_output.ndim != 2
                or prev_block_output.shape != (rows, group_dim)
                or not prev_block_output.is_contiguous()
            ):
                return False
            if prev_injection is not None and (
                prev_injection.device != hidden_states.device
                or prev_injection.dtype != torch.bfloat16
                or prev_injection.ndim != 2
                or prev_injection.shape != (rows, 4)
                or not prev_injection.is_contiguous()
            ):
                return False
        if getattr(self, "_hc_single_op_kernel_ready", None) is None:
            ready = False
            try:  # noqa: SIM105
                import vllm_ascend.vllm_ascend_C  # noqa: F401
            except Exception:
                pass
            c_ascend = getattr(torch.ops, "_C_ascend", None)
            if c_ascend is not None and hasattr(c_ascend, "npu_hc_gated_residual_nz"):
                ready = bool(
                    torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::npu_hc_gated_residual_nz", "PrivateUse1")
                )
            self._hc_single_op_kernel_ready = ready
        return bool(self._hc_single_op_kernel_ready)

    def _mix_impl(self, hidden_states: torch.Tensor):
        if (
            getattr(self, "_textgr_down", "present") is None
            and self._has_valid_nz_inputs(hidden_states)
            and hidden_states.shape[0] == 0
        ):
            group_dim = hidden_states.shape[1] // self.hc_count
            empty_inj = hidden_states.new_empty((0, self.hc_count)) if self.use_combine else None
            return hidden_states, hidden_states.new_empty((0, group_dim)), empty_inj
        if self._can_mix_textgr_nz(hidden_states):
            if AscendTextGatedResidual._can_mix_single_op_nz(self, hidden_states):
                _, mixed, injection = torch.ops._C_ascend.npu_hc_gated_residual_nz(
                    hidden_states,
                    self._textgr_nz_down,
                    self._textgr_nz_up,
                    self._textgr_gamma,
                    None,
                    None,
                    float(self.config.rms_norm_eps),
                    int(self.hc_count),
                    int(self.config.hc_lowrank),
                    bool(self.use_combine),
                )
                return hidden_states, mixed, injection if self.use_combine else None
            return self.mix_textgr_decomposed(hidden_states, use_nz=True, fuse_down_activation=True)
        return self._mix_stock(hidden_states)

    def _combine_and_mix_impl(self, hidden_states, prev_block_output, prev_injection):
        if (
            getattr(self, "_textgr_down", "present") is None
            and self._has_valid_nz_inputs(hidden_states)
            and hidden_states.shape[0] == 0
        ):
            group_dim = hidden_states.shape[1] // self.hc_count
            empty_inj = hidden_states.new_empty((0, self.hc_count)) if self.use_combine else None
            return hidden_states.new_empty(hidden_states.shape), hidden_states.new_empty((0, group_dim)), empty_inj
        if self._can_mix_textgr_nz(hidden_states):
            if AscendTextGatedResidual._can_mix_single_op_nz(self, hidden_states, prev_block_output, prev_injection):
                combined, mixed, injection = torch.ops._C_ascend.npu_hc_gated_residual_nz(
                    hidden_states,
                    self._textgr_nz_down,
                    self._textgr_nz_up,
                    self._textgr_gamma,
                    prev_block_output,
                    prev_injection,
                    float(self.config.rms_norm_eps),
                    int(self.hc_count),
                    int(self.config.hc_lowrank),
                    bool(self.use_combine),
                )
                return combined, mixed, injection if self.use_combine else None
            rows = hidden_states.shape[0]
            if rows > _HC_DECOMPOSED_MAX_ROWS:
                return self._combine_and_mix_nz_chunked(hidden_states, prev_block_output, prev_injection)
            pad_rows = _padded_nz_matmul_rows(rows)
            combine_norm = _hc_combine_final_norm_segmented if rows >= 80 else _hc_combine_final_norm
            combined, normalized = combine_norm(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
                padded_normalized_rows=pad_rows,
            )
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)
        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if hidden_states.device.type == "npu" and getattr(self, "_hc_module_id", None) is not None:
            mixed, injection = torch.ops.vllm.qwen4_exp_ascend_textgr_mix(
                hidden_states,
                self._hc_module_id,
                self.hc_count,
                self.use_combine,
            )
            return hidden_states, mixed, injection if self.use_combine else None
        return self._mix_impl(hidden_states)

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        if hidden_states.device.type == "npu" and getattr(self, "_hc_module_id", None) is not None:
            combined, mixed, injection = torch.ops.vllm.qwen4_exp_ascend_textgr_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._hc_module_id,
                self.hc_count,
                self.use_combine,
            )
            return combined, mixed, injection if self.use_combine else None
        return self._combine_and_mix_impl(hidden_states, prev_block_output, prev_injection)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def _textgr_mix_op(
    hidden_states: torch.Tensor,
    module_id: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del hc_count
    module = _resolve_hc_module(module_id)
    _, mixed, injection = module._mix_impl(hidden_states)
    if not use_combine or injection is None:
        injection = hidden_states.new_empty((0,))
    return mixed, injection


def _textgr_mix_fake(
    hidden_states: torch.Tensor,
    module_id: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del module_id
    rows = hidden_states.shape[0]
    group_dim = hidden_states.shape[1] // hc_count
    mixed = hidden_states.new_empty((rows, group_dim))
    injection = hidden_states.new_empty((rows, hc_count)) if use_combine else hidden_states.new_empty((0,))
    return mixed, injection


def _textgr_combine_and_mix_op(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    module_id: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del hc_count
    module = _resolve_hc_module(module_id)
    combined, mixed, injection = module._combine_and_mix_impl(hidden_states, prev_block_output, prev_injection)
    if not use_combine or injection is None:
        injection = hidden_states.new_empty((0,))
    return combined, mixed, injection


def _textgr_combine_and_mix_fake(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    module_id: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del prev_block_output, prev_injection, module_id
    rows = hidden_states.shape[0]
    group_dim = hidden_states.shape[1] // hc_count
    combined = hidden_states.new_empty(hidden_states.shape)
    mixed = hidden_states.new_empty((rows, group_dim))
    injection = hidden_states.new_empty((rows, hc_count)) if use_combine else hidden_states.new_empty((0,))
    return combined, mixed, injection


direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_mix",
    op_func=_textgr_mix_op,
    fake_impl=_textgr_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_combine_and_mix",
    op_func=_textgr_combine_and_mix_op,
    fake_impl=_textgr_combine_and_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


AscendTextGatedResidual._SINGLE_OP_NZ_ENABLED = os.environ.get("VLLM_ASCEND_HC_SINGLE_OP_NZ", "1") != "0"
AscendTextGatedResidual._SINGLE_OP_NZ_MIN_ROWS = int(os.environ.get("VLLM_ASCEND_HC_SINGLE_OP_MIN_ROWS", "36"))


def _prewarm_hc_nz_kernels(modules: list[AscendTextGatedResidual]) -> None:
    """Pre-warm single-op NZ and small-batch Triton kernels before stream capture."""
    seen_modes: set[bool] = set()
    with torch.no_grad():
        for module in modules:
            use_combine = bool(module.use_combine)
            if use_combine in seen_modes or module._textgr_nz_down is None or module._textgr_gamma is None:
                continue
            seen_modes.add(use_combine)
            device = module._textgr_gamma.device
            dim = int(module.hyper_hidden_size)
            group_dim = dim // int(module.hc_count)
            probe = torch.empty((160, dim), dtype=torch.bfloat16, device=device)
            warm_buckets = (4, 20, 40, 80, 160) if module._can_mix_single_op_nz(probe) else (4, 40, 80, 88)
            for warm_rows in warm_buckets:
                h = torch.zeros((warm_rows, dim), dtype=torch.bfloat16, device=device)
                b = torch.zeros((warm_rows, group_dim), dtype=torch.bfloat16, device=device)
                inj = torch.zeros((warm_rows, module.hc_count), dtype=torch.bfloat16, device=device)
                module._mix_impl(h)
                module._combine_and_mix_impl(h, b, inj)
            if len(seen_modes) == 2:
                break


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules: list[AscendTextGatedResidual] = []
    first_cfg = None
    hc_modules = [m for m in model.modules() if isinstance(m, AscendTextGatedResidual)]
    if not hc_modules:
        return
    for module in hc_modules:
        if first_cfg is None and module._vllm_config_snapshot is not None:
            first_cfg = module._vllm_config_snapshot
    enable_nz = _should_prepare_model_nz(model, first_cfg)
    released_any = False
    for module in hc_modules:
        was_nd_present = module._textgr_down is not None or (
            isinstance(getattr(module._down_linear(), "weight", None), torch.Tensor)
            and module._down_linear().weight.numel() > 0
        )
        module.prepare_textgr_weights()
        if enable_nz and module.prepare_textgr_nz_weights(release_nd=True):
            nz_modules.append(module)
            nz_bytes += sum(
                weight.untyped_storage().nbytes() for weight in (module._textgr_nz_down, module._textgr_nz_up)
            )
            if was_nd_present:
                released_any = True
    if released_any:
        _prewarm_hc_nz_kernels(nz_modules)
        gc.collect()
        npu = getattr(torch, "npu", None)
        empty_cache = getattr(npu, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
        logger.info(
            "Replaced TextGR ND weights in-place with FRACTAL_NZ for %d modules (%d bytes, +0 extra HBM)",
            len(nz_modules),
            nz_bytes,
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual and A3 CV-fusion integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream (supporting both native
BF16 checkpoints and quantized W4A8/W8A8/C8 checkpoints). On Ascend A3, the deep
Cube-Vector (CV) fusion and tapered multi-stream pipeline runs directly on native
BF16 HyperConnection weights without requiring the optional ``cann_ops_transformer``
extension; other Ascend devices use the decomposed NZ / stock TextGatedResidual path.
"""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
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
from vllm_ascend.ops.triton.qwen4_exp.hc_cv_fusion import (
    CANN_EXT_AVAILABLE,
    bind_up_derived_data_ptr_safe,
    hc_cv_op,
    interleave_up_weight,
    prewarm_hc_cv_arenas,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


def _in_aclgraph_capture_or_warmup() -> bool:
    """Return True during ACLGraph warmup/capture, False in plain eager steps.

    Warmup runs immediately before NPUGraph.capture_begin() execute under
    cudagraph_runtime_mode != NONE so Triton kernels JIT-compile outside stream
    capture, while eager prefill / eager MTP runs keep cudagraph_runtime_mode == NONE.
    """
    if _ACTIVE_GRAPH.get() is not None:
        return True
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(callable(is_capturing) and is_capturing())


# Keep the graph-only decomposition within the established Decode/MTP tuning
# range. Larger Prefill batches use the stock TextGatedResidual implementation;
# this is a rollout/performance boundary, not a kernel shape restriction.
_HC_DECOMPOSED_MAX_ROWS = 256
# Two-stream segmented normalization amortizes its setup at medium row counts.
# Retain the conservative cross-device dispatch point; A3-only calibration is
# not sufficient to lower this threshold for every supported device.
_HC_SEGMENTED_NORM_MIN_ROWS = 80


@lru_cache(maxsize=1)
def _textgr_decomposed_nz_supported() -> bool:
    return get_ascend_device_type() in {AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5}


def _hc_cv_fusion_supported() -> bool:
    if os.environ.get("VLLM_ASCEND_QWEN4_HC_CV_FUSION", "1") == "0":
        return False
    return CANN_EXT_AVAILABLE and get_ascend_device_type() == AscendDeviceType.A3


def _hc_decomposed_scope_active() -> bool:
    # Dynamo traces the graph implementation, not the host capture lifecycle.
    # The caller already checks shape, dtype and prepared NZ weights. Keep the
    # decomposed implementation traceable without reading host ContextVars.
    if torch.compiler.is_compiling():
        return True
    return _in_aclgraph_capture_or_warmup()


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    *,
    fuse_down_activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    direct_npu = normalized.device.type == "npu" and not torch.compiler.is_compiling()
    down_output = F.linear(normalized, down)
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
    """Preserve the upstream checkpoint and prepare Ascend HC weight layouts."""

    _textgr_gamma: torch.Tensor | None
    _textgr_down: torch.Tensor | None
    _textgr_up: torch.Tensor | None
    _textgr_gate: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None
    _hc_cv_gamma: torch.Tensor | None
    _hc_cv_scale: torch.Tensor | None
    _hc_cv_down_nd: torch.Tensor | None
    _hc_cv_dt_nz: torch.Tensor | None
    _hc_cv_up_nd: torch.Tensor | None
    _hc_cv_ut_nd: torch.Tensor | None
    _hc_cv_ut_nz: torch.Tensor | None
    _hc_cv_u_int32: torch.Tensor | None
    _hc_cv_u_int128: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        per_branch_norm = bool(getattr(self.config, "hc_per_branch_norm", True))
        self._textgr_enabled = per_branch_norm
        self._hc_cv_enabled = per_branch_norm
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        # Must be set before Linear post-load processing; both the vendor ABI
        # and A3 CV-fusion consume ND BF16 weights rather than Linear-layer NZ storage.
        if per_branch_norm:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        # Weight views and derived layouts must not be backed up as buffers
        # during level-2 sleep; prepare_*_weights refreshes them on reload.
        self._textgr_down = None
        self._textgr_up = None
        self._textgr_gate = None
        self._textgr_nz_down = None
        self._textgr_nz_up = None
        self._clear_hc_cv_weights()

    def _clear_hc_cv_weights(self) -> None:
        self._hc_cv_gamma = None
        self._hc_cv_scale = None
        self._hc_cv_down_nd = None
        self._hc_cv_dt_nz = None
        self._hc_cv_up_nd = None
        self._hc_cv_ut_nd = None
        self._hc_cv_ut_nz = None
        self._hc_cv_u_int32 = None
        self._hc_cv_u_int128 = None

    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        if not getattr(self, "_textgr_enabled", True):
            return

        # Keep the upstream implementation available when the optional CANN
        # extension is absent.  The operator is registered by the import below.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to Ascend Triton/upstream HC path: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight.detach()
            self._textgr_down = merged[: self.config.hc_lowrank].contiguous()
            self._textgr_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count].contiguous()
        else:
            self._textgr_down = self.input_mix_weight_down.weight.detach().contiguous()
            self._textgr_gate = None
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()

    def _merged_textgr_down(self) -> torch.Tensor:
        if self.use_combine:
            return self.input_mix_weight_down_block_inject.weight.detach()
        return self.input_mix_weight_down.weight.detach()

    def prepare_hc_cv_weights(self) -> bool:
        """Prepare A3 CV-fusion weights directly from native BF16 / quantized model HC parameters.

        Decoupled from ``cann_ops_transformer`` so both native BF16 checkpoints
        (``quant_config=None``) and quantized checkpoints take the A3 CV-fusion
        fast path regardless of whether the optional vendor extension is installed.
        """
        if not getattr(self, "_hc_cv_enabled", False) or not _hc_cv_fusion_supported():
            self._clear_hc_cv_weights()
            return False

        raw_norm = self.hc_norm.weight.detach()
        raw_down = self._merged_textgr_down()
        raw_up = self.input_mix_weight_up.weight.detach()
        expected_down_rows = 260 if self.use_combine else 256
        if (
            self.hc_count != 4
            or self.hyper_hidden_size != 8192
            or getattr(self.config, "hc_lowrank", 0) != 256
            or abs(float(getattr(self.config, "rms_norm_eps", 1e-6)) - 1e-6) > 1e-9
            or raw_norm.device.type != "npu"
            or raw_norm.dtype not in (torch.bfloat16, torch.float32)
            or raw_down.device != raw_norm.device
            or raw_up.device != raw_norm.device
            or raw_down.dtype != torch.bfloat16
            or raw_up.dtype != torch.bfloat16
            or tuple(raw_down.shape) != (expected_down_rows, 8192)
            or tuple(raw_up.shape) != (8192, 256)
        ):
            self._clear_hc_cv_weights()
            return False

        gamma = raw_norm.to(dtype=torch.float32, copy=True).reshape(-1).contiguous()
        if gamma.numel() == 2048:
            scale = (1.0 + gamma).repeat(4).contiguous()
        elif gamma.numel() == 8192:
            scale = (1.0 + gamma).contiguous()
        else:
            self._clear_hc_cv_weights()
            return False

        import torch_npu

        try:
            down_nd = F.pad(raw_down, (0, 0, 0, 288 - raw_down.shape[0])).clone().contiguous()
            dt_full_nz = torch_npu.npu_format_cast(down_nd.clone(), ACL_FORMAT_FRACTAL_NZ)
            up_nd = raw_up.clone().contiguous()
            ut_nz = torch_npu.npu_format_cast(up_nd.t().contiguous().clone(), ACL_FORMAT_FRACTAL_NZ)
            if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (dt_full_nz, ut_nz)):
                self._clear_hc_cv_weights()
                return False
            dt_nz = dt_full_nz.t()
            u_int32 = interleave_up_weight(up_nd, bn_c=64)
            u_int128 = interleave_up_weight(up_nd, bn_c=128)
        except RuntimeError as exc:
            logger.warning_once("Qwen4 HC CV-fusion weight preparation failed, retaining stock path: %s", exc)
            self._clear_hc_cv_weights()
            return False

        refill_derived(self, "_hc_cv_gamma", gamma)
        refill_derived(self, "_hc_cv_scale", scale)
        refill_derived(self, "_hc_cv_down_nd", down_nd)
        refill_derived(self, "_hc_cv_dt_nz", dt_nz)
        bind_up_derived_data_ptr_safe(self, refill_derived, up_nd, ut_nz)
        refill_derived(self, "_hc_cv_u_int32", u_int32)
        refill_derived(self, "_hc_cv_u_int128", u_int128)
        return True

    def _can_use_hc_cv(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._hc_cv_scale is not None
            and self._hc_cv_gamma is not None
            and self._hc_cv_down_nd is not None
            and self._hc_cv_dt_nz is not None
            and self._hc_cv_ut_nd is not None
            and self._hc_cv_ut_nz is not None
            and self._hc_cv_u_int32 is not None
            and self._hc_cv_u_int128 is not None
            and hidden_states.device == self._hc_cv_scale.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == 8192
        )

    def prepare_textgr_nz_weights(self) -> bool:
        """Build an immutable BF16 NZ pair for the decomposed backend."""
        if not self._textgr_enabled or self._textgr_up is None:
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        down, up = self._merged_textgr_down(), self._textgr_up
        if (
            any(
                weight.dtype != torch.bfloat16
                or weight.device.type != "npu"
                or weight.ndim != 2
                or any(dim == 0 or dim % 16 for dim in weight.shape)
                for weight in (down, up)
            )
            or not _textgr_decomposed_nz_supported()
        ):
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        import torch_npu

        try:
            nz_down = torch_npu.npu_format_cast(down.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            nz_up = torch_npu.npu_format_cast(up, ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        # Preserve captured graph addresses when weights are reloaded.
        refill_derived(self, "_textgr_nz_down", nz_down)
        refill_derived(self, "_textgr_nz_up", nz_up)
        return True

    def _can_mix_textgr_nz(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
            and 0 < hidden_states.shape[0] <= _HC_DECOMPOSED_MAX_ROWS
            and hidden_states.stride(-1) == 1
            and _hc_decomposed_scope_active()
        )

    def mix_textgr_decomposed(
        self,
        hidden_states: torch.Tensor,
        *,
        use_nz: bool,
        normalized: torch.Tensor | None = None,
        fuse_down_activation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Experimentally compare stock, decomposed ND, and decomposed NZ."""
        if (
            not self._textgr_enabled
            or self._textgr_gamma is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self._textgr_gamma.device
        ):
            return self.mix(hidden_states)
        if use_nz:
            down, up = self._textgr_nz_down, self._textgr_nz_up
            if down is None or up is None:
                return self.mix(hidden_states)
        else:
            down, up = self._merged_textgr_down(), self._textgr_up
        if normalized is None:
            norm_fn = (
                _grouped_gemma_rmsnorm
                if hidden_states.device.type == "npu" and not torch.compiler.is_compiling()
                else grouped_gemma_rmsnorm
            )
            normalized = norm_fn(hidden_states, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
        elif (
            normalized.shape != hidden_states.shape
            or normalized.dtype != hidden_states.dtype
            or normalized.device != hidden_states.device
        ):
            raise ValueError("TextGR normalized input must match the residual shape, dtype, and device")
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            self.config.hc_lowrank,
            self.hc_count,
            self.use_combine,
            fuse_down_activation=fuse_down_activation,
        )
        return hidden_states, mixed, injection

    def mix(self, hidden_states: torch.Tensor):
        if self._can_use_hc_cv(hidden_states):
            return hc_cv_op(
                hidden_states,
                None,
                None,
                self._hc_cv_scale,
                self._hc_cv_down_nd,
                self._hc_cv_dt_nz,
                self._hc_cv_ut_nd,
                self._hc_cv_ut_nz,
                self._hc_cv_u_int32,
                self._hc_cv_u_int128,
                self.use_combine,
                self._hc_cv_gamma,
            )
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if self._can_mix_textgr_nz(hidden_states):
            return self.mix_textgr_decomposed(hidden_states, use_nz=True, fuse_down_activation=True)
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        if self.use_combine:
            merged = down.weight.detach()
            w_down = merged[: self.config.hc_lowrank]
            w_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count]
        else:
            w_down = down.weight.detach()
            w_gate = None
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            w_down,
            self.input_mix_weight_up.weight.detach(),
            w_gate=w_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )
        mixed = outputs[0]
        injection = outputs[1].squeeze(0) if self.use_combine else None
        return hidden_states, mixed.squeeze(0), injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if self._can_use_hc_cv(hidden_states) and prev_block_output is not None and prev_injection is not None:
            return hc_cv_op(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._hc_cv_scale,
                self._hc_cv_down_nd,
                self._hc_cv_dt_nz,
                self._hc_cv_ut_nd,
                self._hc_cv_ut_nz,
                self._hc_cv_u_int32,
                self._hc_cv_u_int128,
                self.use_combine,
                self._hc_cv_gamma,
            )
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        # Fused norm consumes a full row of block output for every residual row.
        # Graph padding can leave fewer live block rows; combine_final handles
        # that case with masked loads, followed by the existing mix path.
        if self._can_mix_textgr_nz(hidden_states) and prev_block_output.shape[0] == hidden_states.shape[0]:
            combine_args = (
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            if hidden_states.shape[0] >= _HC_SEGMENTED_NORM_MIN_ROWS:
                combined, normalized = _hc_combine_final_norm_segmented(*combine_args)
            else:
                combined, normalized = _hc_combine_final_norm(*combine_args)
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if getattr(self, "_hc_cv_enabled", False) and hidden_states.device.type == "npu":
            return combine_final(hidden_states, block_output, injection, self.hc_count)
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules = 0
    cv_modules = 0
    first_cv_scale: torch.Tensor | None = None
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            if module.prepare_hc_cv_weights():
                cv_modules += 1
                if first_cv_scale is None:
                    first_cv_scale = module._hc_cv_scale
                continue
            if module.prepare_textgr_nz_weights():
                nz_down, nz_up = module._textgr_nz_down, module._textgr_nz_up
                if nz_down is None or nz_up is None:
                    raise RuntimeError("TextGR NZ preparation succeeded without both weights")
                nz_modules += 1
                nz_bytes += sum(weight.untyped_storage().nbytes() for weight in (nz_down, nz_up))
    if first_cv_scale is not None:
        prewarm_hc_cv_arenas(first_cv_scale)
    if cv_modules:
        logger.info("Prepared Qwen4 HC CV-fusion weights for %d modules", cv_modules)
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)

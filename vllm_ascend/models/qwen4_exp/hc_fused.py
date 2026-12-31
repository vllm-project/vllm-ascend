# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The CANN and
Triton paths exchange final injection weights. If TextGatedResidual is
unavailable, delegate the whole operation to upstream, which uses logits.
"""

from typing import cast

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_combine_final_norm_segmented,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    _textgr_decomposed_nz_supported,
    _textgr_mix,
    combine_final,
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
    try_hc_combine_mix,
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


# Keep the graph-only decomposition within the measured decode/MTP range.
_HC_DECOMPOSED_MAX_ROWS = 256
# Two-stream segmented normalization amortizes its setup at medium row counts.
# Retain the conservative cross-device dispatch point; A3-only calibration is
# not sufficient to lower this threshold for every supported device.
_HC_SEGMENTED_NORM_MIN_ROWS = 80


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
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _textgr_gamma: torch.Tensor | None
    _textgr_up: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_textgr_state()

    @classmethod
    def adapt_mtp_mixer(cls, mixer: GatedResidual) -> None:
        """Keep the predictor's registered parameters and loaders while switching to final injection weights."""
        if isinstance(mixer, cls):
            return
        if type(mixer) is not GatedResidual:
            raise TypeError(f"Unexpected Qwen4Exp MTP mixer: {type(mixer).__name__}")
        mixer.__class__ = cls
        cast(AscendTextGatedResidual, mixer)._init_textgr_state()

    def _init_textgr_state(self) -> None:
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        # Weight views and derived layouts must not be backed up as buffers
        # during level-2 sleep; prepare_textgr_weights refreshes them on reload.
        self._textgr_up = None
        self._textgr_nz_down = None
        self._textgr_nz_up = None
        self._prefill_nz_down = None
        self._prefill_nz_up = None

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
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        self._prefill_nz_down = None
        self._prefill_nz_up = None
        # Keep the up view for NZ preparation. The CANN and prefill paths
        # read live parameters so they never retain stale down/gate slices.
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()

    def _merged_textgr_down(self) -> torch.Tensor:
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        return down.weight

    def prepare_textgr_nz_weights(self) -> bool:
        """Build the BF16 NZ weight pair used by small decode graphs."""
        if not self._textgr_enabled or self._textgr_up is None:
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        down, up = self._merged_textgr_down().detach(), self._textgr_up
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
        self._prefill_nz_down = None
        self._prefill_nz_up = None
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
            down, up = self._merged_textgr_down().detach(), self._textgr_up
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
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if self._can_mix_textgr_nz(hidden_states):
            return self.mix_textgr_decomposed(hidden_states, use_nz=True, fuse_down_activation=True)
        return _textgr_mix(
            hidden_states,
            self._textgr_gamma,
            self._merged_textgr_down(),
            self.input_mix_weight_up.weight,
            hc_count=self.hc_count,
            rank=self.config.hc_lowrank,
            eps=self.config.rms_norm_eps,
            use_combine=self.use_combine,
        )

    def _get_or_prepare_prefill_nz_weights(
        self, rows: int | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return FRACTAL_NZ prefill weights on supported eager NPU paths, invalidating cleanly on reload."""
        if torch.compiler.is_compiling() or _hc_decomposed_scope_active():
            return None, None
        from vllm_ascend.ops.triton.qwen4_exp import hc_prefill

        if hc_prefill.TUNING is None or hc_prefill.TUNING.recompute_norm or not hc_prefill._has_ascendc_combine_norm():
            return None, None
        from vllm_ascend.ops.triton.qwen4_exp import hc as hc_ops

        if not hc_ops._hc_prefill_supported():
            return None, None
        raw_down = self._merged_textgr_down().detach()
        rank = self.config.hc_lowrank
        if rows is not None and not hc_prefill.supports_mix_rows(rows, raw_down.shape[1], rank):
            return None, None
        raw_up = self.input_mix_weight_up.weight.detach()
        streams = self.hc_count
        if streams <= 0 or raw_down.shape[1] % streams != 0:
            return None, None
        hidden = raw_down.shape[1] // streams
        if not hc_prefill._supports_ascendc_mix_columns(
            raw_down.shape[1], hidden, streams, raw_down.shape[1], raw_down.shape, raw_up.shape
        ):
            return None, None
        nz_down = getattr(self, "_textgr_nz_down", None)
        nz_up = getattr(self, "_textgr_nz_up", None)
        if nz_down is None:
            nz_down = getattr(self, "_prefill_nz_down", None)
            if nz_down is None:
                if (
                    raw_down.dtype == torch.bfloat16
                    and raw_down.device.type == "npu"
                    and raw_down.ndim == 2
                    and raw_down.shape[1] % 16 == 0
                ):
                    import torch_npu

                    is_capturing = getattr(torch_npu.npu, "is_current_stream_capturing", None)
                    if not (callable(is_capturing) and is_capturing()):
                        pad_rows = (16 - (raw_down.shape[0] % 16)) % 16
                        padded = (
                            torch.nn.functional.pad(raw_down, (0, 0, 0, pad_rows))
                            if pad_rows
                            else raw_down.contiguous()
                        )
                        try:
                            cand = torch_npu.npu_format_cast(padded.contiguous(), ACL_FORMAT_FRACTAL_NZ)
                            if torch_npu.get_npu_format(cand) == ACL_FORMAT_FRACTAL_NZ:
                                nz_down = cand
                                self._prefill_nz_down = nz_down
                        except RuntimeError:
                            nz_down = None
        # Only prepare prefill NZ up weight for non-power-of-two low-rank widths (e.g. Qwen3.8 rank=320).
        if nz_up is None and (rank & (rank - 1)) != 0:
            nz_up = getattr(self, "_prefill_nz_up", None)
            if nz_up is None:
                if (
                    raw_up.dtype == torch.bfloat16
                    and raw_up.device.type == "npu"
                    and raw_up.ndim == 2
                    and raw_up.shape[0] % 16 == 0
                    and raw_up.shape[1] % 16 == 0
                ):
                    import torch_npu

                    is_capturing = getattr(torch_npu.npu, "is_current_stream_capturing", None)
                    if not (callable(is_capturing) and is_capturing()):
                        try:
                            cand = torch_npu.npu_format_cast(raw_up.contiguous(), ACL_FORMAT_FRACTAL_NZ)
                            if torch_npu.get_npu_format(cand) == ACL_FORMAT_FRACTAL_NZ:
                                nz_up = cand
                                self._prefill_nz_up = nz_up
                        except RuntimeError:
                            nz_up = None
        return nz_down, nz_up

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        inputs = (hidden_states, prev_block_output, prev_injection)
        if not self._can_mix_textgr_nz(hidden_states):
            prepare_nz = getattr(self, "_get_or_prepare_prefill_nz_weights", None)
            nz_down, nz_up = prepare_nz(hidden_states.shape[0]) if callable(prepare_nz) else (None, None)
            nz_kwargs = {}
            if nz_down is not None:
                nz_kwargs["nz_down"] = nz_down
            if nz_up is not None:
                nz_kwargs["nz_up"] = nz_up
            outputs = try_hc_combine_mix(
                *inputs,
                self._textgr_gamma,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                use_combine=self.use_combine,
                **nz_kwargs,
            )
            if outputs is not None:
                return outputs
        elif prev_block_output.shape[0] == hidden_states.shape[0]:
            norm_inputs = (*inputs, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
            if hidden_states.shape[0] >= _HC_SEGMENTED_NORM_MIN_ROWS:
                combined, normalized = _hc_combine_final_norm_segmented(*norm_inputs)
            else:
                combined, normalized = _hc_combine_final_norm(*norm_inputs)
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        # Fused norm needs a full block row. The regular combine masks padding.
        return self.mix(self.combine(*inputs))

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules = 0
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            if module.prepare_textgr_nz_weights():
                nz_down, nz_up = module._textgr_nz_down, module._textgr_nz_up
                if nz_down is None or nz_up is None:
                    raise RuntimeError("TextGR NZ preparation succeeded without both weights")
                nz_modules += 1
                nz_bytes += sum(weight.untyped_storage().nbytes() for weight in (nz_down, nz_up))
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)

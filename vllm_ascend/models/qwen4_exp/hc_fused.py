# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The matching CANN
package provides the stock path. The A3 candidate uses private prepacked NZ
weights, and both Ascend paths produce final injection weights.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
from vllm.utils.torch_utils import direct_register_custom_op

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
# On Atlas A2 (910B4), cold-HBM serving profiling shows decomposed ND HC wins
# at M<=16 (c=1/c=2) while stock TextGatedResidual wins at M>=28 (c=4+).
_HC_DECOMPOSED_MAX_ROWS_A2 = 16
_HC_DECOMPOSED_MAX_ROWS = 256
# Two-stream segmented normalization amortizes its setup at medium row counts.
# Retain the conservative cross-device dispatch point; A3-only calibration is
# not sufficient to lower this threshold for every supported device.
_HC_SEGMENTED_NORM_MIN_ROWS = 80


@lru_cache(maxsize=1)
def _textgr_decomposed_nz_supported() -> bool:
    # On Atlas A2, ND F.linear matches or beats FRACTAL_NZ for small decode rows,
    # so avoid duplicating ~700 MB of FRACTAL_NZ weights on A2.
    return get_ascend_device_type() in {AscendDeviceType.A3, AscendDeviceType.A5}


@lru_cache(maxsize=1)
def _textgr_decomposed_max_rows() -> int:
    dev = get_ascend_device_type()
    if dev == AscendDeviceType.A2:
        return _HC_DECOMPOSED_MAX_ROWS_A2
    if dev in {AscendDeviceType.A3, AscendDeviceType.A5}:
        return _HC_DECOMPOSED_MAX_ROWS
    return 0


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


def _can_run_decomposed_runtime(hidden_states: torch.Tensor, gamma: torch.Tensor) -> bool:
    max_rows = _textgr_decomposed_max_rows()
    return (
        max_rows > 0
        and hidden_states.device == gamma.device
        and hidden_states.device.type == "npu"
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= max_rows
        and hidden_states.stride(-1) == 1
        and _in_aclgraph_capture_or_warmup()
    )


def _ascend_textgr_mix_impl(
    hidden_states: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_run_decomposed_runtime(hidden_states, gamma):
        down = down_nz if (down_nz is not None and up_nz is not None) else down_nd
        up = up_nz if (down_nz is not None and up_nz is not None) else up_nd
        normalized = _grouped_gemma_rmsnorm(hidden_states, gamma, eps, hc_count)
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            lowrank,
            hc_count,
            use_combine,
            fuse_down_activation=True,
        )
        if injection is None:
            injection = hidden_states.new_empty((0, hc_count))
        return mixed, injection

    if use_combine:
        w_down = down_nd[:lowrank]
        w_gate = down_nd[lowrank : lowrank + hc_count]
    else:
        w_down = down_nd
        w_gate = None
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        hidden_states.unsqueeze(0),
        w_down,
        up_nd,
        w_gate=w_gate,
        channels=hc_count,
        gamma=gamma,
        eps=eps,
        need_backward=False,
    )
    mixed = outputs[0].squeeze(0)
    injection = outputs[1].squeeze(0) if use_combine else hidden_states.new_empty((0, hc_count))
    return mixed, injection


def _ascend_textgr_mix_fake(
    hidden_states: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del down_nd, up_nd, down_nz, up_nz, gamma, lowrank, eps
    rows = hidden_states.shape[0]
    h = hidden_states.shape[1] // hc_count
    inj_rows = rows if use_combine else 0
    return (
        hidden_states.new_empty((rows, h)),
        hidden_states.new_empty((inj_rows, hc_count)),
    )


def _ascend_textgr_combine_and_mix_impl(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _can_run_decomposed_runtime(hidden_states, gamma) and prev_block_output.shape[0] == hidden_states.shape[0]:
        down = down_nz if (down_nz is not None and up_nz is not None) else down_nd
        up = up_nz if (down_nz is not None and up_nz is not None) else up_nd
        combine_args = (hidden_states, prev_block_output, prev_injection, gamma, eps, hc_count)
        if hidden_states.shape[0] >= _HC_SEGMENTED_NORM_MIN_ROWS:
            combined, normalized = _hc_combine_final_norm_segmented(*combine_args)
        else:
            combined, normalized = _hc_combine_final_norm(*combine_args)
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            lowrank,
            hc_count,
            use_combine,
            fuse_down_activation=True,
        )
        if injection is None:
            injection = hidden_states.new_empty((0, hc_count))
        return combined, mixed, injection

    combined = combine_final(hidden_states, prev_block_output, prev_injection, hc_count)
    mixed, injection = _ascend_textgr_mix_impl(
        combined,
        down_nd,
        up_nd,
        down_nz,
        up_nz,
        gamma,
        lowrank,
        hc_count,
        eps,
        use_combine,
    )
    return combined, mixed, injection


def _ascend_textgr_combine_and_mix_fake(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor | None,
    up_nz: torch.Tensor | None,
    gamma: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del prev_block_output, prev_injection, down_nd, up_nd, down_nz, up_nz, gamma, lowrank, eps
    rows = hidden_states.shape[0]
    h = hidden_states.shape[1] // hc_count
    inj_rows = rows if use_combine else 0
    return (
        hidden_states.new_empty(hidden_states.shape),
        hidden_states.new_empty((rows, h)),
        hidden_states.new_empty((inj_rows, hc_count)),
    )


direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_mix",
    op_func=_ascend_textgr_mix_impl,
    fake_impl=_ascend_textgr_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_combine_and_mix",
    op_func=_ascend_textgr_combine_and_mix_impl,
    fake_impl=_ascend_textgr_combine_and_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


class AscendTextGatedResidual(GatedResidual):
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _textgr_gamma: torch.Tensor | None
    _textgr_down: torch.Tensor | None
    _textgr_up: torch.Tensor | None
    _textgr_gate: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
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
        self._textgr_down = None
        self._textgr_up = None
        self._textgr_gate = None
        self._textgr_nz_down = None
        self._textgr_nz_up = None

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

    def prepare_textgr_nz_weights(self) -> bool:
        """Build an immutable BF16 NZ pair for the A3 decomposed backend."""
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
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if hidden_states.device.type == "npu":
            mixed, inj = torch.ops.vllm.qwen4_exp_ascend_textgr_mix(
                hidden_states,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight.detach(),
                self._textgr_nz_down,
                self._textgr_nz_up,
                self._textgr_gamma,
                int(self.config.hc_lowrank),
                int(self.hc_count),
                float(self.config.rms_norm_eps),
                bool(self.use_combine),
            )
            return hidden_states, mixed, (inj if self.use_combine else None)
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
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        if hidden_states.device.type == "npu":
            if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
                raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
            if self._textgr_gamma is None:
                raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
            combined, mixed, inj = torch.ops.vllm.qwen4_exp_ascend_textgr_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight.detach(),
                self._textgr_nz_down,
                self._textgr_nz_up,
                self._textgr_gamma,
                int(self.config.hc_lowrank),
                int(self.hc_count),
                float(self.config.rms_norm_eps),
                bool(self.use_combine),
            )
            return combined, mixed, (inj if self.use_combine else None)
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

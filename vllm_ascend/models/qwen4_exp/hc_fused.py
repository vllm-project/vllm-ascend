# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""AscendC TextGatedResidual integration for Qwen4Exp HyperConnections.

Requires the matching CANN TextGatedResidual package and Torch extension. Keep
checkpoint names/layouts inherited from upstream; only replace HC execution.
Injection tensors in this class are final weights, unlike upstream logits.
"""

from functools import wraps

import torch
import torch.nn.functional as F
from vllm.logger import logger
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    combine_final,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, vllm_version_is


def _adapt_hc_output_padding(projection: MergedColumnParallelLinear, padding_size: int) -> None:
    # vLLM 0.34 represents the alignment rows as a third shard. They never
    # come from the checkpoint, and layerwise reload must count only real rows.
    padding_shard_id = projection.shard_ids[-1]
    weight = projection.weight
    original_loader = weight.weight_loader
    weight.data[-padding_size:].zero_()
    set_weight_attrs(weight, {"weight_loader_numel": weight[:-padding_size].numel()})

    @wraps(original_loader)
    def load_with_output_padding(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        original_loader(param, loaded_weight, loaded_shard_id)
        param.data[-padding_size:].zero_()
        projection.validate_shard_id(padding_shard_id, param)

    weight.weight_loader = load_with_output_padding


# The packed A3 path was validated for Qwen4-35B-A3B only.
# Layout is (hidden size, number of streams, projection rank).
_A3_TEXTGR_SHAPE = (2048, 4, 256)
_HC_COMPILED_DECODE_MAX_ROWS = 16


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    down_output = F.linear(normalized, down)
    injection = None
    if use_combine:
        activated, injection = _hc_down_silu_inject(down_output, lowrank, hc_count)
    else:
        activated = _hc_silu(down_output[:, :lowrank], hc_count)
    gate = F.linear(activated, up)
    mixed = _hc_gate_mix(normalized, gate, hc_count)
    return mixed, injection


def _textgr_cann_mix(
    residual: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor | None,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        residual.unsqueeze(0), down, up, w_gate=gate, channels=hc_count, gamma=gamma, eps=eps, need_backward=False
    )
    return outputs[0].squeeze(0), outputs[1].squeeze(0) if gate is not None else None


def _textgr_compiled_mix(
    residual: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor | None,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
    block_output: torch.Tensor | None = None,
    prev_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Choose the kernel when the compiled model runs with a concrete batch.
    # The warmup also invokes this path before ACLGraph records the kernels.
    rows = residual.shape[0]
    use_nz = 0 < rows <= _HC_COMPILED_DECODE_MAX_ROWS and residual.stride(-1) == 1
    combined = residual
    normalized = None
    if block_output is not None:
        if use_nz and block_output.shape[0] == rows:
            combined, normalized = _hc_combine_final_norm(residual, block_output, prev_injection, gamma, eps, hc_count)
        elif block_output.shape[0] < rows:
            # Only the leading rows have a pending update in a padded ACLGraph.
            active = block_output.shape[0]
            weights = None if prev_injection is None else prev_injection[:active]
            updated = combine_final(residual[:active], block_output, weights, hc_count)
            combined = torch.cat((updated, residual[active:]))
        else:
            combined = combine_final(residual, block_output, prev_injection, hc_count)
    if use_nz:
        if normalized is None:
            normalized = _grouped_gemma_rmsnorm(combined, gamma, eps, hc_count)
        mixed, injection = _textgr_decomposed_mix(normalized, nz_down, nz_up, down.shape[0], hc_count, gate is not None)
    else:
        mixed, injection = _textgr_cann_mix(combined, down, up, gate, gamma, eps, hc_count)
    # This custom op has no aliasing outputs. The caller retains the original
    # residual when there is no previous block to inject.
    return (
        residual.new_empty((0,)) if block_output is None else combined,
        mixed,
        residual.new_empty((0,)) if injection is None else injection,
    )


def _textgr_compiled_mix_fake(
    residual: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor | None,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
    block_output: torch.Tensor | None = None,
    prev_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        residual.new_empty((0,) if block_output is None else residual.shape),
        residual.new_empty((residual.shape[0], residual.shape[1] // hc_count)),
        residual.new_empty((0,) if gate is None else (residual.shape[0], hc_count)),
    )


direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_compiled_mix",
    op_func=_textgr_compiled_mix,
    fake_impl=_textgr_compiled_mix_fake,
    dispatch_key="PrivateUse1",
)


class AscendTextGatedResidual(GatedResidual):
    """Use CANN by default and dispatch eligible compiled A3 batches at runtime."""

    _textgr_gamma: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        self._textgr_nz_down = self._textgr_nz_up = None
        if self.use_combine and self.pad_size and vllm_version_is("0.34.0"):
            _adapt_hc_output_padding(self.input_mix_weight_down_block_inject, self.pad_size)
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True

    def prepare_textgr_weights(self) -> None:
        """Refresh the derived FP32 norm affine after checkpoint loading or reload."""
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

    def _merged_textgr_down(self) -> torch.Tensor:
        if self.use_combine:
            return self.input_mix_weight_down_block_inject.weight.detach()
        return self.input_mix_weight_down.weight.detach()

    def prepare_textgr_nz_weights(self) -> bool:
        """Pack the A3 BF16 projections and reuse the storage across weight updates."""
        if not self._textgr_enabled or self._textgr_gamma is None:
            return False
        if (self.hidden_size, self.hc_count, self.config.hc_lowrank) != _A3_TEXTGR_SHAPE:
            return False
        down, up = self._merged_textgr_down(), self.input_mix_weight_up.weight.detach()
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
            nz_down = torch_npu.npu_format_cast(down.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            nz_up = torch_npu.npu_format_cast(up.contiguous(), ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            if self._textgr_nz_down is not None:
                raise
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            return False
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            if self._textgr_nz_down is not None:
                raise RuntimeError("TextGR NZ weight reload returned an unexpected layout")
            return False
        # The compiled backbone and ACLGraph retain these device addresses
        # across RL weight updates. Refresh compatible packed tensors in place.
        refill_derived(self, "_textgr_nz_down", nz_down)
        refill_derived(self, "_textgr_nz_up", nz_up)
        return True

    def _can_dispatch_compiled_textgr(self, hidden_states: torch.Tensor) -> bool:
        return (
            torch.compiler.is_compiling()
            and self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
        )

    def _textgr_cann_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        down = self._merged_textgr_down()
        up = self.input_mix_weight_up.weight.detach()
        if not self.use_combine:
            return down, up, None
        lowrank = self.config.hc_lowrank
        return down[:lowrank], up, down[lowrank : lowrank + self.hc_count]

    def _dispatch_compiled_textgr(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor | None = None,
        prev_injection: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        down, up, gate = self._textgr_cann_weights()
        combined, mixed, injection = torch.ops.vllm.qwen4_exp_ascend_textgr_compiled_mix(
            hidden_states,
            down,
            up,
            gate,
            self._textgr_nz_down,
            self._textgr_nz_up,
            self._textgr_gamma,
            self.config.rms_norm_eps,
            self.hc_count,
            block_output,
            prev_injection,
        )
        return hidden_states if block_output is None else combined, mixed, injection if self.use_combine else None

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if self._can_dispatch_compiled_textgr(hidden_states):
            return self._dispatch_compiled_textgr(hidden_states)
        down, up, gate = self._textgr_cann_weights()
        mixed, injection = _textgr_cann_mix(
            hidden_states, down, up, gate, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count
        )
        return hidden_states, mixed, injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        if self._can_dispatch_compiled_textgr(hidden_states):
            return self._dispatch_compiled_textgr(hidden_states, prev_block_output, prev_injection)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            module.prepare_textgr_nz_weights()

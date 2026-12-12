# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""AscendC TextGatedResidual integration for Qwen4Exp HyperConnections.

Requires the matching CANN TextGatedResidual package and Torch extension. Keep
checkpoint names/layouts inherited from upstream; only replace HC execution.
Injection tensors in this class are final weights, unlike upstream logits.
"""

from functools import wraps

import torch
from vllm.logger import logger
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final
from vllm_ascend.ops.triton.qwen4_exp.hc_a5_decomposed import (
    a5_decomposed_hc_combine_and_mix,
    a5_decomposed_hc_mix,
    can_use_a5_decomposed_textgr,
    supports_a5_decomposed_textgr,
)
from vllm_ascend.utils import vllm_version_is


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


class AscendTextGatedResidual(GatedResidual):
    """Preserve upstream weight loading, execute read/mix/inject via ACLNN."""

    _textgr_gamma: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        self._cann_textgr_available = False
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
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
        # extension is absent, while still allowing the pure-Triton decomposed
        # path to initialize its derived FP32 norm affine independently.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
            self._cann_textgr_available = True
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._cann_textgr_available = False
            if not (HAS_TRITON and supports_a5_decomposed_textgr()):
                self._textgr_enabled = False
                logger.warning_once(
                    "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                    exc,
                )
                return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)

    def _can_use_a5_decomposed(self, hidden_states: torch.Tensor) -> bool:
        return bool(
            HAS_TRITON
            and self._textgr_gamma is not None
            and can_use_a5_decomposed_textgr(
                hidden_states,
                self.hc_count,
                self.hidden_size,
                self.config.hc_lowrank,
            )
        )

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        if self._can_use_a5_decomposed(hidden_states):
            return a5_decomposed_hc_mix(
                hidden_states,
                down.weight.detach(),
                self.input_mix_weight_up.weight.detach(),
                self._textgr_gamma,
                self.config.hc_lowrank,
                self.hc_count,
                self.config.rms_norm_eps,
                self.use_combine,
            )
        if not getattr(self, "_cann_textgr_available", True):
            return super().mix(hidden_states)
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
        if self._can_use_a5_decomposed(hidden_states):
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            return a5_decomposed_hc_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                down.weight.detach(),
                self.input_mix_weight_up.weight.detach(),
                self._textgr_gamma,
                self.config.hc_lowrank,
                self.hc_count,
                self.config.rms_norm_eps,
                self.use_combine,
            )
        if not getattr(self, "_cann_textgr_available", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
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

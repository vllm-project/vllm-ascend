# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""AscendC TextGatedResidual integration for Qwen4Exp HyperConnections.

Requires the matching CANN TextGatedResidual package and Torch extension. Keep
checkpoint names/layouts inherited from upstream; only replace HC execution.
Injection tensors in this class are final weights, unlike upstream logits.
"""

from dataclasses import replace
from functools import wraps

import torch
from vllm.logger import logger
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.qwen4_exp.capabilities import use_qwen4_compatibility_backend
from vllm_ascend.ops.triton.qwen4_exp.hc import _fallback_hc_combine_final, combine_final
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

    def __init__(self, config, *args, **kwargs):
        if use_qwen4_compatibility_backend() and config.params_dtype == torch.bfloat16:
            config = replace(config, params_dtype=torch.float16)
        super().__init__(config, *args, **kwargs)
        self._textgr_enabled = (
            not use_qwen4_compatibility_backend() or get_ascend_config().enable_native_sparse_attention
        ) and bool(getattr(self.config, "hc_per_branch_norm", True))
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
        # extension is absent.  The operator is registered by the import below.
        try:
            if use_qwen4_compatibility_backend():
                import cann_ops_transformer_qwen4_transformer  # noqa: F401
            else:
                from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                    text_gated_residual_op_builder,  # noqa: F401
                )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            if use_qwen4_compatibility_backend():
                raise
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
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
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        if use_qwen4_compatibility_backend():
            op = getattr(torch.ops._C_ascend, "qwen4_hc_combine_310", None)
            if (
                op is not None
                and injection is not None
                and self.hc_count == 4
                and hidden_states.ndim == 2
                and 0 < hidden_states.shape[0] <= 128
                and hidden_states.shape[1] == 8192
                and block_output.shape == (hidden_states.shape[0], 2048)
                and injection.shape == (hidden_states.shape[0], 4)
                and hidden_states.device.type == "npu"
                and all(
                    t.dtype == torch.float16 and t.is_contiguous() and t.device == hidden_states.device
                    for t in (hidden_states, block_output, injection)
                )
                and torch.npu.is_current_stream_capturing()
            ):
                return op(hidden_states, block_output, injection)
            return _fallback_hc_combine_final(hidden_states, block_output, injection, self.hc_count)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()

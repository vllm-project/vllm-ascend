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
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final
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


_HC_PROJECTION_ATTRS = frozenset(
    {
        "input_mix_weight_down_block_inject",
        "input_mix_weight_down",
        "input_mix_weight_up",
    }
)


class _TextGRChainState:
    """Keep all AscendTextGatedResidual stages in one model on a single injection ABI.

    TextGatedResidual emits post-sigmoid final weights consumed by ``combine_final``,
    whereas ``super()`` emits raw logits consumed by ``hc_combine`` / ``hc_combine_norm``.
    If any HC projection in the model is wrapped by LoRA, every stage in the chain
    must disable TextGatedResidual together to avoid double- or missing-sigmoid drift.
    """

    def __init__(self, modules: tuple["AscendTextGatedResidual", ...]) -> None:
        self.modules = modules

    def sync(self) -> None:
        enabled = all(module._is_local_textgr_eligible() for module in self.modules)
        for module in self.modules:
            module._textgr_enabled = enabled


class AscendTextGatedResidual(GatedResidual):
    """Preserve upstream weight loading, execute read/mix/inject via ACLNN."""

    _textgr_gamma: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_local_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        self._textgr_enabled = self._textgr_local_enabled
        self._textgr_chain_state = _TextGRChainState((self,))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        if self.use_combine and self.pad_size and vllm_version_is("0.34.0"):
            _adapt_hc_output_padding(self.input_mix_weight_down_block_inject, self.pad_size)
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_local_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        self._textgr_chain_state.sync()

    def _has_unwrapped_projections(self) -> bool:
        down = getattr(
            self,
            "input_mix_weight_down_block_inject" if self.use_combine else "input_mix_weight_down",
            None,
        )
        up = getattr(self, "input_mix_weight_up", None)
        return not isinstance(down, BaseLayerWithLoRA) and not isinstance(up, BaseLayerWithLoRA)

    def _is_local_textgr_eligible(self) -> bool:
        return getattr(self, "_textgr_local_enabled", True) and self._has_unwrapped_projections()

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        if name in _HC_PROJECTION_ATTRS:
            chain = self.__dict__.get("_textgr_chain_state")
            if chain is not None:
                chain.sync()

    def prepare_textgr_weights(self) -> None:
        """Refresh the derived FP32 norm affine after checkpoint loading or reload."""
        if not getattr(self, "_textgr_local_enabled", True):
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
            self._textgr_local_enabled = False
            self._textgr_chain_state.sync()
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        self._textgr_chain_state.sync()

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
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def bind_model_textgr_chain(model: torch.nn.Module) -> None:
    """Link every AscendTextGatedResidual in ``model`` to a shared ABI state."""
    modules = tuple(module for module in model.modules() if isinstance(module, AscendTextGatedResidual))
    if not modules:
        return
    chain = _TextGRChainState(modules)
    for module in modules:
        module._textgr_chain_state = chain
    chain.sync()


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    bind_model_textgr_chain(model)
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""AscendC TextGatedResidual integration for Qwen4Exp HyperConnections.

Requires the matching CANN TextGatedResidual package and Torch extension. Keep
checkpoint names/layouts inherited from upstream; only replace HC execution.
Injection tensors in this class are final weights, unlike upstream logits.
"""

import contextlib
from functools import wraps

import torch
import torch.nn.functional as F
from vllm.logger import logger
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    combine_final,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, vllm_version_is

_HC_DECOMPOSED_EAGER_MIN_ROWS = 256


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
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_down_key: tuple[int, tuple[int, ...], int] | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        self._textgr_nz_down = None
        self._textgr_nz_down_key = None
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
        self._textgr_nz_down = None
        self._textgr_nz_down_key = None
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

    def _get_aligned_nz_down_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Lazily pad N to a multiple of 16 and cast BF16 down weight to FRACTAL_NZ."""
        if weight.device.type != "npu" or weight.dtype != torch.bfloat16 or weight.ndim != 2:
            return weight.detach()
        key = (weight.data_ptr(), tuple(weight.shape), weight._version)
        cached = getattr(self, "_textgr_nz_down", None)
        if cached is not None and getattr(self, "_textgr_nz_down_key", None) == key:
            return cached
        import torch_npu

        w = weight.detach()
        pad_n = (16 - (w.shape[0] % 16)) % 16
        if pad_n:
            w = F.pad(w, (0, 0, 0, pad_n))
        w = w.contiguous()
        if w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
            with contextlib.suppress(RuntimeError):
                w = torch_npu.npu_format_cast(w, ACL_FORMAT_FRACTAL_NZ)
        self._textgr_nz_down_key = key
        self._textgr_nz_down = w
        return w

    def _can_use_eager_decomposed_textgr(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None = None,
        prev_injection: torch.Tensor | None = None,
    ) -> bool:
        if (
            torch.compiler.is_compiling()
            or self._textgr_gamma is None
            or hidden_states.device.type != "npu"
            or hidden_states.device != self._textgr_gamma.device
            or torch.npu.is_current_stream_capturing()
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or hidden_states.shape[0] <= _HC_DECOMPOSED_EAGER_MIN_ROWS
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.stride(-1) != 1
            or self.hc_count <= 0
            or self.hc_count > 8
            or self.hyper_hidden_size % self.hc_count != 0
        ):
            return False
        group_dim = self.hyper_hidden_size // self.hc_count
        if group_dim > 4096:
            return False
        if prev_block_output is not None and (
            not hidden_states.is_contiguous()
            or prev_block_output.device != hidden_states.device
            or prev_block_output.dtype != hidden_states.dtype
            or prev_block_output.shape != (hidden_states.shape[0], group_dim)
            or not prev_block_output.is_contiguous()
        ):
            return False
        return prev_injection is None or (
            prev_injection.device == hidden_states.device
            and prev_injection.shape == (hidden_states.shape[0], self.hc_count)
            and prev_injection.is_contiguous()
        )

    def _mix_eager_decomposed(
        self,
        residual: torch.Tensor,
        normalized: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        w_down = self._get_aligned_nz_down_weight(down.weight)
        down_output = F.linear(normalized, w_down)
        if self.use_combine:
            activated, injection = _hc_down_silu_inject(down_output, self.config.hc_lowrank, self.hc_count)
        else:
            activated = _hc_silu(down_output[:, : self.config.hc_lowrank], self.hc_count)
            injection = None
        gate = F.linear(activated, self.input_mix_weight_up.weight.detach())
        mixed = _hc_gate_mix(normalized, gate, self.hc_count)
        return residual, mixed, injection

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if self._can_use_eager_decomposed_textgr(hidden_states):
            normalized = _grouped_gemma_rmsnorm(
                hidden_states,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            return self._mix_eager_decomposed(hidden_states, normalized)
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
        if self._can_use_eager_decomposed_textgr(hidden_states, prev_block_output, prev_injection):
            combined, normalized = _hc_combine_final_norm(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            return self._mix_eager_decomposed(combined, normalized)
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

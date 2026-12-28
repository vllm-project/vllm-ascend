# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The CANN and
Triton paths exchange final injection weights. If TextGatedResidual is
unavailable, delegate the whole operation to upstream, which uses logits.
"""

import weakref
from collections import OrderedDict
from functools import lru_cache, wraps
from typing import Any, cast

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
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


_HC_PROJECTION_ATTRS = frozenset(
    {
        "input_mix_weight_down_block_inject",
        "input_mix_weight_down",
        "input_mix_weight_up",
    }
)
_PLE_SP_PROJECTION_ATTRS = frozenset({"kv_proj"})
_SHARED_EXPERT_SP_ATTRS = frozenset({"gate_up_proj", "down_proj", "expert_gate"})


def _slice_sp_lora_rows(values: torch.Tensor, start: int, chunk: int, *, mask: bool = False) -> torch.Tensor:
    """Slice global token LoRA metadata for an SP shard and pad a short final shard."""
    available = int(values.size(0)) - start
    if available >= chunk:
        return torch.narrow(values, 0, start, chunk)
    tail_shape = values.shape[1:]
    if available <= 0:
        return values.new_zeros((chunk, *tail_shape)) if mask else values.new_full((chunk, *tail_shape), -1)
    rows = torch.narrow(values, 0, start, available)
    pad = (
        values.new_zeros((chunk - available, *tail_shape))
        if mask
        else values.new_full((chunk - available, *tail_shape), -1)
    )
    return torch.cat((rows, pad), dim=0)


def _is_replicated_linear(module: torch.nn.Module | None) -> bool:
    if module is None:
        return False
    base = getattr(module, "base_layer", module)
    return getattr(base, "tp_size", 1) == 1


def _shared_expert_runs_on_tp_shard(
    mlp: torch.nn.Module,
    shared_expert: torch.nn.Module | None,
    experts: torch.nn.Module | None,
    *,
    is_sequence_parallel: bool,
) -> bool:
    """Return True when shared-expert projections execute on TP-sharded token slices."""
    if shared_expert is None or getattr(mlp, "replicate_shared_expert", False):
        return is_sequence_parallel
    ascend_shared = getattr(experts, "ascend_shared_experts", None)
    if ascend_shared is not None:
        if getattr(ascend_shared, "finegrained_tp_group", None) is not None:
            return False
        # Both SEQUENCE_PARALLEL_SEDP (SP + replicated weights) and
        # SHARED_EXPERT_DATA_PARALLEL_ONLY (non-SP + replicated weights) execute
        # shared-expert linears on the local TP token slice [tp_rank * chunk, ...).
        return bool(getattr(ascend_shared, "weights_replicated", False))
    return is_sequence_parallel and _is_replicated_linear(shared_expert._modules.get("gate_up_proj"))


class _TPShardedPunicaWrapper(PunicaWrapperNPU):
    """Punica view that aligns token LoRA metadata to the local TP shard."""

    def __init__(self, base: PunicaWrapperNPU) -> None:
        self._base = base
        self._active_single_lora_mask: torch.Tensor | None = None
        self._wrapper_id = next(_LORA_WRAPPER_IDS)
        _LORA_WRAPPERS[self._wrapper_id] = self

    @property
    def _use_triton_lora(self) -> bool:
        return bool(getattr(self._base, "_use_triton_lora", False))

    @_use_triton_lora.setter
    def _use_triton_lora(self, value: bool) -> None:
        self._base._use_triton_lora = value

    @property
    def _single_lora_slot(self) -> bool:
        return get_tensor_model_parallel_world_size() <= 1 and self._base._single_lora_slot

    @_single_lora_slot.setter
    def _single_lora_slot(self, value: bool) -> None:
        self._base._single_lora_slot = value

    @property
    def _single_lora_mask(self) -> torch.Tensor | None:
        if self._active_single_lora_mask is not None:
            return self._active_single_lora_mask
        return self._base._single_lora_mask

    @_single_lora_mask.setter
    def _single_lora_mask(self, value: torch.Tensor | None) -> None:
        self._base._single_lora_mask = value

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _use_sgmv(self) -> bool:
        # Global prefill_metadata spans all T tokens, not this rank's shard.
        return get_tensor_model_parallel_world_size() <= 1 and self._base._use_sgmv()

    def _valid_token_count(self, total: int) -> int:
        indices_len = getattr(self._base, "indices_len", None)
        valid = int(indices_len[0]) if indices_len and indices_len[0] is not None else total
        return min(valid, total)

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        if get_tensor_model_parallel_world_size() <= 1:
            return self._base._get_token_lora_indices(x)
        indices = self._base._token_lora_indices
        chunk = x.size(0)
        if chunk == 0:
            return indices[:0]
        start = get_tensor_model_parallel_rank() * chunk
        valid = self._valid_token_count(int(indices.size(0)))
        if start + chunk <= valid:
            return torch.narrow(indices, 0, start, chunk)
        return _slice_sp_lora_rows(indices[:valid], start, chunk)

    def _slice_single_lora_mask(self, chunk: int) -> torch.Tensor:
        full_mask = self._base._single_lora_mask
        assert full_mask is not None
        if chunk == 0 or get_tensor_model_parallel_world_size() <= 1:
            return full_mask[:chunk]
        start = get_tensor_model_parallel_rank() * chunk
        valid = self._valid_token_count(int(full_mask.size(0)))
        if start + chunk <= valid:
            return torch.narrow(full_mask, 0, start, chunk)
        return _slice_sp_lora_rows(full_mask[:valid], start, chunk, mask=True)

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
        args = (y, x, lora_a_stacked, lora_b_stacked, scale, output_slices, packed_lora_a, packed_lora_b, add_inputs)
        if self._base._single_lora_mask is None:
            super()._lora_linear_matmul(*args)
            return
        chunk = x.view(-1, x.shape[-1]).size(0)
        self._active_single_lora_mask = self._slice_single_lora_mask(chunk)
        try:
            super()._lora_linear_matmul(*args)
        finally:
            self._active_single_lora_mask = None


class _TextGRChainState:
    """Keep all AscendTextGatedResidual stages in one model on a single injection ABI.

    TextGatedResidual emits post-sigmoid final weights consumed by ``combine_final``,
    whereas ``super()`` emits raw logits consumed by ``hc_combine`` / ``hc_combine_norm``.
    If any HC projection in the model is wrapped by LoRA, every stage in the chain
    must disable TextGatedResidual together to avoid double- or missing-sigmoid drift.
    """

    def __init__(
        self,
        modules: tuple["AscendTextGatedResidual", ...],
        *,
        use_hc_sequence_parallel: bool = False,
    ) -> None:
        self.modules = modules
        self.use_hc_sequence_parallel = use_hc_sequence_parallel
        self._sharded_punica_wrappers: weakref.WeakKeyDictionary[PunicaWrapperNPU, _TPShardedPunicaWrapper] = (
            weakref.WeakKeyDictionary()
        )

    def get_sharded_punica_wrapper(self, punica_wrapper: Any, *, force_sp: bool = False) -> Any:
        if (
            (not force_sp and not self.use_hc_sequence_parallel)
            or isinstance(punica_wrapper, _TPShardedPunicaWrapper)
            or not isinstance(punica_wrapper, PunicaWrapperNPU)
        ):
            return punica_wrapper
        sharded = self._sharded_punica_wrappers.get(punica_wrapper)
        if sharded is None:
            sharded = _TPShardedPunicaWrapper(punica_wrapper)
            self._sharded_punica_wrappers[punica_wrapper] = sharded
        return sharded

    def bind_lora_projection(self, projection: Any, *, force_sp: bool = False) -> None:
        if (not force_sp and not self.use_hc_sequence_parallel) or not isinstance(projection, BaseLayerWithLoRA):
            return
        projection._hc_sp_chain = self
        projection._hc_sp_force = force_sp or getattr(projection, "_hc_sp_force", False)
        if not getattr(projection, "_hc_sp_mapping_bound", False):
            original_set_mapping = projection.set_mapping

            @wraps(original_set_mapping)
            def set_sharded_mapping(punica_wrapper: Any) -> None:
                chain = projection._hc_sp_chain
                force_sp = getattr(projection, "_hc_sp_force", False)
                original_set_mapping(chain.get_sharded_punica_wrapper(punica_wrapper, force_sp=force_sp))

            projection.set_mapping = set_sharded_mapping  # type: ignore[method-assign]
            projection._hc_sp_mapping_bound = True
        existing_wrapper = getattr(projection, "punica_wrapper", None)
        if existing_wrapper is not None and not isinstance(existing_wrapper, _TPShardedPunicaWrapper):
            projection.set_mapping(existing_wrapper)

    def sync(self, *, rebuild_weights: bool = True) -> None:
        enabled = all(module._is_local_textgr_eligible() for module in self.modules)
        for module in self.modules:
            module._textgr_enabled = enabled
            if not enabled:
                module._textgr_nz_down = None
                module._textgr_nz_up = None
            elif rebuild_weights and module._textgr_gamma is not None:
                if module._textgr_up is None:
                    module._populate_textgr_nd_weights()
                if module._textgr_nz_down is None or module._textgr_nz_up is None:
                    module.prepare_textgr_nz_weights()
            if self.use_hc_sequence_parallel:
                for attr in _HC_PROJECTION_ATTRS:
                    self.bind_lora_projection(getattr(module, attr, None))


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
        self._textgr_local_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        self._textgr_enabled = self._textgr_local_enabled
        self._textgr_chain_state = _TextGRChainState((self,))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_local_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        # Weight views and derived layouts must not be backed up as buffers
        # during level-2 sleep; prepare_textgr_weights refreshes them on reload.
        self._textgr_up = None
        self._textgr_nz_down = None
        self._textgr_nz_up = None
        self._textgr_chain_state.sync()

    def _has_unwrapped_projections(self) -> bool:
        down = getattr(
            self,
            "input_mix_weight_down_block_inject" if self.use_combine else "input_mix_weight_down",
            None,
        )
        up = getattr(self, "input_mix_weight_up", None)
        return not isinstance(down, BaseLayerWithLoRA) and not isinstance(up, BaseLayerWithLoRA)

    def _is_local_textgr_enabled(self) -> bool:
        return bool(getattr(self, "_textgr_local_enabled", getattr(self, "_textgr_enabled", True)))

    def _is_local_textgr_eligible(self) -> bool:
        return self._is_local_textgr_enabled() and self._has_unwrapped_projections()

    def __setattr__(self, name: str, value) -> None:
        chain = self.__dict__.get("_textgr_chain_state")
        if chain is None or name not in _HC_PROJECTION_ATTRS:
            super().__setattr__(name, value)
            return
        was_eligible = self._is_local_textgr_eligible()
        super().__setattr__(name, value)
        if isinstance(value, BaseLayerWithLoRA):
            chain.bind_lora_projection(value)
        if self._is_local_textgr_eligible() != was_eligible:
            chain.sync()

    def _populate_textgr_nd_weights(self) -> None:
        # Keep the up view for NZ preparation. The CANN and prefill paths
        # read live parameters so they never retain stale down/gate slices.
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()

    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        if not self._is_local_textgr_enabled():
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
            self._textgr_enabled = False
            if (chain := getattr(self, "_textgr_chain_state", None)) is not None:
                chain.sync(rebuild_weights=False)
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        if self._has_unwrapped_projections():
            self._populate_textgr_nd_weights()
        else:
            self._textgr_up = None
        if (chain := getattr(self, "_textgr_chain_state", None)) is not None:
            chain.sync(rebuild_weights=False)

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
            outputs = try_hc_combine_mix(
                *inputs,
                self._textgr_gamma,
                self._merged_textgr_down(),
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                use_combine=self.use_combine,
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


class _SPModuleHookDict(OrderedDict[str, torch.nn.Module | None]):
    """Intercept LoRA submodule replacement on SP-sharded upstream modules."""

    def __init__(
        self,
        existing: dict[str, torch.nn.Module | None],
        *,
        chain: _TextGRChainState,
        watched_attrs: frozenset[str],
        require_disable_tp: bool = False,
    ) -> None:
        self._chain = chain
        self._watched_attrs = set(watched_attrs)
        self._require_disable_tp = require_disable_tp
        super().__init__(existing)

    def _maybe_bind(self, key: str, value: torch.nn.Module | None) -> None:
        if key not in self._watched_attrs or not isinstance(value, BaseLayerWithLoRA):
            return
        if self._require_disable_tp and not _is_replicated_linear(value):
            return
        self._chain.bind_lora_projection(value, force_sp=True)

    def __setitem__(self, key: str, value: torch.nn.Module | None) -> None:
        super().__setitem__(key, value)
        if key == "gate" and isinstance(value, torch.nn.Module):
            value._ascend_sp_lora_mapped = True  # type: ignore[attr-defined]
        self._maybe_bind(key, value)


def _install_sp_lora_hook(
    parent: torch.nn.Module,
    chain: _TextGRChainState,
    watched_attrs: frozenset[str],
    *,
    require_disable_tp: bool = False,
) -> None:
    modules = parent._modules
    if isinstance(modules, _SPModuleHookDict):
        modules._chain = chain
        modules._watched_attrs.update(watched_attrs)
        modules._require_disable_tp = modules._require_disable_tp and require_disable_tp
        hook = modules
    else:
        hook = _SPModuleHookDict(
            modules,
            chain=chain,
            watched_attrs=watched_attrs,
            require_disable_tp=require_disable_tp,
        )
        parent._modules = hook
    for attr in watched_attrs:
        child = hook.get(attr)
        if attr == "gate" and isinstance(child, torch.nn.Module):
            child._ascend_sp_lora_mapped = True  # type: ignore[attr-defined]
        hook._maybe_bind(attr, child)


def _bind_model_sp_lora_projections(model: torch.nn.Module, chain: _TextGRChainState) -> None:
    """Bind TP-sharded Punica views to TP-token-sharded PLE and MoE LoRA linears."""
    handled_experts: set[int] = set()
    for module in model.modules():
        if getattr(module, "use_sequence_parallel", False) and "kv_proj" in module._modules:
            _install_sp_lora_hook(module, chain, _PLE_SP_PROJECTION_ATTRS)
        if id(module) in handled_experts:
            continue
        if "gate" in module._modules and ("experts" in module._modules or "shared_expert" in module._modules):
            is_sp = bool(getattr(module, "is_sequence_parallel", False))
            experts = module._modules.get("experts")
            shared_expert = module._modules.get("shared_expert")
            sharded_shared_expert = _shared_expert_runs_on_tp_shard(
                module, shared_expert, experts, is_sequence_parallel=is_sp
            )
            if not is_sp and not sharded_shared_expert:
                continue
            gate_attrs = frozenset(
                attr for attr, enabled in (("gate", is_sp), ("shared_expert_gate", sharded_shared_expert)) if enabled
            )
            _install_sp_lora_hook(module, chain, gate_attrs)
            if isinstance(experts, torch.nn.Module):
                handled_experts.add(id(experts))
                _install_sp_lora_hook(experts, chain, gate_attrs)
            if sharded_shared_expert and isinstance(shared_expert, torch.nn.Module):
                _install_sp_lora_hook(
                    shared_expert,
                    chain,
                    _SHARED_EXPERT_SP_ATTRS,
                    require_disable_tp=True,
                )


def bind_model_textgr_chain(
    model: torch.nn.Module,
    *,
    use_hc_sequence_parallel: bool | None = None,
) -> None:
    """Link every AscendTextGatedResidual and SP-sharded LoRA linear in ``model``."""
    modules = tuple(module for module in model.modules() if isinstance(module, AscendTextGatedResidual))
    if use_hc_sequence_parallel is None:
        resolved_hc_sp = bool(getattr(model, "use_hc_sequence_parallel", False)) or any(
            chain.use_hc_sequence_parallel
            for module in modules
            if (chain := getattr(module, "_textgr_chain_state", None)) is not None
        )
    else:
        resolved_hc_sp = bool(use_hc_sequence_parallel)
    chain = _TextGRChainState(modules, use_hc_sequence_parallel=resolved_hc_sp)
    for module in modules:
        module._textgr_chain_state = chain
    if modules:
        chain.sync()
    _bind_model_sp_lora_projections(model, chain)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    if any(
        isinstance(m, BaseLayerWithLoRA)
        or isinstance(m._modules, _SPModuleHookDict)
        or (
            isinstance(m, AscendTextGatedResidual)
            and (chain := getattr(m, "_textgr_chain_state", None)) is not None
            and len(chain.modules) > 1
        )
        for m in model.modules()
    ):
        bind_model_textgr_chain(model)

    hc_modules = [m for m in model.modules() if isinstance(m, AscendTextGatedResidual)]
    for module in hc_modules:
        module.prepare_textgr_weights()

    nz_bytes = 0
    nz_modules = 0
    for module in hc_modules:
        if module.prepare_textgr_nz_weights():
            nz_down, nz_up = module._textgr_nz_down, module._textgr_nz_up
            if nz_down is None or nz_up is None:
                raise RuntimeError("TextGR NZ preparation succeeded without both weights")
            nz_modules += 1
            nz_bytes += sum(weight.untyped_storage().nbytes() for weight in (nz_down, nz_up))
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)

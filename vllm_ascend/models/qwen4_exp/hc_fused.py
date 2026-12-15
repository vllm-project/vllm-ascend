# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The matching CANN
package provides the stock path. The A3 candidate uses private prepacked NZ
weights, and both Ascend paths produce final injection weights.
"""

import weakref
from collections import OrderedDict
from functools import lru_cache, wraps
from typing import Any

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
_HC_DECOMPOSED_MAX_ROWS = 256
# Two-stream segmented normalization amortizes its setup at medium row counts.
# Retain the conservative cross-device dispatch point; A3-only calibration is
# not sufficient to lower this threshold for every supported device.
_HC_SEGMENTED_NORM_MIN_ROWS = 80


@lru_cache(maxsize=1)
def _textgr_decomposed_nz_supported() -> bool:
    return get_ascend_device_type() in {AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5}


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
_MOE_SP_ROUTER_ATTRS = frozenset({"gate"})
_MOE_SP_GATE_ATTRS = frozenset({"gate", "shared_expert_gate"})
_SHARED_EXPERT_SP_ATTRS = frozenset({"gate_up_proj", "down_proj", "expert_gate"})


def _is_replicated_linear(module: torch.nn.Module | None) -> bool:
    if module is None:
        return False
    base = getattr(module, "base_layer", module)
    return getattr(base, "tp_size", 1) == 1


def _shared_expert_runs_on_sp_shard(
    mlp: torch.nn.Module,
    shared_expert: torch.nn.Module | None,
    experts: torch.nn.Module | None,
) -> bool:
    """Return True only when shared-expert projections execute on local SP shards."""
    if shared_expert is None or getattr(mlp, "replicate_shared_expert", False):
        return True
    ascend_shared = getattr(experts, "ascend_shared_experts", None)
    if ascend_shared is not None:
        return bool(getattr(ascend_shared, "weights_replicated", False))
    return _is_replicated_linear(shared_expert._modules.get("gate_up_proj"))


def _clear_punica_padding_tail(base: PunicaWrapperNPU) -> None:
    """Zero/invalidate trailing padding slots outside ACLGraph capture/replay.

    Upstream ``PunicaWrapperBase.update_metadata`` only updates the active prefix
    ``[:valid_tokens]``. Under FULL ACLGraph replay, a graph captured at 8 tokens
    and replayed with 5 valid tokens padded to 8 will not re-execute Python slice
    branches; clearing ``[valid_tokens:]`` on every ``update_metadata`` call
    guarantees captured ``torch.narrow`` views never read stale adapters.
    """
    indices_len = getattr(base, "indices_len", None)
    valid_tokens = int(indices_len[0]) if indices_len and indices_len[0] is not None else None
    if valid_tokens is None:
        return
    full_indices = getattr(base, "_token_lora_indices", None)
    if isinstance(full_indices, torch.Tensor) and valid_tokens < full_indices.size(0):
        full_indices[valid_tokens:].fill_(-1)
    full_mask = getattr(base, "_single_lora_mask", None)
    if isinstance(full_mask, torch.Tensor) and valid_tokens < full_mask.size(0):
        full_mask[valid_tokens:].zero_()


def _bind_punica_tail_clear(base: PunicaWrapperNPU) -> None:
    """Ensure ``base.update_metadata`` clears padding tails on every step."""
    _clear_punica_padding_tail(base)
    if getattr(base, "_hc_sp_tail_clear_bound", False):
        return
    original_update_metadata = getattr(base, "update_metadata", None)
    if not callable(original_update_metadata):
        return

    @wraps(original_update_metadata)
    def update_metadata_with_tail_clear(*args, **kwargs):
        result = original_update_metadata(*args, **kwargs)
        _clear_punica_padding_tail(base)
        return result

    base.update_metadata = update_metadata_with_tail_clear  # type: ignore[method-assign]
    base._hc_sp_tail_clear_bound = True  # type: ignore[attr-defined]


class _TPShardedPunicaWrapper(PunicaWrapperNPU):
    """Punica view that aligns token LoRA metadata to the local TP shard.

    Under HC or MoE sequence parallelism, each TP rank executes replicated
    ``GatedResidual``, PLE ``kv_proj``, and MoE router/shared-expert projections
    on ``chunk = cdiv(T, tp_size)`` sharded tokens (global rows
    ``[tp_rank * chunk, (tp_rank + 1) * chunk)``, with rows ``>= T`` padded by
    ``sp_shard``). Slicing the base wrapper's persistent token indices / single-LoRA
    mask at ``tp_rank * chunk`` via static ``torch.narrow`` while clearing padding
    tails in ``update_metadata`` outside ACLGraph prevents cross-tenant and
    dynamic-replay LoRA corruption across both prefill and decode.
    """

    def __init__(self, base: PunicaWrapperNPU) -> None:
        self._base = base
        uses_ascend_ops = getattr(base, "_uses_ascend_lora_ops", None)
        if uses_ascend_ops is not None:
            self.__dict__["_uses_ascend_lora_ops"] = uses_ascend_ops
        self._active_single_lora_mask: torch.Tensor | None = None
        _bind_punica_tail_clear(base)
        self._wrapper_id = next(_LORA_WRAPPER_IDS)
        _LORA_WRAPPERS[self._wrapper_id] = self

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

    @staticmethod
    def _slice_sp_rows(values: torch.Tensor, chunk: int, *, mask: bool) -> torch.Tensor:
        """Keep a persistent view on complete shards and pad only a short final shard."""
        start = get_tensor_model_parallel_rank() * chunk
        available = int(values.size(0)) - start
        if available >= chunk:
            return torch.narrow(values, 0, start, chunk)
        if available <= 0:
            return values.new_zeros((chunk, 1)) if mask else values.new_full((chunk,), -1)
        rows = torch.narrow(values, 0, start, available)
        padding = (0, 0, 0, chunk - available) if mask else (0, chunk - available)
        return F.pad(rows, padding, value=0 if mask else -1)

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        if get_tensor_model_parallel_world_size() <= 1:
            return self._base._get_token_lora_indices(x)
        indices = self._base._token_lora_indices
        chunk = x.size(0)
        return indices[:0] if chunk == 0 else self._slice_sp_rows(indices, chunk, mask=False)

    def _slice_single_lora_mask(self, chunk: int) -> torch.Tensor:
        full_mask = self._base._single_lora_mask
        assert full_mask is not None
        if chunk == 0 or get_tensor_model_parallel_world_size() <= 1:
            return full_mask[:chunk]
        return self._slice_sp_rows(full_mask, chunk, mask=True)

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
        chunk = x.view(-1, x.shape[-1]).size(0)
        self._active_single_lora_mask = self._slice_single_lora_mask(chunk)
        try:
            super()._lora_linear_matmul(
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                scale,
                output_slices,
                packed_lora_a,
                packed_lora_b,
                add_inputs,
            )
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
                if module._textgr_up is None or module._textgr_down is None:
                    module._populate_textgr_nd_weights()
                if module._textgr_nz_down is None or module._textgr_nz_up is None:
                    module.prepare_textgr_nz_weights()
            if self.use_hc_sequence_parallel:
                for attr in _HC_PROJECTION_ATTRS:
                    self.bind_lora_projection(getattr(module, attr, None))


class AscendTextGatedResidual(GatedResidual):
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _HC_PROJECTION_ATTRS = frozenset(
        {
            "input_mix_weight_down_block_inject",
            "input_mix_weight_down",
            "input_mix_weight_up",
        }
    )
    _textgr_gamma: torch.Tensor | None
    _textgr_down: torch.Tensor | None
    _textgr_up: torch.Tensor | None
    _textgr_gate: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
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
        self._textgr_down = None
        self._textgr_up = None
        self._textgr_gate = None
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

    def _is_local_textgr_eligible(self) -> bool:
        return getattr(self, "_textgr_local_enabled", True) and self._has_unwrapped_projections()

    def __setattr__(self, name: str, value) -> None:
        chain = self.__dict__.get("_textgr_chain_state")
        if chain is None or name not in self._HC_PROJECTION_ATTRS:
            super().__setattr__(name, value)
            return
        was_eligible = self._is_local_textgr_eligible()
        super().__setattr__(name, value)
        if isinstance(value, BaseLayerWithLoRA):
            chain.bind_lora_projection(value)
        if self._is_local_textgr_eligible() != was_eligible:
            chain.sync()

    def _populate_textgr_nd_weights(self) -> None:
        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight.detach()
            self._textgr_down = merged[: self.config.hc_lowrank].contiguous()
            self._textgr_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count].contiguous()
        else:
            self._textgr_down = self.input_mix_weight_down.weight.detach().contiguous()
            self._textgr_gate = None
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()

    def prepare_textgr_weights(self, *, _sync_chain: bool = True) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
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
            if _sync_chain:
                self._textgr_chain_state.sync()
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
            self._textgr_down = None
            self._textgr_gate = None
            self._textgr_up = None
        if _sync_chain:
            self._textgr_chain_state.sync()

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
        hook._maybe_bind(attr, hook.get(attr))


def _bind_model_sp_lora_projections(model: torch.nn.Module, chain: _TextGRChainState) -> None:
    """Bind TP-sharded Punica views to SP-sharded PLE and MoE LoRA linears."""
    handled_experts: set[int] = set()
    for module in model.modules():
        if getattr(module, "use_sequence_parallel", False) and "kv_proj" in module._modules:
            _install_sp_lora_hook(module, chain, _PLE_SP_PROJECTION_ATTRS)
        if id(module) in handled_experts:
            continue
        if getattr(module, "is_sequence_parallel", False) and "gate" in module._modules:
            experts = module._modules.get("experts")
            shared_expert = module._modules.get("shared_expert")
            sp_shared_expert = _shared_expert_runs_on_sp_shard(module, shared_expert, experts)
            gate_attrs = _MOE_SP_GATE_ATTRS if sp_shared_expert else _MOE_SP_ROUTER_ATTRS
            _install_sp_lora_hook(module, chain, gate_attrs)
            if isinstance(experts, torch.nn.Module):
                handled_experts.add(id(experts))
                _install_sp_lora_hook(experts, chain, gate_attrs)
            if sp_shared_expert and isinstance(shared_expert, torch.nn.Module):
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
            module._textgr_chain_state.use_hc_sequence_parallel for module in modules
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
    has_lora_or_chain = any(
        isinstance(m, BaseLayerWithLoRA)
        or isinstance(m._modules, _SPModuleHookDict)
        or (
            isinstance(m, AscendTextGatedResidual)
            and (chain := getattr(m, "_textgr_chain_state", None)) is not None
            and len(chain.modules) > 1
        )
        for m in model.modules()
    )
    if has_lora_or_chain:
        bind_model_textgr_chain(model)

    hc_modules = [m for m in model.modules() if isinstance(m, AscendTextGatedResidual)]
    chains = []
    seen_chains: set[int] = set()
    for module in hc_modules:
        chain = getattr(module, "_textgr_chain_state", None)
        if chain is not None:
            module.prepare_textgr_weights(_sync_chain=False)
            if id(chain) not in seen_chains:
                seen_chains.add(id(chain))
                chains.append(chain)
        else:
            module.prepare_textgr_weights()
    for chain in chains:
        chain.sync(rebuild_weights=False)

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

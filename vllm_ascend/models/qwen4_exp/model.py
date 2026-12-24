# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend wrappers for the upstream Qwen4Exp model implementation."""

from bisect import bisect_left
from collections.abc import Callable, Iterable
from itertools import islice
from typing import TYPE_CHECKING

import torch
from typing_extensions import Self
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.model_executor.models.utils import PPMissingLayer, spec_decode_needs_target_embed
from vllm.models.qwen4_exp.amd import hyperconnection as upstream_hc
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.models.qwen3_5_vl import (
    AscendQwen3_5VLProcessor,
    _AscendProcessorMixin,
    _AscendVLPreprocessMixin,
)
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from vllm_ascend.utils import vllm_version_is

from . import ple_embedding  # noqa: F401 - register the OOT host embedding before model construction
from .hc_fused import AscendTextGatedResidual, prepare_model_textgr_weights
from .ple import AscendPCPPLELayer, AscendPLELayer, patch_upstream_ple_short_conv
from .ple_embedding import ExternalPLEWeightsMixin, shared_ple_config
from .topk_buffer import share_target_topk_buffers

if TYPE_CHECKING:
    from torch import Tensor

# Keep the upstream model and weight loader authoritative. HyperConnection's
# CUDA glue functions are module globals, so replace them before importing the
# model classes that instantiate GatedResidual.
upstream_hc.grouped_gemma_rmsnorm = grouped_gemma_rmsnorm
upstream_hc.hc_combine = hc_combine
upstream_hc.hc_combine_norm = hc_combine_norm
upstream_hc.hc_gate_mix = hc_gate_mix
upstream_hc.hc_silu = hc_silu
upstream_hc.GatedResidual = AscendTextGatedResidual

# PLE's depthwise F.conv1d otherwise lowers to ACLop Conv2D when torch-npu
# internal formats are enabled. Scope the graph-safe option override to the
# upstream PLE custom op instead of changing it globally for the worker.
patch_upstream_ple_short_conv()

from vllm.models.qwen4_exp.amd import model as upstream_model  # noqa: E402
from vllm.models.qwen4_exp.amd import ple_layer as upstream_ple  # noqa: E402
from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer  # noqa: E402

from .qsa import AscendQwen4ExpQSAAttention  # noqa: E402

# vLLM owns Qwen4Exp PP, HC and SP control flow. Bind only the device-specific
# collectives and operators used by that upstream implementation.
upstream_model.sp_all_gather = sp_all_gather


_GDN_COMBINED_SCATTER_DEVICES = (AscendDeviceType.A2, AscendDeviceType.A3)


def _qwen4_exp_sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    """Skip the decoder TP scatter when GDN already reduced TP x PCP."""
    if get_ascend_device_type() in _GDN_COMBINED_SCATTER_DEVICES and get_pcp_group().world_size > 1:
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            return sp_reduce_scatter(x)
        local_rows = next(
            (
                value.pcp_local_idx.shape[0]
                for value in metadata.values()
                if getattr(value, "pcp_local_idx", None) is not None
            ),
            None,
        )
        if local_rows is not None and x.shape[0] * get_tp_group().world_size == local_rows:
            return x
    return sp_reduce_scatter(x)


upstream_model.sp_reduce_scatter = _qwen4_exp_sp_reduce_scatter
upstream_model.sp_shard = sp_shard
upstream_ple.sp_all_gather = sp_all_gather
upstream_ple.sp_reduce_scatter = sp_reduce_scatter
upstream_ple.sp_shard = sp_shard
upstream_model.Qwen4ExpQSAAttention = AscendQwen4ExpQSAAttention
upstream_model.GatedResidual = AscendTextGatedResidual


def _build_ascend_ple(config, vllm_config: VllmConfig, **kwargs) -> Qwen4ExpPLELayer:
    # Choose the backend before PLE allocates its host table and registers
    # the layer in the static forward context.
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        return AscendPCPPLELayer(config, vllm_config=vllm_config, **kwargs)
    if getattr(getattr(vllm_config, "cache_config", None), "use_replayssm", False):
        return AscendPLELayer(config, vllm_config=vllm_config, **kwargs)
    return Qwen4ExpPLELayer(config, vllm_config=vllm_config, **kwargs)


# The upstream decoder resolves this module global when it creates each PLE.
upstream_model.Qwen4ExpPLELayer = _build_ascend_ple


def filter_skipped_qsa_scales(
    layers: torch.nn.ModuleList, weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterable[tuple[str, torch.Tensor]]:
    # AutoWeightsLoader has applied the ModelSlim mapper before entering the
    # backbone. Its paths use local layer IDs even for MTP, whose runtime layer
    # IDs start after the target. The constructed owner knows the effective dtype.
    skipped = {
        f"layers.{index}.self_attn.attn.v_cache_scale"
        for index, layer in enumerate(layers)
        if getattr(getattr(layer, "self_attn", None), "skip_qsa_mxfp4_scale", False)
    }
    if not skipped:
        return weights
    return ((name, weight) for name, weight in weights if name not in skipped)


_UPSTREAM_QWEN4_EXP_MODEL = upstream_model.Qwen4ExpModel


def _uses_qwen4_block_input(vllm_config: VllmConfig) -> bool:
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return False
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel_config, "pipeline_parallel_size", 1) != 1:
        return False
    draft_model_config = getattr(spec, "draft_model_config", None)
    draft_hf_config = getattr(draft_model_config, "hf_config", None)
    aux_hidden_state = getattr(draft_hf_config, "aux_hidden_state", None)
    method = getattr(spec, "method", None)
    if method == "dspark":
        return aux_hidden_state in ("block_input", "hc_mix")
    if method != "dflash":
        return False
    architectures = (
        getattr(draft_model_config, "architectures", None) or getattr(draft_hf_config, "architectures", None) or ()
    )
    if "DFlash2DraftModel" not in architectures:
        return False
    # The platform config patch normalizes SGLang checkpoint defaults and
    # the legacy block_input alias to hc_mix before model construction.
    return aux_hidden_state in ("block_input", "hc_mix")


class AscendQwen4ExpModel(upstream_model.Qwen4ExpModel, EagleModelMixin):
    """Qwen4Exp backbone with Ascend graph and speculative decoding outputs."""

    _block_input_enabled = False
    _native_aux_enabled = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel = vllm_config.parallel_config
        use_pcp = parallel.prefill_context_parallel_size > 1
        head_parallel_group = None
        if use_pcp:
            from vllm_ascend.ops.head_parallel import create_head_parallel_group, get_head_parallel_size

            text_config = vllm_config.model_config.hf_text_config
            head_shards = get_head_parallel_size(parallel)
            if text_config.linear_num_key_heads % head_shards or text_config.linear_num_value_heads % head_shards:
                raise ValueError("Qwen4Exp GDN key and value heads must be divisible by TP * PCP")
            # Every PP stage uses the full layer list and creates groups before
            # constructing its own layers, including stages with no GDN.
            if (
                get_ascend_device_type() in _GDN_COMBINED_SCATTER_DEVICES
                and upstream_model.is_hc_sequence_parallel_enabled(vllm_config)
                and "linear_attention" in text_config.layer_types
            ):
                head_parallel_group = create_head_parallel_group()
        # PCP has separate cache and graph paths. Keep its scratch buffers private.
        self._share_qsa_topk_buffers = not use_pcp and not parallel.use_ubatching
        with share_target_topk_buffers(self._share_qsa_topk_buffers):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        spec = vllm_config.speculative_config
        draft_config = spec.draft_model_config.hf_config if spec and spec.draft_model_config else None
        # DSpine2 can already own every hc_mix tap on the last stage.
        # Preserve the validated upstream capability when enabling DFlash2.
        self.supports_aux_hidden_states_over_pp = getattr(self, "supports_aux_hidden_states_over_pp", False) or (
            spec is not None
            and spec.method == "dflash"
            and "DFlash2DraftModel" in (getattr(draft_config, "architectures", None) or ())
        )
        self._pp_dflash2_relay = self.supports_aux_hidden_states_over_pp and parallel.pipeline_parallel_size > 1
        if self._pp_dflash2_relay:
            if getattr(draft_config, "aux_hidden_state", None) in ("hc_mix", "block_input") and not hasattr(
                self, "_aux_hidden_state_source"
            ):
                raise ValueError("Qwen4Exp DFlash2 with hc_mix requires native vLLM hc_mix capture")
            if isinstance(self.embed_tokens, PPMissingLayer) and spec_decode_needs_target_embed(vllm_config):
                self.embed_tokens = VocabParallelEmbedding(
                    self.vocab_size, self.config.hidden_size, prefix=f"{prefix}.embed_tokens"
                )
        self._head_parallel_group = head_parallel_group
        model_layers = self.layers[self.start_layer : self.end_layer]
        # The host metadata builder can prepare the first block-table column
        # once per step.  Opt every Qwen4Exp GDN layer into that shared vector
        # instead of slicing/copying it again in every CausalConv1d call.
        for layer in model_layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.use_contiguous_conv_indices = True
                layer.linear_attn.use_packed_gdn = True
        self._block_input_enabled = _uses_qwen4_block_input(vllm_config)
        native_source = self._native_aux_hidden_state_source()
        self._native_aux_enabled = native_source in ("hc_mix", "hc_mean") and (
            not self._block_input_enabled or native_source == "hc_mix"
        )
        self._block_input_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._block_input_tensors: list[torch.Tensor] | None = None
        if use_pcp:
            from vllm_ascend.attention.gdn import shard_gdn_heads_over_pcp

            for layer in model_layers:
                if hasattr(layer, "linear_attn"):
                    shard_gdn_heads_over_pcp(layer.linear_attn, parallel, head_parallel_group=self._head_parallel_group)
        # With max_num_seqs=1 the PLE query-start buffer has a static length of
        # two. Marking that length dynamic makes TorchDynamo reject the static
        # specialization used by PLE during FULL_DECODE_ONLY graph capture.
        dynamic_arg_dims = getattr(self, "_dynamic_arg_dims", None)
        if dynamic_arg_dims is not None:
            self._dynamic_arg_dims = {
                name: dims for name, dims in dynamic_arg_dims.items() if name != "query_start_loc"
            }

    def _uses_hc_mix_aux(self) -> bool:
        return getattr(self, "_aux_hidden_state_source", "hc_mean") == "hc_mix"

    def _cache_aux_pp_layout(self) -> None:
        super()._cache_aux_pp_layout()
        if self._uses_hc_mix_aux() and model_parallel_is_initialized() and not get_pp_group().is_first_rank:
            # hc_mix uses the next layer's attention input at a stage boundary.
            self._aux_slot_base_cached = bisect_left(self.aux_hidden_state_layers, self.start_layer)

    def aux_hidden_state_slot_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if not self._uses_hc_mix_aux():
            return super().aux_hidden_state_slot_keys()
        base = self._aux_slot_base_cached
        end = base if get_pp_group().is_last_rank else bisect_left(self.aux_hidden_state_layers, self.end_layer)
        key = self.AUX_HIDDEN_STATE_KEY
        return tuple(f"{key}{i}" for i in range(base)), tuple(f"{key}{i}" for i in range(base, end))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(filter_skipped_qsa_scales(self.layers, weights))

    def _native_aux_hidden_state_source(self) -> str | None:
        """Return the upstream Qwen4Exp native aux tap source, or None on pre-#72364 pins."""
        if not hasattr(_UPSTREAM_QWEN4_EXP_MODEL, "_aux_hidden_state_source"):
            return None
        source = getattr(self, "_aux_hidden_state_source", None)
        return source if isinstance(source, str) else None

    def _unpack_native_aux_output(self, result: object) -> tuple[torch.Tensor, list[torch.Tensor]]:
        native_source = self._native_aux_hidden_state_source()
        if self._block_input_enabled and native_source != "hc_mix":
            raise RuntimeError(
                "Upstream Qwen4ExpModel.forward returned aux hidden states "
                f"for source {native_source!r}, expected 'hc_mix'"
            )
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError(
                "Expected upstream Qwen4ExpModel.forward to return "
                "(sample_hidden_states, aux_hidden_states) for native auxiliary capture"
            )
        sample, native_aux = result
        if len(native_aux) != len(self.aux_hidden_state_layers):
            raise RuntimeError(
                f"Expected {len(self.aux_hidden_state_layers)} Qwen4 aux hidden states, got {len(native_aux)}"
            )
        return sample, native_aux

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        use_local_block_input_hooks = self._block_input_enabled and not self._native_aux_enabled
        if use_local_block_input_hooks:
            for index in layers:
                if not 0 < index <= self.config.num_hidden_layers:
                    raise ValueError(f"Invalid Qwen4 block input index: {index}")
        super()._set_aux_hidden_state_layers(layers)
        for handle in self._block_input_handles:
            handle.remove()
        self._block_input_handles.clear()
        if not use_local_block_input_hooks:
            return
        # Register once during model setup. Both GDN and QSA receive the
        # unpadded full-token input after PLE, HC mixing, and any SP gather.
        for index in self.aux_hidden_state_layers:
            if index == self.config.num_hidden_layers:
                continue
            layer = self.layers[index]
            attention = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            handle = attention.register_forward_pre_hook(self._capture_block_input, with_kwargs=True)
            self._block_input_handles.append(handle)

    def _capture_block_input(self, _module: object, args: tuple[object, ...], kwargs: dict[str, object]) -> None:
        if self._block_input_tensors is not None:
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None:
                hidden_states = next(
                    (arg for arg in args if isinstance(arg, torch.Tensor) and arg.ndim >= 2),
                    None,
                )
            assert isinstance(hidden_states, torch.Tensor)
            self._block_input_tensors.append(hidden_states)

    if not vllm_version_is("0.35.0"):

        def mono_forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None,
            inputs_embeds: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: torch.Tensor | None,
        ) -> torch.Tensor | None:
            if self.aux_hidden_state_layers:
                return None
            return super().mono_forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
            )

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    def _apply(self, fn: "Callable[[Tensor], Tensor]", recurse: bool = True) -> Self:
        if not recurse or not self._share_qsa_topk_buffers:
            return super()._apply(fn, recurse=recurse)

        # Module._apply normally converts each registered buffer independently.
        # Reuse conversions of the exact Top-K tensors within this backbone.
        topk_buffers = {}
        for module in self.modules():
            if isinstance(module, AscendQwen4ExpQSAAttention):
                buffer = module.topk_indices_buffer
                # Keep input tensors alive so their IDs cannot be reused during conversion.
                topk_buffers[id(buffer)] = buffer
        if not topk_buffers:
            return super()._apply(fn, recurse=recurse)

        converted: dict[int, Tensor] = {}

        def convert(tensor: "Tensor") -> "Tensor":
            key = id(tensor)
            if key not in topk_buffers:
                return fn(tensor)
            if key not in converted:
                converted[key] = fn(tensor)
            return converted[key]

        return super()._apply(convert, recurse=recurse)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        """Use native auxiliary capture when available, with legacy capture as fallback."""
        pp_group = get_pp_group()
        if not pp_group.is_first_rank and self.use_hc_sequence_parallel and intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            if hidden_states.shape[0] == positions.shape[-1]:
                intermediate_tensors = IntermediateTensors(
                    {**intermediate_tensors.tensors, "hidden_states": sp_shard(hidden_states)}
                )

        # Native capture returns no cross-stage aux payload on the current runner pin.
        if self.aux_hidden_state_layers and self._native_aux_enabled and not self._pp_dflash2_relay:
            result = super().forward(
                input_ids,
                positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
            return self._unpack_native_aux_output(result)

        if self.aux_hidden_state_layers and self._block_input_enabled:
            # TODO: remove when upstream Qwen4ExpModel provides native hc_mix
            # capture (https://github.com/vllm-project/vllm/pull/72364) on both pins.
            captured: list[torch.Tensor] = []
            self._block_input_tensors = captured
            try:
                result = super().forward(
                    input_ids,
                    positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                    **kwargs,
                )
                if isinstance(result, tuple):
                    return self._unpack_native_aux_output(result)
                assert isinstance(result, torch.Tensor)
                if self.config.num_hidden_layers in self.aux_hidden_state_layers:
                    captured.append(result)
                if len(captured) != len(self.aux_hidden_state_layers):
                    raise RuntimeError(
                        f"Expected {len(self.aux_hidden_state_layers)} Qwen4 block inputs, "
                        f"captured {len(captured)}"
                    )
                return result, captured
            finally:
                self._block_input_tensors = None

        if self.aux_hidden_state_layers:
            # Capture DFlash2 taps locally so non-final ranks can pack them for PP.
            output = self._forward_with_dflash2_aux(
                input_ids,
                positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        else:
            output = super().forward(
                input_ids,
                positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        if not pp_group.is_last_rank and self.use_hc_sequence_parallel:
            assert isinstance(output, IntermediateTensors)
            hidden_states = sp_all_gather(output["hidden_states"])
            output = IntermediateTensors({**output.tensors, "hidden_states": hidden_states[: positions.shape[-1]]})
        return output

    def _forward_with_dflash2_aux(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        pp_group = get_pp_group()
        if pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                hidden_states = upstream_model.sp_shard(hidden_states)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] = []
        use_hc_mix = self._uses_hc_mix_aux()
        if not use_hc_mix and pp_group.is_first_rank and 0 in self.aux_hidden_state_layers:
            aux_hidden_states.append(
                hidden_states.unflatten(-1, (self.config.hc_count, self.config.hidden_size)).mean(-2)
            )
        for layer_idx, layer in islice(enumerate(self.layers), self.start_layer, self.end_layer):
            last_layer = layer
            capture_hc_mix = use_hc_mix and layer_idx in self.aux_hidden_state_layers
            layer_output = layer(
                **({"return_aux_hidden_state": True} if capture_hc_mix else {}),
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if capture_hc_mix:
                hidden_states, block_output, injection, aux_state = layer_output
                aux_hidden_states.append(aux_state)
            else:
                hidden_states, block_output, injection = layer_output
            if deepstack_input_embeds is not None and layer_idx < len(deepstack_input_embeds):
                deepstack_embed = deepstack_input_embeds[f"deepstack_input_embeds_{layer_idx}"]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = upstream_model.sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                if block_output is not None:
                    hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                    block_output = None
                    injection = None
                hidden_states = hidden_states + deepstack_embed
            if not use_hc_mix and layer_idx + 1 in self.aux_hidden_state_layers:
                if block_output is not None:
                    hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                    block_output = None
                    injection = None
                aux_hidden_states.append(
                    hidden_states.unflatten(-1, (self.config.hc_count, self.config.hidden_size)).mean(-2)
                )

        if not pp_group.is_last_rank:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
            if self.use_hc_sequence_parallel and aux_hidden_states:
                gathered = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))[:full_num_tokens]
                aux_hidden_states = [part.contiguous() for part in gathered.split(self.config.hidden_size, dim=-1)]
            return IntermediateTensors(
                {"hidden_states": hidden_states, **self.pack_local_aux_hidden_states(aux_hidden_states)}
            )

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        # An aux tap can complete the final layer, leaving no pending HC output.
        # Then mix() consumes the completed state directly instead of combining None.
        if block_output is None:
            multi_hidden, sample_hidden_states, _ = final_mixer.mix(hidden_states)
        else:
            multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(hidden_states, block_output, injection)
        if use_hc_mix and self.config.num_hidden_layers in self.aux_hidden_state_layers:
            aux_hidden_states.append(sample_hidden_states)
        if self.use_hc_sequence_parallel:
            # All sequence-parallel outputs are still token-sharded here. Pack
            # the sample head, the MTP buffer state and the DFlash2 aux taps so
            # one all-gather serves every consumer across the SP boundary.
            parts = [sample_hidden_states]
            split_sizes = [self.config.hidden_size]
            if self._mtp_hidden_buffer is not None:
                parts.append(multi_hidden)
                split_sizes.append(self.config.hc_count * self.config.hidden_size)
            parts.extend(aux_hidden_states)
            split_sizes.extend([self.config.hidden_size] * len(aux_hidden_states))
            if len(parts) > 1:
                packed = upstream_model.sp_all_gather(torch.cat(parts, dim=-1))[:full_num_tokens]
                gathered = packed.split(split_sizes, dim=-1)
                sample_hidden_states = gathered[0]
                offset = 1
                if self._mtp_hidden_buffer is not None:
                    multi_hidden = gathered[1]
                    offset = 2
                aux_hidden_states = list(gathered[offset:])
            else:
                sample_hidden_states = upstream_model.sp_all_gather(sample_hidden_states)[:full_num_tokens]
            sample_hidden_states = sample_hidden_states.contiguous()
        if self._mtp_hidden_buffer is not None:
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        # The release runner collects upstream taps in the model. Main merges
        # them in PPHandler and this compatibility method returns an empty list.
        return sample_hidden_states, self.collect_remote_aux_hidden_states(intermediate_tensors) + aux_hidden_states


# Qwen4ExpForCausalLM resolves this module global when it creates the backbone.
upstream_model.Qwen4ExpModel = AscendQwen4ExpModel


class AscendQwen4ExpForCausalLM(ExternalPLEWeightsMixin, upstream_model.Qwen4ExpForCausalLM, SupportsEagle3):
    """Qwen3.8-Flash-Next text model using Ascend platform operators."""

    pp_intermediate_tensors_are_full_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        shared_ple_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    @classmethod
    def get_gdn_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        from vllm_ascend.models.qwen_gdn_recoverssm import (
            _uses_gdn_recoverssm,
            gdn_mamba_state_shape_from_config,
        )

        if _uses_gdn_recoverssm(vllm_config):
            return gdn_mamba_state_shape_from_config(vllm_config)
        upstream_shape = super().get_gdn_mamba_state_shape_from_config
        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            return upstream_shape(vllm_config)
        from vllm_ascend.ops.head_parallel import get_head_sharded_state_shape

        return get_head_sharded_state_shape(vllm_config, upstream_shape)

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        from vllm_ascend.models.qwen_gdn_recoverssm import _uses_gdn_recoverssm, gdn_mamba_state_dtype_from_config

        if _uses_gdn_recoverssm(vllm_config):
            return gdn_mamba_state_dtype_from_config(vllm_config)
        return super().get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        # vLLM uses these specs to align attention pages. PLE has a private
        # dense bank; only GDN's complete conv+SSM state shares QSA pages.
        return tuple(spec for spec in super().get_mamba_specs_from_config(vllm_config) if len(spec.shapes) in (2, 3))

    @staticmethod
    def get_model_state_cls():
        from .model_state import AscendQwen4ExpModelState

        return AscendQwen4ExpModelState


class AscendQwen4ExpProcessingInfo(_AscendProcessorMixin, upstream_model.Qwen4ExpProcessingInfo):
    """Preserve Qwen4Exp config handling while emitting raw image payloads."""

    pass


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendQwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen4ExpForConditionalGeneration(
    ExternalPLEWeightsMixin, _AscendVLPreprocessMixin, upstream_model.Qwen4ExpForConditionalGeneration
):
    """Qwen3.8-Flash-Next multimodal model using Ascend operators."""

    pp_intermediate_tensors_are_full_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        shared_ple_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)

    @staticmethod
    def get_model_state_cls():
        from .model_state import AscendQwen4ExpModelState

        return AscendQwen4ExpModelState


__all__ = [
    "AscendQwen4ExpForCausalLM",
    "AscendQwen4ExpForConditionalGeneration",
    "AscendQwen4ExpModel",
]

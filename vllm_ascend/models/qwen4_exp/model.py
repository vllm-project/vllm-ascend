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

from collections.abc import Callable, Iterable
from itertools import islice
from typing import TYPE_CHECKING

import torch
from typing_extensions import Self
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.model_executor.models.utils import PPMissingLayer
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
from .modelslim_moe import with_qwen_moe_quantization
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


if vllm_version_is("0.36.0"):
    _AUX_HIDDEN_STATE_SOURCES = ("hc_mean", "hc_mix")

    def _resolve_aux_hidden_state_source(spec_config: object | None) -> str:
        """Validate the DFlash2/DSpark aux tap source on the v0.36.0 lane.

        v0.36.0 predates the aux hidden-state tap, so the draft config check
        that main performs in the hyperconnection helpers lives here.
        """
        method = getattr(spec_config, "method", None)
        if method not in ("dflash", "dspark", "extract_hidden_states"):
            return "hc_mean"
        draft_model_config = getattr(spec_config, "draft_model_config", None)
        draft_hf_cfg = getattr(draft_model_config, "hf_config", None)
        aux_source = getattr(draft_hf_cfg, "aux_hidden_state", None)
        if aux_source is None or aux_source == "":
            if method == "extract_hidden_states":
                raise ValueError(
                    "Qwen4Exp extraction requires draft_model_config.hf_config."
                    "aux_hidden_state to be set to 'hc_mean' or 'hc_mix'."
                )
            raise ValueError(
                "Qwen4Exp speculative decoding with DFlash/DSpark requires the "
                "draft config to set `aux_hidden_state` ('hc_mean' or 'hc_mix')."
            )
        if aux_source not in _AUX_HIDDEN_STATE_SOURCES:
            raise ValueError(
                f"Unsupported Qwen4Exp aux_hidden_state source: {aux_source!r}. Expected 'hc_mean' or 'hc_mix'."
            )
        return str(aux_source)

    class AscendQwen4ExpDecoderLayer(upstream_model.Qwen4ExpDecoderLayer):
        """v0.36.0 decoder layer carrying the main-lane aux hidden-state tap.

        The release layer exposes no tap, so the DFlash2/DSpark speculator
        cannot read the post-mix HC input there. Mirror main's
        ``return_aux_hidden_state`` contract on top of the v0.36.0 body.
        """

        def forward(
            self,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
            positions: torch.Tensor,
            *,
            input_ids: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: torch.Tensor | None,
            return_aux_hidden_state: bool = False,
        ) -> (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ):
            attn_hc = self.attn_hyper_connection
            if self.ple is not None:
                # PLE adds directly to the multi-stream state, so pending HC
                # state must be materialized before the addition.
                if prev_block_output is not None and prev_injection is not None:
                    hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                    prev_block_output = prev_injection = None

                if input_ids is None or query_start_loc is None or ngram_context is None:
                    raise RuntimeError("PLE inputs were not prepared")
                hidden_states = self.ple(
                    hidden_states,
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )

            # Fuse a pending combine with this HC module's mix when possible.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states, block_input, injection = attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection = attn_hc.mix(hidden_states)

            # Capture before the SP gather: the tap is the local HC-mixed input.
            captured_aux = block_input if return_aux_hidden_state else None
            if self.use_hc_sequence_parallel:
                # Positions retain the full token axis for both text and MRoPE inputs.
                block_input = upstream_model.sp_all_gather(block_input)[: positions.shape[-1]]
            if self.layer_type == "linear_attention":
                attn_out = self.linear_attn(hidden_states=block_input)
            elif self.layer_type == "indexed_attention":
                attn_out = self.self_attn(
                    hidden_states=block_input,
                    positions=positions,
                )
            else:
                raise ValueError("Invalid layer_type")

            mlp_hc = self.mlp_hyper_connection
            if self.use_hc_sequence_parallel:
                attn_out = upstream_model.sp_reduce_scatter(attn_out)
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
            if self.use_sequence_parallel:
                # MoE consumes local tokens and returns complete local outputs.
                mlp_out = self.mlp(block_input, already_sequence_parallel=True)
            else:
                if self.use_hc_sequence_parallel:
                    block_input = upstream_model.sp_all_gather(block_input)[: positions.shape[-1]]
                mlp_out = self.mlp(block_input)
                if self.use_hc_sequence_parallel:
                    assert isinstance(self.mlp, upstream_model.Qwen4ExpSparseMoeBlock)
                    reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                    # Only sum partial outputs. Reduced outputs already include all ranks.
                    if reduce_output:
                        mlp_out = upstream_model.sp_reduce_scatter(mlp_out)
                    else:
                        mlp_out = upstream_model.sp_shard(mlp_out)
            if captured_aux is not None:
                return hidden_states, mlp_out, injection, captured_aux
            return hidden_states, mlp_out, injection

    upstream_model.Qwen4ExpDecoderLayer = AscendQwen4ExpDecoderLayer


def _reduce_hc_aux_hidden(model, hidden_states: torch.Tensor) -> torch.Tensor:
    """Mean over the HC streams, matching main's aux tap reduction."""
    return hidden_states.unflatten(-1, (model.config.hc_count, model.config.hidden_size)).mean(dim=-2)


# TODO(qwen4_exp): Remove this wrapper and the upstream_model.VocabParallelEmbedding
# binding once all supported vLLM versions pass the embed_tokens prefix in Qwen4Exp.
def _build_token_embedding(*args, **kwargs) -> VocabParallelEmbedding:
    # Older Qwen4Exp constructors omit the prefix used to select the embedding shard.
    kwargs.setdefault("prefix", "embed_tokens")
    return VocabParallelEmbedding(*args, **kwargs)


upstream_model.VocabParallelEmbedding = _build_token_embedding


def _build_ascend_ple(config, vllm_config: VllmConfig, **kwargs) -> Qwen4ExpPLELayer:
    # Choose the backend before PLE allocates its host table and registers
    # the layer in the static forward context.
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        return AscendPCPPLELayer(config, vllm_config=vllm_config, **kwargs)
    from vllm_ascend.attention.tree_attention.common_tree import tree_spec_enabled

    if tree_spec_enabled(vllm_config) or getattr(getattr(vllm_config, "cache_config", None), "use_replayssm", False):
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


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": -1, "intermediate_tensors": 0, "inputs_embeds": 0}
)
class AscendQwen4ExpModel(upstream_model.Qwen4ExpModel, EagleModelMixin):
    """Qwen4Exp backbone with Ascend graph and DFlash2 auxiliary outputs."""

    _aux_hidden_state_source: str = "hc_mean"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel = vllm_config.parallel_config
        self._dflash_aux_capture_supported = (
            vllm_config.model_config.enforce_eager
            and parallel.tensor_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
        )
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
            super().__init__(vllm_config=with_qwen_moe_quantization(vllm_config), prefix=prefix)
        self._head_parallel_group = head_parallel_group
        self._dflash_aux_schema = None
        self._dflash_aux_row_slices = ()
        self._dflash_aux_completed = None
        from vllm_ascend.ascend_config import get_ascend_config

        aux_config = getattr(get_ascend_config(), "dflash_aux_config", None)
        transfer = vllm_config.kv_transfer_config
        if aux_config is not None and aux_config.enabled and transfer is not None and transfer.is_kv_producer:
            from .dflash_aux import configure_aux_relay

            if not self._dflash_aux_capture_supported:
                raise ValueError("DFlash producer auxiliary capture requires eager TP1/PCP1/DCP1")
            self._dflash_aux_schema = aux_config.schema()
            configure_aux_relay(self, self._dflash_aux_schema)
        if vllm_version_is("0.36.0"):
            # v0.36.0 has no aux tap API; resolve the DFlash2/DSpark source so
            # the local forward can capture the requested HC state.
            self._aux_hidden_state_source = _resolve_aux_hidden_state_source(
                getattr(vllm_config, "speculative_config", None)
            )
        model_layers = self.layers[self.start_layer : self.end_layer]
        # The host metadata builder can prepare the first block-table column
        # once per step.  Opt every Qwen4Exp GDN layer into that shared vector
        # instead of slicing/copying it again in every CausalConv1d call.
        for layer in model_layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.use_contiguous_conv_indices = True
                layer.linear_attn.use_packed_gdn = True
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

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(filter_skipped_qsa_scales(self.layers, weights))

    def capture_dflash_aux(self, schema, row_slices):
        """Capture independent DFlash taps without replacing P's MTP output.

        The worker must enter this request-scoped context around forward and
        relay the stage snapshots through the aux connector before marking
        DFlash context ready. Merely configuring a schema enables no capture.
        """
        from .dflash_aux import DFlashAuxCapture

        if not self._dflash_aux_capture_supported:
            raise ValueError("Qwen4 independent DFlash aux capture requires eager TP1/PCP1/DCP1")
        return DFlashAuxCapture(self, schema, row_slices)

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

    def mono_forward(self, *args, **kwargs):
        if self._dflash_aux_schema is not None:
            # Independent hooks must observe each decoder; the monokernel
            # bypasses those module calls, even when the runner is eager.
            return None
        if vllm_version_is("0.36.0") and self.aux_hidden_state_layers:
            # The monokernel step skips the stock forward, which carries the
            # v0.36.0 aux taps, so fall back to it whenever they are requested.
            return None
        return super().mono_forward(*args, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        schema = self._dflash_aux_schema
        if schema is None:
            return self._forward_impl(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        from contextlib import nullcontext

        from .dflash_aux import finish_aux_relay

        row_slices = self._dflash_aux_row_slices
        self._dflash_aux_completed = None
        context = self.capture_dflash_aux(schema, row_slices) if row_slices else nullcontext(None)
        try:
            with context as capture:
                output = self._forward_impl(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
            taps = capture.require_local_taps() if capture is not None else {}
            num_rows = sum(part.stop - part.start for part in row_slices)
            hidden = (
                output["hidden_states"]
                if isinstance(output, IntermediateTensors)
                else (output[0] if isinstance(output, tuple) else output)
            )
            output, taps = finish_aux_relay(
                self,
                schema,
                taps,
                intermediate_tensors,
                output,
                num_rows,
                dtype=hidden.dtype,
                device=positions.device,
            )
            if self.end_layer == self.config.num_hidden_layers:
                self._dflash_aux_completed = taps
            return output
        finally:
            self._dflash_aux_row_slices = ()

    def _forward_impl(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the model forward pass and return its output."""
        pp_group = get_pp_group()
        if not pp_group.is_first_rank and self.use_hc_sequence_parallel and intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            if hidden_states.shape[0] == positions.shape[-1]:
                intermediate_tensors = IntermediateTensors(
                    {**intermediate_tensors.tensors, "hidden_states": sp_shard(hidden_states)}
                )

        if self.aux_hidden_state_layers and vllm_version_is("0.36.0"):
            # The v0.36.0 upstream forward does not capture aux hidden states;
            # the local loop keeps DFlash2/EAGLE3 aux taps working on that lane.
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
        if get_pp_group().is_first_rank:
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
        use_hc_mix = self._aux_hidden_state_source == "hc_mix"
        aux_hidden_states: list[torch.Tensor] = []
        if not use_hc_mix and 0 in self.aux_hidden_state_layers:
            # The pre-layer state is the layer-0 tap.
            aux_hidden_states.append(_reduce_hc_aux_hidden(self, hidden_states))
        block_output = None
        injection = None
        last_layer = None
        for layer_idx, layer in islice(enumerate(self.layers), self.start_layer, self.end_layer):
            last_layer = layer
            capture_here = use_hc_mix and layer_idx in self.aux_hidden_state_layers
            layer_out = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                return_aux_hidden_state=capture_here,
            )
            if capture_here:
                hidden_states, block_output, injection, aux_state = layer_out
                aux_hidden_states.append(aux_state)
            else:
                hidden_states, block_output, injection = layer_out
            if deepstack_input_embeds is not None and layer_idx < len(deepstack_input_embeds):
                deepstack_embed = deepstack_input_embeds[f"deepstack_input_embeds_{layer_idx}"]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is added to the materialized multi-stream state and
                # therefore terminates the delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed
            if not use_hc_mix and (layer_idx + 1) in self.aux_hidden_state_layers:
                if block_output is not None and injection is not None:
                    hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                    block_output = None
                    injection = None
                aux_hidden_states.append(_reduce_hc_aux_hidden(self, hidden_states))

        if not get_pp_group().is_last_rank:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
            return IntermediateTensors({"hidden_states": hidden_states})

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        # An aux tap can complete the final layer, leaving no pending HC output.
        # Then mix() consumes the completed state directly instead of combining None.
        if block_output is not None and injection is not None:
            multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(hidden_states, block_output, injection)
        else:
            multi_hidden, sample_hidden_states, _ = final_mixer.mix(hidden_states)
        if use_hc_mix and self.config.num_hidden_layers in self.aux_hidden_state_layers:
            # The post-backbone layer has no decoder block: its tap is the
            # sampled single-stream state.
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
                packed = sp_all_gather(torch.cat(parts, dim=-1))[:full_num_tokens]
                gathered = packed.split(split_sizes, dim=-1)
                sample_hidden_states = gathered[0]
                offset = 1
                if self._mtp_hidden_buffer is not None:
                    multi_hidden = gathered[1]
                    offset = 2
                aux_hidden_states = list(gathered[offset:])
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[:full_num_tokens]
            sample_hidden_states = sample_hidden_states.contiguous()
        if self._mtp_hidden_buffer is not None:
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states


# Qwen4ExpForCausalLM resolves this module global when it creates the backbone.
upstream_model.Qwen4ExpModel = AscendQwen4ExpModel


class AscendQwen4ExpForCausalLM(ExternalPLEWeightsMixin, upstream_model.Qwen4ExpForCausalLM, SupportsEagle3):
    """Qwen3.8-Flash-Next text model using Ascend platform operators."""

    pp_intermediate_tensors_are_full_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        shared_ple_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def set_embedding_num_tokens_padded(self, num_tokens_padded: int) -> None:
        embed_tokens = self.model.embed_tokens
        if not isinstance(embed_tokens, PPMissingLayer):
            embed_tokens.set_embedding_num_tokens_padded(num_tokens_padded)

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

    def set_embedding_num_tokens_padded(self, num_tokens_padded: int) -> None:
        embed_tokens = self.language_model.model.embed_tokens
        if not isinstance(embed_tokens, PPMissingLayer):
            embed_tokens.set_embedding_num_tokens_padded(num_tokens_padded)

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

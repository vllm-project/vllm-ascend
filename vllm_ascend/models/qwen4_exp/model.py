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

import itertools
import weakref
from collections.abc import Callable, Iterable
from itertools import islice
from typing import TYPE_CHECKING

import torch
from typing_extensions import Self
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.models.qwen4_exp.amd import hyperconnection as upstream_hc
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import direct_register_custom_op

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
from vllm_ascend.ops.triton.qwen4_exp import mtp_embedding as _mtp_embedding  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

from . import ple_embedding  # noqa: F401 - register the OOT host embedding before model construction
from .capabilities import use_fast_mtp_hidden_buffer, use_fused_mtp_entry, use_qwen4exp_lmhead_nz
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


_NEXT_MTP_BUFFER_ID = itertools.count(1)
_MTP_BUFFER_HOLDERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()


def register_mtp_buffer_holder(holder: object) -> int:
    buffer_id = next(_NEXT_MTP_BUFFER_ID)
    _MTP_BUFFER_HOLDERS[buffer_id] = holder
    return buffer_id


def _resolve_mtp_hidden_buffer(buffer_id: int) -> torch.Tensor | None:
    holder = _MTP_BUFFER_HOLDERS.get(buffer_id)
    return getattr(holder, "_mtp_hidden_buffer", None)


def _unpack_or_record_mtp_hidden_op(
    packed_or_sample: torch.Tensor,
    multi_hidden: torch.Tensor | None,
    hidden_size: int,
    buffer_id: int,
) -> torch.Tensor:
    """Write live MTP multi-stream rows into _mtp_hidden_buffer without AOT slice_scatter."""
    buf = _resolve_mtp_hidden_buffer(buffer_id)
    if multi_hidden is None:
        sample = packed_or_sample[:, :hidden_size]
        multi_hidden = packed_or_sample[:, hidden_size:]
    else:
        sample = packed_or_sample
    if buf is not None:
        buf[: multi_hidden.shape[0]].copy_(multi_hidden)
    # The op schema requires a fresh output even when a one-row slice is contiguous.
    return sample.clone(memory_format=torch.contiguous_format)


def _unpack_or_record_mtp_hidden_fake(
    packed_or_sample: torch.Tensor,
    multi_hidden: torch.Tensor | None,
    hidden_size: int,
    buffer_id: int,
) -> torch.Tensor:
    del multi_hidden, buffer_id
    return packed_or_sample.new_empty((packed_or_sample.shape[0], hidden_size))


direct_register_custom_op(
    op_name="qwen4_exp_unpack_or_record_mtp_hidden",
    op_func=_unpack_or_record_mtp_hidden_op,
    fake_impl=_unpack_or_record_mtp_hidden_fake,
    mutates_args=[],
)


def prepare_qwen4_exp_lm_head_nz(model: torch.nn.Module) -> bool:
    """Convert untied unquantized BF16/FP16 ParallelLMHead weight in-place to FRACTAL_NZ."""
    if not use_qwen4exp_lmhead_nz():
        return False
    config = getattr(model, "config", None)
    text_cfg = getattr(config, "text_config", config)
    if bool(getattr(config, "tie_word_embeddings", False)) or bool(getattr(text_cfg, "tie_word_embeddings", False)):
        return False
    lm_head = getattr(model, "lm_head", None)
    inner_model = getattr(model, "model", None)
    embed_tokens = getattr(inner_model, "embed_tokens", None)
    if not isinstance(lm_head, ParallelLMHead):
        return False
    if lm_head is embed_tokens:
        return False
    quant_method = getattr(lm_head, "quant_method", None)
    if not isinstance(quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)):
        return False
    weight = getattr(lm_head, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.device.type != "npu"
        or weight.dtype not in (torch.bfloat16, torch.float16)
        or weight.ndim != 2
        or any(dim <= 0 or dim % 16 != 0 for dim in weight.shape)
    ):
        return False
    embed_weight = getattr(embed_tokens, "weight", None)
    if (
        isinstance(embed_weight, torch.Tensor)
        and embed_weight.numel() > 0
        and embed_weight.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    ):
        return False

    import torch_npu

    if torch_npu.get_npu_format(weight.data) == ACL_FORMAT_FRACTAL_NZ:
        return False
    try:
        nz_weight = torch_npu.npu_format_cast(weight.detach().contiguous(), ACL_FORMAT_FRACTAL_NZ)
    except RuntimeError as exc:
        logger.warning_once("Qwen4Exp lm_head FRACTAL_NZ conversion skipped: %s", exc)
        return False
    if torch_npu.get_npu_format(nz_weight) != ACL_FORMAT_FRACTAL_NZ:
        return False
    # Keep the parameter identity and any weight-loader attributes.
    weight.data = nz_weight
    return True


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


class AscendQwen4ExpModel(upstream_model.Qwen4ExpModel, EagleModelMixin):
    """Qwen4Exp backbone with Ascend graph and DFlash2 auxiliary outputs."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        self._fuse_vocab_embedding = vllm_config.lora_config is None and use_fused_mtp_entry()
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
        self._head_parallel_group = head_parallel_group
        model_layers = self.layers[self.start_layer : self.end_layer]
        # The host metadata builder can prepare the first block-table column
        # once per step.  Opt every Qwen4Exp GDN layer into that shared vector
        # instead of slicing/copying it again in every CausalConv1d call.
        for layer in model_layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.use_contiguous_conv_indices = True
                layer.linear_attn.use_packed_gdn = True
        self._mtp_buffer_id = register_mtp_buffer_holder(self)
        self._fast_mtp_hidden_buffer = (
            getattr(self, "_mtp_hidden_buffer", None) is not None and use_fast_mtp_hidden_buffer()
        )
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

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    def _can_fuse_vocab_embedding(self) -> bool:
        if not self._fuse_vocab_embedding:
            return False
        embed = getattr(self, "embed_tokens", None)
        if embed is None:
            return False
        shard_indices = getattr(embed, "shard_indices", None)
        reduce_group = getattr(embed, "output_reduce_group", None)
        weight = getattr(embed, "weight", None)
        return (
            getattr(embed, "parallel_mode", None) is VocabParallelMode.STANDARD
            and getattr(embed, "token_exchange_group", None) is None
            and int(getattr(embed, "tp_size", 1)) > 1
            and shard_indices is not None
            and shard_indices.added_vocab_start_index == shard_indices.added_vocab_end_index
            and isinstance(getattr(embed, "quant_method", None), UnquantizedEmbeddingMethod)
            and reduce_group is not None
            and int(getattr(reduce_group, "world_size", 1)) > 1
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._can_fuse_vocab_embedding():
            embed = self.embed_tokens
            shard_indices = embed.shard_indices
            output_parallel = torch.ops.vllm.ascend_qwen4_exp_vocab_parallel_embedding(
                input_ids,
                embed.weight,
                int(shard_indices.org_vocab_start_index),
                int(shard_indices.org_vocab_end_index),
            )
            return torch.ops.vllm.all_reduce(output_parallel, embed.output_reduce_group.unique_name)
        return super().embed_input_ids(input_ids)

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
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        """Adapt PP boundary, DFlash2 aux capture, and fast MTP hidden buffer."""
        pp_group = get_pp_group()
        if not pp_group.is_first_rank and self.use_hc_sequence_parallel and intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            if hidden_states.shape[0] == positions.shape[-1]:
                intermediate_tensors = IntermediateTensors(
                    {**intermediate_tensors.tensors, "hidden_states": sp_shard(hidden_states)}
                )

        if self.aux_hidden_state_layers:
            # Upstream does not expose completed decoder-layer HC states. Only
            # DFlash2 uses the local loop that captures and returns them.
            output = self._forward_with_dflash2_aux(
                input_ids,
                positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
                **kwargs,
            )
            if not pp_group.is_last_rank and self.use_hc_sequence_parallel:
                assert isinstance(output, IntermediateTensors)
                hidden_states = sp_all_gather(output["hidden_states"])
                output = IntermediateTensors({**output.tensors, "hidden_states": hidden_states[: positions.shape[-1]]})
            return output

        if self._mtp_hidden_buffer is None or not pp_group.is_last_rank or not self._fast_mtp_hidden_buffer:
            output = super().forward(
                input_ids,
                positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
                **kwargs,
            )
            if not pp_group.is_last_rank and self.use_hc_sequence_parallel:
                assert isinstance(output, IntermediateTensors)
                gathered_pp = sp_all_gather(output["hidden_states"])
                output = IntermediateTensors({**output.tensors, "hidden_states": gathered_pp[: positions.shape[-1]]})
            return output

        if pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                hidden_states = sp_shard(hidden_states)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        for layer_idx, layer in islice(enumerate(self.layers), self.start_layer, self.end_layer):
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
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
                hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(hidden_states, block_output, injection)
        hidden_size = int(self.config.hidden_size)
        if self.use_hc_sequence_parallel:
            packed_hidden_states = torch.cat([sample_hidden_states, multi_hidden], dim=-1)
            packed_hidden_states = sp_all_gather(packed_hidden_states)[:full_num_tokens]
            return torch.ops.vllm.qwen4_exp_unpack_or_record_mtp_hidden(
                packed_hidden_states,
                None,
                hidden_size,
                self._mtp_buffer_id,
            )
        return torch.ops.vllm.qwen4_exp_unpack_or_record_mtp_hidden(
            sample_hidden_states,
            multi_hidden,
            hidden_size,
            self._mtp_buffer_id,
        )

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
        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] = []
        for layer_idx, layer in islice(enumerate(self.layers), self.start_layer, self.end_layer):
            last_layer = layer
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if layer_idx + 1 in self.aux_hidden_state_layers:
                # This DFlash2 checkpoint consumes the mean of the completed
                # layer's HC streams. Reuse the materialized BF16 state in the
                # backbone instead of combining the same pending output again.
                combined = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                aux_hidden_states.append(combined.view(-1, self.config.hc_count, self.config.hidden_size).mean(dim=-2))
                hidden_states = combined
                block_output = None
                injection = None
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

        if not get_pp_group().is_last_rank:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
            return IntermediateTensors({"hidden_states": hidden_states})

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        # An aux tap can complete the final layer, leaving no pending HC output.
        # Then mix() consumes the completed state directly instead of combining None.
        if block_output is None:
            multi_hidden, sample_hidden_states, _ = final_mixer.mix(hidden_states)
        else:
            multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(hidden_states, block_output, injection)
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

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)
        prepare_qwen4_exp_lm_head_nz(self)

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
        language_model = getattr(self, "language_model", None)
        if language_model is not None:
            prepare_qwen4_exp_lm_head_nz(language_model)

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
    "prepare_qwen4_exp_lm_head_nz",
]

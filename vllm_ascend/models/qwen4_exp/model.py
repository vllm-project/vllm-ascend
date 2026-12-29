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
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
from typing_extensions import Self
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.model_executor.models.utils import PPMissingLayer, maybe_prefix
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
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, maybe_trans_nz, vllm_version_is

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


def _record_mtp_hidden(sample: torch.Tensor, multi_hidden: torch.Tensor, layer_name: str) -> torch.Tensor:
    """Write live rows outside the compiled graph to avoid a full-buffer slice_scatter."""
    model = get_forward_context().no_compile_layers[layer_name]
    buf = model._mtp_hidden_buffer
    if buf is None:
        raise RuntimeError(f"Qwen4Exp MTP hidden buffer {layer_name} is unavailable")
    rows = multi_hidden.shape[0]
    if rows > buf.shape[0]:
        raise RuntimeError(f"Qwen4Exp MTP needs {rows} rows but the hidden buffer holds {buf.shape[0]}")
    buf[:rows].copy_(multi_hidden)
    # The op schema requires fresh storage even when a one-row slice is contiguous.
    return sample.clone(memory_format=torch.contiguous_format)


def _record_mtp_hidden_fake(sample: torch.Tensor, multi_hidden: torch.Tensor, layer_name: str) -> torch.Tensor:
    return torch.empty_like(sample, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="qwen4_exp_record_mtp_hidden",
    op_func=_record_mtp_hidden,
    fake_impl=_record_mtp_hidden_fake,
    mutates_args=[],
)
# The drafter reads the model-owned buffer after the target graph completes.
_register_effectful_op(torch.ops.vllm.qwen4_exp_record_mtp_hidden.default, _EffectType.ORDERED)


def _try_fused_vocab_embedding(embed: torch.nn.Module | None, input_ids: torch.Tensor) -> torch.Tensor | None:
    """Fuse the target and draft lookups only for plain, standard TP vocabulary shards."""
    shard = getattr(embed, "shard_indices", None)
    group = getattr(embed, "output_reduce_group", None)
    weight = getattr(embed, "weight", None)
    if (
        getattr(embed, "parallel_mode", None) is not VocabParallelMode.STANDARD
        or getattr(embed, "token_exchange_group", None) is not None
        or getattr(embed, "tp_size", 1) <= 1
        or shard is None
        or shard.added_vocab_start_index != shard.added_vocab_end_index
        or not isinstance(getattr(embed, "quant_method", None), UnquantizedEmbeddingMethod)
        or group is None
        or getattr(group, "world_size", 1) <= 1
        or not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
    ):
        return None
    local = torch.ops.vllm.ascend_qwen4_exp_vocab_parallel_embedding(
        input_ids, weight, int(shard.org_vocab_start_index), int(shard.org_vocab_end_index)
    )
    return torch.ops.vllm.all_reduce(local, group.unique_name)


def _prepare_lm_head_nz(model: torch.nn.Module) -> bool:
    """Convert untied unquantized BF16/FP16 ParallelLMHead weight in-place to FRACTAL_NZ."""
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
        nz_weight = maybe_trans_nz(weight.detach().contiguous())
    except RuntimeError as exc:
        logger.warning_once("Qwen4Exp lm_head FRACTAL_NZ conversion skipped: %s", exc)
        return False
    if torch_npu.get_npu_format(nz_weight) != ACL_FORMAT_FRACTAL_NZ:
        return False
    # Keep the parameter identity and any weight-loader attributes.
    weight.data = nz_weight
    return True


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

    _aux_hidden_state_source: str = "hc_mean"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        spec_config = getattr(vllm_config, "speculative_config", None)
        # The embedding can live on a different PP stage from the MTP hidden buffer.
        self._mtp_enabled = getattr(spec_config, "method", None) == "mtp"
        self._fuse_vocab_embedding = self._mtp_enabled and vllm_config.lora_config is None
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
        if vllm_version_is("0.36.0"):
            # v0.36.0 has no aux tap API; resolve the DFlash2/DSpark source so
            # the local forward can capture the requested HC state.
            self._aux_hidden_state_source = _resolve_aux_hidden_state_source(spec_config)
        model_layers = self.layers[self.start_layer : self.end_layer]
        # The host metadata builder can prepare the first block-table column
        # once per step.  Opt every Qwen4Exp GDN layer into that shared vector
        # instead of slicing/copying it again in every CausalConv1d call.
        for layer in model_layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.use_contiguous_conv_indices = True
                layer.linear_attn.use_packed_gdn = True
        self._mtp_buffer_name: str | None = None
        if getattr(self, "_mtp_hidden_buffer", None) is not None:
            name = maybe_prefix(prefix, "mtp_hidden_buffer")
            context = vllm_config.compilation_config.static_forward_context
            if name in context:
                raise ValueError(f"Duplicate MTP hidden buffer: {name}")
            context[name] = self
            self._mtp_buffer_name = name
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

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._fuse_vocab_embedding:
            output = _try_fused_vocab_embedding(self.embed_tokens, input_ids)
            if output is not None:
                return output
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

    def mono_forward(self, *args, **kwargs):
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
        """Run the model forward pass and return its output."""
        pp_group = get_pp_group()
        if not pp_group.is_first_rank and self.use_hc_sequence_parallel and intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            if hidden_states.shape[0] == positions.shape[-1]:
                intermediate_tensors = IntermediateTensors(
                    {**intermediate_tensors.tensors, "hidden_states": sp_shard(hidden_states)}
                )

        if self.aux_hidden_state_layers:
            # Newer vLLM selects hc_mean or hc_mix and handles DeepStack in its own loop.
            use_local_hc = vllm_version_is("0.36.0")
        else:
            use_local_hc = self._mtp_buffer_name is not None

        if use_local_hc:
            output = self._forward_with_hc_outputs(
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

    def _forward_with_hc_outputs(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        **_kwargs: object,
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
            if capture_here:
                hidden_states, block_output, injection, aux_state = layer(
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                    positions=positions,
                    input_ids=input_ids,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                    return_aux_hidden_state=True,
                )
                aux_hidden_states.append(aux_state)
            else:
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
            if self._mtp_buffer_name is None:
                sample_hidden_states = sample_hidden_states.contiguous()
        if self._mtp_buffer_name is not None:
            sample_hidden_states = torch.ops.vllm.qwen4_exp_record_mtp_hidden(
                sample_hidden_states, multi_hidden, self._mtp_buffer_name
            )
        elif self._mtp_hidden_buffer is not None:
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
        if getattr(self.model, "_mtp_enabled", False):
            _prepare_lm_head_nz(self)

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
        language_model = getattr(self, "language_model", None)
        if language_model is not None and getattr(language_model.model, "_mtp_enabled", False):
            _prepare_lm_head_nz(language_model)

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

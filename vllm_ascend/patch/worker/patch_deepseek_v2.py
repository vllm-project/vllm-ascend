from collections.abc import Iterable
from itertools import islice

import torch
from vllm.distributed import (
    get_pp_group,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models import deepseek_v2 as deepseek_v2_module
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV2Model,
    _get_llama_4_scaling,
)
from vllm.model_executor.models.interfaces import EagleModelMixin
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    sequence_parallel_chunk,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import pp_transport
from vllm_ascend.worker.v2.pp_transport import (
    PPTransportDataType,
    configure_pp_topk_transport,
)

_original_deepseek_v2_model_init = DeepseekV2Model.__init__


def _find_topk_indices_buffer(layers: Iterable[object]) -> torch.Tensor | None:
    """Locate the model-level Top-K indices buffer from the local layers.

    ``AscendMultiHeadLatentAttention`` exposes the buffer as a property that
    forwards to the attention impl, so every local MLA layer reports it --
    including layers that build no ``Indexer`` (shared-indexer and IndexCache
    skip layers). Upstream's wrapper only carries the attribute when an
    indexer exists, so fall back to ``wrapper.mla_attn.impl`` for those
    wrappers.
    """
    for layer in layers:
        wrapper = getattr(getattr(layer, "self_attn", None), "mla_attn", None)
        if wrapper is None:
            continue
        topk_indices_buffer = getattr(wrapper, "topk_indices_buffer", None)
        if topk_indices_buffer is None:
            impl = getattr(getattr(wrapper, "mla_attn", None), "impl", None)
            topk_indices_buffer = getattr(impl, "topk_indices_buffer", None)
        if topk_indices_buffer is not None:
            return topk_indices_buffer
    return None


def _patched_deepseek_v2_model_init(self, *args, **kwargs):
    _original_deepseek_v2_model_init(self, *args, **kwargs)
    if vllm_version_is("0.34.0"):
        # Only main tracks the sequence-parallel layout at the model level.
        self.use_sequence_parallel_moe = False
    vllm_config = kwargs["vllm_config"]
    # GLM-5.x uses the generic DeepseekV2Model on Ascend. Provision the
    # last-stage embedding before the normal target checkpoint load, so
    # upstream DFlash sharing needs no override. Preserve an embedding that
    # a newer upstream constructor already provides. Draft QuaRot alignment
    # remains a separate post-processing step on private draft weights.
    if isinstance(self.embed_tokens, PPMissingLayer) and spec_decode_needs_target_embed(vllm_config):
        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=f"{kwargs.get('prefix', '')}.embed_tokens",
        )
    self.topk_indices_buffer = _find_topk_indices_buffer(self.layers)
    transport_data_types = (PPTransportDataType.TOPK_INDICES,)
    configure_pp_topk_transport(self, transport_data_types)
    self.make_empty_intermediate_tensors = pp_transport.make_empty_intermediate_tensors(
        self,
        self.make_empty_intermediate_tensors,
        transport_data_types,
    )


DeepseekV2Model.__init__ = _patched_deepseek_v2_model_init


# Reuse upstream slot bookkeeping; Ascend owns capture and TP gathering.
# v0.34.0's DeepseekV2Model does not inherit EagleModelMixin yet, so the mixin
# members have to be copied in place; the native inheritance only landed on main.
if vllm_version_is("0.34.0"):
    for _member in (
        "AUX_HIDDEN_STATE_KEY",
        "_aux_slot_base_cached",
        "_aux_upstream_total_cached",
        "_set_aux_hidden_state_layers",
        "_cache_aux_pp_layout",
        "pack_local_aux_hidden_states",
        "collect_remote_aux_hidden_states",
    ):
        setattr(DeepseekV2Model, _member, getattr(EagleModelMixin, _member))
    DeepseekV2Model.supports_aux_hidden_states_over_pp = True
else:

    class AscendEagleDeepseekV2Model(DeepseekV2Model, EagleModelMixin):
        """Expose the native decoder identity required by vLLM #66177.

        Inherit the decorated DeepSeek implementation and its Ascend patches;
        the main mixin supplies local slots, and the runner merges remote ones.
        Remove this replacement when native DeepSeek inherits EagleModelMixin.
        """

        supports_aux_hidden_states_over_pp = True

    deepseek_v2_module.DeepseekV2Model = AscendEagleDeepseekV2Model
    # Native constructors use this cached factory, not the module alias above.
    DeepseekV2ForCausalLM.model_cls = AscendEagleDeepseekV2Model


def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
    self.model._set_aux_hidden_state_layers(layers)


DeepseekV2ForCausalLM.set_aux_hidden_state_layers = _set_aux_hidden_state_layers


def _capture_aux_hidden_state(
    self, aux_hidden_states, layer_id, hidden_states, residual, positions, is_sequence_parallel=None
):
    if layer_id not in self.aux_hidden_state_layers:
        return
    aux_hidden_state = hidden_states if residual is None else hidden_states + residual
    if is_sequence_parallel is None:
        is_sequence_parallel = aux_hidden_state.shape[0] != positions.shape[0]
    if is_sequence_parallel:
        aux_hidden_state = tensor_model_parallel_all_gather(aux_hidden_state, 0)
        aux_hidden_state = aux_hidden_state[: positions.shape[0]]
    aux_hidden_states.append(aux_hidden_state)


def _gather_sequence_parallel_states(hidden_states, residual, num_tokens, hidden_size):
    combined_states = torch.cat([hidden_states, residual], dim=-1)
    combined_states = tensor_model_parallel_all_gather(combined_states, 0)[:num_tokens]
    hidden_states, residual = combined_states.split([hidden_size, hidden_size], dim=-1)
    return hidden_states, residual.contiguous()


def _patched_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor | IntermediateTensors:
    pp_group = get_pp_group()
    track_sequence_parallel = self.use_sequence_parallel_moe
    hidden_states_are_sp = track_sequence_parallel and not pp_group.is_first_rank
    if pp_group.is_first_rank:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided to DeepseekV2Model.forward")
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
        aux_hidden_states: list[torch.Tensor] = []
    else:
        assert intermediate_tensors is not None
        hidden_states = intermediate_tensors["hidden_states"]
        residual = intermediate_tensors["residual"]
        aux_hidden_states = self.collect_remote_aux_hidden_states(intermediate_tensors)

    llama_4_scaling_config = getattr(self.config, "llama_4_scaling", None)
    llama_4_scaling: torch.Tensor | None
    if llama_4_scaling_config is not None:
        llama_4_scaling = _get_llama_4_scaling(
            original_max_position_embeddings=llama_4_scaling_config["original_max_position_embeddings"],
            scaling_beta=llama_4_scaling_config["beta"],
            positions=positions,
        )
    else:
        llama_4_scaling = None

    if pp_group.is_first_rank:
        _capture_aux_hidden_state(self, aux_hidden_states, 0, hidden_states, residual, positions)
    for idx, layer in enumerate(
        islice(self.layers, self.start_layer, self.end_layer),
        start=self.start_layer,
    ):
        if track_sequence_parallel:
            if hidden_states_are_sp and not layer.use_sequence_parallel_moe:
                hidden_states, residual = _gather_sequence_parallel_states(
                    hidden_states, residual, positions.shape[0], self.hidden_size
                )
                hidden_states_are_sp = False
            hidden_states, residual = layer(
                positions, hidden_states, residual, llama_4_scaling, input_is_sequence_parallel=hidden_states_are_sp
            )
            hidden_states_are_sp = layer.use_sequence_parallel_moe
        else:
            hidden_states, residual = layer(positions, hidden_states, residual, llama_4_scaling)
        # A boundary state belongs to the stage producing it, including end_layer.
        _capture_aux_hidden_state(
            self,
            aux_hidden_states,
            idx + 1,
            hidden_states,
            residual,
            positions,
            hidden_states_are_sp if track_sequence_parallel else None,
        )

    if not pp_group.is_last_rank:
        if track_sequence_parallel and not hidden_states_are_sp:
            hidden_states = sequence_parallel_chunk(hidden_states)
            residual = sequence_parallel_chunk(residual)
        pp_output = IntermediateTensors({"hidden_states": hidden_states, "residual": residual})
        # vLLM's buffer-mutation check also sees names in traced-out branches.
        # Avoid leaving "update" in the forward's co_names for PP=1.
        pp_output = IntermediateTensors({**pp_output.tensors, **self.pack_local_aux_hidden_states(aux_hidden_states)})
        if self.send_pp_topk_indices:
            assert self.topk_indices_buffer is not None
            num_tokens = positions.shape[0]
            pp_transport.add_pp_transport_tensors(
                pp_output,
                PPTransportDataType.TOPK_INDICES,
                [self.topk_indices_buffer[:num_tokens]],
            )
        return pp_output

    if hidden_states_are_sp or (not track_sequence_parallel and hidden_states.shape[0] != positions.shape[0]):
        hidden_states, residual = _gather_sequence_parallel_states(
            hidden_states, residual, positions.shape[0], self.hidden_size
        )

    hidden_states, _ = self.norm(hidden_states, residual)
    if len(aux_hidden_states) > 0:
        return hidden_states, aux_hidden_states
    return hidden_states


DeepseekV2Model.forward = _patched_forward

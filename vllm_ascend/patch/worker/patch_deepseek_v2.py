from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn
from transformers import DeepseekV2Config, DeepseekV3Config
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mla import (
    MLAModules,
    MultiHeadLatentAttentionWrapper,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models import deepseek_v2 as deepseek_v2_module
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepSeekV2FusedQkvAProjLinear,
    DeepseekV2MLAAttention,
    DeepseekV2Model,
    Indexer,
    _get_llama_4_scaling,
    yarn_get_mscale,
)
from vllm.model_executor.models.interfaces import EagleModelMixin
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    extract_layer_index,
    sequence_parallel_chunk,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

from vllm_ascend.attention.context_parallel.common_cp import use_dcp_q_replicate
from vllm_ascend.distributed.pp_transport import pp_util as pp_transport
from vllm_ascend.distributed.pp_transport.pp_util import (
    PPTransportDataType,
    configure_pp_topk_transport,
)
from vllm_ascend.ops.linear import AscendDCPGroupColumnParallelLinear
from vllm_ascend.utils import is_mtp_layer, should_reuse_topk, vllm_version_is

if not vllm_version_is("0.36.0"):
    from vllm.config import ParallelGroup  # type: ignore[import-not-found]
    from vllm.distributed import get_tp_group  # type: ignore[import-not-found]


def _should_skip_indexer_init(
    config: DeepseekV2Config | DeepseekV3Config,
    prefix: str,
    skip_topk: bool,
) -> bool:
    if not skip_topk:
        return False

    layer_id = extract_layer_index(prefix)
    if is_mtp_layer(config, prefix):
        return False

    # GLM-5.2 describes checkpoint-level shared indexers explicitly. Runtime
    # IndexCache overrides on GLM-5.1 only skip top-k computation; its
    # checkpoint still contains an Indexer for every layer.
    indexer_types = getattr(config, "indexer_types", None)
    indexer_type = indexer_types[layer_id] if indexer_types is not None and layer_id < len(indexer_types) else None
    return isinstance(indexer_type, str) and indexer_type.lower() == "shared"


def _deepseek_v2_mla_attention_init(
    self,
    vllm_config: VllmConfig,
    config: DeepseekV2Config | DeepseekV3Config,
    hidden_size: int,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    q_lora_rank: int | None,
    kv_lora_rank: int,
    max_position_embeddings: int = 8192,
    cache_config: CacheConfig | None = None,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    topk_indices_buffer: torch.Tensor | None = None,
    input_size: int | None = None,
    reduce_results: bool = True,
    index_group_builder: SparseMLAIndexGroupBuilder | None = None,
    non_causal_multi_token_decode: bool = False,
) -> None:
    # Zero-argument super() is unavailable because this function is defined
    # outside the class and assigned to DeepseekV2MLAAttention.__init__.
    nn.Module.__init__(self)

    self.hidden_size = hidden_size
    self.qk_nope_head_dim = qk_nope_head_dim
    self.qk_rope_head_dim = qk_rope_head_dim
    self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    self.v_head_dim = v_head_dim

    self.q_lora_rank = q_lora_rank
    self.kv_lora_rank = kv_lora_rank

    self.num_heads = num_heads
    tp_size = get_tensor_model_parallel_world_size()
    assert num_heads % tp_size == 0
    self.num_local_heads = num_heads // tp_size

    self.scaling = self.qk_head_dim**-0.5
    self.max_position_embeddings = max_position_embeddings

    # Use input_size for projection input dimensions if provided,
    # otherwise default to hidden_size (used in Eagle3 Deepseek with MLA).
    proj_input_size = input_size if input_size is not None else self.hidden_size

    if self.q_lora_rank is not None:
        self.fused_qkv_a_proj = DeepSeekV2FusedQkvAProjLinear(
            proj_input_size,
            [
                self.q_lora_rank,
                self.kv_lora_rank + self.qk_rope_head_dim,
            ],
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
    else:
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            proj_input_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )

    if vllm_version_is("0.36.0"):
        dcp_q_replicate_enabled = use_dcp_q_replicate(vllm_config)
        q_proj_cls = AscendDCPGroupColumnParallelLinear if dcp_q_replicate_enabled else ColumnParallelLinear
        if self.q_lora_rank is not None:
            self.q_a_layernorm = RMSNorm(
                self.q_lora_rank,
                eps=config.rms_norm_eps,
            )
            self.q_b_proj = q_proj_cls(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
            )
        else:
            self.q_proj = q_proj_cls(
                proj_input_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
    else:
        q_group = get_tp_group(ParallelGroup.Q_PROJ)
        dcp_q_replicate_enabled = use_dcp_q_replicate(vllm_config)
        if dcp_q_replicate_enabled and q_group.world_size < tp_size:
            q_tp_rank, q_tp_size = q_group.rank_in_group, q_group.world_size
        else:
            q_tp_rank = q_tp_size = None
        if self.q_lora_rank is not None:
            self.q_a_layernorm = RMSNorm(
                self.q_lora_rank,
                eps=config.rms_norm_eps,
            )
            self.q_b_proj = ColumnParallelLinear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
                tp_rank=q_tp_rank,
                tp_size=q_tp_size,
            )
        else:
            self.q_proj = ColumnParallelLinear(
                proj_input_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
                tp_rank=q_tp_rank,
                tp_size=q_tp_size,
            )

    self.kv_a_layernorm = RMSNorm(
        self.kv_lora_rank,
        eps=config.rms_norm_eps,
    )

    self.kv_b_proj = ColumnParallelLinear(
        self.kv_lora_rank,
        self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        bias=False,
        quant_config=quant_config,
        prefix=f"{prefix}.kv_b_proj",
    )

    self.o_proj = RowParallelLinear(
        self.num_heads * self.v_head_dim,
        self.hidden_size,
        bias=False,
        reduce_results=reduce_results,
        quant_config=quant_config,
        prefix=f"{prefix}.o_proj",
    )

    if config.rope_parameters["rope_type"] != "default":
        config.rope_parameters["rope_type"] = (
            "deepseek_yarn"
            if config.rope_parameters.get(
                "apply_yarn_scaling",
                True,
            )
            else "deepseek_llama_scaling"
        )

    self.rotary_emb = get_rope(
        qk_rope_head_dim,
        max_position=max_position_embeddings,
        rope_parameters=config.rope_parameters,
        is_neox_style=False,
    )

    if config.rope_parameters["rope_type"] != "default" and config.rope_parameters["rope_type"] == "deepseek_yarn":
        mscale_all_dim = config.rope_parameters.get(
            "mscale_all_dim",
            False,
        )
        scaling_factor = config.rope_parameters["factor"]
        mscale = yarn_get_mscale(
            scaling_factor,
            float(mscale_all_dim),
        )
        self.scaling = self.scaling * mscale * mscale

    self.is_v32 = hasattr(config, "index_topk")

    # IndexCache config.
    #
    # skip_topk controls top-k reuse. Indexer initialization is skipped only
    # when the checkpoint marks this layer as sharing another layer's Indexer.
    layer_id = extract_layer_index(prefix)
    _skip_topk = should_reuse_topk(config, layer_id)

    # The skip pattern only governs backbone layers. MTP/nextn layers
    # (layer_id >= num_hidden_layers) must never start with skip_topk=True:
    # they compute their own indices at draft step 0 and toggle at runtime
    # via set_skip_topk (index_share_for_mtp_iteration). Matches upstream
    # deepseek_v2.py behavior.
    mtp_layer = is_mtp_layer(config, prefix)

    skip_indexer_init = _should_skip_indexer_init(config, prefix, _skip_topk)
    if self.is_v32 and not skip_indexer_init:
        self.indexer_rope_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=not getattr(
                config,
                "indexer_rope_interleave",
                False,
            ),
        )

        self.indexer = Indexer(
            vllm_config,
            config,
            hidden_size,
            q_lora_rank,
            quant_config,
            cache_config,
            topk_indices_buffer,
            f"{prefix}.indexer",
            is_inplace_rope=self.indexer_rope_emb.enabled(),
        )
    else:
        self.indexer_rope_emb = None
        self.indexer = None

    # Keep the shared model-level buffer reachable from every local layer so
    # the model can transport it when a PP boundary splits an IndexShare or
    # IndexCache group.
    self.topk_indices_buffer = topk_indices_buffer

    mla_modules = MLAModules(
        kv_a_layernorm=self.kv_a_layernorm,
        kv_b_proj=self.kv_b_proj,
        rotary_emb=self.rotary_emb,
        o_proj=self.o_proj,
        fused_qkv_a_proj=(self.fused_qkv_a_proj if self.q_lora_rank is not None else None),
        kv_a_proj_with_mqa=(self.kv_a_proj_with_mqa if self.q_lora_rank is None else None),
        q_a_layernorm=(self.q_a_layernorm if self.q_lora_rank is not None else None),
        q_b_proj=(self.q_b_proj if self.q_lora_rank is not None else None),
        q_proj=(self.q_proj if self.q_lora_rank is None else None),
        indexer=self.indexer,
        indexer_rotary_emb=self.indexer_rope_emb,
        is_sparse=self.is_v32,
        topk_indices_buffer=topk_indices_buffer,
        index_group_builder=index_group_builder,
    )

    self.mla_attn = MultiHeadLatentAttentionWrapper(
        self.hidden_size,
        self.num_local_heads,
        self.scaling,
        self.qk_nope_head_dim,
        self.qk_rope_head_dim,
        self.v_head_dim,
        self.q_lora_rank,
        self.kv_lora_rank,
        mla_modules,
        cache_config,
        quant_config,
        prefix,
        skip_topk=_skip_topk and not mtp_layer,
        non_causal_multi_token_decode=non_causal_multi_token_decode,
    )


DeepseekV2MLAAttention.__init__ = _deepseek_v2_mla_attention_init


_original_deepseek_v2_model_init = DeepseekV2Model.__init__


def _find_topk_indices_buffer(layers: Iterable[object]) -> torch.Tensor | None:
    for layer in layers:
        self_attn = getattr(layer, "self_attn", None)
        topk_indices_buffer = getattr(self_attn, "topk_indices_buffer", None)
        if topk_indices_buffer is not None:
            return topk_indices_buffer
    return None


def _patched_deepseek_v2_model_init(self, *args, **kwargs):
    _original_deepseek_v2_model_init(self, *args, **kwargs)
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

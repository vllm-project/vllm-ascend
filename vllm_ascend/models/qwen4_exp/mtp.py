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

"""Ascend wrapper for Qwen3.8-Flash-Next MTP."""

from collections.abc import Iterable
from copy import copy
from typing import TYPE_CHECKING, Any

import regex as re
import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.logger import logger
from vllm.models.qwen4_exp.amd import mtp as upstream_mtp
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import iter_rope_parameters

from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter, sp_shard

# Import the target wrapper first so the upstream decoder resolves Ascend QSA
# and HyperConnection components before the MTP module is initialized.
from .model import filter_skipped_qsa_scales
from .qsa import AscendQwen4ExpQSAAttention
from .recoverssm_config import QWEN4_MTP_ARCHITECTURES

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_states.interface import ModelState
    from vllm.v1.worker.utils import AttentionGroup

_MTP_LAYER_PREFIX = re.compile(r"^(?:model\.(?:language_model\.)?)?mtp\.layers\.(\d+)(?=\.)")


def _align_qwen4_exp_mtp_position_cache(vllm_config: VllmConfig) -> None:
    """Size Qwen4Exp's MTP RoPE cache for the target position space."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return

    draft_model_config = speculative_config.draft_model_config
    target_model_config = speculative_config.target_model_config
    if draft_model_config is None or target_model_config is None:
        return

    architectures = set(draft_model_config.architectures or ())
    if QWEN4_MTP_ARCHITECTURES.isdisjoint(architectures):
        return

    draft_text_config = draft_model_config.hf_text_config
    draft_max_position_embeddings = getattr(
        draft_text_config,
        "max_position_embeddings",
        None,
    )
    target_max_model_len = target_model_config.max_model_len
    if draft_max_position_embeddings is None or draft_max_position_embeddings >= target_max_model_len:
        return

    # Dict-style target HF overrides are not applied to the nested MTP draft.
    # Only grow Qwen4Exp's plain RoPE cache; copying target YaRN parameters would
    # change the draft's rotary frequencies rather than just its cache capacity.
    if not all(params.get("rope_type", "default") == "default" for params in iter_rope_parameters(draft_text_config)):
        return

    draft_text_config.max_position_embeddings = target_max_model_len
    draft_model_config.max_model_len = max(
        draft_model_config.max_model_len,
        target_max_model_len,
    )


def _remap_modelslim_mtp_layer_ids(
    quant_config: Any,
    mtp_start_layer_idx: int,
    num_mtp_layers: int,
) -> None:
    """Map checkpoint-local Qwen MTP layer ids to runtime layer ids.

    ModelSlim descriptions number the standalone draft layers from zero, while
    Qwen4Exp constructs them after the target layers. Keep this Qwen-specific
    namespace adaptation next to the model and match the same ``mtp.layers``
    strings used by the upstream weight loader.
    """
    quant_description = getattr(quant_config, "quant_description", None)
    if not isinstance(quant_description, dict):
        return

    def remap_name(name: str) -> str:
        match = _MTP_LAYER_PREFIX.match(name)
        if match is None:
            return name
        local_layer_idx = int(match.group(1))
        if local_layer_idx >= num_mtp_layers:
            return name
        runtime_layer_idx = mtp_start_layer_idx + local_layer_idx
        return _MTP_LAYER_PREFIX.sub(
            f"mtp.layers.{runtime_layer_idx}",
            name,
            count=1,
        )

    remapped: dict[str, Any] = {}
    for name, description in quant_description.items():
        new_name = remap_name(name)
        if new_name != name and new_name in quant_description:
            continue
        remapped[new_name] = description
    quant_config.quant_description = remapped
    refresh = getattr(quant_config, "_add_kvcache_quant_metadata", None)
    if callable(refresh):
        refresh()


_upstream_make_draft_vllm_config = upstream_mtp._make_draft_vllm_config


def _make_draft_vllm_config(
    vllm_config: VllmConfig,
    mtp_start_layer_idx: int,
    num_mtp_layers: int | None = None,
) -> VllmConfig:
    # Run before the Qwen4Exp MTP layers construct their rotary embeddings so
    # graph capture cannot retain an undersized cache.
    _align_qwen4_exp_mtp_position_cache(vllm_config)
    if getattr(vllm_config.cache_config, "use_replayssm", False) or getattr(
        vllm_config.cache_config, "use_kda_recoverssm", False
    ):
        # Qwen4 MTP has only QSA self-attention layers and no GDN/Mamba state.
        # Isolate target ReplaySSM flags before upstream replace(..., model_config=draft)
        # re-runs VllmConfig.validate_mamba_cached_kernel on the draft architecture.
        draft_cache_config = copy(vllm_config.cache_config)
        draft_cache_config.use_replayssm = False
        draft_cache_config.use_kda_recoverssm = False
        vllm_config = copy(vllm_config)
        vllm_config.cache_config = draft_cache_config
    if num_mtp_layers is None:
        draft_vllm_config = _upstream_make_draft_vllm_config(
            vllm_config,
            mtp_start_layer_idx,
        )
        num_mtp_layers = getattr(
            vllm_config.model_config.hf_text_config,
            "mtp_num_hidden_layers",
            1,
        )
    else:
        draft_vllm_config = _upstream_make_draft_vllm_config(
            vllm_config,
            mtp_start_layer_idx,
            num_mtp_layers,
        )
    _remap_modelslim_mtp_layer_ids(
        draft_vllm_config.quant_config,
        mtp_start_layer_idx,
        num_mtp_layers,
    )
    return draft_vllm_config


upstream_mtp._make_draft_vllm_config = _make_draft_vllm_config


class AscendQwen4ExpMultiTokenPredictor(upstream_mtp.Qwen4ExpMultiTokenPredictor):
    """Qwen4Exp predictor adapted to Ascend's local PP drafter layout."""

    _prefill_rows: torch.Tensor | None = None

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        """Bind the V2 speculator's device buffer, updated in place for each batch."""
        if self.num_mtp_layers != 1 or not get_pp_group().is_last_rank:
            return
        layer = self.layers[0]
        if layer.ple is not None or self.use_hc_sequence_parallel != layer.use_sequence_parallel:
            return
        # QSA's layer_type string differs between vLLM revisions.
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, AscendQwen4ExpQSAAttention) and attn.supports_mtp_prefill_rows():
            self._prefill_rows = rows

    def _forward_prefill_rows(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep full cache inputs, then run the rest of the single draft layer on request tails."""
        logger.info_once("Qwen4 MTP prefill is running QSA and MoE on request tails.", scope="process")
        layer = self.layers[0]
        sp = self.use_hc_sequence_parallel
        local = sp_shard(hidden_states) if sp else hidden_states
        _, block_input, injection = layer.attn_hyper_connection.mix(local)
        if sp:
            # QSA updates the cache for every token on each TP head shard.
            block_input = sp_all_gather(block_input)[: hidden_states.shape[0]]
            if injection is not None:
                injection = sp_all_gather(injection.contiguous())
        attn_out = layer.self_attn.forward_mtp_prefill(positions, block_input, rows)
        residual = hidden_states.index_select(0, rows)
        if injection is not None:
            injection = injection.index_select(0, rows)
        if sp:
            # Reshard in request order, including TP padding for odd batches.
            attn_out = sp_reduce_scatter(attn_out)
            residual = sp_shard(residual)
            if injection is not None:
                injection = sp_shard(injection)
        residual, block_input, injection = layer.mlp_hyper_connection.combine_and_mix(residual, attn_out, injection)
        mlp_out = layer.mlp(block_input, already_sequence_parallel=True) if sp else layer.mlp(block_input)
        multi, sample, _ = self.hyper_connection_mixer.combine_and_mix(residual, mlp_out, injection)
        if sp:
            packed = sp_all_gather(torch.cat((multi, sample), dim=-1))[: rows.shape[0]]
            multi, sample = packed.split((multi.shape[-1], self.hidden_size), dim=-1)
        # The speculator gathers these outputs with the original packed row indices.
        n = hidden_states.shape[0]
        return (
            sample.new_zeros((n, self.hidden_size)).index_copy_(0, rows, sample),
            multi.new_zeros(hidden_states.shape).index_copy_(0, rows, multi),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(filter_skipped_qsa_scales(self.layers, weights))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        hc_count = self.hc_count
        hidden_size = self.hidden_size
        # The draft is text-only; M-RoPE rows are identical for text tokens.
        if positions.ndim > 1:
            positions = positions[0]

        # The V2 speculator builds the complete local drafter on the last
        # target PP rank. Follow the upstream Qwen4Exp contract: the absence
        # of transported intermediates identifies that local drafter entry,
        # independently of the global target-model PP rank.
        if intermediate_tensors is None:
            assert hidden_states is not None
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
            inputs_embeds = self.fc_embedding(inputs_embeds)

            num_tokens = hidden_states.shape[0]
            hidden_states = hidden_states.view(num_tokens, hc_count, hidden_size)
            hidden_states = self.pre_fc_norm_hidden(hidden_states.flatten(-2)).view(num_tokens, hc_count, hidden_size)
            hidden_states = self.fc_hidden(hidden_states.reshape(-1, hidden_size)).view(
                num_tokens, hc_count, hidden_size
            )
            hidden_states = inputs_embeds.unsqueeze(-2) + hidden_states
            hidden_states = hidden_states.flatten(-2)
        else:
            hidden_states = intermediate_tensors["hidden_states"]

        current_step_idx = spec_step_idx % self.num_mtp_layers
        layer = self.layers[current_step_idx]
        if (
            not torch.compiler.is_compiling()
            and self._prefill_rows is not None
            and spec_step_idx == 0
            and intermediate_tensors is None
        ):
            rows = layer.self_attn.mtp_prefill_rows(self._prefill_rows, hidden_states.shape[0])
            if rows is not None:
                return self._forward_prefill_rows(hidden_states, positions, rows)
        # Match the upstream transport contract: the drafter boundary is
        # full-token, and HC SP owns the local shard independently of MoE SP.
        if self.use_hc_sequence_parallel:
            hidden_states = sp_shard(hidden_states)
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=None,
            prev_injection=None,
            positions=positions,
            input_ids=None,
            query_start_loc=None,
            ngram_context=None,
        )
        if not get_pp_group().is_last_rank:
            hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
            return IntermediateTensors({"hidden_states": hidden_states})

        multi_hidden, sample_hidden_states, _ = self.hyper_connection_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            full_num_tokens = positions.shape[-1]
            multi_hidden_size = multi_hidden.shape[-1]
            gathered_hidden = sp_all_gather(torch.cat((multi_hidden, sample_hidden_states), dim=-1))[:full_num_tokens]
            multi_hidden, sample_hidden_states = gathered_hidden.split((multi_hidden_size, hidden_size), dim=-1)
            multi_hidden = multi_hidden.contiguous()
            sample_hidden_states = sample_hidden_states.contiguous()
        return sample_hidden_states, multi_hidden


# Qwen4ExpMTP resolves this module global when constructing its predictor.
upstream_mtp.Qwen4ExpMultiTokenPredictor = AscendQwen4ExpMultiTokenPredictor


class AscendQwen4ExpMTP(upstream_mtp.Qwen4ExpMTP):
    """Qwen4Exp MTP model bound to the Ascend-patched decoder."""

    def configure_draft_decode_metadata_update(
        self,
        attn_groups: list[list["AttentionGroup"]],
        *,
        model_state: "ModelState",
        enabled: bool,
    ) -> bool:
        from .qsa import AscendQSAMetadataBuilder, AscendQSAStateMetadataBuilder

        groups = [group for cache_groups in attn_groups for group in cache_groups]
        builders = [group.get_metadata_builder() for group in groups if group.metadata_builders]
        main_builders = [builder for builder in builders if type(builder) is AscendQSAMetadataBuilder]
        indexer_builders = [builder for builder in builders if type(builder) is AscendQSAStateMetadataBuilder]
        adapter = getattr(model_state, "qsa_prepared_input_adapter", None)
        use_in_place_update = (
            enabled
            and adapter is not None
            and model_state.vllm_config.kv_transfer_config is None
            and model_state.vllm_config.attention_config.hisparse_config is None
            and bool(main_builders)
            and bool(indexer_builders)
            and len(main_builders) + len(indexer_builders) == len(groups)
            and all(builder.kv_cache_spec.dtype == torch.bfloat16 for builder in builders)
        )
        for builder in main_builders:
            builder.supports_draft_decode_metadata_update = use_in_place_update
        for builder in indexer_builders:
            builder.configure_draft_decode_metadata_update(use_in_place_update)
        self._draft_qsa_input_adapter = adapter if use_in_place_update else None
        if use_in_place_update:
            logger.info("Qwen4 MTP uses in-place QSA draft decode metadata updates.")
        return use_in_place_update

    def prepare_draft_decode_metadata(self, attn_metadata: dict[str, Any]) -> None:
        # The fused loop has advanced the lengths and refreshed the indexer.
        # Recompute the operator schedules before this step consumes them.
        assert self._draft_qsa_input_adapter is not None
        full_graph = any(
            getattr(metadata, "qsa_graph_query_offsets", None) is not None for metadata in attn_metadata.values()
        )
        self._draft_qsa_input_adapter.prepare_attention_metadata(attn_metadata, full_graph=full_graph)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        cache_config = self.vllm_config.cache_config
        if cache_config.cache_dtype == "mxfp8" and cache_config.kv_cache_dtype_skip_layers:
            # The checkpoint numbers MTP layers locally. Use the constructed
            # layer's dtype, which already accounts for global skip-layer IDs.
            skipped_scales = {
                f"model.layers.{idx}.self_attn.{suffix}"
                for idx, layer in enumerate(self.model.layers)
                if layer.self_attn.kv_cache_dtype == "auto"
                for suffix in ("fa_v.scale", "attn.v_cache_scale")
            }
            if skipped_scales:
                weights = (
                    (name, tensor)
                    for name, tensor in weights
                    if not name.endswith((".fa_v.scale", ".attn.v_cache_scale"))
                    or upstream_mtp._remap_mtp_weight_name(name) not in skipped_scales
                )
        return super().load_weights(weights)

    def process_weights_after_loading(self) -> None:
        from .hc_fused import prepare_model_textgr_weights

        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del multimodal_embeddings, is_multimodal
        return self.model.embed_input_ids(input_ids)


__all__ = ["AscendQwen4ExpMTP", "AscendQwen4ExpMultiTokenPredictor"]

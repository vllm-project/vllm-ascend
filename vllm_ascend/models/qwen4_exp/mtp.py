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
from typing import Any

import regex as re
import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tp_group, tensor_model_parallel_all_gather
from vllm.logger import logger
from vllm.models.qwen4_exp.amd import mtp as upstream_mtp
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import iter_rope_parameters
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter, sp_shard
from vllm_ascend.ops.triton.qwen4_exp import mtp_sampling as _mtp_sampling  # noqa: F401
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode

# Import the target wrapper first so the upstream decoder resolves Ascend QSA
# and HyperConnection components before the MTP module is initialized.
from .model import _prepare_lm_head_nz, _try_fused_vocab_embedding, filter_skipped_qsa_scales
from .qsa import AscendQwen4ExpQSAAttention
from .recoverssm_config import QWEN4_MTP_ARCHITECTURES

_MTP_LAYER_PREFIX = re.compile(r"^(?:model\.(?:language_model\.)?)?mtp\.layers\.(\d+)(?=\.)")


def _mtp_entry_all_to_all_comm(recv_buf: torch.Tensor, send_buf: torch.Tensor) -> None:
    dist.all_to_all_single(recv_buf, send_buf, group=get_tp_group().device_group)


def _mtp_entry_all_to_all_impl(local_combined: torch.Tensor, tp_size: int) -> torch.Tensor:
    num_tokens, hc_count, local_hidden = local_combined.shape
    if num_tokens == 0:
        return local_combined.new_empty((0, hc_count * tp_size * local_hidden))
    # Graph replay can run the traced collective with an unaligned token count.
    # Pad inside the custom op, matching the token layout of sp_shard.
    sp_pad = (-num_tokens) % tp_size
    if sp_pad:
        local_combined = F.pad(local_combined, (0, 0, 0, 0, 0, sp_pad))
    chunk = (num_tokens + sp_pad) // tp_size
    send_buf = local_combined.contiguous().view(tp_size, chunk, hc_count, local_hidden)
    recv_buf = torch.empty_like(send_buf)
    _mtp_entry_all_to_all_comm(recv_buf, send_buf)
    return recv_buf.permute(1, 2, 0, 3).reshape(chunk, hc_count * tp_size * local_hidden)


def _mtp_entry_all_to_all_fake(local_combined: torch.Tensor, tp_size: int) -> torch.Tensor:
    num_tokens, hc_count, local_hidden = local_combined.shape
    return torch.empty(
        ((num_tokens + tp_size - 1) // tp_size, hc_count * tp_size * local_hidden),
        dtype=local_combined.dtype,
        device=local_combined.device,
    )


direct_register_custom_op(
    op_name="ascend_qwen4_exp_mtp_entry_all_to_all",
    op_func=_mtp_entry_all_to_all_impl,
    fake_impl=_mtp_entry_all_to_all_fake,
    mutates_args=[],
)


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

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Direct quant_method.apply bypasses LoRA linear wrappers.
        self._fuse_mtp_entry = vllm_config.lora_config is None

    def _can_fuse_entry_projections(self) -> bool:
        if not self._fuse_mtp_entry:
            return False
        tp_size = getattr(self.fc_embedding, "tp_size", 1)
        return tp_size > 1 and all(
            getattr(layer, "tp_size", 1) == tp_size
            and getattr(layer, "gather_output", False)
            and getattr(layer, "bias", None) is None
            and getattr(layer, "custom_op", None) is None
            and getattr(layer, "quant_method", None) is not None
            for layer in (self.fc_embedding, self.fc_hidden)
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._fuse_mtp_entry:
            output = _try_fused_vocab_embedding(self.embed_tokens, input_ids)
            if output is not None:
                return output
        return super().embed_input_ids(input_ids)

    def _forward_entry_projections(
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor, *, keep_full_tokens: bool = False
    ) -> torch.Tensor:
        """Project full-token inputs and return the layout required by the HC layer."""
        shard_output = self.use_hc_sequence_parallel and not keep_full_tokens
        fused = self._can_fuse_entry_projections()
        num_tokens = hidden_states.shape[0]
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states.reshape(num_tokens, self.hc_count * self.hidden_size))
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        if fused:
            # Add matching columns on each rank before communicating the result.
            emb = self.fc_embedding.quant_method.apply(self.fc_embedding, inputs_embeds, bias=None)
            hidden = self.fc_hidden.quant_method.apply(self.fc_hidden, hidden_states, bias=None)
        else:
            emb = self.fc_embedding(inputs_embeds)
            hidden = self.fc_hidden(hidden_states)
        combined = emb.unsqueeze(1) + hidden.view(num_tokens, self.hc_count, emb.shape[-1])
        if fused:
            if shard_output and getattr(get_tp_group(), "device_group", None) is not None:
                return torch.ops.vllm.ascend_qwen4_exp_mtp_entry_all_to_all(combined, self.fc_embedding.tp_size)
            combined = tensor_model_parallel_all_gather(combined, dim=-1)
        hidden_states = combined.flatten(-2)
        return sp_shard(hidden_states) if shard_output else hidden_states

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
            if not torch.compiler.is_compiling() and self._prefill_rows is not None and spec_step_idx == 0:
                rows = self.layers[0].self_attn.mtp_prefill_rows(self._prefill_rows, hidden_states.shape[0])
                if rows is not None:
                    # Prefill indexes global rows and owns the HC sequence split.
                    full = self._forward_entry_projections(inputs_embeds, hidden_states, keep_full_tokens=True)
                    return self._forward_prefill_rows(full, positions, rows)
            hidden_states = self._forward_entry_projections(inputs_embeds, hidden_states)
        else:
            hidden_states = intermediate_tensors["hidden_states"]
            if self.use_hc_sequence_parallel:
                hidden_states = sp_shard(hidden_states)

        current_step_idx = spec_step_idx % self.num_mtp_layers
        layer = self.layers[current_step_idx]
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

    @property
    def prefers_local_argmax_reduction(self) -> bool:
        return getattr(self.lm_head, "parallel_mode", None) is VocabParallelMode.STANDARD

    def get_top_tokens(self, hidden_states: torch.Tensor, spec_step_idx: int = 0) -> torch.Tensor:
        """Greedy Qwen draft token IDs using the standard TP vocabulary shards."""
        del spec_step_idx
        if not self.prefers_local_argmax_reduction:
            logits = self.compute_logits(hidden_states)
            assert logits is not None
            return greedy_argmax(logits)
        lm_head = self.lm_head
        processor = self.logits_processor
        if processor.scale <= 0:
            raise ValueError("Local argmax requires positive logit scaling")
        rows = hidden_states.shape[0]
        if rows == 0:
            return torch.empty((0,), dtype=torch.int64, device=hidden_states.device)

        logits = processor(lm_head, hidden_states, skip_gather=True)
        assert logits is not None
        processor._mask_outside_vocab(logits, lm_head)

        # Match the full-vocabulary draft sampler before discarding any local candidates.
        local_max_indices = greedy_argmax(logits)
        vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
        tp_size = int(lm_head.tp_size)
        if tp_size <= 1:
            return local_max_indices + vocab_start

        local_pair = torch.ops.vllm.ascend_pack_local_argmax_pair(logits, local_max_indices, vocab_start)
        gathered = get_tp_group().all_gather(local_pair, dim=0)
        return torch.ops.vllm.ascend_reduce_tp_argmax_pairs(gathered, tp_size)

    def process_weights_after_loading(self) -> None:
        # Keep entry projection weights in ND so both FP16 and BF16 use the
        # baseline matmul path at decode shapes such as M=80.
        from .hc_fused import prepare_model_textgr_weights

        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        _prepare_lm_head_nz(self)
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

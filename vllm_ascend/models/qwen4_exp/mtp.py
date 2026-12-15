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
from typing import Any

import regex as re
import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.models.qwen4_exp.amd import mtp as upstream_mtp
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import iter_rope_parameters
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm_ascend.ops.triton.qwen4_exp import mtp_embedding as _mtp_embedding  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp import mtp_sampling as _mtp_sampling  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    gather_mtp_step0_rows,
    tp_gather_transpose_grouped_gemma_rmsnorm,
)
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.utils import vllm_version_is

# Import the target wrapper first so the upstream decoder resolves Ascend QSA
# and HyperConnection components before the MTP module is initialized.
from . import model as _model  # noqa: F401
from .capabilities import use_fused_mtp_entry, use_mtp_local_argmax
from .model import prepare_qwen4_exp_lm_head_nz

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
    if "Qwen4ExpMTP" not in architectures:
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


def _align_draft_rope_with_target(vllm_config: VllmConfig) -> None:
    """Keep the v0.34.0 Qwen4Exp MTP draft on the target's RoPE contract.

    vLLM rebuilds the draft ``ModelConfig`` without propagating the target's
    ``language_model_only`` option. By this point the target has already had
    M-RoPE removed, so mirror that canonical transformation onto the draft.
    """
    if not vllm_version_is("0.34.0"):
        # vLLM #69882 keeps M-RoPE to match the multimodal QSA cache layout.
        return
    from vllm.model_executor.models.config import _strip_qwen4_exp_mrope

    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.draft_model_config is None:
        return

    target_model_config = getattr(speculative_config, "target_model_config", None)
    if target_model_config is None:
        target_model_config = vllm_config.model_config
    draft_model_config = speculative_config.draft_model_config
    if (
        getattr(target_model_config, "uses_mrope", None) is False
        and getattr(draft_model_config, "uses_mrope", None) is True
    ):
        _strip_qwen4_exp_mrope(draft_model_config)


def _make_draft_vllm_config(
    vllm_config: VllmConfig,
    mtp_start_layer_idx: int,
    num_mtp_layers: int | None = None,
) -> VllmConfig:
    # Align the speculator-owned config before upstream derives the runtime
    # draft config and its QSA cache specs from it.
    _align_draft_rope_with_target(vllm_config)
    # Run before the Qwen4Exp MTP layers construct their rotary embeddings so
    # graph capture cannot retain an undersized cache.
    _align_qwen4_exp_mtp_position_cache(vllm_config)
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

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Direct quant_method.apply bypasses LoRA linear wrappers.
        self._fuse_mtp_entry = vllm_config.lora_config is None and use_fused_mtp_entry()

    def _can_fuse_entry_all_gather(self) -> bool:
        if not self._fuse_mtp_entry:
            return False
        fc_emb = getattr(self, "fc_embedding", None)
        fc_hid = getattr(self, "fc_hidden", None)
        if fc_emb is None or fc_hid is None:
            return False
        tp_size = getattr(fc_emb, "tp_size", 1)
        return (
            tp_size > 1
            and getattr(fc_hid, "tp_size", 1) == tp_size
            and bool(getattr(fc_emb, "gather_output", False))
            and bool(getattr(fc_hid, "gather_output", False))
            and getattr(fc_emb, "bias", None) is None
            and getattr(fc_hid, "bias", None) is None
            and getattr(fc_emb, "custom_op", None) is None
            and getattr(fc_hid, "custom_op", None) is None
            and getattr(fc_emb, "quant_method", None) is not None
            and getattr(fc_hid, "quant_method", None) is not None
        )

    def _can_fuse_vocab_embedding(self) -> bool:
        if not self._fuse_mtp_entry:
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

    def _can_fuse_entry_all_to_all(self) -> bool:
        if not self._can_fuse_entry_all_gather():
            return False
        tp_group = get_tp_group()
        return getattr(tp_group, "device_group", None) is not None

    def _forward_entry_projections(
        self,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        shard_for_hc_sp: bool = False,
    ) -> torch.Tensor:
        hc_count = self.hc_count
        hidden_size = self.hidden_size
        num_tokens = hidden_states.shape[0]
        if self._can_fuse_entry_all_gather():
            normed_emb = self.pre_fc_norm_embedding(inputs_embeds)
            emb_local = self.fc_embedding.quant_method.apply(self.fc_embedding, normed_emb, bias=None)
            normed_hid = self.pre_fc_norm_hidden(hidden_states.reshape(num_tokens, hc_count * hidden_size))
            hid_local = self.fc_hidden.quant_method.apply(
                self.fc_hidden,
                normed_hid.reshape(num_tokens * hc_count, hidden_size),
                bias=None,
            ).view(num_tokens, hc_count, emb_local.shape[-1])
            # AllGather along shard columns is linear with respect to elementwise
            # addition: AG(E_r) + AG(H_{r,b}) == AG(E_r + H_{r,b}) (0 ULP exact).
            local_combined = emb_local.unsqueeze(1) + hid_local
            if shard_for_hc_sp:
                tp_size = int(self.fc_embedding.tp_size)
                return torch.ops.vllm.ascend_qwen4_exp_mtp_entry_all_to_all(local_combined, tp_size)
            gathered = tensor_model_parallel_all_gather(local_combined, dim=-1)
            return gathered.flatten(-2)

        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        inputs_embeds = self.fc_embedding(inputs_embeds)
        hidden_states = hidden_states.view(num_tokens, hc_count, hidden_size)
        hidden_states = self.pre_fc_norm_hidden(hidden_states.flatten(-2)).view(num_tokens, hc_count, hidden_size)
        hidden_states = self.fc_hidden(hidden_states.reshape(-1, hidden_size)).view(num_tokens, hc_count, hidden_size)
        hidden_states = inputs_embeds.unsqueeze(-2) + hidden_states
        return hidden_states.flatten(-2)

    def _can_fuse_entry_transpose_norm(self, attn_hc, hidden_states: torch.Tensor) -> bool:
        if not self._can_fuse_entry_all_gather() or self.use_hc_sequence_parallel:
            return False
        tp_size = int(self.fc_embedding.tp_size)
        if tp_size <= 1 or self.hidden_size % tp_size != 0:
            return False
        local_dim = self.hidden_size // tp_size
        if local_dim <= 0 or (local_dim & (local_dim - 1)) != 0 or local_dim > 2048:
            return False
        return (
            callable(getattr(attn_hc, "mix_textgr_decomposed", None))
            and getattr(attn_hc, "_textgr_enabled", False)
            and getattr(attn_hc, "_textgr_nz_down", None) is not None
            and getattr(attn_hc, "_textgr_nz_up", None) is not None
            and getattr(attn_hc, "_textgr_gamma", None) is not None
            and hidden_states.dtype == torch.bfloat16
        )

    def _forward_entry_fused_norm(
        self,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_hc,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hc_count = self.hc_count
        hidden_size = self.hidden_size
        num_tokens = hidden_states.shape[0]
        tp_size = int(self.fc_embedding.tp_size)
        normed_emb = self.pre_fc_norm_embedding(inputs_embeds)
        emb_local = self.fc_embedding.quant_method.apply(self.fc_embedding, normed_emb, bias=None)
        normed_hid = self.pre_fc_norm_hidden(hidden_states.reshape(num_tokens, hc_count * hidden_size))
        hid_local = self.fc_hidden.quant_method.apply(
            self.fc_hidden,
            normed_hid.reshape(num_tokens * hc_count, hidden_size),
            bias=None,
        ).view(num_tokens, hc_count, emb_local.shape[-1])
        local_combined = emb_local.unsqueeze(1) + hid_local
        gathered_tp = get_tp_group().all_gather(local_combined, dim=0)
        return tp_gather_transpose_grouped_gemma_rmsnorm(
            gathered_tp,
            attn_hc._textgr_gamma,
            float(attn_hc.config.rms_norm_eps),
            int(hc_count),
            tp_size,
        )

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

        current_step_idx = spec_step_idx % self.num_mtp_layers
        layer = self.layers[current_step_idx]
        attn_hc = layer.attn_hyper_connection

        # The V2 speculator builds the complete local drafter on the last
        # target PP rank. Follow the upstream Qwen4Exp contract: the absence
        # of transported intermediates identifies that local drafter entry,
        # independently of the global target-model PP rank.
        already_sp_sharded = False
        pre_normalized = None
        if intermediate_tensors is None:
            assert hidden_states is not None
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            use_entry_a2a = self.use_hc_sequence_parallel and self._can_fuse_entry_all_to_all()
            if self._can_fuse_entry_transpose_norm(attn_hc, hidden_states):
                hidden_states, pre_normalized = self._forward_entry_fused_norm(inputs_embeds, hidden_states, attn_hc)
            else:
                hidden_states = self._forward_entry_projections(
                    inputs_embeds,
                    hidden_states,
                    shard_for_hc_sp=use_entry_a2a,
                )
                already_sp_sharded = use_entry_a2a
        else:
            hidden_states = intermediate_tensors["hidden_states"]

        # Match the upstream transport contract: the drafter boundary is
        # full-token, and HC SP owns the local shard independently of MoE SP.
        if self.use_hc_sequence_parallel and not already_sp_sharded:
            hidden_states = sp_shard(hidden_states)

        use_step0_slice = False
        early_slice_idx = None
        if not torch.compiler.is_compiling():
            early_slice_idx = getattr(self, "_step0_early_slice_indices", None)
            use_step0_slice = (
                early_slice_idx is not None
                and self.num_mtp_layers == 1
                and not self.use_hc_sequence_parallel
                and not getattr(layer, "use_sequence_parallel", False)
                and getattr(layer, "ple", None) is None
                and get_pp_group().is_last_rank
                and early_slice_idx.shape[0] < hidden_states.shape[0]
            )
        if pre_normalized is not None or use_step0_slice:
            if pre_normalized is not None:
                hidden_states, block_input, injection = attn_hc.mix_textgr_decomposed(
                    hidden_states,
                    use_nz=True,
                    normalized=pre_normalized,
                    fuse_down_activation=True,
                )
            else:
                hidden_states, block_input, injection = attn_hc.mix(hidden_states)
            attn_out = layer.self_attn(hidden_states=block_input, positions=positions)
            if use_step0_slice:
                assert early_slice_idx is not None
                hidden_states, attn_out, injection = gather_mtp_step0_rows(
                    hidden_states, attn_out, injection, early_slice_idx
                )
            hidden_states, block_input, injection = layer.mlp_hyper_connection.combine_and_mix(
                hidden_states, attn_out, injection
            )
            if use_step0_slice:
                from vllm_ascend.ascend_forward_context import _EXTRA_CTX

                new_n = int(block_input.shape[0])
                prev_padded = _EXTRA_CTX.padded_num_tokens
                prev_mc2_mask = _EXTRA_CTX.mc2_mask
                _EXTRA_CTX.padded_num_tokens = new_n
                if prev_mc2_mask is not None and prev_mc2_mask.shape[0] >= new_n:
                    _EXTRA_CTX.mc2_mask = prev_mc2_mask[:new_n]
                try:
                    block_output = layer.mlp(block_input)
                finally:
                    _EXTRA_CTX.padded_num_tokens = prev_padded
                    _EXTRA_CTX.mc2_mask = prev_mc2_mask
            else:
                block_output = layer.mlp(block_input)
        else:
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
            if getattr(self, "_skip_multi_hidden_gather", False):
                sample_hidden_states = sp_all_gather(sample_hidden_states)[:full_num_tokens].contiguous()
                return sample_hidden_states, multi_hidden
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

    supports_step0_early_slice = True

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
        # Keep entry projection weights in ND so both FP16 and BF16 use the
        # baseline matmul path at decode shapes such as M=80.
        from .hc_fused import prepare_model_textgr_weights

        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)
        prepare_qwen4_exp_lm_head_nz(self)
        # Pre-materialize rotary caches on the layer device/dtype so MTP FULL
        # ACLGraph capture never allocates a temporary rotary workspace.
        for layer in getattr(self.model, "layers", ()):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            ref_param = getattr(getattr(attn, "q_norm", None), "weight", None)
            target_device = ref_param.device if isinstance(ref_param, torch.Tensor) else None
            target_dtype = (
                ref_param.dtype
                if isinstance(ref_param, torch.Tensor) and ref_param.is_floating_point()
                else torch.bfloat16
            )
            for owner in (attn, getattr(attn, "indexer", None)):
                rotary = getattr(owner, "rotary_emb", None)
                cache = getattr(rotary, "cos_sin_cache", None)
                if isinstance(cache, torch.Tensor):
                    dst_device = target_device or cache.device
                    if cache.device != dst_device or cache.dtype != target_dtype or not cache.is_contiguous():
                        rotary.cos_sin_cache = cache.to(device=dst_device, dtype=target_dtype).contiguous()

    def _get_mtp_meta_stream_and_scratch(
        self,
        device: torch.device,
        num_kv_heads: int,
        rows: int,
        max_groups: int,
    ):
        meta_stream = getattr(self, "_mtp_meta_stream", None)
        if meta_stream is None:
            meta_stream = torch.npu.Stream(device=device)
            self._mtp_meta_stream = meta_stream
        cache = getattr(self, "_mtp_gbsa_scratch", None)
        if cache is None:
            cache = {}
            self._mtp_gbsa_scratch = cache
        key = (device, num_kv_heads, max_groups)
        entry = cache.get(key)
        cap_rows = max(rows, 256 if entry is None else int(entry["visible"].shape[0]))
        if entry is None or int(entry["visible"].shape[0]) < rows:
            entry = {
                "visible": torch.empty((cap_rows,), dtype=torch.int32, device=device),
                "sparse_count_flat": torch.empty((num_kv_heads * cap_rows,), dtype=torch.int32, device=device),
                "sparse_idx_flat": torch.zeros(
                    (num_kv_heads * cap_rows * max_groups,), dtype=torch.int32, device=device
                ),
                "cu_q": torch.arange(cap_rows + 1, dtype=torch.int64, device=device),
            }
            cache[key] = entry
        visible = entry["visible"][:rows]
        sparse_count = entry["sparse_count_flat"][: num_kv_heads * rows].view(num_kv_heads, rows)
        sparse_idx = entry["sparse_idx_flat"][: num_kv_heads * rows * max_groups].view(num_kv_heads, rows, max_groups)
        cu_q = entry["cu_q"][: rows + 1]
        return meta_stream, visible, sparse_count, sparse_idx, cu_q

    def launch_async_qsa_metadata(self, attn_metadata: dict[str, Any] | None, spec_step_idx: int | torch.Tensor = 0):
        """Overlap Step 1/2 AI_CPU LI & GBSA metadata generation with MTP entry/HC/QKV."""
        if not isinstance(attn_metadata, dict):
            return None
        layers = getattr(self.model, "layers", ())
        if not layers:
            return None
        num_mtp_layers = int(getattr(self.model, "num_mtp_layers", len(layers)))
        if num_mtp_layers <= 0:
            return None
        if num_mtp_layers == 1:
            layer = layers[0]
        elif isinstance(spec_step_idx, int) and not isinstance(spec_step_idx, bool):
            layer = layers[spec_step_idx % num_mtp_layers]
        else:
            # Avoid device-to-host scalar sync on tensor step indices (e.g.
            # current_draft_step during ACL graph capture).
            return None
        attn = getattr(layer, "self_attn", None)
        if (
            attn is None
            or not hasattr(attn, "indexer")
            or getattr(attn, "hisparse_cache", None) is not None
            or getattr(attn.indexer, "skip_topk", False)
        ):
            return None

        from .c8_formats import QSAIndexerFormat, QSAKVCacheFormat, layer_kv_format

        if (
            layer_kv_format(attn) is not QSAKVCacheFormat.BF16
            or getattr(attn.indexer, "qsa_indexer_format", QSAIndexerFormat.BF16) is not QSAIndexerFormat.BF16
        ):
            return None
        kv_cache = getattr(attn, "kv_cache", None)
        if not isinstance(kv_cache, tuple) or not kv_cache or not all(c.numel() for c in kv_cache):
            return None
        main_meta = attn_metadata.get(attn.layer_name)
        raw_meta = attn_metadata.get(attn.indexer.raw_key_cache.prefix)
        comp_meta = attn_metadata.get(attn.indexer.compressed_key_cache.prefix)
        if main_meta is None or raw_meta is None or comp_meta is None:
            return None
        if (
            getattr(comp_meta, "qsa_lightning_v2_metadata", None) is not None
            or getattr(main_meta, "qsa_gbsa_metadata", None) is not None
            or getattr(main_meta, "qsa_request_plan", None) is not None
            or getattr(raw_meta, "pcp_context", None) is not None
        ):
            return None
        rows = int(getattr(main_meta, "num_actual_tokens", 0))
        requests = int(comp_meta.seq_lens.shape[0])
        comp_lengths = getattr(comp_meta, "qsa_compressed_lengths", None)
        res_lengths = getattr(comp_meta, "qsa_residual_lengths", None)
        cu_seqlens_q = getattr(comp_meta, "qsa_cu_seqlens_q", None)
        prepared_rows = int(getattr(comp_meta, "qsa_num_live_tokens", -1))
        if (
            rows <= 0
            or rows != requests
            or rows != prepared_rows
            or int(getattr(main_meta, "max_query_len", 1)) != 1
            or comp_lengths is None
            or res_lengths is None
            or cu_seqlens_q is None
        ):
            return None
        device = comp_meta.seq_lens.device
        if getattr(torch, "npu", None) is None or device.type != "npu":
            return None
        is_capturing = getattr(torch.npu, "is_current_stream_capturing", None)
        if callable(is_capturing) and is_capturing() and getattr(self, "_mtp_meta_stream", None) is None:
            return None

        import cann_ops_transformer  # noqa: F401

        from vllm_ascend.models.qwen4_exp.gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, resolve_qsa_kv_layout
        from vllm_ascend.ops.gbsa import generic_block_sparse_attention_metadata
        from vllm_ascend.ops.triton.qwen4_exp.qsa_metadata import prepare_gbsa_visible_and_counts

        num_kv_heads, layout_kv = resolve_qsa_kv_layout(kv_cache[0])
        compress_ratio = int(attn.indexer.compress_ratio)
        max_groups = int(attn.indexer.token_topk // compress_ratio)
        meta_stream, visible, sparse_count, sparse_idx, cu_q = self._get_mtp_meta_stream_and_scratch(
            device, num_kv_heads, rows, max_groups
        )
        cu_q_req = getattr(main_meta, "qsa_request_cu_q", None)
        cu_q_arg = cu_q_req if cu_q_req is not None else cu_q
        kv_lengths = raw_meta.seq_lens if cu_q_req is not None else visible
        main_stream = torch.npu.current_stream()
        start_evt = main_stream.record_event()
        with torch.npu.stream(meta_stream):
            meta_stream.wait_event(start_evt)
            li_meta = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                int(attn.indexer.index_n_heads),
                1,
                int(attn.indexer.index_head_dim),
                max_groups,
                batch_size=requests,
                cu_seqlens_q=cu_seqlens_q[: requests + 1],
                seqused_k=comp_lengths[:requests],
                cmp_residual_k=res_lengths[:requests],
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=compress_ratio,
            )
            li_evt = meta_stream.record_event()
            prepare_gbsa_visible_and_counts(
                raw_meta.logical_positions[:rows],
                raw_meta.seq_lens,
                raw_meta.token_to_req[:rows],
                visible,
                sparse_count,
                rows=rows,
                max_groups=max_groups,
                compress_ratio=GBSA_COMPRESS_RATIO,
                num_kv_heads=num_kv_heads,
            )
            gbsa_meta = generic_block_sparse_attention_metadata(
                sparse_idx,
                sparse_count,
                int(attn.num_heads),
                num_kv_heads,
                int(attn.head_dim),
                [1, GBSA_COMPRESS_RATIO],
                max_seqlen_q=1,
                max_seqlen_kv=int(main_meta.block_table.shape[1] * GBSA_PAGE_SIZE),
                cu_seqlens_q=cu_q_arg,
                seqused_kv=kv_lengths,
                layout_q="TND",
                layout_kv=layout_kv,
                layout_sparse_pattern=4,
                mask_mode=1,
                quant_mode=0,
                softmax_precision=0,
                residual_block_mode=1,
                is_consistent_topk=False,
            )
            gbsa_evt = meta_stream.record_event()
        comp_meta._async_li_meta = (li_meta, li_evt)
        main_meta._async_gbsa_meta = (gbsa_meta, gbsa_evt)
        return (comp_meta, main_meta, li_evt, gbsa_evt)

    @property
    def prefers_local_argmax_reduction(self) -> bool:
        return use_mtp_local_argmax() and self.lm_head.parallel_mode is VocabParallelMode.STANDARD

    def get_top_tokens(self, hidden_states: torch.Tensor, spec_step_idx: int = 0) -> torch.Tensor:
        """Greedy Qwen draft token IDs using the standard TP vocabulary shards."""
        del spec_step_idx
        lm_head = self.lm_head
        processor = self.logits_processor
        if lm_head.parallel_mode is not VocabParallelMode.STANDARD:
            logits = self.compute_logits(hidden_states)
            assert logits is not None
            return logits.argmax(dim=-1)
        if processor.scale <= 0:
            raise ValueError("Local argmax requires positive logit scaling")
        rows = hidden_states.shape[0]
        if rows == 0:
            return torch.empty((0,), dtype=torch.int64, device=hidden_states.device)

        logits = processor._apply_head(lm_head, hidden_states, None)
        if processor.soft_cap is not None:
            logits = torch.tanh(logits / processor.soft_cap) * processor.soft_cap
        if processor.scale != 1.0:
            logits = logits * processor.scale
        processor._mask_outside_vocab(logits, lm_head)

        # Use torch.argmax (ArgMaxV2 on AIV, deterministic lowest-index tie-break)
        # + fused int32 pair packing and dim=0 AllGather (zero transpose).
        local_max_indices = torch.argmax(logits, dim=-1)
        if local_max_indices.dtype != torch.int64:
            local_max_indices = local_max_indices.to(torch.int64)
        vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
        tp_size = int(lm_head.tp_size)
        if tp_size <= 1:
            return local_max_indices + vocab_start

        local_pair = torch.ops.vllm.ascend_pack_local_argmax_pair(logits, local_max_indices, vocab_start)
        gathered = get_tp_group().all_gather(local_pair, dim=0)
        return torch.ops.vllm.ascend_reduce_tp_argmax_pairs(gathered, tp_size)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del multimodal_embeddings, is_multimodal
        return self.model.embed_input_ids(input_ids)


__all__ = ["AscendQwen4ExpMTP", "AscendQwen4ExpMultiTokenPredictor"]

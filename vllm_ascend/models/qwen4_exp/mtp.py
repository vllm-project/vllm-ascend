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
import torch_npu
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.logger import logger
from vllm.models.qwen4_exp.amd import mtp as upstream_mtp
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import iter_rope_parameters
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

# Import the target wrapper first so the upstream decoder resolves Ascend QSA
# and HyperConnection components before the MTP module is initialized.
from .model import filter_skipped_qsa_scales
from .recoverssm_config import QWEN4_MTP_ARCHITECTURES

_MTP_LAYER_PREFIX = re.compile(r"^(?:model\.(?:language_model\.)?)?mtp\.layers\.(\d+)(?=\.)")
_MTP_LM_HEAD_QUANT_CHUNK_ROWS = 32768


def _qwen4_exp_mtp_w8a8_lm_head_impl(
    hidden_states: torch.Tensor,
    weight_i8_nz: torch.Tensor,
    scale_f32: torch.Tensor,
) -> torch.Tensor:
    qx, xs = torch_npu.npu_dynamic_quant(hidden_states)
    return torch_npu.npu_quant_matmul(
        qx,
        weight_i8_nz,
        scale_f32,
        pertoken_scale=xs,
        output_dtype=torch.bfloat16,
    )


def _qwen4_exp_mtp_w8a8_lm_head_fake(
    hidden_states: torch.Tensor,
    weight_i8_nz: torch.Tensor,
    scale_f32: torch.Tensor,
) -> torch.Tensor:
    return hidden_states.new_empty((*hidden_states.shape[:-1], scale_f32.shape[0]), dtype=torch.bfloat16)


direct_register_custom_op(
    op_name="qwen4_exp_mtp_w8a8_lm_head",
    op_func=_qwen4_exp_mtp_w8a8_lm_head_impl,
    fake_impl=_qwen4_exp_mtp_w8a8_lm_head_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _quantize_mtp_lm_head_w8a8_nz(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Create a read-only per-channel W8A8 FRACTAL_NZ copy of ``weight`` [N, K]."""
    num_rows, hidden_dim = weight.shape
    scale_f32 = torch.empty(num_rows, dtype=torch.float32, device=weight.device)
    quant_nk = torch.empty((num_rows, hidden_dim), dtype=torch.int8, device=weight.device)
    for start in range(0, num_rows, _MTP_LM_HEAD_QUANT_CHUNK_ROWS):
        end = min(start + _MTP_LM_HEAD_QUANT_CHUNK_ROWS, num_rows)
        chunk_fp32 = weight[start:end].float()
        row_scale = (chunk_fp32.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
        scale_f32[start:end] = row_scale
        quant_nk[start:end] = torch.round(chunk_fp32 / row_scale.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    weight_kn = quant_nk.t().contiguous()
    del quant_nk
    weight_nz = torch_npu.npu_format_cast(weight_kn, ACL_FORMAT_FRACTAL_NZ)
    del weight_kn
    fmt = int(torch_npu.get_npu_format(weight_nz))
    if fmt in (0, 2):
        logger.warning_once("Skipping MTP W8A8 lm_head: FRACTAL_NZ cast returned format %d.", fmt)
        return None
    return weight_nz, scale_f32


def _is_mtp_w8a8_lm_head_enabled() -> bool:
    try:
        return bool(get_ascend_config().enable_mtp_w8a8_lm_head)
    except Exception:
        return False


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

    def _ensure_w8a8_lm_head(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not _is_mtp_w8a8_lm_head_enabled():
            return None
        lm_head = getattr(self, "lm_head", None)
        logits_processor = getattr(self, "logits_processor", None)
        if lm_head is None or logits_processor is None:
            return None
        if getattr(lm_head, "bias", None) is not None or getattr(lm_head, "tp_size", 1) != 1:
            return None
        if getattr(logits_processor, "scale", 1.0) != 1.0 or getattr(logits_processor, "soft_cap", None) is not None:
            return None
        weight = getattr(lm_head, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
        ):
            return None
        src_ptr = weight.data_ptr()
        if getattr(self, "_mtp_w8a8_src_ptr", None) == src_ptr:
            cached_w = getattr(self, "_mtp_w8a8_weight_nz", None)
            cached_s = getattr(self, "_mtp_w8a8_scale_f32", None)
            if isinstance(cached_w, torch.Tensor) and isinstance(cached_s, torch.Tensor):
                return cached_w, cached_s
        if torch.npu.is_current_stream_capturing():
            return None
        pair = _quantize_mtp_lm_head_w8a8_nz(weight)
        if pair is None:
            return None
        self._mtp_w8a8_weight_nz, self._mtp_w8a8_scale_f32 = pair
        self._mtp_w8a8_src_ptr = src_ptr
        return pair

    def process_weights_after_loading(self) -> None:
        from .hc_fused import prepare_model_textgr_weights

        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)
        self._ensure_w8a8_lm_head()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor | None:
        pair = self._ensure_w8a8_lm_head()
        if (
            pair is not None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[0] > 0
            and hidden_states.shape[1] == pair[0].shape[0]
        ):
            logits = torch.ops.vllm.qwen4_exp_mtp_w8a8_lm_head(hidden_states, pair[0], pair[1])
            org_vocab_size = self.logits_processor.org_vocab_size
            return logits[:, :org_vocab_size] if logits.shape[-1] != org_vocab_size else logits
        return super().compute_logits(hidden_states, *args, **kwargs)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del multimodal_embeddings, is_multimodal
        return self.model.embed_input_ids(input_ids)


__all__ = ["AscendQwen4ExpMTP", "AscendQwen4ExpMultiTokenPredictor"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""Qwen3.6 standalone T1-residual draft backed by the verifier native MTP."""

from collections.abc import Iterable
from copy import copy

import torch
import torch_npu
from torch import nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.models.utils import maybe_prefix

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.utils import SWA_INT_MAX
from vllm_ascend.models.dmtp2_residual import T1HiddenResidual, anchor_window_attention, target_mtp_weights
from vllm_ascend.models.qwen3_dflash2 import (
    DFlash2Qwen3DecoderLayer,
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
)
from vllm_ascend.worker.v2.spec_decode.dmtp2.config import DMTP2SpeculatorConfig

_SUPPORTED_MTP_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"})
_FIA_PAGE_SIZE = 128


def _fia_window_inputs(anchors, tables, lengths, slots, window, page_size, pitch, slot_mapping):
    """Trim whole pages and mask the partial first page equally for every query."""
    batch = anchors.shape[0]
    # FIA binds its host length list at capture. In a graph, allow one
    # partial leading page and compute both live boundaries on device.
    if lengths is None:
        capacity = min(window + slots + page_size - 1, tables.shape[1] * page_size)
        kv_lengths = [capacity] * batch
    else:
        kv_lengths = [end - max(0, end - slots - window) // page_size * page_size for end in lengths]
    width = (max(kv_lengths) + page_size - 1) // page_size
    if batch == 1 and lengths is not None:
        start = max(0, lengths[0] - slots - window)
        first = start // page_size
        pages = tables[:1, first : first + width]
        live = (lengths[0] - slots) // page_size
        live_page = tables[:1, live : live + 1]
        left_skip = start % page_size
    else:
        starts = (anchors[:, None] - window).clamp_min(0)
        first = starts // page_size
        columns = first + torch.arange(width, device=anchors.device)
        pages = tables.gather(1, columns.clamp_max(tables.shape[1] - 1).long())
        live_page = tables.gather(1, (anchors[:, None] // page_size).long())
        left_skip = starts % page_size
    # Page 0 is a sentinel and may contain NaNs. Redirect masked holes to
    # a real page in this row before FIA reads K/V, even when the mask is set.
    null = pages <= 0
    if lengths is None:
        # Past the live block, table entries may belong to a prior request.
        null |= columns * page_size >= anchors[:, None] + slots
    pages = torch.where(null, live_page, pages)
    lanes = torch.arange(width * page_size, device=anchors.device)
    masked = lanes[None, :] < left_skip
    if lengths is None:
        masked |= lanes[None, :] + first * page_size >= anchors[:, None] + slots
    masked |= null.unsqueeze(-1).expand(-1, -1, page_size).reshape(batch, -1)
    mask = masked[:, None, None, :].expand(-1, 1, slots, -1).contiguous()
    mapping = slot_mapping[: batch * slots]
    if pitch != 1:
        # The physical view spans both K and V pages. Only touch this
        # component's pages and preserve PAD_SLOT_ID for inactive writes.
        pages = pages * pitch
        positions = anchors[:, None] + torch.arange(slots, device=anchors.device)
        # Scatter addresses are absolute. Do not index the compact read
        # window with a live slot from a different page during replay.
        columns = (positions // page_size).masked_fill(mapping.view(batch, slots) < 0, 0)
        physical = tables.gather(1, columns.long()).long() * pitch
        mapping = torch.where(mapping < 0, mapping, (physical * page_size + positions % page_size).flatten())
    return pages.int().contiguous(), kv_lengths, mask, mapping


def _physical_pages(cache: torch.Tensor, pitch: int) -> torch.Tensor:
    """Expose interleaved pages without a full-cache contiguous copy."""
    if pitch == 1:
        return cache
    count = (cache.shape[0] - 1) * pitch + 1
    return cache.as_strided((count, *cache.shape[1:]), (cache[0].numel(), *cache.stride()[1:]))


def _paged_anchor_attention(
    query,
    key,
    value,
    anchors,
    key_pages,
    value_pages,
    metadata,
    window,
    max_model_len,
    head_first,
    plans,
    *,
    runtime_mode: CUDAGraphMode,
):
    """Run non-causal FIA on the same anchor-relative prefix for all live slots."""
    batch, slots, heads, dim = query.shape
    page_size = key_pages.shape[2 if head_first else 1]
    # MRV2 can call the forward with mode NONE while recording a FULL
    # graph. Host lengths then describe the dummy batch, not future replays.
    graph_mode = runtime_mode == CUDAGraphMode.FULL or torch.npu.is_current_stream_capturing()
    lengths = None if graph_mode else getattr(metadata, "seq_lens_list", None)
    mapping = getattr(metadata, "slot_mapping", None)
    # The runner clips positions and drops writes at the model limit. The
    # dense path keeps all live K/V visible even for such a partial block.
    if not graph_mode and (
        not lengths
        or len(lengths) != batch
        or min(lengths) < slots
        or max(lengths) >= max_model_len
        or max(lengths) > metadata.block_tables.shape[1] * page_size
    ):
        return None
    if (
        mapping is None
        or mapping.numel() < batch * slots
        or page_size != _FIA_PAGE_SIZE
        or key_pages.shape[0] == 0
        or key_pages.stride() != value_pages.stride()
        or not key_pages[0].is_contiguous()
    ):
        return None
    pitch, remainder = divmod(key_pages.stride(0), key_pages[0].numel())
    if remainder or pitch < 1:
        return None
    tables = metadata.block_tables
    if graph_mode:
        # FIA validates the maximum block count across the captured batch.
        width = min(tables.shape[1], (window + slots + 2 * (page_size - 1)) // page_size)
        if batch * width > (key_pages.shape[0] - 1) * pitch + 1:
            return None
    plan_key = (id(metadata), window, page_size, pitch)
    if plan_key not in plans:
        plans[plan_key] = _fia_window_inputs(anchors, tables, lengths, slots, window, page_size, pitch, mapping)
    pages, kv_lengths, mask, mapping = plans[plan_key]
    k_cache = _physical_pages(key_pages, pitch)
    v_cache = _physical_pages(value_pages, pitch)
    # DFlash allocates these lookahead slots and refreshes accepted rows
    # from verifier hidden states before the next proposal.
    DeviceOperator.reshape_and_cache(
        key.flatten(0, 1), value.flatten(0, 1), k_cache, v_cache, mapping, use_bnsd=head_first
    )
    output, _ = torch_npu.npu_fused_infer_attention_score(
        query=query.transpose(1, 2).contiguous(),
        key=k_cache if head_first else k_cache.flatten(2),
        value=v_cache if head_first else v_cache.flatten(2),
        input_layout="BNSD",
        num_heads=heads,
        num_key_value_heads=key.shape[2],
        scale=dim**-0.5,
        block_table=pages,
        block_size=page_size,
        actual_seq_lengths_kv=kv_lengths,
        atten_mask=mask,
        sparse_mode=0,
        pre_tokens=SWA_INT_MAX,
        next_tokens=SWA_INT_MAX,
    )
    return output.transpose(1, 2)


class T1ResidualDecoderLayer(DFlash2Qwen3DecoderLayer):
    """Use an anchor-relative window by default, or DFlash per-query SWA."""

    def __init__(self, vllm_config, *, config, layer_idx, **kwargs):
        self.window = config.dflash_config["draft_layer_context_windows"][layer_idx]
        self.slots = config.dflash_config["block_size"]
        self.use_dflash_attention = get_ascend_config().draft_attention_mode == "dflash"
        layer_config = copy(config)
        # Absolute positions in the draft use the serving position space even
        # when only a short sliding window is attended. Keep scaled RoPE's
        # original frequency parameters; its cache may already include scaling.
        max_model_len = vllm_config.model_config.max_model_len
        self.max_model_len = max_model_len
        rope_parameters = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        if rope_parameters.get("rope_type", rope_parameters.get("type", "default")) == "default":
            layer_config.max_position_embeddings = max(config.max_position_embeddings, max_model_len)
        if self.use_dflash_attention:
            # The DFlash backend interprets the window relative to each query.
            # Preserve the bidirectional block even on older sliding-only exports.
            layer_config.is_causal = False
            layer_config.dflash_config = dict(
                config.dflash_config, use_swa=True, swa_window_size=self.window, causal=False
            )
        else:
            # Reserve the full anchor window even at the last proposal slot.
            layer_config.dflash_config = dict(
                config.dflash_config, use_swa=True, swa_window_size=self.window + self.slots
            )
        super().__init__(vllm_config, config=layer_config, layer_idx=layer_idx, **kwargs)
        cache_len = self.self_attn.rotary_emb.cos_sin_cache.shape[0]
        if cache_len < max_model_len:
            raise ValueError(
                f"T1 residual draft RoPE cache has {cache_len} positions; serving requires {max_model_len}"
            )

    def attend(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_dflash_attention:
            return super().attend(positions, hidden_states)
        attention = self.self_attn
        layer = attention.attn
        context = get_forward_context()
        metadata = context.attn_metadata
        if metadata is None:  # memory profiling before pages have been allocated
            return super().attend(positions, hidden_states)
        tables = metadata[layer.layer_name].block_tables
        tokens = hidden_states.shape[0]
        # A graph-padded tail need not contain a full request.
        requests = min(tokens // self.slots, tables.shape[0])
        active = requests * self.slots
        if active == 0:
            return torch.zeros_like(hidden_states)
        qkv, _ = attention.qkv_proj(hidden_states[:active])
        q, k, v = qkv.split((attention.q_size, attention.kv_size, attention.kv_size), dim=-1)
        dim = attention.head_dim
        q = attention.q_norm(q.reshape(active, -1, dim)).flatten(1)
        k = attention.k_norm(k.reshape(active, -1, dim)).flatten(1)
        q, k = attention.rotary_emb(positions[:active], q, k)
        key_pages, value_pages = layer.kv_cache
        if key_pages.dtype != k.dtype or value_pages.dtype != v.dtype:
            raise ValueError("T1 residual window attention requires unquantized draft KV matching the draft dtype")
        head_first = getattr(layer.impl, "use_bnsd_kv_cache", False)
        rows = (requests, self.slots, -1, dim)
        q, k, v = q.reshape(rows), k.reshape(rows), v.reshape(rows)
        anchors = positions[: active : self.slots]
        output = None
        if q.device.type == "npu" and q.dtype in (torch.float16, torch.bfloat16):
            # Scoped to this proposal: tables and sequence lengths change on rejection.
            plans = getattr(context, "additional_kwargs", {}).setdefault("dmtp_window_plans", {})
            output = _paged_anchor_attention(
                q,
                k,
                v,
                anchors,
                key_pages,
                value_pages,
                metadata[layer.layer_name],
                self.window,
                self.max_model_len,
                head_first,
                plans,
                runtime_mode=context.cudagraph_runtime_mode,
            )
            if output is not None:
                logger.info_once("DMTP2 anchor attention is using paged FIA.")
        if output is None:
            if head_first:
                key_pages, value_pages = key_pages.transpose(1, 2), value_pages.transpose(1, 2)
            output = anchor_window_attention(q, k, v, anchors, key_pages, value_pages, tables[:requests], self.window)
        output, _ = attention.o_proj(output.reshape(active, attention.q_size))
        return nn.functional.pad(output, (0, 0, 0, tokens - active))


class DMTP2Qwen3Model(DFlash2Qwen3Model):
    """DFlash2 trunk with anchor-relative attention and the trained T1 residual."""

    decoder_layer_cls = T1ResidualDecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        dc = self.config.dflash_config
        if not (dc.get("mtp_hidden_only") and dc.get("mtp_t1_residual") and dc.get("mtp_t1_residual_type") is None):
            raise ValueError("Expected a hidden-only RMS/SiLU T1 residual draft")
        if dc["block_size"] != 1 + vllm_config.speculative_config.num_speculative_tokens:
            raise ValueError(f"Set num_speculative_tokens to {dc['block_size'] - 1} for this T1 residual draft")
        if self.config.hidden_norm_zero_centered_gamma:
            self.hidden_norm = GemmaRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        self.mtp_prefix_conditioner = T1HiddenResidual(
            self.config.hidden_size, dc["mtp_prefix_rank"], dc["mtp_prefix_eps"], vllm_config.model_config.dtype
        )

    def _build_fused_kv_buffers(self):
        super()._build_fused_kv_buffers()
        if isinstance(self.hidden_norm, GemmaRMSNorm):
            # The upstream fused path takes an ordinary gain; the Ascend path
            # calls hidden_norm directly and keeps its zero-centered parameter.
            weight = self.hidden_norm.weight
            self._hidden_norm_weight = (1 + weight.detach().float()).to(weight.dtype)


class DMTP2Qwen3ForCausalLM(DFlash2Qwen3ForCausalLM):
    """D-MTP2 draft model: DFlash2 trunk + frozen-MTP first token."""

    model_cls = DMTP2Qwen3Model
    has_own_embed_tokens = False
    speculator_config_class = DMTP2SpeculatorConfig

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # ``vllm_config.model_config`` is still the TARGET's config here: the
        # draft loader only swaps the attention/cache settings, so the frozen
        # MTP block is built from the verifier architecture the draft was
        # trained against.
        target_text_config = vllm_config.model_config.hf_text_config
        target_config = vllm_config.speculative_config.target_model_config
        self.mtp_source = (target_config.model, target_config.revision, vllm_config.load_config.download_dir)
        if (self.config.hidden_size, self.config.num_target_layers, self.config.vocab_size) != (
            target_text_config.hidden_size,
            target_text_config.num_hidden_layers,
            target_text_config.vocab_size,
        ):
            raise ValueError("T1 residual draft hidden size, target depth or vocabulary differs from the target")
        if target_text_config.model_type not in _SUPPORTED_MTP_MODEL_TYPES:
            raise NotImplementedError(
                "D-MTP2 builds its frozen MTP block from Qwen3.5-family "
                f"targets; got model_type={target_text_config.model_type!r}."
            )
        from vllm.compilation.backends import set_model_tag
        from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor

        with set_model_tag("dmtp2_mtp"):
            self.mtp = Qwen3_5MultiTokenPredictor(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "mtp"))
        self.mtp.requires_grad_(False)
        assert self.draft_id_to_target_id is None, "D-MTP2 requires draft_vocab_size == the target vocab size."

    # -- frozen MTP pass -------------------------------------------------

    def mtp_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Pair target row t with the shared embedding of token t+1."""
        return self.mtp(
            input_ids,
            positions,
            hidden_states,
            inputs_embeds=self.model.embed_tokens(input_ids),
        )

    def compute_t1_logits(self, mtp_hidden: torch.Tensor) -> torch.Tensor:
        # The MTP block shares the verifier LM head, which the DFlash loader
        # already shares into self.lm_head.
        return self.logits_processor(self.lm_head, mtp_hidden)

    def fuse_t1_embedding(self, t1_embedding: torch.Tensor, mtp_hidden: torch.Tensor) -> torch.Tensor:
        return self.model.mtp_prefix_conditioner(t1_embedding, mtp_hidden)

    # -- draft attention / KV wiring -------------------------------------

    def _mtp_attn_layer_names(self) -> list[str]:
        from vllm.model_executor.layers.attention import Attention

        names = [module.layer_name for module in self.mtp.modules() if isinstance(module, Attention)]
        assert names, "The frozen MTP block registered no attention layers."
        return names

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        # The MTP layers come LAST so the context-KV slot lists built from this
        # order still index the DFlash2 layers 0..L-1.
        return super().get_draft_kv_cache_layer_names() + self._mtp_attn_layer_names()

    def get_draft_attn_causal(self) -> list[bool]:
        causal = super().get_draft_attn_causal()
        causal.extend(True for _ in self._mtp_attn_layer_names())
        return causal

    # -- weights ----------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        draft = dict(weights)
        required = {"mtp_prefix_conditioner.down.weight", "mtp_prefix_conditioner.up.weight", "hidden_norm.weight"}
        if missing := required - draft.keys():
            raise ValueError(f"T1 residual draft is missing weights: {sorted(missing)}")
        if any(name.startswith(("mtp.", "mtp_layers.")) for name in draft):
            raise ValueError("Standalone T1 residual draft must use the target's native MTP weights")
        # Qwen3_5MultiTokenPredictor returns the model parameter names after
        # checkpoint mapping and packing, which match named_parameters() below.
        loaded = self.mtp.load_weights(target_mtp_weights(*self.mtp_source))
        expected = {name for name, _ in self.mtp.named_parameters() if not name.startswith("embed_tokens.")}
        if missing := expected - loaded:
            raise ValueError(f"Incomplete native MTP in target {self.mtp_source[0]}: {sorted(missing)}")
        super().load_weights(draft.items())

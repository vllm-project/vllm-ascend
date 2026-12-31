# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
# Copyright 2023 DeepSeek-AI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata  # type: ignore
from vllm.v1.attention.selector import get_attn_backend

from vllm_ascend.attention.mla_v1 import (
    AscendFlashMLABackend,
    AscendMLAAttention,
    AscendMLABackend,
    MLAQuantization,
    resolve_mla_quantization,
)
from vllm_ascend.attention.projection_binding import MLA_PROJECTION_NAMES
from vllm_ascend.attention.utils import mark_fused_preprocess_weights
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


class IndexerWrapper(nn.Module):
    """Model-facing wrapper owning the per-layer indexer backend.

    Mirrors the wrapper/backend split of AscendMultiHeadLatentAttention: the
    wrapper wires the upstream weight module into the model tree and
    dispatches; all compute and cache persistence live in the
    ``AscendSFAIndexerBackend`` instance it owns.
    """

    def __init__(
        self, vllm_indexer: nn.Module, qk_rope_head_dim: int, backend_cls: type[nn.Module] | None = None
    ) -> None:
        super().__init__()
        # Register the indexer weights directly on the wrapper so module-tree
        # paths keep the pre-backend layout ("...indexer.<name>") that weight
        # loading and quant name mapping key off. The backend shares the same
        # module objects; nn.Module deduplicates shared submodules by object.
        self.n_head: int = vllm_indexer.n_head
        self.topk_tokens: int = vllm_indexer.topk_tokens
        self.q_lora_rank: int = vllm_indexer.q_lora_rank
        self.wq_b = vllm_indexer.wq_b
        self.wk_weights_proj = vllm_indexer.wk_weights_proj
        self.k_norm = vllm_indexer.k_norm
        self.softmax_scale = vllm_indexer.softmax_scale
        # Preserve checkpoint-visible direct Parameters for every indexer
        # family. Registering them here keeps paths at ``...indexer.<name>``
        # rather than adding an implementation segment.
        if isinstance(vllm_indexer, nn.Module):
            for name, parameter in vllm_indexer.named_parameters(recurse=False):
                self.register_parameter(name, parameter)

        if backend_cls is None:
            backend_factory = getattr(type(vllm_indexer), "get_ascend_indexer_backend_cls", None)
            backend_cls = (
                backend_factory(vllm_indexer)
                if backend_factory is not None
                else vllm_indexer.k_cache.get_attn_backend()
            )
        self.impl = backend_cls(vllm_indexer, qk_rope_head_dim)

    # Interface consumed by the SFA impl - delegated to the backend impl.
    @property
    def k_cache(self):
        return self.impl.k_cache

    @property
    def head_dim(self) -> int:
        return self.impl.head_dim

    @property
    def enable_sparse_li_c8(self) -> bool:
        return self.impl.enable_sparse_li_c8

    @property
    def num_cache_tensors(self) -> int:
        return self.impl.num_cache_tensors

    @property
    def topk_output_width(self) -> int:
        return self.impl.topk_output_width

    def get_topk_lengths(self, positions: torch.Tensor) -> torch.Tensor:
        """Return model-defined visible index counts for attention planning."""
        return self.impl.get_topk_lengths(positions)

    def process_weights_after_loading(self) -> None:
        self.impl.process_weights_after_loading()

    def prepare_pcp_hidden(
        self, hidden_states: torch.Tensor, indexer_metadata: AttentionMetadata
    ) -> torch.Tensor | Callable[[], torch.Tensor]:
        """Let pooled indexers launch key communication before SFA queries."""
        prepare = getattr(self.impl, "prepare_pcp_hidden", None)
        if prepare is None:
            return hidden_states
        return prepare(hidden_states, indexer_metadata)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k_hidden_states: torch.Tensor | Callable[[], torch.Tensor],
        indexer_metadata: AttentionMetadata,
        compute_topk: bool = True,
    ) -> torch.Tensor | None:
        return self.impl(
            hidden_states,
            q_c,
            k_hidden_states,
            indexer_metadata,
            compute_topk,
        )


class AscendMultiHeadLatentAttention(MultiHeadLatentAttentionWrapper):
    # IndexCache (index_share_for_mtp_iteration): the spec-decode proposer
    # toggles ``skip_topk`` on this wrapper at runtime (set_skip_topk) and
    # compacts the shared top-k buffer (compact_topk_indices). The actual
    # indexer gate and buffer live in the inner impl (e.g. AscendSFAImpl),
    # which is not an nn.Module and is therefore invisible to
    # named_modules(). Expose both as properties forwarding to the impl so
    # the upstream DeepSeekMultiTokenPredictor hooks keep working on Ascend.
    @property
    def skip_topk(self) -> bool:
        return self.__dict__.get("_skip_topk", False)

    @skip_topk.setter
    def skip_topk(self, value: bool) -> None:
        self.__dict__["_skip_topk"] = bool(value)
        impl = getattr(getattr(self, "mla_attn", None), "impl", None)
        if impl is not None and hasattr(impl, "skip_topk"):
            impl.skip_topk = self.__dict__["_skip_topk"]

    # Keep these below the skip_topk setter: a property split across
    # non-adjacent statements reads as a redefinition, which costs the setter
    # above its pair and makes skip_topk look read-only at the __init__
    # assignment.
    @property
    def impl(self) -> Any:
        """Expose the wrapped backend through the upstream MLA contract."""
        return self.mla_attn.impl

    @property
    def kv_cache(self) -> Any:
        return self.mla_attn.kv_cache

    @kv_cache.setter
    def kv_cache(self, value: Any) -> None:
        self.mla_attn.kv_cache = value

    @property
    def kv_cache_dtype(self) -> Any:
        return self.mla_attn.kv_cache_dtype

    @property
    def _k_scale(self) -> Any:
        return self.mla_attn._k_scale

    @property
    def topk_indices_buffer(self) -> torch.Tensor | None:
        impl = getattr(getattr(self, "mla_attn", None), "impl", None)
        if impl is None:
            return None
        return getattr(impl, "topk_indices_buffer", None)

    @topk_indices_buffer.setter
    def topk_indices_buffer(self, value: torch.Tensor | None) -> None:
        impl = getattr(getattr(self, "mla_attn", None), "impl", None)
        if impl is not None and hasattr(impl, "topk_indices_buffer"):
            impl.topk_indices_buffer = value

    @property
    def uses_lim_topk_metadata(self) -> bool:
        impl = getattr(getattr(self, "mla_attn", None), "impl", None)
        return bool(getattr(impl, "use_fused_copy_sfa", False))

    def compact_lim_topk_metadata(self, slot_ids: torch.Tensor) -> None:
        impl = getattr(getattr(self, "mla_attn", None), "impl", None)
        compact = getattr(impl, "compact_lim_topk_metadata", None)
        if compact is not None:
            compact(slot_ids)

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        mla_modules: MLAModules,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        skip_topk: bool = False,
        non_causal_multi_token_decode: bool = False,
        allow_short_prefill_indexer_scoring_skip: bool = False,
        kv_sharing_target_layer_name: str | None = None,
        # Upstream fuses the q_a/kv_a RMSNorms on the CUDA path. On Ascend the
        # whole MLA preprocess runs inside the attention impl, which receives
        # both layernorms as extra args, so this flag has no effect here and is
        # accepted for signature compatibility only.
        fuse_qkv_rmsnorm: bool = False,
        shardq_eligible: bool = False,
        *,
        sliding_window: int | None = None,
        dflash_draft_window: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.output_token_shard_size = 1
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.q_lora_rank = q_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.prefix = prefix
        # Goes through the property setter above; mla_attn is not created yet,
        # so only the backing value is stored here. AscendMLAAttention below
        # receives the same value and initializes the impl consistently.
        self.skip_topk = skip_topk
        # This is an upstream CUDA indexer hint. Ascend accepts it to preserve
        # constructor compatibility, but its indexer does not consume it.
        # ShardQ eligibility is another CUDA implementation hint (#63956).
        # Ascend retains its own attention/indexer layout for both values.
        del allow_short_prefill_indexer_scoring_skip, shardq_eligible
        vllm_config = get_current_vllm_config()
        hf_config = vllm_config.model_config.hf_text_config
        self.tp_size = get_tensor_model_parallel_world_size()
        self.layers = hf_config.num_hidden_layers
        get_backends = getattr(type(hf_config), "get_ascend_mla_backends", None)
        attn_backend, indexer_backend = get_backends() if get_backends is not None else (None, None)
        if mla_modules.indexer is not None:
            ascend_indexer = IndexerWrapper(mla_modules.indexer, self.qk_rope_head_dim, indexer_backend)
        else:
            ascend_indexer = None
        q_projection = mla_modules.q_b_proj if q_lora_rank is not None else mla_modules.q_proj
        self.dcp_q_replicate_enabled = getattr(q_projection, "qrep_active", False) is True
        if getattr(vllm_config, "lora_config", None) is not None:
            # MLA and SFA decode use cached W_UK_T/W_UV instead of KV-B forward.
            # The adapter loader rejects only checkpoints containing this layer.
            mla_modules.kv_b_proj._ascend_mla_absorbed_kv_b = True
            # Keep projections visible to the LoRA manager even when the model
            # passes them only through MLAModules.
            self.projections = nn.ModuleDict()
            for name in MLA_PROJECTION_NAMES:
                module = getattr(mla_modules, name)
                if isinstance(module, nn.Module):
                    self.projections[name] = module

        layer_name = f"{prefix}.attn"
        mla_quantization = None
        if attn_backend is None:
            attn_backend, mla_quantization = self._select_mla_backend(
                vllm_config,
                num_heads=num_heads,
                layer_name=layer_name,
                cache_config=cache_config,
                quant_config=quant_config,
                use_sparse=mla_modules.is_sparse,
                sliding_window=sliding_window,
                dflash_draft_window=dflash_draft_window,
            )
        impl_args = {"mla_quantization": mla_quantization} if mla_quantization is not None else {}
        # AscendMLAAttention opts into upstream's PCP+DCP guard by setting the
        # ``supports_pcp_dcp`` ClassVar on the Ascend backend layer (see
        # vllm_ascend.attention.mla_v1) instead of mutating the shared upstream
        # MLAAttention class.
        self.mla_attn = AscendMLAAttention(
            attn_backend=attn_backend,
            num_heads=num_heads,
            scale=scale,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=mla_modules.kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=layer_name,
            dcp_q_replicate=self.dcp_q_replicate_enabled,
            sliding_window=sliding_window,
            dflash_draft_window=dflash_draft_window,
            use_sparse=mla_modules.is_sparse,
            indexer=ascend_indexer,
            index_group_builder=mla_modules.index_group_builder,
            skip_topk=skip_topk,
            topk_indices_buffer=getattr(mla_modules, "topk_indices_buffer", None),
            non_causal_multi_token_decode=non_causal_multi_token_decode,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            # extra args
            rotary_emb=mla_modules.rotary_emb,
            fused_qkv_a_proj=mla_modules.fused_qkv_a_proj,
            q_b_proj=mla_modules.q_b_proj,
            q_a_layernorm=mla_modules.q_a_layernorm,
            q_proj=mla_modules.q_proj,
            kv_a_proj_with_mqa=mla_modules.kv_a_proj_with_mqa,
            kv_a_layernorm=mla_modules.kv_a_layernorm,
            o_proj=mla_modules.o_proj,
            g_proj=mla_modules.g_proj,
            use_mla_rope=mla_modules.rotary_emb is not None,
            layer_name=layer_name,
            layer_quant_config=quant_config,
            **impl_args,
        )
        # Some model-specific speculative decoders (for example Mistral
        # DSpark) access the cache layer directly through the outer MLA
        # wrapper. Keep the same public layer-name contract as the wrapped
        # attention layer so KV-cache discovery resolves the registered key.
        self.layer_name = self.mla_attn.layer_name

        # Fused preprocessing owns transpose+NZ for these
        # layers, so quant methods must skip their own NZ conversion.
        # Mark before VLLM calls process_weights_after_loading on submodules.
        mark_fused_preprocess_weights(self.mla_attn.impl)

        original_process_weights = self.mla_attn.process_weights_after_loading

        def wrapped_process_weights(act_dtype: torch.dtype | None = None):
            from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

            if act_dtype is None:
                act_dtype = self.mla_attn.act_dtype
            if self.dcp_q_replicate_enabled:
                self.mla_attn.impl.process_weights_after_loading(act_dtype)
            elif not isinstance(self.mla_attn.impl, AscendSFAImpl):
                original_process_weights()
            else:
                # SFA disposes kv_b_proj, so bypass upstream's dense packing.
                self.mla_attn.impl.process_weights_after_loading(act_dtype)

        self.mla_attn.process_weights_after_loading = wrapped_process_weights

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def _select_mla_backend(
        self,
        vllm_config: VllmConfig,
        *,
        num_heads: int,
        layer_name: str,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        use_sparse: bool,
        sliding_window: int | None,
        dflash_draft_window: bool,
    ) -> tuple[type[AttentionBackend] | None, MLAQuantization | None]:
        # Choose the decode backend before KV allocation because it determines the cache layout.
        # Preserve model and platform overrides. Only the default dense MLA candidate can switch
        # to FlashMLA. The metadata builder selects prefill independently.
        if use_sparse or not get_current_hardware_profile().supports(HardwareCapability.MLA_FLASH):
            return None, None

        # Match MLAAttention's effective cache dtype for the platform candidate.
        cache_dtype = cache_config.cache_dtype if cache_config is not None else "auto"
        if cache_config is not None and cache_config.kv_cache_dtype_skip_layers:
            from vllm.model_executor.models.utils import extract_layer_index

            if str(extract_layer_index(layer_name)) in cache_config.kv_cache_dtype_skip_layers:
                cache_dtype = "auto"

        attn_backend = get_attn_backend(
            self.kv_lora_rank + self.qk_rope_head_dim,
            torch.get_default_dtype(),
            cache_dtype,
            use_mla=True,
            use_sparse=False,
            num_heads=num_heads,
            has_sliding_window=sliding_window is not None,
        )
        if attn_backend is not AscendMLABackend:
            return attn_backend, None

        # Prefer FlashMLA when the layer shape, parallelism, KV transfer and installed ops allow it.
        # Floating-point layers can fall back to FIA. Quantized layers require QuantFlashMLA.
        quantization = resolve_mla_quantization(vllm_config, layer_name, quant_config)
        if AscendFlashMLABackend.supports_layer(
            vllm_config,
            num_heads=num_heads,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            sliding_window=sliding_window,
            dflash_draft_window=dflash_draft_window,
            quantization=quantization,
        ):
            return AscendFlashMLABackend, quantization

        return attn_backend, quantization

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        # Per-step values for a model whose attention needs more than the
        # generic contract carries; Mistral Large 4's scalable softmax is the
        # one user. They go through the op rather than onto the impl so that a
        # traced forward cannot hand the impl a previous step's tensor. A model
        # that passes them must install a set_log_positions hook.
        log_positions: torch.Tensor | None = None,
        *,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        if skip_o_proj:
            # Return local heads for every input token, before any projection-side reduce-scatter.
            hidden_dim = self.num_heads * self.v_head_dim
            num_output_tokens = hidden_states.shape[0]
        else:
            hidden_dim = self.hidden_size
            shard_size = self.output_token_shard_size
            num_output_tokens = (hidden_states.shape[0] + shard_size - 1) // shard_size
        output = torch.empty((num_output_tokens, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device)

        torch.ops.vllm.mla_forward(hidden_states, output, self.prefix, log_positions, skip_o_proj)
        output = output.view(-1, hidden_dim)
        return output


@eager_break_during_capture
def mla_forward(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    log_positions: torch.Tensor | None = None,
    skip_o_proj: bool = False,
) -> None:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    if log_positions is not None:
        # Per-step values a model needs to hand the impl outside the generic
        # attention contract. They are delivered here, from inside the op, and
        # not by the model's forward, because that forward is traced: Dynamo
        # replays a plain attribute write *after* the compiled graph has
        # already called this op, so the impl would read the previous step's
        # values. An explicit op input is also what makes the value survive
        # cudagraph replay, since the capture holds a reference to this tensor
        # and the graph refills it each step.
        set_log_positions = getattr(self, "set_log_positions", None)
        if set_log_positions is None:
            raise RuntimeError(
                f"{layer_name} was handed log_positions but installed no set_log_positions hook to receive them."
            )
        set_log_positions(log_positions)
    if forward_context.attn_metadata:
        attn_metadata = forward_context.attn_metadata[self.mla_attn.layer_name]
    else:
        attn_metadata = forward_context.attn_metadata
    args = (self.mla_attn.layer_name, hidden_states, self.mla_attn.kv_cache, attn_metadata, output)
    if skip_o_proj:
        self.mla_attn.impl.forward(*args, skip_o_proj=True)
    else:
        # The SFA backend shares this op but only supports projected output.
        self.mla_attn.impl.forward(*args)
    return


def mla_forward_fake(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    log_positions: torch.Tensor | None = None,
    skip_o_proj: bool = False,
) -> None:
    return


direct_register_custom_op(
    op_name="mla_forward",
    op_func=mla_forward,
    mutates_args=["output"],
    fake_impl=mla_forward_fake,
    dispatch_key="PrivateUse1",
)

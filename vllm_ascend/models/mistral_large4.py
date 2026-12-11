#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Ascend adapter for Mistral Large 4.

Upstream builds the model for CUDA and ROCm. Two groups of things do not
carry over to NPU, and this module replaces both.

**The hand-fused Triton kernels need no work.** Upstream gates every one of
them on ``current_platform.is_rocm()``
(``vllm.models.mistral.amd.ops.fusion_enabled``), so on Ascend ``ssmax``,
``mla_rope_ssmax``, ``indexer_q``, ``indexer_k``, ``indexer_q_norm`` and
``indexer_k_cache`` are already off and the torch reference paths run. In
particular ``SSMaxScaling.forward`` falls back to ``q * (log_pos * s + b)``,
so scalable softmax is correct here without a new kernel.

What this module does replace:

* **The indexer / QKV stream overlap.** Upstream forks the indexer onto an aux
  CUDA stream and joins it with ``torch.cuda.Event``s. Neither exists on NPU,
  so :class:`AscendMistralMLAAttention` runs the two serially. The math is
  identical; only the overlap is lost.
* **``record_logical_topk_ready``.** Upstream calls it on the attention impl
  for sparse layers. The Ascend SFA impl has no such method, so the call is
  made only where it exists.
* **The KV-sharing write.** See :func:`adopt_shared_kv_skip`.
* **FlashComm1.** Keep residual, normalization and MoE token rows sharded,
  gathering attention inputs and reduce-scattering its output projection.
  Model outputs and DSpARK taps retain their original full-token layout.

Everything else — MLA, the DSA indexer, the shared-indexer schedule, NoPE,
YaRN, MoE routing and the FP8 block-scaled checkpoint — is carried by paths
vLLM-Ascend already ships. Backend selection needs no patch: a config with
``index_topk`` and no ``compress_ratios`` resolves to ``AscendSFABackend``.
"""

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from importlib.util import find_spec
from itertools import islice
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import torch
from torch import nn
from transformers import PreTrainedConfig
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_ep_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.models.mistral.amd.attention import MistralMLAAttention
from vllm.models.mistral.amd.indexer import MistralIndexer
from vllm.models.mistral.amd.mlp import MistralMLP
from vllm.models.mistral.amd.moe import MistralMoE
from vllm.models.mistral.amd.ssmax import SSMaxScaling
from vllm.models.mistral.common.layer_spec import MistralLayerSpec, get_layer_specs
from vllm.models.mistral.common.rope import MistralRotaryEmbedding
from vllm.models.mistral.mistral_large4.amd.dspark import (
    MistralLarge4DSparkForCausalLM,
)
from vllm.models.mistral.mistral_large4.amd.model import (
    MistralLarge4ForCausalLM,
    MistralLarge4Model,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder, get_sparse_mla_index_group_max_rows

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadata
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter, sp_shard
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention
from vllm_ascend.ops.rotary_embedding import (
    gather_mla_rope,
    refresh_cos_and_sin_cache_interleaved,
)

if TYPE_CHECKING:
    from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata, KRoPEFusion

__all__ = [
    "AscendMistralIndexerBackend",
    "AscendMistralIndexer",
    "AscendMistralLarge4DSparkForCausalLM",
    "AscendMistralLarge4ForCausalLM",
    "AscendMistralMLAAttention",
    "MistralLarge4MixtureOfExperts",
    "adopt_ascend_modules",
    "adopt_shared_kv_skip",
    "has_shared_kv_skip",
    "install_log_positions_hook",
    "prepare_indexer_for_ascend",
    "validate_moe_parallelism",
]


_SHARED_KV_SKIP_MARKER = "_ascend_shared_kv_skip"


def _produces_topk_for_shared_layers(config: Any, spec: Any) -> bool:
    """Whether this indexer layer feeds a following shared-index layer."""
    index_sharing = getattr(config, "index_sharing", None)
    next_layer = spec.layer_idx + 1
    return bool(
        spec.has_indexer
        and index_sharing is not None
        and next_layer < len(index_sharing)
        and index_sharing[next_layer] == "shared"
    )


def has_shared_kv_skip(impl: Any) -> bool:
    """Whether the KV-sharing write skip is installed on *impl*."""
    return bool(getattr(impl, _SHARED_KV_SKIP_MARKER, False))


def adopt_shared_kv_skip(attn: nn.Module) -> None:
    """Stop a KV-sharing layer from writing over the cache it borrows.

    Nine of the 72 layers hold no KV compression weights: they read layer 35's
    576-wide latent and expand it with their own ``kv_b_proj``. Upstream
    expresses that by handing those layers ``kv_sharing_target_layer_name`` and
    feeding them a never-written zero latent.

    On Ascend that argument is only half honoured. ``AscendSFAImpl`` reads it
    when it resolves *indexer* metadata, which is what we want — the borrowing
    layer should read the source layer's indexer cache. But the main latent
    write runs unconditionally through ``_get_sfa_kv_slot_mapping``, so the
    layer would scatter its zero latent into the slots it is supposed to be
    reading. The failure is silent: the model runs and produces fluent, wrong
    output.

    (``AscendMLAImpl`` is worse: it accepts ``kv_sharing_target_layer_name``
    in its constructor and never reads it at all. Mistral Large 4 selects the
    SFA backend, so that path is not taken here.)

    Narrowing the slot mapping to zero rows is the one hook that covers every
    write site, since all of them route through this method.

    The override is installed on the instance, not by reassigning ``__class__``
    to a subclass carrying a mixin. That reassignment is refused for this
    chain: ``AttentionImplBase`` derives from ``abc.ABC`` and ``Generic`` and
    declares no slots, so it is the class that adds the instance dict, and a
    mixin in front of it adds one too. CPython compares the two layouts and
    raises::

        TypeError: __class__ assignment:
        'AscendSharedKVAscendSFAImpl' object layout differs from 'AscendSFAImpl'

    A function in the instance dict shadows the method for this impl alone and
    needs no class. Stored unbound on purpose: attribute lookup from ``self``
    finds it before the class attribute and does not bind it, so it receives
    the single argument the call site passes.
    """
    inner = getattr(attn, "attn", None)
    impl = getattr(inner, "impl", None)
    if impl is None:
        impl = getattr(getattr(inner, "mla_attn", None), "impl", None)
    if impl is None:
        raise ValueError(
            "KV-sharing layer has no attention impl to install the write skip on; "
            "refusing to run, because the layer would otherwise overwrite the "
            "latent cache it borrows."
        )
    if has_shared_kv_skip(impl):
        return

    def _get_sfa_kv_slot_mapping(attn_metadata: Any) -> torch.Tensor:
        # A zero-row mapping, not a sentinel value: the Ascend scatter writes
        # at the indices it is given, so -1 would land on the last slot.
        return attn_metadata.slot_mapping[:0]

    impl._get_sfa_kv_slot_mapping = _get_sfa_kv_slot_mapping
    setattr(impl, _SHARED_KV_SKIP_MARKER, True)


def install_log_positions_hook(attention: "AscendMistralMLAAttention", impl: Any) -> None:
    """Install the hook the MLA custom op calls with the step's positions.

    Both scalable-softmax users need ``log(positions + 1)`` for the step: the
    Mistral adapter's MLA query and the indexer's own query. Neither
    the Ascend attention contract nor the Ascend indexer signature carries it.

    It is delivered from inside ``mla_forward``, not from the model's
    ``forward``, and that placement is the whole point. The model forward is
    traced by ``torch.compile``: Dynamo collects a plain attribute write as a
    side effect and replays it *after* the compiled graph has already called
    the op, so a query prepared with that state reads the previous step's positions.
    Every step but the first is then silently wrong — fluent output, flattened
    long-context attention — and the first raises, because nothing has been
    set at all. Carrying the tensor as an explicit op input is also what makes
    it survive cudagraph replay, since the capture keeps a reference to it and
    the graph refills it each step from the positions buffer.
    """

    def set_log_positions(log_positions: torch.Tensor) -> None:
        # The indexer backend is resolved per call rather than captured here:
        # the indexer builds its impl lazily, so it need not exist yet.
        attention._query_log_positions = log_positions
        backend = getattr(getattr(impl, "indexer", None), "impl", None)
        if isinstance(backend, AscendMistralIndexerBackend):
            backend.log_positions = log_positions

    # Stored unbound on purpose, as in adopt_shared_kv_skip: the op looks the
    # hook up on the instance, which does not bind it, so it receives the
    # single argument the call site passes.
    attention.attn.set_log_positions = set_log_positions


class AscendMistralMLAAttention(MistralMLAAttention):
    """Upstream attention with the CUDA stream overlap and indexer call removed.

    Two changes, and the second is a correctness one.

    Upstream runs the indexer on an aux stream so it overlaps the Q/KV
    projections, joining on two ``torch.cuda.Event``s. vLLM-Ascend uses
    ``torch.npu.Event`` and ``npu_stream_switch``; upstream's helper
    (``vllm.utils.multi_stream_utils.execute_in_parallel``) has no Ascend
    counterpart.

    More importantly, **the model must not call the indexer at all here.** On
    CUDA, ``MLAAttention`` does not run it, so upstream's attention module
    does. ``AscendSFAImpl`` does run it, from inside ``self.attn``. Calling it
    in both places would run the k path and the cache write twice per step.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Any,
        spec: Any,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None,
        index_group_builder: SparseMLAIndexGroupBuilder | None,
        zero_kv_inputs: tuple[torch.Tensor, torch.Tensor],
        quant_config: QuantizationConfig | None = None,
        non_causal: bool = False,
        sliding_window: int | None = None,
        reduce_results: bool = True,
    ) -> None:
        # Do not call MistralMLAAttention.__init__: it constructs the inner
        # generic MLAAttention before this adapter can supply the outer MLA
        # modules required by AscendMLAImpl/AscendSFAImpl.
        nn.Module.__init__(self)
        if quant_config is None:
            quant_config = vllm_config.quant_config
        tp_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % tp_size == 0
        assert config.q_lora_rank is None, "q-LoRA is not supported"

        self.spec = spec
        self.num_local_heads = config.num_attention_heads // tp_size
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim if spec.use_rope else self.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.zero_kv_c, self.zero_k_pe = zero_kv_inputs

        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            config.num_attention_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        if not spec.shares_kv:
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                config.hidden_size,
                self.kv_lora_rank + (self.qk_rope_head_dim if spec.use_rope else 0),
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.kv_a_proj_with_mqa",
            )
            self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            config.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.o_proj",
        )
        self.ssmax = (
            SSMaxScaling(self.num_local_heads, tp_sharded=True) if getattr(config, "ssmax_scaling", False) else None
        )
        self._query_log_positions: torch.Tensor | None = None
        self.fuse_rope_ssmax = False
        self.indexer = (
            AscendMistralIndexer(
                vllm_config,
                config,
                spec,
                cast(torch.Tensor, topk_indices_buffer),
                prefix=f"{prefix}.indexer",
            )
            if spec.has_indexer
            else None
        )
        # Upstream fills these with an aux CUDA stream and its events; neither
        # exists on NPU, so they stay empty and the two run serially. Annotated
        # because nothing here ever puts an element in to infer from.
        self.indexer_stream = None
        self.indexer_events: list[Any] = []

        kv_sharing_target_layer_name = None
        if spec.shares_kv:
            layers_prefix = prefix.rsplit(".", 2)[0]
            kv_sharing_target_layer_name = f"{layers_prefix}.{spec.kv_source_layer}.self_attn.attn"

        mla_modules = MLAModules(
            kv_a_layernorm=getattr(self, "kv_a_layernorm", None),
            kv_b_proj=self.kv_b_proj,
            rotary_emb=None,
            o_proj=self.o_proj,
            fused_qkv_a_proj=None,
            kv_a_proj_with_mqa=getattr(self, "kv_a_proj_with_mqa", None),
            q_a_layernorm=None,
            q_b_proj=None,
            q_proj=self.q_proj,
            indexer=self.indexer,
            is_sparse=spec.use_sparse,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )
        self.attn = AscendMultiHeadLatentAttention(
            hidden_size=config.hidden_size,
            num_heads=self.num_local_heads,
            scale=self.qk_head_dim**-0.5,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=None,
            kv_lora_rank=self.kv_lora_rank,
            mla_modules=mla_modules,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=prefix,
            skip_topk=spec.use_sparse and not spec.has_indexer,
            non_causal_multi_token_decode=non_causal,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            sliding_window=sliding_window,
        )
        impl = self.attn.mla_attn.impl
        impl.prepare_query_hook = self._prepare_sfa_query
        impl.prepare_native_inputs_hook = self._prepare_sfa_inputs
        impl.select_k_rope_fusion_hook = self._select_k_rope_fusion

        install_log_positions_hook(self, impl)

        if _produces_topk_for_shared_layers(config, spec):
            if topk_indices_buffer is None:
                raise ValueError(
                    f"Mistral shared-index layers require topk_indices_buffer from producer layer {spec.layer_idx}."
                )
            # Ascend's indexer returns its TopK tensor directly. Persist only
            # the producer whose next layer reuses it; otherwise the shared
            # model-wide buffer remains uninitialized when skip_topk reads it.
            impl.use_index_cache = True

    def _prepare_sfa_inputs(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.spec.shares_kv:
            return hidden_states, None
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        if not self.spec.use_rope:
            kv = torch.nn.functional.pad(kv, (0, self.qk_rope_head_dim))
        return hidden_states, kv

    def _select_k_rope_fusion(
        self, attn_metadata: "AscendSFAMetadata", cache_dtype: torch.dtype
    ) -> "KRoPEFusion | None":
        # Eager dispatch costs more than the native rotation, so fuse only in FULL graphs.
        if (
            self.spec.use_rope
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 64
            and cache_dtype == torch.float8_e4m3fn
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decode_tokens > 0
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        ):
            return DeviceOperator.try_mistral_mla_key_rope
        return None

    def _prepare_sfa_query(
        self,
        projected_query: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        decode_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare the query lanes before SFA absorbs the content lane."""
        use_rope = self.spec.use_rope
        q = projected_query.view(-1, self.num_local_heads, self.qk_head_dim)
        ssmax = self.ssmax
        if ssmax is not None:
            log_positions = self._query_log_positions
            if log_positions is None:
                raise RuntimeError("Mistral Large 4 SFA query is missing log positions for SSMax.")
            # PIECEWISE can supply a padded buffer and only the logical query rows.
            if log_positions.shape[0] < q.shape[0]:
                raise RuntimeError(
                    f"Mistral Large 4 SFA query has {q.shape[0]} tokens but SSMax "
                    f"was handed {log_positions.shape[0]} log positions."
                )
            if log_positions.shape[0] != q.shape[0]:
                log_positions = log_positions[: q.shape[0]]
            if decode_only and use_rope and self.qk_nope_head_dim == self.qk_rope_head_dim == 64:
                fused = DeviceOperator.try_mistral_mla_query(q, log_positions, ssmax.s, ssmax.b, cos, sin)
                if fused is not None:
                    return fused

        # RoPE precedes SSMax to preserve the upstream intermediate rounding.
        if use_rope and cos is not None and sin is not None:
            rope = q[..., self.qk_nope_head_dim :]
            q[..., self.qk_nope_head_dim :] = self.attn.mla_attn.impl.rope_single(rope, cos, sin)
        if ssmax is not None:
            if use_rope:
                q = ssmax(q, log_positions)
            else:
                q = ssmax(q, log_positions, out_head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim)
        elif not use_rope:
            q = torch.nn.functional.pad(q, (0, self.qk_rope_head_dim))
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if use_rope and cos is not None and sin is not None:
            q_pe = q_pe.contiguous()
        return q_nope, q_pe

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        log_positions: torch.Tensor,
        rotary_emb: Any,
    ) -> torch.Tensor:
        del rotary_emb
        # The Ascend SFA impl runs the indexer itself and its generic contract
        # carries no log positions, so they travel as an explicit input to the
        # MLA custom op, which hands them to both SSMax users from inside the
        # op. Setting them as an attribute here instead would be wrong under
        # torch.compile: this forward is traced, and Dynamo replays attribute
        # writes after the compiled graph has already run the op, so SSMax
        # would scale by the previous step's positions. That failure is silent
        # — fluent, wrong output — everywhere except the first compiled step,
        # which raises because nothing has been set yet.
        return self.attn(positions, hidden_states, log_positions=log_positions)


class AscendMistralIndexer(MistralIndexer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Any,
        spec: MistralLayerSpec,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__(vllm_config, config, spec, topk_indices_buffer, prefix)
        self.indexer_use_rope = spec.indexer_use_rope
        quant_config = vllm_config.quant_config
        if quant_config is not None and quant_config.get_name() == "ascend":
            self.wk_weights_proj = MergedColumnParallelLinear(
                config.hidden_size,
                [self.head_dim, self.n_head],
                bias=False,
                quant_config=quant_config,
                disable_tp=True,
                prefix=f"{prefix}.wk_weights_proj",
            )
        prepare_indexer_for_ascend(self, config)

        def _get_attn_backend():
            return AscendSFAIndexerBackend

        self.k_cache.get_attn_backend = _get_attn_backend

    def get_ascend_indexer_backend_cls(self):
        return AscendMistralIndexerBackend


class AscendMistralIndexerBackend(AscendSFAIndexerBackend):
    """The Ascend DSA indexer, driven from Mistral's indexer module.

    ``AscendSFAIndexerBackend`` is not a reimplementation of the indexer: it
    borrows the upstream module's weights by attribute name and calls them.
    ``MistralIndexer`` already carries ``n_head``, ``head_dim``, ``wq_b``,
    ``wk_weights_proj`` and ``k_norm`` under exactly those names, because both
    designs descend from DeepSeek-V3.2's DSA. So the k path needs nothing: the
    base class calls ``wk_weights_proj`` and splits at ``head_dim``, which is
    Mistral's layout, and it calls ``k_norm`` as a module, so Mistral's
    ``LayerNorm`` with a bias costs nothing.

    Two things differ, and this subclass covers both.

    **The query.** DeepSeek's indexer shares the MLA's ``q_c`` — the output of
    ``q_a_layernorm`` over a q-LoRA projection. Mistral has no q-LoRA, so the
    fused prolog yields no ``q_c``; its indexer instead owns a ``q_input_norm``
    over the hidden states. The two are therefore decoupled, which is simpler:
    this backend computes ``q_input_norm(hidden_states)`` and ignores whatever
    ``q_c`` it is handed.

    **Scalable softmax.** Upstream scales the indexer query by
    ``s * log(pos + 1) + b`` after ``wq_b``. The Ascend ``forward`` has no
    ``log_positions`` parameter, so there is no hook; the scale is applied
    here, in the same place and the same order as upstream, over the positions
    the MLA custom op hands this backend for the step.
    """

    def __init__(self, vllm_indexer: AscendMistralIndexer, qk_rope_head_dim: int) -> None:
        super().__init__(vllm_indexer, qk_rope_head_dim if vllm_indexer.indexer_use_rope else 0)
        self.is_rope_neox_style = False
        # Kept so the q path and SSMax can run from the upstream module.
        self.q_input_norm = vllm_indexer.q_input_norm
        self.ssmax = vllm_indexer.ssmax
        # Set once per step from inside the MLA custom op, which carries the
        # step's log positions as an explicit input. The Ascend indexer
        # signature has nowhere to carry them itself, and setting them from the
        # traced model forward would hand this backend the previous step's
        # values once the model is compiled.
        self.log_positions: torch.Tensor | None = None
        self._enable_indexer_query_fusion = (
            self.enable_sparse_li_c8
            and self.c8_k_cache_dtype == torch.float8_e4m3fn
            and self.qk_rope_head_dim == 64
            and self.ssmax is not None
            and not self.ssmax.fused
            and not self.use_pcp
            and get_current_vllm_config().parallel_config.decode_context_parallel_size == 1
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        config = get_current_vllm_config()
        if (
            self.enable_sparse_li_c8
            and self.c8_k_cache_dtype == torch.float8_e4m3fn
            and self.head_dim == 128
            and not self.use_pcp
            and config.parallel_config.decode_context_parallel_size == 1
            and config.lora_config is None
            and get_current_hardware_profile().supports(HardwareCapability.INDEXER_QUANT_CACHE)
            and find_spec("cann_ops_transformer") is not None
        ):
            from cann_ops_transformer import ops

            self._fused_k_cache = getattr(ops, "indexer_quant_cache", None)

    def _select_execution_paths(
        self,
        k_hidden_states: torch.Tensor,
        indexer_metadata: AscendSFAIndexerMetadata,
        compute_topk: bool,
    ) -> tuple[torch.npu.Stream | None, bool, bool]:
        q_stream, fuse_cache, fuse_store = super()._select_execution_paths(
            k_hidden_states, indexer_metadata, compute_topk
        )
        decode_only = 0 < indexer_metadata.num_decode_tokens == indexer_metadata.num_actual_tokens
        return q_stream, fuse_cache and decode_only, fuse_store

    def mistral_q(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``q_input_norm``, then ``wq_b``, then SSMax — upstream's order."""
        q = self.wq_b(self.q_input_norm(hidden_states))[0]
        return self._scale_indexer_query(q.view(-1, self.n_head, self.head_dim))

    def _step_log_positions(self, num_tokens: int) -> torch.Tensor:
        """The step's log positions, trimmed to the rows this query holds.

        The hook delivers the model's token-shaped buffer, which carries graph
        padding. Under PIECEWISE ACL graphs the indexer sees only the logical
        query rows, because the runner hands attention the logical query length
        while the model itself runs on padded inputs. Only ever drop padding: a
        buffer shorter than the query is a real misalignment, and truncating
        the query to it would scale the wrong tokens.
        """
        if self.log_positions is None:
            raise RuntimeError(
                "Mistral Large 4 on Ascend: scalable softmax needs the step's "
                "log(positions + 1), which the attention module sets before "
                "the indexer runs. It was not set, so the query would go "
                "unscaled and long-context attention would flatten."
            )
        if self.log_positions.shape[0] < num_tokens:
            raise RuntimeError(
                f"Mistral Large 4 indexer query has {num_tokens} tokens but SSMax "
                f"was handed {self.log_positions.shape[0]} log positions."
            )
        if self.log_positions.shape[0] == num_tokens:
            return self.log_positions
        return self.log_positions[:num_tokens]

    def _scale_indexer_query(self, q: torch.Tensor) -> torch.Tensor:
        if self.ssmax is None:
            return q
        return self.ssmax(q, self._step_log_positions(q.shape[0]))

    def project_query(
        self,
        q_c: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        del q_c
        return self.apply_indexer_rope(self.mistral_q(hidden_states), cos, sin)

    def _project_query_and_weights(
        self,
        q_c: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._enable_indexer_query_fusion or self.ssmax is None or self.log_positions is None:
            return self.project_query(q_c, hidden_states, cos, sin), weights

        q = self.wq_b(self.q_input_norm(hidden_states))[0].view(-1, self.n_head, self.head_dim)
        log_positions = self._step_log_positions(q.shape[0])
        fused = DeviceOperator.try_mistral_indexer_query(
            q, weights, log_positions, self.ssmax.s, self.ssmax.b, cos, sin
        )
        if fused is not None:
            return fused
        return self.apply_indexer_rope(self._scale_indexer_query(q), cos, sin), weights


def prepare_indexer_for_ascend(indexer: nn.Module, config: Any) -> nn.Module:
    """Give ``MistralIndexer`` the three scalars the Ascend backend reads.

    ``AscendSFAIndexerBackend.__init__`` reads ``topk_tokens``,
    ``softmax_scale`` and ``q_lora_rank`` off the module it wraps. Mistral's
    indexer defines none of them:

    * ``topk_tokens`` is genuinely used (it sizes the top-k output and clamps
      the per-token lengths), and is ``config.index_topk``.
    * ``softmax_scale`` and ``q_lora_rank`` are assigned in the backend's
      constructor and never read anywhere in the file. They are set here so
      construction succeeds, with values that stay correct if that changes:
      the usual DSA scale, and ``None`` for a model with no q-LoRA — which is
      the value ``AscendSFAImpl`` already branches on.
    """
    indexer.topk_tokens = config.index_topk
    indexer.q_lora_rank = None
    indexer.softmax_scale = indexer.head_dim**-0.5
    return indexer


def adopt_ascend_modules(model: nn.Module) -> int:
    """Switch every attention module to the Ascend subclass, in place.

    Returns the number of KV-sharing layers the write skip was installed on, so
    a caller can check it against the config rather than trusting the walk.

    The subclass adds no state, so switching ``__class__`` after construction
    leaves parameters and buffers alone. The aux stream and its events are
    dropped here as well: they are built in upstream's constructor and are
    never used once the forward is serial.
    """
    shared = 0
    for module in model.modules():
        if not isinstance(module, MistralMLAAttention):
            continue
        if not isinstance(module, AscendMistralMLAAttention):
            module.__class__ = AscendMistralMLAAttention
        module.indexer_stream = None
        module.indexer_events = []
        if module.spec.shares_kv:
            adopt_shared_kv_skip(module)
            shared += 1
    return shared


def _reject_unsupported(vllm_config: VllmConfig) -> None:
    """Refuse the deployments this adapter has not been built for.

    Each of these would otherwise fail somewhere less obvious, or silently
    produce wrong numbers.
    """
    compilation_config = vllm_config.compilation_config

    if getattr(compilation_config.pass_config, "fuse_allreduce_rms", False):
        # defers_allreduce() would then leave sublayer outputs TP-partial and
        # fold the reduction into a fused CUDA/ROCm collective RMSNorm.
        raise NotImplementedError(
            "fuse_allreduce_rms is not supported for Mistral Large 4 on "
            "Ascend: the fused all-reduce RMSNorm it defers to is a "
            "CUDA/ROCm kernel."
        )


class AscendMistralSequenceParallelMoE(MistralMoE):
    """Mistral routing and shared experts with sequence-sharded activations."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        # Construct the runner with SP enabled from the start. Rebuilding it
        # after the upstream constructor would register the same layer twice.
        nn.Module.__init__(self)
        assert config.scoring_func == "softmax" and config.topk_method is None
        assert (config.n_group or 1) == 1, "Grouped top-k is not supported"
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config
        self.gate = GateLinear(
            config.hidden_size, config.n_routed_experts, out_dtype=torch.float32, prefix=f"{prefix}.gate"
        )
        # Ascend's shared-expert linears and runner jointly select TP weights
        # with AG/RS, or replicated weights with local-token computation.
        self.shared_experts = (
            MistralMLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )
            if config.n_shared_experts
            else None
        )
        self.experts = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="softmax",
            routed_scaling_factor=config.routed_scaling_factor,
            enable_eplb=parallel_config.enable_eplb,
            num_redundant_experts=parallel_config.eplb_config.num_redundant_experts,
            gate=self.gate,
            router_logits_dtype=torch.float32,
            is_sequence_parallel=True,
            reduce_results=reduce_results,
            shared_experts=self.shared_experts,
        )


class AscendMistralFlashCommModel(MistralLarge4Model):
    """Keep residual and MoE activations sharded between attention calls."""

    supports_aux_hidden_states_over_pp = True

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        if self.start_layer:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        elif inputs_embeds is not None:
            hidden_states = inputs_embeds
            residual = None
        else:
            assert input_ids is not None
            hidden_states = self.embed_input_ids(input_ids)
            residual = None
        num_tokens = hidden_states.shape[0]
        log_positions = torch.log(positions.to(torch.float32) + 1)
        is_sharded = False
        aux_hidden_states = self.collect_remote_aux_hidden_states(intermediate_tensors)
        for idx, layer in enumerate(islice(self.layers, self.start_layer, self.end_layer), self.start_layer):
            use_sp = getattr(layer, "use_flashcomm1", False)
            # Track layout explicitly: with one token, a TP shard and the
            # full input both have one row, so shape comparisons are unsafe.
            if use_sp and not is_sharded:
                hidden_states = sp_shard(hidden_states)
                if residual is not None:
                    residual = sp_shard(residual)
            elif is_sharded and not use_sp:
                hidden_states = sp_all_gather(hidden_states)[:num_tokens]
                residual = sp_all_gather(residual)[:num_tokens]
            is_sharded = use_sp
            hidden_states, residual = layer.input_norm(hidden_states, residual)
            if idx in self.aux_hidden_state_layers and (not self.start_layer or idx > self.start_layer):
                aux = sp_all_gather(residual)[:num_tokens] if is_sharded else residual
                aux_hidden_states.append(aux.clone())
            if use_sp:
                # Sparse MLA, SSMax and shared indexers consume full token
                # rows. Only the OProj partial sum is reduce-scattered.
                attn_input = sp_all_gather(hidden_states)[:num_tokens]
                hidden_states = layer.self_attn(positions, attn_input, log_positions, self.rotary_emb)
                hidden_states = sp_reduce_scatter(hidden_states)
                hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
                hidden_states = layer.mlp(hidden_states)
            else:
                hidden_states, residual = layer(positions, hidden_states, residual, log_positions, self.rotary_emb)
        if self.end_layer < len(self.layers):
            if is_sharded:
                hidden_states = sp_all_gather(hidden_states)[:num_tokens]
                residual = sp_all_gather(residual)[:num_tokens]
            if self.end_layer in self.aux_hidden_state_layers:
                aux_hidden_states.append(hidden_states + residual)
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )
        hidden_states, residual = self.layers[-1].residual_norm(self.norm, hidden_states, residual)
        if is_sharded:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
        if len(self.layers) in self.aux_hidden_state_layers:
            aux = sp_all_gather(residual)[:num_tokens] if is_sharded else residual
            aux_hidden_states.append(aux.clone())
        return (hidden_states, aux_hidden_states) if aux_hidden_states else hidden_states


class AscendMistralPipelineModel(AscendMistralFlashCommModel):
    """Build only this PP rank's decoder layers, retaining checkpoint indices."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        from vllm.models.mistral.mistral_large4.amd.model import MistralLarge4DecoderLayer

        nn.Module.__init__(self)
        config = self.config = vllm_config.model_config.hf_config
        self.layer_specs = get_layer_specs(config)
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens")
            if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config)
            else PPMissingLayer()
        )
        self.rotary_emb = MistralRotaryEmbedding(config, config.qk_rope_head_dim)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        topk = group = None
        if getattr(config, "index_topk", None) is not None:
            topk = torch.empty(max_tokens, config.index_topk, dtype=torch.int32)
            group = SparseMLAIndexGroupBuilder(topk, get_sparse_mla_index_group_max_rows(vllm_config))
        zero_kv = (torch.zeros(max_tokens, config.kv_lora_rank), torch.zeros(max_tokens, 1, config.qk_rope_head_dim))

        def make_layer(prefix: str) -> nn.Module:
            spec = self.layer_specs[extract_layer_index(prefix)]
            return MistralLarge4DecoderLayer(vllm_config, config, spec, prefix, topk, group, zero_kv)

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs), make_layer, prefix=f"{prefix}.layers"
        )
        local_specs = self.layer_specs[self.start_layer : self.end_layer]
        if not local_specs or (local_specs[0].use_sparse and not local_specs[0].has_indexer):
            raise ValueError(f"Mistral PP stage at {self.start_layer} must start with a local attention/indexer.")
        if any(not self.start_layer <= spec.kv_source_layer < self.end_layer for spec in local_specs):
            raise ValueError(
                "Mistral PP stage crosses a shared KV dependency. Use VLLM_PP_LAYER_PARTITION=35,37 for ML4."
            )
        self.norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if get_pp_group().is_last_rank else PPMissingLayer()
        )


@contextmanager
def _use_ascend_mistral_layers(
    quant_config: QuantizationConfig | None, *, use_sequence_parallel_moe: bool = False
) -> Iterator[None]:
    # Upstream hard-codes these constructors. Limit replacement to model
    # construction; remove the MoE replacement once upstream exposes SP hooks.
    from vllm.models.mistral.mistral_large4.amd import model as upstream_model

    quant_description = getattr(quant_config, "quant_description", None)
    # The indexer has its own LayerNorm bias parameters.
    norm_bias: AbstractContextManager[object] = (
        patch.object(
            quant_config,
            "rms_norm_has_bias",
            any(
                "norm.bias" in name and not name.endswith((".indexer.k_norm.bias", ".indexer.q_input_norm.bias"))
                for name in quant_description
            ),
            create=True,
        )
        if quant_description
        else nullcontext()
    )
    original_attention = upstream_model.MistralMLAAttention
    original_moe = upstream_model.MistralMoE
    try:
        upstream_model.MistralMLAAttention = AscendMistralMLAAttention
        if use_sequence_parallel_moe:
            upstream_model.MistralMoE = AscendMistralSequenceParallelMoE
        with norm_bias:
            yield
    finally:
        upstream_model.MistralMLAAttention = original_attention
        upstream_model.MistralMoE = original_moe


def _adopt_flashcomm1(model: MistralLarge4Model, vllm_config: VllmConfig) -> None:
    if not vllm_config.parallel_config.use_sequence_parallel_moe:
        return
    for layer in model.layers:
        if isinstance(getattr(layer, "mlp", None), MistralMoE):
            layer.use_flashcomm1 = True
            layer.self_attn.o_proj.reduce_results = False
    if not isinstance(model, AscendMistralFlashCommModel):
        model.start_layer, model.end_layer = 0, len(model.layers)
        model.__class__ = AscendMistralFlashCommModel


def validate_moe_parallelism(vllm_config: VllmConfig) -> None:
    """Check the MoE block against the layout it will actually run under.

    vLLM-Ascend overrides ``MoERunner`` and
    ``RoutedExperts`` in the out-of-tree custom-op registry, so upstream's
    ``FusedMoEFactory`` already builds the Ascend experts, router and
    dispatch/combine. Unlike Muse Spark there is no per-route norm to thread
    through the MLP stage, so ``enable_fused_mc2`` is left alone here: nothing
    needs an ``apply_gmm2`` boundary to survive.

    What is worth checking up front is the expert count against the
    expert-parallel group, because the failure otherwise surfaces inside the
    dispatch as a shape error.
    """
    parallel_config = vllm_config.parallel_config
    hf_config = vllm_config.model_config.hf_config
    num_experts = getattr(hf_config, "n_routed_experts", None)
    if not num_experts:
        return

    # vLLM builds the EP group over every MoE model's ranks either way; only
    # enable_expert_parallel actually shards the experts across it.
    if parallel_config.enable_expert_parallel:
        ep_size = get_ep_group().world_size
        if num_experts % ep_size:
            raise ValueError(
                f"Mistral Large 4 on Ascend needs its {num_experts} experts to "
                f"divide evenly across the {ep_size}-rank expert-parallel "
                f"group."
            )

    # Expert width 6144 is outside the MegaMoe window ([256, 4096] aligned to
    # 128), so the fused MoE declines and the generic grouped-matmul path runs.
    # That is correct, only slower, and the warning MegaMoe logs on its own
    # says nothing about why this model in particular misses it.
    moe_width = getattr(hf_config, "moe_intermediate_size", None)
    if moe_width is not None and not (256 <= int(moe_width) <= 4096):
        logger.info(
            "Mistral Large 4: expert width %s is outside the MegaMoe window "
            "[256, 4096], so the routed experts run on the generic "
            "grouped-matmul path rather than the fused one.",
            moe_width,
        )


class MistralLarge4MixtureOfExperts(MixtureOfExperts):
    """Model-level MoE bookkeeping that the EPLB controller reads.

    The per-layer half of EPLB needs no work here: upstream's ``MistralMoE``
    already forwards ``enable_eplb`` and ``num_redundant_experts`` into its
    ``FusedMoEFactory`` call, so the experts record their load and own a
    rewritable expert map. What is missing is the model-level view the
    controller looks for, and ``is_mixture_of_experts`` returns False without
    it, which would skip this model in silence.

    Unlike the DeepSeek and Kimi adapters there is nothing to copy the counts
    from: upstream's ``MistralLarge4ForCausalLM`` is not a
    ``MixtureOfExperts`` and its MoE block keeps no expert counts, so they are
    derived from the config here.
    """

    moe_mlp_layers: list[MistralMoE]

    def extract_moe_parameters(self, vllm_config: VllmConfig) -> None:
        config = vllm_config.model_config.hf_config
        eplb_config = vllm_config.parallel_config.eplb_config

        self.expert_weights: list[Sequence[torch.Tensor]] = []
        # Upstream asserts grouped top-k is off for this model, so every
        # expert sits in one group.
        self.num_expert_groups = getattr(config, "n_group", None) or 1

        # Only the MoE layers of this pipeline stage: a dense layer carries a
        # plain MistralMLP, and EPLB state and transfers are per stage.
        self.moe_mlp_layers = [
            layer.mlp for layer in self.model.layers if isinstance(getattr(layer, "mlp", None), MistralMoE)
        ]
        self.moe_layers = [moe.experts for moe in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)

        if not self.moe_mlp_layers:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_routed_experts = int(config.n_routed_experts)
        self.num_shared_experts = int(getattr(config, "n_shared_experts", 0) or 0)
        self.num_logical_experts = self.num_routed_experts
        self.num_redundant_experts = eplb_config.num_redundant_experts
        self.num_physical_experts = self.num_logical_experts + self.num_redundant_experts
        # vLLM refuses EPLB without expert parallelism, so the physical
        # experts are spread over exactly the expert-parallel group.
        self.num_local_physical_experts = self.num_physical_experts // get_ep_group().world_size

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        # Rebalancing and elastic EP reuse the per-rank expert weight slots
        # allocated at startup, so the local count cannot change.
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.experts.update_expert_map()


_MXFP8_BLOCK_SIZE = 32
_E8M0_EXPONENT_BIAS = 127
_DENSE_KV_PROJECTIONS = (".attention.wkv_a_with_mqa", ".attention.wkv_b")


def _restore_mxfp8_kv_projections(weights):
    """Restore MXFP8 KV projections for the dense MLA prolog and absorption."""
    pending: dict[str, tuple[str, torch.Tensor]] = {}
    for name, tensor in weights:
        projection, _, field = name.rpartition(".")
        is_mxfp8_weight = field == "weight" and tensor.dtype == torch.float8_e4m3fn
        if not projection.endswith(_DENSE_KV_PROJECTIONS) or not (is_mxfp8_weight or field == "weight_scale"):
            yield name, tensor
            continue

        # Weight and scale may come from different shards or in either order.
        previous = pending.pop(projection, None)
        if previous is None:
            pending[projection] = (field, tensor)
            continue
        previous_field, previous_tensor = previous
        if field == previous_field:
            raise ValueError(f"Duplicate MXFP8 tensor for {projection}: {field}")
        weight, scale = (tensor, previous_tensor) if is_mxfp8_weight else (previous_tensor, tensor)
        if (
            weight.ndim != 2
            or weight.shape[1] % _MXFP8_BLOCK_SIZE
            or scale.shape != (weight.shape[0], weight.shape[1] // _MXFP8_BLOCK_SIZE)
            or scale.dtype != torch.uint8
        ):
            raise ValueError(
                f"Invalid MXFP8 weight or E8M0 scale for {projection}: "
                f"weight {tuple(weight.shape)}, scale {tuple(scale.shape)} ({scale.dtype})"
            )

        # ModelSlim stores the E8M0 exponent bytes in a uint8 tensor.
        blocks = weight.to(device="cpu", dtype=torch.float32).unflatten(-1, (-1, _MXFP8_BLOCK_SIZE))
        exponents = scale.to(device="cpu", dtype=torch.int32) - _E8M0_EXPONENT_BIAS
        restored = torch.ldexp(blocks, exponents.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        yield f"{projection}.weight", restored

    if pending:
        raise ValueError(f"Incomplete MXFP8 KV projection weight and scale pairs: {sorted(pending)}")


@support_torch_compile
class AscendMistralLarge4ForCausalLM(MistralLarge4ForCausalLM, MistralLarge4MixtureOfExperts):
    """Mistral Large 4 with the Ascend paths adopted after construction.

    Upstream builds the attention modules inside its own constructors and
    offers no hook for the attention class, so they are switched afterwards.
    """

    supports_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        _reject_unsupported(vllm_config)
        validate_moe_parallelism(vllm_config)
        with _use_ascend_mistral_layers(
            vllm_config.quant_config, use_sequence_parallel_moe=vllm_config.parallel_config.use_sequence_parallel_moe
        ):
            if vllm_config.parallel_config.pipeline_parallel_size == 1:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            else:
                from vllm.models.mistral.mistral_large4.amd.model import _map_quant_config_layers

                nn.Module.__init__(self)
                config = self.config = vllm_config.model_config.hf_config
                if vllm_config.quant_config is not None:
                    _map_quant_config_layers(vllm_config.quant_config, prefix)
                self.model = AscendMistralPipelineModel(vllm_config, maybe_prefix(prefix, "model"))
                self.lm_head = (
                    ParallelLMHead(config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "lm_head"))
                    if get_pp_group().is_last_rank
                    else PPMissingLayer()
                )
                self.logits_processor = LogitsProcessor(
                    config.vocab_size, soft_cap=getattr(config, "softmax_tanh_gating", None)
                )
                self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
                    ["hidden_states", "residual"], config.hidden_size
                )
        # Upstream fails fast when an unsupported deployment asks for the
        # specialized decode; on Ascend it is never built, since its runtime is
        # HIP IPC and peer memory.
        self.model.specialized_decode_config = None
        self.model.specialized_decode = None
        _adopt_flashcomm1(self.model, vllm_config)

        shared = adopt_ascend_modules(self)
        specs = self.model.layer_specs
        if isinstance(self.model, AscendMistralPipelineModel):
            specs = specs[self.model.start_layer : self.model.end_layer]
        expected = sum(spec.shares_kv for spec in specs)
        if shared != expected:
            raise ValueError(
                f"Installed the KV-sharing write skip on {shared} layers, but "
                f"the config declares {expected}. Refusing to run: a missed "
                f"layer would overwrite the latent cache it borrows."
            )

        self.extract_moe_parameters(vllm_config)

    def get_model_state_cls(self):
        # Upstream returns MistralLarge4ModelState solely to construct the
        # HIP-only specialized decode after weight loading. Ascend disables
        # that path above and must retain its own MRV2 attention-metadata
        # builder for graph capture and execution.
        from vllm_ascend.worker.v2.model_states.default import AscendModelState

        return AscendModelState

    def load_weights(self, weights):
        vision_prefixes = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
        weights = ((name, tensor) for name, tensor in weights if not name.startswith(vision_prefixes))
        if isinstance(self.model, AscendMistralPipelineModel):
            start, end = self.model.start_layer, self.model.end_layer
            missing = tuple(
                ckpt
                for ckpt, module in (
                    ("tok_embeddings.", self.model.embed_tokens),
                    ("norm.", self.model.norm),
                    ("output.", self.lm_head),
                )
                if isinstance(module, PPMissingLayer)
            )
            weights = (
                (name, weight)
                for name, weight in weights
                if not name.startswith(missing)
                and (not name.startswith("layers.") or start <= int(name.split(".", 2)[1]) < end)
            )
        quant_config = get_current_vllm_config().quant_config
        if quant_config is not None and quant_config.get_name() == "ascend":
            weights = _restore_mxfp8_kv_projections(weights)
        loaded = super().load_weights(weights)
        # Mistral owns a shared MistralRotaryEmbedding rather than one of the
        # classes replaced by vLLM-Ascend's RoPE registry. Publish its final
        # LeRoPE-adjusted cache only after weight loading has rebuilt it;
        # attention metadata is constructed before the first model forward.
        # Refresh rather than record, because a reload rebuilds the LeRoPE
        # table and plain registration keeps the first one: the derived tables
        # would then scale every rotation with the pre-reload cache.
        rotary_emb = self.model.rotary_emb
        refresh_cos_and_sin_cache_interleaved(rotary_emb, rotary_emb.cos_sin_cache)
        return loaded


class AscendMistralLarge4DSparkForCausalLM(MistralLarge4DSparkForCausalLM):
    """Build Mistral Large 4's dense MLA DSpark draft with Ascend attention.

    The upstream draft imports the same AMD decoder layer as the target, but
    constructs it outside :class:`AscendMistralLarge4ForCausalLM`. Without the
    scoped constructor replacement below it falls back to the generic upstream
    MLA wrapper, which does not pass the Ascend backend's required MLA module
    contract and fails while looking up ``rotary_emb``.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_config = speculative_config.draft_model_config.hf_config
        # Validate before backend selection: a windowed DCP draft can fall
        # back to FIA and bypass the FlashMLA metadata builder's check.
        if vllm_config.parallel_config.decode_context_parallel_size > 1 and "sliding_attention" in (
            getattr(draft_config, "layer_types", None) or []
        ):
            raise ValueError(
                "Mistral Large 4 windowed DSpARK attention requires effective draft "
                "decode_context_parallel_size=1 on Ascend. Draft DCP window masking is not supported."
            )
        with _use_ascend_mistral_layers(vllm_config.quant_config):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

        # Draft attention must rotate with the same plain YaRN table as its
        # context KV writer. The target publishes a separate LeRoPE table.
        for layer in self.model.layers:
            impl = layer.self_attn.attn.impl
            # The MLA wrapper defaults to no rotation without a rotary module.
            impl.use_mla_rope = True
            impl.rope_metadata_source = self.model.rotary_emb

    @staticmethod
    def _normalize_draft_kv_cache(
        kv_cache: Any,
        kv_lora_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the NoPE/RoPE component views used by Ascend MLA writers."""
        while isinstance(kv_cache, (list, tuple)) and len(kv_cache) == 1:
            kv_cache = kv_cache[0]
        if isinstance(kv_cache, torch.Tensor):
            if kv_cache.shape[-1] <= kv_lora_rank:
                raise RuntimeError(
                    "Mistral DSpark fused MLA cache is missing its RoPE component: "
                    f"shape={tuple(kv_cache.shape)}, kv_lora_rank={kv_lora_rank}."
                )
            return (
                kv_cache[..., :kv_lora_rank],
                kv_cache[..., kv_lora_rank:],
            )
        if isinstance(kv_cache, (list, tuple)) and len(kv_cache) == 2:
            nope_cache, rope_cache = kv_cache
            if isinstance(nope_cache, torch.Tensor) and isinstance(rope_cache, torch.Tensor):
                return nope_cache, rope_cache
        raise RuntimeError(
            "Mistral DSpark expected a fused MLA cache or a two-component "
            f"NoPE/RoPE cache, got {type(kv_cache).__name__}."
        )

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: (
            torch.Tensor | list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None
        ) = None,
    ) -> None:
        """Write draft context KV with Ascend's component-cache operators.

        Upstream calls ``MLAAttentionImpl.do_kv_cache_update``, whose CUDA
        contract is one fused cache tensor. Model Runner V2 binds Ascend MLA
        as separate NoPE/RoPE cache views, so that helper cannot be used here.
        """
        if context_states.numel() == 0 or context_slot_mapping is None:
            return
        if context_positions.numel() != context_states.shape[0]:
            raise ValueError("Mistral DSpark context positions must match context rows.")
        if isinstance(context_slot_mapping, (list, tuple)) and len(context_slot_mapping) != len(self.model.layers):
            raise ValueError("context_slot_mapping must contain one entry per Mistral DSpark layer.")

        # Use the draft's plain-YaRN cache. The target has LeRoPE, so the
        # process-global target table is not valid for these dense draft layers.
        rotary = self.model.rotary_emb
        cos, sin = gather_mla_rope(rotary.cos_sin_cache, context_positions)

        # Resolve the one-tensor form into a per-layer sequence up front. A
        # bool flag plus a ternary leaves one branch holding the whole union,
        # so the tensor calls below have no type to resolve against.
        per_layer_slots: Sequence[torch.Tensor | None]
        if isinstance(context_slot_mapping, (list, tuple)):
            per_layer_slots = context_slot_mapping
        else:
            per_layer_slots = [context_slot_mapping] * len(self.model.layers)
        for layer_idx, layer in enumerate(self.model.layers):
            slots = per_layer_slots[layer_idx]
            if slots is None or slots.numel() == 0:
                continue
            if slots.numel() != context_states.shape[0]:
                raise ValueError("Mistral DSpark slot mapping must match context rows.")

            attn = layer.self_attn
            mla = attn.attn
            impl = mla.impl
            kv_cache = self._normalize_draft_kv_cache(mla.kv_cache, attn.kv_lora_rank)
            if impl._cache_requires_prolog_v3_writer(kv_cache):
                impl.exec_context_kv_prolog_v3(
                    context_states,
                    cos,
                    sin,
                    kv_cache,
                    slots,
                )
                continue

            kv_no_split = attn.kv_a_proj_with_mqa(context_states)[0]
            impl.exec_kv_prefill(
                kv_no_split,
                cos,
                sin,
                kv_cache,
                slots,
                is_draft_context=True,
            )

#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
"""Xlite integration module for vLLM-Ascend."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import regex as re
import torch
import torch.nn as nn
import torch_npu
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config
from vllm.v1.worker.utils import extract_layer_index
from xlite._C import (
    AttnDSA,
    AttnHybridGdn,
    AttnHybridKda,
    AttnMetaV2,
    AttnMHA,
    AttnMLA,
    Runtime,
    ScoringFuncSigmoid,
    ScoringFuncSoftmax,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, get_kv_cache_compression_ratio
from vllm_ascend.ops.rotary_embedding import AscendRotaryEmbedding
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.xlite.utils import (
    _DUMMY_TENSOR,
    WeightGetterConfig,
    XModel,
    XModelConfig,
    _TensorRepr,
    get_dotted_attr,
    get_layer_weights,
    has_real_tensor,
    is_dummy_tensor,
    set_dummy_tensor,
    transform_weights,
)

if TYPE_CHECKING:
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.xlite.xlite_model_runner import XliteModelRunnerV2

    XliteModelRunner: TypeAlias = XliteModelRunnerV2


def _legacy_group_specs(group: Any) -> tuple[Any, ...]:
    group_spec = group.kv_cache_spec
    per_layer_specs = getattr(group_spec, "kv_cache_specs", None)
    return tuple(per_layer_specs.values()) if per_layer_specs is not None else (group_spec,)


KVCacheInput: TypeAlias = list[torch.Tensor] | dict[str, Any]
XliteForwardResult: TypeAlias = torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]


_architecture_strategy_map: dict[str, type[XliteModelBase]] = {}
"""Mapping from model architecture names in `config.json` to their corresponding xlite adapter classes."""


class XliteModelBase(ABC):
    """Base adapter for converting vLLM models into xlite runtime models.

    Subclasses are responsible for mapping architecture-specific configuration and weights into the `xlite._C.Model`
    interface.

    Attributes:
        npu_runner (XliteModelRunner): The NPU model runner instance.
        npu_runnable (nn.Module): The original runnable model used by vLLM-ascend. Used as the source of truth for
            weight extraction for xlite model construction.
        vllm_config (VllmConfig): The configuration object provided by vLLM. Used to build xlite configuration at
            runtime.
        device (torch.device): The device on which the model is loaded. Typically an Ascend NPU device.
        dtype (torch.dtype): The data type used for model weights and computations. Derived from `vllm_config`.
        rotary_embed (AscendRotaryEmbedding | None): The rotary embedding module extracted from the NPU runnable model.
        xlite_config (XModelConfig): Native xlite configuration object populated by subclasses.
        xlite_model (XModel): Native xlite model container populated by subclasses.
        rope_cossin_cache (torch.Tensor): Precomputed RoPE frequency cache tensor for rotary positional embeddings.
    """

    _supported_architectures: Sequence[str] | str
    """The list of model architecture names (from HuggingFace `config.json` "architectures" field) supported by this
    adapter. Used for automatic adapter selection and registration."""
    _decoder_layer_mlp_module: str = "mlp"
    """The module name used to identify MLP modules (including MoE) in the decoder layers (nn.Module) of the runnable
    model: e.g., in `Glm4MoeForCausalLM`, the MLP modules need to be accessed via `.model.layers[i].mlp`, thus `mlp`."""
    _structured_kv_cache: bool = False
    """Whether this adapter consumes structured per-layer KV cache views."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Automatically register subclasses in the architecture strategy map."""
        arcs = getattr(cls, "_supported_architectures", None)
        if arcs is None:
            raise ValueError(f"XliteModel subclass {cls.__name__} must define _supported_architectures attribute.")
        if isinstance(arcs, str):
            arcs = [arcs]
        for arc in arcs:
            if arc in _architecture_strategy_map:
                raise ValueError(f"Duplicate xlite adapter for architecture {arc}: {_architecture_strategy_map[arc]}")
            _architecture_strategy_map[arc] = cls
        super().__init_subclass__(**kwargs)

    def __init__(self, npu_runner: XliteModelRunner, vllm_config: VllmConfig) -> None:
        """Initialize the xlite model adapter.

        Args:
            npu_runner (XliteModelRunner): The NPU model runner instance.
            vllm_config (VllmConfig): Runtime configuration used for model setup.

        Notes:
            The constructor stores the runnable model and vLLM config, and prepares empty xlite configuration and model
            containers for subclass-specific population.
        """
        self.npu_runner: XliteModelRunner = npu_runner
        self.npu_runnable: nn.Module = npu_runner.fallback_model
        self.vllm_config = vllm_config
        self.device = self.npu_runner.device
        self.dtype = vllm_config.model_config.dtype
        # full mode: xlite handle all mixed and decode batches; otherwise, xlite only handle decode batches (roughly)
        self.full_mode: bool = get_ascend_config().xlite_graph_config.full_mode
        self.rotary_embed: AscendRotaryEmbedding | None = self._get_rope()
        if self.rotary_embed:
            logger.info_once(
                "xlite: found rotary embedding module `%s` in the NPU runnable.",
                re.sub(r"\s+", " ", repr(self.rotary_embed).replace("\n", "").strip()),
            )
        else:
            logger.warning_once("xlite: no rotary embedding module found in `%s`", self.npu_runnable)

        self.xlite_config = XModelConfig()
        self.xlite_model = XModel()
        self._build_model_config()
        self._build_model()
        self.xlite_model.init(self.xlite_config, torch.distributed.get_rank())
        self.rope_cossin_cache = self._precompute_rope_cache()

        if torch.distributed.get_rank() == 0:
            logger.info_once("xlite: built model config: %s", self.xlite_config)
            logger.info_once("xlite: built model weights: %s", self.xlite_model)

    def __del__(self) -> None:
        self.npu_runner = None  # type: ignore[assignment]
        self.npu_runnable = None  # type: ignore[assignment]

    @abstractmethod
    def extract_kv_cache(self, kv_caches: KVCacheInput, /) -> list[tuple[torch.Tensor, ...]]:
        """Extract xlite-compatible KV cache from the vLLM-ascend KV cache.

        Two real contracts behind this one hook: regular adapters (Standard line) receive the
        legacy flat per-layer tensor list; hybrid adapters (HybridXliteBase, V2-only) receive
        the runner's ``name -> view`` mapping and resolve ownership from the ``layers.<N>`` names.

        Args:
            kv_caches: The KV cache from the upstream vLLM/vLLM-ascend (flat list or name mapping).

        Returns:
            list[tuple[torch.Tensor, ...]]: The KV cache in the format expected by xlite model implementations.
        """

    @abstractmethod
    def _build_model_config(self) -> None:
        """Build architecture-specific xlite model configuration.

        This method extracts necessary configuration attributes from the vLLM config (e.g., HuggingFace metadata) and
        populates an xlite :class:`ModelConfig` object.

        Returns:
            None: `self` attribute :attr:`xlite_config` is updated in-place.
        """

    @abstractmethod
    def _build_model(self) -> None:
        """Build architecture-specific xlite model weights.

        This method traverses the runnable model's parameters and maps them into the xlite :class:`Model` interface
        according to the architecture's specific structure.

        Returns:
            None: `self` attribute :attr:`xlite_model` is updated in-place.

        Notes:
            :meth:`_build_model_config` should be called prior to this method to ensure the xlite configuration is
            populated before weight mapping.
        """

    def _get_layers_and_model_prefix(self) -> tuple[Sequence[nn.Module], str]:
        """Extract transformer layers and parameter prefix from runnable.

        Returns:
            tuple[Sequence[nn.Module], str]: A pair of `(layers, model_prefix)` for model traversal.
        """
        if hasattr(self.npu_runnable, "language_model"):
            layers = cast(
                Sequence[nn.Module], get_dotted_attr(self.npu_runnable.language_model, "model.layers", default=[])
            )
            prefix = "language_model."
        else:
            layers = cast(Sequence[nn.Module], get_dotted_attr(self.npu_runnable, "model.layers", default=[]))
            prefix = ""
        return layers, prefix

    def _get_rope(self, layer_idx: int = 0) -> AscendRotaryEmbedding | None:
        """Extract the rotary embedding module from the NPU runnable model :data:`npu_runnable`.

        Args:
            layer_idx (int): The index of the transformer layer to extract the rotary embedding from. Defaults to 0.

        Returns:
            AscendRotaryEmbedding | None: The rotary embedding module found in the specified transformer layer, or None
            if not found.
        """
        layers, _ = self._get_layers_and_model_prefix()
        rotary_embed: AscendRotaryEmbedding | None = get_dotted_attr(layers, f"{layer_idx}.self_attn.rotary_emb")
        if not rotary_embed:
            logger.warning_once("xlite adapter: Rotary embedding not found in the model layers. RoPE will be disabled.")
        return rotary_embed

    def _precompute_rope_cache(self) -> torch.Tensor:
        """Precomputes frequency-based complex exponential values for rotary positional embeddings (RoPE).

        This method generates the RoPE frequency cache (cosine and sine values) required by the xlite attention
        implementation. The cache should be precomputed on the NPU device to avoid unnecessary host-device transfers
        during inference.

        Returns:
            torch.Tensor: The precomputed RoPE frequency cache tensor ready for use in xlite attention computations.

        Notes:
            :meth:`_build_model_config` should be called prior to this method.
        """
        if not self.rotary_embed:
            return torch.empty(2, dtype=torch.float32, device=self.device)
        cossin_cache: torch.Tensor | None = getattr(self.rotary_embed, "cossin_cache", None)
        if not isinstance(cossin_cache, torch.Tensor):
            cossin_cache = self.rotary_embed._compute_cos_sin_cache()
        return cossin_cache.to(dtype=torch.float32, device=self.device)

    @staticmethod
    def is_tensor_nz(t: torch.Tensor) -> bool:
        """Check if a tensor is in NZ format.

        Args:
            t (torch.Tensor): The tensor to check.

        Returns:
            bool: True if the tensor is in NZ format, False otherwise.
        """
        format = torch_npu.get_npu_format(t)  # type: ignore[attr-defined]
        return format == torch_npu.Format.FRACTAL_NZ  # type: ignore[attr-defined]

    @classmethod
    def probe_nz(cls, tensors: Sequence[torch.Tensor] | None) -> bool:
        """Whether a bound per-layer slot is NZ, sampled from its first real entry.

        Masked-out layers hold the 1-D `_DUMMY_TENSOR` placeholder, so the leading entry is not
        necessarily a weight; the format check must skip those.
        """
        logger.warning_once(
            "xlite: probe_nz is deprecated and will be removed once the required xlite reaches "
            "0.3.0; the backend auto-detects NZ weights since 0.2.0rc5."
        )
        if not tensors:
            return False
        first_real = next((t for t in tensors if t.ndim >= 2), None)
        return first_real is not None and cls.is_tensor_nz(first_real)

    @staticmethod
    def all_tensors_zero(tensors: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...] | None) -> bool:
        """Check if all tensors in the list/tuple are zero tensors (dummies ignored).

        Args:
            tensors (torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...] | None): The tensors to check.

        Returns:
            bool: True if all tensors are zero tensors (or empty), False otherwise.
        """
        if tensors is None:
            return True
        if not isinstance(tensors, (list, tuple)):
            tensors = [tensors]
        tensors = [t for t in tensors if not is_dummy_tensor(t)]
        if len(tensors) == 0:
            return True
        return all(torch.allclose(t, t.new_zeros(1)) for t in tensors)

    @staticmethod
    def _transform_deq_scale(deq_scale: torch.Tensor) -> torch.Tensor:
        """Repack a dequantization scale into the fixpipe hardware's expected format.

        Data is stored in ``uint64_t``: the upper 32 bits are 0 and the lower 32 bits hold an FP32 value whose lower 10
        bits are not involved in computation, making the effective data format TF32.

        Args:
            deq_scale (torch.Tensor): The original dequantization scale tensor.

        Returns:
            torch.Tensor: The repacked scale tensor for fixpipe computation.
        """
        if deq_scale.dtype == torch.int64:
            return deq_scale
        deq_scale_fp32 = deq_scale.to(torch.float32)
        scale = deq_scale_fp32.new_zeros(deq_scale.shape[0] * 2)
        scale[0::2] = deq_scale_fp32[0::1]
        return scale

    @property
    def hf_text_config(self) -> PretrainedConfig:
        """Convenience property to access HuggingFace text configuration from vLLM config.

        Returns:
            PretrainedConfig: The HuggingFace text configuration object extracted from vLLM config.
        """
        hf_config = self.vllm_config.model_config.hf_text_config
        return cast(PretrainedConfig, getattr(hf_config, "text_config", hf_config))

    @property
    def hf_vision_config(self) -> PretrainedConfig | None:
        """Convenience property to access HuggingFace vision configuration from vLLM config, if exists.

        Returns:
            PretrainedConfig | None: The HuggingFace vision configuration object extracted from vLLM config, or None if
                not present.
        """
        return getattr(self.vllm_config.model_config.hf_config, "vision_config", None)

    # ---- attention metadata ----------------------------------------------------------------

    def _resolve_attn_group_ids(self, kv_cache_groups: Sequence[Any]) -> tuple[int, list[int]]:
        """Resolve the main full-attention group id and extra family group ids (default: group 0)."""
        return 0, []


class StandardXliteModel(XliteModelBase):
    """xlite adapter base for standard architectures.

    This is the *de facto* base adapter for all xlite-supported architectures. Configurations for various model types,
    dense and MoE, are included.

    Subclasses of :class:`XliteModelBase`, i.e., xlite model adapters, should inherit from :class:`StandardXliteModel`,
    unless there is a major divergence.

    **Developer Guide**: The :class:`StandardXliteModel` class is the library base for xlite adapters: weight binding
    is split into per-slot-family methods (``_bind_embed_norm_head``/``_bind_layer_norms``/``_bind_mha_attn``/
    ``_bind_dense_mlp``/``_bind_moe_common``/``_bind_quant_scales``), and :meth:`_build_model` is the template that
    calls them. Adapters with a different layer mix (e.g. hybrid KDA) pair :class:`HybridXliteBase` with the closest
    regular base and override only the per-family hooks. For :meth:`_build_model_config`, override it in the subclass
    only if the architecture has unique configuration needs.
    """

    _supported_architectures = [
        "LlamaForCausalLM",
        "Qwen2ForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3VLForConditionalGeneration",
    ]

    _shared_experts_module: str = "shared_experts"
    """Module name of the shared-expert MLP inside the decoder-layer MLP."""
    _quant_attn_probe_slot: str = "mha_qkv"
    """Slot probed for the quantized full-attention weight layout (MLA adapters probe mla_qkv_a)."""
    _eplb_active: bool = False
    """Whether the upstream EPLB state was bound (set by :meth:`_bind_eplb`)."""

    @dataclass(frozen=True)
    class _MatmulSlot:
        """One matmul binding: source path plus its row/dtype/quant contract."""

        xlite: str
        source: str
        row_window: tuple[int, int] | None = None
        row_repack: Callable[[torch.Tensor], torch.Tensor] | None = None
        weight_dtype: torch.dtype | None = None
        allow_quant: bool = True

    def _build_model_config(self) -> None:
        xlite_config, vllm_config, hf_config = self.xlite_config, self.vllm_config, self.hf_text_config

        xlite_config.vocab_size = hf_config.vocab_size
        xlite_config.hidden_size = hf_config.hidden_size
        xlite_config.n_layers = hf_config.num_hidden_layers
        xlite_config.n_heads = hf_config.num_attention_heads
        xlite_config.n_kv_heads = hf_config.num_key_value_heads
        if hasattr(hf_config, "head_dim"):
            xlite_config.head_dim = hf_config.head_dim
        else:
            xlite_config.head_dim = hf_config.hidden_size // hf_config.num_attention_heads
        xlite_config.rope_head_dim = self.rotary_embed.rotary_dim if self.rotary_embed else xlite_config.head_dim
        xlite_config.norm_eps = hf_config.rms_norm_eps
        if hasattr(hf_config, "rope_theta"):
            xlite_config.rope_theta = hf_config.rope_theta
        else:
            xlite_config.rope_theta = getattr(hf_config, "rope_parameters", {}).get("rope_theta", 10000.0)
        # head_dim is meaningless for latent-attention configs (the adapter declares None);
        # those adapters set head_dim/softmax_scale themselves.
        if xlite_config.head_dim:
            xlite_config.softmax_scale = xlite_config.head_dim**-0.5
        xlite_config.n_dense_layers = hf_config.num_hidden_layers
        xlite_config.intermediate_size = hf_config.intermediate_size
        xlite_config.def_tp_size = tp_size = get_tensor_model_parallel_world_size()
        xlite_config.def_dp_size = vllm_config.parallel_config.data_parallel_size
        try:
            ep_word_size = get_ep_group().world_size
            xlite_config.moe_ep_size = ep_word_size if vllm_config.parallel_config.enable_expert_parallel else 1
            xlite_config.moe_tp_size = 1 if vllm_config.parallel_config.enable_expert_parallel else ep_word_size
        except AssertionError:
            xlite_config.moe_ep_size, xlite_config.moe_tp_size = 1, 1
        xlite_config.experts_weight_transpose = True

        xlite_config.attn_type = AttnMHA
        xlite_config.scoring_func = ScoringFuncSoftmax
        xlite_config.weight_nz = get_ascend_config().weight_nz_mode == 2
        xlite_config.max_seq_len = vllm_config.model_config.max_model_len
        xlite_config.block_size = vllm_config.cache_config.block_size

        # configure runtime token budgets between xlite full/decode-only modes with respect to speculative decoding
        # NOTE: for profiling runs (e.g., graph capturing), the following configurations might need further adjustments
        scheduler_config, spec_config = vllm_config.scheduler_config, vllm_config.speculative_config
        max_num_active_seqs = getattr(scheduler_config, "max_num_active_seqs", None) or scheduler_config.max_num_seqs
        xlite_config.max_batch_size = vllm_config.scheduler_config.max_num_seqs
        xlite_config.num_spec_tokens = num_spec_tokens = spec_config.num_speculative_tokens if spec_config else 0
        draft_slots = spec_config.max_num_new_slots_for_drafting if spec_config else 0
        max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        max_num_scheduled_tokens = scheduler_config.max_num_scheduled_tokens or max_num_batched_tokens
        max_num_scheduled_tokens = min(max_num_scheduled_tokens, max_num_batched_tokens)
        if get_ascend_config().xlite_graph_config.full_mode:
            max_m = max_num_batched_tokens  # all request must confine to this budget per forward pass
        else:
            # xlite only handles decode batches - drafter's additional slots consume the same scheduler input budget
            max_m = max(
                min(n * (num_spec_tokens + 1), max_num_scheduled_tokens, max_num_batched_tokens - n * draft_slots)
                for n in range(1, max_num_active_seqs + 1)
            )
        xlite_config.max_m = (max_m + tp_size - 1) // tp_size * tp_size  # round up to nearest multiple of tp_size

        rope_parameters = getattr(hf_config, "rope_parameters", {})
        xlite_config.deepstack_num_level = len(getattr(self.hf_vision_config, "deepstack_visual_indexes", []))
        xlite_config.mrope_section = rope_parameters.get("mrope_section", [])
        xlite_config.mrope_interleaved = rope_parameters.get("mrope_interleaved", False)
        xlite_config.aux_layer_ids = self._resolve_aux_layer_ids()
        self.quantization = vllm_config.quant_config is not None

    def _build_model(self) -> None:
        layers, model_prefix = self._get_layers_and_model_prefix()
        self._bind_embed_norm_head(model_prefix)
        self._bind_layer_norms(layers)
        self._bind_mha_attn(layers)
        self._bind_dense_mlp(layers)
        self._bind_moe_common(layers)
        # Norm bias terms stay inline: only Standard-family architectures carry optional
        # layernorm biases, and the raises=True probe must not run for hybrid adapters.
        with self.xlite_model.condition(lambda tensors: not self.all_tensors_zero(tensors)):
            xlite_model = self.xlite_model
            xlite_model.norm_bias = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.norm.bias", raises=True)
            xlite_model.attn_norm_bias = get_layer_weights(layers, "input_layernorm.bias")
            xlite_model.mlp_norm_bias = get_layer_weights(layers, "post_attention_layernorm.bias")
        if self.quantization:
            self._bind_quant_scales(layers)

    def _norm_fn(self) -> Callable[[torch.Tensor], torch.Tensor] | None:
        """Layer-norm transform hook (Gemma-style adapters return :meth:`_gemma_norm`)."""
        return None

    def _apply_norm(self, weight: torch.Tensor) -> torch.Tensor:
        """Apply the adapter's layer-norm transform to one weight tensor."""
        norm_fn = self._norm_fn()
        return norm_fn(weight) if norm_fn is not None else weight

    def _bind_embed_norm_head(self, model_prefix: str) -> None:
        """Bind the token embedding, final RMSNorm and (tied or separate) lm_head."""
        xlite_model = self.xlite_model
        xlite_model.embed = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.embed_tokens.weight", raises=True)
        norm = get_dotted_attr(self.npu_runnable, f"{model_prefix}model.norm.weight", raises=True)
        xlite_model.norm = self._apply_norm(norm)
        if self.vllm_config.model_config.hf_config.tie_word_embeddings:
            xlite_model.head = xlite_model.embed
        else:
            xlite_model.head = get_dotted_attr(self.npu_runnable, f"{model_prefix}lm_head.weight", raises=True)

    def _bind_layer_norms(self, layers: Sequence[nn.Module]) -> None:
        """Bind per-layer input/post-attention norms."""
        self.xlite_model.attn_norm = [self._apply_norm(w) for w in get_layer_weights(layers, "input_layernorm.weight")]
        self.xlite_model.mlp_norm = [
            self._apply_norm(w) for w in get_layer_weights(layers, "post_attention_layernorm.weight")
        ]

    def _bind_dense_mlp(self, layers: Sequence[nn.Module]) -> None:
        """Bind the dense MLP slots (MoE layers carry no gate_up_proj and are skipped)."""
        mlp_prefix = self._decoder_layer_mlp_module
        self.init_matmul_weights(layers, "mlp_up_gate", f"{mlp_prefix}.gate_up_proj")
        self.init_matmul_weights(layers, "mlp_down", f"{mlp_prefix}.down_proj")

    def _bind_moe_common(self, layers: Sequence[nn.Module]) -> None:
        """Router gate and routed/shared expert slots shared by all MoE adapters.

        Under dynamic EPLB (and CANN mega-moe) the quant methods replace the packed expert weights
        with per-expert ``*_list`` clones — the tensors the rebalance loop migrates in place — so the
        bindings fall back to them (first non-empty name wins, no-ops when the lists are absent).
        """
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        mlp_prefix = self._decoder_layer_mlp_module
        xlite_model.gate = get_layer_weights(layers, f"{mlp_prefix}.gate.weight")
        xlite_config.gate_captured = self.probe_nz(xlite_model.gate)
        xlite_model.gate_bias = get_layer_weights(
            layers,
            f"{mlp_prefix}.gate.e_score_correction_bias",
            f"{mlp_prefix}.e_score_correction_bias",  # for MiniMax-2.x compatibility
            post_processor=lambda b: b.to(torch.float32),  # numerical stability in the xlite backend
        )
        se = f"{mlp_prefix}.{self._shared_experts_module}"
        self.init_matmul_weights(layers, "se_up_gate", f"{se}.gate_up_proj")
        self.init_matmul_weights(layers, "se_down", f"{se}.down_proj")
        # Shared-expert gating is a per-model module (absent in most Standard-family
        # architectures); missing modules filter out to an empty list.
        xlite_model.se_gate = get_layer_weights(layers, f"{mlp_prefix}.shared_expert_gate.weight")
        re_prefix = f"{mlp_prefix}.experts.routed_experts"
        re_kwargs: WeightGetterConfig = {"secondary_flattening": f"{re_prefix}.local_num_experts"}
        # W4A8's fused scale-bias rows bound first: their presence marks the int4 format, whose
        # `*_list` entries load as int8 (int4x2) instead of the int32 the backend re-views INT4.
        xlite_model.re_up_gate_scale_bias = get_layer_weights(
            layers, f"{re_prefix}.w13_scale_bias", f"{re_prefix}.w13_scale_bias_list", **re_kwargs
        )
        xlite_model.re_down_scale_bias = get_layer_weights(
            layers, f"{re_prefix}.w2_scale_bias", f"{re_prefix}.w2_scale_bias_list", **re_kwargs
        )
        is_int4_packed = bool(xlite_model.re_up_gate_scale_bias)

        def view_int4_packed(weight: torch.Tensor) -> torch.Tensor:
            # A zero-copy storage re-view, so bound list entries stay live across rebalances;
            # non-contiguous entries fall through to `get_layer_weights`' contiguity check.
            if is_int4_packed and weight.dtype == torch.int8 and weight.is_contiguous():
                return weight.view(torch.int32)
            return weight

        re_kwargs["post_processor"] = view_int4_packed
        xlite_model.re_up_gate = get_layer_weights(
            layers, f"{re_prefix}.w13_weight", f"{re_prefix}.w13_weight_list", **re_kwargs
        )
        xlite_model.re_down = get_layer_weights(
            layers, f"{re_prefix}.w2_weight", f"{re_prefix}.w2_weight_list", **re_kwargs
        )
        xlite_config.experts_weight_nz = self.probe_nz(xlite_model.re_up_gate)
        self._bind_eplb(layers, re_prefix)

    def _bind_eplb(self, layers: Sequence[nn.Module], re_prefix: str) -> None:
        """Bind the upstream EPLB layer state (Model Runner V2, ``--enable-eplb``).

        Every MoE layer's router carries an :class:`AscendEplbLayerState` whose tensors the upstream
        rebalance loop updates in place, so binding them zero-copy keeps the zero-captured backend
        live across rearrangements:

        - ``expert_replica_routing_table`` ``[num_rows, n_routed_experts]``: the logical→physical
          map. The backend remaps gate outputs row-wise (``table[t % num_rows][L]``), byte-parity
          with the native ``ascend_eplb_map_to_physical`` including the replica rotation. Bound
          whenever the state is present — rearrangement may permute experts across ranks even with
          zero redundant experts.
        - ``expert_load_view`` ``[num_experts]``: per-forward expert token counts the backend
          accumulates, gated by the shared ``should_record_tensor``. Without it the upstream
          policies would rebalance on an all-zero load window.

        The legacy V1 ``eplb_config`` EPLB (``DYNAMIC_EPLB`` env, ``log2phy``) is a different,
        deprecated machinery and is not supported.

        Raises:
            ValueError: If redundant experts are allocated without the upstream EPLB layer state,
                if the linked xlite backend predates the EPLB binding contract, or if a resolved
                state tensor is not a contiguous int32 tensor of the expected shape (only such
                tensors can be bound zero-copy and tracked in place).
        """
        xlite_config, xlite_model = self.xlite_config, self.xlite_model
        experts = next((routed for layer in layers if (routed := get_dotted_attr(layer, re_prefix)) is not None), None)
        if experts is None or (moe_config := get_dotted_attr(experts, "moe_config")) is None:
            return
        num_redundant_experts = moe_config.num_experts - moe_config.num_logical_experts

        tables: list[torch.Tensor] = []
        loads: list[torch.Tensor] = []
        record_flag: torch.Tensor | None = None
        for layer in layers:
            routed = get_dotted_attr(layer, re_prefix)
            if routed is None:  # dense layer, aligned with the `gate` binding
                continue
            table = get_dotted_attr(routed, "router.eplb_state.expert_replica_routing_table")
            load = get_dotted_attr(routed, "router.eplb_state.expert_load_view")
            if table is None or table.numel() == 0 or load is None:
                continue
            if (
                table.dtype != torch.int32
                or not table.is_contiguous()
                or table.shape[-1] != xlite_config.n_routed_experts
            ):
                raise ValueError(
                    f"xlite: unsupported EPLB routing table (dtype={table.dtype}, shape={tuple(table.shape)}, "
                    f"contiguous={table.is_contiguous()}); expected a contiguous int32 tensor whose last dim is "
                    f"[{xlite_config.n_routed_experts}] so it can be bound zero-copy and tracked across rebalances."
                )
            if load.dtype != torch.int32 or not load.is_contiguous() or load.shape[0] != moe_config.num_experts:
                raise ValueError(
                    f"xlite: unsupported EPLB expert-load view (dtype={load.dtype}, shape={tuple(load.shape)}); "
                    f"expected a contiguous int32 tensor of shape [{moe_config.num_experts}]."
                )
            if (
                record_flag is None
                and (record_flag := get_dotted_attr(routed, "router.eplb_state.should_record_tensor")) is not None
            ):
                # vLLM #37234 made the flag a 0-dim bool scalar: bool and int8 share 1-byte
                # storage, so view zero-copy as a 1-element int8 tensor — the backend reads one
                # byte (the low byte covers int32 too) and the controller's in-place fill_() stays
                # visible through the view.
                if record_flag.dtype == torch.bool:
                    record_flag = record_flag.view(torch.int8).view(1)
                if record_flag.dtype not in (torch.int32, torch.int8) or record_flag.numel() != 1:
                    raise ValueError(
                        f"xlite: unsupported EPLB record flag (dtype={record_flag.dtype}, "
                        f"shape={tuple(record_flag.shape)}); expected an int32/int8/bool scalar tensor."
                    )
                if record_flag.ndim != 1:
                    record_flag = record_flag.view(1)
            tables.append(table)
            loads.append(load)

        if not tables:
            if num_redundant_experts > 0:
                raise ValueError(
                    f"xlite: {num_redundant_experts} redundant experts are allocated but no upstream EPLB layer "
                    "state was found on the MoE layers; xlite EPLB requires Model Runner V2 with --enable-eplb "
                    "(the legacy V1 eplb_config path is not supported)."
                )
            return
        if (num_moe_layers := xlite_config.n_layers - xlite_config.n_dense_layers) != len(tables):
            raise ValueError(
                f"xlite: EPLB expert map count mismatch: {len(tables)} maps for {num_moe_layers} MoE layers."
            )
        if record_flag is None:
            raise ValueError("xlite: EPLB layer state carries no shared should_record_tensor.")
        if not all(
            hasattr(xlite_model, attr) for attr in ("expert_replica_routing_table", "expert_load", "record_expert_load")
        ):
            raise ValueError(
                "xlite: the linked xlite backend does not implement the EPLB binding contract "
                "(Model.expert_replica_routing_table / expert_load / record_expert_load); "
                "EPLB cannot be enabled for xlite."
            )
        xlite_config.num_redundant_experts = num_redundant_experts
        xlite_model.expert_replica_routing_table = tables
        xlite_model.expert_load = loads
        xlite_model.record_expert_load = record_flag
        self._eplb_active = True
        logger.info_once(
            "xlite: EPLB active (%d redundant experts); bound per-layer routing tables, expert-load views and the "
            "record flag; rebalances update them in place.",
            num_redundant_experts,
        )

    def _bind_expert_scales(self, layers: Sequence[nn.Module]) -> None:
        """Deq-scale tables for the routed experts (quantized adapters).

        Under EPLB the per-expert clones the rebalance loop migrates in place are the live tensors
        (W8A8: ``w13_weight_scale_fp32_list``; W4A8: int64 bit patterns, which pass the fixpipe
        repack through unchanged and thus stay live).
        """
        re_prefix = f"{self._decoder_layer_mlp_module}.experts.routed_experts"
        re_kwargs: WeightGetterConfig = {"secondary_flattening": f"{re_prefix}.local_num_experts"}
        xlite_model = self.xlite_model
        re_kwargs["post_processor"] = self._transform_deq_scale
        xlite_model.re_up_gate_scale = get_layer_weights(
            layers,
            f"{re_prefix}.w13_weight_scale",
            f"{re_prefix}.w13_weight_scale_fp32_list",
            f"{re_prefix}.w13_weight_scale_list",
            **re_kwargs,
        )
        xlite_model.re_down_scale = get_layer_weights(
            layers, f"{re_prefix}.w2_weight_scale", f"{re_prefix}.w2_weight_scale_list", **re_kwargs
        )
        # W8A8's fp32 scales are packed into the fixpipe layout as a load-time copy, which no
        # executed rearrangement refreshes; W4A8's int64 bit patterns are bound zero-copy (live).
        if self._eplb_active and any(s.dtype == torch.float32 for s in xlite_model.re_up_gate_scale):
            logger.warning_once(
                "xlite: EPLB + W8A8: the packed deq scales are a load-time snapshot of the migrated fp32 "
                "scale lists and go stale across an executed rearrangement (until the backend consumes "
                "raw fp32 scales); prefer BF16 for dynamic EPLB or keep step_interval beyond the "
                "serving horizon."
            )

    def _bind_quant_scales(self, layers: Sequence[nn.Module]) -> None:
        """Quant flags plus routed-expert deq-scale tables (quantized adapters)."""
        xlite_config = self.xlite_config
        xlite_config.quant_attn_weight_nz = self.probe_nz(getattr(self.xlite_model, self._quant_attn_probe_slot))
        xlite_config.quant_attn_weight_transpose = True
        self._bind_expert_scales(layers)

    def _bind_mha_attn(
        self,
        layers: Sequence[nn.Module],
        mask: Sequence[bool] | None = None,
        row_repack: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Bind MHA/GQA attention slots: qkv(+bias), o_proj, and optional q/k norm.

        ``mask`` keeps every slot list index-aligned with the (hybrid) layer list; ``row_repack``
        repacks fused qkv rows to the C++ layout and is applied to the bias side tensors alike.
        """
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        self.init_matmul_weights(layers, "mha_qkv", "self_attn.qkv_proj", mask=mask, row_repack=row_repack)
        self.init_matmul_weights(layers, "attn_out", "self_attn.o_proj", mask=mask)
        # With a mask, list length no longer means "exists" — probe for real tensors.
        with xlite_model.condition(has_real_tensor):
            xlite_model.mha_q_norm = get_layer_weights(
                layers, "self_attn.q_norm.weight", mask=mask, post_processor=self._apply_norm
            )
            xlite_model.mha_k_norm = get_layer_weights(
                layers, "self_attn.k_norm.weight", mask=mask, post_processor=self._apply_norm
            )
            xlite_config.qk_norm = has_real_tensor(xlite_model.mha_q_norm) and has_real_tensor(xlite_model.mha_k_norm)
        with xlite_model.condition(lambda tensors: not self.all_tensors_zero(tensors)):
            xlite_model.mha_qkv_bias = get_layer_weights(
                layers, "self_attn.qkv_proj.bias", mask=mask, post_processor=row_repack
            )
            xlite_config.qkv_bias = has_real_tensor(xlite_model.mha_qkv_bias)
            if xlite_config.qk_norm:
                xlite_model.mha_q_norm_bias = get_layer_weights(layers, "self_attn.q_norm.bias", mask=mask)
                xlite_model.mha_k_norm_bias = get_layer_weights(layers, "self_attn.k_norm.bias", mask=mask)

    def _ensure_nd(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return ``tensor`` in ND layout (row ops on FRACTAL_NZ tensors would corrupt data)."""
        if torch_npu.get_npu_format(tensor) == torch_npu.Format.FRACTAL_NZ:  # type: ignore[attr-defined]
            return torch_npu.npu_format_cast(tensor, torch_npu.Format.ND)  # type: ignore[attr-defined]
        return tensor

    def _slot_transform(self, slot: _MatmulSlot, tensor: torch.Tensor) -> torch.Tensor:
        """Apply the slot's row contract to one real weight/side tensor."""
        if tensor.ndim == 0 or tensor.numel() == 0:
            return tensor
        if slot.row_window is not None:
            start, length = slot.row_window
            tensor = self._ensure_nd(tensor)[start : start + length].contiguous()
        if slot.row_repack is not None:
            tensor = slot.row_repack(tensor)
        if slot.weight_dtype is not None:
            tensor = self._ensure_nd(tensor).to(slot.weight_dtype)
        return tensor

    def _slot_deq_transform(self, slot: _MatmulSlot, tensor: torch.Tensor) -> torch.Tensor:
        """Slot row contract followed by the fixpipe repack, for deq_scale-like side tensors."""
        return self._transform_deq_scale(self._slot_transform(slot, tensor))

    def init_matmul_weights(
        self,
        layers: Sequence[nn.Module],
        xlite_prefix: str,
        model_prefix: str,
        *,
        mask: Sequence[bool] | None = None,
        row_window: tuple[int, int] | None = None,
        row_repack: Callable[[torch.Tensor], torch.Tensor] | None = None,
        weight_dtype: torch.dtype | None = None,
        allow_quant: bool = True,
        quantized: bool | None = None,
    ) -> None:
        """Bind one matmul slot: main weight plus quant side tensors when the model is quantized."""
        quantized = self.quantization if quantized is None else quantized
        slot = self._MatmulSlot(
            xlite_prefix,
            model_prefix,
            row_window=row_window,
            row_repack=row_repack,
            weight_dtype=weight_dtype,
            allow_quant=allow_quant,
        )
        source = slot.source
        row_contract = partial(self._slot_transform, slot)
        deq_contract = partial(self._slot_deq_transform, slot)
        setattr(
            self.xlite_model,
            slot.xlite,
            get_layer_weights(layers, f"{source}.weight", mask=mask, post_processor=row_contract),
        )
        if not quantized:
            return

        # DSA's indexer has shared layers (no own weights), so `mask` pads them with `_DUMMY_TENSOR`; the list is
        # thus never empty and a naive `len() > 0` check would misclassify dynamic-quant matmuls as static. Static
        # quant is when `aclnn_input_scale_reciprocal` exists and at least one entry is a real (non-dummy) tensor.
        input_scale = get_layer_weights(layers, f"{source}.aclnn_input_scale_reciprocal", mask=mask)
        if not slot.allow_quant:
            scale_path = f"{source}.weight_scale"
            scales = input_scale if has_real_tensor(input_scale) else get_layer_weights(layers, scale_path, mask=mask)
            if has_real_tensor(scales):
                raise ValueError(
                    f"xlite: {source} is quantized in this checkpoint, but only native-dtype weights are supported"
                )
        static = has_real_tensor(input_scale)
        if static:
            setattr(self.xlite_model, f"{slot.xlite}_input_scale", input_scale)
            setattr(
                self.xlite_model,
                f"{slot.xlite}_input_offset",
                get_layer_weights(layers, f"{source}.aclnn_input_offset", mask=mask),
            )
            setattr(
                self.xlite_model,
                f"{slot.xlite}_quant_bias",
                get_layer_weights(layers, f"{source}.quant_bias", mask=mask, post_processor=row_contract),
            )
        deq_source = f"{source}.deq_scale" if static else f"{source}.weight_scale"
        setattr(
            self.xlite_model,
            f"{slot.xlite}_deq_scale",
            get_layer_weights(layers, deq_source, mask=mask, post_processor=deq_contract),
        )

    def _precompute_rope_cache(self) -> torch.Tensor:
        # TODO: remove the type conversion once `xlite` accepts and defaults the cache in FP32 format
        return super()._precompute_rope_cache().to(dtype=self.dtype, device=self.device)

    def extract_kv_cache(self, kv_caches: KVCacheInput, /) -> list[tuple[torch.Tensor, ...]]:
        if not isinstance(kv_caches, list):
            raise TypeError("xlite: standard adapters require a flat KV cache list")
        kv_caches = kv_caches[: 2 * self.xlite_config.n_layers]
        if wrong_dims := set(cache.shape[-1] for cache in kv_caches) - set([self.xlite_config.head_dim]):
            raise ValueError(f"xlite: kv_cache dimension mismatch (wrong dims: {', '.join(map(str, wrong_dims))})")
        return [(k_cache, v_cache) for k_cache, v_cache in zip(kv_caches[0::2], kv_caches[1::2])]

    def _resolve_aux_layer_ids(self) -> list[int]:
        """EAGLE3 aux capture layers from the spec config (or the loaded model's default)."""
        spec_config = self.vllm_config.speculative_config
        if spec_config is None or not getattr(self.npu_runner, "use_aux_hidden_state_outputs", False):
            return []
        layers = get_eagle3_aux_layers_from_config(spec_config)
        if not layers:
            model = self.npu_runner.model
            get_default_layers = getattr(model, "get_eagle3_default_aux_hidden_state_layers", None)
            if not callable(get_default_layers) or not (layers := get_default_layers()):
                raise RuntimeError(
                    f"{type(model).__name__} provides no aux hidden-state layers; set "
                    "eagle_aux_hidden_state_layer_ids in the speculative config."
                )
        # sorted(set(...)): parity with the native `set_aux_hidden_state_layers`,
        # which feeds the drafter ascending, deduplicated layer ids.
        return sorted(set(layers))


class QwenMoeXliteModel(StandardXliteModel):
    """xlite adapter for Qwen MoE architectures."""

    _supported_architectures = ["Qwen3MoeForCausalLM", "Qwen3VLMoeForConditionalGeneration"]

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.n_dense_layers = 0
        xlite_config.n_routed_experts = hf_config.num_experts
        xlite_config.n_shared_experts = 0
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
        xlite_config.norm_topk_prob = hf_config.norm_topk_prob


class Glm4MoeXliteModel(StandardXliteModel):
    """xlite adapter for GLM4 MoE architectures."""

    _supported_architectures = ["Glm4MoeForCausalLM"]

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.n_dense_layers = getattr(hf_config, "first_k_dense_replace", 0)
        xlite_config.n_routed_experts = hf_config.n_routed_experts
        xlite_config.n_shared_experts = hf_config.n_shared_experts
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
        xlite_config.norm_topk_prob = hf_config.norm_topk_prob
        xlite_config.scoring_func = ScoringFuncSigmoid
        xlite_config.route_scale = hf_config.routed_scaling_factor


class HybridXliteBase(StandardXliteModel):
    """Base for hybrid KDA (linear attention) + full-attention adapters (Qwen3.5 / GLM5).

    Owns only the hybrid-attention differences: the KDA-vs-full layer split and the two
    per-family binding hooks, the KDA config, and the metadata/cache plumbing (AttnMetaV2
    family tables built from the runner's raw persistent block tables, plus the structured
    per-layer KV cache mapping). Common weight binding (embed/norm/head, layer norms, dense
    MLP, MoE, quant scales) comes from :class:`StandardXliteModel`.
    """

    _supported_architectures: list[str] = []  # abstract base: not a concrete adapter
    _structured_kv_cache = True
    _kda_attn_module: str = "self_attn"
    """Module name of the KDA (linear-attention) module inside the decoder layer (`linear_attn` in Qwen3.5)."""
    _kda_layer_type: str = "linear_attention"
    """Decoder-layer marker classifying the KDA (linear-attention) family."""

    def _pin_cache_geometry(self, backends: Sequence[type]) -> int:
        """Pin kernel page geometry before Model.init() copies the config.

        ``cache_config.block_size`` is only final after the platform's
        update_block_size_for_backend(); executor init runs it, but its
        hybrid/dtype alignment phases may still move it past any earlier
        snapshot, so re-run it here and pick the kernel page every backend
        in ``backends`` supports as a factor of the manager page. Rounding
        max_seq_len up to whole manager pages keeps the native block-table
        rows page-complete; the planner then budgets the final page's unused
        columns while vLLM keeps its requested model-length limit.

        Returns:
            int: the kernel block size, so subclasses can assemble family
            ``block_sizes`` vectors with per-family entries.
        """
        from vllm.platforms import current_platform
        from vllm.utils.math_utils import cdiv
        from vllm.v1.worker.utils import select_common_block_size

        current_platform.update_block_size_for_backend(self.vllm_config)
        manager_block_size = self.vllm_config.cache_config.block_size
        kernel_block_size = select_common_block_size(manager_block_size, backends)
        self.xlite_config.block_size = kernel_block_size
        self.xlite_config.max_seq_len = cdiv(self.xlite_config.max_seq_len, manager_block_size) * manager_block_size
        return kernel_block_size

    # ---- model loading ---------------------------------------------------------------------

    def _get_rope(self, layer_idx: int = 0) -> AscendRotaryEmbedding | None:
        """Scan forward: hybrid models may start with a KDA layer that has no ``rotary_emb``."""
        layers, _ = self._get_layers_and_model_prefix()
        for i in range(layer_idx, len(layers)):
            if (rotary_embed := get_dotted_attr(layers, f"{i}.self_attn.rotary_emb")) is not None:
                return rotary_embed
        logger.warning_once("xlite adapter: Rotary embedding not found in the model layers. RoPE will be disabled.")
        return None

    def _init_hybrid_layers(self, layers: Sequence[nn.Module]) -> list[int]:
        """KDA layer indices: the runnable modules' ``layer_type`` when present on every layer,
        else the HF config's ``layer_types`` padded (e.g. the MTP tail layer) as full attention."""
        module_types = [getattr(layer, "layer_type", None) for layer in layers]
        if all(t is not None for t in module_types):
            types: Sequence[Any] = module_types
        else:
            # HF layer_types may carry extra MTP-tail entries; drop them.
            types = list(getattr(self.hf_text_config, "layer_types", []) or [])[: len(layers)]
            types += ["full_attention"] * (len(layers) - len(types))
        return [i for i, t in enumerate(types) if t == self._kda_layer_type]

    def _bind_kda_layer_weights(self, layers: Sequence[nn.Module], kda_mask: Sequence[bool]) -> None:
        """Bind the KDA/linear-attention slots (``kda_mask`` marks KDA layers)."""
        raise NotImplementedError

    def _bind_full_layer_weights(self, layers: Sequence[nn.Module], full_mask: Sequence[bool]) -> None:
        """Bind the full-attention slots (``full_mask`` marks full-attention layers)."""
        raise NotImplementedError

    def _bind_shared_weights(self, layers: Sequence[nn.Module]) -> None:
        """Dense MLP, MoE common slots, then quant scales when quantized; extras via override."""
        self._bind_dense_mlp(layers)
        self._bind_moe_common(layers)
        if self.quantization:
            self._bind_quant_scales(layers)

    def _build_model(self) -> None:
        layers, model_prefix = self._get_layers_and_model_prefix()
        self._bind_embed_norm_head(model_prefix)
        self._bind_layer_norms(layers)
        self.kda_layers = self._init_hybrid_layers(layers)
        kda_set = set(self.kda_layers)
        self.full_attn_layers = [i for i in range(self.xlite_config.n_layers) if i not in kda_set]
        # C++ DeriveLayerTypes/_kv cache slots key off these per-layer lists.
        self.xlite_config.kda_layers = list(self.kda_layers)
        self.xlite_config.full_attn_layers = list(self.full_attn_layers)
        kda_mask = [i in kda_set for i in range(len(layers))]
        full_mask = [not m for m in kda_mask]
        self._bind_kda_layer_weights(layers, kda_mask)
        self._bind_full_layer_weights(layers, full_mask)
        self._bind_shared_weights(layers)

    # ---- attention metadata ----------------------------------------------------------------

    def _resolve_attn_group_ids(self, kv_cache_groups: Sequence[Any]) -> tuple[int, list[int]]:
        """Resolve the main full-attention group id and extra Mamba/kpool family group ids."""
        groups = list(enumerate(kv_cache_groups))

        def is_mamba(group: Any) -> bool:
            specs = _legacy_group_specs(group) if vllm_version_is("0.34.0") else group.distinct_specs
            return any(isinstance(spec, MambaSpec) for spec in specs)

        main_gid = next(
            (gid for gid, group in groups if not is_mamba(group)),
            groups[0][0] if groups else 0,
        )
        extra_gids = [gid for gid, group in groups if is_mamba(group)]
        return main_gid, extra_gids

    # ---- structured KV cache ---------------------------------------------------------------

    @staticmethod
    def _expect_cache_shape(cache: torch.Tensor, tail: Sequence[int], name: str, layer: int) -> torch.Tensor:
        """Validate a runner cache view of shape ``[slots, *tail]``."""
        if cache.dim() != len(tail) + 1 or tuple(cache.shape[1:]) != tuple(tail):
            raise ValueError(
                f"xlite hybrid: layer {layer} {name} {tuple(cache.shape)} does not match [slots, {tuple(tail)}]"
            )
        return cache

    def _make_full_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build the full-attention family tuple for one layer (adapter-specific)."""
        raise NotImplementedError

    def _make_kda_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build the linear-attention (KDA/GDN) state tuple for one layer (adapter-specific)."""
        raise NotImplementedError

    def _validate_kda_pool(
        self, conv: torch.Tensor, ssm: torch.Tensor, layer: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate the KDA pool pair against the native layer's declared state contract.

        The native layer (patched into Qwen3.5's GDN, native in GLM5's KDA) is the sole shape and
        dtype authority; its declared shapes already include the speculative lookahead (`num_spec`).
        GLM5's RecoverSSM keeps its correction/record buffers inside the layer (not in the KV
        cache), so the cache contract is exactly 2 states.
        """
        layers, _ = self._get_layers_and_model_prefix()
        attn = getattr(layers[layer], self._kda_attn_module)
        state_shapes = attn.get_state_shape()
        if len(state_shapes) != 2:
            raise ValueError(
                f"xlite hybrid: layer {layer} native KDA declares {len(state_shapes)} states "
                "(expected 2; RecoverSSM records must stay out of the KV cache)"
            )
        conv_shape, ssm_shape = state_shapes
        conv = self._expect_cache_shape(conv, tuple(conv_shape), "conv pool", layer)
        ssm = self._expect_cache_shape(ssm, tuple(ssm_shape), "ssm pool", layer)
        if conv.shape[0] != ssm.shape[0] or conv.shape[0] == 0:
            raise ValueError(f"xlite hybrid: layer {layer} conv/ssm slot counts differ or are empty")
        state_dtypes = attn.get_state_dtype()
        conv_dtype, ssm_dtype = state_dtypes[0], state_dtypes[1]
        if conv.dtype != conv_dtype:
            raise ValueError(f"xlite hybrid: layer {layer} conv pool must be {conv_dtype}, got {conv.dtype}")
        if ssm.dtype != ssm_dtype:
            raise ValueError(f"xlite hybrid: layer {layer} ssm pool must be {ssm_dtype}, got {ssm.dtype}")
        return conv, ssm

    def extract_kv_cache(self, kv_caches: KVCacheInput, /) -> list[tuple[torch.Tensor, ...]]:
        """Map the runner's ``name -> view`` cache mapping to per-layer family tuples.

        Resolve ownership from the name (`layers.<N>`) so group-by-group registration cannot swap
        hybrid states. The legacy flat list cannot express hybrid ownership — this adapter is V2-only.
        """
        if not isinstance(kv_caches, dict):
            raise TypeError("xlite hybrid: structured adapters require a named KV cache mapping")
        by_layer: defaultdict[int, list[Any]] = defaultdict(list)
        for name, cache in kv_caches.items():
            try:
                layer_id = extract_layer_index(name)
            except (AssertionError, ValueError) as exc:
                raise ValueError(f"xlite: cannot resolve the owning layer from KV cache name {name!r}.") from exc
            by_layer[layer_id].append(cache)
        result: list[tuple[torch.Tensor, ...]] = []
        for layer in range(self.xlite_config.n_layers):
            entries = by_layer.get(layer, [])
            if not entries:
                raise ValueError(f"xlite hybrid: no KV cache registered for layer {layer}")
            if layer in self.full_attn_layers:
                result.append(self._make_full_layer_cache(layer, entries))
            else:
                result.append(self._make_kda_layer_cache(layer, entries))
        logger.info_once("xlite hybrid: registered kv caches: %s", _TensorRepr(result, max_it=None))
        return result


class Qwen35XliteModel(HybridXliteBase):
    """xlite adapter for Qwen3.5: hybrid GatedDeltaNet (KDA) linear attention + GQA full attention.

    Binds the vLLM-sharded weights to the xlite layouts: Gemma-style RMSNorm ``x * (1 + w)`` is
    converted to the standard ``x * w`` (:meth:`_gemma_norm`); the full-attention ``qkv_proj``
    rows ``[q|gate interleaved, k, v]`` are repacked to ``[Q|K|V|Gate]`` (``attn_output_gate``);
    the fused GDN ``in_proj_qkvz``/``in_proj_ba`` rows ``[q|k|v|z]``/``[b|a]`` are split into the
    C++ ``linear_in_proj_qkv/z/b/a`` slots.

    Metadata is assembled into :class:`AttnMetaV2` with ``block_tables = [main paged KV, mamba
    state indices]`` and a single main ``slot_mapping``.
    """

    # "Qwen3_5*ForConditionalGeneration": the open-weight checkpoints are the VLM-wrapped
    # architectures (text_config + vision tower); text layers resolve via the shared
    # language_model.* prefix path and the ViT stays on the native inputs_embeds route.
    _supported_architectures = [
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    ]
    _shared_experts_module = "shared_expert"
    _kda_attn_module = "linear_attn"

    def _build_model_config(self) -> None:
        # Qwen3.5 MoE text configs carry only moe_intermediate_size (no dense FFN field); fill
        # the slot before the base builder reads it -- unused when first_k_dense_replace == 0,
        # i.e. every layer routes through the experts.
        if not hasattr(self.hf_text_config, "intermediate_size"):
            self.hf_text_config.intermediate_size = self.hf_text_config.moe_intermediate_size
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        if getattr(self.vllm_config.parallel_config, "prefill_context_parallel_size", 1) > 1:
            raise NotImplementedError("xlite qwen3.5: prefill context parallelism is not supported.")

        layers, _ = self._get_layers_and_model_prefix()
        if any(getattr(layer, "layer_scale", False) for layer in layers):
            raise NotImplementedError("xlite qwen3.5: layer_scale checkpoints are not supported.")
        full_attn = next(
            (layer.self_attn for layer in layers if getattr(layer, "layer_type", "") == "full_attention"), None
        )
        if full_attn is None:
            raise ValueError("xlite qwen3.5: no full-attention layer found in the runnable model.")

        # Hybrid dispatch (KDA linear attention + GQA full attention).
        xlite_config.attn_type = AttnHybridGdn
        xlite_config.full_attention_interval = getattr(hf_config, "full_attention_interval", 4)
        xlite_config.linear_num_k_heads = hf_config.linear_num_key_heads
        xlite_config.linear_num_v_heads = hf_config.linear_num_value_heads
        xlite_config.linear_key_head_dim = hf_config.linear_key_head_dim
        xlite_config.linear_value_head_dim = hf_config.linear_value_head_dim
        xlite_config.linear_conv_kernel_dim = hf_config.linear_conv_kernel_dim
        # Derive from the native attention module instead of assuming every Qwen3.5 is gated.
        xlite_config.attn_output_gate = bool(getattr(full_attn, "attn_output_gate", True))
        # qk_norm / qkv_bias follow the actual weights, probed by _bind_mha_attn
        # (the vllm Qwen3Next qkv_proj is built with bias=False).
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

        xlite_config.block_sizes = [self._pin_cache_geometry([AscendAttentionBackend])]

        # MoE (Qwen3_5MoeForCausalLM only; the dense model keeps the Standard all-dense defaults).
        if getattr(hf_config, "num_experts", 0):
            xlite_config.n_dense_layers = getattr(hf_config, "first_k_dense_replace", 0)
            xlite_config.n_routed_experts = hf_config.num_experts
            xlite_config.n_act_experts = hf_config.num_experts_per_tok
            xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
            xlite_config.norm_topk_prob = getattr(hf_config, "norm_topk_prob", True)
            xlite_config.scoring_func = ScoringFuncSoftmax
            xlite_config.route_scale = 1.0
            xlite_config.n_shared_experts = 1

    @staticmethod
    def _gemma_norm(weight: torch.Tensor) -> torch.Tensor:
        """Gemma RMSNorm ``x * (1 + w)`` -> standard RMSNorm ``x * w`` for the xlite kernels."""
        return (weight.float() + 1.0).to(weight.dtype).contiguous()

    def _norm_fn(self) -> Callable[[torch.Tensor], torch.Tensor] | None:
        # All Qwen3.5 RMSNorms are Gemma-style: convert x*(1+w) -> x*w.
        return self._gemma_norm

    def _bind_full_layer_weights(self, layers: Sequence[nn.Module], full_mask: Sequence[bool]) -> None:
        """GQA weights: repack qkv_proj ``[q|gate interleaved, k, v]`` to ``[Q|K|V|Gate]``."""
        xlite_config = self.xlite_config
        full_attn = layers[self.full_attn_layers[0]].self_attn
        head_dim = getattr(full_attn, "head_dim", None) or xlite_config.head_dim
        assert head_dim is not None
        head_dim = int(head_dim)
        # Prefer the native module's TP-local kv size over re-deriving it from the HF config.
        kv_size = (
            int(getattr(full_attn, "kv_size", 0))
            or max(1, self.hf_text_config.num_key_value_heads // xlite_config.def_tp_size) * head_dim
        )

        def _repack_qkv(w: torch.Tensor) -> torch.Tensor:
            """Repack ``[q|gate interleaved, k, v]`` rows; also used for 1-D quant side tensors."""
            if w.numel() == 0 or not xlite_config.attn_output_gate:
                return w  # native [Q|K|V] is already the C++ layout.
            w = self._ensure_nd(w)  # split/reshape/cat need the ND row-major view
            rows = w.shape[0]
            # Derive the local q rows from the tensor itself so a global/local q_size mismatch
            # cannot silently skip the repack.
            local_q_rows = (rows - 2 * kv_size) // 2
            local_heads = local_q_rows // head_dim
            if local_q_rows <= 0 or local_heads * head_dim != local_q_rows:
                raise ValueError(f"xlite qwen3.5: invalid qkv rows={rows} (kv_size={kv_size}, head_dim={head_dim})")
            tail = w.shape[1:]
            q_gate, k_w, v_w = w.split([2 * local_q_rows, kv_size, kv_size], dim=0)
            qg = q_gate.reshape(local_heads, 2, head_dim, *tail)
            # C++ mha_qkv layout: [Q|K|V|Gate].
            return torch.cat(
                [qg[:, 0].reshape(local_q_rows, *tail), k_w, v_w, qg[:, 1].reshape(local_q_rows, *tail)], dim=0
            ).contiguous()

        self._bind_mha_attn(layers, mask=full_mask, row_repack=_repack_qkv)

    def _bind_kda_layer_weights(self, layers: Sequence[nn.Module], kda_mask: Sequence[bool]) -> None:
        """KDA weights: in_proj_qkvz -> [q|k|v] + z, in_proj_ba -> b + a, plus conv/gate/out."""
        xlite_model = self.xlite_model
        hf_config = self.hf_text_config
        tp_size = self.xlite_config.def_tp_size
        k_dim = hf_config.linear_key_head_dim
        v_dim = hf_config.linear_value_head_dim
        n_k_local = max(1, hf_config.linear_num_key_heads // tp_size)
        n_v_local = max(1, hf_config.linear_num_value_heads // tp_size)
        kdl, vdl = n_k_local * k_dim, n_v_local * v_dim

        # Fused rows [q|k|v|z] and [b|a]; the row slice also cuts their quant side tensors.
        kda_slots = [
            ("linear_in_proj_qkv", "linear_attn.in_proj_qkvz", (0, 2 * kdl + vdl)),
            ("linear_in_proj_z", "linear_attn.in_proj_qkvz", (2 * kdl + vdl, vdl)),
            ("linear_in_proj_b", "linear_attn.in_proj_ba", (0, n_v_local)),
            ("linear_in_proj_a", "linear_attn.in_proj_ba", (n_v_local, n_v_local)),
            ("linear_out_proj", "linear_attn.out_proj", None),
        ]
        for xlite_prefix, source, row_window in kda_slots:
            self.init_matmul_weights(layers, xlite_prefix, source, mask=kda_mask, row_window=row_window)
        xlite_model.linear_conv1d = get_layer_weights(layers, "linear_attn.conv1d.weight", mask=kda_mask)
        xlite_model.linear_a_log = get_layer_weights(layers, "linear_attn.A_log", mask=kda_mask)
        xlite_model.linear_dt_bias = get_layer_weights(layers, "linear_attn.dt_bias", mask=kda_mask)
        # KDA gated RMSNorm is standard x*w already.
        xlite_model.linear_norm = get_layer_weights(layers, "linear_attn.norm.weight", mask=kda_mask)

    # ---- structured KV cache ---------------------------------------------------------------

    def _make_full_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        cache = entries[0]
        return tuple(cache) if isinstance(cache, (list, tuple)) else (cache,)

    def _make_kda_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build one GDN layer's (conv, ssm) state tuple from the runner's single mamba entry."""
        if len(entries) != 1:
            raise ValueError(f"xlite qwen35: layer {layer} expected one (conv, ssm) mamba entry, got {len(entries)}")
        conv, ssm = entries[0]
        return self._validate_kda_pool(conv, ssm, layer)


class DeepseekV3XliteModel(Glm4MoeXliteModel):
    """xlite adapter for DeepseekV3 MoE architectures with MLA attention."""

    _supported_architectures = ["DeepseekV3ForCausalLM", "Glm4MoeLiteForCausalLM"]

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        # MLA attention type
        xlite_config.attn_type = AttnMLA
        xlite_config.n_kv_heads = 1  # MLA uses latent cache
        xlite_config.head_dim = 0  # Ignored by MLA

        # MLA dimensions (override Llama's head_dim-based rope_head_dim)
        xlite_config.rope_head_dim = hf_config.qk_rope_head_dim
        xlite_config.nope_head_dim = hf_config.qk_nope_head_dim
        xlite_config.q_lora_rank = hf_config.q_lora_rank
        xlite_config.kv_lora_rank = hf_config.kv_lora_rank
        xlite_config.v_head_dim = hf_config.v_head_dim
        xlite_config.softmax_scale = (hf_config.qk_rope_head_dim + hf_config.qk_nope_head_dim) ** -0.5
        # correct softmax_scale for yarn-style RoPE if max_seq_len > original_max_position_embeddings
        rope_params: dict[str, int | float | str] = getattr(hf_config, "rope_parameters", {})
        original_max_len: int = rope_params.get("original_max_position_embeddings", hf_config.max_position_embeddings)  # type: ignore[assignment]
        if xlite_config.max_seq_len > original_max_len and "mscale" in rope_params and "factor" in rope_params:
            mscale: float = 1.0 + 0.1 * rope_params["mscale"] * math.log(rope_params["factor"])  # type: ignore[operator,arg-type]
            xlite_config.softmax_scale *= mscale**2

        # MoE configuration (from Glm4MoeXliteModel, adapted for DeepseekV3)
        xlite_config.n_expert_groups = getattr(hf_config, "n_group", 1)
        xlite_config.n_limited_groups = getattr(hf_config, "topk_group", 1)

    def _build_model(self) -> None:
        super()._build_model()
        xlite_model = self.xlite_model
        layers, _ = self._get_layers_and_model_prefix()

        self._bind_mla_weights(layers)

        if not self.quantization:
            return

        self.xlite_config.quant_attn_weight_nz = self.probe_nz(xlite_model.mla_qkv_a)
        self.xlite_config.quant_attn_weight_transpose = True
        with xlite_model.condition(lambda tensors: not self.all_tensors_zero(tensors)):
            xlite_model.mla_q_norm_bias = get_layer_weights(layers, "self_attn.q_a_layernorm.bias")
            xlite_model.mla_kv_norm_bias = get_layer_weights(layers, "self_attn.kv_a_layernorm.bias")

    def _bind_mla_weights(self, layers: Sequence[nn.Module], mask: Sequence[bool] | None = None) -> None:
        """Bind the MLA latent projections, q/kv norms and per-head W_UV / W_UK_T slots.

        Shared with the hybrid sparse-MLA adapters, which pass ``mask`` to keep every slot
        list index-aligned with the (hybrid) layer list.
        """
        xlite_model, xlite_config = self.xlite_model, self.xlite_config
        self.init_matmul_weights(layers, "mla_qkv_a", "self_attn.fused_qkv_a_proj", mask=mask)
        self.init_matmul_weights(layers, "mla_q_b", "self_attn.q_b_proj", mask=mask)
        xlite_model.mla_q_norm = get_layer_weights(layers, "self_attn.q_a_layernorm.weight", mask=mask)
        xlite_model.mla_kv_norm = get_layer_weights(layers, "self_attn.kv_a_layernorm.weight", mask=mask)
        xlite_model.mla_wuv = get_layer_weights(layers, "self_attn.mla_attn.mla_attn.impl.W_UV", mask=mask)
        xlite_model.mla_wuk_t = get_layer_weights(layers, "self_attn.mla_attn.mla_attn.impl.W_UK_T", mask=mask)
        xlite_config.mla_wuv_weight_nz = self.probe_nz(xlite_model.mla_wuv)
        xlite_config.mla_wukt_weight_nz = self.probe_nz(xlite_model.mla_wuk_t)

    def _precompute_rope_cache(self) -> torch.Tensor:
        # TODO: remove this method once `xlite` no longer requires complex64 format
        cossin_cache = super(StandardXliteModel, self)._precompute_rope_cache()
        if not self.rotary_embed:
            return cossin_cache.to(dtype=torch.complex64, device=self.device)
        # For MLA attention, we need to return the cache as a complex instead of separate cos/sin tensors
        if not (isinstance(cossin_cache, torch.Tensor) and cossin_cache.ndim == 2 and cossin_cache.shape[1] % 2 == 0):
            raise ValueError("RoPE cache must be a 2D tensor with even second dimension for MLA attention.")
        sep = cossin_cache.shape[-1] // 2
        return torch.complex(cossin_cache[:, :sep], cossin_cache[:, sep:]).to(dtype=torch.complex64, device=self.device)

    def extract_kv_cache(self, kv_caches: KVCacheInput, /) -> list[tuple[torch.Tensor, ...]]:
        if not isinstance(kv_caches, list):
            raise TypeError("xlite: MLA adapters require a flat KV cache list")
        if self.xlite_config.kv_lora_rank == self.xlite_config.rope_head_dim:
            raise RuntimeError("xlite does not support `kv_lora_rank == rope_head_dim` for MLA attention.")
        n_layers = self.xlite_config.n_layers
        kv_nope_caches = list(filter(lambda x: x.shape[-1] == self.xlite_config.kv_lora_rank, kv_caches))[:n_layers]
        k_rope_caches = list(filter(lambda x: x.shape[-1] == self.xlite_config.rope_head_dim, kv_caches))[:n_layers]
        if (n_nope := len(kv_nope_caches)) != n_layers:
            raise ValueError(f"xlite: failed to extract MLA KV nope caches ({n_nope} vs. {n_layers})")
        if (n_rope := len(k_rope_caches)) != n_layers:
            raise ValueError(f"xlite: failed to extract MLA K rope caches ({n_rope} vs. {n_layers})")
        return [(k_nope, k_rope) for k_nope, k_rope in zip(kv_nope_caches, k_rope_caches)]


class DeepseekV32XliteModel(DeepseekV3XliteModel):
    """xlite adapter for Deepseek-V3.2/GLM-5.x architectures with Deepseek sparse attention (DSA)."""

    _supported_architectures = ["DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"]

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.attn_type = AttnDSA
        xlite_config.index_head_dim = hf_config.index_head_dim
        xlite_config.index_n_heads = hf_config.index_n_heads
        xlite_config.index_topk = hf_config.index_topk
        xlite_config.index_rope_interleaved = getattr(hf_config, "indexer_rope_interleave", False)
        index_types: list[str] = list(map(lambda x: str(x).lower(), getattr(hf_config, "indexer_types", []) or []))
        xlite_config.index_full_mask = list(map(lambda x: x.startswith("full"), index_types))[: xlite_config.n_layers]

    def _build_model(self) -> None:
        super()._build_model()
        xlite_model = self.xlite_model
        layers, _ = self._get_layers_and_model_prefix()

        mask: list[bool] | None = getattr(self.xlite_config, "index_full_mask", None) or None
        self.init_matmul_weights(layers, "index_q_b", "self_attn.indexer.wq_b", mask=mask)
        xlite_model.index_k_weights_proj = get_layer_weights(
            layers, "self_attn.indexer.wk_weights_proj.weight", mask=mask
        )
        # xlite backend expects index_k_norm and index_k_norm_bias to have dtype=torch.float32 or the model dtype
        xlite_model.index_k_norm = get_layer_weights(layers, "self_attn.indexer.k_norm.weight", mask=mask)
        xlite_model.index_k_norm_bias = get_layer_weights(layers, "self_attn.indexer.k_norm.bias", mask=mask)

    def extract_kv_cache(self, kv_caches: KVCacheInput, /) -> list[tuple[torch.Tensor, ...]]:
        if not isinstance(kv_caches, list):
            raise TypeError("xlite: DSA adapters require a flat KV cache list")
        # For DSA, `kv_caches` is passed as [<index_k_cache (optional)>, kv_nope_cache, k_pe_cache, ..., <mtp_layer>].
        # Under MRV2, all `index_k_cache` are passed first.
        # For xlite, the `kv_caches` is expected as [(kv_nope_cache, k_pe_cache, index_k_cache), ...] for each layer.
        # TODO: consider the compatibility with `enable_sparse_sfa_c8` and `enable_sparse_li_c8`
        xcfg = self.xlite_config
        if xcfg.index_head_dim == xcfg.kv_lora_rank or xcfg.index_head_dim == xcfg.rope_head_dim:
            raise RuntimeError("xlite does not support `index_head_dim == kv_lora_rank or rope_head_dim` for DSA.")
        index_mask: list[bool] = (getattr(xcfg, "index_full_mask", None) or [True] * xcfg.n_layers)[: xcfg.n_layers]

        mla_kv_caches: list[torch.Tensor] = list(filter(lambda x: x.shape[-1] != xcfg.index_head_dim, kv_caches))
        mla_caches: list[tuple[torch.Tensor, ...]] = super().extract_kv_cache(mla_kv_caches)
        index_caches: list[torch.Tensor] = list(filter(lambda x: x.shape[-1] == xcfg.index_head_dim, kv_caches))
        if (n_index_layers := sum(index_mask)) != len(index_caches := index_caches[:n_index_layers]):
            raise ValueError(f"xlite: index_k_cache count mismatch ({len(index_caches)} vs. {n_index_layers})")
        if wrong_dims := set(cache.shape[-1] for cache in index_caches) - set([xcfg.index_head_dim]):
            raise ValueError(f"xlite: index_k_cache dimension mismatch (wrong dims: {', '.join(map(str, wrong_dims))})")
        for i, mask in enumerate(index_mask):
            if not mask:
                index_caches.insert(i, _DUMMY_TENSOR)
        return [(mla_cache[0], mla_cache[1], i_cache) for mla_cache, i_cache in zip(mla_caches, index_caches)]


class Glm5NextXliteModel(HybridXliteBase, DeepseekV32XliteModel):
    """xlite adapter for GLM-5.3-Flash (glm5_next): hybrid KDA linear attention + NoPE sparse MLA + MHC + MoE.

    Reuses the DeepseekV32 DSA plumbing (SFA metadata, indexer cache slots) but rebuilds the
    config/weight binding for the two attention families (KDA ``linear_attention`` with fused
    ``in_proj_qkvbfg_a``, sparse MLA with per-layer kpool indexer) and the MHC residual streams.

    Metadata is assembled into :class:`AttnMetaV2` from the runner's raw per-family block tables;
    KV caches are consumed structurally: a sparse-MLA layer owns ``(main, indexer, tail)`` runner
    entries and a KDA layer owns one ``(conv, ssm)`` entry.
    """

    _supported_architectures = ["Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]
    # Attention quant applies to the sparse-MLA latent projections (KDA stays BF16).
    _quant_attn_probe_slot: str = "mla_qkv_a"

    def _build_model_config(self) -> None:
        # Walk the full DeepseekV3/V32 chain via super(); GLM5 overrides the attention type
        # (AttnHybridKda) and folds the indexer fields its own way below. Glm5NextConfig
        # declares head_dim=None (MLA latent layout); the Standard base leaves softmax_scale
        # unset for it.
        if getattr(self.vllm_config.parallel_config, "prefill_context_parallel_size", 1) > 1:
            raise NotImplementedError("xlite: prefill context parallelism is not supported.")
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        # Attention type & MLA latent dims (NoPE sparse MLA: rope only on the K tail).
        # AttnHybridKda: dedicated C++ dispatch (per-layer KDA-linear vs sparse-MLA via kda_layers).
        xlite_config.attn_type = AttnHybridKda
        xlite_config.n_kv_heads = 1
        xlite_config.head_dim = 0
        xlite_config.rope_head_dim = hf_config.qk_rope_head_dim
        xlite_config.nope_head_dim = hf_config.qk_nope_head_dim
        xlite_config.v_head_dim = hf_config.v_head_dim
        xlite_config.q_lora_rank = hf_config.q_lora_rank
        xlite_config.kv_lora_rank = hf_config.kv_lora_rank
        xlite_config.softmax_scale = (hf_config.qk_nope_head_dim + hf_config.qk_rope_head_dim) ** -0.5
        # GLM5 YaRN uses mscale_all_dim; replace super()'s DeepseekV3 legacy mscale result.
        rope_params = getattr(hf_config, "rope_parameters", None) or {}
        if not getattr(hf_config, "mla_use_nope", False):
            rope_type = rope_params.get("rope_type")
            if rope_type is None:
                raise ValueError("xlite glm5next: non-NoPE checkpoint requires rope_parameters['rope_type']")
            if rope_type != "default" and rope_params.get("apply_yarn_scaling", True):
                from vllm.model_executor.models.deepseek_v2 import yarn_get_mscale

                mscale = yarn_get_mscale(
                    float(rope_params["factor"]),
                    float(rope_params.get("mscale_all_dim", False)),
                )
                xlite_config.softmax_scale *= mscale * mscale

        # MHC residual mixing (hc_mult / hc_sinkhorn_iters, same names as in config.json).
        xlite_config.hc_mult = hf_config.hc_mult
        xlite_config.hc_sinkhorn_iters = hf_config.hc_sinkhorn_iters
        xlite_config.hc_eps = hf_config.hc_eps

        # KDA linear-attention dims (q/k/v share the same head layout).
        xlite_config.linear_num_k_heads = hf_config.linear_num_heads
        xlite_config.linear_num_v_heads = hf_config.linear_num_heads
        xlite_config.linear_key_head_dim = hf_config.linear_head_dim
        xlite_config.linear_value_head_dim = hf_config.linear_head_dim
        xlite_config.linear_conv_kernel_dim = hf_config.linear_conv_kernel_dim
        # KDA safe_gate lower bound (C++ gateLowerBound; native: kda.py kda_lower_bound).
        xlite_config.gate_lower_bound = float(hf_config.linear_lower_bound)

        # kpool indexer (sparse MLA layers): kpool>1 enables the compress+spill path.
        compress_ratio = int(hf_config.index_kpool)
        xlite_config.index_kpool = compress_ratio
        xlite_config.index_kpool_compress = compress_ratio > 1
        xlite_config.index_head_dim = hf_config.index_head_dim
        xlite_config.index_n_heads = hf_config.index_n_heads
        xlite_config.index_topk = hf_config.index_topk
        xlite_config.index_softmax_scale = hf_config.index_head_dim**-0.5
        xlite_config.index_rope_interleaved = getattr(hf_config, "indexer_rope_interleave", False)
        # All GLM5 sparse layers use the full (non-sliding) indexer mask; per-layer KDA-vs-MLA
        # attention dispatch is carried by the C++ model init (the masks below stay python-side
        # for weight mapping only).
        xlite_config.index_full_mask = [True] * xlite_config.n_layers

        # block_sizes is the family vector [main kernel page, pooled entries per main page, tail
        # ring capacity] and compress_ratios is per-layer (the C++ derives the indexer pool/tail
        # slots from these). XModel copies this config at construction, so the values must be
        # pinned here — patching after C++ init has no effect. The shared hook also pins
        # block_size and rounds max_seq_len up to whole manager pages.
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend
        from vllm_ascend.models.glm5next.kv_cache import get_kpool_tail_ring_capacity

        main_block = self._pin_cache_geometry([AscendSFABackend])
        if main_block % compress_ratio != 0:
            # Same invariant as the C++ side op.cpp kpool ops.
            raise ValueError(
                f"xlite glm5next: block_size {main_block} is not divisible by index_kpool {compress_ratio}"
            )
        xlite_config.block_sizes = [
            main_block,
            main_block // compress_ratio,
            get_kpool_tail_ring_capacity(self.vllm_config, compress_ratio),
        ]
        xlite_config.compress_ratios = [compress_ratio] * xlite_config.n_layers

        # MoE (W8A8 routed/shared experts, BF16 gate; dense layers use standard MLP slots).
        xlite_config.n_dense_layers = getattr(hf_config, "first_k_dense_replace", 0)
        xlite_config.n_routed_experts = hf_config.n_routed_experts
        xlite_config.n_shared_experts = hf_config.n_shared_experts
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.n_expert_groups = getattr(hf_config, "n_group", 1)
        xlite_config.n_limited_groups = getattr(hf_config, "topk_group", 1)
        xlite_config.moe_intermediate_size = hf_config.moe_intermediate_size
        xlite_config.intermediate_size = hf_config.intermediate_size
        xlite_config.norm_topk_prob = True
        xlite_config.scoring_func = ScoringFuncSigmoid
        xlite_config.route_scale = getattr(hf_config, "routed_scaling_factor", 1.0)
        xlite_config.swiglu_limit = getattr(hf_config, "swiglu_limit", 0.0) or 0.0

    def _bind_full_layer_weights(self, layers: Sequence[nn.Module], full_mask: Sequence[bool]) -> None:
        """Sparse-MLA + kpool indexer slots (non-KDA layers, i.e. ``full_mask``)."""
        self._bind_mla_weights(layers, full_mask)
        self.init_matmul_weights(layers, "attn_out", "self_attn.o_proj", mask=full_mask)
        self._bind_indexer_weights(layers, full_mask)

    def _bind_plain_slots(
        self,
        layers: Sequence[nn.Module],
        mask: Sequence[bool] | None,
        slots: Mapping[str, str],
        post: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Bind plain (non-matmul) per-layer slots in one pass: ``{xlite_slot: dotted source path}``."""
        for slot, path in slots.items():
            setattr(self.xlite_model, slot, get_layer_weights(layers, path, mask=mask, post_processor=post))

    def get_sliced_weights(
        self,
        layers: Sequence[nn.Module],
        source: str,
        mask: Sequence[bool] | None,
        slices: Mapping[str, tuple[int, int]],
        post: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        """Split one plain fused source into per-slot row windows in one layer walk; apply ``post`` to real slices."""
        fused = get_layer_weights(layers, source, mask=mask)

        def _slice(t: torch.Tensor, start: int, length: int) -> torch.Tensor:
            t = self._ensure_nd(t)[start : start + length].contiguous()
            return post(t) if post is not None else t

        return {
            slot: transform_weights(fused, partial(_slice, start=start, length=length))
            for slot, (start, length) in slices.items()
        }

    def _bind_kda_layer_weights(self, layers: Sequence[nn.Module], kda_mask: Sequence[bool]) -> None:
        """KDA (BF16) fused projection shards, conv/gate params and output projection."""
        xlite_model = self.xlite_model
        hf_config = self.hf_text_config
        tp_size = self.xlite_config.def_tp_size
        # Fused in_proj_qkvbfg_a row shards: [q, k, v (proj each), b (heads), f_a, g_a (head_dim,
        # replicated)]. Extract once and shard per slot — the 2D row slice must no-op on the 1D
        # _DUMMY_TENSOR for masked-out layers.
        proj = hf_config.linear_head_dim * hf_config.linear_num_heads
        lp = proj // tp_size  # local projection (q/k/v per rank)
        lh = hf_config.linear_num_heads // tp_size  # local heads (b per rank)
        hd = hf_config.linear_head_dim
        slices = {
            "linear_in_proj_q": (0, lp),
            "linear_in_proj_k": (lp, lp),
            "linear_in_proj_v": (2 * lp, lp),
            "linear_in_proj_b": (3 * lp, lh),
            "linear_in_proj_f_a": (3 * lp + lh, hd),
            "linear_in_proj_g_a": (3 * lp + lh + hd, hd),
        }
        for slot, weights in self.get_sliced_weights(
            layers, "self_attn.in_proj_qkvbfg_a.weight", kda_mask, slices
        ).items():
            setattr(xlite_model, slot, weights)
        for xlite_prefix, source in (
            ("linear_f_b_proj", "self_attn.f_b_proj"),
            ("linear_g_b_proj", "self_attn.g_b_proj"),
            ("linear_out_proj", "self_attn.o_proj"),
        ):
            # KDA matmul is non-quantized in xlite; the checkpoint weight_scale has no consumer.
            self.init_matmul_weights(layers, xlite_prefix, source, mask=kda_mask, quantized=False)
        # KDA conv is a fused [q|k|v] TP-sharded weight in the current model. Split it
        # into the three xlite slots and cast to the activation dtype the kernel requires.
        conv_slices = {
            "linear_q_conv1d": (0, lp),
            "linear_k_conv1d": (lp, lp),
            "linear_v_conv1d": (2 * lp, lp),
        }
        fused_conv = self.get_sliced_weights(
            layers,
            "self_attn.conv1d.weight",
            kda_mask,
            conv_slices,
            post=lambda w: w.to(self.dtype).contiguous(),
        )
        for slot, weights in fused_conv.items():
            setattr(xlite_model, slot, weights)
        # rc2 stores A_log as [1, 1, local_heads, 1]; the C++ reference consumes 1-D [local_heads].
        self._bind_plain_slots(
            layers,
            kda_mask,
            {"linear_a_log": "self_attn.A_log"},
            post=lambda w: w.reshape(-1) if w.ndim > 1 else w,
        )
        self._bind_plain_slots(
            layers, kda_mask, {"linear_dt_bias": "self_attn.dt_bias", "linear_norm": "self_attn.o_norm.weight"}
        )

    def _bind_indexer_weights(self, layers: Sequence[nn.Module], mla_mask: Sequence[bool]) -> None:
        """kpool indexer weights (MLA layers), cast to fp32 as native does after loading."""
        xlite_model = self.xlite_model
        idx_hd = self.hf_text_config.index_head_dim
        # wq_b is fp32-cast (native-dtype only); allow_quant fail-closes quantized indexer checkpoints.
        self.init_matmul_weights(
            layers,
            "index_q_b",
            "self_attn.indexer.wq_b",
            mask=mla_mask,
            weight_dtype=torch.float32,
            allow_quant=False,
        )
        # wk_weights_proj is fused [idx_hd, hidden] wk + [n_head, hidden] weights_proj; keep [N, K].
        index_slices = {
            "index_wk": (0, idx_hd),
            "index_weights_proj": (idx_hd, self.hf_text_config.index_n_heads),
        }
        for slot, weights in self.get_sliced_weights(
            layers,
            "self_attn.indexer.wk_weights_proj.weight",
            mla_mask,
            index_slices,
            post=lambda w: w.to(torch.float32),
        ).items():
            setattr(xlite_model, slot, weights)
        # native validates the APE as fp32 [kpool, head_dim]; all indexer params cast to fp32.
        self._bind_plain_slots(
            layers,
            mla_mask,
            {
                "index_k_norm": "self_attn.indexer.k_norm.weight",
                "index_k_norm_bias": "self_attn.indexer.k_norm.bias",
                "index_kpool_gate": "self_attn.indexer.index_kpool_compress_gate",
                "index_kpool_ape": "self_attn.indexer.index_kpool_compress_ape",
            },
            post=lambda w: w.to(torch.float32),
        )

    def _bind_mhc_weights(self, layers: Sequence[nn.Module]) -> None:
        """MHC residual-mixing params (fp32, every layer)."""
        for slot in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            setattr(
                self.xlite_model,
                slot,
                get_layer_weights(layers, slot, post_processor=lambda w: w.to(torch.float32)),
            )

    def _bind_shared_weights(self, layers: Sequence[nn.Module]) -> None:
        """MHC residual mixing, then the common dense MLP/MoE/quant binding."""
        self._bind_mhc_weights(layers)
        super()._bind_shared_weights(layers)

    # ---- attention metadata ----------------------------------------------------------------

    def _resolve_attn_group_ids(self, kv_cache_groups: Sequence[Any]) -> tuple[int, list[int]]:
        mamba_gids: list[int] = []
        full_gid: int | None = None
        tail_gid: int | None = None

        for gid, group in enumerate(kv_cache_groups):
            specs = _legacy_group_specs(group) if vllm_version_is("0.34.0") else group.distinct_specs
            if any(isinstance(spec, MambaSpec) for spec in specs):
                mamba_gids.append(gid)
            elif any(
                isinstance(spec, AscendIndexerKPoolTailSpec) and getattr(spec, "model_version", None) == "glm5_next"
                for spec in specs
            ):
                tail_gid = gid
            elif any(
                isinstance(spec, MLAAttentionSpec)
                and getattr(spec, "model_version", None) == "glm5_next"
                and get_kv_cache_compression_ratio(spec) == 1
                for spec in specs
            ):
                full_gid = gid

        if full_gid is None:
            raise ValueError("xlite glm5next: full-attention KV cache group not found")

        extra_gids = list(mamba_gids)
        # The tail-ring family exists only for kpool compression (indexKpool > 1).
        if self.xlite_config.index_kpool > 1:
            if tail_gid is None:
                raise ValueError("xlite glm5next: compressor tail KV cache group not found")
            extra_gids.append(tail_gid)
        return full_gid, extra_gids

    # ---- structured KV cache ---------------------------------------------------------------

    @classmethod
    def _cache_components(cls, entry: Any) -> list[torch.Tensor]:
        """Extract the tensors carried by one runner cache entry (single tensor or a view group)."""
        while isinstance(entry, (list, tuple)) and len(entry) == 1:  # unwrap runner view wrappers
            entry = entry[0]
        if isinstance(entry, torch.Tensor):
            return [entry]
        return [c for c in entry if isinstance(c, torch.Tensor)] if isinstance(entry, (list, tuple)) else []

    def _make_full_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build one sparse-MLA layer's family tuple: (main latent k, optional pe plane, indexer kpool, tail ring).

        The tail entry is the runner's paged tail-ring pool, passed through as the
        ``[blocks, >= index_kpool, 2*index_head_dim]`` fp32 view (each row is one
        pool slot's ``[k | gate]`` pair); compress/spill is its sole consumer.
        """
        xcfg = self.xlite_config
        main, indexer_entry, *tail_entries = entries
        k_cache = next((c for c in self._cache_components(main) if c.shape[-1] == xcfg.kv_lora_rank), None)
        if k_cache is None:
            raise ValueError(f"xlite: layer {layer} main cache has no {xcfg.kv_lora_rank}-wide view.")
        indexers = [c for c in self._cache_components(indexer_entry) if c.shape[-1] == xcfg.index_head_dim]
        if len(indexers) != 1:
            raise ValueError(f"xlite: layer {layer} has {len(indexers)} indexer kpool views, expected 1")
        family = [k_cache, k_cache[..., :0], indexers[0]]  # NoPE: no rope plane, pe slot stays an empty view
        if tail_entries:
            (tail,) = self._cache_components(tail_entries[0])
            if tail.dim() != 3 or tail.shape[1] < xcfg.index_kpool or tail.shape[2] != 2 * xcfg.index_head_dim:
                raise ValueError(
                    f"xlite: layer {layer} tail ring pool {tuple(tail.shape)} does not match "
                    f"[blocks, >= {xcfg.index_kpool}, {2 * xcfg.index_head_dim}]"
                )
            family.append(tail)
        return tuple(family)

    def _make_kda_layer_cache(self, layer: int, entries: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        """Build one KDA layer's (conv, ssm) state tuple from the runner's single mamba entry."""
        if len(entries) != 1:
            raise ValueError(f"xlite: layer {layer} expected one (conv, ssm) mamba entry, got {len(entries)}")
        conv, ssm = entries[0]
        return self._validate_kda_pool(conv, ssm, layer)


class MiniMaxM2XliteModel(StandardXliteModel):
    """xlite adapter for MiniMax M2 architectures."""

    _supported_architectures = ["MiniMaxM2ForCausalLM"]
    _decoder_layer_mlp_module = "block_sparse_moe"

    def _build_model_config(self) -> None:
        super()._build_model_config()
        xlite_config, hf_config = self.xlite_config, self.hf_text_config

        xlite_config.rope_head_dim = hf_config.rotary_dim
        xlite_config.n_dense_layers = 0
        xlite_config.n_routed_experts = hf_config.num_local_experts
        xlite_config.n_shared_experts = 0
        xlite_config.n_act_experts = hf_config.num_experts_per_tok
        xlite_config.moe_intermediate_size = hf_config.intermediate_size
        xlite_config.norm_topk_prob = True
        xlite_config.qk_norm_full = True
        xlite_config.scoring_func = ScoringFuncSigmoid


def get_adapter_xlite_model(npu_runner: XliteModelRunner, vllm_config: VllmConfig) -> XliteModelBase:
    """Look up and initialize the appropriate xlite model adapter based on the architecture specified in vLLM config and
    the runnable model.

    Args:
        npu_runner (XliteModelRunner): The NPU model runner instance.
        vllm_config (VllmConfig): Runtime configuration for model execution.

    Raises:
        ValueError: If the model architecture is not supported by xlite.

    Returns:
        XliteModelBase: An initialized xlite model adapter ready for inference.
    """
    architecture = vllm_config.model_config.architectures[0]
    if not (strategy_class := _architecture_strategy_map.get(architecture)):
        raise ValueError(f"{architecture} not supported!")
    return strategy_class(npu_runner, vllm_config)


class XliteWrapper:
    """A graph-based wrapper that dispatches between xlite and runnable paths.

    Since v0.28.0, batches are routed by token count (max across DP ranks) instead of the batch attention state:
    batches within the preallocated budget (:attr:`max_tokens`, sized by ``full_mode``) run on xlite, others fall
    back to the native runnable.
    """

    def __init__(self, npu_runner: XliteModelRunner, vllm_config: VllmConfig, device: torch.device) -> None:
        """Initialize xlite runtime, model tensors, and hidden-state workspace.

        Args:
            npu_runner (XliteModelRunner): The native NPU model runner.
            vllm_config (VllmConfig): Runtime configuration for execution.
            device (torch.device): The device to initialize the xlite model on.

        Raises:
            ValueError: If xlite runtime tensor-pool initialization fails.
        """
        self.npu_runner: XliteModelRunner = npu_runner
        self.npu_runnable: nn.Module = npu_runner.fallback_model
        self.device = device
        # `full_mode` only sizes the token budget (see the comment in `StandardXliteModel._build_config`).
        self.full_mode: bool = get_ascend_config().xlite_graph_config.full_mode
        self.data_parallel_size = vllm_config.parallel_config.data_parallel_size
        self._is_dummy_batch: bool = False

        set_dummy_tensor(torch.empty(1, device=device, dtype=vllm_config.model_config.dtype))
        self.adapter_xlite_model = get_adapter_xlite_model(npu_runner, vllm_config)  # python adapter instance
        self.xlite_model = self.adapter_xlite_model.xlite_model  # xlite C++ model instance
        self.freq_cis = self.adapter_xlite_model.rope_cossin_cache
        xlite_config = self.adapter_xlite_model.xlite_config
        self.xlite_rt = Runtime(
            devid=device.index,
            size=0,
            rank=torch.distributed.get_rank(),
            tp_size=xlite_config.def_tp_size,
            dp_size=xlite_config.def_dp_size,
            moe_tp_size=xlite_config.moe_tp_size,
            moe_ep_size=xlite_config.moe_ep_size,
        )
        # The xlite token budget: batches with more tokens (max across DP ranks) are routed to the native runnable.
        self.max_tokens = xlite_config.max_m
        self.hidden_states = torch.empty(
            self.max_tokens, xlite_config.hidden_size, device=self.device, dtype=self.adapter_xlite_model.dtype
        )
        # One [max_tokens, hidden_size] capture buffer per aux layer baked into the xlite
        # config (see `StandardXliteModel._build_model_config`); empty = capture disabled.
        self.aux_hidden_state_layers: tuple[int, ...] = tuple(xlite_config.aux_layer_ids)
        self.aux_hidden_states: list[torch.Tensor] = [
            torch.empty(
                self.max_tokens, xlite_config.hidden_size, device=self.device, dtype=self.adapter_xlite_model.dtype
            )
            for _ in self.aux_hidden_state_layers
        ]
        # Persistent one-token batch for DP dummy runs (`dummy_batch`): constant, allocated once.
        self._dummy_attn_metadata = self._init_dummy_metadata(xlite_config)

        # init_tensor_pool_for: xlite >= 0.2.0rc8; older xlite: plain pool + process-wide HCCL_BUFFSIZE
        if hasattr(self.xlite_model, "init_tensor_pool_for"):
            ret = self.xlite_model.init_tensor_pool_for(self.xlite_rt)
        else:
            rt_pool_size = self.xlite_model.get_tensor_pool_size()
            if torch.distributed.get_rank() == 0:
                logger.info("xlite runtime pool size: %s MB", rt_pool_size)
            ret = self.xlite_rt.init_tensor_pool(rt_pool_size)
        if ret != 0:
            raise ValueError("xlite wrapper init failed! see the xlite log above")

    def __del__(self) -> None:
        self.npu_runner = None  # type: ignore[assignment]
        self.npu_runnable = None  # type: ignore[assignment]
        # __init__ may have failed before the adapter was created; go through __dict__ so a
        # half-constructed wrapper does not hit __getattr__ and mask the original error.
        if (adapter := self.__dict__.get("adapter_xlite_model")) is not None:
            adapter.npu_runner = None  # type: ignore[assignment]
            adapter.xlite_model = None  # type: ignore[assignment]

    def __getattr__(self, key: str) -> Any:
        """Proxy unknown attributes to the wrapped runnable model.

        Args:
            key (str): The attribute name requested by the caller.

        Raises:
            AttributeError: If neither wrapper nor runnable has the attribute.

        Returns:
            Any: Attribute value resolved from the runnable.
        """
        try:
            return getattr(self.npu_runnable, key)
        except Exception as e:  # runnable may raise various exceptions
            raise AttributeError(f"{self.__class__.__name__} object has no attribute {key}") from e

    def register_kv_caches(self, kv_caches: list[Any] | dict[str, Any]) -> None:
        """Register KV cache references used by xlite runtime.

        V2 hands the structured per-layer views, or the runner's ``name -> view`` mapping for
        adapters that resolve ownership by layer id; legacy adapters keep receiving a flat list.

        Args:
            kv_caches: Runtime KV cache views, one entry per layer, a flat list, or the V2
                runner's name mapping.
        """
        self.kv_caches = self.adapter_xlite_model.extract_kv_cache(kv_caches)

    @property
    def structured_kv_cache(self) -> bool:
        """Whether the active adapter consumes structured per-layer cache views."""
        return self.adapter_xlite_model._structured_kv_cache

    @contextmanager
    def dummy_batch(self) -> Generator[None, None, None]:
        """Mark the enclosed run as a DP dummy batch.

        Idle DP ranks run ``NPUWorker.execute_dummy_batch`` through the xlite forward to keep the DP collectives
        aligned. xlite only requires such a rank to contribute a minimum of one token for one request, so while
        the flag is set the wrapper clamps every request-derived quantity to exactly that. The DP-agreed output
        buffer size is unaffected (see `XliteWrapper.__call__`).
        """
        self._is_dummy_batch = True
        try:
            yield
        finally:
            self._is_dummy_batch = False

    def _init_dummy_metadata(self, xlite_config: Any) -> AttnMetaV2:
        """Build the constant one-token batch used for DP dummy runs (`dummy_batch()`).

        Idle DP ranks run ``NPUWorker.execute_dummy_batch`` through the xlite forward to keep the DP
        collectives aligned; xlite only requires such a rank to contribute one token for one request.
        Its KV write lands on block 0 / slot 0 — not provably free; xlite's kernels have no
        negative-slot skip yet.
        """
        dummy = AttnMetaV2()
        dummy.lens_cpu = [1]
        dummy.cached_lens_cpu = [0]
        dummy.lens = torch.ones(1, dtype=torch.int32, device=self.device)
        dummy.cached_lens = torch.zeros(1, dtype=torch.int32, device=self.device)
        dummy.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        pos_dim = 3 if xlite_config.mrope_section else 1
        dummy.positions = torch.zeros((pos_dim, 1), dtype=torch.int64, device=self.device)
        dummy.slot_mapping = [torch.zeros(1, dtype=torch.int32, device=self.device)]
        dummy.block_tables = [torch.zeros((1, 1), dtype=torch.int32, device=self.device)]
        self._dummy_family_block_table = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
        return dummy

    def _common_attn_metadata(self) -> AscendCommonAttentionMetadata:
        """Return the main full-attention group's common attention metadata.

        Homogeneous models keep group 0 exactly as before. Hybrid adapters (KDA may own group 0)
        select the group that owns the full-attention KV cache via `_select_main_common_group`.
        """
        return self._select_main_common_group(self._common_attn_metadata_by_group(), self._kv_cache_groups())

    def _common_attn_metadata_by_group(self) -> dict[int, AscendCommonAttentionMetadata]:
        """Return the per-group common attention metadata retained by the runner.

        V2 stores one entry per KV cache group under ``model_state._decoder_replay_common_metadata``.
        """
        # model_state may not have run decoder replay init (the base returns early for models
        # without decoder_replay_layers); yield an empty dict instead of AttributeError.
        model_state = getattr(self.npu_runner, "model_state", None)
        if model_state is not None:
            return getattr(model_state, "_decoder_replay_common_metadata", None) or {}
        common = getattr(self.npu_runner, "_decoder_replay_common_metadata", None)
        return {0: common} if common is not None else {}

    def _kv_cache_groups(self) -> list[Any]:
        config = getattr(self.npu_runner, "kv_cache_config", None)
        return list(config.kv_cache_groups) if config is not None else []

    def _select_main_common_group(self, by_group: dict[int, Any], kv_cache_groups: Sequence[Any]) -> Any:
        """Return the main group's common metadata (default: group 0)."""
        if not by_group:
            raise ValueError(
                "xlite: no per-group common attention metadata retained by the runner "
                "(_decoder_replay_common_metadata is empty; decoder replay init has not run)"
            )
        gid, _ = self.adapter_xlite_model._resolve_attn_group_ids(kv_cache_groups)
        if gid not in by_group:
            raise ValueError(
                f"xlite: main group {gid} has no common attention metadata "
                f"(registered groups: {sorted(by_group)}; decoder replay init may not have run)"
            )
        return by_group[gid]

    def _main_block_table(self, common: Any) -> torch.Tensor:
        """Main KV group's kernel-granularity block table via the upstream AttentionGroup mapping."""
        groups = self._kv_cache_groups()
        if not groups:
            raise ValueError("xlite: no KV cache groups available")
        gid, _ = self.adapter_xlite_model._resolve_attn_group_ids(groups)
        for group_list in getattr(self.npu_runner, "attn_groups", None) or []:
            if not group_list or group_list[0].kv_cache_group_id != gid:
                continue
            mapped_sizes = {g.kernel_block_size for g in group_list if g.kernel_block_size is not None}
            assert len(mapped_sizes) <= 1, (
                f"xlite: main group {gid} AttentionGroups disagree on kernel block size: {mapped_sizes}"
            )
            with_mapping = next((g for g in group_list if g.kernel_block_size is not None), None)
            if with_mapping is not None:
                return with_mapping._with_kernel_block_table(common).block_table_tensor
            break
        return common.block_table_tensor

    @staticmethod
    def _mamba_state_table(
        table: torch.Tensor,
        seq_lens: torch.Tensor,
        spec: MambaSpec,
        align: bool,
        num_speculative_blocks: int,
    ) -> torch.Tensor:
        """Resolve each request's active mamba state page using the native align rules."""
        from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

        if vllm_version_is("0.34.0"):
            state_table = mamba_get_block_table_tensor(table, seq_lens, spec, "align" if align else "none")
        else:
            state_table = mamba_get_block_table_tensor(table, seq_lens, spec, align, num_speculative_blocks)
        return state_table[:, :1].to(dtype=torch.int32).contiguous()

    def _append_extra_block_tables(
        self,
        meta: AttnMetaV2,
        by_group: dict[int, Any],
        kv_cache_groups: Sequence[Any],
        is_dummy: bool,
    ) -> None:
        """Append the extra family block tables to the main-KV slot, verbatim."""
        _, extra_gids = self.adapter_xlite_model._resolve_attn_group_ids(kv_cache_groups)
        if not extra_gids:
            return
        batch = len(meta.lens_cpu)
        attn_groups = getattr(self.npu_runner, "attn_groups", None) or []
        block_tables = getattr(self.npu_runner, "block_tables", None)
        input_block_tables = getattr(block_tables, "input_block_tables", None)
        tables = []
        for gid in extra_gids:
            if is_dummy:
                tables.append(self._dummy_family_block_table)
                continue
            group_list = next(
                (groups for groups in attn_groups if groups and groups[0].kv_cache_group_id == gid),
                None,
            )
            if group_list is None:
                raise ValueError(f"xlite hybrid: extra group {gid} has no AttentionGroup")
            # Extra groups are manager==kernel addressed; remap if one ever gains a kernel expansion.
            assert all(g.kernel_block_size is None for g in group_list), (
                f"xlite hybrid: extra group {gid} gained a kernel block expansion; its table needs mapping"
            )
            group = kv_cache_groups[gid]
            specs = _legacy_group_specs(group) if vllm_version_is("0.34.0") else group.distinct_specs
            mamba_spec = next((spec for spec in specs if isinstance(spec, MambaSpec)), None)
            if mamba_spec is not None:
                if vllm_version_is("0.34.0"):
                    align = mamba_spec.mamba_cache_mode == "align"
                    num_speculative_blocks = getattr(mamba_spec, "num_speculative_blocks", 0)
                else:
                    params = group.manager_config.params
                    align = bool(params.enable_prefix_caching)
                    num_speculative_blocks = int(params.num_speculative_blocks)
                if align:
                    common = by_group.get(gid)
                    table = common.block_table_tensor if common is not None else None
                    if common is not None and table is not None and table.shape[0] >= batch:
                        table = table[:batch]
                        seq_lens = common.seq_lens[:batch].to(dtype=torch.int32)
                    else:
                        if input_block_tables is None or gid >= len(input_block_tables):
                            raise ValueError(f"xlite hybrid: extra group {gid} has no block table")
                        table = input_block_tables[gid][:batch]
                        seq_lens = (meta.cached_lens + meta.lens)[:batch].to(dtype=torch.int32)
                    tables.append(self._mamba_state_table(table, seq_lens, mamba_spec, align, num_speculative_blocks))
                    continue
            if gid in by_group:
                tables.append(by_group[gid].block_table_tensor)
                continue
            # GDN reuse skips follower common metadata; use its gathered block table.
            if input_block_tables is None or gid >= len(input_block_tables):
                raise ValueError(f"xlite hybrid: extra group {gid} has no block table")
            tables.append(input_block_tables[gid])
        # Rebuild from the common main-KV slot so repeated dummy runs stay idempotent.
        meta.block_tables = [*meta.block_tables[:1], *tables]

    def _build_attn_meta(
        self, common: AscendCommonAttentionMetadata, positions: torch.Tensor, is_dummy: bool
    ) -> AttnMetaV2:
        """Assemble the xlite attention metadata for one forward step (single entry point).

        Resolves the DP-dummy constant batch, the per-runner-generation assembly, and the hybrid
        family-table augmentation.
        """
        # DP dummy steps reuse the constant one-token batch; real steps derive from `common`.
        meta = self._dummy_attn_metadata
        if not is_dummy:
            num_reqs = common.num_reqs
            seq_lens_cpu = common.seq_lens_cpu
            query_lens = torch.diff(common.query_start_loc_cpu[: num_reqs + 1])
            # `lens` / `cached_lens` are the only derived tensors; everything else is a view of the
            # runner's buffers — safe because xlite brackets its forward with stream events, so the
            # next step's in-place buffer rewrites are stream-ordered against these reads.
            query_start_loc = common.query_start_loc[: num_reqs + 1]
            lens = query_start_loc[1:] - query_start_loc[:-1]
            cached_lens = torch.clamp(common.seq_lens[:num_reqs] - lens, min=0)
            meta = AttnMetaV2()
            meta.lens_cpu = query_lens.tolist()
            meta.cached_lens_cpu = torch.clamp(seq_lens_cpu[:num_reqs] - query_lens, min=0).tolist()
            meta.lens = lens
            meta.cached_lens = cached_lens
            meta.query_start_loc = query_start_loc
            meta.positions = positions
            meta.slot_mapping = [common.slot_mapping]
            meta.block_tables = [self._main_block_table(common)]
        # Hybrid adapters append their mamba/tail family tables to the common main-KV slot —
        # the constant dummy batch too (its per-family entries are (1,1) zero tables).
        self._append_extra_block_tables(meta, self._common_attn_metadata_by_group(), self._kv_cache_groups(), is_dummy)
        return meta

    def __call__(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs: Any,
    ) -> XliteForwardResult:
        """Run one forward step through xlite graph or fallback runnable path.

        Args:
            input_ids (torch.Tensor | None): Token IDs for current step.

            positions (torch.Tensor): Position IDs used by attention.
            intermediate_tensors (IntermediateTensors | None): Optional intermediate tensors from pipeline stages.
            inputs_embeds (torch.Tensor | None): Optional external input embeddings (e.g. multimodal/deepstack
                scenarios).
            **model_kwargs (Any): Additional keyword arguments for the runnable.

        Returns:
            XliteForwardResult: Forward outputs from xlite graph or the original runnable implementation.
        """
        forward_context = get_forward_context()
        common = self._common_attn_metadata()
        # Route by token count, max across DP ranks (graph modes hold the bucket-padded count — safe:
        # xlite only requires DP-uniform output rows never smaller than the rank's own token count).
        num_tokens: int
        if (num_tokens := _EXTRA_CTX.max_tokens_across_dp) is None:
            if (dp_metadata := forward_context.dp_metadata) is not None:
                num_tokens = dp_metadata.num_tokens_across_dp_cpu.max().item()
            else:
                num_tokens = common.num_actual_tokens
        if num_tokens > self.max_tokens:
            if self.full_mode:
                logger.warning_once(
                    "xlite: token number exceeded expected limit (%d >%d), consider opening an issue at %s",
                    num_tokens,
                    self.max_tokens,
                    "https://atomgit.com/openeuler/GVirt",
                )
            return self.npu_runnable(input_ids, positions, intermediate_tensors, inputs_embeds, **model_kwargs)

        # `input_ids` / `inputs_embeds` length = padded token count = the output rows consumers expect.
        if input_ids is not None:
            num_padded_input_tokens = input_ids.size(0)
        elif inputs_embeds is not None:
            num_padded_input_tokens = inputs_embeds.size(0)
        else:  # defensive: the model always receives at least one of the two
            num_padded_input_tokens = common.num_actual_tokens

        num_actual_tokens = common.num_actual_tokens
        # Rows handed to xlite: the true token count, or exactly one token for a DP dummy batch.
        num_forward_tokens = 1 if self._is_dummy_batch else num_actual_tokens
        xlite_attn_metadata = self._build_attn_meta(common, positions, self._is_dummy_batch)
        # under DP, `num_tokens` is the max number of tokens across all DP ranks for data alignment
        h = self.hidden_states[:num_tokens]
        input_ids = cast(torch.Tensor, input_ids)
        curr_stream = torch.npu.current_stream().npu_stream  # type: ignore[attr-defined]
        if curr_stream == 0:
            logger.warning_once(
                "xlite: current stream handle is 0; xlite will fall back to blocking stream synchronization."
            )
        if inputs_embeds is None or inputs_embeds.size(0) == 0:
            self.xlite_model.forward_v2(
                rt=self.xlite_rt,
                input=input_ids[:num_forward_tokens],
                attn_meta=xlite_attn_metadata,
                kv_cache=self.kv_caches,
                freqs_cis=[self.freq_cis],
                output=h,
                aux_outputs=self.aux_hidden_states,
                curr_stream=curr_stream,
            )
        else:
            inputs_embeds = inputs_embeds[:num_forward_tokens]
            deepstack_input_embeds = getattr(self.npu_runnable, "deepstack_input_embeds", [])
            xlite_deepstack_input_embeds = [
                deepstack_input[: inputs_embeds.size(0)] for deepstack_input in deepstack_input_embeds
            ]
            # Unlike `forward_v2` (whose binding takes `std::vector<at::Tensor>`), the
            # `forward_with_inputs_embeds_v2` binding takes a single `at::Tensor` for `freqs_cis`.
            self.xlite_model.forward_with_inputs_embeds_v2(
                rt=self.xlite_rt,
                input=inputs_embeds,
                attn_meta=xlite_attn_metadata,
                kv_cache=self.kv_caches,
                freqs_cis=self.freq_cis,
                output=h,
                aux_outputs=self.aux_hidden_states,
                curr_stream=curr_stream,
                deepstack_input=xlite_deepstack_input_embeds,
            )
            if deepstack_input_embeds and callable(
                _clear_stack := getattr(self.npu_runnable, "_clear_deepstack_input_embeds", None)
            ):
                _clear_stack(inputs_embeds.size(0))
        if self.aux_hidden_state_layers:
            return h[:num_padded_input_tokens], [aux[:num_padded_input_tokens] for aux in self.aux_hidden_states]
        return h[:num_padded_input_tokens]

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | torch.nn.Module:
        # TODO: consider implementing a custom logits computation path for xlite to avoid falling back to the native
        return self.npu_runnable.compute_logits(hidden_states)  # type: ignore[attr-defined]

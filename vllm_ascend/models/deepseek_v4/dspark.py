# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 DSpark draft model for Ascend.

DSpark weights are stored under the target checkpoint's ``mtp.*`` namespace,
but the draft path is a block drafter rather than the ordinary serial MTP
module. The target model provides selected layer hidden states; this model
projects them into the draft attention context and emits a full draft block.
"""

import json
import typing
from collections.abc import Iterable
from pathlib import Path

import regex as re
import torch
import torch.nn as nn
import vllm.envs as envs
from safetensors import safe_open
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm.model_executor.models.qwen3_dspark import DSparkConfidenceHead, DSparkMarkovHead
from vllm.model_executor.models.utils import PPMissingLayer, WeightsMapper, maybe_prefix, process_eagle_weight
from vllm.platforms import current_platform

from vllm_ascend.attention.dsa_v1 import OProjBufferPool
from vllm_ascend.models.common.ops.sequence_parallel import sp_padding_mask, sp_shard
from vllm_ascend.models.deepseek_v4.model import (
    AscendDeepseekV4ForCausalLM,
    DeepseekV2MixtureOfExperts,
    DeepseekV4DecoderLayer,
    DeepseekV4MoE,
)
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa


def _apply_dsv4_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    x: torch.Tensor,
    *,
    inverse: bool = False,
    rope=None,
) -> torch.Tensor:
    cos, sin = rope if rope is not None else get_cos_and_sin_dsa(positions)
    layer_name = rotary_emb.layername
    cos_t = cos[layer_name]
    sin_t = sin[layer_name]
    if inverse:
        sin_t = -sin_t
    return rotary_emb(x, cos_t, sin_t)


def get_dspark_vocab_info(vllm_config: VllmConfig, num_layers: int) -> tuple[bool, bool]:
    """Detect draft vocabulary ownership from the checkpoint index or shard headers."""
    assert vllm_config.speculative_config is not None
    load = get_draft_load_config(vllm_config)
    if load.load_format == "dummy":
        return False, False
    draft = vllm_config.speculative_config.draft_model_config
    folder = Path(draft.model)
    if not folder.is_dir():
        from copy import copy

        from huggingface_hub.utils import HFValidationError, validate_repo_id
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

        # A Hub ID can survive target loading. Resolve the same revision before
        # constructing the draft, otherwise its own vocabulary would be skipped.
        try:
            validate_repo_id(draft.model)
        except HFValidationError:
            return False, False
        if load.load_format == "rfork":
            load = copy(load)
            load.load_format = "auto"
            load.model_loader_extra_config = {}
        root, _, _, _ = DefaultModelLoader(load)._prepare_weights(draft.model, None, draft.revision, False, None)
        folder = Path(root)

    embed = "mtp.0.embed.weight"
    head = f"mtp.{num_layers - 1}.head.weight"
    for name in ("model.safetensors.index.json", "quant_model_weights.safetensors.index.json"):
        index = folder / name
        if index.is_file():
            with index.open(encoding="utf-8") as stream:
                weights = json.load(stream).get("weight_map")
            if not isinstance(weights, dict):
                raise ValueError(f"Missing or invalid weight_map in {index}")
            return embed in weights, head in weights

    has_embed = has_head = False
    for shard in folder.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt", device="cpu") as checkpoint:
            keys = checkpoint.keys()
            has_embed |= embed in keys
            has_head |= head in keys
        if has_embed and has_head:
            break
    return has_embed, has_head


def _get_dspark_num_mtp_layers(config: PretrainedConfig) -> int:
    num_layers = getattr(config, "n_mtp_layers", None)
    if num_layers is None:
        num_layers = getattr(config, "dspark_num_mtp_layers", 3)
    return int(num_layers or 3)


# NOTE: Keep this implementation identical to
# vllm.models.deepseek_v4.nvidia.dspark._duplicate_context_wkv_weights.
# It remains local to avoid importing the NVIDIA DSpark model module solely
# for this weight-loading helper.
_CONTEXT_WKV_RE = re.compile(r"^mtp\.(\d+)\.attn\.wkv\.(.+)$")


def _duplicate_context_wkv_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    num_layers: int,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Duplicate each draft layer's WKV params into the stacked projection."""
    for name, weight in weights:
        yield name, weight

        match = _CONTEXT_WKV_RE.fullmatch(name)
        if match is None:
            continue

        layer_idx = int(match.group(1))
        if layer_idx >= num_layers:
            continue

        stacked_weight = weight.detach()
        stacked_weight.shard_id = layer_idx

        yield f"context_wkv_proj.{match.group(2)}", stacked_weight


def _init_draft_attention(
    layers: nn.ModuleDict, vllm_config: VllmConfig, rope_layer_names: list[str] | None = None
) -> OProjBufferPool:
    pool = OProjBufferPool()
    if vllm_config.speculative_config.prefill_context_kv_only:
        return pool

    device = torch.device(current_platform.device_type)
    for i, layer in enumerate(layers.values()):
        wrapper = layer.self_attn.dsa_attn
        attn = wrapper.dsa_attn
        if rope_layer_names is not None:
            # One writer even when draft layers span multiple cache groups.
            if i == 0:
                wrapper.rope_update_layer_names = rope_layer_names
            attn.uses_dspark_rope = True
        attn.impl._oproj_buffer_pool = pool
        attn.impl.reserve_oproj_buffers(device, vllm_config.model_config.dtype)
    return pool


def _context_kv_layer_modules(layers: nn.ModuleDict) -> Iterable[nn.Module]:
    for layer in layers.values():
        attn = layer.self_attn
        yield attn.kv_norm
        yield attn.dsa_attn.dsa_attn


class DeepseekV4DSparkModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.vllm_config = vllm_config
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.hc_mult = config.hc_mult
        self.hidden_size = config.hidden_size
        self.block_size = int(config.dspark_block_size)
        self.target_layer_ids = list(config.dspark_target_layer_ids)
        self.num_dspark_layers = _get_dspark_num_mtp_layers(config)
        self.mtp_start_layer_idx = config.num_hidden_layers

        # Populated by the draft wrapper or shared with the target after loading.
        self.embed_tokens: nn.Module | None = None
        self.layers = nn.ModuleDict(
            {
                str(self.mtp_start_layer_idx + idx): DeepseekV4DecoderLayer(
                    vllm_config,
                    # Keep the parent prefix: quant description and FT reload
                    # keys use the mapper's "model.mtp.N" namespace.
                    prefix=maybe_prefix(prefix, f"mtp.{idx}"),
                    is_draft_layer=True,
                )
                for idx in range(self.num_dspark_layers)
            }
        )
        first_layer = self.layers[str(self.mtp_start_layer_idx)]
        self._rope_layers = [layer.self_attn.rotary_emb.layername for layer in self.layers.values()]
        self._oproj_buffer_pool = _init_draft_attention(self.layers, vllm_config, rope_layer_names=self._rope_layers)
        self.use_sequence_parallel_moe = first_layer.use_sequence_parallel_moe

        # Stack the WKV projections from all DSpark layers into one linear.
        #
        # Important for Ascend quantization:
        # ModelSlim chooses the quantization method according to the linear prefix.
        # context_wkv_proj is a synthetic runtime module and does not exist in the
        # checkpoint quantization description, so reuse the first DSpark WKV prefix
        # when selecting its quantization scheme. The description keys on the
        # mapped "model.mtp.N" namespace.
        self.context_wkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.head_dim] * self.num_dspark_layers,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "mtp.0.self_attn.wkv"),
            disable_tp=True,
        )

        _model_quant_cfg = getattr(config, "quantization_config", None)
        _main_proj_qconfig = (
            vllm_config.quant_config
            if _model_quant_cfg is not None and _model_quant_cfg.get("quant_method") == "fp8"
            else None
        )
        self.main_proj = ColumnParallelLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=_main_proj_qconfig,
            prefix=maybe_prefix(prefix, f"layers.{self.mtp_start_layer_idx}.main_proj"),
            gather_output=True,
        )
        self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        first_layer.main_proj = self.main_proj
        first_layer.main_norm = self.main_norm

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        last_layer_idx = self.mtp_start_layer_idx + self.num_dspark_layers - 1
        draft_vocab_size = getattr(config, "draft_vocab_size", None) or config.vocab_size
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            draft_vocab_size,
            config.dspark_markov_rank,
            prefix=maybe_prefix(
                prefix,
                f"layers.{last_layer_idx}.markov_head",
            ),
        )

        self.confidence_head = DSparkConfidenceHead(
            input_dim=config.hidden_size + config.dspark_markov_rank,
            prefix=maybe_prefix(prefix, "confidence_head"),
            bias=False,
            with_markov=True,
        )
        last_layer = self.layers[str(last_layer_idx)]
        last_layer.norm = self.norm
        last_layer.markov_head = self.markov_head

        # Keep HC head parameters only on the model, where checkpoint names map.
        # Decoder aliases would register them twice, but layerwise reload only
        # records the model owner; forward also reads these model parameters.
        hc_dim = self.hc_mult * config.hidden_size
        self.hc_head_fn = nn.Parameter(
            torch.empty(self.hc_mult, hc_dim, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_head_base = nn.Parameter(
            torch.empty(self.hc_mult, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_head_scale = nn.Parameter(
            torch.empty(1, dtype=torch.float32),
            requires_grad=False,
        )

        self.norm_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.dsa_attn.swa_cache_layer.prefix for layer in self.layers.values()]

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.main_norm(self.main_proj(aux_hidden_states))

    def context_kv_modules(self) -> list[nn.Module]:
        """Return modules needed to compute and write context KV on prefill."""
        return [self.main_proj, self.main_norm, self.context_wkv_proj, *_context_kv_layer_modules(self.layers)]

    def _project_shared_kv(
        self,
        kv: torch.Tensor,
        positions: torch.Tensor,
        attn: type[nn.Module] | None = None,
        rope=None,
    ) -> torch.Tensor:
        assert attn is not None
        kv = attn.kv_norm(kv)
        # npu_rotary_mul writes its result back to the input storage
        # (ComplexExpRotaryEmbedding.forward ends with y.copy_(...)), so rope
        # can run in-place on the rope-segment view of kv; the previous
        # split -> rope -> cat -> contiguous round-trip was a redundant copy.
        k_pe = kv[:, attn.nope_head_dim :]
        _apply_dsv4_rope(
            attn.rotary_emb,
            positions,
            k_pe.unsqueeze(1),
            rope=rope,
        )
        return kv.view(-1, 1, attn.head_dim)

    def _store_standard_swa_kv(
        self,
        shared_kv: torch.Tensor,
        slot_mapping: torch.Tensor | None,
        attn: type[nn.Module] | None = None,
    ) -> None:
        if slot_mapping is None or slot_mapping.numel() == 0:
            return

        assert attn is not None
        swa_cache_layer = attn.dsa_attn.swa_cache_layer
        swa_kv_cache = getattr(swa_cache_layer, "kv_cache", None)
        if swa_kv_cache is None:
            return
        while isinstance(swa_kv_cache, (list, tuple)) and len(swa_kv_cache) == 1:
            swa_kv_cache = swa_kv_cache[0]

        from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan, write_dsa_cache

        dsa_impl = attn.dsa_attn.dsa_attn.impl
        turboquant = getattr(dsa_impl, "turboquant", None)
        if turboquant is not None:
            # Draft queries and context KV must use the same rotated basis.
            shared_kv = turboquant.forward(shared_kv)
            if slot_mapping.ndim == 1:
                slot_mapping = dsa_impl.get_kv_plan().format_dsa_slot_mapping(slot_mapping, swa_cache_layer.block_size)
            write_dsa_cache(swa_kv_cache, shared_kv, slot_mapping)
            return

        if slot_mapping.ndim == 1:
            slot_mapping = get_dsa_attn_kv_plan(self.vllm_config).format_dsa_slot_mapping(
                slot_mapping, swa_cache_layer.block_size
            )
        get_dsa_attn_kv_plan(self.vllm_config).dsa_kv_compress_scatter(swa_kv_cache, shared_kv, slot_mapping)

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: list[torch.Tensor | None] | None = None,
    ) -> None:
        if context_states.numel() == 0 or context_positions.numel() == 0:
            return
        # All DSpark layers consume the same context hidden states.
        # Stack their WKV projections so that we only launch one linear op.
        # Profile runs omit slot mappings but must still exercise this new
        # projection so its workspace is included in memory profiling.
        all_kv = self.context_wkv_proj(context_states).view(
            context_states.shape[0],
            self.num_dspark_layers,
            self.config.head_dim,
        )
        if context_slot_mapping is None:
            return

        rope = get_cos_and_sin_dsa(
            context_positions,
            layer_names=self._rope_layers,
        )
        for layer_idx, (layer, kv) in enumerate(zip(self.layers.values(), all_kv.unbind(1), strict=True)):
            layer_context_slot_mapping = context_slot_mapping[layer_idx]
            if layer_context_slot_mapping is None:
                continue
            attn = layer.self_attn
            shared_kv = self._project_shared_kv(
                kv,
                context_positions,
                attn,
                rope=rope,
            )
            self._store_standard_swa_kv(shared_kv, layer_context_slot_mapping, attn)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        assert self.embed_tokens is not None
        hidden_states = self.embed_tokens(input_ids).unsqueeze(-2).repeat(1, self.hc_mult, 1)
        full_num_tokens = positions.shape[0]
        use_sp = self.use_sequence_parallel_moe
        orig_is_padding = None
        forward_context = None
        if use_sp:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                orig_is_padding = forward_context.is_padding
                forward_context.is_padding = sp_padding_mask(orig_is_padding, hidden_states)
            hidden_states = sp_shard(hidden_states)
            input_ids = sp_shard(input_ids)

        residual = None
        for layer in self.layers.values():
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                llama_4_scaling=None,
                input_ids=input_ids,
            )
        if use_sp:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
            hidden_states = hidden_states[:full_num_tokens]

        if forward_context is not None:
            forward_context.is_padding = orig_is_padding
        head_hidden = self.hc_head(hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base)
        return head_hidden

    def hc_head(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        shape, dtype = x.size(), x.dtype
        x = x.flatten(1).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = torch.nn.functional.linear(x, hc_fn) * rsqrt
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)
        return y.to(dtype)

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor, logits_processor: LogitsProcessor) -> torch.Tensor:
        return self.markov_head.bias(markov_embed, logits_processor)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: ParallelLMHead,
        logits_processor: LogitsProcessor,
    ) -> torch.Tensor:
        return logits_processor(lm_head, self.norm(hidden_states))

    def get_expert_mapping(self, *, num_redundant_experts: int = 0) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=num_redundant_experts,
        )


class DSparkDeepseekV4ForCausalLM(nn.Module, DeepseekV2MixtureOfExperts, SupportsEagle3):
    draft_id_to_target_id = None
    has_own_embed_tokens = False
    has_own_lm_head = False
    # Extend the target's checkpoint mapping with the DSpark-specific rename,
    # e.g. mtp.0.ffn.experts.7.w1.weight -> model.mtp.0.mlp.experts.7.gate_proj.weight.
    hf_to_vllm_mapper = AscendDeepseekV4ForCausalLM.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={".gate.bias": ".gate.e_score_correction_bias"}
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.config = vllm_config.speculative_config.draft_model_config.hf_config

        # check if quant config exist
        from vllm_ascend.utils import get_rotation_path

        self.rotation_path = get_rotation_path(vllm_config) if vllm_config.quant_config is not None else None

        self.model = DeepseekV4DSparkModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        self.has_own_embed_tokens, self.has_own_lm_head = get_dspark_vocab_info(
            vllm_config, self.model.num_dspark_layers
        )
        # Shared modules are assigned by load_dspark_model after loading.
        if self.has_own_embed_tokens:
            self.model.embed_tokens = VocabParallelEmbedding(
                self.model.config.vocab_size,
                self.model.config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "model.embed_tokens"),
            )
        self.lm_head: ParallelLMHead | None = None
        if self.has_own_lm_head:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.expert_weights: typing.MutableSequence[typing.Sequence[torch.Tensor]] = []
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.moe_layers: list[nn.Module] = []
        self.moe_mlp_layers: list[DeepseekV4MoE] = []
        example_moe = None
        for layer in self.model.layers.values():
            if isinstance(layer, PPMissingLayer):
                continue

            assert isinstance(layer, DeepseekV4DecoderLayer)
            if isinstance(layer.mlp, DeepseekV4MoE):
                # Pick last one layer since the first ones may be dense layers.
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(example_moe)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            positions=positions,
        )

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Full-vocab draft: base logits, no d2t scatter.
        return self.compute_logits(hidden_states)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids  # full-vocab: draft ids are target ids

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        del spec_step_idx
        assert self.lm_head is not None
        return self.model.compute_logits(
            hidden_states,
            self.lm_head,
            self.logits_processor,
        )

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_bias(markov_embed, self.logits_processor)

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return self.model.get_draft_kv_cache_layer_names()

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(aux_hidden_states)

    def context_kv_modules(self) -> list[nn.Module]:
        """Delegate context-KV module selection to the underlying DSpark model."""
        return self.model.context_kv_modules()

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states,
            context_positions,
            context_slot_mapping,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the ``mtp.{i}.*`` draft weights from the target checkpoint.

        Non-MTP weights belong to the target model and are skipped, except for
        the HC head fallbacks.
        """
        expert_mapping = self.model.get_expert_mapping(num_redundant_experts=self.num_redundant_experts)

        # (param_name, checkpoint shard name, shard_id) for non-expert
        # stacked parameters. Ascend keeps wq_a and wkv as separate parameters.
        stacked_params_mapping = [
            ("mlp.gate_up_proj", "mlp.gate_proj", 0),
            ("mlp.gate_up_proj", "mlp.up_proj", 1),
            ("shared_experts.gate_up_proj", "shared_experts.gate_proj", 0),
            ("shared_experts.gate_up_proj", "shared_experts.up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        loaded_head_names: set[str] = set()
        head_dst_names = {
            "model.hc_head_fn",
            "model.hc_head_base",
            "model.hc_head_scale",
        }

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        n_local_head = self.config.num_attention_heads // tp_size
        head_start = n_local_head * tp_rank
        head_end = n_local_head * (tp_rank + 1)

        # Keep the per-layer WKV weights for draft-token forward and load one
        # extra packed copy into context_wkv_proj. This adds hidden_size *
        # head_dim * num_dspark_layers elements plus quantization metadata,
        # trading memory for one merged context projection instead of one per
        # layer.
        weights = _duplicate_context_wkv_weights(weights, self.model.num_dspark_layers)

        for name, loaded_weight in weights:
            is_draft_weight = name.startswith("mtp.")
            if name in ("embed.weight", "head.weight"):
                continue
            if name in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
                name = f"model.{name}"
            else:
                mapped_name = self._remap_dspark_name(name)
                if mapped_name is None:
                    continue
                name = mapped_name

            # On reload the shared target parameters may already be in params_dict.
            if (name == "model.embed_tokens.weight" and not self.has_own_embed_tokens) or (
                name == "lm_head.weight" and not self.has_own_lm_head
            ):
                raise ValueError(f"DSpark weight {name} was missing from the local checkpoint metadata")

            # Main-model heads are fallbacks only. Concurrent shard loading can
            # yield either namespace first; an MTP head must always win without
            # buffering the checkpoint or depending on shard completion order.
            if name in head_dst_names:
                if is_draft_weight:
                    loaded_head_names.add(name)
                elif name in loaded_head_names:
                    continue

            # Detect whether the checkpoint ships its own embed_tokens / lm_head
            # for the draft model.
            process_eagle_weight(self, name)

            # Expert scale parameters use Ascend's ``weight_scale`` convention.
            if name.endswith(".scale"):
                name = name.replace(".scale", ".weight_scale")

            if name.startswith("model.context_wkv_proj."):
                param = params_dict[name]

                param.weight_loader(
                    param,
                    loaded_weight,
                    loaded_weight.shard_id,
                )

                loaded_params.add(name)
                continue

            # The multimodal checkpoint also contains one vision-router bias
            # for each MTP/DSpark layer.  DSpark runs only during text decode,
            # so draft MoE gates intentionally do not expose ``bias_vl``.
            # Do not alias it to the text correction bias: that would change
            # text routing whenever speculative decoding is enabled.
            if name.endswith(".e_score_correction_bias_vl") and name not in params_dict:
                logger.info_once("Ignoring vision-only router bias while loading the text-only DSpark drafter")
                continue

            if ".experts." in name:
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in name:
                        continue
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    weight_loader = typing.cast(typing.Callable[..., bool], param.weight_loader)
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                        break
                continue

            # Stacked rules only apply to decoder-layer weights. Head-stack
            # parameters load directly through the fallback below.
            is_layer_param = name.startswith("model.layers.")
            for param_name, weight_name, stacked_shard_id in stacked_params_mapping:
                if not is_layer_param or f".{weight_name}." not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, stacked_shard_id)
                loaded_params.add(name)
                break
            else:
                if "attn_sink" in name:
                    param = params_dict[name]
                    # Route the write through the parameter's loader, like the
                    # target model does. A live weight update runs inside vLLM's
                    # layerwise reload, which parks the layer on the meta device
                    # and only replays loads made through ``weight_loader``; a
                    # direct ``copy_`` lands on the meta tensor and is lost, so
                    # the draft model's sinks would keep their dummy values.
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    # Handle attention sinks (distributed across ranks)
                    weight_loader(param, loaded_weight[head_start:head_end])
                    loaded_params.add(name)
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def _remap_dspark_name(self, name: str) -> str | None:
        if name.startswith("context_wkv_proj."):
            return f"model.{name}"

        m = re.match(r"mtp\.(\d+)\.(.*)", name)
        if m is None:
            return None
        stage = int(m.group(1))
        rest = m.group(2)

        if stage == self.model.num_dspark_layers - 1 and rest.startswith("confidence_head."):
            return f"model.{rest}"

        if stage == 0 and rest == "embed.weight":
            return "model.embed_tokens.weight"
        if stage == self.model.num_dspark_layers - 1 and rest == "head.weight":
            return "lm_head.weight"
        if rest.startswith(("hc_head_fn", "hc_head_base", "hc_head_scale")):
            return f"model.{rest}"

        first_layer_idx = self.config.num_hidden_layers
        last_layer_idx = first_layer_idx + self.model.num_dspark_layers - 1
        if rest.startswith(("main_proj.", "main_norm.")):
            layer_idx = first_layer_idx
        elif rest.startswith(("norm.", "markov_head.")):
            layer_idx = last_layer_idx
        else:
            layer_idx = first_layer_idx + stage
        name = f"model.layers.{layer_idx}.{rest}"

        # The remaining checkpoint renames (w1/w3/w2, attn/ffn, norm, .scale,
        # .gate.bias) live in this drafter's mapper.
        return self.hf_to_vllm_mapper._map_name(name)

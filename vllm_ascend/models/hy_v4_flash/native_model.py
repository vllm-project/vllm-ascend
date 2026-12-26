# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import MutableSequence, Sequence
from contextlib import contextmanager
from copy import copy
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.utils import WeightsMapper, copy_pp_buffers, is_pp_missing_parameter
from vllm.models.hy_v4.nvidia.model import HYV4ForCausalLM, HYV4Model
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashDecoderLayer, HYV4FlashModel
from vllm.models.hy_v4_flash.nvidia.moe import HYV4FlashFeedForward
from vllm.sequence import IntermediateTensors

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import BATCH_VERIFY_MAX_QUERIES
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import is_prefill_batch

from .attention_backend import get_flash_attention_metadata
from .config import (
    has_cann_prefill_operators,
    is_decode_consumer,
    uses_decode_fusions,
    uses_eager_prefill_fusions,
    uses_prefill_ops,
)
from .engram import FlashEngram, FlashNgramHashState
from .ihc import FlashHCHeadLayer, FlashHCLayer
from .model import AscendHYV4FlashForCausalLM as TargetForCausalLM
from .moe import AscendFlashMoE
from .native_attention import AscendHYV4FlashAttention, FlashAttentionBackend
from .vocab import FlashLogitsProcessor, project_fp32_head

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import MoERunner

logger = init_logger_ascend(__name__)


# ACLGraphs retain device addresses, not Python tensor references. Preallocate
# one max-sized identity buffer before capture; every decode bucket uses a
# contiguous slice with the same address instead of growing a per-shape cache.
def _mega_mhc_identity_buffer(max_tokens: int, device: torch.device | str) -> torch.Tensor:
    return torch.eye(4, dtype=torch.float32, device=device).expand(max_tokens, -1, -1).contiguous()


class PrefetchedEngramRows:
    """Wait only for the table read by the consuming layer."""

    def __init__(self, outputs):
        self.outputs = outputs

    def __getitem__(self, index):
        rows, ready = self.outputs[index]
        stream = torch.npu.current_stream(device=rows.device)
        stream.wait_event(ready)
        rows.record_stream(stream)
        return rows


def _supports_pipeline_decode_graph(vllm_config: VllmConfig) -> bool:
    """Only the dedicated two-stage, single-replica DFly consumer can replay."""
    parallel = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    return (
        is_decode_consumer(vllm_config)
        # TODO: Revisit PP3+ when V2 warmup posts all deferred receives before device synchronization.
        and parallel.pipeline_parallel_size == 2
        and parallel.tensor_parallel_size == parallel.data_parallel_size == 1
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and vllm_config.model_config.quantization == "ascend"
        and spec is not None
        and (getattr(spec, "custom_method", None) or spec.method) == "dfly"
        # Verification needs one query for the sampled token in addition to the drafts.
        and type(spec.num_speculative_tokens) is int
        and 1 <= spec.num_speculative_tokens < BATCH_VERIFY_MAX_QUERIES
    )


def _validate_eplb(vllm_config: VllmConfig) -> None:
    parallel = vllm_config.parallel_config
    model = vllm_config.model_config
    # The worker has already selected the Ascend all-to-all backend. The
    # upstream Flash verifier only accepts CUDA backends at this point.
    if parallel.enable_elastic_ep or parallel.eplb_config.initial_placement is not None:
        raise ValueError("HYV4 Flash EPLB requires fixed ranks and default initial placement")
    if not parallel.enable_expert_parallel or parallel.pipeline_parallel_size != 1:
        raise ValueError("HYV4 Flash EPLB requires expert parallelism and pipeline_parallel_size=1")
    if parallel.eplb_config.num_redundant_experts or parallel.expert_placement_strategy != "linear":
        raise ValueError("HYV4 Flash EPLB requires linear placement without redundant experts")
    description = getattr(vllm_config.quant_config, "quant_description", {})
    if model.quantization != "ascend" or description.get("model_quant_type") != "W4A8_MXFP":
        raise ValueError("HYV4 Flash EPLB requires ModelSlim W4A8_MXFP weights")
    if get_ascend_config().enable_fused_mc2:
        raise ValueError("HYV4 Flash EPLB requires enable_fused_mc2=0")
    spec = vllm_config.speculative_config
    if spec is not None and spec.draft_enable_eplb:
        raise ValueError("HYV4 Flash EPLB with DFly requires draft_enable_eplb=false")


def validate_runtime(vllm_config: VllmConfig) -> None:
    model = vllm_config.model_config
    config = model.hf_text_config
    config.validate_flash_config()
    parallel = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    transfer = vllm_config.kv_transfer_config
    if parallel.pipeline_parallel_size > 1:
        if not config.enable_ihc or (not model.enforce_eager and not _supports_pipeline_decode_graph(vllm_config)):
            raise ValueError(
                "HYV4 Flash Ascend pipeline parallelism requires eager iHC or a dedicated "
                "TP1 DP1 PP2 iHC consumer with ModelSlim, FULL_DECODE_ONLY and DFly "
                f"(num_speculative_tokens from 1 to {BATCH_VERIFY_MAX_QUERIES - 1})"
            )
        if transfer is not None and transfer.kv_role == "kv_both":
            raise ValueError("HYV4 Flash PP requires separate KV producer and consumer roles")
        # PP Decode maps whole packed pages between different layer groups.
        if is_decode_consumer(vllm_config) and (
            transfer.kv_connector != "MooncakeConnectorV2" or transfer.get_from_extra_config("use_layerwise", False)
        ):
            raise ValueError("HYV4 Flash PP requires MooncakeConnectorV2 in pull mode")
        if uses_prefill_ops(vllm_config):
            if spec is not None:
                raise ValueError("HYV4 Flash PP on a KV producer requires speculative decoding to be disabled")
        elif parallel.use_sequence_parallel_moe:
            raise ValueError("HYV4 Flash PP decode requires sequence-parallel MoE to be disabled")
    for field in (
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, field) != 1:
            raise ValueError(f"HYV4 Flash Ascend requires {field}=1")
    if parallel.enable_dbo:
        raise ValueError("HYV4 Flash Ascend does not support dual batch overlap")
    if vllm_config.compilation_config.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        raise ValueError("HYV4 Flash Ascend supports eager or FULL_DECODE_ONLY ACL graphs")
    if model.dtype != torch.bfloat16:
        raise ValueError("HYV4 Flash Ascend requires BF16 compute")
    if not FlashAttentionBackend.supports_kv_cache_dtype(cast(CacheDType, vllm_config.cache_config.cache_dtype)):
        raise ValueError("HYV4 Flash Ascend requires BF16 or FP8 KV cache")
    if not model.enforce_eager and vllm_config.cache_config.cache_dtype != "fp8":
        raise ValueError("HYV4 Flash target ACLGraph requires FP8 KV cache")
    if model.quantization == "fp8":
        block = getattr(vllm_config.quant_config, "weight_block_size", None)
        if tuple(block or ()) != (128, 128):
            raise ValueError("HYV4 Flash Ascend requires FP8 weights with 128x128 block scales")
    elif model.quantization == "ascend":
        description = getattr(vllm_config.quant_config, "quant_description", {})
        recipe = description.get("model_quant_type")
        supported = recipe == "W4A8_MXFP" or (recipe == "W4A4_MXFP4" and uses_prefill_ops(vllm_config))
        if not is_950() or not supported or description.get("group_size", 32) != 32:
            raise ValueError(
                "HYV4 Flash ModelSlim requires W4A8_MXFP with group size 32 on Ascend 950. "
                "Dedicated prefill also supports W4A4_MXFP4 with the same constraints."
            )
    elif model.quantization is not None:
        raise ValueError("HYV4 Flash Ascend accepts BF16, block-wise FP8, or supported ModelSlim checkpoints")
    ascend = get_ascend_config()
    if parallel.enable_eplb:
        if not hasattr(TargetForCausalLM, "set_eplb_state"):
            raise ValueError("HYV4 Flash EPLB requires vLLM with HY4 Flash EPLB support (vllm-project/vllm#76153)")
        _validate_eplb(vllm_config)
    # Public mode 2 normalizes to 1. HY4's latent projections require the
    # shared expert to stay outside the routed MegaMoE operator.
    if ascend.enable_fused_mc2 and (
        model.quantization != "ascend" or ascend.megamoe_shared_expert_fusion or not use_cann_megamoe(vllm_config)
    ):
        raise ValueError("HYV4 Flash fused MC2 requires CANN MegaMoE (enable_fused_mc2=2) with ModelSlim MXFP and EP")
    if spec is not None and (getattr(spec, "custom_method", None) or spec.method) != "dfly":
        raise ValueError("HYV4 Flash Ascend requires DFly for speculative decoding")
    # Synchronous PP can schedule drafts before the previous sampled token
    # reaches the first stage, leaving fewer query rows than verification logits.
    if parallel.pipeline_parallel_size > 1 and spec is not None and not vllm_config.scheduler_config.async_scheduling:
        raise ValueError("HYV4 Flash pipeline parallelism with DFly requires async scheduling")
    if vllm_config.lora_config is not None:
        raise ValueError("HYV4 Flash Ascend does not support LoRA")
    if config.kv_lora_rank != 512 or config.qk_rope_head_dim != 64:
        raise ValueError("HYV4 Flash requires a 512-wide MLA latent and 64 rotary dimensions")
    if not (config.learnable_sink and config.gated_mla and config.gating_type == "elementwise"):
        raise ValueError("HYV4 Flash requires learned sinks and elementwise MLA gates")
    if (
        getattr(config, "gate_lora_rank", None) is not None
        or getattr(config, "o_lora_rank", None) is not None
        or getattr(config, "gate_groups", 1) != 1
        or getattr(config, "o_groups", 1) != 1
        or getattr(config, "full_nope", False)
        or not getattr(config, "qk_norm", True)
        or config.qk_rope_head_dim != config.swa_qk_rope_head_dim
    ):
        raise ValueError("HYV4 Flash Ascend requires ungrouped MLA projections and equal rotary widths")
    for field in ("num_attention_heads", "swa_num_attention_heads"):
        if getattr(config, field) % parallel.tensor_parallel_size:
            raise ValueError(f"{field} must be divisible by tensor_parallel_size")


class AscendHYV4FlashDecoderLayer(HYV4FlashDecoderLayer):
    attention_cls = AscendHYV4FlashAttention
    hc_layer_cls = FlashHCLayer
    moe_cls = AscendFlashMoE

    def __init__(
        self,
        config,
        vllm_config,
        cache_config=None,
        quant_config=None,
        prefix="",
        topk_indices_buffer=None,
        ihc_sequence_parallel=False,
    ):
        torch.nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.enable_ihc = config.enable_ihc
        self.self_attn = self.attention_cls(
            vllm_config,
            config,
            self.layer_idx,
            f"{prefix}.self_attn",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        dense = (config.mlp_layer_types or ())[self.layer_idx] == "dense"
        mlp_cls = HYV4FlashFeedForward if dense else self.moe_cls
        self.mlp = mlp_cls(config, quant_config, f"{prefix}.mlp")
        self.block_type = "feedforward" if dense else "moe"
        self.hc_attn_layer = self.hc_layer_cls(config, self.layer_idx, prefix=f"{prefix}.hc_attn_layer")
        self.hc_mlp_layer = self.hc_layer_cls(config, self.layer_idx, prefix=f"{prefix}.hc_mlp_layer")
        self.defer_reduction = False
        self.ihc_attn_boundary = self.ihc_mlp_boundary = None
        parallel = vllm_config.parallel_config
        self._use_mega_mhc_decode = uses_decode_fusions(vllm_config)
        self._use_mega_mhc_prefill = uses_eager_prefill_fusions(vllm_config)
        self._use_mega_mhc = (
            (self._use_mega_mhc_decode or self._use_mega_mhc_prefill)
            and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
            and config.enable_ihc
            and config.hidden_size == 3072
            and has_cann_prefill_operators("mega_mhc")
        )
        self._mega_mhc_params = None
        self._mega_mhc_attention_params = None
        self._mega_mhc_identity = None
        if self.self_attn.use_cann_prefill:
            self.hc_attn_layer.configure_prefill_post()
            self.hc_mlp_layer.configure_prefill_post()
        if is_decode_consumer(vllm_config):
            self.hc_attn_layer.configure_decode_post()
            self.hc_mlp_layer.configure_decode_post()
        self._configure_sequence_parallel(vllm_config, config)

    def _configure_sequence_parallel(self, vllm_config, config):
        self.sequence_parallel = vllm_config.parallel_config.use_sequence_parallel_moe and self.block_type == "moe"
        if self.sequence_parallel:
            layers = config.mlp_layer_types
            engram_layers = config.engram_layer_ids or ()
            index = self.layer_idx
            pp = get_pp_group()
            start, end = get_pp_indices(len(layers), pp.rank_in_group, pp.world_size)
            # Engram consumes full token rows before the decoder layer.
            # PP also transfers full token rows between stages.
            self.input_is_sharded = index > start and layers[index - 1] != "dense" and index + 1 not in engram_layers
            self.keep_output_sharded = (
                index + 1 < end and layers[index + 1] != "dense" and index + 2 not in engram_layers
            )
            self.self_attn.o_proj.reduce_results = False
            self.self_attn.sequence_parallel_output = True
            if self.enable_ihc:
                self.hc_attn_layer.hc_pre.sequence_parallel_input = self.input_is_sharded
                self.hc_mlp_layer.hc_pre.sequence_parallel_input = True

    def _forward_normal(self, positions, hidden_states, residual):
        if not self.sequence_parallel:
            return super()._forward_normal(positions, hidden_states, residual)

        num_tokens = positions.shape[-1]
        if residual is not None:
            hidden_states = hidden_states + residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.input_is_sharded:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
        else:
            residual = sp_shard(residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        residual = hidden_states + residual
        hidden_states = self.mlp(self.post_attention_layernorm(residual))
        if not self.keep_output_sharded:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
            residual = sp_all_gather(residual)[:num_tokens]
        return hidden_states, residual

    def pack_mega_mhc_weights(self):
        if not self._use_mega_mhc:
            return
        self._mega_mhc_params = self._pack_mega_mhc_params(self.hc_mlp_layer.hc_pre, self.post_attention_layernorm)
        self._mega_mhc_attention_params = self._pack_mega_mhc_params(self.hc_attn_layer.hc_pre, self.input_layernorm)

    @staticmethod
    def _pack_mega_mhc_params(pre, norm):
        fn, scale, base = pre.hc_fn.weight, pre.hc_scale, pre.hc_base
        if (
            pre.hc_mult == 4
            and pre.magnitude == 2.0
            and fn.shape == (8, 12288)
            and scale.shape == (2,)
            and base.shape == (8,)
            and fn.dtype == scale.dtype == base.dtype == torch.float32
            and fn.device.type == "npu"
            and fn.device == scale.device == base.device == norm.weight.device
        ):
            # HY4 iHC has eight projection rows. MegaMHC also reserves
            # sixteen rows for mixing that the iHC residual does not use.
            return (
                torch.cat((fn.detach(), fn.new_zeros((16, 12288)))),
                torch.cat((scale.detach(), scale.new_zeros(1))),
                torch.cat((base.detach(), base.new_zeros(16))),
                norm.weight.detach().float().contiguous(),
            )

        return None

    def _prepare_mega_mhc_attention(self, hidden_states):
        hidden_states = self.hc_attn_layer.prepare_input(hidden_states)
        hidden_states, post_gates, residual = self.hc_attn_layer.pre(hidden_states)
        return self.input_layernorm(hidden_states), post_gates, residual

    def _mega_mhc_boundary(self, hidden_states, residual, post_gates, params, pre, norm):
        from cann_ops_transformer.ops import mega_mhc

        tokens = hidden_states.shape[0]
        identity = self._mega_mhc_identity
        if identity is None or tokens > identity.shape[0]:
            raise RuntimeError(
                f"HY4 MegaMHC identity buffer is not initialized for {tokens} tokens; "
                "preallocate it before graph capture"
            )
        residual, post, _, _, hidden_states, _, _ = mega_mhc(
            hidden_states.contiguous(),
            residual,
            post_gates.unsqueeze(-1),
            *params,
            comb_res_mix=identity[:tokens],
            rms_norm_eps=norm.variance_epsilon,
            hc_norm_eps=pre.layernorm_epsilon,
            hc_pre_eps=pre.hc_eps,
            hc_post_scale=pre.magnitude,
        )
        # MegaMHC adds epsilon to pre gates only; HY4 also offsets post gates.
        return hidden_states, post.squeeze(-1) + pre.hc_eps, residual

    def _finish_mega_mhc_mlp(self, positions, hidden_states, post_gates, residual):
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, post_gates, residual = self._mega_mhc_boundary(
            hidden_states,
            residual,
            post_gates,
            self._mega_mhc_params,
            self.hc_mlp_layer.hc_pre,
            self.post_attention_layernorm,
        )
        logger.info_once("HYV4 Flash uses CANN MegaMHC for the attention-to-MLP boundary.")
        return self.mlp(hidden_states), residual, post_gates

    def _has_mega_mhc_batch(self):
        if self.sequence_parallel or self._mega_mhc_params is None:
            return False
        meta = get_flash_attention_metadata(self.self_attn.layer_name)
        return (
            getattr(self, "_use_mega_mhc_decode", False)
            and meta is not None
            and meta.decode_seq_lens is not None
            and not is_prefill_batch(meta)
        )

    def _has_mega_mhc_prefill(self):
        if not getattr(self, "_use_mega_mhc_prefill", False) or self.sequence_parallel or self._mega_mhc_params is None:
            return False
        return is_prefill_batch(get_flash_attention_metadata(self.self_attn.layer_name))

    def _can_use_mega_mhc(self, hidden_states):
        return (
            hidden_states.ndim == 3
            and hidden_states.shape[0] >= 1
            and hidden_states.shape[1:] == (4, 3072)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and (self._has_mega_mhc_batch() or (hidden_states.shape[0] >= 2048 and self._has_mega_mhc_prefill()))
        )

    def _forward_ihc(self, positions, hidden_states):
        if not self.sequence_parallel:
            if self._can_use_mega_mhc(hidden_states):
                attention = self._prepare_mega_mhc_attention(hidden_states)
                return self.hc_mlp_layer.post(*self._finish_mega_mhc_mlp(positions, *attention)), None
            return super()._forward_ihc(positions, hidden_states)

        num_tokens = positions.shape[-1]
        hidden_states = self.hc_attn_layer.prepare_input(hidden_states)
        hidden_states, post_gates, residual = self.hc_attn_layer.pre(hidden_states)
        hidden_states = self.input_layernorm(hidden_states)
        if self.input_is_sharded:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
        else:
            residual = sp_shard(residual)
            post_gates = sp_shard(post_gates)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.hc_attn_layer.post(hidden_states, residual, post_gates)

        hidden_states = self.hc_mlp_layer.prepare_input(hidden_states)
        hidden_states, post_gates, residual = self.hc_mlp_layer.pre(hidden_states)
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = self.hc_mlp_layer.post(hidden_states, residual, post_gates)
        if not self.keep_output_sharded:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
        return hidden_states, None


class AscendHYV4FlashModel(HYV4FlashModel):
    config: Any
    engram_hash: Any
    _engram_prefetch_stream: Any
    _static_eplb = False
    decoder_layer_cls = AscendHYV4FlashDecoderLayer
    engram_cls = FlashEngram
    engram_hash_cls = FlashNgramHashState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        pipeline_parallel = vllm_config.parallel_config.pipeline_parallel_size > 1
        HYV4Model.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self._static_eplb = vllm_config.parallel_config.enable_eplb and get_ascend_config().eplb_config.mode == "static"
        self._init_mega_mhc_identity(vllm_config.scheduler_config.max_num_batched_tokens)
        if self.enable_ihc and get_pp_group().is_last_rank:
            self.hc_head = FlashHCHeadLayer(
                self.config,
                self.config.hidden_size,
                self.config.hc_mult,
                self.config.hc_eps,
                prefix=f"{prefix}.hc_head",
            )
        self.pipeline_parallel = pipeline_parallel
        self.engram_hash_indices = {
            layer_id - 1: index
            for index, layer_id in enumerate(self.config.engram_layer_ids or ())
            if self.start_layer <= layer_id - 1 < self.end_layer
        }
        self._init_stage_engram(vllm_config, prefix)
        self._bind_layer_metadata()
        self.uses_dfly = vllm_config.speculative_config is not None
        self._engram_prefetch_stream = None
        if self.engram_hash is not None:
            self.engram_hash.use_fused_prefill = is_950() and uses_prefill_ops(vllm_config)

    def _init_mega_mhc_identity(self, max_num_batched_tokens: int) -> None:
        layers = [layer for layer in self.layers if getattr(layer, "_use_mega_mhc", False)]
        if not layers:
            return
        identity = _mega_mhc_identity_buffer(max(1, max_num_batched_tokens), self.device)
        for layer in layers:
            layer._mega_mhc_identity = identity

    def _bind_layer_metadata(self):
        last_layer_name = None
        for layer in self.layers:
            attention = getattr(layer, "self_attn", None)
            if attention is None:
                continue
            layer_name = attention.layer_name
            last_layer_name = layer_name
            for hc in (layer.hc_attn_layer, layer.hc_mlp_layer):
                hc.metadata_layer_name = layer_name
                if hc.enable_ihc:
                    hc.hc_pre.metadata_layer_name = layer_name
            if isinstance(layer.mlp, AscendFlashMoE):
                layer.mlp.metadata_layer_name = layer_name
                layer.mlp.gate.metadata_layer_name = layer_name
            engram = getattr(layer, "engram_layer", None)
            if engram is not None:
                engram.metadata_layer_name = layer_name
        head = getattr(self, "hc_head", None)
        if isinstance(head, FlashHCHeadLayer):
            head.metadata_layer_name = last_layer_name

    def _init_stage_engram(self, vllm_config, prefix):
        config = self.config
        local_ids = [layer_index + 1 for layer_index in self.engram_hash_indices]
        self.local_engram_layer_ids = local_ids
        self.loaded_parts = {}
        self.engram_hash = None
        if local_ids:
            # Hash seeds and offsets use the global order of Engram layers.
            self.engram_hash = self.engram_hash_cls(config, dummy=vllm_config.load_config.load_format == "dummy")
            for layer_id in local_ids:
                self.layers[layer_id - 1].engram_layer = self.engram_cls(
                    vllm_config, self.engram_hash.layout, layer_id, f"{prefix}.layers.{layer_id - 1}.engram_layer"
                )
        self.token_lookback_depth = config.engram_max_ngram_size - 1 if local_ids else 0
        # The inherited checkpoint verifier checks every declared Engram layer.
        # Give it the stage's list without changing the shared model config.
        self.config = copy(config)
        self.config.engram_layer_ids = local_ids

    def _record_part(self, name: str, part: Any) -> None:
        # The checkpoint names logical experts, but the upstream shard audit
        # expects global physical IDs from the rank's linear expert map.
        if self._static_eplb and isinstance(part, tuple):
            module_name, _, leaf = name.rpartition(".")
            if leaf.startswith(("w13_", "w2_")):
                module = self.get_submodule(module_name)
                logical_id, shard = part
                slots = cast(dict[int, int], module._static_logical_to_local_slot)
                offset = cast(int, module.ep_rank) * self.num_local_physical_experts
                part = (offset + slots[logical_id], shard)
        super()._record_part(name, part)

    def load_weights(self, weights):
        if self.pipeline_parallel:
            weights = ((name, value) for name, value in weights if not is_pp_missing_parameter(name, self))
        return super().load_weights(weights)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        prepared_engram=None,
        *,
        defer_hc_head=False,
    ):
        if (
            prepared_engram is None
            and self.engram_hash is not None
            and self.engram_hash.use_fused_prefill
            and input_ids is not None
            and lookback_token_ids is not None
            and input_ids.device.type == "npu"
        ):
            metadata = get_forward_context().attn_metadata
            layer_name = self.layers[self.start_layer].self_attn.layer_name
            batch = metadata.get(layer_name) if isinstance(metadata, dict) else None
            if is_prefill_batch(batch):
                embeddings = {
                    index: self.layers[layer].engram_layer.multi_head_embedding
                    for layer, index in self.engram_hash_indices.items()
                }
                if all(embedding.map_host_weight for embedding in embeddings.values()):
                    prepared_engram = self._prefetch_engram(
                        input_ids, lookback_token_ids, layer_name, batch, embeddings
                    )
        if self.config.engram_layer_ids or self.pipeline_parallel:
            return self._forward_stage_with_engram(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
                prepared_engram,
                defer_hc_head,
            )
        return HYV4Model.forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

    def finish_hidden_states(self, hidden):
        return self.norm(self.hc_head(hidden))

    def _forward_stage_with_engram(
        self,
        input_ids,
        positions,
        intermediate_tensors,
        inputs_embeds,
        lookback_token_ids,
        prepared_engram,
        defer_hc_head,
    ):
        if self.engram_hash is not None and input_ids is None and prepared_engram is None:
            raise ValueError("Flash Engram requires original input token IDs")
        pp = get_pp_group()
        if pp.is_first_rank:
            hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden = intermediate_tensors["hidden_states"]
            copy_pp_buffers(intermediate_tensors, self.pp_buffers)

        hashes = rows = None
        if prepared_engram is not None:
            hashes, rows = prepared_engram
        elif self.engram_hash is not None:
            layer_name = self.layers[self.start_layer].self_attn.layer_name
            hashes = self._prepare_engram_hashes(input_ids, lookback_token_ids, layer_name)
        cross_layer_mega_mhc = (
            not self.pipeline_parallel
            and hidden.shape[0] >= 1
            and (
                self.layers[self.start_layer]._has_mega_mhc_batch()
                or (hidden.shape[0] >= 2048 and self.layers[self.start_layer]._has_mega_mhc_prefill())
            )
        )
        pending = None
        for layer_index in range(self.start_layer, self.end_layer):
            layer = self.layers[layer_index]
            if layer_index in self.engram_hash_indices:
                index = self.engram_hash_indices[layer_index]
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                if rows is None:
                    hidden = layer.engram_layer(hidden, cast(torch.Tensor, hashes)[index])
                else:
                    hidden = layer.engram_layer(hidden, cast(torch.Tensor, hashes)[index], embedding_rows=rows[index])
            if pending is not None:
                attention = layer._mega_mhc_boundary(
                    *pending,
                    layer._mega_mhc_attention_params,
                    layer.hc_attn_layer.hc_pre,
                    layer.input_layernorm,
                )
                logger.info_once("HYV4 Flash uses cross-layer CANN MegaMHC boundaries.")
            elif cross_layer_mega_mhc and layer._can_use_mega_mhc(hidden):
                attention = layer._prepare_mega_mhc_attention(hidden)
            else:
                hidden, _ = layer(positions, hidden, None)
                continue

            pending = layer._finish_mega_mhc_mlp(positions, *attention)
            next_index = layer_index + 1
            if next_index < self.end_layer and next_index not in self.engram_hash_indices:
                next_layer = self.layers[next_index]
                if next_layer._mega_mhc_attention_params is not None and next_layer._can_use_mega_mhc(pending[1]):
                    continue
            hidden = layer.hc_mlp_layer.post(*pending)
            pending = None
        if pp.is_last_rank:
            return hidden if defer_hc_head else self.finish_hidden_states(hidden)
        buffers = {name: tensor[: hidden.shape[0]] for name, tensor in self.pp_buffers.items()}
        return IntermediateTensors({"hidden_states": hidden.flatten(1), **buffers})

    def _prepare_engram_hashes(self, input_ids, lookback, layer_name):
        hashes = input_ids.new_empty(
            (len(self.engram_hash.layout.layer_ids), input_ids.numel(), self.engram_hash.offsets.shape[1]),
            dtype=torch.int32,
        )
        self.engram_hash.prepare_hashes_with_output(input_ids, lookback, layer_name, hashes)
        return hashes

    def _prefetch_engram(self, input_ids, lookback, layer_name, batch, embeddings):
        if self._engram_prefetch_stream is None:
            self._engram_prefetch_stream = torch.npu.Stream(device=input_ids.device)
        stream = self._engram_prefetch_stream
        compute_stream = torch.npu.current_stream(device=input_ids.device)
        stream.wait_stream(compute_stream)
        with torch.npu.stream(stream):
            hashes = self._prepare_engram_hashes(input_ids, lookback, layer_name)
            for tensor in (input_ids, lookback, batch.query_start_loc_device):
                if tensor is not None and tensor.device == input_ids.device:
                    tensor.record_stream(stream)
            outputs = {}
            for index, embedding in embeddings.items():
                rows = embedding.prefetch_rows(cast(torch.Tensor, hashes)[index])
                ready = torch.npu.Event()
                ready.record(stream)
                outputs[index] = (rows, ready)
        hashes.record_stream(compute_stream)
        return hashes, PrefetchedEngramRows(outputs)

    def embed_input_ids(self, input_ids):
        # Async speculative batches can contain -1 at discarded query slots.
        return super().embed_input_ids(input_ids.clamp_min(0) if self.uses_dfly else input_ids)


class AscendHYV4FlashForCausalLM(TargetForCausalLM):
    supports_pp = True
    model_cls: Any = AscendHYV4FlashModel
    # The vLLM base class creates the processor; name its type so the adapter below can wrap it.
    logits_processor: LogitsProcessor
    # Ascend retains separate Q/KV projections; NVIDIA's stacked mapping
    # targets a fused module that does not exist in this implementation.
    hf_to_vllm_mapper = TargetForCausalLM.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_prefix={"language_model.model.model.": "model.", "language_model.model.lm_head.": "lm_head."},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        validate_runtime(vllm_config)
        HYV4ForCausalLM.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self.token_lookback_depth = self.model.token_lookback_depth
        self.init_weight_loading(vllm_config)
        if vllm_config.parallel_config.enable_eplb:
            # Ascend bypasses the CUDA-only Flash constructor. Expose its MoE
            # metadata on the language model for the upstream EPLB interface.
            self.expert_weights: MutableSequence[Sequence[torch.Tensor]] = []
            self.moe_layers: Sequence[MoERunner] = cast("Sequence[MoERunner]", self.model.moe_layers)
            self.num_moe_layers = self.model.num_moe_layers
            self.num_expert_groups = self.model.num_expert_groups
            self.num_logical_experts = self.model.num_logical_experts
            self.num_routed_experts = self.model.num_routed_experts
            self.num_shared_experts = self.config.n_shared_experts
            self.num_physical_experts = self.model.num_physical_experts
            self.num_local_physical_experts = self.model.num_local_physical_experts
            self.num_redundant_experts = self.model.num_redundant_experts
        # With automatic KV sizing, avoid a temporary FP32 vocabulary copy
        # on the sampling stage, including when running without a drafter.
        pipeline = vllm_config.parallel_config.pipeline_parallel_size > 1
        standalone_pp = pipeline and vllm_config.kv_transfer_config is None
        if (
            is_950()
            and (standalone_pp or is_decode_consumer(vllm_config))
            and (not pipeline or get_pp_group().is_last_rank)
        ):
            self.logits_processor = FlashLogitsProcessor(self.logits_processor)
            # DFly shares this head, but owns a public logits processor. Its
            # projection hook must use the same BF16-input/FP32-output path.
            if getattr(self.lm_head, "projection_hook", None) is None:
                self.lm_head.projection_hook = project_fp32_head

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        prepared_engram=None,
        *,
        defer_hc_head=False,
    ):
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            prepared_engram,
            defer_hc_head=defer_hc_head,
        )

    @contextmanager
    def weight_loading_session(self):
        with super().weight_loading_session():
            yield
        if self._weight_loading_depth:
            return
        for module in self.model.modules():
            if isinstance(module, AscendHYV4FlashDecoderLayer):
                module.pack_mega_mhc_weights()
            elif isinstance(module, FlashHCHeadLayer):
                module.pack_native_head_weights()

    @staticmethod
    def get_model_state_cls():
        from .model_state import FlashModelState

        return FlashModelState

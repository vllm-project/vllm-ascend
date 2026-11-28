# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Role] DeepSeek V4.1 text model and source-shared hybrid-cache graph.
[Invariants] Projection weights follow their linear method's layout policy.
[Timeouts & Locks] Model runner owns execution synchronization.
[Side-Effect Policy] Parameters are prepared at load time.
"""

from __future__ import annotations

import typing
from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any, NamedTuple

import regex as re
import torch
import vllm.envs as envs
from torch import nn
from transformers import PretrainedConfig
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_engram_dp_size,
    get_ep_group,
    get_pp_group,
    get_engram_dp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.model_loader.weight_utils import default_weight_loader, maybe_remap_kv_scale_name
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    WeightsMapper,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)

# Upstream #56741 normalized the V4.1 model package name.
from vllm.models.deepseek_v41.common.engram import EngramLayout
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_ascend.ascend_config import (
    EngramOffloadConfig,
    SharedEngramConfig,
    get_ascend_config,
    is_deepgemm_mega_moe_requested,
)
from vllm_ascend.ascend_forward_context import MoECommType, select_moe_comm_method
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl, OProjBufferPool
from vllm_ascend.attention.dsa_v41 import (
    DeepseekV41CacheLayer,
    scatter_cache_sk,
)
from vllm_ascend.core.kv_cache_interface import resolve_bounded_replay
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.models.deepseek_v41.mega_mhc import mega_mhc, mega_mhc_qkv
from vllm_ascend.models.deepseek_v41.mega_mhc_moe import mega_mhc_moe
from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention, DSAModules
from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
    DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
    deepseek_v4_image_token_mask,
)
from vllm_ascend.ops.mmrs import SequenceParallelMMReduceScatterOp
from vllm_ascend.ops.rope_dsv4 import ComplexExpRotaryEmbedding
from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
from vllm_ascend.ops.triton.mul_add import muls_add_triton
from vllm_ascend.third_party.deepgemm import supports_deepgemm_mega_mhc
from vllm_ascend.utils import (
    get_rotation_path,
    normalize_deepseek_v41_config,
    oproj_tp_enable,
    speculator_uses_target_hidden_states,
)
from vllm_ascend.worker.v2.pp_transport import (
    PPDependencyTransport,
    PPTransportDataType,
    PPTransportTensorSpec,
    add_pp_transport_tensors,
    get_pp_transport_tensors,
    pp_cache_write_metadata,
)
from vllm_ascend.worker.v2.pp_transport import (
    make_empty_intermediate_tensors as make_pp_empty_intermediate_tensors,
)

from .cache_config import (
    make_folded_index_cache_spec,
    make_index_cache_spec,
    make_mla_cache_spec,
    make_swa_cache_spec,
    uses_a5_packed_cache,
)
from .compressor import DeepseekV41Compressor
from .decoder_replay_layers import make_decoder_replay
from .engram import (
    create_engram_hash_state,
    engram_cpu_offload,
    engram_dead_mask,
    engram_enabled,
)
from .engram.common import load_engram_rotation_block
from .engram.edp_buffer import EngramEpdBuffer, allocate_mxfp8_lookup, should_use_deep_ep_host_offload
from .engram.embedding import (
    AscendParallelEngramEmbedding,
    EngramSharedLoadError,
    engram_storage_dtype,
    preflight_engram_checkpoint,
)
from .engram.hash_state import AscendNgramHashState
from .engram.layer import AscendEngram
from .engram.local_shared_vmm import (
    EngramSharedInitError,
    EngramSharedReleaseError,
    LocalSharedVmmBuffer,
    retain_failed_initialization,
)
from .engram.offload import EngramOffloadPool
from .engram.parallel import gather_engram_hashes, resolve_dp_shared_memory
from .engram.shared_pool import checkpoint_identity, rollback_shared_engram
from .engram_lifecycle import close_engram_on_init_failure
from .indexer import DeepseekV41Indexer

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.dsv41_flashmla_prefill import PrefillPlan

    from .engram.shared_rdma import RemoteReader, ShardedRemoteReader


def _retain_local_engram_tables(model):
    """Keep earlier buffers reachable without starting a collective."""
    for module in reversed(list(model.modules())):
        if isinstance(module, AscendParallelEngramEmbedding) and module.local_vmm:
            for name in ("_scales_uva", "_codes_uva"):
                buffer = getattr(module, name, None)
                if isinstance(buffer, LocalSharedVmmBuffer):
                    retain_failed_initialization(buffer)


def _rollback_local_engram_tables(model, error):
    """Close local VMM tables after their sharing group agrees on a failure."""
    errors = []
    for module in reversed(list(model.modules())):
        if isinstance(module, AscendParallelEngramEmbedding) and module.local_vmm:
            try:
                module.close_host_offload()
            except EngramSharedReleaseError as cleanup_error:
                errors.append(str(cleanup_error))
            except Exception as cleanup_error:
                # Rank synchronization is unknown; another collective may hang.
                _retain_local_engram_tables(model)
                message = f"{error}; Engram VMM cleanup failed: {cleanup_error}"
                raise RuntimeError(message) from cleanup_error
    if errors:
        _retain_local_engram_tables(model)
        raise RuntimeError(f"{error}; Engram VMM cleanup failed: {'; '.join(errors)}")


def _engram_enabled_for_runtime(config, vllm_config) -> bool:
    """Use the current vLLM Engram opt-in for both runtime paths."""
    return engram_enabled(config) and vllm_config.engram_config is not None


class DeepseekV41MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        swiglu_limit: float | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel=False,
        prefix: str = "",
    ) -> None:
        super().__init__()

        # If is_sequence_parallel, the input and output tensors are sharded
        # across the ranks within the tp_group. In this case the weights are
        # replicated and no collective ops are needed.
        # Otherwise we use standard TP with an allreduce at the end.
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        if swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit)
        else:
            self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class DeepseekV41MoE(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_draft_layer: bool = False,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        layer_idx = int(prefix.split(sep=".")[-2])
        self.layer_idx = layer_idx
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.5)
        self.swiglu_limit = getattr(config, "swiglu_limit", None)

        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        self.gate = GateLinear(
            input_size=config.hidden_size,
            output_size=self.n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            force_fp32_compute=torch.get_default_dtype() != torch.bfloat16,
            prefix=f"{prefix}.gate",
            return_bias=False,
        )

        # Keep the configured placement for static snapshots and other MoE backends.
        ascend_config = get_ascend_config()
        self.enable_eplb = parallel_config.enable_eplb
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        if is_draft_layer and is_deepgemm_mega_moe_requested() and ascend_config.eplb_config.mode == "dynamic":
            # The DeepGEMM draft keeps its checkpoint placement during target migration.
            self.enable_eplb = False
            self.n_redundant_experts = 0
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts

        self.is_fusion_moe_shared_experts_enabled = getattr(ascend_config, "mix_placement", False)
        if config.n_shared_experts is None or self.is_fusion_moe_shared_experts_enabled:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            self.shared_experts = DeepseekV41MLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                swiglu_limit=self.swiglu_limit,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        self.hash = layer_idx < config.num_hash_layers and not is_draft_layer
        self.gate.bias_vl = None
        if getattr(config, "vision_n_layers", 0) > 0:
            self.gate.bias_vl = nn.Parameter(
                torch.empty(
                    config.n_routed_experts,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
        if self.hash:
            # MC2 dispatch/combine fails in dummy mode if a token repeats an
            # expert id; assign distinct in-range experts per row.
            token_ids = torch.arange(config.vocab_size, dtype=torch.int32).unsqueeze(1)
            expert_offsets = torch.arange(config.num_experts_per_tok, dtype=torch.int32).unsqueeze(0)
            token_to_expert = (token_ids + expert_offsets) % config.n_routed_experts
            self.gate.tid2eid = nn.Parameter(
                token_to_expert,
                requires_grad=False,
            )
            self.gate.e_score_correction_bias = None
        else:
            self.gate.tid2eid = None
            self.gate.e_score_correction_bias = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "scoring_func", "softmax"),
            # Keep scaling outside the router path so the order matches
            # DeepSeek V4: normalize top-k weights, then scale routed output.
            # AITER applies routed_scaling_factor internally.
            routed_scaling_factor=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            bias_vl=self.gate.bias_vl,
            image_sentinel_lo=getattr(config, "image_sentinel_base_id", DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID),
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            n_shared_experts=config.n_shared_experts if self.is_fusion_moe_shared_experts_enabled else 0,
            hash_indices_table=self.gate.tid2eid,
        )

    def forward_after_mega_mhc(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        pre: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        projection: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        gamma: torch.Tensor,
        norm_eps: float,
        hc_eps: float,
        iterations: int,
        *,
        input_ids: torch.Tensor | None,
        image_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Use the model's mHC producer and consume its MXFP8 in one graph op."""
        if self.tp_size != 1 or self.is_sequence_parallel:
            return None
        config = get_ascend_config()
        if not is_deepgemm_mega_moe_requested() or config.ascend_compilation_config.enable_super_kernel:
            return None
        runner = self.experts
        routed = getattr(runner, "routed_experts", None)
        if (
            routed is None
            or getattr(routed, "_deepgemm_mega_moe", None) is None
            or not runner.is_internal_router
            or routed.enable_npugraph_ex_static_kernel
        ):
            return None
        return mega_mhc_moe(
            x,
            residual,
            pre,
            post,
            comb,
            projection,
            scale,
            base,
            gamma,
            norm_eps,
            hc_eps,
            iterations,
            runner.layer_name,
            input_ids,
            image_token_mask,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # Chunk the hidden states so they aren't replicated across TP ranks.
        # This avoids duplicate computation in self.experts.
        # TODO: We can replace the all_reduce at the end of attn with a
        # reduce_scatter instead of chunking here.
        if self.is_sequence_parallel and not already_sequence_parallel:
            hidden_states = sp_shard(hidden_states)

        # An internal router applies the gate inside the MoE runner.
        router_logits = hidden_states if self.experts.is_internal_router else self.gate(hidden_states)
        fused_moe_out = self.experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            input_ids=input_ids,
        )

        fused_moe_out_is_tuple = isinstance(fused_moe_out, tuple)
        if fused_moe_out_is_tuple:
            shared_output, final_hidden_states = fused_moe_out
            if self.shared_experts is None:
                assert shared_output is None

            if hidden_states.dtype != torch.float16:
                if self.shared_experts is not None:
                    final_hidden_states = muls_add_triton(
                        final_hidden_states, shared_output, self.routed_scaling_factor
                    )
                else:
                    final_hidden_states *= self.routed_scaling_factor
            elif self.shared_experts is not None:
                final_hidden_states = muls_add_triton(
                    shared_output, final_hidden_states, 1.0 / self.routed_scaling_factor
                )
        else:
            final_hidden_states = fused_moe_out

        if self.is_sequence_parallel and not already_sequence_parallel:
            final_hidden_states = sp_all_gather(final_hidden_states)
            final_hidden_states = final_hidden_states[:num_tokens]
        elif self.tp_size > 1 and fused_moe_out_is_tuple:
            # Legacy tuple outputs are reduced here. Tensor outputs from the
            # upstream MoERunner have already gone through its final reduction.
            final_hidden_states = self.experts.maybe_all_reduce_tensor_model_parallel(final_hidden_states)

        return final_hidden_states.view(num_tokens, hidden_dim)


def get_spec_layer_idx_from_weight_name(config: PretrainedConfig, weight_name: str) -> int | None:
    if weight_name.startswith("mtp."):
        return 0
    return None


class DeepseekV41MixtureOfExperts(MixtureOfExperts):
    moe_mlp_layers: list[DeepseekV41MoE]
    """
    List of MoE MLP layers in the model.
    """

    def extract_moe_parameters(self, example_moe: DeepseekV41MoE | None):
        if example_moe is None:
            self.num_moe_layers = 0
            self.num_expert_groups = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
        else:
            self.num_logical_experts = example_moe.n_logical_experts
            self.num_physical_experts = example_moe.n_physical_experts
            self.num_local_physical_experts = example_moe.n_local_physical_experts
            self.num_routed_experts = example_moe.n_routed_experts
            self.num_shared_experts = example_moe.n_shared_experts
            self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


def init_attention_projections(self, config, quant_config, prefix, reduce_results):
    tp_size = get_tensor_model_parallel_world_size()
    self.dim = config.hidden_size
    self.n_heads = config.num_attention_heads
    self.n_local_heads = config.num_attention_heads // tp_size
    self.q_lora_rank = config.q_lora_rank
    self.o_lora_rank = config.o_lora_rank
    self.head_dim = config.head_dim
    self.rope_head_dim = config.qk_rope_head_dim
    self.nope_head_dim = config.head_dim - config.qk_rope_head_dim
    self.n_groups = config.o_groups
    self.n_local_groups = self.n_groups // tp_size
    self.window_size = config.sliding_window
    self.eps = config.rms_norm_eps
    self.norm_eps = config.rms_norm_eps
    self.scale = self.head_dim**-0.5

    self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32))
    self.wq_a = ReplicatedLinear(
        self.dim,
        self.q_lora_rank,
        bias=False,
        quant_config=quant_config,
        prefix=f"{prefix}.wq_a",
        return_bias=False,
    )
    self.q_norm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
    self.q_norm_without_weight = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)
    self.wq_b = ColumnParallelLinear(
        self.q_lora_rank,
        self.n_heads * self.head_dim,
        bias=False,
        quant_config=quant_config,
        prefix=f"{prefix}.wq_b",
        return_bias=False,
    )

    self.wkv = ReplicatedLinear(
        self.dim,
        self.head_dim,
        bias=False,
        quant_config=quant_config,
        prefix=f"{prefix}.wkv",
        return_bias=False,
    )
    self.kv_norm = RMSNorm(self.head_dim, self.norm_eps)
    self.wo_a = ColumnParallelLinear(
        self.n_heads * self.head_dim // self.n_groups,
        self.n_groups * config.o_lora_rank,
        bias=False,
        quant_config=quant_config,
        prefix=f"{prefix}.wo_a",
        return_bias=False,
    )
    self.wo_b = RowParallelLinear(
        self.n_groups * config.o_lora_rank,
        self.dim,
        bias=False,
        reduce_results=reduce_results,
        quant_config=quant_config,
        prefix=f"{prefix}.wo_b",
        return_bias=False,
    )


@dataclass(frozen=True)
class DeepseekV41LayerRole:
    """The attention and future Engram responsibilities of one backbone layer."""

    layer_idx: int
    compress_ratio: int
    kv_source_layer: int | None
    index_source_layer: int | None
    is_kv_source: bool
    is_index_source: bool
    is_candidate_source: bool
    uses_candidate_filter: bool
    engram_slot: int | None

    @property
    def has_long_context(self) -> bool:
        return self.compress_ratio > 0


@dataclass(frozen=True)
class V41PPBoundaryPlan:
    boundary: int
    cache_sources: tuple[int, ...] = ()
    topk: bool = False
    candidates: bool = False


@dataclass(frozen=True)
class DeepseekV41Topology:
    """Validated, immutable model-wide source/consumer topology."""

    layers: tuple[DeepseekV41LayerRole, ...]
    kv_source_layer_ids: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    index_topk: int

    def layer(self, layer_idx: int) -> DeepseekV41LayerRole:
        return self.layers[layer_idx]

    def kv_consumers(self, source_layer: int) -> tuple[int, ...]:
        return tuple(role.layer_idx for role in self.layers if role.kv_source_layer == source_layer)

    def index_consumers(self, source_layer: int) -> tuple[int, ...]:
        return tuple(role.layer_idx for role in self.layers if role.index_source_layer == source_layer)

    def pp_boundaries(self, partitions: tuple[tuple[int, int], ...]) -> tuple[V41PPBoundaryPlan, ...]:
        """Forward live dependencies even through stages with no local consumer."""
        if (
            not partitions
            or partitions[0][0] != 0
            or partitions[-1][1] != len(self.layers)
            or any(start >= end for start, end in partitions)
            or any(left[1] != right[0] for left, right in zip(partitions, partitions[1:]))
        ):
            raise ValueError("DeepSeek V4.1 pipeline stages must form a contiguous, nonempty partition of the decoder.")
        plans = []
        for boundary, _ in partitions[1:]:
            downstream = self.layers[boundary:]
            plans.append(
                V41PPBoundaryPlan(
                    boundary=boundary,
                    cache_sources=tuple(
                        sorted(
                            {
                                role.kv_source_layer
                                for role in downstream
                                if role.kv_source_layer is not None and role.kv_source_layer < boundary
                            }
                        )
                    ),
                    topk=any(
                        role.index_source_layer is not None and role.index_source_layer < boundary
                        for role in downstream
                    ),
                    # Index producers read candidates; their consumers need
                    # the resulting Top-K selection and its valid lengths.
                    candidates=self.candidate_source_layer_id < boundary
                    and any(role.is_index_source and role.uses_candidate_filter for role in downstream),
                )
            )
        return tuple(plans)


class DeepseekV41SharedAttentionState:
    """Per-forward handoff between index sources and their consumer layers."""

    def __init__(self, topk_indices, candidates, candidate_lengths=None, topk_lengths=None):
        self.flashmla_c1_plan = None
        self.topk_indices = topk_indices
        self.candidates = candidates
        self.candidate_lengths = candidate_lengths
        self.topk_lengths = topk_lengths
        self.flashmla_prefill_epoch = object()
        self.flashmla_prefill_last_group: tuple | None = None
        self.flashmla_prefill_plans: dict[tuple, PrefillPlan] = {}
        self.flashmla_prefill_positions: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self.flashmla_decode_long_slots: dict[tuple, torch.Tensor] = {}

    def begin_flashmla_forward(self) -> None:
        # Keep retained scratch scoped to one forward without tracing object().
        self.flashmla_prefill_epoch = object()

    def reset(self):
        self.flashmla_prefill_last_group = None
        self.flashmla_prefill_plans.clear()
        self.flashmla_prefill_positions.clear()
        self.flashmla_decode_long_slots.clear()
        # Source layers overwrite the active rows before any consumer reads
        # them. Keeping the storage intact avoids replay depending on Python
        # state mutation and preserves a fixed address for ACL Graph.
        return None


def _latest_source(layer_idx: int, sources: tuple[int, ...]) -> int | None:
    return max((source for source in sources if 0 <= source <= layer_idx), default=None)


def build_layer_plan(config: Any) -> DeepseekV41Topology:
    """Build and validate the V4.1 layer-sharing graph from a text config.

    ``config`` is the parsed text-model config. Extra compression ratios for
    speculative layers are allowed,
    but only the first ``num_hidden_layers`` entries describe the backbone.
    """

    num_layers = int(config.num_hidden_layers)
    ratios = tuple(config.compress_ratios)
    kv_sources = tuple(config.kv_source_layer_ids)
    index_sources = tuple(config.index_source_layer_ids)
    engram_layers = tuple(config.engram_layer_ids)
    candidate_source = int(config.candidate_source_layer_id)
    candidate_topk_blocks = int(config.candidate_topk_blocks)
    candidate_block_size = int(config.candidate_block_size)
    index_topk = int(config.index_topk)

    ratios = ratios[:num_layers]
    if len(ratios) != num_layers:
        raise ValueError("DeepSeek V4.1 compression ratios must cover every decoder layer.")

    engram_slots = {layer_idx: slot for slot, layer_idx in enumerate(engram_layers)}
    roles: list[DeepseekV41LayerRole] = []
    for layer_idx, ratio in enumerate(ratios):
        kv_source = _latest_source(layer_idx, kv_sources) if ratio else None
        index_source = _latest_source(layer_idx, index_sources) if ratio else None
        if ratio and (kv_source is None or index_source is None or ratios[kv_source] != ratio):
            raise ValueError(f"DeepSeek V4.1 layer {layer_idx} has an invalid KV/index source or compression ratio.")

        roles.append(
            DeepseekV41LayerRole(
                layer_idx=layer_idx,
                compress_ratio=ratio,
                kv_source_layer=kv_source,
                index_source_layer=index_source,
                is_kv_source=layer_idx in kv_sources,
                is_index_source=layer_idx in index_sources,
                is_candidate_source=layer_idx == candidate_source,
                # Consumer layers inherit the selection policy of their index
                # source.  For example, layer 26 reuses layer 24 TopK, and that
                # TopK was computed inside layer 20's candidate blocks.
                uses_candidate_filter=index_source is not None and index_source > candidate_source,
                engram_slot=engram_slots.get(layer_idx),
            )
        )

    return DeepseekV41Topology(
        layers=tuple(roles),
        kv_source_layer_ids=kv_sources,
        index_source_layer_ids=index_sources,
        candidate_source_layer_id=candidate_source,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        index_topk=index_topk,
    )


CANDIDATES = "pp_transport_v41_candidates"
CANDIDATE_LENGTHS = "pp_transport_v41_candidate_lengths"
TOPK = "pp_transport_v41_topk"
TOPK_LENGTHS = "pp_transport_v41_topk_lengths"
_MMRS_MIN_TOKENS = 256
_MMRS_MAX_TOKENS = 16384


class V41PPCacheHandler(PPDependencyTransport):
    """Register cache-only mirrors and copy the updated rows of each source.

    Identical logical names/specs share scheduler block IDs across workers;
    physical pages stay stage-local. C2 rows use the native compressed slot
    mapping, so unfinished pairs and graph padding never overwrite history.
    Compressor rings, SWA and Engram state stay with their owning layers.
    """

    def __init__(self, vllm_config, config, prefix, incoming, outgoing, shared):
        super().__init__()
        self.name = prefix + ".pp_dependencies"
        self.scatter_cache_rows = scatter_cache_sk
        self.incoming = incoming
        self.outgoing = outgoing
        self.prefix = prefix
        pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        # Keep the leading local-token extent required by PP tensor slicing.
        row_shape = (pcp_size,) if pcp_size > 1 else ()
        self.remote_caches = nn.ModuleDict()
        cache_specs = {}
        for source in sorted(set(incoming.cache_sources + outgoing.cache_sources)):
            ratio = config.compress_ratios[source]
            block_size = vllm_config.cache_config.block_size
            long_spec = make_mla_cache_spec(block_size=block_size, head_size=config.head_dim, compress_ratio=ratio)
            index_spec = make_index_cache_spec(
                block_size=block_size, head_size=config.index_head_dim, compress_ratio=ratio
            )
            long_prefix, index_prefix = self.cache_prefixes(source)
            root = f"pp_transport_v41_cache_{source}"
            cache_specs[source] = (
                PPTransportTensorSpec(
                    root + "_long", (*row_shape, long_spec.head_size), long_spec.dtype, (long_prefix, None)
                ),
                PPTransportTensorSpec(
                    root + "_index", (*row_shape, index_spec.head_size), index_spec.dtype, (index_prefix, 0)
                ),
                PPTransportTensorSpec(
                    root + "_scale", (*row_shape, index_spec.scale_dim), index_spec.scale_dtype, (index_prefix, 1)
                ),
            )
            if source in incoming.cache_sources:
                self.remote_caches[f"{source}_long"] = DeepseekV41CacheLayer(vllm_config, long_prefix, long_spec)
                self.remote_caches[f"{source}_index"] = DeepseekV41CacheLayer(vllm_config, index_prefix, index_spec)
                if uses_a5_packed_cache() and source == config.candidate_source_layer_id:
                    self.remote_caches[f"{source}_folded"] = DeepseekV41CacheLayer(
                        vllm_config, index_prefix + "_folded", make_folded_index_cache_spec(block_size=block_size)
                    )
        self.incoming_caches = tuple(spec for source in incoming.cache_sources for spec in cache_specs[source])
        self.outgoing_caches = tuple(spec for source in outgoing.cache_sources for spec in cache_specs[source])

        def states(plan):
            result = {}
            if plan.topk:
                result.update({TOPK: shared.topk_indices, TOPK_LENGTHS: shared.topk_lengths})
            if plan.candidates:
                result.update({CANDIDATES: shared.candidates, CANDIDATE_LENGTHS: shared.candidate_lengths})
            return result

        self.incoming_states, self.outgoing_states = states(incoming), states(outgoing)
        self.incoming_specs, self.outgoing_specs = (
            caches + tuple(PPTransportTensorSpec(name, tuple(t.shape[1:]), t.dtype) for name, t in buffers.items())
            for caches, buffers in (
                (self.incoming_caches, self.incoming_states),
                (self.outgoing_caches, self.outgoing_states),
            )
        )
        vllm_config.compilation_config.static_forward_context[self.name] = self

    def cache_prefixes(self, source):
        root = f"{self.prefix}.layers.{source}.self_attn"
        return root + ".long_kv_cache", root + ".indexer.k_cache"

    def copy_cache_rows(self, context, rows, *, receive):
        super().copy_cache_rows(context, rows, receive=receive)
        if not receive:
            return
        layers, metadata = context.no_compile_layers, context.attn_metadata
        for source in self.incoming.cache_sources:
            _, index_prefix = self.cache_prefixes(source)
            index_cache, scale_cache = layers[index_prefix].kv_cache
            folded_prefix = index_prefix + "_folded"
            if folded_prefix in layers:
                fold_indexer_cache_rows(
                    (index_cache, scale_cache),
                    layers[folded_prefix].kv_cache,
                    pp_cache_write_metadata(metadata[index_prefix]).slot_mapping,
                )


def make_pp_cache_transport(vllm_config, config, prefix, start_layer, end_layer, shared, topology: DeepseekV41Topology):
    pp_size = vllm_config.parallel_config.pipeline_parallel_size
    if pp_size <= 1:
        return None
    partitions = tuple(get_pp_indices(config.num_hidden_layers, rank, pp_size) for rank in range(pp_size))
    plans = topology.pp_boundaries(partitions)
    rank = partitions.index((start_layer, end_layer))
    incoming = plans[rank - 1] if rank else V41PPBoundaryPlan(start_layer)
    outgoing = plans[rank] if rank < len(plans) else V41PPBoundaryPlan(end_layer)
    return V41PPCacheHandler(vllm_config, config, prefix, incoming, outgoing, shared)


class AscendDeepseekV41SWACache(DeepseekV41CacheLayer):
    """Ascend SWA cache registered with the V4.1 allocator."""

    def __init__(self, head_dim, window_size, dtype, prefix, cache_config, bounded_replay=False, *, use_flashmla=False):
        block_size = cache_config.block_size
        spec = make_swa_cache_spec(
            block_size=block_size,
            window_size=window_size,
            head_size=head_dim,
            dtype=dtype,
            cache_dtype=cache_config.cache_dtype,
            bounded_replay=bounded_replay,
            use_flashmla=use_flashmla,
        )
        super().__init__(get_current_vllm_config(), prefix, spec)
        self.head_dim = head_dim
        self.window_size = window_size
        self.dtype = dtype
        self.block_size = block_size
        self.cache_config = cache_config

    def get_attn_backend(self):
        if self.spec.cache_dtype_str == "dsv41_flashmla_swa_fp8_e8m0":
            from vllm_ascend.attention.dsa_v41_flashmla_metadata import FlashMLASWABackend

            return FlashMLASWABackend
        return super().get_attn_backend()


class DeepseekV41SWAAttention(nn.Module):
    """Projection and Ascend SWA execution shared by target and draft."""

    swa_cache_cls = AscendDeepseekV41SWACache

    def __init__(
        self,
        vllm_config,
        config,
        max_position_embeddings=0,
        cache_config=None,
        quant_config=None,
        prefix="",
        topk_indices_buffer=None,
        reduce_results=True,
        *,
        use_yarn=False,
        use_flashmla=False,
        register_inner_attention=True,
    ):
        super().__init__()
        self.layer_idx = int(prefix.split(".")[-2])
        self.output_token_shard_size = 1
        init_attention_projections(self, config, quant_config, prefix, reduce_results)
        self.compress_ratio = 0
        self.compressor = None
        self.indexer = None
        self.rotary_emb = ComplexExpRotaryEmbedding(
            vllm_config=vllm_config,
            layername=f"{prefix}.attn",
            head_size=self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position_embeddings=max_position_embeddings,
            is_neox_style=False,
            scaling_factor=config.rope_parameters["factor"],
            base=config.compress_rope_theta if use_yarn else config.rope_theta,
            beta_fast=config.rope_parameters["beta_fast"],
            beta_slow=config.rope_parameters["beta_slow"],
            original_max_position_embeddings=max_position_embeddings,
            apply_yarn_scaling=use_yarn,
            rope_groups=["default"],
            use_flashmla=use_flashmla,
        )
        kv_cache_dtype = kv_cache_dtype_str_to_dtype(vllm_config.cache_config.cache_dtype, vllm_config.model_config)
        swa_cache_layer = self.swa_cache_cls(
            head_dim=self.head_dim,
            window_size=self.window_size,
            dtype=kv_cache_dtype,
            prefix=f"{prefix}.swa_cache",
            cache_config=cache_config,
            # The target's sliding window is the one bounded replay rebuilds.
            # The draft reaches this same call through its SWA cache subclass,
            # which rebuilds the spec without the flag, so the feature is a
            # strict addition to the target's group.
            bounded_replay=resolve_bounded_replay(vllm_config, cache_config),
            **({"use_flashmla": True} if use_flashmla else {}),
        )

        dsa_modules = DSAModules(
            wq_a=self.wq_a,
            q_norm=self.q_norm,
            q_norm_without_weight=self.q_norm_without_weight,
            wq_b=self.wq_b,
            wkv=self.wkv,
            kv_norm=self.kv_norm,
            wo_a=self.wo_a,
            wo_b=self.wo_b,
            attn_sink=self.attn_sink,
            indexer=self.indexer,
            compressor=self.compressor,
            swa_cache_layer=swa_cache_layer,
        )

        self.dsa_attn = AscendDeepseekSparseAttention(
            dim=self.dim,
            n_heads=self.n_heads,
            scale=self.scale,
            n_local_heads=self.n_local_heads,
            q_lora_rank=self.q_lora_rank,
            o_lora_rank=self.o_lora_rank,
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            nope_head_dim=self.nope_head_dim,
            eps=self.eps,
            n_groups=self.n_groups,
            n_local_groups=self.n_local_groups,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
            dsa_modules=dsa_modules,
            register_inner_attention=register_inner_attention,
            cache_config=cache_config,
            quant_config=quant_config,
            # prefix=f'{prefix}.attn',
            prefix=f"{prefix}",
        )


class DeepseekV41Attention(DeepseekV41SWAAttention):
    """V4.1 source-shared attention with explicit cache ownership."""

    swa_cache_cls = AscendDeepseekV41SWACache

    def __init__(
        self,
        vllm_config,
        config,
        max_position_embeddings=0,
        cache_config=None,
        quant_config=None,
        prefix="",
        topk_indices_buffer=None,
        reduce_results=True,
    ):
        layer_idx = int(prefix.split(".")[-2])
        topology = build_layer_plan(config)
        role = topology.layer(layer_idx)
        use_flashmla = vllm_config.attention_config.backend is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41
        if use_flashmla:
            from vllm_ascend.attention.dsa_v41_flashmla import AscendDSAV41FlashMLAImpl, validate_flashmla_config
            from vllm_ascend.attention.dsa_v41_flashmla_metadata import FlashMLALongCacheLayer

            long_cache_cls = FlashMLALongCacheLayer
            prefill_workspace = validate_flashmla_config(vllm_config, config)
            impl_class = AscendDSAV41FlashMLAImpl
        else:
            from vllm_ascend.attention.context_parallel.dsa_v41_cp import get_v41_cp_classes

            impl_class = get_v41_cp_classes()[1]
            long_cache_cls = DeepseekV41CacheLayer
        super().__init__(
            vllm_config=vllm_config,
            config=config,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
            reduce_results=reduce_results,
            use_yarn=role.has_long_context,
            use_flashmla=use_flashmla,
            # Producer DCP uses the nested DSA impl for projections; v41_attn executes attention.
            register_inner_attention=vllm_config.parallel_config.decode_context_parallel_size == 1,
        )
        block_size = vllm_config.cache_config.block_size
        self.role = role
        self.topology = topology
        self.shared_state: DeepseekV41SharedAttentionState | None = None
        self.prefix = prefix
        self.packed_cache_ops = DeviceOperator.get_dsv41_packed_cache_ops()
        width = config.head_dim
        self.softmax_scale = width**-0.5
        if role.is_kv_source:
            self.long_kv_cache = long_cache_cls(
                vllm_config,
                f"{prefix}.long_kv_cache",
                make_mla_cache_spec(
                    block_size=block_size,
                    head_size=width,
                    compress_ratio=role.compress_ratio,
                    use_flashmla=use_flashmla,
                ),
            )
        self.compressor = (
            DeepseekV41Compressor(config, role.compress_ratio, vllm_config, f"{prefix}.compressor")
            if role.is_kv_source
            else None
        )
        self.indexer = (
            DeepseekV41Indexer(
                config,
                role.is_kv_source,
                vllm_config,
                f"{prefix}.indexer",
                role.compress_ratio,
                quant_config=quant_config,
                is_candidate_source=role.is_candidate_source,
                main_q_projection=self.dsa_attn.dsa_attn.impl.cv_wq_b,
            )
            if role.is_index_source
            else None
        )
        root = prefix.rsplit(".layers.", 1)[0]
        source = f"{root}.layers.{role.kv_source_layer}.self_attn"
        self.long_kv_source_prefix = f"{source}.long_kv_cache" if role.has_long_context else None
        self.index_k_source_prefix = f"{source}.indexer.k_cache" if role.has_long_context else None
        self.index_source_layer = role.index_source_layer
        if use_flashmla:
            self.flashmla_prefill_workspace = prefill_workspace
            impl_class.configure_output_projection(self.dsa_attn.dsa_attn.impl, vllm_config)
        self.v41_impl = impl_class(
            prefix=prefix,
            role=role,
            topology=topology,
            long_kv_source_prefix=self.long_kv_source_prefix,
            index_k_source_prefix=self.index_k_source_prefix,
        )
        self.v41_layer_name = f"{prefix}.v41_attn"
        context = vllm_config.compilation_config.static_forward_context
        self.kv_transfer_cache_names = tuple(
            name
            for name, cache in context.items()
            if name.startswith(f"{prefix}.") and isinstance(cache, DeepseekV41CacheLayer)
        )
        context[self.v41_layer_name] = self

    def forward(self, positions, hidden_states, llama_4_scaling=None, *, packed_qkv=None):
        shard_size = getattr(self, "output_token_shard_size", 1)
        if shard_size > 1:
            num_output_tokens = (hidden_states.shape[0] + shard_size - 1) // shard_size
            output = hidden_states.new_empty((num_output_tokens, hidden_states.shape[1]))
        else:
            output = torch.empty_like(hidden_states)
        if packed_qkv is None:
            torch.ops.vllm.dsa_v41_forward(hidden_states, output, self.v41_layer_name)
        else:
            torch.ops.vllm.dsa_v41_forward(hidden_states, output, self.v41_layer_name, *packed_qkv)
        return output

    def write_kv(self, hidden_states):
        output = torch.empty(0, dtype=hidden_states.dtype, device=hidden_states.device)
        torch.ops.vllm.dsa_v41_write_kv(hidden_states, output, self.v41_layer_name)


class MHCMixes(NamedTuple):
    """Coefficients produced by HC pre, with pre carried to the next boundary."""

    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


@dataclass
class DecoderMHCState:
    """The previous local layer may prepare this layer's normalized attention input and mixes."""

    attention_inputs: tuple[torch.Tensor, MHCMixes] | None = None
    attention_qkv: tuple[torch.Tensor, torch.Tensor] | None = None
    image_token_mask: torch.Tensor | None = None


def prepare_mega_gate_image_mask(input_ids: torch.Tensor | None, config) -> torch.Tensor | None:
    if input_ids is None or not getattr(config, "vision_n_layers", 0) or not is_deepgemm_mega_moe_requested():
        return None
    base = getattr(config, "image_sentinel_base_id", DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID)
    return deepseek_v4_image_token_mask(input_ids.reshape(-1), base)


def _uses_masked_mc2_graph(vllm_config, moe_config, is_draft_layer: bool) -> bool:
    from vllm_ascend.ascend_forward_context import use_cann_megamoe
    from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method
    from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithMC2

    if not vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs() or moe_config.deepgemm_mega_moe:
        return False
    # A5 MegaMoE writes every row. Draft quantization can still fall back to
    # plain MC2 after weight loading, so only exempt the target here.
    if not is_draft_layer and get_ascend_config().megamoe_shared_expert_fusion and use_cann_megamoe(vllm_config):
        return False

    # Uniform MC2 can leave masked rows unwritten. MegaMHC can then propagate
    # stale NaNs to valid tokens in the same tile during graph replay.
    mc2 = get_moe_comm_method(MoECommType.MC2, moe_config)
    return mc2 is not None and typing.cast(TokenDispatcherWithMC2, mc2.token_dispatcher).global_bs == 0


class DeepseekV41DecoderLayer(nn.Module):
    """V4.1 block with the checkpoint's delayed mHC coefficient handoff."""

    attention_cls = DeepseekV41Attention

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
        is_draft_layer: bool = False,
    ) -> None:
        super().__init__()

        if config is None:
            config = normalize_deepseek_v41_config(vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config
        self.prefill_context_parallel_size = parallel_config.prefill_context_parallel_size

        self.hidden_size = config.hidden_size
        max_position_embeddings = config.rope_parameters["original_max_position_embeddings"]
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx
        self.norm_eps = config.rms_norm_eps
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe

        attn_cls = self.attention_cls

        self.self_attn = attn_cls(
            vllm_config=vllm_config,
            config=config,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            reduce_results=not self.use_sequence_parallel,
        )

        self.mlp = DeepseekV41MoE(
            config=config,
            parallel_config=parallel_config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            is_draft_layer=is_draft_layer,
        )
        self.use_deepgemm_mega_mhc = (
            config.hc_mult == 4
            and config.hidden_size % 1024 == 0
            and config.hc_sinkhorn_iters >= 1
            and supports_deepgemm_mega_mhc()
            and not _uses_masked_mc2_graph(vllm_config, self.mlp.experts.moe_config, is_draft_layer)
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=self.norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=self.norm_eps)
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        # Leave the TP partial sums for the reduce-scatter below. The mHC
        # and MoE paths then stay sharded between attention calls.
        if self.use_sequence_parallel:
            self.self_attn.wo_b.reduce_results = False
        self.fuse_o_proj_mm_reduce_scatter = self._enable_wo_b_mm_reduce_scatter()
        has_engram = _engram_enabled_for_runtime(config, vllm_config)
        self.engram: AscendEngram | None
        if has_engram and not is_draft_layer and self.layer_idx in config.engram_layer_ids:
            self.engram = AscendEngram(config, quant_config, f"{prefix}.engram")
        else:
            self.engram = None

    def _enable_wo_b_mm_reduce_scatter(self) -> bool:
        if not self.use_sequence_parallel or oproj_tp_enable():
            return False
        wo_b = self.self_attn.wo_b
        if getattr(wo_b, "custom_op", None) is not None:
            return False
        mmrs_op = SequenceParallelMMReduceScatterOp(
            wo_b,
            attention_layer_name=self.self_attn.v41_impl.swa_prefix,
            min_tokens=_MMRS_MIN_TOKENS,
            max_tokens=_MMRS_MAX_TOKENS,
        )
        if not mmrs_op.enabled:
            return False
        wo_b.custom_op = mmrs_op
        self.self_attn.output_token_shard_size = mmrs_op.tp_size
        return True

    @staticmethod
    def hc_collapse(x, pre_mix):
        return (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)

    def hc_pre(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):
        return torch.ops._C_ascend.npu_hc_pre_v3(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            pre_mix,
            hc_mult=self.hc_mult,
            hc_sinkhorn_iters=self.hc_sinkhorn_iters,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def hc_post(self, x, residual, post, comb):
        return torch.ops._C_ascend.npu_hc_post(
            x.unsqueeze(0),
            residual.unsqueeze(0),
            post.unsqueeze(0),
            comb.unsqueeze(0),
        ).squeeze(0)

    def _supports_deepgemm_mega_mhc(self, x, residual, norm):
        return self.use_deepgemm_mega_mhc and x.dtype == residual.dtype == norm.weight.dtype == torch.bfloat16

    def _mega_mhc_args(self, x, residual, mixes: MHCMixes, *, projection, scale, base, norm):
        """Pack one boundary's inputs for MegaMHC and the optional fused MoE consumer."""
        return (
            x,
            residual,
            mixes.pre,
            mixes.post,
            mixes.comb,
            projection,
            scale,
            base,
            norm.weight,
            self.norm_eps,
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )

    def _forward_ffn(self, x, residual, attn_mixes: MHCMixes, input_ids, image_token_mask=None):
        norm = self.post_attention_layernorm
        if self._supports_deepgemm_mega_mhc(x, residual, norm):
            args = self._mega_mhc_args(
                x,
                residual,
                attn_mixes,
                projection=self.hc_ffn_fn,
                scale=self.hc_ffn_scale,
                base=self.hc_ffn_base,
                norm=norm,
            )
            # A direct write into the expert buffer needs the unchanged local token layout.
            fused_ffn = getattr(self.mlp, "forward_after_mega_mhc", None)
            if (
                fused_ffn is not None
                and not self.use_sequence_parallel
                and self.prefill_context_parallel_size == 1
                and self.mlp.tp_size == 1
                and x.shape[0] > 0
            ):
                outputs = fused_ffn(*args, input_ids=input_ids, image_token_mask=image_token_mask)
                if outputs is not None:
                    residual, x, post, comb, pre = outputs
                    return residual, x, MHCMixes(pre=pre, post=post, comb=comb)
            residual, x, post, comb, pre = mega_mhc(*args)
        else:
            residual = self.hc_post(x, residual, attn_mixes.post, attn_mixes.comb)
            x, post, comb, pre = self.hc_pre(
                residual, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, attn_mixes.pre
            )
            x = norm(x)
        x = self.mlp(x, input_ids=input_ids, already_sequence_parallel=self.use_sequence_parallel)
        return residual, x, MHCMixes(pre=pre, post=post, comb=comb)

    def _prepare_attention_input(self, hidden_states, pre_mix):
        x, post, comb, pre = self.hc_pre(hidden_states, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, pre_mix)
        return self.input_layernorm(x), MHCMixes(pre=pre, post=post, comb=comb)

    def _try_fuse_attention_input(self, x, residual, ffn_mixes: MHCMixes, mhc_state: DecoderMHCState):
        norm = self.input_layernorm
        # Engram must update the materialized residual before attention.
        if self.engram is not None or not self._supports_deepgemm_mega_mhc(x, residual, norm):
            return None
        args = self._mega_mhc_args(
            x,
            residual,
            ffn_mixes,
            projection=self.hc_attn_fn,
            scale=self.hc_attn_scale,
            base=self.hc_attn_base,
            norm=norm,
        )
        if self._can_emit_packed_attention_input(x):
            residual, x, post, comb, pre, activation, scale = mega_mhc_qkv(*args)
            mhc_state.attention_qkv = (activation, scale)
        else:
            residual, x, post, comb, pre = mega_mhc(*args)
        return residual, (x, MHCMixes(pre=pre, post=post, comb=comb))

    def _can_emit_packed_attention_input(self, x):
        if (
            self.use_sequence_parallel
            or self.prefill_context_parallel_size != 1
            or x.dtype != torch.bfloat16
            or not hasattr(self.self_attn, "packed_qkv_weight")
            or not is_forward_context_available()
        ):
            return False
        context = get_forward_context()
        if context.attn_metadata is None:
            return False
        impl = self.self_attn.v41_impl
        metadata = impl._get_layer_metadata(context.attn_metadata)
        return 0 < metadata.swa.num_actual_tokens <= x.shape[0] and impl._pure_decode(metadata.swa)

    def write_kv(self, hidden_states, pre_mix, positions, input_ids=None):
        """Project the attention input and write this layer's cache only."""
        assert not self.use_sequence_parallel and self.prefill_context_parallel_size == 1
        del positions, input_ids
        x, _ = self._prepare_attention_input(hidden_states, pre_mix)
        self.self_attn.write_kv(x)

    def forward(
        self,
        positions,
        hidden_states,
        pre_mix,
        llama_4_scaling=None,
        input_ids=None,
        *,
        mhc_state: DecoderMHCState | None = None,
        next_layer: DeepseekV41DecoderLayer | None = None,
    ):
        packed_qkv = None
        if mhc_state is None or mhc_state.attention_inputs is None:
            x, attn_mixes = self._prepare_attention_input(hidden_states, pre_mix)
        else:
            x, attn_mixes = mhc_state.attention_inputs
            mhc_state.attention_inputs = None
            packed_qkv, mhc_state.attention_qkv = mhc_state.attention_qkv, None
        if self.use_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]
        if packed_qkv is None:
            x = self.self_attn(positions, x, llama_4_scaling)
        else:
            x = self.self_attn(positions, x, llama_4_scaling, packed_qkv=packed_qkv)
        if self.use_sequence_parallel and not getattr(self, "fuse_o_proj_mm_reduce_scatter", False):
            x = sp_reduce_scatter(x)
        image_token_mask = mhc_state.image_token_mask if mhc_state is not None else None
        residual, x, ffn_mixes = self._forward_ffn(x, hidden_states, attn_mixes, input_ids, image_token_mask)
        if mhc_state is not None and next_layer is not None:
            prepared = next_layer._try_fuse_attention_input(x, residual, ffn_mixes, mhc_state)
            if prepared is not None:
                # Aux heads still read the materialized residual.
                hidden_states, mhc_state.attention_inputs = prepared
                return hidden_states, ffn_mixes.pre
        hidden_states = self.hc_post(x, residual, ffn_mixes.post, ffn_mixes.comb)
        return hidden_states, ffn_mixes.pre


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": 0, "intermediate_tensors": 0, "inputs_embeds": 0})
class DeepseekV41Model(nn.Module, EagleModelMixin, WeightReloadValidator):
    """V4.1 backbone with delayed HC collapse and shared attention state."""

    engram_ssd_runtime = None
    supports_aux_hidden_states_over_pp = True
    AUX_HIDDEN_STATE_KEY = "pp_transport_aux_hidden_states_"
    decoder_layer_cls = DeepseekV41DecoderLayer
    _engram_edp_buffer: EngramEpdBuffer | None = None
    _engram_use_packed_wkv: bool = False
    _engram_overlap_explicit: bool = False

    @close_engram_on_init_failure(("_engram_remote_reader",), ("engram_offload_pool",))
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        config = normalize_deepseek_v41_config(vllm_config.model_config.hf_config)
        quant_config = vllm_config.quant_config
        self.config = config
        self.has_engram = _engram_enabled_for_runtime(config, vllm_config)
        self.device = current_platform.device_type
        self.use_sequence_parallel_moe = vllm_config.parallel_config.use_sequence_parallel_moe

        self.vocab_size = config.vocab_size
        if hasattr(config, "index_topk"):
            topk_tokens = config.index_topk
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                topk_tokens,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            topk_indices_buffer = None

        # Expose at model level so spec_decode/llm_base_proposer can share
        # this buffer with the MTP draft via attribute replacement.
        self.topk_indices_buffer = topk_indices_buffer

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: self.decoder_layer_cls(
                vllm_config, prefix, config=config, topk_indices_buffer=topk_indices_buffer
            ),
            prefix=f"{prefix}.layers",
        )
        self.has_engram = self.has_engram and bool(self.local_engram_layer_ids)
        self._oproj_buffer_pool = OProjBufferPool()
        for layer in self.layers:
            if isinstance(layer, DeepseekV41DecoderLayer):
                impl = layer.self_attn.dsa_attn.dsa_attn.impl
                if not isinstance(impl, AscendDSAImpl):
                    continue
                impl._oproj_buffer_pool = self._oproj_buffer_pool
                impl.reserve_oproj_buffers(torch.device(self.device), vllm_config.model_config.dtype)

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.hc_mult = config.hc_mult
        spec_config = vllm_config.speculative_config
        # DSpark consumes auxiliary hidden states, not the full HC residual.
        needs_mtp_hidden_states = (
            spec_config is not None
            and not spec_config.use_dspark()
            and speculator_uses_target_hidden_states(spec_config)
        )
        self._mtp_hidden_buffer = (
            torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_mult * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
                device=self.device,
            )
            if get_pp_group().is_last_rank and needs_mtp_hidden_states
            else None
        )
        self.make_empty_intermediate_tensors = make_pp_empty_intermediate_tensors(
            self, self._make_empty_intermediate_tensors, include_start_layer=False
        )
        self.use_sequence_parallel = vllm_config.parallel_config.use_sequence_parallel_moe
        topology = build_layer_plan(self.config)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        candidate_buffer = torch.full(
            (max_tokens, 1, topology.candidate_topk_blocks),
            -1,
            dtype=torch.int32,
            device=self.topk_indices_buffer.device,
        )
        self.candidate_indices_buffer = candidate_buffer
        candidate_lengths = torch.zeros(
            (max_tokens, 1),
            dtype=torch.int32,
            device=self.topk_indices_buffer.device,
        )
        topk_lengths = torch.zeros_like(candidate_lengths)
        self.candidate_lengths_buffer = candidate_lengths
        self.topk_lengths_buffer = topk_lengths
        self.shared_attention_state = DeepseekV41SharedAttentionState(
            self.topk_indices_buffer,
            candidate_buffer,
            candidate_lengths,
            topk_lengths,
        )
        for layer in self.layers:
            if isinstance(layer, DeepseekV41DecoderLayer):
                layer.self_attn.shared_state = self.shared_attention_state
        self.pp_cache_transport = make_pp_cache_transport(
            vllm_config, config, prefix, self.start_layer, self.end_layer, self.shared_attention_state, topology
        )
        self.engram_root = vllm_config.model_config.model
        config = self.config
        self.engram_weight_root = self.engram_root
        # Detect each table's checkpoint dtype independently of dense weights.
        # Host placement remains controlled by vLLM's EngramConfig.
        cpu_offload = engram_cpu_offload(vllm_config)
        self.engram_dp_shared_memory = resolve_dp_shared_memory(
            bool(vllm_config.engram_config and vllm_config.engram_config.dp_shared_memory)
        )
        self.engram_layout = EngramLayout.from_config(config) if self.has_engram else None
        self.engram_offload_pool = None
        self._engram_layerwise_decode_graph = False
        shared_config = get_ascend_config().shared_engram
        offload_config = shared_config if isinstance(shared_config, EngramOffloadConfig) else None
        shared_config = shared_config if isinstance(shared_config, SharedEngramConfig) else None
        remote_engram = shared_config if shared_config is not None and shared_config.backend in ("a2", "a5") else None
        remote_reader: RemoteReader | ShardedRemoteReader | None = None
        if remote_engram is not None and self.has_engram:
            if self.engram_layout is None or not cpu_offload or not self.engram_dp_shared_memory:
                raise ValueError("shared_engram requires Engram cpu_offload and local DP sharing enabled")
            if vllm_config.load_config.load_format not in (
                "auto",
                "safetensors",
            ) or vllm_config.load_config.safetensors_load_strategy not in (None, "lazy"):
                raise ValueError("shared_engram requires lazy safetensors loading")
            from .engram.shared_rdma import RemoteReader, ShardedRemoteReader, capacity_for_batch

            max_tokens = max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            )
            layer_head_counts = [sum(len(order) for order in layer) for layer in self.engram_layout.primes]
            capacity = capacity_for_batch(
                remote_engram.capacity, max_tokens, layer_head_counts, get_tensor_model_parallel_world_size()
            )

            reader_kwargs = dict(
                capacity=capacity,
                library_path=remote_engram.library_path,
                listen_port=remote_engram.listen_port,
                local_comm_res=remote_engram.local_comm_res,
                timeout_seconds=remote_engram.timeout_seconds,
            )
            if len(remote_engram.endpoints) > 1:
                remote_reader = ShardedRemoteReader(self.engram_weight_root, remote_engram.endpoints, **reader_kwargs)
            else:
                remote_reader = RemoteReader(self.engram_weight_root, remote_engram.endpoints[0], **reader_kwargs)
                if remote_reader.shard != {"index": 0, "count": 1}:
                    remote_reader.close()
                    raise ValueError("single-owner Engram endpoint points to a sharded owner")
        self._engram_remote_reader = remote_reader
        self._engram_edp_buffer: EngramEpdBuffer | None = None
        self._engram_use_packed_wkv = False
        shared_pool_endpoint = (
            shared_config.endpoints if shared_config is not None and shared_config.backend == "a3" else None
        )
        shared_pool_identity = None
        if shared_pool_endpoint:
            shared_pool_identity = checkpoint_identity(self.engram_weight_root)
        with ExitStack() as rollback:
            if self.engram_layout is not None and get_ascend_config().engram_ssd.enabled:
                self._init_engram_ssd(vllm_config, rollback)
            if self.engram_layout is not None and self.engram_ssd_runtime is None:
                # Head buckets use TP x DP x PCP when sharded, or TP alone when host
                # storage is shared across local DP x PCP replicas.
                # Fail on an unreadable checkpoint before the first table exists:
                # the allocation below is per-rank 24-51 GiB, and discovering a
                # missing index/key during weight iteration would mean paying for
                # it first.  `dummy` reads no checkpoint at all.
                if vllm_config.load_config.load_format != "dummy":
                    preflight_engram_checkpoint(
                        self.engram_weight_root, self.local_engram_layer_ids, AscendParallelEngramEmbedding
                    )
                native_mxfp8 = get_current_hardware_profile().supports(HardwareCapability.ENGRAM_MXFP8)
                is_dummy_load = vllm_config.load_config.load_format == "dummy"
                storage_dtypes = {}
                for layer_id in self.local_engram_layer_ids:
                    storage_dtype = torch.bfloat16 if vllm_config.quant_config is None else torch.int8
                    if vllm_config.load_config.load_format != "dummy":
                        storage_dtype = engram_storage_dtype(self.engram_weight_root, layer_id)
                        if storage_dtype == torch.float8_e4m3fn and not native_mxfp8:
                            storage_dtype = torch.int8
                    elif native_mxfp8 and vllm_config.quant_config is not None:
                        storage_dtype = torch.float8_e4m3fn
                    storage_dtypes[layer_id] = storage_dtype
                if offload_config is not None:
                    if len(set(storage_dtypes.values())) != 1:
                        raise ValueError("Engram offload requires a uniform storage dtype across tables")
                    self.engram_offload_pool = EngramOffloadPool(
                        offload_config,
                        list(config.engram_num_embeddings),
                        config.engram_head_dim,
                        next(iter(storage_dtypes.values())),
                        torch.device("npu", torch.npu.current_device()),
                    )
                    self.engram_dp_shared_memory = True
                deep_ep_offload = should_use_deep_ep_host_offload(
                    vllm_config,
                    cpu_offload=cpu_offload,
                    dp_shared_memory=self.engram_dp_shared_memory,
                    storage_dtypes=tuple(storage_dtypes.values()),
                    has_shared_pool=shared_config is not None or offload_config is not None,
                )
                for slot, (layer_id, rows) in enumerate(zip(config.engram_layer_ids, config.engram_num_embeddings)):
                    if layer_id not in self.local_engram_layer_ids:
                        continue
                    head_sizes = tuple(size for order in self.engram_layout.primes[slot] for size in order)
                    storage_dtype = storage_dtypes[layer_id]
                    try:
                        embed = AscendParallelEngramEmbedding(
                            rows,
                            config.engram_head_dim,
                            head_sizes,
                            slot,
                            checkpoint_layer_id=layer_id,
                            storage_dtype=storage_dtype,
                            cpu_offload=cpu_offload,
                            deep_ep_offload=deep_ep_offload,
                            dp_shared_memory=self.engram_dp_shared_memory,
                            # Mapped storage requires an explicit pool backend.
                            local_vmm=False,
                            offload_pool=self.engram_offload_pool,
                            remote_reader=remote_reader,
                            shared_pool_endpoint=shared_pool_endpoint,
                            shared_pool_timeout=shared_config.timeout_seconds if shared_config is not None else None,
                            shared_pool_identity=shared_pool_identity,
                            shared_pool_key=f"layers.{layer_id}.engram.embed" if shared_pool_endpoint else None,
                            dummy=is_dummy_load,
                        )
                    except EngramSharedInitError as init_error:
                        _rollback_local_engram_tables(self, init_error)
                        raise
                    if shared_pool_endpoint:
                        rollback.callback(rollback_shared_engram, embed.close_host_offload)
                    embed.bind_checkpoint(self.engram_weight_root, f"layers.{layer_id}.engram.embed.weight")
                    self.layers[layer_id].engram.embed_tokens = embed
            self.engram_hash = None
            self._engram_input_buffers = None
            # ExternalEvent pairs for FULL graph capture. V1 keys by the forward
            # context's batch descriptor; V2 preparation runs outside any forward
            # context, so it keys by the padded token count (the FULL graph bucket).
            self._engram_graph_events = {}
            self._engram_prepare_stream = None
            self._engram_capture_stream = None
            self._engram_capture_events = None
            additional_config = vllm_config.additional_config or {}
            self._engram_overlap_explicit = "multistream_engram_overlap" in additional_config
            self._engram_overlap_enabled = get_ascend_config().multistream_engram_overlap
            self._engram_max_tokens = max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            )
            rotation_path = get_rotation_path(vllm_config)
            self.engram_rotated = rotation_path is not None
            engram_rotation = torch.eye(32, device=self.device)
            if self.has_engram:
                if self.engram_rotated and vllm_config.load_config.load_format != "dummy":
                    with torch.device("cpu"):
                        engram_rotation = load_engram_rotation_block(
                            self.engram_root, config.hidden_size, rotation_path
                        )
                    engram_rotation = engram_rotation.to(device=self.device)
                # Upstream owns the n-gram history; the adapter only hands it the
                # Ascend SWA slot metadata (see engram/hash_state.py).
                local_layer_ids = self.local_engram_layer_ids
                first_layer = self.layers[local_layer_ids[0]]
                swa_cache_layer = first_layer.self_attn.dsa_attn.swa_cache_layer
                self.engram_hash = create_engram_hash_state(
                    vllm_config,
                    config,
                    swa_cache_layer,
                    row_sharded=getattr(first_layer.engram.embed_tokens, "edp_row_sharded", False),
                    layer_first=len(local_layer_ids) == len(config.engram_layer_ids),
                )
            self.register_buffer("engram_rotation", engram_rotation, persistent=False)

            self.decoder_replay_start = self.end_layer
            self.decoder_replay_layers = make_decoder_replay(self, vllm_config)
            self.decoder_replay_layer_name: str | None = None
            if self.decoder_replay_layers is not None:
                self.decoder_replay_layer_name = f"{prefix}.decoder_replay" if prefix else "decoder_replay"
                static_forward_context = vllm_config.compilation_config.static_forward_context
                if self.decoder_replay_layer_name in static_forward_context:
                    raise ValueError(f"Duplicate decoder replay layer name: {self.decoder_replay_layer_name}")
                # Custom ops resolve the mutable per-forward replay state through
                # ForwardContext, following the same pattern as Ascend DSA ops.
                static_forward_context[self.decoder_replay_layer_name] = self.decoder_replay_layers

            self._init_routing_input_ids_cache(vllm_config)
            rollback.pop_all()

    def validate_weight_reload(self) -> None:
        if self._engram_edp_buffer is not None:
            raise RuntimeError("Cross-DP Engram does not support weight reload; restart the model to load new weights")

    def process_weights_after_loading(self) -> None:
        """Publish row-sharded Engram tables into the DeepEP buffer."""
        if self._engram_edp_buffer is not None or not self.has_engram:
            return
        tables = tuple(self.layers[layer_id].engram.embed_tokens for layer_id in self.local_engram_layer_ids)
        row_tables = tuple(table for table in tables if getattr(table, "edp_row_sharded", False))
        if not row_tables:
            return
        if len(row_tables) != len(tables):
            raise RuntimeError("all local Engram layers must use the same EDP row-sharding mode")
        try:
            self._engram_edp_buffer = EngramEpdBuffer(row_tables, self._engram_max_tokens)
            self._engram_use_packed_wkv = (
                self._engram_edp_buffer.dtype == torch.float8_e4m3fn
                and not self.use_sequence_parallel
                and not self.engram_rotated
                and all(self.layers[i].engram.supports_packed_lookup() for i in self.local_engram_layer_ids)
            )
            if self._engram_use_packed_wkv:
                from tile_kernels.engram import fused_weight  # type: ignore[import-not-found]

                for layer_id in self.local_engram_layer_ids:
                    gate = self.layers[layer_id].engram
                    gate.register_buffer(
                        "hbm_gate_weight", fused_weight(gate.q_weight, gate.k_weight), persistent=False
                    )
            if not self._engram_overlap_explicit:
                self._engram_overlap_enabled = False
        except BaseException:
            if self._engram_edp_buffer is not None:
                self._engram_edp_buffer.close()
                self._engram_edp_buffer = None
            raise

    @property
    def local_engram_layer_ids(self) -> tuple[int, ...]:
        return tuple(
            layer_id
            for layer_id in self.config.engram_layer_ids
            if not isinstance(self.layers[layer_id], PPMissingLayer)
        )

    def _init_routing_input_ids_cache(self, vllm_config: VllmConfig) -> None:
        parallel = vllm_config.parallel_config
        if parallel.use_ubatching:
            # Concurrent microbatches cannot share one routing-ID buffer.
            return
        max_tokens = max(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        tp_size = parallel.tensor_parallel_size
        max_padded_tokens = ((max_tokens + tp_size - 1) // tp_size) * tp_size
        # If a policy can reach ALLGATHER, it still selects it as the token
        # count increases. Check the largest supported padded batch.
        if select_moe_comm_method(max_padded_tokens, vllm_config) != MoECommType.ALLGATHER:
            return
        max_rows = max_padded_tokens * parallel.data_parallel_size * parallel.prefill_context_parallel_size
        # The decoder replay tail may compact tokens and change cross-DP row
        # counts. Each segment therefore needs its own producer and storage.
        for start, end in (
            (self.start_layer, self.decoder_replay_start),
            (self.decoder_replay_start, self.end_layer),
        ):
            buffer = None
            for layer in self.layers[start:end]:
                router = layer.mlp.experts.router
                if router.tid2eid is None and router.bias_vl is None:
                    continue
                if buffer is None:
                    # Reserve enough storage for either supported routing-ID dtype.
                    buffer = torch.empty(max_rows, dtype=torch.int64, device=self.device)
                    self.register_buffer(f"routing_input_ids_{start}", buffer, persistent=False)
                    router.is_routing_input_ids_producer = True
                router.routing_input_ids_buffer = buffer

    def _make_empty_intermediate_tensors(self, batch_size, dtype, device):
        # Profiling executes receiving stages before real PP activations exist.
        pre_mix = torch.zeros((batch_size, self.hc_mult), dtype=torch.float32, device=device)
        pre_mix[:, 0] = 1.0
        intermediate = IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.hc_mult, self.config.hidden_size), dtype=dtype, device=device
                ),
                "pre_mix": pre_mix,
            }
        )
        transport = getattr(self, "pp_cache_transport", None)
        if transport is not None:
            transport.add_receive_buffers(intermediate, batch_size, device)
        return intermediate

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def _init_engram_ssd(self, vllm_config: VllmConfig, rollback: ExitStack) -> None:
        config = self.config
        ssd_cfg = get_ascend_config().engram_ssd
        assert self.engram_layout is not None
        if len(config.engram_layer_ids) != 2:
            raise ValueError("engram_ssd currently requires exactly 2 engram layers")
        if vllm_config.load_config.load_format != "ascend_engram_ssd":
            raise ValueError(
                "engram_ssd requires --load-format ascend_engram_ssd so the "
                "table tensors stay on disk")
        from vllm_ascend.models.deepseek_v41.engram.ssd.cache import SSDRowCache
        from vllm_ascend.models.deepseek_v41.engram.ssd.embedding import (
            AscendSSDEngramEmbedding,
        )
        from vllm_ascend.models.deepseek_v41.engram.ssd.engine import SSDFillEngine
        from vllm_ascend.models.deepseek_v41.engram.ssd.manifest import (
            SSDManifest,
        )
        from vllm_ascend.models.deepseek_v41.engram.ssd.runtime import (
            EngramSSDRuntime,
        )

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        layer_code_dtypes = {}
        for layer_id in config.engram_layer_ids:
            dtype = engram_storage_dtype(self.engram_weight_root, layer_id)
            if dtype == torch.int8:
                layer_code_dtypes[int(layer_id)] = "I8"
            elif dtype == torch.float8_e4m3fn:
                if not get_current_hardware_profile().supports(HardwareCapability.ENGRAM_MXFP8):
                    raise ValueError("FP8 Engram SSD tables require native MXFP8 hardware support")
                layer_code_dtypes[int(layer_id)] = "F8_E4M3"
            else:
                raise ValueError(f"Engram SSD requires INT8 or FP8 E4M3 codes, got {dtype}")
        model_layout = {
            "version": ssd_cfg.artifact_version,
            "layers": {
                int(layer_id): {
                    "rows": int(rows),
                    "codes_dtype": layer_code_dtypes[int(layer_id)],
                    "codes_dim": int(config.engram_head_dim),
                    "scale_dtype": "F8_E8M0",
                }
                for layer_id, rows in zip(config.engram_layer_ids,
                                          config.engram_num_embeddings)
            },
        }
        manifest = SSDManifest.load(ssd_cfg.manifest, model_layout, ssd_cfg.table_paths)
        row_bytes = manifest.row_bytes
        codes_dtype = torch.int8 if row_bytes == 288 else torch.float8_e4m3fn
        if not ssd_cfg.resource_estimate(row_bytes)["within_budget"]:
            raise ValueError("Engram SSD native row layout exceeds total_host_budget_bytes")
        n_hash_cols = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        if n_hash_cols % tp_size:
            raise ValueError(
                f"engram_ssd requires uniform column shards: {n_hash_cols} "
                f"columns over TP{tp_size}")
        part_cols = n_hash_cols // tp_size
        max_tokens = max(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        # The sharing group uses one cache and fill engine on its leader.
        dp_group = None
        protocol = None
        shared_planes = None
        shared_engine = None
        shared_cache = None
        expected_group_size = (vllm_config.parallel_config.data_parallel_size
                               * vllm_config.parallel_config.prefill_context_parallel_size)
        if get_engram_dp_size() != expected_group_size:
            raise ValueError("engram_ssd requires the full DP*PCP group on one node")
        eager = vllm_config.model_config.enforce_eager
        ssd_cfg = ssd_cfg.resolve_overlap(
            layerwise_supported=(
                (eager or vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY)
                and tp_size == 1
                and get_pp_group().world_size == 1
                and expected_group_size > 1
                and max_tokens * 2 * part_cols * expected_group_size <= ssd_cfg.capacity(row_bytes)
                and sorted(config.engram_layer_ids) == list(config.engram_layer_ids)
            ),
            lookahead_supported=(
                eager
                and vllm_config.parallel_config.data_parallel_size == 1
                and vllm_config.parallel_config.decode_context_parallel_size == 1
            ),
        )
        layerwise = ssd_cfg.layerwise_overlap
        self._engram_layerwise_decode_graph = layerwise and not eager
        if get_engram_dp_size() > 1:
            from vllm_ascend.models.deepseek_v41.engram.ssd.distributed import (
                LAYERED_DECODE_INLINE_ROWS,
                EngramSSDProtocol,
                LeaderCacheHooks,
                ProtocolEpoch,
            )
            from vllm_ascend.models.deepseek_v41.engram.ssd.planes import SSDPlanes

            dp_group = get_engram_dp_group()
            if dp_group is None or dp_group.world_size <= 1:
                raise ValueError(
                    "engram_ssd with DP>1 requires a node-local engram DP group")
            # aclrtHostRegisterV2 需要设备上下文已初始化
            torch.zeros(1, device=torch.device("npu", torch.npu.current_device()))
            shared_planes = SSDPlanes(ssd_cfg.capacity(row_bytes), torch.device(
                "npu", torch.npu.current_device()), group=dp_group, codes_dtype=codes_dtype)
            rollback.callback(shared_planes.close)
            if dp_group.rank_in_group == 0:
                cpu_base = ssd_cfg.io_cpu_list[0] if ssd_cfg.io_cpu_list else -1
                shared_engine = SSDFillEngine(
                    ssd_cfg.table_paths,
                    layer_rows=[sp.logical_rows for sp in manifest.specs],
                    layer_bases=[sp.packed_global_base for sp in manifest.specs],
                    threads_per_disk=ssd_cfg.threads_per_disk,
                    qd=ssd_cfg.queue_depth,
                    io_nr=ssd_cfg.io_setup_events,
                    cpu_base=cpu_base, row_bytes=row_bytes)
                rollback.callback(shared_engine.close)
                rebuild = ssd_cfg.rebuild_threshold or None
                shared_cache = SSDRowCache(
                    ssd_cfg.capacity(row_bytes),
                    row_limit=max(manifest.total_logical_rows,
                                  manifest.specs[-1].packed_global_base
                                  + manifest.specs[-1].logical_rows),
                    rebuild_threshold=rebuild)
                rollback.callback(shared_cache.close)
            hooks = None
            if shared_cache is not None:
                codes_np, scales_np = shared_planes.numpy_views()
                hooks = LeaderCacheHooks(shared_cache, shared_engine,
                                         codes_np, scales_np)
            # The background thread can issue a collective during model forward.
            # Keep its ordering independent of the ordinary DP CPU group.
            cpu_group = (torch.distributed.new_group(ranks=dp_group.ranks, backend="gloo",
                                                     use_local_synchronization=True)
                         if layerwise else None)
            protocol = EngramSSDProtocol(
                dp_group, epoch_fn=ProtocolEpoch.current,
                timeout_s=300.0, leader_hooks=hooks, cpu_group=cpu_group,
                layered_inline_rows=(LAYERED_DECODE_INLINE_ROWS
                                     if self._engram_layerwise_decode_graph else 0))
        self.engram_ssd_runtime = EngramSSDRuntime(
            ssd_cfg, manifest,
            device=torch.device("npu", torch.npu.current_device()),
            num_layers=len(config.engram_layer_ids),
            total_hash_cols=n_hash_cols,
            col_start=tp_rank * part_cols,
            col_count=part_cols,
            max_tokens=max_tokens,
            tp_size=tp_size,
            planes=shared_planes, engine=shared_engine,
            cache=shared_cache, protocol=protocol,
        )
        rollback.callback(self.engram_ssd_runtime.close)
        for slot, (layer_id, rows) in enumerate(
                zip(config.engram_layer_ids, config.engram_num_embeddings)):
            head_sizes = tuple(size for order in self.engram_layout.primes[slot]
                               for size in order)
            self.layers[layer_id].engram.embed_tokens = AscendSSDEngramEmbedding(
                rows, config.engram_head_dim, head_sizes, slot,
                tp_size=tp_size, head_start=tp_rank * part_cols,
                part_n_hash_cols=part_cols)

    def prepare_engram(
        self,
        input_ids,
        positions,
        lookback_token_ids=None,
        query_start_loc=None,
        slot_mapping=None,
        block_table=None,
        *,
        token_indices=None,
        force_dummy=False,
        output_buffers=None,
        ready_events=None,
        output_tokens=None,
        mask_output_buffer=None,
        mask_ready_event=None,
        valid_token_count=None,
        direct_packed=False,
        retire_after_gather=False,
        skip_layerwise=False,
    ):
        """Hash on device with upstream NgramHashState, then look up head shards.

        Calls without the device metadata (dummy runs) participate with empty
        hashes. History is the current chunk, then the runner's prompt
        lookback window, then the slot cache the hash state fills itself.
        """
        config = self.config
        if not self.has_engram:
            return {}, torch.empty(0, dtype=torch.bool, device=positions.device)
        device = positions.device
        hash_state = self.engram_hash
        edp_buffer = self._engram_edp_buffer
        row_sharded = edp_buffer is not None
        hashing = (
            not force_dummy
            and hash_state is not None
            and hash_state.ensure_cache()
            and query_start_loc is not None
            # A DP dummy batch (worker.execute_dummy_batch -> _dummy_run) has
            # one token and no requests: the runner hands over a single-element
            # query_start_loc and a zero-row block table. Hashing with that
            # metadata makes the request search clamp to -1, and the hash
            # kernel then indexes one row before the block table -- an address
            # the device faults on ("GM address ... exceeds 48 bits", seen when
            # a FULL decode graph replays on an idle rank). No request rows
            # means no hash rows: fall back to the dummy-hash path below, which
            # is what an idle replica does in every other graph mode.
            and query_start_loc.numel() > 1
            # V2 hashing is slotless and needs no block table; V1 addresses
            # the slot cache through physical block-table rows.
            and (not hash_state.use_slot_cache or (block_table is not None and block_table.shape[0] > 0))
        )
        # A DP-sharded lookup is collective, so a replica that skips the hash
        # still has to reach it: it participates with no valid rows and no
        # history update (upstream's dummy_hashes branch). Shared host tables
        # and one-sided DeepEP row-sharded fetches have no per-step collectives.
        participates = hashing or (
            self.engram_hash is not None
            and not row_sharded
            and not self.engram_dp_shared_memory
            and get_engram_dp_size() > 1
        )
        # An idle DP rank can still execute a compiled gate on padded hidden
        # rows. Publish neutral packed rows and a blocked mask for that carrier.
        if direct_packed and not participates:
            output_buffers, mask_output_buffer = self._get_engram_input_buffers()
        hashes = None
        hashes_layer_first = False
        mask = torch.empty(0, dtype=torch.bool, device=device)
        layer_ids = self.local_engram_layer_ids

        layered = not skip_layerwise and getattr(self.engram_ssd_runtime, "layerwise_active", False)

        def publish_mask():
            if mask_output_buffer is not None:
                mask_output_buffer[: mask.numel()].copy_(mask)
                mask_output_buffer[mask.numel() : output_tokens].fill_(self._engram_use_packed_wkv)
            if mask_ready_event is not None and (direct_packed or not layered or hashing or participates):
                mask_ready_event.record(torch.npu.current_stream())

        if hashing:
            assert hash_state is not None
            image_token_id = config.image_token_id
            image_pad_token_id = getattr(config, "image_pad_token_id", image_token_id + 1)
            if lookback_token_ids is None:
                if not hash_state.use_slot_cache:
                    raise RuntimeError("MRV2 Engram requires device lookback_token_ids")
                lookback_token_ids = input_ids.new_full((query_start_loc.numel() - 1, hash_state.lookback_depth), -1)
            if row_sharded and isinstance(hash_state, AscendNgramHashState) and token_indices is None:
                # The TileKernels gate masks blocked tokens; the other gates mask active tokens.
                hashes_layer_first = len(layer_ids) == len(config.engram_layer_ids)
                mask = (
                    mask_output_buffer[: input_ids.shape[0]]
                    if mask_output_buffer is not None
                    else torch.empty(input_ids.shape[0], dtype=torch.bool, device=device)
                )
                hashes = hash_state(
                    input_ids,
                    positions,
                    query_start_loc,
                    None,
                    lookback_token_ids,
                    None,
                    slot_mapping,
                    block_table,
                    image_token_id=image_token_id,
                    image_pad_token_id=image_pad_token_id,
                    valid_token_count=valid_token_count,
                    mask_out=mask,
                    blocked_mask=self._engram_use_packed_wkv,
                    layer_first=hashes_layer_first,
                )
                if mask_output_buffer is not None and output_tokens is not None and output_tokens > mask.numel():
                    mask_output_buffer[mask.numel() : output_tokens].fill_(self._engram_use_packed_wkv)
                if mask_ready_event is not None:
                    mask_ready_event.record(torch.npu.current_stream())
            else:
                dead = engram_dead_mask(input_ids, image_token_id, image_pad_token_id)
                if valid_token_count is not None:
                    # FULL replay has a static token bucket. Request padding and
                    # idle DP steps must not read real table entries. This device
                    # count changes on replay; never specialize on capture dummy.
                    dead = dead | (torch.arange(input_ids.shape[0], device=device) >= valid_token_count)
                mask = dead if self._engram_use_packed_wkv else ~dead
                if token_indices is not None:
                    mask = mask.index_select(0, token_indices)
                publish_mask()
                hashes = hash_state(
                    input_ids,
                    positions,
                    query_start_loc,
                    dead,
                    lookback_token_ids,
                    engram_dead_mask(lookback_token_ids, image_token_id, image_pad_token_id),
                    slot_mapping,
                    block_table,
                )
                if token_indices is not None:
                    hashes = hashes.index_select(0, token_indices)
        elif participates:
            assert hash_state is not None
            hashes, mask = hash_state.dummy_hashes(input_ids)
            if self._engram_use_packed_wkv:
                mask = ~mask
            publish_mask()
        else:
            publish_mask()
        lookups = {}
        tables = [self.layers[layer_id].engram.embed_tokens for layer_id in layer_ids]
        if self.engram_ssd_runtime is not None:
            # Prepare SSD rows outside the graph, with the same output shape as DDR.
            layerwise_options = {"skip_layerwise": True} if skip_layerwise else {}
            if hashes is None:
                # dummy/idle 无 hash: 不触发 SSD IO, 输出固定零。
                # DP 共享模式且协议已激活: 以空行加入本轮(P0-P4),
                # 使 busy 对端的行轮次可完成(§10: idle rank 每步参加)。
                rt = self.engram_ssd_runtime
                if (rt.protocol is not None and rt.protocol.epoch_fn() >= 1
                        and not torch.npu.is_current_stream_capturing()):
                    rt.prepare_idle(**layerwise_options)
                for layer_id in config.engram_layer_ids:
                    if output_buffers is None:
                        lookups[layer_id] = torch.empty(
                            (0, tables[0].n_hash_cols * tables[0].dim),
                            dtype=torch.bfloat16, device=device)
                    else:
                        output_buffers[layer_id][:output_tokens].zero_()
                        lookups[layer_id] = output_buffers[layer_id]
                    if ready_events is not None:
                        ready_events[layer_id].record(torch.npu.current_stream())
                if layered and mask_ready_event is not None:
                    # On an idle rank this event also covers zeroing its lookup buffers.
                    mask_ready_event.record(torch.npu.current_stream())
                return lookups, mask if mask_output_buffer is None else mask_output_buffer
            rt = self.engram_ssd_runtime
            token_mask = mask if mask_output_buffer is None else None
            if layered:
                kwargs = {"output_buffers": output_buffers}
                if output_buffers is not None:
                    for target in output_buffers.values():
                        target[hashes.shape[0]:output_tokens].zero_()
                if ready_events is not None:
                    kwargs["graph_ready_events"] = ready_events
                if retire_after_gather:
                    kwargs["retire_after_gather"] = True
                prepared = rt.prepare(hashes, token_mask, **kwargs)
            else:
                prepared = rt.prepare(hashes, token_mask, **layerwise_options)
            for layer_id in config.engram_layer_ids:
                out = prepared.layer_outputs[layer_id]     # [T, part_cols, dim]
                if get_tensor_model_parallel_world_size() > 1:
                    out = tensor_model_parallel_all_gather(out, dim=1)
                rows = out.flatten(1)
                if output_buffers is None:
                    lookups[layer_id] = rows
                else:
                    target = output_buffers[layer_id]
                    if not layered:
                        target[: rows.shape[0]].copy_(rows)
                        target[rows.shape[0]:output_tokens].zero_()
                    lookups[layer_id] = target
                if ready_events is not None and not layered:
                    ready_events[layer_id].record(torch.npu.current_stream())
            return lookups, mask if mask_output_buffer is None else mask_output_buffer
        if participates:
            assert hashes is not None
            # Row-sharded EDP tables fetch remote rows directly from DeepEP;
            # the ordinary head-sharded path still gathers hashes once for all
            # local layers.
            gathered = (
                hashes if row_sharded else gather_engram_hashes(hashes, dp_shared_memory=self.engram_dp_shared_memory)
            )
            if len(layer_ids) != len(config.engram_layer_ids):
                # Hash slots remain global; the reader batches only this stage's tables.
                slots = [config.engram_layer_ids.index(layer_id) for layer_id in layer_ids]
                gathered = gathered[slots] if hashes_layer_first else gathered[:, slots]
            if edp_buffer is not None:
                indices = gathered if hashes_layer_first else gathered.permute(1, 0, 2).contiguous()
                if self._engram_use_packed_wkv:
                    count = indices.shape[1] if output_tokens is None else output_tokens
                    if direct_packed and output_buffers is None and count == indices.shape[1]:
                        fetched_packed = edp_buffer.fetch(indices, direct_packed=True)
                        lookups = dict(zip(layer_ids, fetched_packed, strict=True))
                        if ready_events is not None:
                            for i in layer_ids:
                                ready_events[i].record(torch.npu.current_stream())
                        return lookups, mask if mask_output_buffer is None else mask_output_buffer
                    if output_buffers is None:
                        output_buffers = {
                            i: allocate_mxfp8_lookup(count, table.n_hash_cols, table.dim, device)
                            for i, table in zip(layer_ids, tables, strict=True)
                        }
                    edp_buffer.fetch(
                        indices, packed_outputs=[output_buffers[i] for i in layer_ids], output_tokens=count
                    )
                    if ready_events is not None:
                        for i in layer_ids:
                            ready_events[i].record(torch.npu.current_stream())
                    return output_buffers, mask if mask_output_buffer is None else mask_output_buffer
                fetched_layers = edp_buffer.fetch(indices)
                for layer_id, values in zip(layer_ids, fetched_layers, strict=True):
                    values = values.flatten(1)
                    if output_buffers is None:
                        lookups[layer_id] = values
                    else:
                        output_buffers[layer_id][: values.shape[0]].copy_(values)
                        output_buffers[layer_id][values.shape[0] : output_tokens].zero_()
                        lookups[layer_id] = output_buffers[layer_id]
                    if ready_events is not None:
                        ready_events[layer_id].record(torch.npu.current_stream())
                return lookups, mask if mask_output_buffer is None else mask_output_buffer
            cpu_hashes = None
            batch_values = None
            reader = getattr(self, "_engram_remote_reader", None)
            if reader is not None:
                layout = (tables[0].head_start, tables[0].part_n_hash_cols)
                if any(
                    getattr(table, "_remote_reader", None) is not reader
                    or (table.head_start, table.part_n_hash_cols) != layout
                    for table in tables
                ):
                    raise ValueError("Shared remote Engram layers require one uniform reader/head layout")
                cpu_hashes = reader.copy_hashes(gathered, *layout)
                direct = output_buffers is not None and tables[0].dp_size == 1 and tables[0].tp_size == 1
                if not direct:
                    batch_values = reader.lookup_layers(tables, gathered, cpu_hashes)
            for slot, (layer_id, table) in enumerate(zip(layer_ids, tables)):
                lookup_options = {} if cpu_hashes is None else {"cpu_ids": cpu_hashes[:, slot]}
                direct = output_buffers is not None and table.dp_size == 1 and table.tp_size == 1
                if direct:
                    target = output_buffers[layer_id]
                    count = hashes.shape[0]
                    table.lookup(
                        gathered[:, slot].contiguous(),
                        target[:count].view(count, table.n_hash_cols, table.dim),
                        **lookup_options,
                    )
                    target[count:output_tokens].zero_()
                    lookups[layer_id] = target
                else:
                    if batch_values is not None:
                        lookup_options["local_values"] = batch_values[slot]
                    values = table.embed_gathered(gathered[:, slot], hashes.shape[0], **lookup_options).flatten(1)
                    if output_buffers is None:
                        lookups[layer_id] = values
                    else:
                        output_buffers[layer_id][: values.shape[0]].copy_(values)
                        output_buffers[layer_id][values.shape[0] : output_tokens].zero_()
                        lookups[layer_id] = output_buffers[layer_id]
                if ready_events is not None:
                    # Rows include DP AllToAll, TP head gather and padding.
                    ready_events[layer_id].record(torch.npu.current_stream())
        else:
            for layer_id, table in zip(layer_ids, tables):
                if self._engram_use_packed_wkv:
                    if output_buffers is None:
                        lookups[layer_id] = allocate_mxfp8_lookup(0, table.n_hash_cols, table.dim, device)
                    else:
                        data, scales = output_buffers[layer_id]
                        data[:output_tokens].view(torch.uint8).zero_()
                        scales[:output_tokens].fill_(127)
                        lookups[layer_id] = output_buffers[layer_id]
                elif output_buffers is None:
                    lookups[layer_id] = torch.empty(
                        (0, table.n_hash_cols * table.dim),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                else:
                    output_buffers[layer_id][:output_tokens].zero_()
                    lookups[layer_id] = output_buffers[layer_id]
                if ready_events is not None:
                    ready_events[layer_id].record(torch.npu.current_stream())
        return lookups, mask if mask_output_buffer is None else mask_output_buffer

    def _can_overlap_engram_preparation(self) -> bool:
        """Preparation runs outside capture; consumers support eager and FULL."""
        if not self.has_engram or not self._engram_overlap_enabled:
            return False
        if getattr(self, "engram_ssd_runtime", None) is not None:
            # The SSD runtime owns its own preparation and retirement streams.
            return False
        if not is_forward_context_available():
            return True
        context = get_forward_context()
        return getattr(context, "cudagraph_runtime_mode", CUDAGraphMode.NONE) in (
            CUDAGraphMode.NONE,
            CUDAGraphMode.FULL,
        )

    def can_capture_engram_producer(self) -> bool:
        """Capture supported MRV2 slotless lookup paths inside the graph."""
        return (
            self.has_engram
            and getattr(self, "_engram_remote_reader", None) is None
            and (self._engram_overlap_enabled or self._engram_edp_buffer is not None)
            and self.engram_ssd_runtime is None
            and self.engram_hash is not None
            and not self.engram_hash.use_slot_cache
            and not self.use_sequence_parallel
            and get_pp_group().world_size == 1
            and all(
                (table.dp_size == 1 and (table.tp_size == 1 or self.engram_offload_pool is not None))
                or (
                    table.tp_size == 1
                    and self._engram_edp_buffer is not None
                    and getattr(table, "edp_row_sharded", False)
                )
                for table in (self.layers[layer].engram.embed_tokens for layer in self.local_engram_layer_ids)
            )
        )

    @contextmanager
    def captured_engram_inputs(self, input_ids, positions, lookback_token_ids, query_start_loc, valid_token_count):
        """Capture producer (and optional overlap stream) inside the same graph.

        When ``_engram_overlap_enabled`` is False (single-stream, DeepInfer
        style), hashing and lookup execute sequentially on the main stream with
        no auxiliary stream or events; packed row-sharded MXFP8 consumes the
        DeepEP receive views directly without a staging copy.
        """
        num_tokens = positions.shape[0]
        if num_tokens > self._engram_max_tokens:
            raise ValueError("Engram token count exceeds the output buffer capacity")
        if not self._engram_overlap_enabled:
            if self._engram_edp_buffer is not None and self._engram_use_packed_wkv:
                lookups, mask = self.prepare_engram(
                    input_ids,
                    positions,
                    lookback_token_ids,
                    query_start_loc,
                    output_tokens=num_tokens,
                    valid_token_count=valid_token_count,
                    direct_packed=True,
                )
                yield {
                    "engram_lookups": lookups,
                    "engram_mask": mask,
                }
                return
            buffers, mask_buffer = self._get_engram_input_buffers()
            self.prepare_engram(
                input_ids,
                positions,
                lookback_token_ids,
                query_start_loc,
                output_buffers=buffers,
                output_tokens=num_tokens,
                mask_output_buffer=mask_buffer,
                valid_token_count=valid_token_count,
            )
            yield {
                "engram_lookups": buffers,
                "engram_mask": mask_buffer,
            }
            return
        buffers, mask_buffer = self._get_engram_input_buffers()
        if self._engram_capture_stream is None:
            self._engram_capture_stream = torch.npu.Stream(device=positions.device)
            self._engram_capture_events = (
                torch.npu.Event(),
                {layer: torch.npu.Event() for layer in self.local_engram_layer_ids},
            )
        assert self._engram_capture_events is not None
        mask_ready, events = self._engram_capture_events
        try:
            self._start_captured_engram(input_ids, positions, lookback_token_ids, query_start_loc, valid_token_count)
            yield {
                "engram_lookups": buffers,
                "engram_mask": mask_buffer,
                "engram_pending": events,
                "engram_mask_ready_event": mask_ready,
            }
        finally:
            self._join_captured_engram_stream(self._engram_capture_stream)

    @eager_break_during_capture
    def _start_captured_engram(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        valid_token_count: torch.Tensor,
    ) -> None:
        # Runner-owned input storage and model-owned output storage outlive replay.
        # Lookup intermediates are allocated and consumed on the auxiliary stream.
        buffers, mask_buffer = self._get_engram_input_buffers()
        stream = self._engram_capture_stream
        assert stream is not None and self._engram_capture_events is not None
        mask_ready, events = self._engram_capture_events
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            self.prepare_engram(
                input_ids,
                positions,
                lookback_token_ids,
                query_start_loc,
                output_buffers=buffers,
                ready_events=events,
                output_tokens=positions.shape[0],
                mask_output_buffer=mask_buffer,
                mask_ready_event=mask_ready,
                valid_token_count=valid_token_count,
            )

    @staticmethod
    @eager_break_during_capture
    def _join_captured_engram_stream(stream: torch.npu.Stream) -> None:
        torch.npu.current_stream().wait_stream(stream)

    def retire_engram_lookups(self, *, reset_events=False):
        """Join preparation before input reuse, including skipped consumers."""
        if self.engram_ssd_runtime is not None:
            # gather 完成确认后释放租约; 失败(消费者状态不明)由 runtime poison。
            self.engram_ssd_runtime.finish_execution(failed=reset_events)
        if self.has_engram:
            main = torch.npu.current_stream()
            if self._engram_prepare_stream is not None:
                main.wait_stream(self._engram_prepare_stream)
            if reset_events:
                # A failed forward may skip a captured wait/reset. Clear old
                # records after joining, before the next producer reuses them.
                for mask_ready, events in self._engram_graph_events.values():
                    for event in (mask_ready, *events.values()):
                        event.reset(main)

    def _get_engram_input_buffers(self):
        """Persistent capacity-sized lookup/mask buffers shared by all runs."""
        if self._engram_input_buffers is None:
            capacity = self._engram_max_tokens
            device = self.engram_rotation.device
            buffers = {}
            for layer in self.local_engram_layer_ids:
                table = self.layers[layer].engram.embed_tokens
                if self._engram_use_packed_wkv:
                    buffers[layer] = allocate_mxfp8_lookup(capacity, table.n_hash_cols, table.dim, device)
                else:
                    buffers[layer] = torch.zeros(
                        (capacity, table.n_hash_cols * table.dim), dtype=torch.bfloat16, device=device
                    )
            self._engram_input_buffers = buffers, torch.zeros(capacity, dtype=torch.bool, device=device)
        return self._engram_input_buffers

    def _get_engram_external_events(self, key, *, prime):
        """ExternalEvent pair for one FULL graph capture, keyed per graph.

        V1 keys by the forward context's batch descriptor; V2 preparation runs
        outside any forward context and keys by the padded token count (the
        FULL graph bucket). Both consume the same registry.
        """
        events = self._engram_graph_events.get(key)
        if events is None:
            events = (
                torch.npu.ExternalEvent(),
                {layer: torch.npu.ExternalEvent() for layer in self.local_engram_layer_ids},
            )
            self._engram_graph_events[key] = events
        if prime:
            # Capture/warmup has no producer. Seed every wait/reset pair; real
            # steps record after writing the same buffers.
            for event in (events[0], *events[1].values()):
                event.record(torch.npu.current_stream())
        return events

    def prime_engram_v2_graph_inputs(self, padded_tokens):
        """Capture-time binding for the V2 runner (outside any forward context).

        The runtime graph mode is unknown at dummy preparation, so FULL buckets
        get primed ExternalEvents; non-FULL consumers rely on the forward's
        guard to skip captured waits. The returned buffers keep fixed addresses
        across capture and replay.
        """
        if not self.has_engram:
            return {}
        buffers, mask_buffer = self._get_engram_input_buffers()
        result: dict[str, Any] = {"engram_lookups": buffers, "engram_mask": mask_buffer}
        layerwise_graph = getattr(self, "_engram_layerwise_decode_graph", False)
        if self._engram_overlap_enabled or layerwise_graph or getattr(self.engram_ssd_runtime, "layerwise_overlap", False):
            # A captured wait can consume a stale priming signal on the first
            # replay. SSD records its ExternalEvents only when data is ready.
            mask_ready, events = self._get_engram_external_events(padded_tokens, prime=not layerwise_graph)
            result.update(engram_pending=events, engram_mask_ready_event=mask_ready, engram_graph_events=True)
        return result

    def prepare_engram_inputs(
        self,
        input_ids,
        positions,
        padded_tokens=None,
        lookback_token_ids=None,
        query_start_loc=None,
        slot_mapping=None,
        block_table=None,
        *,
        token_indices=None,
        force_dummy=False,
        cg_mode=None,
        prefill_key=None,
        prefill_next=None,
    ):
        """Prepare fixed rows on main or publish them from one auxiliary stream.

        Dispatch keys off the forward context: the V1 runner calls this inside
        the forward, so capture (already done by
        ``prepare_engram_graph_inputs``) and the overlap check read the
        context. The V2 state defers lookup until the forward context exists and
        passes ``cg_mode`` explicitly: FULL steps reuse bucket-keyed ExternalEvents,
        NONE steps get per-step plain events, unknown/other modes stay
        synchronous because compiled regions must not trace stream control
        ops. ``slot_mapping``/``block_table`` stay ``None`` under the V2
        runner, whose hashing is slotless.
        """
        if not self.has_engram:
            return {"engram_lookups": {}, "engram_mask": self.engram_rotation.new_empty(0, dtype=torch.bool)}
        runtime = getattr(self, "engram_ssd_runtime", None)
        if getattr(runtime, "prefill_lookahead", False):
            prefetched = runtime.take_prefill(prefill_key)
            if prefetched is not None:
                self._queue_engram_prefill(prefill_next, positions.device)
                return prefetched
        num_tokens = positions.shape[0] if token_indices is None else token_indices.numel()
        output_tokens = num_tokens if padded_tokens is None else padded_tokens
        if not num_tokens <= output_tokens <= self._engram_max_tokens:
            raise ValueError("Engram token count exceeds the output buffer capacity")
        if cg_mode is None and is_forward_context_available():
            # V1: the context decided above (capture registered ExternalEvents
            # under the batch descriptor).
            overlap = self._can_overlap_engram_preparation()
        else:
            # V2 passes the step mode explicitly and retains capture bucket
            # event keys after entering the forward context. None
            # means unknown, which stays synchronous.
            overlap = cg_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL) and self._engram_overlap_enabled
        if (
            not overlap
            and cg_mode == CUDAGraphMode.NONE
            and self._engram_edp_buffer is not None
            and self._engram_use_packed_wkv
            and num_tokens == output_tokens
        ):
            lookups, mask = self.prepare_engram(
                input_ids,
                positions,
                lookback_token_ids,
                query_start_loc,
                slot_mapping,
                block_table,
                token_indices=token_indices,
                force_dummy=force_dummy,
                output_tokens=output_tokens,
                direct_packed=True,
            )
            return {"engram_lookups": lookups, "engram_mask": mask}
        graph_inputs = self.prepare_engram_graph_inputs(padded_tokens, prime=False)
        if not graph_inputs["engram_lookups"]:
            return graph_inputs
        # Non-FULL steps can enter the compiled model without graph events.
        skip_layerwise = (getattr(self, "_engram_layerwise_decode_graph", False)
                          and cg_mode != CUDAGraphMode.FULL)
        overlap = overlap and not skip_layerwise
        layered = not skip_layerwise and getattr(runtime, "layerwise_active", False)
        layerwise_full = cg_mode == CUDAGraphMode.FULL and getattr(runtime, "layerwise_overlap", False)
        if cg_mode == CUDAGraphMode.FULL and (overlap or layerwise_full):
            # The capture and every replay must refer to the same events.
            overlap = True
            mask_ready, events = self._get_engram_external_events(output_tokens, prime=False)
            graph_inputs.update(engram_pending=events, engram_mask_ready_event=mask_ready, engram_graph_events=True)
        if layered and "engram_pending" not in graph_inputs:
            overlap = True
            # Eager consumes the eventual per-layer events through Python.
            graph_inputs["engram_mask_ready_event"] = torch.npu.Event()
        elif overlap and "engram_pending" not in graph_inputs:
            graph_inputs.update(
                engram_pending={layer: torch.npu.Event() for layer in self.local_engram_layer_ids},
                engram_mask_ready_event=torch.npu.Event(),
            )
        prepare = partial(
            self.prepare_engram,
            input_ids,
            positions,
            lookback_token_ids,
            query_start_loc,
            slot_mapping,
            block_table,
            token_indices=token_indices,
            force_dummy=force_dummy,
            output_buffers=graph_inputs["engram_lookups"],
            ready_events=graph_inputs.get("engram_pending"),
            output_tokens=output_tokens,
            mask_output_buffer=graph_inputs["engram_mask"],
            mask_ready_event=graph_inputs.get("engram_mask_ready_event"),
            **({"retire_after_gather": True} if prefill_next is not None else {}),
            **({"skip_layerwise": True} if skip_layerwise else {}),
        )
        if not overlap:
            prepare()
            return graph_inputs

        main = torch.npu.current_stream()
        if self._engram_prepare_stream is None:
            self._engram_prepare_stream = torch.npu.Stream(device=positions.device)
        stream = self._engram_prepare_stream
        # Input updates and the previous forward's buffer reads precede reuse.
        # Keep the hash, lookup and existing DP/TP collectives on one producer.
        stream.wait_stream(main)
        try:
            for tensor in (
                input_ids,
                positions,
                lookback_token_ids,
                query_start_loc,
                slot_mapping,
                block_table,
                token_indices,
            ):
                if isinstance(tensor, torch.Tensor) and tensor.device.type == "npu":
                    tensor.record_stream(stream)
            for lookup in graph_inputs["engram_lookups"].values():
                for tensor in lookup if isinstance(lookup, tuple) else (lookup,):
                    tensor.record_stream(stream)
            graph_inputs["engram_mask"].record_stream(stream)
            with torch.npu.stream(stream):
                prepare()
            self._queue_engram_prefill(prefill_next, positions.device)
        except Exception:
            self.retire_engram_lookups(reset_events=True)
            raise
        return graph_inputs

    def _queue_engram_prefill(self, chunk, device) -> None:
        if chunk is None:
            return
        # Record the input dependency now; waiting on the main stream from the
        # background thread later could include the forward waiting for us.
        inputs_ready = torch.npu.Event()
        inputs_ready.record(torch.npu.current_stream())
        self.engram_ssd_runtime.defer_prefill(partial(
            self._stage_engram_prefill, chunk, device, inputs_ready,
        ))

    def _stage_engram_prefill(self, chunk, device, inputs_ready) -> None:
        runtime = self.engram_ssd_runtime
        stream = self._engram_prepare_stream
        try:
            with torch.inference_mode(), torch.npu.device(device), torch.npu.stream(stream):
                stream.wait_event(inputs_ready)
                _, _, start, end = chunk.key
                history = chunk.token_history
                inputs = history[start:end]
                positions = torch.arange(start, end, dtype=torch.int64, device=device)
                boundaries = torch.arange(2, dtype=torch.int32, device=device) * (end - start)
                offsets = torch.arange(1, self.engram_hash.lookback_depth + 1, device=device)
                indices = start - offsets
                lookback = history.index_select(0, indices.clamp_min(0)).masked_fill(indices < 0, -1).unsqueeze(0)
                indices = torch.cat([
                    torch.arange(part.start, part.stop, device=device) for part in chunk.segments
                ]) if chunk.segments else positions[:0]
                image_token = self.config.image_token_id
                image_pad = getattr(self.config, "image_pad_token_id", image_token + 1)
                dead = engram_dead_mask(inputs, image_token, image_pad)
                hashes = self.engram_hash(
                    inputs, positions, boundaries, dead, lookback,
                    engram_dead_mask(lookback, image_token, image_pad), None, None,
                )
                runtime.queue_prefill(
                    chunk.key, hashes.index_select(0, indices), (~dead).index_select(0, indices),
                    chunk.padded_tokens, stream,
                )
        except Exception:
            logger.exception("Failed to stage Engram SSD prefill lookahead")
            with torch.npu.device(device):
                stream.synchronize()
            runtime.queue_failed_prefill(chunk.key)

    def prepare_engram_graph_inputs(self, padded_tokens=None, *, prime=True):
        """Capture fixed-address buffers without CPU history or routing work."""
        if not self.has_engram:
            return {"engram_lookups": {}, "engram_mask": self.engram_rotation.new_empty(0, dtype=torch.bool)}
        if padded_tokens is not None and not padded_tokens <= self._engram_max_tokens:
            raise ValueError("Engram token count exceeds the output buffer capacity")
        buffers, mask_buffer = self._get_engram_input_buffers()
        result = {"engram_lookups": buffers, "engram_mask": mask_buffer}
        if self._can_overlap_engram_preparation() and is_forward_context_available():
            context = get_forward_context()
            if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
                mask_ready, events = self._get_engram_external_events(context.batch_descriptor, prime=prime)
                result.update(engram_pending=events, engram_mask_ready_event=mask_ready, engram_graph_events=True)
        return result

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors,
        inputs_embeds=None,
        engram_lookups=None,
        engram_mask=None,
        engram_pending=None,
        engram_graph_events=False,
        lookback_token_ids=None,
        engram_mask_ready_event=None,
        engram_graph_capturing=False,
    ):
        use_sequence_parallel = getattr(self, "use_sequence_parallel", False)
        pp_group = get_pp_group()
        full_num_tokens = positions.shape[0]
        if pp_group.is_first_rank:
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            pre_mix = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            pre_mix = intermediate_tensors["pre_mix"]
        if engram_lookups is None:
            lookups, token_mask = self.prepare_engram(input_ids, positions, lookback_token_ids=lookback_token_ids)
        else:
            lookups, token_mask = engram_lookups, engram_mask
        self.shared_attention_state.reset()
        cache_transport = getattr(self, "pp_cache_transport", None)
        if cache_transport is not None:
            cache_transport.receive(intermediate_tensors, full_num_tokens)
        # FULL decode may record waits while runtime mode is NONE.
        if engram_graph_events and not (
            engram_graph_capturing
            or (is_forward_context_available()
                and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL)
        ):
            engram_pending = None
            engram_graph_events = False
            engram_mask_ready_event = None
        if use_sequence_parallel and engram_mask_ready_event is not None:
            AscendParallelEngramEmbedding.wait_lookup(engram_mask_ready_event, external=engram_graph_events)
            engram_mask_ready_event = None
        # Slice capacity-sized graph buffers before SP splits the token axis.
        token_mask = token_mask[:full_num_tokens]
        if use_sequence_parallel:
            lookups = {layer_idx: lookup[:full_num_tokens] for layer_idx, lookup in lookups.items()}
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding,
                    hidden_states,
                )
            hidden_states = sp_shard(hidden_states)
            if pre_mix is not None:
                pre_mix = sp_shard(pre_mix)
            if input_ids is not None:
                input_ids = sp_shard(input_ids)
            token_mask = sp_shard(token_mask)
        if pp_group.is_first_rank:
            hidden_states = hidden_states.unsqueeze(1).repeat(1, self.hc_mult, 1)
            pre_mix = hidden_states.new_zeros(hidden_states.shape[0], self.hc_mult, dtype=torch.float32)
            pre_mix[:, 0] = 1.0
        last_layer = None
        image_token_mask = prepare_mega_gate_image_mask(input_ids, self.config) if input_ids is not None else None
        mhc_state = DecoderMHCState(image_token_mask=image_token_mask)
        fusion_end = self.end_layer if self.decoder_replay_layers is None else self.decoder_replay_start
        aux_hidden_states = get_pp_transport_tensors(intermediate_tensors, PPTransportDataType.AUX_HIDDEN_STATES)
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            if self.decoder_replay_layers is not None and layer.layer_idx == self.decoder_replay_start:
                assert self.decoder_replay_layer_name is not None
                num_late_aux = sum(
                    self.decoder_replay_start <= layer_idx < self.end_layer
                    for layer_idx in self.aux_hidden_state_layers
                )
                replay_outputs = torch.ops.vllm.dsv41_decoder_replay_forward(
                    hidden_states,
                    pre_mix,
                    positions,
                    input_ids,
                    num_late_aux,
                    self.decoder_replay_layer_name,
                    image_token_mask,
                )
                hidden_states, pre_mix, *late_aux = replay_outputs
                aux_hidden_states.extend(late_aux)
                last_layer = self.layers[self.end_layer - 1]
                break
            last_layer = layer
            # Checkpoint IDs are zero-based. Capture the residual entering
            # the selected layer, before its Engram and attention updates.
            if layer.layer_idx in self.aux_hidden_state_layers:
                aux_hidden_state = hidden_states.mean(dim=1)
                if use_sequence_parallel:
                    aux_hidden_state = sp_all_gather(aux_hidden_state)[:full_num_tokens]
                aux_hidden_states.append(aux_hidden_state)
            if layer.engram is not None and token_mask.numel():
                # Without SP the earlier mask slices are views. Delay the wait
                # until the first actual consumer so early layers can overlap
                # hash/lookup production, rather than blocking at graph entry.
                if engram_mask_ready_event is not None:
                    AscendParallelEngramEmbedding.wait_lookup(engram_mask_ready_event, external=engram_graph_events)
                    engram_mask_ready_event = None
                if engram_pending is not None and layer.layer_idx in engram_pending:
                    AscendParallelEngramEmbedding.wait_lookup(
                        engram_pending[layer.layer_idx],
                        external=engram_graph_events,
                    )
                n = hidden_states.shape[0]
                # Graph captures keep lookup buffers at static capacity; the
                # model's actual token dimension remains scheduler-dynamic.
                # SP can copy rows, so shard only after this table is ready.
                rt = getattr(self, "engram_ssd_runtime", None)
                if (not getattr(self, "_engram_layerwise_decode_graph", False)
                        and not engram_graph_events
                        and getattr(rt, "layerwise_active", False)):
                    rt.consume_layer(layer.layer_idx)
                lookup = lookups[layer.layer_idx]
                if use_sequence_parallel:
                    lookup = sp_shard(lookup)
                active_mask = token_mask[:n]
                if isinstance(lookup, tuple):
                    hidden_states = layer.engram(hidden_states, (lookup[0][:n], lookup[1][:n]), active_mask, None)
                else:
                    hidden_states[:n] = layer.engram(
                        hidden_states[:n],
                        lookup[:n],
                        active_mask,
                        self.engram_rotation if self.engram_rotated else None,
                    )
            next_idx = layer.layer_idx + 1
            next_layer = self.layers[next_idx] if next_idx < fusion_end else None
            hidden_states, pre_mix = layer(
                positions, hidden_states, pre_mix, None, input_ids=input_ids, next_layer=next_layer, mhc_state=mhc_state
            )
        self.shared_attention_state.reset()
        if not pp_group.is_last_rank:
            if use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
            intermediate = add_pp_transport_tensors(
                IntermediateTensors({"hidden_states": hidden_states, "pre_mix": pre_mix}),
                PPTransportDataType.AUX_HIDDEN_STATES,
                aux_hidden_states,
            )
            if cache_transport is not None:
                cache_transport.send(intermediate, full_num_tokens)
            return intermediate
        assert last_layer is not None, "Hyper-connection collapse requires at least one decoder layer"
        # MTP needs full HC states
        if self._mtp_hidden_buffer is not None:
            if use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
            num_tokens = hidden_states.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        hidden_states = last_layer.hc_collapse(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        if use_sequence_parallel and self._mtp_hidden_buffer is None:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _run_replay_layers(self, hidden_states, pre_mix, positions, input_ids, image_token_mask=None):
        aux = []
        mhc_state = DecoderMHCState(image_token_mask=image_token_mask)
        for layer_idx in range(self.decoder_replay_start, self.end_layer):
            layer = self.layers[layer_idx]
            if layer.layer_idx in self.aux_hidden_state_layers:
                residual = hidden_states.mean(dim=1)
                if self.use_sequence_parallel:
                    residual = sp_all_gather(residual)[: positions.shape[0]]
                aux.append(residual)
            next_idx = layer_idx + 1
            next_layer = self.layers[next_idx] if next_idx < self.end_layer else None
            hidden_states, pre_mix = layer(
                positions, hidden_states, pre_mix, None, input_ids=input_ids, next_layer=next_layer, mhc_state=mhc_state
            )
        return hidden_states, pre_mix, *aux


class AscendDeepseekV41LLMForCausalLM(nn.Module, DeepseekV41MixtureOfExperts, SupportsPP, SupportsLoRA, SupportsEagle3):
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    model_cls = DeepseekV41Model

    hf_to_vllm_mapper = WeightsMapper(
        # Checkpoints omit the top-level ``model.`` prefix.
        orig_to_new_regex={
            re.compile(r"^(?!model)"): "model.",
            # Engram scales land on ``weight_scale_inv`` rather than the generic
            # weight_scale produced by the suffix rule below.
            re.compile(r"\.engram\.embed\.scale$"): ".engram.embed.weight_scale_inv",
        },
        # Checkpoint experts use ``ffn`` with ``w1/w2/w3``; the runtime uses
        # ``mlp`` with ``gate/down/up``.
        orig_to_new_substr={
            ".w1.": ".gate_proj.",
            ".w2.": ".down_proj.",
            ".w3.": ".up_proj.",
            "embed.": "embed_tokens.",
            ".attn.": ".self_attn.",
            ".ffn.": ".mlp.",
            ".ffn_norm.": ".post_attention_layernorm.",
            ".attn_norm.": ".input_layernorm.",
        },
        orig_to_new_prefix={
            "model.head.": "lm_head.",
            "model.lm_head.": "lm_head.",
        },
        orig_to_new_suffix={".scale": ".weight_scale"},
    )

    def close_shared_engram(self) -> None:
        edp_buffer = getattr(self.model, "_engram_edp_buffer", None)
        if edp_buffer is not None:
            edp_buffer.close()
            self.model._engram_edp_buffer = None
        reader = getattr(self.model, "_engram_remote_reader", None)
        if reader is not None:
            reader.close()
        pool = self.model.engram_offload_pool
        if pool is not None:
            pool.close()
            for layer_id in self.model.local_engram_layer_ids:
                table = self.model.layers[layer_id].engram.embed_tokens
                table._offload_pool = None
                table.weight = None
                table.weight_scale_inv = None
            self.model.engram_offload_pool = None
        runtime = getattr(self.model, "engram_ssd_runtime", None)
        if runtime is not None:
            runtime.close()

    def process_weights_after_loading(self) -> None:
        self.model.process_weights_after_loading()

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return self.filter_unused_checkpoint_weights and any(
            name.endswith(f"layers.{layer}.engram.embed.{suffix}")
            for layer in self.config.engram_layer_ids
            for suffix in ("weight", "scale")
        )

    @close_engram_on_init_failure(("model", "engram_ssd_runtime"))
    @close_engram_on_init_failure(("model", "_engram_remote_reader"), ("model", "engram_offload_pool"))
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = normalize_deepseek_v41_config(vllm_config.model_config.hf_config)
        quant_config = vllm_config.quant_config
        self.config = config
        self.use_flashmla = vllm_config.attention_config.backend is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41
        self.quant_config = quant_config
        shared_config = get_ascend_config().shared_engram
        self.filter_unused_checkpoint_weights = isinstance(
            shared_config, SharedEngramConfig
        ) and shared_config.backend in ("a2", "a5")
        # A5's packaged cache operators are qualified for eager prefill and
        # full-graph decode. Runtime NONE must bypass the compiled model rather
        # than entering a piecewise torch.compile path.
        self.requires_uncompiled_fallback = DeviceOperator.get_dsv41_packed_cache_ops() is not None

        self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        with ExitStack() as rollback:
            for module in self.model.modules():
                if getattr(module, "_shared_pool_client", None) is not None:
                    rollback.callback(rollback_shared_engram, module.close_host_offload)
            if get_pp_group().is_last_rank:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
                from vllm_ascend.models.deepseek_v41.deepgemm_lmhead import configure_deepgemm_lmhead

                configure_deepgemm_lmhead(self.lm_head, vllm_config)
            else:
                self.lm_head = PPMissingLayer()
            self.logits_processor = LogitsProcessor(config.vocab_size)
            self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
            # Set MoE hyperparameters
            self.num_moe_layers = self.config.num_hidden_layers
            self.set_moe_parameters()
            from vllm_ascend.ascend_forward_context import MoECommType
            from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method

            self.moe_comm_methods = {kind: get_moe_comm_method(kind) for kind in MoECommType}

            rollback.pop_all()

    requires_raw_input_tokens = True
    _DEFERRED_WEIGHT_MARKERS: tuple[str, ...] = ()
    _DEFERRED_WEIGHT_PREFIXES = ("aligner.", "vision.", "image_", "mtp.")

    def prepare_engram_inputs(
        self,
        input_ids,
        positions,
        padded_tokens=None,
        lookback_token_ids=None,
        query_start_loc=None,
        slot_mapping=None,
        block_table=None,
        *,
        token_indices=None,
        force_dummy=False,
        cg_mode=None,
        **prefill_options,
    ):
        return self.model.prepare_engram_inputs(
            input_ids,
            positions,
            padded_tokens,
            lookback_token_ids,
            query_start_loc,
            slot_mapping,
            block_table,
            token_indices=token_indices,
            force_dummy=force_dummy,
            cg_mode=cg_mode,
            **prefill_options,
        )

    def prepare_engram_graph_inputs(self, padded_tokens=None):
        return self.model.prepare_engram_graph_inputs(padded_tokens)

    def prime_engram_v2_graph_inputs(self, padded_tokens):
        return self.model.prime_engram_v2_graph_inputs(padded_tokens)

    def retire_engram_lookups(self, *, reset_events=False):
        self.model.retire_engram_lookups(reset_events=reset_events)

    @property
    def engram_prefill_lookahead(self) -> bool:
        return getattr(self.model.engram_ssd_runtime, "prefill_lookahead", False)

    def get_model_state_cls(self):
        """V2 runner states read token_lookback_depth and drive engram inputs."""
        from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState

        return EngramModelState

    @property
    def supports_engram_graph_producer(self) -> bool:
        return self.model.can_capture_engram_producer()

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        engram_lookups=None,
        engram_mask=None,
        engram_pending=None,
        engram_graph_events=False,
        lookback_token_ids=None,
        engram_mask_ready_event=None,
        engram_query_start_loc=None,
        engram_valid_token_count=None,
    ):
        if self.use_flashmla:
            self.model.shared_attention_state.begin_flashmla_forward()
        if engram_query_start_loc is not None:
            with self.model.captured_engram_inputs(
                input_ids, positions, lookback_token_ids, engram_query_start_loc, engram_valid_token_count
            ) as graph_inputs:
                return self.model(
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    lookback_token_ids=lookback_token_ids,
                    **graph_inputs,
                )
        # Detect physical capture outside the compiled backbone. MRV2's
        # uncaptured warmup also passes the persistent event objects.
        engram_graph_capturing = (
            engram_graph_events
            and getattr(self.model, "_engram_layerwise_decode_graph", False)
            and torch.npu.is_current_stream_capturing()
        )
        # The AOT backbone was compiled during warmup without stream waits.
        # Record these waits with the actual FULL graph.
        backbone_forward = self.model.forward if engram_graph_capturing else self.model
        return backbone_forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            engram_lookups=engram_lookups,
            engram_mask=engram_mask,
            engram_pending=engram_pending,
            engram_graph_events=engram_graph_events,
            lookback_token_ids=lookback_token_ids,
            engram_mask_ready_event=engram_mask_ready_event,
            engram_graph_capturing=engram_graph_capturing,
        )

    @property
    def decoder_replay_layers(self):
        return self.model.decoder_replay_layers

    @property
    def token_lookback_depth(self) -> int:
        """Tokens before a chunk start the engram hash needs; the runner passes
        them as ``lookback_token_ids``."""
        engram_hash = self.model.engram_hash
        return engram_hash.lookback_depth if engram_hash is not None else 0

    @classmethod
    def _is_milestone_weight(cls, name):
        return not name.startswith(cls._DEFERRED_WEIGHT_PREFIXES) and not any(
            marker in name for marker in cls._DEFERRED_WEIGHT_MARKERS
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if not self.model.has_engram:
            return self._load_model_weights((name, tensor) for name, tensor in weights if ".engram." not in name)
        try:
            loaded = self._load_model_weights(
                (name, tensor) for name, tensor in weights if self._is_milestone_weight(name)
            )
        except EngramSharedLoadError as load_error:
            # Every rank in the sharing group observed the error before this
            # path; release all of that group's preallocated tables together.
            _rollback_local_engram_tables(self, load_error)
            raise
        if self.model.engram_ssd_runtime is not None:
            from vllm_ascend.model_loader.engram_ssd_loader import (
                assert_external_tables_complete,
            )

            assert_external_tables_complete(
                self.model.engram_root,
                list(self.model.config.engram_layer_ids))
        return loaded

    def set_moe_parameters(self):
        self.expert_weights = []

        self.num_expert_groups = getattr(self.config, "n_group", 1)

        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue

            if isinstance(layer.mlp, DeepseekV41MoE):
                # Pick last one layer since the first ones may be dense layers.
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return fused_moe_make_expert_params_mapping(
            self.model,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts
            + (self.config.n_shared_experts if getattr(get_ascend_config(), "mix_placement", False) else 0),
            num_redundant_experts=0,
        )

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        """Pre-hc_head residual stream buffer (max_num_batched_tokens,
        hc_mult * hidden_size) for the MTP draft model. Populated by
        forward(); valid after each target step."""
        return getattr(self.model, "_mtp_hidden_buffer", None)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Select zero-based target layer inputs, using checkpoint IDs as-is."""
        self.model._set_aux_hidden_state_layers(layers)

    def _load_model_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        fuse_shared_experts = getattr(get_ascend_config(), "mix_placement", False)
        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self.model,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + (self.config.n_shared_experts if fuse_shared_experts else 0),
            num_redundant_experts=self.num_redundant_experts,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        # Attention heads per rank
        heads_per_rank = self.config.num_attention_heads // tp_size
        head_start = tp_rank * heads_per_rank

        for name, loaded_weight in weights:
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model

            # TODO:
            if not name.startswith("model"):
                name = f"model.{name}"

            if ".w1." in name:
                name = name.replace(".w1.", ".gate_proj.")
            if ".w2." in name:
                name = name.replace(".w2.", ".down_proj.")
            if ".w3." in name:
                name = name.replace(".w3.", ".up_proj.")

            if "model.head." in name and "model.lm_head." not in name:
                name = name.replace("model.head.", "lm_head.")
            if "model.lm_head." in name:
                name = name.replace("model.lm_head.", "lm_head.")
            if name.endswith(".engram.embed.scale"):
                name = name.removesuffix(".scale") + ".weight_scale_inv"
            if "embed." in name and "embed_token." not in name:
                name = name.replace("embed.", "embed_tokens.")
            if "attn" in name and "self_attn" not in name:
                name = name.replace(".attn.", ".self_attn.")
            if ".ffn." in name:
                name = name.replace(".ffn.", ".mlp.")
            if ".ffn_norm." in name:
                name = name.replace(".ffn_norm.", ".post_attention_layernorm.")
            if ".attn_norm." in name:
                name = name.replace(".attn_norm.", ".input_layernorm.")
            if name.endswith(".scale"):
                name = name.replace(".scale", ".weight_scale")

            if "rotary_emb.inv_freq" in name:
                continue
            if ".gate.bias_vl" in name:
                # The parameter keeps the checkpoint name on Ascend. It is
                # passed to the hash router as its vision-only correction
                # bias, while text rows continue to use tid2eid.
                pass
            elif ".gate.bias" in name:
                name = name.replace(".gate.bias", ".gate.e_score_correction_bias")

            # Hash-router layers route text tokens through ``tid2eid`` and keep
            # ``e_score_correction_bias`` unset, but the checkpoint still ships
            # a router bias for them. Skip it instead of raising a KeyError.
            if name.endswith(".gate.e_score_correction_bias") and name not in params_dict:
                continue

            if "sink" in name:
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                # Route the write through the parameter's loader, like
                # deepseek_v4 does (see vllm-ascend#16958).  A live weight update
                # runs inside vLLM's layerwise reload, which parks the layer on
                # the meta device and only replays loads made through
                # ``weight_loader``; a direct ``param.data.copy_`` bypasses that
                # buffer and is lost.
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                # Handle attention sinks (distributed across ranks)
                narrow_weight = loaded_weight.narrow(0, head_start, heads_per_rank)
                weight_loader(param, narrow_weight)
                loaded_params.add(name)
                continue

            is_fusion_moe_shared_experts_layer = fuse_shared_experts and ("mlp.shared_experts" in name)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                if is_fusion_moe_shared_experts_layer:
                    continue
                name_mapped = name.replace(weight_name, param_name)

                # QKV fusion is optional, fall back to normal
                # weight loading if it's not enabled
                # if go with fusion option, then update name
                if (param_name == "fused_qkv_a_proj") and name_mapped not in params_dict:
                    continue
                else:
                    name = name_mapped
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False

                # Special handling: when AITER fusion_shared_experts is enabled,
                # checkpoints may provide a single widened shared_experts tensor
                # without explicit expert indices
                # (e.g. ...mlp.shared_experts.gate_proj.weight).
                # For models with multiple shared experts, split that tensor
                # evenly into per-shared-expert slices and load them into
                # appended expert slots mlp.experts.{n_routed_experts + j}.*
                # accordingly.
                num_chunks = 1
                if is_fusion_moe_shared_experts_layer:
                    num_chunks = getattr(self.config, "n_shared_experts", 1) or 1
                    # Determine split axis based on op type
                    # gate/up: ColumnParallel → split along dim 0
                    # down: RowParallel → split along dim 1
                    split_dim = 1 if "down_proj.weight" in name else 0
                    total = loaded_weight.shape[split_dim]
                    assert total % num_chunks == 0, (
                        f"Shared expert weight dim {total} not divisible by num_chunks {num_chunks}"
                    )
                    chunk_size = total // num_chunks

                for j in range(num_chunks):
                    chunk_name = name
                    weight_to_load = loaded_weight

                    if is_fusion_moe_shared_experts_layer:
                        if split_dim == 0:
                            weight_to_load = loaded_weight[j * chunk_size : (j + 1) * chunk_size, :]
                        else:
                            weight_to_load = loaded_weight[:, j * chunk_size : (j + 1) * chunk_size]
                        # Synthesize an expert-style name so expert mapping
                        # can route it
                        chunk_name = name.replace(
                            "mlp.shared_experts",
                            f"mlp.experts.{self.config.n_routed_experts + j}",
                        )

                    # Use expert_params_mapping to locate the destination
                    # param and delegate to its expert-aware weight_loader
                    # with expert_id.
                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in chunk_name:
                            continue

                        # Anyway, this is an expert weight and should not be
                        # attempted to load as other weights later
                        is_expert_weight = True

                        # Do not modify `name` since the loop may continue here
                        # Instead, create a new variable
                        name_mapped = chunk_name.replace(weight_name, param_name)

                        if is_pp_missing_parameter(name_mapped, self):
                            continue

                        param = params_dict[name_mapped]
                        # We should ask the weight loader to return success or
                        # not here since otherwise we may skip experts with
                        # other available replicas.
                        weight_loader = typing.cast(Callable[..., bool], param.weight_loader)
                        success = weight_loader(
                            param,
                            weight_to_load,
                            name_mapped,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if success:
                            if not is_fusion_moe_shared_experts_layer:
                                name = name_mapped
                            else:
                                loaded_params.add(name_mapped)
                            break
                    else:
                        if is_expert_weight:
                            # We've checked that this is an expert weight
                            # However it's not mapped locally to this rank
                            # So we simply skip it
                            continue

                        # Skip loading extra bias for GPTQ models.
                        if name.endswith(".bias") and name not in params_dict:
                            continue

                        # Remapping the name of FP8 kv-scale.
                        name = maybe_remap_kv_scale_name(name, params_dict)
                        if name is None:
                            continue

                        if is_pp_missing_parameter(name, self):
                            continue

                        param = params_dict[name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
            if not is_fusion_moe_shared_experts_layer:
                loaded_params.add(name)

        if self.use_flashmla:
            from vllm_ascend.models.deepseek_v41.input_projections import prepare_flashmla_input_projections

            prepare_flashmla_input_projections(self.model.layers)
        return loaded_params

    @property
    def engram_cache_layer_name(self) -> str | None:
        if not self.model.has_engram:
            return None
        layer_id = self.model.local_engram_layer_ids[0]
        return self.model.layers[layer_id].self_attn.dsa_attn.swa_cache_layer.prefix

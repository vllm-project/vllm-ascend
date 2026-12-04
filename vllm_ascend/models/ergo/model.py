# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch_npu
from torch import nn
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import ColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.utils import maybe_prefix

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.models.ergo.config import ErgoConfig
from vllm_ascend.models.ergo.mxfp4 import expert_linear, pack_scale, pack_weight
from vllm_ascend.models.ergo.parallel import group_fixed_ep_routes, pack_fixed_ep_routes, split_replicated_ep_input
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAll2AllV

if TYPE_CHECKING:
    from cann_ops_transformer.ops import MoeDistributeBuffer  # type: ignore[import-not-found,import-untyped]

MX_BLOCK_SIZE = 32
MC2_MIN_GPU_MEMORY_UTILIZATION = 0.95
MC2_DSPARK_TOKENS = 8
logger = init_logger(__name__)


def mc2_decode_token_limit(vllm_config: VllmConfig) -> int:
    parallel = vllm_config.parallel_config
    compilation = vllm_config.compilation_config
    spec = vllm_config.speculative_config
    if (
        not parallel.enable_expert_parallel
        or parallel.tensor_parallel_size != 8
        or vllm_config.model_config.enforce_eager
        or vllm_config.cache_config.gpu_memory_utilization < MC2_MIN_GPU_MEMORY_UTILIZATION
        or compilation.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        or spec is None
        or spec.method != "dspark"
        or spec.num_speculative_tokens != MC2_DSPARK_TOKENS
        or spec.enable_adaptive_verification
    ):
        return 0
    return min(compilation.max_cudagraph_capture_size or 0, MC2_DSPARK_TOKENS + 1)


def create_mc2_buffer(config: ErgoConfig, token_limit: int) -> "MoeDistributeBuffer | None":
    if not token_limit or not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP4):
        return None

    try:
        from cann_ops_transformer.ops import MoeDistributeBuffer  # type: ignore[import-not-found,import-untyped]
    except ImportError:
        logger.warning("Ergo MC2 requires CANN MoeDistributeBuffer. Using all-to-all.")
        return None

    ep_group = get_ep_group()
    mc2_group = get_mc2_group()
    if mc2_group.ranks != ep_group.ranks:
        logger.warning("Ergo MC2 and EP rank order differ. Using all-to-all.")
        return None
    group = mc2_group.device_group
    backend = group._get_backend(torch.device("npu"))
    backend.get_hccl_comm_name(mc2_group.rank_in_group, init_comm=True)
    world = mc2_group.world_size
    rows_per_rank = ((token_limit + world - 1) // world) * config.num_experts_per_tok
    capacity = MoeDistributeBuffer.get_low_latency_ccl_buffer_size(
        world, rows_per_rank, config.hidden_size, config.num_experts, 1
    )
    buffer = MoeDistributeBuffer(group, capacity)
    logger.info("Ergo uses native low-latency MC2 up to %d tokens per forward", token_limit)
    return buffer


def frozen_parameter(*shape: int, dtype: torch.dtype = torch.float32) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)


class ErgoRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = frozen_parameter(width)
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_rms_norm(hidden_states.float(), self.weight, epsilon=self.eps)[0]


class ErgoResidual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.scale = frozen_parameter(width)
        self.register_buffer("branch_scale", torch.empty(width, dtype=torch.float32), persistent=False)
        self.register_buffer("residual_scale", torch.empty(width, dtype=torch.float32), persistent=False)

    def prepare(self) -> None:
        self.branch_scale.copy_(self.scale.sigmoid())
        self.residual_scale.copy_(((-self.scale).sigmoid() * (1 + self.branch_scale)).sqrt())

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return branch * self.branch_scale + residual * self.residual_scale


class ErgoAttention(nn.Module):
    def __init__(self, config: ErgoConfig, cache_config: CacheConfig, layer: int, max_length: int, prefix: str) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=False, prefix=f"{prefix}.wo"
        )
        self.q_norm = ErgoRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(self.head_dim, config.rms_norm_eps)
        self.q_width = self.wqkv.num_heads * self.head_dim
        self.kv_width = self.wqkv.num_kv_heads * self.head_dim
        is_local = config.layer_types[layer] == "sliding_attention"
        self.rope = None
        if is_local:
            self.rope = get_rope(
                self.head_dim,
                max_position=max_length,
                is_neox_style=False,
                rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
                dtype=torch.float32,
            )
        scale = self.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.wqkv.num_heads,
            self.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            cache_config=cache_config,
            per_layer_sliding_window=config.local_attention_window if is_local else None,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.wqkv(hidden_states)
        query, key, value = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        query = self.q_norm(query.reshape(-1, self.head_dim)).view_as(query)
        key = self.k_norm(key.reshape(-1, self.head_dim)).view_as(key)
        if self.rope is not None:
            query, key = self.rope.forward_native(positions, query, key)
        output = self.attn(query.to(hidden_states.dtype), key.to(hidden_states.dtype), value.contiguous())
        return self.wo(output)[0]


class ErgoDense(nn.Module):
    def __init__(self, hidden: int, intermediate: int, prefix: str) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(hidden, intermediate, bias=False, prefix=f"{prefix}.up")
        self.down = RowParallelLinear(intermediate, hidden, bias=False, prefix=f"{prefix}.down")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(hidden_states)
        return self.down(up.relu().square())[0]


class ErgoNormScale(nn.Module):
    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.scale = frozen_parameter(*shape)


class ErgoExperts(nn.Module):
    packed_weights = frozenset(("up_proj", "down_proj"))
    packed_scales = frozenset(("up_proj_scale", "down_proj_scale"))

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
        mc2_buffer: "MoeDistributeBuffer | None" = None,
    ) -> None:
        super().__init__()
        hidden, intermediate = config.hidden_size, config.moe_intermediate_size
        self.ep_group = get_ep_group() if vllm_config.parallel_config.enable_expert_parallel else None
        if self.ep_group is None:
            world_size = get_tensor_model_parallel_world_size()
            rank = get_tensor_model_parallel_rank()
        else:
            world_size = self.ep_group.world_size
            rank = self.ep_group.rank_in_group
        self.num_experts = config.num_experts
        if self.num_experts % world_size or hidden % (2 * MX_BLOCK_SIZE) or intermediate % (2 * MX_BLOCK_SIZE):
            raise ValueError("Ergo MXFP4 requires even expert sharding and 64-aligned dimensions.")
        self.local_experts = self.num_experts // world_size
        self.expert_start = rank * self.local_experts
        self.expert_end = self.expert_start + self.local_experts
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.moe_routed_scaling_factor
        self.eps = config.rms_norm_eps
        self.mc2_buffer = mc2_buffer
        self.mc2_token_limit = mc2_decode_token_limit(vllm_config)
        self.graph_token_limit = (
            0
            if vllm_config.model_config.enforce_eager
            else vllm_config.compilation_config.max_cudagraph_capture_size or 0
        )
        self.prefill_dispatcher = None
        if self.ep_group is not None:
            self.prefill_dispatcher = TokenDispatcherWithAll2AllV(
                top_k=self.top_k,
                num_experts=self.num_experts,
                num_local_experts=self.local_experts,
            )

        self.gate_kernel = frozen_parameter(hidden, self.num_experts, dtype=torch.bfloat16)
        self.router_bias = frozen_parameter(self.num_experts)
        self.up_proj = frozen_parameter(self.local_experts, intermediate, hidden // 2, dtype=torch.uint8)
        self.down_proj = frozen_parameter(self.local_experts, hidden, intermediate // 2, dtype=torch.uint8)
        self.up_proj_scale = frozen_parameter(
            self.local_experts, intermediate, hidden // MX_BLOCK_SIZE, dtype=torch.uint8
        )
        self.down_proj_scale = frozen_parameter(
            self.local_experts, hidden, intermediate // MX_BLOCK_SIZE, dtype=torch.uint8
        )
        self.expert_output_norm = ErgoNormScale(self.local_experts, hidden)
        self.shared_expert_output_norm = ErgoNormScale(hidden)
        self.shared_up_proj = ColumnParallelLinear(
            hidden, config.shared_intermediate_size, bias=False, prefix=f"{prefix}.shared_up_proj"
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size, hidden, bias=False, prefix=f"{prefix}.shared_down_proj"
        )
        self.register_buffer("up_proj_packed", None, persistent=False)
        self.register_buffer("down_proj_packed", None, persistent=False)
        self.register_buffer("up_proj_scale_packed", None, persistent=False)
        self.register_buffer("down_proj_scale_packed", None, persistent=False)

    def prepare_packed_parameter(self, name: str) -> None:
        values = getattr(self, name).detach()
        packed = pack_weight(values) if name in self.packed_weights else pack_scale(values)
        setattr(self, f"{name}_packed", packed)
        delattr(self, name)

    def _expert_mlp(
        self, inputs: torch.Tensor, counts: torch.Tensor, valid_rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        up = expert_linear(inputs, self.up_proj_packed, self.up_proj_scale_packed, counts)
        activation = up.relu().square()
        if valid_rows is not None:
            activation = activation.masked_fill(~valid_rows[:, None], 0)
        return expert_linear(activation, self.down_proj_packed, self.down_proj_scale_packed, counts)

    def _normalize_routes(self, output: torch.Tensor, local_ids: torch.Tensor) -> torch.Tensor:
        values = output.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.expert_output_norm.scale[local_ids]).to(output.dtype).float()

    def _fixed_routes(self, hidden_states: torch.Tensor, ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        expanded, inverse, counts, _ = torch_npu.npu_moe_init_routing_v2(
            hidden_states,
            ids.to(torch.int32),
            active_num=ids.numel(),
            expert_num=self.num_experts,
            expert_tokens_num_flag=True,
            expert_tokens_num_type=1,
            quant_mode=-1,
            active_expert_range=[self.expert_start, self.expert_end],
            row_idx_type=0,
        )
        # Rows beyond the active local prefix are undefined.
        counts = counts.to(torch.int64)
        valid_rows = torch.arange(ids.numel(), device=ids.device) < counts.sum()
        projected = self._expert_mlp(expanded.masked_fill(~valid_rows[:, None], 0), counts, valid_rows)
        local_ids = ids.flatten() - self.expert_start
        owned = (local_ids >= 0) & (local_ids < self.local_experts)
        inverse = inverse.to(torch.long).clamp(0, ids.numel() - 1)
        routed = projected.index_select(0, inverse).masked_fill(~owned[:, None], 0)
        return self._normalize_routes(routed, local_ids.clamp(0, self.local_experts - 1)) * scores.flatten()[:, None]

    def _dynamic_routes(self, hidden_states: torch.Tensor, ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        local_ids = ids.flatten() - self.expert_start
        owned = torch.where((local_ids >= 0) & (local_ids < self.local_experts))[0]
        output = hidden_states.new_zeros((ids.numel(), hidden_states.shape[-1]), dtype=torch.float32)
        if owned.numel() == 0:
            return output

        expert_ids, order = local_ids[owned].sort()
        expert_rows = owned[order]
        experts = torch.arange(self.local_experts, device=ids.device, dtype=expert_ids.dtype)
        ends = torch.searchsorted(expert_ids, experts, right=True)
        counts = torch.diff(ends, prepend=ends.new_zeros(1))
        projected = self._expert_mlp(hidden_states[expert_rows // self.top_k], counts)
        routed = self._normalize_routes(projected, expert_ids)
        return output.index_copy_(0, expert_rows, routed * scores.flatten()[expert_rows, None])

    def _fixed_ep(
        self, hidden_states: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        group = self.ep_group
        assert group is not None
        send = pack_fixed_ep_routes(hidden_states, ids, valid_tokens, group.world_size, self.local_experts)
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group.device_group)
        inputs, expert_ids, counts, order, valid_rows = group_fixed_ep_routes(received, self.local_experts)
        projected = self._expert_mlp(inputs, counts, valid_rows)
        normalized = self._normalize_routes(projected, expert_ids).to(hidden_states.dtype)
        combined = torch.empty_like(normalized).index_copy_(0, order, normalized.masked_fill(~valid_rows[:, None], 0))
        returned = torch.empty_like(combined)
        dist.all_to_all_single(returned, combined, group=group.device_group)
        per_route = returned.view(group.world_size, ids.numel(), -1).sum(dim=0, dtype=torch.float32)
        return (per_route * weights.flatten()[:, None]).view(hidden_states.shape[0], self.top_k, -1).sum(dim=1)

    def _mc2_ep(
        self, hidden_states: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        buffer = self.mc2_buffer
        assert buffer is not None
        # Return one expert result per route so the weighted FP32 sum keeps its original order.
        route_inputs = hidden_states.repeat_interleave(self.top_k, dim=0)
        route_ids = ids.flatten().unsqueeze(1)
        route_mask = valid_tokens.repeat_interleave(self.top_k)
        expanded, _, assist, counts, received, scales = buffer.low_latency_dispatch(
            route_inputs,
            route_ids,
            self.num_experts,
            x_active_mask=route_mask,
            shared_expert_num=0,
        )
        counts = counts.to(torch.int64)
        rows = torch.arange(expanded.shape[0], device=expanded.device)
        ends = counts.cumsum(dim=0)
        valid_rows = rows < ends[-1]
        expert_ids = torch.searchsorted(ends, rows, right=True).clamp_max(self.local_experts - 1)
        projected = self._expert_mlp(expanded.masked_fill(~valid_rows[:, None], 0), counts, valid_rows)
        normalized = self._normalize_routes(projected, expert_ids).to(hidden_states.dtype)
        per_route = buffer.low_latency_combine(
            normalized.masked_fill(~valid_rows[:, None], 0),
            route_ids,
            None,
            assist,
            received,
            num_experts=self.num_experts,
            x_active_mask=route_mask,
            expand_scales=scales,
            shared_expert_num=0,
        )
        return (per_route.float() * weights.flatten()[:, None]).view(hidden_states.shape[0], self.top_k, -1).sum(dim=1)

    def _dispatch_experts(self, hidden_states: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        group = self.ep_group
        assert group is not None and self.prefill_dispatcher is not None
        tokens = hidden_states.shape[0]
        local_hidden, local_ids, local_weights, local_mask = split_replicated_ep_input(
            hidden_states, ids, weights, group.rank_in_group, group.world_size
        )
        if tokens <= self.mc2_token_limit and self.mc2_buffer is not None:
            combined = self._mc2_ep(local_hidden, local_ids, local_weights, local_mask)
        elif tokens <= self.graph_token_limit:
            combined = self._fixed_ep(local_hidden, local_ids, local_weights, local_mask)
        else:
            dispatcher = self.prefill_dispatcher
            dispatch = dispatcher.token_dispatch(
                MoETokenDispatchInput(
                    hidden_states=local_hidden,
                    topk_weights=local_weights,
                    topk_ids=local_ids,
                    routing=MoeRouterInput(
                        expert_map=None,
                        global_redundant_expert_num=0,
                        mc2_mask=None,
                        apply_router_weight_on_input=False,
                    ),
                    quant=MoEQuantParams(),
                )
            )
            counts = dispatch.group_list.to(torch.int64)
            if dispatch.group_list_type == 0:
                counts = torch.diff(counts, prepend=counts.new_zeros(1))
            projected = dispatch.hidden_states
            if projected.shape[0]:
                projected = self._expert_mlp(projected, counts)
                rows = torch.arange(projected.shape[0], device=ids.device)
                expert_ids = torch.searchsorted(counts.cumsum(dim=0), rows, right=True)
                projected = self._normalize_routes(projected, expert_ids).to(hidden_states.dtype)
            combined = dispatcher.token_combine(projected, dispatch.combine_metadata)
        return group.all_gather(combined, dim=0)[:tokens]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        scores = (hidden_states.float() @ self.gate_kernel.float()).sigmoid()
        ids = (scores + self.router_bias).topk(self.top_k).indices
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(dim=-1, keepdim=True) * self.route_scale
        if self.ep_group is not None:
            routed = self._dispatch_experts(hidden_states, ids, weights)
        else:
            if hidden_states.shape[0] <= self.graph_token_limit:
                routed = self._fixed_routes(hidden_states, ids, weights)
            else:
                routed = self._dynamic_routes(hidden_states, ids, weights)
            routed = routed.view(hidden_states.shape[0], self.top_k, -1).sum(dim=1)
            routed = tensor_model_parallel_all_reduce(routed)
        shared_up, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(shared_up.relu().square())
        shared = torch_npu.npu_rms_norm(shared.float(), self.shared_expert_output_norm.scale, epsilon=self.eps)[0]
        return routed.to(hidden_states.dtype) + shared.to(hidden_states.dtype)


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        layer: int,
        prefix: str,
        mc2_buffer: "MoeDistributeBuffer | None" = None,
    ) -> None:
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.attention_norm = ErgoRMSNorm(hidden, eps)
        self.attention = ErgoAttention(
            config, vllm_config.cache_config, layer, vllm_config.model_config.max_model_len, f"{prefix}.attention"
        )
        self.post_attention_norm = ErgoRMSNorm(hidden, eps)
        self.post_attention_residual = ErgoResidual(hidden)
        self.ffn_norm = ErgoRMSNorm(hidden, eps)
        if layer < config.num_dense_blocks:
            self.feed_forward = ErgoDense(hidden, config.first_dense_intermediate_size, f"{prefix}.feed_forward")
        else:
            self.feed_forward = ErgoExperts(vllm_config, config, f"{prefix}.feed_forward", mc2_buffer)
        self.post_ffn_norm = ErgoRMSNorm(hidden, eps)
        self.post_ffn_residual = ErgoResidual(hidden)

    def forward(self, positions: torch.Tensor, residual: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        attended = self.attention(positions, self.attention_norm(residual).to(dtype))
        residual = self.post_attention_residual(self.post_attention_norm(attended), residual)
        ffn_output = self.feed_forward(self.ffn_norm(residual).to(dtype))
        return self.post_ffn_residual(self.post_ffn_norm(ffn_output), residual)


class AscendErgoForCausalLM(nn.Module, EagleModelMixin, SupportsEagle3):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        if config.checkpoint_quantization != {"quant_method": "mxfp4"}:
            raise ValueError("Ascend Ergo requires the published MXFP4 checkpoint.")
        if model_config.dtype != torch.bfloat16:
            raise ValueError("Ascend Ergo MXFP4 requires bfloat16 activations.")
        parallel = vllm_config.parallel_config
        if parallel.enable_expert_parallel and (
            parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise ValueError("Ascend Ergo EP requires single-node TP without context parallelism.")
        self.start_layer = 0
        self.dtype = model_config.dtype
        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=maybe_prefix(prefix, "tok_embeddings"),
        )
        mc2_buffer = create_mc2_buffer(config, mc2_decode_token_limit(vllm_config))
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(vllm_config, config, index, maybe_prefix(prefix, f"layers.{index}"), mc2_buffer)
            for index in range(config.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.output = ParallelLMHead(config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "output"))
        self.logits_processor = LogitsProcessor(config.vocab_size)

    @property
    def model(self):
        return self

    @property
    def embed_tokens(self) -> VocabParallelEmbedding:
        return self.tok_embeddings

    @property
    def lm_head(self) -> ParallelLMHead:
        return self.output

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        residual = inputs_embeds.float()
        auxiliary = []
        for index, layer in enumerate(self.layers):
            if index in self.aux_hidden_state_layers:
                auxiliary.append(residual.to(self.dtype))
            residual = layer(positions, residual, self.dtype)
        hidden_states = self.norm(residual).to(self.dtype)
        return (hidden_states, auxiliary) if auxiliary else hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.output, hidden_states)

    def load_weights(self, weights) -> set[str]:
        params = dict(self.named_parameters())
        expected = set(params)
        loaded: set[str] = set()
        for name, tensor in weights:
            if name.endswith((".shared_up_proj", ".shared_down_proj")):
                name += ".weight"
                tensor = tensor.t()
            expert_prefix, _, expert_name = name.partition(".feed_forward.")
            packed = expert_name in ErgoExperts.packed_weights or expert_name in ErgoExperts.packed_scales
            if packed or expert_name == "expert_output_norm.scale":
                experts = self.get_submodule(f"{expert_prefix}.feed_forward")
                tensor = tensor[experts.expert_start : experts.expert_end]
                if packed:
                    tensor = tensor.view(torch.uint8)
            parameter = params[name]
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            loader(parameter, tensor)
            loaded.add(name)
            if packed:
                experts.prepare_packed_parameter(expert_name)
                del params[name]

        missing = expected - loaded
        if missing:
            raise ValueError(f"Missing Ergo checkpoint tensors: {sorted(missing)}")
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.prepare()
        return loaded

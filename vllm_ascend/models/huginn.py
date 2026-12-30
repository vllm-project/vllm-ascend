# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Huginn-0125 with shared recurrent weights and per-step paged attention."""

import math
from collections.abc import Callable, Iterable

import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.loopmax.config import (
    FULL_DEPTH,
    SHALLOW_DEPTH,
    is_loopmax,
    use_batch_invariant_verification,
)

from .huginn_c220 import (
    LOOPMAX_VOCAB_SIZE,
    LOOPMAX_VOCAB_TILE,
    dense_bf16,
    load_kernels,
    loopmax_vocab_token_ids,
    pack_loopmax_weight,
    pack_weight,
    project,
)
from .huginn_config import HuginnConfig

Attend = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
FusedQKVRope = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
]
HUGINN_QKV_ROPE_MAX_ROWS = 3072
HUGINN_RMS_NORM_MAX_ROWS = 3072


@torch.no_grad()
def _init_truncated_latents(state: torch.Tensor, std: float, generator: torch.Generator | None = None) -> torch.Tensor:
    # The inverse CDF preserves the checkpoint's three-sigma initialization
    # without the host synchronization of Torch's rejection sampler.
    radius = 3 * std
    cdf_radius = math.erf(radius / (std * math.sqrt(2.0)))
    state.uniform_(-cdf_radius, (1.0 + cdf_radius) - 1.0, generator=generator)
    return state.erfinv_().mul_(std * math.sqrt(2.0)).add_(0.0).clamp_(-radius, radius)


class RavenRMSNorm(nn.Module):
    ops = None
    fused_rms_norm: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None, float], torch.Tensor] | None = None

    def __init__(self, config: HuginnConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = config.norm_eps

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        rms_ops=None,
    ) -> torch.Tensor:
        ops = self.ops if rms_ops is None else rms_ops
        if (
            (ops is not None or self.fused_rms_norm is not None)
            and x.ndim == 2
            and x.size(0)
            and dense_bf16(x, self.weight)
        ):
            if residual is None or dense_bf16(residual):
                if ops is not None:
                    return ops.rms(x, self.weight, residual)
                if self.fused_rms_norm is not None and x.size(0) <= HUGINN_RMS_NORM_MAX_ROWS:
                    return self.fused_rms_norm(x, self.weight, residual, self.eps)
        if residual is not None:
            x = residual + x
        fp32 = x.float()
        normalized = fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight

    def pair(self, x, residual, following, *, rms_ops=None):
        if self.ops is not None and x.shape == (1, 5280) and dense_bf16(x, residual, self.weight, following.weight):
            return self.ops.rms_pair(x, residual, self.weight, following.weight)
        intermediate = self(x, residual, rms_ops=rms_ops)
        return intermediate, following(intermediate, rms_ops=rms_ops)


class RavenAttention(nn.Module):
    ops: torch._ops._OpNamespace | None = None
    loopmax_qkv_ops = None
    loopmax_attn_out_ops = None
    fused_qkv_rope: FusedQKVRope | None = None

    def __init__(self, config: HuginnConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.Wqkv = nn.Linear(config.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.q_dim, config.hidden_size, bias=False)
        self.qk_bias = nn.Parameter(torch.zeros(2, self.heads, self.head_dim)) if config.qk_bias else None

    def process_weights_after_loading(self) -> None:
        if self.loopmax_qkv_ops is not None:
            pack_loopmax_weight(self.Wqkv, "qkv")
        if self.loopmax_attn_out_ops is not None:
            pack_loopmax_weight(self.proj, "attn_out")

    @staticmethod
    def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((real * cos - imag * sin, imag * cos + real * sin), dim=-1).flatten(-2).to(x.dtype)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache_attention: Attend, rotary=None
    ) -> torch.Tensor:
        qkv = project(self.ops, self.Wqkv, x, "qkv", loopmax_ops=self.loopmax_qkv_ops)
        if rotary is not None and self.ops is not None and self.qk_bias is not None and dense_bf16(qkv, self.qk_bias):
            q, k = self.ops.rotary(qkv, self.qk_bias, *rotary)
            v = qkv[:, self.q_dim + self.kv_dim :].contiguous()
        elif (
            self.fused_qkv_rope is not None
            and 0 < qkv.size(0) <= HUGINN_QKV_ROPE_MAX_ROWS
            and self.qk_bias is not None
            and dense_bf16(qkv, self.qk_bias)
            and cos.is_contiguous()
            and sin.is_contiguous()
        ):
            q, k, v = self.fused_qkv_rope(qkv, self.qk_bias, cos, sin)
        else:
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.unflatten(-1, (self.heads, self.head_dim))
            k = k.unflatten(-1, (self.kv_heads, self.head_dim))
            if self.qk_bias is not None:
                q = q + self.qk_bias[0]
                k = k + self.qk_bias[1]
            q = self.rotate(q, cos, sin).flatten(-2)
            k = self.rotate(k, cos, sin).flatten(-2)
            v = v.contiguous()
        return project(self.ops, self.proj, cache_attention(q, k, v), "attn_out", loopmax_ops=self.loopmax_attn_out_ops)


class RavenMLP(nn.Module):
    ops = None
    loopmax_gate_up_ops = None
    loopmax_mlp_down_ops = None
    fused_swiglu: Callable[[torch.Tensor], torch.Tensor] | None = None

    def __init__(self, config: HuginnConfig):
        super().__init__()
        self.fc = nn.Linear(config.hidden_size, config.intermediate_size * 2, bias=False)
        self.proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def process_weights_after_loading(self) -> None:
        if self.loopmax_gate_up_ops is not None:
            pack_loopmax_weight(self.fc, "gate_up")
        if self.loopmax_mlp_down_ops is not None:
            pack_loopmax_weight(self.proj, "mlp_down")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = project(self.ops, self.fc, x, "gate_up", loopmax_ops=self.loopmax_gate_up_ops)
        if self.ops is not None and gate_up.shape == (1, 35840) and dense_bf16(gate_up):
            activation = self.ops.swiglu(gate_up)
        elif (
            self.fused_swiglu is not None
            and gate_up.ndim == 2
            and gate_up.size(0) > 32
            and gate_up.size(1) == 35840
            and dense_bf16(gate_up)
        ):
            activation = self.fused_swiglu(gate_up)
        else:
            gate, value = gate_up.chunk(2, dim=-1)
            activation = F.silu(gate) * value
        return project(self.ops, self.proj, activation, "mlp_down", loopmax_ops=self.loopmax_mlp_down_ops)


class RavenBlock(nn.Module):
    def __init__(self, config: HuginnConfig):
        super().__init__()
        self.attn = RavenAttention(config)
        self.mlp = RavenMLP(config)
        self.norm_1 = RavenRMSNorm(config)
        self.norm_2 = RavenRMSNorm(config)
        self.norm_3 = RavenRMSNorm(config)
        self.norm_4 = RavenRMSNorm(config)

    def forward(
        self,
        x,
        cos,
        sin,
        cache_attention,
        rotary,
        normalized=None,
        next_norm=None,
        draft_attention=None,
        *,
        rms_ops=None,
    ):
        if normalized is None:
            normalized = self.norm_1(x, rms_ops=rms_ops)
        attention = self.attn if draft_attention is None else draft_attention
        attended = attention(normalized, cos, sin, cache_attention, rotary)
        residual, normalized = self.norm_2.pair(attended, x, self.norm_3, rms_ops=rms_ops)
        projected = self.mlp(normalized)
        if next_norm is not None:
            return self.norm_4.pair(projected, residual, next_norm, rms_ops=rms_ops)
        return self.norm_4(projected, residual, rms_ops=rms_ops), None


class RavenForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("Huginn requires tensor and pipeline parallel sizes of 1")
        self.loopmax = is_loopmax(vllm_config.speculative_config)
        if vllm_config.quant_config is not None:
            raise ValueError("Huginn requires unquantized weights")
        if vllm_config.speculative_config is not None and not self.loopmax:
            raise ValueError("Huginn supports the LoopMax speculative method")
        if (
            config.block_class_name != "SandwichBlock"
            or config.injection_type != "linear"
            or config.state_init != "like-init"
            or config.test_time_noise
            or (config.qk_bias and config.num_attention_heads != config.num_key_value_heads)
        ):
            raise ValueError("Unsupported Huginn checkpoint architecture")

        seed = config.huginn_latent_seed
        if self.loopmax:
            if (
                config.mean_recurrence != FULL_DEPTH
                or config.huginn_max_steps not in (None, FULL_DEPTH)
                or (config.n_layers_in_prelude, config.n_layers_in_recurrent_block, config.n_layers_in_coda)
                != (2, 4, 2)
                or not config.qk_bias
            ):
                raise ValueError("LoopMax requires the Huginn-0125 32-step recurrent layout")
            if seed not in (None, 0) or config.huginn_init_scale != 1.0:
                raise ValueError("LoopMax requires latent seed 0 and initialization scale 1")
            seed = 0
        self.init_std = config.init_values["std"] * config.huginn_init_scale
        if seed is None and self.init_std > 0 and vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Pass --no-enable-prefix-caching for Huginn's stochastic initial state")
        self.embed_scale = config.init_values["embed_scale"]
        self.mean_recurrence = config.mean_recurrence
        self.tie_embeddings = config.tie_word_embeddings
        self.transformer = nn.ModuleDict(
            {
                "wte": VocabParallelEmbedding(config.padded_vocab_size, config.hidden_size),
                "prelude": nn.ModuleList(RavenBlock(config) for _ in range(config.n_layers_in_prelude)),
                "adapter": nn.Linear(2 * config.hidden_size, config.hidden_size, bias=config.bias),
                "core_block": nn.ModuleList(RavenBlock(config) for _ in range(config.n_layers_in_recurrent_block)),
                "coda": nn.ModuleList(RavenBlock(config) for _ in range(config.n_layers_in_coda)),
                "ln_f": RavenRMSNorm(config),
            }
        )
        self.lm_head = ParallelLMHead(config.padded_vocab_size, config.hidden_size)
        if self.tie_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.transformer.wte)
        self.logits_processor = LogitsProcessor(config.vocab_size)

        # The recurrent weights are shared, but each effective layer owns its KV cache.
        prefix = f"{prefix}." if prefix else ""
        device = self.transformer.wte.weight.device
        # Match the operators for seeded AR and multi-row LoopMax verification.
        self.ops = load_kernels(config, self.transformer.wte.weight) if seed is None else None
        self.loopmax_gate_up_ops = None
        self.loopmax_qkv_ops = None
        self.loopmax_attn_out_ops = None
        self.loopmax_adapter_ops = None
        self.loopmax_vocab_ops = None
        self.fused_qkv_rope: FusedQKVRope | None = None
        batch_invariant_910b3 = (
            self.loopmax
            and config.hidden_size == 5280
            and device.type == "npu"
            and self.transformer.wte.weight.dtype == torch.bfloat16
            and use_batch_invariant_verification()
            and torch.npu.get_device_name(device) == "Ascend910B3"
        )
        if batch_invariant_910b3:
            candidate = load_kernels(config, self.transformer.wte.weight, proposal_rms=True)
            loopmax_mlp_down_ops = None
            if candidate is not None:
                if hasattr(candidate, "loopmax_gate_up"):
                    self.loopmax_gate_up_ops = candidate
                if hasattr(candidate, "loopmax_qkv"):
                    self.loopmax_qkv_ops = candidate
                if hasattr(candidate, "loopmax_attn_out"):
                    self.loopmax_attn_out_ops = candidate
                if hasattr(candidate, "loopmax_adapter"):
                    self.loopmax_adapter_ops = candidate
                if hasattr(candidate, "loopmax_vocab") and self._supports_loopmax_vocab():
                    self.loopmax_vocab_ops = candidate
                if hasattr(candidate, "loopmax_mlp_down"):
                    loopmax_mlp_down_ops = candidate
            fused_rms_norm = None
            fused_swiglu = None
            if HAS_TRITON:
                from vllm_ascend.ops.triton.huginn_rms_norm import fused_huginn_rms_norm
                from vllm_ascend.ops.triton.huginn_swiglu import fused_huginn_swiglu

                fused_rms_norm = fused_huginn_rms_norm
                fused_swiglu = fused_huginn_swiglu
            if HAS_TRITON and config.num_attention_heads == config.num_key_value_heads == 55 and config.head_dim == 96:
                from vllm_ascend.ops.triton.huginn_qkv_rope import fused_huginn_qkv_rope

                self.fused_qkv_rope = fused_huginn_qkv_rope
            for module in self.transformer.modules():
                if isinstance(module, RavenAttention):
                    module.fused_qkv_rope = self.fused_qkv_rope
                    module.loopmax_qkv_ops = self.loopmax_qkv_ops
                    module.loopmax_attn_out_ops = self.loopmax_attn_out_ops
                elif isinstance(module, RavenRMSNorm):
                    module.fused_rms_norm = fused_rms_norm
                elif isinstance(module, RavenMLP) and config.intermediate_size == 17920:
                    module.loopmax_gate_up_ops = self.loopmax_gate_up_ops
                    module.loopmax_mlp_down_ops = loopmax_mlp_down_ops
                    module.fused_swiglu = fused_swiglu
                    # Keep the checkpoint's logical shape and make the right-hand
                    # operand of the batch-invariant matmul contiguous.
                    weight = module.fc.weight
                    weight.data = weight.detach().T.contiguous().T
        self.final_coda = config.num_hidden_layers - config.n_layers_in_coda
        self.shallow_coda = config.num_hidden_layers
        extra_coda = config.n_layers_in_coda if self.loopmax else 0
        backend = None
        if self.loopmax:
            from .huginn_attention import HuginnLoopMaxAttentionBackend

            backend = HuginnLoopMaxAttentionBackend
        if self.ops is not None:
            for module in self.transformer.modules():
                if isinstance(module, (RavenRMSNorm, RavenAttention, RavenMLP)):
                    module.ops = self.ops
            if (
                vllm_config.cache_config.block_size == 128
                and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            ):
                from .huginn_attention import HuginnPagedAttentionBackend

                backend = HuginnPagedAttentionBackend
        self.cache_layers = nn.ModuleList(
            Attention(
                config.num_attention_heads,
                config.head_dim,
                config.head_dim**-0.5,
                num_kv_heads=config.num_key_value_heads,
                cache_config=vllm_config.cache_config,
                attn_backend=backend,
                prefix=f"{prefix}cache_layers.{i}.attn",
            )
            for i in range(config.num_hidden_layers + extra_coda)
        )

        # Compute once in FP32, including when the default weight dtype is BF16.
        dims = torch.arange(0, config.head_dim, 2, device="cpu", dtype=torch.float32)
        inv_freq = 1.0 / (config.rope_base ** (dims / config.head_dim))
        angles = torch.outer(
            torch.arange(config.max_position_embeddings, device="cpu", dtype=torch.float32),
            inv_freq,
        )
        cos, sin = angles.cos(), angles.sin()
        self.register_buffer("rope", torch.stack((cos, sin)).to(device), persistent=False)

        states = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            states = torch.empty(
                config.max_position_embeddings,
                config.hidden_size,
                dtype=self.transformer.wte.weight.dtype,
                device="cpu",
            )
            std = self.init_std
            if std == 0:
                states.zero_()
            else:
                _init_truncated_latents(states, std, generator)
                states.mul_(self.embed_scale)
            states = states.to(device)
        self.register_buffer("initial_states", states, persistent=False)

        if self.ops is not None:
            signs = torch.tensor([-1.0, 1.0], device="cpu", dtype=torch.float32).repeat(48)
            packed = torch.stack((cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1) * signs))
            swap = torch.arange(96, dtype=torch.int32, device="cpu").bitwise_xor(1) * 4
            self.register_buffer("packed_rope", packed.to(device), persistent=False)
            self.register_buffer("rotary_swap", F.pad(swap, (0, 32)).to(device), persistent=False)

    @staticmethod
    def get_model_state_cls():
        from vllm_ascend.worker.v2.model_states.huginn import HuginnModelState

        return HuginnModelState

    def rotation(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self.rope.index_select(1, positions).unsqueeze(2).unbind(0)
        return cos, sin

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # MRV2 uses -1 to pad unused draft rows and discards their KV.
        if self.loopmax:
            input_ids = input_ids.clamp_min(0)
        return self.transformer.wte(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        num_steps: int | None = None,
        step_spans: dict[int, list[tuple[int, int]]] | None = None,
        latent_buffer: torch.Tensor | None = None,
        latent_mask: torch.Tensor | None = None,
        attention_for_layer: Callable[[int], Attend] | None = None,
        defer_loopmax_verification: bool = False,
    ) -> torch.Tensor:
        if defer_loopmax_verification:
            return self.transformer.wte.weight.new_empty((0, self.transformer.wte.weight.shape[-1]))
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        cos, sin = self.rotation(positions)
        if attention_for_layer is None:
            attention_for_layer = self.cache_layers.__getitem__
        rotary = None
        if self.ops is not None and 0 < positions.numel() <= 4:
            rotary = (*self.packed_rope.index_select(1, positions).unbind(0), self.rotary_swap)
        embedded = inputs_embeds * self.embed_scale
        layer_index = 0
        for block in self.transformer.prelude:
            embedded, _ = block(embedded, cos, sin, attention_for_layer(layer_index), rotary)
            layer_index += 1

        if self.initial_states is not None:
            state = self.initial_states.index_select(0, positions)
        else:
            state = torch.zeros_like(embedded)
        if self.initial_states is None and self.init_std > 0:
            std = self.init_std
            state = _init_truncated_latents(state, std) * self.embed_scale
        if latent_buffer is not None:
            assert latent_mask is not None
            state = torch.where(latent_mask, latent_buffer, state)
        adapter = self.transformer.adapter
        blocks = self.transformer.core_block
        decode = self.ops is not None and state.shape == (1, 5280)
        constant = None
        if decode and hasattr(adapter, "packed") and dense_bf16(embedded, adapter.packed):
            # Project the unchanged embedding once and round only after the FP32 sum.
            state_weight, embedding_weight = adapter.packed.chunk(2)
            constant = self.ops.project(embedded, embedding_weight, "adapter_half_fp32")
        # Mixed batches retain each request's final latent rows while the
        # remaining requests continue with the same paged attention layout.
        steps = self.mean_recurrence if num_steps is None else num_steps
        selected = torch.empty_like(state) if step_spans else None
        for step in range(1, steps + 1):
            if constant is not None and dense_bf16(state):
                state = (self.ops.project(state, state_weight, "adapter_half_fp32") + constant).to(state.dtype)
            else:
                state = self.project_adapter(state, embedded)
            normalized = None
            for index, block in enumerate(blocks):
                next_norm = blocks[index + 1].norm_1 if decode and index + 1 < len(blocks) else None
                state, normalized = block(
                    state, cos, sin, attention_for_layer(layer_index), rotary, normalized, next_norm
                )
                layer_index += 1
            if self.loopmax and step == SHALLOW_DEPTH:
                # Save coda KV for the shallow verifier's committed prefix.
                shallow = self.transformer.ln_f(state)
                self._run_coda(shallow, cos, sin, self.shallow_coda, rotary, attention_for_layer)

            if step_spans and selected is not None:
                for start, end in step_spans.get(step, ()):
                    selected[start:end].copy_(state[start:end])

        if selected is not None:
            state = selected
        # Huginn applies the same final norm before and after the coda.
        state = self.transformer.ln_f(state)
        if latent_buffer is not None:
            # Raven carries the normalized recurrent state, before the coda.
            latent_buffer.copy_(state)
        # Keep the coda slots fixed even when a request uses a shorter depth.
        return self._run_coda(state, cos, sin, self.final_coda, rotary, attention_for_layer)

    def _run_coda(self, state, cos, sin, first, rotary, attention_for_layer):
        for index, block in enumerate(self.transformer.coda, start=first):
            state, _ = block(state, cos, sin, attention_for_layer(index), rotary)
        return self.transformer.ln_f(state)

    def _supports_loopmax_vocab(self) -> bool:
        head = self.lm_head
        processor = self.logits_processor
        return (
            head.weight.shape == (LOOPMAX_VOCAB_SIZE, 5280)
            and head.weight.dtype == torch.bfloat16
            and head.tp_size == 1
            and getattr(head, "parallel_mode", None) in (None, VocabParallelMode.STANDARD, VocabParallelMode.REPLICATED)
            and processor.org_vocab_size == LOOPMAX_VOCAB_SIZE
            and processor.head_dtype in (None, torch.bfloat16)
            and processor.scale == 1.0
            and processor.soft_cap is None
            and not processor.logits_as_input
        )

    def process_weights_after_loading(self) -> None:
        if self.loopmax_vocab_ops is not None:
            pack_loopmax_weight(self.lm_head, "vocab")
            if not hasattr(self, "loopmax_vocab_lanes"):
                self.register_buffer(
                    "loopmax_vocab_lanes",
                    torch.arange(LOOPMAX_VOCAB_TILE, dtype=torch.float32, device=self.lm_head.weight.device).view(
                        1, -1
                    ),
                    persistent=False,
                )
        if self.loopmax_adapter_ops is not None:
            pack_loopmax_weight(self.transformer.adapter, "adapter")

    def project_adapter(self, state: torch.Tensor, embedded: torch.Tensor) -> torch.Tensor:
        adapter = self.transformer.adapter
        if (
            self.loopmax_adapter_ops is not None
            and state.ndim == 2
            and state.size(0) in (16, 32)
            and state.shape == embedded.shape
        ):
            packed = getattr(adapter, "packed_loopmax", None)
            if packed is not None and dense_bf16(state, embedded, packed):
                return self.loopmax_adapter_ops.loopmax_adapter(state, embedded, packed)
        return adapter(torch.cat((state, embedded), dim=-1))

    def compute_proposal_token_ids(self, hidden_states: torch.Tensor, *, skip_first: bool) -> torch.Tensor:
        if self.loopmax_vocab_ops is not None and hidden_states.shape == (16, 5280):
            packed = getattr(self.lm_head, "packed_loopmax", None)
            if packed is not None and dense_bf16(hidden_states, packed):
                records = self.loopmax_vocab_ops.loopmax_vocab(hidden_states, packed, self.loopmax_vocab_lanes)
                ids = loopmax_vocab_token_ids(records)
                return ids[1:] if skip_first else ids
        return self.compute_logits(hidden_states[1:] if skip_first else hidden_states).argmax(-1)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if name == "freqs_cis" or (self.tie_embeddings and name == "lm_head.weight"):
                continue
            param = params[name]
            # The released shards store a singleton token dimension on the Q/K bias.
            if name.endswith(".qk_bias") and tensor.ndim == 4:
                tensor = tensor.squeeze(1)
            if param.shape != tensor.shape:
                raise ValueError(f"Huginn weight {name} has shape {tensor.shape}, expected {param.shape}")
            default_weight_loader(param, tensor)
            if self.ops is not None:
                pack_weight(self, name, tensor)
            loaded.add(name)
        return loaded

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Huginn-0125 with shared recurrent weights and per-step paged attention."""

import math
from collections.abc import Iterable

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

from .huginn_c220 import dense_bf16, load_kernels, pack_weight, project
from .huginn_config import HuginnConfig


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

    def __init__(self, config: HuginnConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = config.norm_eps

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ops is not None and x.ndim == 2 and x.size(0) and dense_bf16(x, self.weight):
            if residual is None or dense_bf16(residual):
                return self.ops.rms(x, self.weight, residual)
        if residual is not None:
            x = residual + x
        fp32 = x.float()
        normalized = fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight

    def pair(self, x, residual, following):
        if self.ops is not None and x.shape == (1, 5280) and dense_bf16(x, residual, self.weight, following.weight):
            return self.ops.rms_pair(x, residual, self.weight, following.weight)
        intermediate = self(x, residual)
        return intermediate, following(intermediate)


class RavenAttention(nn.Module):
    ops = None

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

    @staticmethod
    def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((real * cos - imag * sin, imag * cos + real * sin), dim=-1).flatten(-2).to(x.dtype)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache_attention: Attention, rotary=None
    ) -> torch.Tensor:
        qkv = project(self.ops, self.Wqkv, x, "qkv")
        if rotary is not None and dense_bf16(qkv, self.qk_bias):
            q, k = self.ops.rotary(qkv, self.qk_bias, *rotary)
            v = qkv[:, self.q_dim + self.kv_dim :].contiguous()
            return project(self.ops, self.proj, cache_attention(q, k, v), "attn_out")
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.unflatten(-1, (self.heads, self.head_dim))
        k = k.unflatten(-1, (self.kv_heads, self.head_dim))
        if self.qk_bias is not None:
            q = q + self.qk_bias[0]
            k = k + self.qk_bias[1]
        q = self.rotate(q, cos, sin).flatten(-2)
        k = self.rotate(k, cos, sin).flatten(-2)
        return project(self.ops, self.proj, cache_attention(q, k, v.contiguous()), "attn_out")


class RavenMLP(nn.Module):
    ops = None

    def __init__(self, config: HuginnConfig):
        super().__init__()
        self.fc = nn.Linear(config.hidden_size, config.intermediate_size * 2, bias=False)
        self.proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = project(self.ops, self.fc, x, "gate_up")
        if self.ops is not None and gate_up.shape == (1, 35840) and dense_bf16(gate_up):
            activation = self.ops.swiglu(gate_up)
        else:
            gate, value = gate_up.chunk(2, dim=-1)
            activation = F.silu(gate) * value
        return project(self.ops, self.proj, activation, "mlp_down")


class RavenBlock(nn.Module):
    def __init__(self, config: HuginnConfig):
        super().__init__()
        self.attn = RavenAttention(config)
        self.mlp = RavenMLP(config)
        self.norm_1 = RavenRMSNorm(config)
        self.norm_2 = RavenRMSNorm(config)
        self.norm_3 = RavenRMSNorm(config)
        self.norm_4 = RavenRMSNorm(config)

    def forward(self, x, cos, sin, cache_attention, rotary, normalized=None, next_norm=None):
        if normalized is None:
            normalized = self.norm_1(x)
        attended = self.attn(normalized, cos, sin, cache_attention, rotary)
        residual, normalized = self.norm_2.pair(attended, x, self.norm_3)
        projected = self.mlp(normalized)
        if next_norm is not None:
            return self.norm_4.pair(projected, residual, next_norm)
        return self.norm_4(projected, residual), None


class RavenForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("Huginn requires tensor and pipeline parallel sizes of 1")
        if vllm_config.quant_config is not None or vllm_config.speculative_config is not None:
            raise ValueError("Huginn does not yet support quantization or speculative decoding")
        if (
            config.block_class_name != "SandwichBlock"
            or config.injection_type != "linear"
            or config.state_init != "like-init"
            or config.test_time_noise
            or (config.qk_bias and config.num_attention_heads != config.num_key_value_heads)
        ):
            raise ValueError("Unsupported Huginn checkpoint architecture")

        self.init_std = config.init_values["std"] * config.huginn_init_scale
        if self.init_std > 0 and vllm_config.cache_config.enable_prefix_caching:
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
        self.ops = load_kernels(config, self.transformer.wte.weight)
        backend = None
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
            for i in range(config.num_hidden_layers)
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

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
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
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        pos = self.rope.index_select(1, positions).unsqueeze(2)
        cos, sin = pos.unbind(0)
        rotary = None
        if self.ops is not None and 0 < positions.numel() <= 4:
            rotary = (*self.packed_rope.index_select(1, positions).unbind(0), self.rotary_swap)
        cache_layers = iter(self.cache_layers)
        embedded = inputs_embeds * self.embed_scale
        for block in self.transformer.prelude:
            embedded, _ = block(embedded, cos, sin, next(cache_layers), rotary)

        state = torch.zeros_like(embedded)
        if self.init_std > 0:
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
                state = adapter(torch.cat((state, embedded), dim=-1))
            normalized = None
            for index, block in enumerate(blocks):
                next_norm = blocks[index + 1].norm_1 if decode and index + 1 < len(blocks) else None
                state, normalized = block(state, cos, sin, next(cache_layers), rotary, normalized, next_norm)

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
        # Reserve the final slots for the coda at every recurrence depth.
        for index, block in enumerate(self.transformer.coda, start=-len(self.transformer.coda)):
            state, _ = block(state, cos, sin, self.cache_layers[index], rotary)
        return self.transformer.ln_f(state)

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

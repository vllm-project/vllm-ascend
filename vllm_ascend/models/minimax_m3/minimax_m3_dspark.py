# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Experimental M3.1 Flash DSpark adapter using the existing Ascend protocol.

Only draft model differences are implemented here: Flash norms, MLP,
BF16/MXFP8 weight validation, NPU context KV preparation and optional
A5 draft fusions. Target verification, confidence, batching and cache
metadata use the supplied vLLM/vLLM-Ascend implementations unchanged.

Draft configuration and quantization metadata use upstream normalization.
"""

import weakref
from copy import copy
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, LinearBase
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3Attention,
    DFlashQwen3DecoderLayer,
    _resolve_layer_attention,
)
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkModel
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.minimax_m3.common.dspark import MiniMaxM3DSparkForCausalLM
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

from vllm_ascend.models.minimax_m3.minimax_m3 import MiniMaxM3MLP
from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM
from vllm_ascend.utils import maybe_trans_nz

PREFIX = "language_model.model.dspark."
MXFP8_GROUP_SIZE = 32


def expected_shapes(config):
    h = config["hidden_size"]
    hd = config["head_dim"]
    q = config["num_attention_heads"] * hd
    kv = config["num_key_value_heads"] * hd
    ffn = config["dspark_ffn_hidden_size"]
    n = config["num_hidden_layers"]
    vocab = config["vocab_size"]
    rank = config["dspark_markov_rank"]
    shapes = {
        "fc.weight": [h, h * len(config["dspark_target_layer_ids"])],
        "hidden_norm.weight": [h],
        "norm.weight": [h],
        "markov_head.markov_w1.weight": [vocab, rank],
        "markov_head.markov_w2.weight": [vocab, rank],
        "confidence_head.proj.weight": [1, h + rank],
        "confidence_head.proj.bias": [1],
    }
    for i in range(n):
        p = f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[p + norm + ".weight"] = [h]
        for norm in ("q_norm", "k_norm"):
            shapes[p + "self_attn." + norm + ".weight"] = [hd]
        matrices = {
            "self_attn.q_proj": [q, h],
            "self_attn.k_proj": [kv, h],
            "self_attn.v_proj": [kv, h],
            "self_attn.o_proj": [h, q],
            "mlp.gate_proj": [ffn, h],
            "mlp.up_proj": [ffn, h],
            "mlp.down_proj": [h, ffn],
        }
        for name, shape in matrices.items():
            shapes[p + name + ".weight"] = shape
    return shapes


def validate_header(header, config):
    expected = expected_shapes(config)
    mapped = {}
    entries = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not name.startswith(PREFIX):
            raise ValueError(f"Unexpected tensor outside standalone DSpark: {name}")
        entries[name] = info
    # Use the same upstream mapping for header validation and tensor loading.
    for mapped_name, info in MiniMaxM3DSparkForCausalLM._rename_checkpoint_weights(entries.items()):
        if mapped_name in mapped:
            raise ValueError(f"Duplicate mapped tensor: {mapped_name}")
        mapped[mapped_name] = info
    uses_mxfp8 = any(info["dtype"] == "F8_E4M3" for info in mapped.values())
    quantized = {name: shape for name, shape in expected.items() if name.startswith("layers.") and len(shape) == 2}
    scales = (
        {
            name.removesuffix("weight") + "weight_scale": [
                shape[0],
                (shape[1] + MXFP8_GROUP_SIZE - 1) // MXFP8_GROUP_SIZE,
            ]
            for name, shape in quantized.items()
        }
        if uses_mxfp8
        else {}
    )
    schema = set(expected) | set(scales)
    if set(mapped) != schema:
        raise ValueError(f"Tensor schema mismatch: missing={schema - set(mapped)}, extra={set(mapped) - schema}")
    for name, shape in {**expected, **scales}.items():
        if list(mapped[name]["shape"]) != shape:
            raise ValueError(f"Tensor shape mismatch: {name}, {mapped[name]['shape']} != {shape}")
        dtype = mapped[name]["dtype"]
        expected_dtype = "U8" if name in scales else "F8_E4M3" if uses_mxfp8 and name in quantized else "BF16"
        if dtype != expected_dtype:
            raise ValueError(f"Expected native {expected_dtype} DSpark tensor, got {name}: {dtype}")
    return mapped


def iter_draft_weights(weights, config):
    # Keep header-only configuration preparation independent of Torch imports.
    import torch

    tensors = {}
    for name, value in weights:
        if name in tensors:
            raise ValueError(f"Duplicate input tensor: {name}")
        tensors[name] = value
    header = {}
    for name, value in tensors.items():
        header[name] = {
            "shape": list(value.shape),
            "dtype": {torch.bfloat16: "BF16", torch.float8_e4m3fn: "F8_E4M3", torch.uint8: "U8"}.get(
                value.dtype, str(value.dtype)
            ),
        }
    validate_header(header, config)
    yield from MiniMaxM3DSparkForCausalLM._rename_checkpoint_weights(tensors.items())


def _use_dspark_fusion(vllm_config):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.triton_utils import HAS_TRITON

    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    parallel = vllm_config.parallel_config
    return (
        HAS_TRITON
        and vllm_config.compilation_config.cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        and not vllm_config.speculative_config.enforce_eager
        and parallel.tensor_parallel_size == parallel.prefill_context_parallel_size == 1
        and vllm_config.kv_transfer_config is None
        and get_ascend_device_type() == AscendDeviceType.A5
    )


class DSparkDraftAttention(DFlashQwen3Attention):
    def __init__(self, *args, **kwargs):
        from vllm_ascend.attention.fa_v1 import AscendFlashAttentionImpl

        super().__init__(*args, **kwargs)
        impl = self.attn.impl
        self.fuse_kv = (
            type(impl) is AscendFlashAttentionImpl
            and not impl.use_bnsd_kv_cache
            and impl.kv_sharing_target_layer_name is None
            and (self.num_heads, self.num_kv_heads, self.head_dim) == (64, 4, 128)
            and self.rotary_emb.is_neox_style
            and self.rotary_emb.rotary_dim == 64
            and kwargs["rms_norm_eps"] == 1e-6
            and self.v_scale is None
        )
        if self.fuse_kv:
            _register_dspark_query()
            # Resolve the current model from the forward context without a module cycle.
            self.attn._dspark_owner = weakref.ref(self)

    def _can_write(self, x, positions, slots):
        from vllm_ascend.ops.triton.spec_decode.minimax_dspark_qknorm_rope_cache import (
            supports_minimax_dspark_qknorm_rope_cache,
        )

        cache = self.attn.kv_cache
        return (
            slots is not None
            and len(cache) == 2
            and self.q_norm.weight.dtype == self.k_norm.weight.dtype == torch.bfloat16
            and supports_minimax_dspark_qknorm_rope_cache(
                x, self.rotary_emb.cos_sin_cache, positions, slots, cache[0], cache[1]
            )
        )

    def _write_kv(self, x, positions, slots, with_q=False):
        from vllm_ascend.ops.triton.spec_decode.minimax_dspark_qknorm_rope_cache import minimax_dspark_qknorm_rope_cache

        cache = self.attn.kv_cache
        qg = 1.0 + self.q_norm.weight if with_q else None
        return minimax_dspark_qknorm_rope_cache(
            x, 1.0 + self.k_norm.weight, self.rotary_emb.cos_sin_cache, positions, slots, cache[0], cache[1], qg
        )

    def store_context_kv(self, x, positions, slots):
        if not self.fuse_kv or torch.compiler.is_compiling() or not self._can_write(x, positions, slots):
            return False
        self._write_kv(x, positions, slots)
        return True

    def forward(self, positions, hidden_states):
        if not self.fuse_kv:
            return super().forward(positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        output = torch.ops.vllm.m31_dspark_query(qkv, positions, _encode_layer_name(self.attn.layer_name))
        return self.o_proj(output)[0]


def _dspark_query(x: torch.Tensor, positions: torch.Tensor, name: LayerNameType) -> torch.Tensor:
    from vllm.model_executor.layers.attention.attention import get_attention_context

    from vllm_ascend.attention.utils import notify_kv_cache_written

    # Read slots at execution time. Tracing sees no draft slots yet.
    metadata, inner, _, _ = get_attention_context(_resolve_layer_name(name))
    layer = inner._dspark_owner()
    if (
        metadata is not None
        and metadata.flash_attn_plan is not None
        and metadata.num_actual_tokens == x.shape[0]
        and layer._can_write(x, positions, metadata.slot_mapping)
    ):
        q = layer._write_kv(x, positions, metadata.slot_mapping, with_q=True)
        notify_kv_cache_written()
        return inner(q, None, None)

    # Dummy and padded batches still need the original attention and cache semantics.
    q, k, v = x.split([layer.q_size, layer.kv_size, layer.kv_size], dim=-1)
    q = layer.q_norm(q.unflatten(-1, (-1, layer.head_dim))).view(q.shape)
    k = layer.k_norm(k.unflatten(-1, (-1, layer.head_dim))).view(k.shape)
    q, k = layer.rotary_emb(positions, q, k)
    return inner(q, k, v)


def _dspark_query_fake(x, positions, name):
    return x.new_empty((x.shape[0], 8192))


@cache
def _register_dspark_query():
    direct_register_custom_op("m31_dspark_query", _dspark_query, fake_impl=_dspark_query_fake)


class MiniMaxFlashDraftLayer(DFlashQwen3DecoderLayer):
    def __init__(self, vllm_config, *, config, layer_idx, cache_config=None, quant_config=None, prefix=""):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)
        # DSpark retains the target ModelConfig for layer offsets and vocabulary.
        # Expose the actual draft only while constructing its attention layers,
        # so backend selection does not depend on the loader's model tag.
        attn_config = copy(vllm_config)
        attn_config.model_config = vllm_config.speculative_config.draft_model_config
        attention_cls = DSparkDraftAttention if _use_dspark_fusion(vllm_config) else DFlashQwen3Attention
        with set_current_vllm_config(attn_config, prefix=prefix):
            self.self_attn = attention_cls(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                rope_parameters=dict(config.rope_parameters),
                max_position=config.max_position_embeddings,
                head_dim=config.head_dim,
                rms_norm_eps=config.rms_norm_eps,
                attention_bias=False,
                sliding_window=sliding_window,
                causal=causal,
                is_neox_style=True,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        self.context_writer = getattr(self.self_attn, "store_context_kv", None)
        self.self_attn.q_norm = GemmaRMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.self_attn.k_norm = GemmaRMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.mlp = MiniMaxM3MLP(
            config,
            intermediate_size=config.dspark_ffn_hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class MiniMaxFlashDSparkModel(Qwen3DSparkModel):
    decoder_layer_cls = MiniMaxFlashDraftLayer
    quant_config_mapper = WeightsMapper(orig_to_new_prefix={PREFIX: "model."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        config = self.config
        if self.use_aux_hidden_state:
            # Keep DFlash's input width and checkpoint prefix, but shard the FC output across TP.
            self.fc: LinearBase = ColumnParallelLinear(
                self.fc.input_size,
                self.fc.output_size,
                bias=False,
                return_bias=False,
                params_dtype=self.fc.params_dtype,
                quant_config=self.quant_config,
                prefix=self.fc.prefix,
                gather_output=True,
            )
        for name, choice in (
            ("hidden_norm", getattr(config, "dspark_hidden_norm_type", "gemma")),
            ("norm", getattr(config, "dspark_final_norm_type", "gemma")),
        ):
            if choice not in ("rms", "gemma"):
                raise ValueError(f"Explicit draft norm type required for {name}")
            cls = GemmaRMSNorm if choice == "gemma" else RMSNorm
            setattr(self, name, cls(config.hidden_size, eps=config.rms_norm_eps))

    def _build_fused_kv_buffers(self):
        # Native MXFP8 projections retain their packed weights and scales.
        if self.quant_config is None:
            super()._build_fused_kv_buffers()

    def context_kv_modules(self) -> list[nn.Module]:
        # The quantized writer reads packed per-layer weights without fused buffers.
        if self.quant_config is not None:
            return [self]
        return super().context_kv_modules()

    def precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping=None):
        # Use the actual norm modules (including Gemma's +1) and assign RoPE's
        # returned output. This remains correct for out-of-place NPU RoPE.
        length = context_states.shape[0]
        normalized = self.hidden_norm(context_states)
        if self.quant_config is None:
            if not hasattr(self, "_num_attn_layers"):
                self._build_fused_kv_buffers()
            layers, nkv, hd = self._num_attn_layers, self._num_kv_heads, self._head_dim
            kv = F.linear(normalized, self._fused_kv_weight, self._fused_kv_bias)
            kv = kv.view(length, layers, 2, nkv, hd).permute(2, 1, 0, 3, 4).contiguous()
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            nkv, hd = attn.num_kv_heads, attn.head_dim
            slots = context_slot_mapping[i] if isinstance(context_slot_mapping, (list, tuple)) else context_slot_mapping
            if self.quant_config is not None:
                qkv, _ = attn.qkv_proj(normalized)
                if layer.context_writer is not None and layer.context_writer(qkv, context_positions, slots):
                    continue
                _, keys, values = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
                keys, values = keys.reshape(length, nkv, hd), values.reshape(length, nkv, hd)
            else:
                keys, values = kv[0, i], kv[1, i]
            keys = attn.k_norm(keys).reshape(length, nkv * hd)
            keys, _ = attn.rotary_emb(context_positions, keys, None)
            if slots is None:
                continue
            inner = attn.attn
            inner.impl.do_kv_cache_update(inner, keys.view(length, nkv, hd), values, inner.kv_cache, slots)


class MiniMaxFlashDSparkForCausalLM(AscendQwen3DSparkForCausalLM):
    model_cls = MiniMaxFlashDSparkModel

    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.speculative_config.draft_model_config.hf_config
        if not config.use_gemma_norm:
            raise ValueError("Unexpected MiniMax draft decoder semantics")
        if getattr(config, "dspark_hybrid_context_fusion", False):
            raise ValueError("Hybrid context fusion is not implemented by this adapter")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if config.vocab_size != self.target_vocab_size:
            raise ValueError("The unembedded Flash draft must match target vocabulary")
        self._markov_argmax = None
        if _use_dspark_fusion(vllm_config) and config.vocab_size == 200064 and self.draft_id_to_target_id is None:
            from vllm_ascend.ops.triton.spec_decode.fused_add_argmax_to_blk import DSparkArgmax

            self._markov_argmax = DSparkArgmax(
                vllm_config.scheduler_config.max_num_seqs,
                config.vocab_size,
                self.model.markov_head.markov_w2.weight.device,
            )

    def sample_markov_chain(self, spec, base_logits, prev, idx_map, sample_pos, out_tokens, *, prev_indices=None):
        # Upstream handles top-k before this hook. Only greedy full-vocabulary
        # sampling can skip the logits consumers and use packed IDs directly.
        if (
            self._markov_argmax is None
            or spec.draft_logits is not None
            or not spec.use_confidence_head
            or spec.acceptance_estimator is not None
            or base_logits.shape[1:] != (7, 200064)
            or base_logits.dtype != torch.bfloat16
            or base_logits.stride(-1) != 1
            or base_logits.device != self._markov_argmax.prev.device
            or not 0 < base_logits.size(0) <= self._markov_argmax.prev.numel()
        ):
            return None

        if prev_indices is not None:
            prev = prev[prev_indices]
        embeds = []
        for i in range(spec.num_speculative_steps):
            embed = self.markov_embed(prev)
            embeds.append(embed)
            bias = self.markov_bias(embed)
            logits, column = base_logits[:, i], out_tokens[:, i]
            if bias.dtype == logits.dtype and bias.shape == logits.shape and bias.stride(-1) == 1:
                prev = self._markov_argmax(logits, bias, column)
            else:
                # Preserve type promotion without restarting a partially written chain.
                prev = spec._sample_logits(logits + bias, idx_map[:, i], sample_pos[:, i], i)
                column.copy_(prev)
        return torch.stack(embeds, dim=1)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        weight = self.model.markov_head.markov_w2.weight
        weight.data = maybe_trans_nz(weight.data)

    def load_weights(self, weights):
        normalized = iter_draft_weights(weights, self.config.to_dict())
        return super().load_weights(normalized)

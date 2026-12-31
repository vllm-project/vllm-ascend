# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Experimental M3.1 Flash DSpark adapter using the existing Ascend protocol.

Only draft model differences are implemented here: Flash norms, MLP,
BF16/MXFP8 weight validation and NPU context KV preparation.
Target verification, Markov drafting, confidence, batching and cache
metadata use the supplied vLLM/vLLM-Ascend implementations unchanged.

Draft configuration and quantization metadata use upstream normalization.
"""

from contextlib import contextmanager
from copy import copy

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import set_current_vllm_config
from vllm.distributed import get_tp_group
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

from vllm_ascend.models.minimax_m3.dspark_kv import build_dspark_kv, can_build_dspark_kv, try_store_dspark_kv
from vllm_ascend.models.minimax_m3.dspark_pp import PREFILL_ROWS, project_local_rows, use_token_parallel_fc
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
        with set_current_vllm_config(attn_config, prefix=prefix):
            self.self_attn = DFlashQwen3Attention(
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
        self.token_parallel_fc = self.use_aux_hidden_state and use_token_parallel_fc(kwargs["vllm_config"])
        self._can_build_dspark_kv = self.token_parallel_fc and can_build_dspark_kv(kwargs["vllm_config"])
        self._dspark_kv = None
        self._full_pp_prefill = False
        if self.use_aux_hidden_state and not self.token_parallel_fc:
            # Different token rows require DFlash's replicated BF16 projection.
            # Keep the column-parallel projection for all other configurations.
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
        else:
            self._dspark_kv = build_dspark_kv(self)

    def context_kv_modules(self) -> list[nn.Module]:
        # Keep the per-layer projections for tails and unsupported KV layouts.
        if self.quant_config is not None:
            return [self]
        return super().context_kv_modules()

    def precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping=None):
        # Use the actual norm modules (including Gemma's +1) and assign RoPE's
        # returned output. This remains correct for out-of-place NPU RoPE.
        if isinstance(context_slot_mapping, (list, tuple)) and len(context_slot_mapping) != len(self.layers):
            raise ValueError("Expected one context slot mapping per draft layer")
        length = context_states.shape[0]
        normalized = self.hidden_norm(context_states)
        if (
            length == PREFILL_ROWS
            and self._full_pp_prefill
            and try_store_dspark_kv(self, normalized, context_positions, context_slot_mapping, is_full_batch=True)
        ):
            return
        if self.quant_config is None:
            if not hasattr(self, "_num_attn_layers"):
                self._build_fused_kv_buffers()
            layers, nkv, hd = self._num_attn_layers, self._num_kv_heads, self._head_dim
            kv = F.linear(normalized, self._fused_kv_weight, self._fused_kv_bias)
            kv = kv.view(length, layers, 2, nkv, hd).permute(2, 1, 0, 3, 4).contiguous()
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            nkv, hd = attn.num_kv_heads, attn.head_dim
            if self.quant_config is not None:
                qkv, _ = attn.qkv_proj(normalized)
                _, keys, values = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
                keys, values = keys.reshape(length, nkv, hd), values.reshape(length, nkv, hd)
            else:
                keys, values = kv[0, i], kv[1, i]
            keys = attn.k_norm(keys).reshape(length, nkv * hd)
            keys, _ = attn.rotary_emb(context_positions, keys, None)
            if context_slot_mapping is None:
                continue
            slots = context_slot_mapping[i] if isinstance(context_slot_mapping, (list, tuple)) else context_slot_mapping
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

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        weight = self.model.markov_head.markov_w2.weight
        weight.data = maybe_trans_nz(weight.data)

    @contextmanager
    def project_sharded_context(self, input_batch, last_hidden_states, parts):
        """Stage a full projection and scope KV fusion to the same proposal."""
        if input_batch.num_tokens != PREFILL_ROWS or input_batch.num_tokens_after_padding != PREFILL_ROWS:
            raise ValueError("DSpark shards require an unpadded prefill batch")
        tp = get_tp_group()
        fc = self.model.fc
        if (
            not self.model.token_parallel_fc
            or fc.weight.dtype != torch.bfloat16
            or fc.weight.shape != (fc.output_size, fc.input_size)
        ):
            # An unexpected weight layout still needs matching rows on all ranks.
            full = [tp.all_gather(part, dim=0) for part in parts[:2]] + parts[2:]
            yield last_hidden_states, full
            return
        projected = project_local_rows(self.combine_hidden_states, parts, tp)
        self.model._full_pp_prefill = True
        try:
            # With no remaining taps DFlash stages the projection directly.
            yield projected, None
        finally:
            self.model._full_pp_prefill = False

    def load_weights(self, weights):
        if hasattr(self, "model"):
            self.model._dspark_kv = None
        normalized = iter_draft_weights(weights, self.config.to_dict())
        return super().load_weights(normalized)

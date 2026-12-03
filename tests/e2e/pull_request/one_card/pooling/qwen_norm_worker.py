"""Test-only worker variants for the Qwen2 single-card classification diagnostic."""

import os
import socket
from types import MethodType

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from vllm_ascend.ops.layernorm import AscendRMSNorm
from vllm_ascend.utils import enable_custom_op
from vllm_ascend.worker.worker import NPUWorker


def ascend_norm(norm, hidden_states):
    return AscendRMSNorm.forward_oot(norm, hidden_states)


def add_norm(norm, update, residual):
    # The Transformers decoder keeps a leading batch dimension. The old native
    # model passed [tokens, hidden_size] to the same Ascend implementation.
    width = update.shape[-1]
    normalized, added = AscendRMSNorm.forward_oot(norm, update.reshape(-1, width), residual.reshape(-1, width))
    return normalized.reshape_as(update), added.reshape_as(residual)


def fused_decoder(layer, hidden_states, **attention_kwargs):
    if isinstance(hidden_states, tuple):
        update, residual = hidden_states
        hidden_states, residual = add_norm(layer.input_layernorm, update, residual)
    else:
        residual = hidden_states
        hidden_states = ascend_norm(layer.input_layernorm, hidden_states)
    hidden_states, _ = layer.self_attn(hidden_states=hidden_states, **attention_kwargs)
    hidden_states, residual = add_norm(layer.post_attention_layernorm, hidden_states, residual)
    # Delay the MLP residual add until the next input norm (or the final norm).
    return layer.mlp(hidden_states), residual


def fused_final_norm(norm, pair):
    normalized, _ = add_norm(norm, *pair)
    return normalized


class DefaultWorker(NPUWorker):
    variant = "default"

    def load_model(self):
        super().load_model()
        model = self.model_runner.get_model()
        (decoder,) = [
            module
            for module in model.modules()
            if isinstance(getattr(module, "layers", None), torch.nn.ModuleList)
            and len(module.layers)
            and isinstance(module.layers[0], Qwen2DecoderLayer)
        ]
        assert len(decoder.layers) == decoder.config.num_hidden_layers
        assert all(isinstance(layer, Qwen2DecoderLayer) for layer in decoder.layers)
        norms = [norm for layer in decoder.layers for norm in (layer.input_layernorm, layer.post_attention_layernorm)]
        norms.append(decoder.norm)
        self.norm_info = {
            "variant": self.variant,
            "host": socket.gethostname(),
            "chip": torch.npu.get_device_name(torch.npu.current_device()),
            "device": torch.npu.current_device(),
            "visible": os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
            "original_norms": sorted({type(norm).__name__ for norm in norms}),
            "norm_count": len(norms),
            "fused_sites": len(norms) - 1 if self.variant == "fused" else 0,
            "ascend_custom_op": enable_custom_op(),
        }
        if self.variant == "default":
            return
        for norm in norms:
            assert getattr(norm, "tp_size", 1) == 1
            assert getattr(norm, "bias", None) is None
            norm.bias = None
            norm.bias_loaded = False
            if self.variant == "norm_only":
                norm.forward = MethodType(ascend_norm, norm)
        if self.variant == "fused":
            for layer in decoder.layers:
                layer.forward = MethodType(fused_decoder, layer)
            decoder.norm.forward = MethodType(fused_final_norm, decoder.norm)

    def diagnostic_info(self):
        return self.norm_info


class NormOnlyWorker(DefaultWorker):
    variant = "norm_only"


class FusedWorker(DefaultWorker):
    variant = "fused"

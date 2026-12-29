# SPDX-License-Identifier: Apache-2.0
"""Resolve both sides of the MistralLarge5 rename in vLLM #75716."""

from importlib import import_module

from vllm import ModelRegistry

_legacy = "Mistral5ForCausalLM" not in ModelRegistry.get_supported_archs()
_package = "mistral_large5" if _legacy else "mistral5"
_backend = f"vllm.models.mistral.{_package}.nvidia"
model = import_module(f"{_backend}.model")
moe = import_module(f"{_backend}.moe")
gdp = import_module(f"{_backend}.gdp")
mlp = import_module(f"{_backend}.mlp")

DecoderLayer = model.MistralLarge5DecoderLayer if _legacy else model.Mistral5DecoderLayer
Model = model.MistralLarge5Model if _legacy else model.Mistral5Model
ForConditionalGeneration = (
    model.MistralLarge5ForConditionalGeneration if _legacy else model.Mistral5ForConditionalGeneration
)
ForCausalLM = model.MistralLarge5ForCausalLM if _legacy else model.Mistral5ForCausalLM
get_layer_specs = model.get_ml5_layer_specs if _legacy else model.get_mistral5_layer_specs
map_weight_name = model.map_ml5_weight_name if _legacy else model.map_mistral5_weight_name

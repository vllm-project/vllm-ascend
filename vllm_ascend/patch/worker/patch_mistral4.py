# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Iterable, Iterator
from dataclasses import replace

import torch
from vllm.logger import logger
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.mistral_large_3_eagle import (
    EagleMistralLarge3ForCausalLM,
)
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.models.mistral4 import Mistral4Model
from vllm_ascend.utils import vllm_version_is

FP8_DTYPES = tuple(
    getattr(torch, dtype_name)
    for dtype_name in (
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
    )
    if hasattr(torch, dtype_name)
)

MISTRAL_EAGLE_KV_LORA_RANK = 256
MISTRAL_EAGLE_ROPE_HEAD_DIM = 64
MISTRAL_EAGLE_PADDED_KV_LORA_RANK = 512


def _dequantize_fp8_weight(
    fp8_weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
) -> torch.Tensor:
    scale_shape = tuple(weight_scale_inv.shape)
    if weight_scale_inv.numel() == 1 or (
        fp8_weight.ndim == 3
        and weight_scale_inv.ndim == 3
        and weight_scale_inv.shape[0] == fp8_weight.shape[0]
        and weight_scale_inv.shape[1:] == (1, 1)
    ):
        pass
    else:
        raise ValueError(
            f"Unexpected Mistral 4 fp8 inverse-scale shape: weight={tuple(fp8_weight.shape)}, scale={scale_shape}"
        )

    return fp8_weight.to(dtype=torch.bfloat16) * weight_scale_inv.to(dtype=torch.bfloat16)


def _fp8_dequant_weight_iter(
    weights: Iterable[tuple[str, torch.Tensor]],
    checkpoint_label: str = "Mistral 4",
) -> Iterator[tuple[str, torch.Tensor]]:
    pending_weights: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    converted_tensors = 0
    converted_elements = 0
    skipped_activation_scales = 0

    for name, loaded_weight in weights:
        if name.endswith(("activation_scale", ".input_scale", ".qscale_act")):
            skipped_activation_scales += 1
            continue

        if name.endswith("_scale_inv"):
            weight_name = name[: -len("_scale_inv")]
        elif name.endswith(".weight_scale"):
            # Mistral3's outer weight mapper renames dense
            # `weight_scale_inv` tensors before dispatching to the text model.
            weight_name = name[: -len("_scale")]
        elif name.endswith(".qscale_weight"):
            weight_name = name[: -len(".qscale_weight")] + ".weight"
        else:
            weight_name = None

        if weight_name is not None:
            pending_weight = pending_weights.pop(weight_name, None)
            if pending_weight is None:
                pending_scales[name] = loaded_weight
                continue
            loaded_weight = _dequantize_fp8_weight(pending_weight, loaded_weight)
            name = weight_name
            converted_tensors += 1
            converted_elements += loaded_weight.numel()
        elif loaded_weight.dtype in FP8_DTYPES:
            pending_scale = None
            scale_names = [f"{name}_scale_inv", f"{name}_scale"]
            if name.endswith(".weight"):
                scale_names.append(name[: -len(".weight")] + ".qscale_weight")
            for scale_name in scale_names:
                pending_scale = pending_scales.pop(scale_name, None)
                if pending_scale is not None:
                    break
            if pending_scale is None:
                pending_weights[name] = loaded_weight
                continue
            loaded_weight = _dequantize_fp8_weight(loaded_weight, pending_scale)
            converted_tensors += 1
            converted_elements += loaded_weight.numel()

        yield name, loaded_weight

    if pending_weights or pending_scales:
        raise ValueError(
            f"Unpaired {checkpoint_label} fp8 weight/scale tensors: "
            f"pending_weights={sorted(pending_weights)}, "
            f"pending_scales={sorted(pending_scales)}"
        )

    logger.info(
        "Dequantized %d %s fp8 tensors (%d elements) to bf16; ignored %d paired activation-scale metadata tensors.",
        converted_tensors,
        checkpoint_label,
        converted_elements,
        skipped_activation_scales,
    )


_ORIGINAL_MISTRAL4_INIT = Mistral4Model.__init__
_ORIGINAL_LOAD_WEIGHTS = Mistral4Model.load_weights
_ORIGINAL_EAGLE_INIT = EagleMistralLarge3ForCausalLM.__init__
_ORIGINAL_EAGLE_LOAD_WEIGHTS = EagleMistralLarge3ForCausalLM.load_weights


def _patched_load_weights(
    self: Mistral4Model,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> set[str]:
    quant_config = getattr(self, "quant_config", None)
    if quant_config is None:
        quant_config = getattr(getattr(self, "vllm_config", None), "quant_config", None)
    if current_platform.device_name == "npu" and quant_config is None:
        weights = _fp8_dequant_weight_iter(weights)
    return _ORIGINAL_LOAD_WEIGHTS(self, weights)


Mistral4Model.load_weights = _patched_load_weights  # type: ignore[method-assign]


def _padded_mla_spec(self: MLAAttention, spec: MLAAttentionSpec, cache_rank: int) -> MLAAttentionSpec:
    expected_head_size = self.kv_lora_rank + self.qk_rope_head_dim
    if spec.head_size != expected_head_size:
        raise ValueError(
            "Unexpected MLA KV cache spec before Mistral EAGLE padding: "
            f"head_size={spec.head_size}, expected={expected_head_size}"
        )
    return replace(spec, head_size=cache_rank + self.qk_rope_head_dim)


def _padded_cache_rank(self: MLAAttention) -> int | None:
    """Physical latent rank of a padded Mistral EAGLE draft layer, if any.

    ``_patched_eagle_init`` stores the rank on the attention implementation.
    Layers without it, including ones whose implementation has not been
    attached yet, keep the upstream spec untouched.
    """
    impl = getattr(self, "impl", None)
    cache_rank = getattr(impl, "kv_cache_lora_rank", None)
    if cache_rank is None or cache_rank == self.kv_lora_rank:
        return None
    return cache_rank


def _patched_mla_get_kv_cache_spec(self: MLAAttention, vllm_config):
    spec = _ORIGINAL_MLA_GET_KV_CACHE_SPEC(self, vllm_config)
    cache_rank = _padded_cache_rank(self)
    if cache_rank is None:
        return spec
    return _padded_mla_spec(self, spec, cache_rank)


def _patched_mla_get_kv_cache_config(self: MLAAttention, vllm_config):
    config = _ORIGINAL_MLA_GET_KV_CACHE_CONFIG(self, vllm_config)
    if config is None:
        return config
    cache_rank = _padded_cache_rank(self)
    if cache_rank is None:
        return config
    spec = _padded_mla_spec(self, config.spec, cache_rank)
    return replace(config, spec=spec)


if vllm_version_is("0.34.0"):
    _ORIGINAL_MLA_GET_KV_CACHE_SPEC = MLAAttention.get_kv_cache_spec
    MLAAttention.get_kv_cache_spec = _patched_mla_get_kv_cache_spec
else:
    # vLLM main publishes the spec through the layer's KV cache config.
    _ORIGINAL_MLA_GET_KV_CACHE_CONFIG = MLAAttention.get_kv_cache_config
    MLAAttention.get_kv_cache_config = _patched_mla_get_kv_cache_config


def _pad_mistral4_mla_layers(root: torch.nn.Module, label: str) -> None:
    padded_layers = 0
    for module in root.modules():
        if not isinstance(module, MLAAttention):
            continue
        if (
            module.kv_lora_rank == MISTRAL_EAGLE_KV_LORA_RANK
            and module.qk_rope_head_dim == MISTRAL_EAGLE_ROPE_HEAD_DIM
            and getattr(module, "impl", None) is not None
        ):
            module.impl.kv_cache_lora_rank = MISTRAL_EAGLE_PADDED_KV_LORA_RANK
            module.impl.prefill_qk_head_dim = max(
                module.qk_nope_head_dim,
                module.v_head_dim,
            )
            padded_layers += 1

    if padded_layers:
        logger.info(
            "Using a %d-dimension physical MLA KV cache for %d %s layer(s); semantic rank remains %d.",
            MISTRAL_EAGLE_PADDED_KV_LORA_RANK,
            padded_layers,
            label,
            MISTRAL_EAGLE_KV_LORA_RANK,
        )


def _patched_mistral4_init(
    self: Mistral4Model,
    *,
    vllm_config,
    prefix: str = "",
) -> None:
    _ORIGINAL_MISTRAL4_INIT(self, vllm_config=vllm_config, prefix=prefix)
    if current_platform.device_name != "npu":
        return
    _pad_mistral4_mla_layers(self, "Mistral 4 target")


Mistral4Model.__init__ = _patched_mistral4_init  # type: ignore[method-assign]


def _patched_eagle_init(
    self: EagleMistralLarge3ForCausalLM,
    *,
    vllm_config,
    prefix: str = "",
) -> None:
    _ORIGINAL_EAGLE_INIT(self, vllm_config=vllm_config, prefix=prefix)
    if current_platform.device_name != "npu":
        return
    _pad_mistral4_mla_layers(self.model, "Mistral EAGLE draft")


EagleMistralLarge3ForCausalLM.__init__ = _patched_eagle_init


def _patched_eagle_load_weights(
    self: EagleMistralLarge3ForCausalLM,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> set[str]:
    if current_platform.device_name == "npu" and self.quant_config is None:
        # EagleMistralLarge3Model builds only the two draft layers instead of
        # calling DeepseekV2Model.__init__, but it reuses that class's loader.
        # Set the two loader-only fields explicitly. vLLM >= 0.34.0 already
        # initializes both with the same values, so this only pins them.
        self.model.use_mha = False
        eplb_config = getattr(self.model.vllm_config.parallel_config, "eplb_config", None)
        self.model.num_redundant_experts = eplb_config.num_redundant_experts if eplb_config is not None else 0
        weights = _fp8_dequant_weight_iter(weights, "Mistral native EAGLE")
    return _ORIGINAL_EAGLE_LOAD_WEIGHTS(self, weights)


EagleMistralLarge3ForCausalLM.load_weights = _patched_eagle_load_weights
EagleMistralLarge3ForCausalLM._embed_text_input_ids = (  # type: ignore[attr-defined]
    SupportsMultiModal._embed_text_input_ids
)
EagleMistralLarge3ForCausalLM._has_oov_mm_tokens = False  # type: ignore[attr-defined]

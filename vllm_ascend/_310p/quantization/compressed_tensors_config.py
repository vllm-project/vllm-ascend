#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""310P override for LLM-Compressor (compressed_tensors) quantization config.

The generic :class:`AscendCompressedTensorsConfig` resolves schemes through the
STANDARD scheme registry and falls back to the STANDARD unquantized FusedMoE
method. On 310P both of those are wrong: the 310P chip exposes its own local
scheme registry (``vllm_ascend._310p.quantization.methods``) and its own
unquantized FusedMoE method (``AscendUnquantizedFusedMoEMethod310``). This
subclass keeps every compressed-tensors parsing/detection behaviour from the
generic config and only redirects those two resolution points.
"""

from typing import Any, Optional

import torch
from vllm.logger import logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from vllm_ascend._310p.quantization.methods.registry import get_scheme_class as get_310p_scheme_class
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.configs.compressed_tensors_config import AscendCompressedTensorsConfig
from vllm_ascend.quantization.methods import AscendLinearScheme, AscendMoEScheme
from vllm_ascend.quantization.utils import is_fused_moe_layer
from vllm_ascend.utils import COMPRESSED_TENSORS_METHOD

# On 310P the static W8A8/W8A8S/W8A8SC schemes are tied to the ModelSlim
# checkpoint layout (they read deq_scale/quant_bias/input_offset), which a
# compressed-tensors checkpoint does not carry. Only the per-token dynamic
# scheme is self-contained, so everything else is rejected rather than
# silently routed to an incompatible scheme.
_SUPPORTED_310P_QUANT_TYPES = frozenset({"W8A8_DYNAMIC"})


@register_quantization_config(COMPRESSED_TENSORS_METHOD)
class AscendCompressedTensorsConfig310(AscendCompressedTensorsConfig):
    """310P quantization config for LLM-Compressor (compressed_tensors).

    Reuses the generic compressed-tensors parsing and quant-type detection and
    only replaces the scheme registry and the unquantized MoE fallback so they
    resolve to the 310P-local implementations.
    """

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional["QuantizeMethodBase"]:
        from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod, AscendLinearMethod

        if isinstance(layer, LinearBase):
            linear_scheme = self._get_linear_scheme(layer=layer, layer_name=prefix)
            if linear_scheme is None:
                return AscendUnquantizedLinearMethod()
            layer.scheme = linear_scheme
            logger.info_once("Using 310P compressed-tensors quantization (W8A8_DYNAMIC).")
            return AscendLinearMethod(linear_scheme)

        if is_fused_moe_layer(layer):
            from vllm_ascend._310p.fused_moe.fused_moe import AscendUnquantizedFusedMoEMethod310

            layer_name = prefix + ".0.gate_proj"
            moe_scheme = self._get_moe_scheme(layer=layer, layer_name=layer_name)
            if moe_scheme is None:
                return AscendUnquantizedFusedMoEMethod310(layer.moe_config)
            layer.scheme = moe_scheme
            logger.info_once("Using 310P compressed-tensors quantization (W8A8_DYNAMIC).")
            return AscendFusedMoEMethod(moe_scheme, layer.moe_config)

        if isinstance(layer, VocabParallelEmbedding):
            if self.get_scheme_dict(layer, prefix) is not None:
                raise NotImplementedError(
                    f"Quantizing the VocabParallelEmbedding layer ({prefix}) is not available on 310P."
                )
            from vllm_ascend._310p.ops.vocab_parallel_embedding import AscendUnquantizedEmbeddingMethod310

            return AscendUnquantizedEmbeddingMethod310()

        return None

    def _create_scheme_for_layer_type(
        self,
        weight_quant: Any,
        input_quant: Any | None,
        format: str | None,
        layer_type: str,
    ) -> AscendLinearScheme | AscendMoEScheme:
        """Resolve the scheme through the 310P-local registry instead of the
        STANDARD registry used by the generic config."""
        quant_type = self._detect_quant_type(weight_quant, input_quant, format)

        scheme_cls = (
            get_310p_scheme_class(quant_type, layer_type) if quant_type in _SUPPORTED_310P_QUANT_TYPES else None
        )
        if scheme_cls is None:
            raise NotImplementedError(
                f"310P only supports W8A8_DYNAMIC compressed-tensors, got {quant_type}/{layer_type}."
            )

        return scheme_cls()

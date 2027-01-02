#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import torch
from vllm import envs as vllm_envs
from vllm.config import get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)

from vllm_ascend._310p.quantization.methods.registry import (
    get_scheme_class,
)
from vllm_ascend.quantization.configs.modelslim_config import (
    AscendModelSlimConfig,
    get_quant_type_for_layer,
)
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod, AscendLinearMethod
from vllm_ascend.quantization.utils import is_fused_moe_layer
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD


def create_scheme_for_layer(
    quant_type: str,
    prefix: str,
    layer_type: str,
):
    """Create a quantization scheme instance for a layer.

    Args:
        quant_type: The quantization type string (e.g., "W8A8_DYNAMIC").
        prefix: The layer prefix.
        layer_type: The type of layer ("linear", "moe", "attention").

    Returns:
        An instance of the appropriate quantization scheme class.
    """
    logger.info_once("Using vLLM Ascend ModelSlim quantization.")
    if quant_type is None:
        err_msg = f"Could not determine quantization type for layer {prefix} (layer_type={layer_type})."
        logger.error(err_msg)
        raise ValueError(err_msg)

    # Use registry to get scheme class
    scheme_cls = get_scheme_class(quant_type, layer_type)
    if scheme_cls is not None:
        return scheme_cls()

    err_msg = f"Unsupported quant_type={quant_type} for layer_type={layer_type}."
    logger.error(err_msg)
    raise NotImplementedError(err_msg)


@register_quantization_config(ASCEND_QUANTIZATION_METHOD)
class AscendModelSlimConfig310(AscendModelSlimConfig):
    """310P override for ModelSlim quantization config.

    - Uses 310P-local scheme registry to create scheme by (quant_type, layer_type).
    - MUST keep packed_modules_mapping behavior consistent with base, otherwise
      fused modules (qkv_proj / gate_up_proj) will miss and fallback to base,
      causing NZ/transpose issues on 310P.
    """

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        vllm_config = get_current_vllm_config()
        model_type = vllm_config.model_config.hf_config.model_type

        self._update_packed_modules_mapping(model_type)

        prefix = self.quant_prefix_mapper(model_type, prefix)
        quant_type = get_quant_type_for_layer(self.quant_description, prefix, self.packed_modules_mapping)

        if isinstance(layer, LinearBase):
            if quant_type is None:
                from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

                logger.debug("Select AscendUnquantizedLinearMethod for %s (layer=%s)", prefix, "LinearBase")
                return AscendUnquantizedLinearMethod()

            scheme = create_scheme_for_layer(quant_type, prefix, "linear")
            logger.debug("Select AscendLinearMethod for %s (layer=%s)", prefix, "LinearBase")
            return AscendLinearMethod(scheme)

        elif is_fused_moe_layer(layer):
            from .methods.n16_g128 import N16_FORMAT, N16FusedMoEMethod

            # A model without an experts mapping can otherwise ignore split entries.
            if quant_type == N16_FORMAT or any(
                value == N16_FORMAT and key.startswith(prefix + ".") for key, value in self.quant_description.items()
            ):
                keys = {key for key in self.quant_description if key == prefix or key.startswith(prefix + ".")}
                if keys != {prefix + ".weight"} or quant_type != N16_FORMAT:
                    raise ValueError(f"N16 requires a single {prefix}.weight declaration")
                # The external ops are registered in the calling process only and have no graph contract.
                parallel = vllm_config.parallel_config
                if (
                    not vllm_config.model_config.enforce_eager
                    or vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
                    or vllm_envs.VLLM_ENABLE_V1_MULTIPROCESSING
                    or parallel.distributed_executor_backend != "uni"
                    or parallel.world_size != 1
                    or parallel.data_parallel_size != 1
                ):
                    raise ValueError("N16 requires eager execution, no graphs and a single in-process uni worker")
                return N16FusedMoEMethod(create_scheme_for_layer(quant_type, prefix, "moe"), layer.moe_config)

            if quant_type is None:
                from vllm_ascend._310p.fused_moe.fused_moe import AscendUnquantizedFusedMoEMethod310

                logger.debug("Select AscendUnquantizedFusedMoEMethod310 for %s (layer=%s)", prefix, "FusedMoE")
                return AscendUnquantizedFusedMoEMethod310(layer.moe_config)
            scheme = create_scheme_for_layer(quant_type, prefix, "moe")
            logger.debug("Select AscendFusedMoEMethod for %s (layer=%s)", prefix, "FusedMoE")
            return AscendFusedMoEMethod(scheme, layer.moe_config)

        elif isinstance(layer, VocabParallelEmbedding):
            if quant_type is not None:
                raise NotImplementedError(
                    f"Quantization type {quant_type} for VocabParallelEmbedding is not supported on 310P."
                )
            from vllm_ascend._310p.ops.vocab_parallel_embedding import AscendUnquantizedEmbeddingMethod310

            logger.debug(
                "Select AscendUnquantizedEmbeddingMethod310 for %s (layer=%s)", prefix, "VocabParallelEmbedding"
            )
            return AscendUnquantizedEmbeddingMethod310()

        logger.debug("No quant method matched for %s, falling back to base", prefix)
        return super().get_quant_method(layer, prefix)

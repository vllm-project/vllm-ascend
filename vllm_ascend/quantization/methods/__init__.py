#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Ascend quantization scheme implementations.

This module provides all quantization scheme implementations for Ascend NPU.
Schemes are automatically registered via the @register_scheme decorator.

Usage:
    from vllm_ascend.quantization.methods import get_scheme_class

    # Get a scheme class by quant_type and layer_type
    scheme_cls = get_scheme_class("W8A8_DYNAMIC", "linear")
    scheme = scheme_cls()
"""

from typing import Any

# Import base classes
from .base import (
    AscendAttentionScheme,
    AscendLinearScheme,
    AscendMoEScheme,
    PreparedLinearInput,
    QuantType,
    WeightSwitchConfig,
    WeightSwitchGatherPart,
    WeightSwitchGatherSpec,
    WeightSwitchMixin,
    WeightSwitchRepeatPart,
    WeightSwitchRepeatSpec,
    WeightSwitchState,
)
from .kv_cache import AscendFAQuantAttentionMethod
from .registry import get_scheme_class, register_scheme
from .w4a4 import (
    AscendW4A4FlatQuantDynamicLinearMethod,
    AscendW4A4LaosDynamicLinearMethod,
    AscendW4A4MXFP4DynamicFusedMoEMethod,
    AscendW4A4MXFP4DynamicLinearMethod,
    AscendW4A4MXFP4FlatQuantDynamicLinearMethod,
)
from .w4a8 import (
    AscendW4A8DynamicFusedMoEMethod,
    AscendW4A8DynamicLinearMethod,
    AscendW4A8MXFPDSDynamicFusedMoEMethod,
    AscendW4A8MXFPDynamicFusedMoEMethod,
    AscendW4A8MXFPDynamicLinearMethod,
)
from .w8a8 import (
    AscendFp8BlockFusedMoEMethod,
    AscendFp8BlockLinearMethod,
    AscendNativeFp8BlockFusedMoEMethod,
    AscendNativeFp8BlockLinearMethod,
    AscendW8A8DynamicFusedMoEMethod,
    AscendW8A8DynamicLinearMethod,
    AscendW8A8FP8DynamicFusedMoEMethod,
    AscendW8A8FP8DynamicLinearMethod,
    AscendW8A8HIF8DynamicFusedMoEMethod,
    AscendW8A8HIF8DynamicLinearMethod,
    AscendW8A8HIF8FusedMoEMethod,
    AscendW8A8HIF8LinearMethod,
    AscendW8A8LinearMethod,
    AscendW8A8MXFP8DSDynamicLinearMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
    AscendW8A8PDMixLinearMethod,
    resolve_block_scales,
)
from .wna16 import (
    AscendW4A16FusedMoEMethod,
    AscendW4A16MXFP4FusedMoEMethod,
    AscendW4A16MXFP4LinearMethod,
    AscendW8A16FP8FusedMoEMethod,
    AscendW8A16FP8LinearMethod,
    AscendW8A16LinearMethod,
)


def is_mx_quant_type(instance: Any) -> bool:
    """Checks if the quantization method is a microscaling (MX) type."""
    MX_QUANT_TYPES = (
        AscendW8A8MXFP8DynamicLinearMethod,
        AscendW4A4MXFP4DynamicLinearMethod,
        AscendW4A4MXFP4DynamicFusedMoEMethod,
        AscendW4A4MXFP4FlatQuantDynamicLinearMethod,
        AscendW4A8MXFPDynamicLinearMethod,
        AscendW4A8MXFPDynamicFusedMoEMethod,
        AscendW4A16MXFP4FusedMoEMethod,
        AscendW4A16MXFP4LinearMethod,
    )
    return isinstance(instance, MX_QUANT_TYPES)


__all__ = [
    # Base classes
    "AscendAttentionScheme",
    "AscendLinearScheme",
    "AscendMoEScheme",
    "PreparedLinearInput",
    "QuantType",
    "WeightSwitchConfig",
    "WeightSwitchGatherPart",
    "WeightSwitchGatherSpec",
    "WeightSwitchRepeatPart",
    "WeightSwitchRepeatSpec",
    "WeightSwitchMixin",
    "WeightSwitchState",
    # Registry functions
    "register_scheme",
    "get_scheme_class",
    # Utility functions
    "is_mx_quant_type",
    "resolve_block_scales",
    # Scheme classes
    "AscendW8A8LinearMethod",
    "AscendW8A8DynamicLinearMethod",
    "AscendW8A8DynamicFusedMoEMethod",
    "AscendW8A8FP8DynamicLinearMethod",
    "AscendW8A8FP8DynamicFusedMoEMethod",
    "AscendW8A8HIF8DynamicFusedMoEMethod",
    "AscendW8A8HIF8DynamicLinearMethod",
    "AscendW8A8HIF8FusedMoEMethod",
    "AscendW8A8HIF8LinearMethod",
    "AscendW8A8MXFP8DynamicLinearMethod",
    "AscendW8A8PDMixLinearMethod",
    "AscendW8A16LinearMethod",
    "AscendW8A16FP8LinearMethod",
    "AscendW8A16FP8FusedMoEMethod",
    "AscendW4A8DynamicFusedMoEMethod",
    "AscendW4A8DynamicLinearMethod",
    "AscendW4A16FusedMoEMethod",
    "AscendW4A16MXFP4LinearMethod",
    "AscendW4A4FlatQuantDynamicLinearMethod",
    "AscendW4A4LaosDynamicLinearMethod",
    "AscendFAQuantAttentionMethod",
    "AscendW4A4MXFP4DynamicLinearMethod",
    "AscendW4A4MXFP4DynamicFusedMoEMethod",
    "AscendW4A4MXFP4FlatQuantDynamicLinearMethod",
    "AscendW8A8MXFP8DSDynamicLinearMethod",
    "AscendW4A8MXFPDSDynamicFusedMoEMethod",
    "AscendFp8BlockLinearMethod",
    "AscendFp8BlockFusedMoEMethod",
    "AscendNativeFp8BlockLinearMethod",
    "AscendNativeFp8BlockFusedMoEMethod",
]

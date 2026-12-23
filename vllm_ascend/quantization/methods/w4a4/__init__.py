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
"""W4A4 quantization methods for Ascend NPU."""

from .w4a4_flatquant import AscendW4A4FlatQuantDynamicLinearMethod
from .w4a4_hif4 import AscendW4A4HiF4DynamicFusedMoEMethod, AscendW4A4HiF4DynamicLinearMethod
from .w4a4_laos_dynamic import AscendW4A4LaosDynamicLinearMethod
from .w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod, AscendW4A4MXFP4DynamicLinearMethod
from .w4a4_mxfp4_flatquant import AscendW4A4MXFP4FlatQuantDynamicLinearMethod

__all__ = [
    "AscendW4A4FlatQuantDynamicLinearMethod",
    "AscendW4A4HiF4DynamicFusedMoEMethod",
    "AscendW4A4HiF4DynamicLinearMethod",
    "AscendW4A4LaosDynamicLinearMethod",
    "AscendW4A4MXFP4DynamicFusedMoEMethod",
    "AscendW4A4MXFP4DynamicLinearMethod",
    "AscendW4A4MXFP4FlatQuantDynamicLinearMethod",
]

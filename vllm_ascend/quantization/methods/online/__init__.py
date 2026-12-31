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
"""Ascend load-time recipes. Keep vLLM's own method tables unchanged."""

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8DynamicTokenSym,
    kInt8StaticChannelSym,
)

from vllm_ascend.quantization.method_adapters import AscendOnlineFusedMoEMethod, AscendOnlineLinearMethod

from .int8 import (
    AscendInt8PerChannelOnlineLinearMethod,
    AscendInt8PerChannelOnlineMoEMethod,
    AscendOnlineW8A16LinearMethod,
)

# Only an omitted activation selects the default. Explicit null is a distinct key.
DEFAULT_ACTIVATIONS: dict[QuantKey, QuantKey] = {kInt8StaticChannelSym: kInt8DynamicTokenSym}

_MethodPair = tuple[type[AscendOnlineLinearMethod] | None, type[AscendOnlineFusedMoEMethod] | None]
ONLINE_METHODS: dict[tuple[QuantKey, QuantKey | None], _MethodPair] = {
    (kInt8StaticChannelSym, kInt8DynamicTokenSym): (
        AscendInt8PerChannelOnlineLinearMethod,
        AscendInt8PerChannelOnlineMoEMethod,
    ),
    (kInt8StaticChannelSym, None): (
        AscendOnlineW8A16LinearMethod,
        None,
    ),
}

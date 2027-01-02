#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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

from __future__ import annotations

from tests.e2e.common.spec_decode import read_spec_decode_counts
from tools.spec_decode_metrics import acceptance_rates_per_pos


def calculate_acceptance_per_pos(
    metrics: list,
    num_speculative_tokens: int,
    counter_type: type,
    vector_type: type,
) -> list[float]:
    _, _, accepted, drafted = read_spec_decode_counts(metrics, num_speculative_tokens, counter_type, vector_type)
    return acceptance_rates_per_pos(accepted, drafted)

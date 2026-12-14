#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Pattern-repeat result type and alert labels (from packaged pattern.json)."""

from dataclasses import dataclass

from vllm_ascend.observability.runtime_guard.native_pattern.rules import load_pattern_rules

_COMPILED = load_pattern_rules()
REASONS = _COMPILED["reasons"]  # short on-call labels (JSON title)
RULES = _COMPILED["rules"]  # long rule ids (JSON rule_id)


@dataclass
class Result:
    is_ill: bool = False
    fired_at: int = -1  # raw-token boundary at which the alert is raised
    reason: str = ""  # short on-call title
    rule: str = ""  # long rule id from pattern.json

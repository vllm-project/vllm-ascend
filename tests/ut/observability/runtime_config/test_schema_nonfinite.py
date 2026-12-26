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

from __future__ import annotations

import math

import pytest
from vllm_ascend.observability.runtime_config.schema import (
    ConfigField,
    DetectorSchema,
    coerce_float,
    coerce_int,
    validate_detector_section,
)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_coerce_float_rejects_nonfinite(bad_value: float) -> None:
    with pytest.raises(ValueError, match="finite number"):
        coerce_float(bad_value, "detector.demo.threshold", min_value=0.0)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_coerce_int_rejects_nonfinite(bad_value: float) -> None:
    with pytest.raises(ValueError, match="finite number"):
        coerce_int(bad_value, "detector.demo.window", min_value=1)


def test_validate_detector_section_rejects_inf_float_field() -> None:
    detector_schema = DetectorSchema(
        section_key="demo",
        fields=(
            ConfigField(name="threshold", default=1.0, kind="float", min_value=0.0),
        ),
    )
    section = {"threshold": float("inf")}
    with pytest.raises(ValueError, match="finite number"):
        validate_detector_section(detector_schema, section)


def test_coerce_finite_values_still_succeed() -> None:
    assert coerce_float(1.5, "f", min_value=0.0, max_value=2.0) == 1.5
    assert coerce_float(0, "f", min_value=0.0) == 0.0
    assert coerce_int(3.0, "i", min_value=1) == 3
    assert coerce_int(5, "i", min_value=1) == 5


def test_coerce_int_accepts_large_int_without_overflow() -> None:
    large = 10**400
    assert coerce_int(large, "detector.token_repeat.window", min_value=1) == large

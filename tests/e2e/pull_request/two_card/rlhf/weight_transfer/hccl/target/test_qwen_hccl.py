# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen target HCCL weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN35_CASE,
    WeightUpdateModelCase,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.target import run_weight_transfer_transaction


@pytest.mark.parametrize(
    ("case", "backend", "packed", "reload_mode"),
    [
        *pytest_model_cases(QWEN35_CASE, backends=("hccl",), reload_modes=("layerwise", "direct")),
        *pytest_model_cases(QWEN35_CASE, backends=("hccl",), packed_modes=(True,), reload_modes=("layerwise",)),
    ],
)
def test_hccl_weight_transfer_transaction(
    case: WeightUpdateModelCase, backend: str, packed: bool, reload_mode: str | None
):
    run_weight_transfer_transaction(case, backend, packed, reload_mode)

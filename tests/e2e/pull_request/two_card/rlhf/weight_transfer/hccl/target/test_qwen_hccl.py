# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen target HCCL weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN35_CASE,
    WeightUpdateModelCase,
    pytest_qwen_reload_cases,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction


@pytest.mark.parametrize(("case", "packed", "reload_mode"), pytest_qwen_reload_cases("hccl"))
def test_hccl_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    run_hccl_weight_transfer_transaction(case, packed, reload_mode=reload_mode)


@pytest.mark.e2e_model(QWEN35_CASE.model)
def test_hccl_weight_transfer_load_plan():
    run_hccl_weight_transfer_transaction(QWEN35_CASE, packed=False, reload_mode="direct", use_load_plan=True)

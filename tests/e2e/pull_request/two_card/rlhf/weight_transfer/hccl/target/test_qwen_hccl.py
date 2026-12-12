# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen target HCCL weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN_QUANT_CASES,
    WeightUpdateModelCase,
    pytest_qwen_reload_cases,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.parametrize(("case", "packed", "reload_mode"), pytest_qwen_reload_cases("hccl"))
def test_hccl_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    run_hccl_weight_transfer_transaction(case, packed, reload_mode=reload_mode)


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.parametrize(
    ("case", "packed", "reload_mode"),
    [
        pytest.param(
            case,
            True,
            reload_mode,
            id=f"packed-{case.id}-{reload_mode}",
            marks=pytest.mark.e2e_model(case.model),
        )
        for case in QWEN_QUANT_CASES
        for reload_mode in ("layerwise", "direct")
    ],
)
def test_hccl_quant_weight_transfer(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    # Packed HCCL preserves the low-precision weight/scale dtypes (FP8 or FP4)
    # through opaque byte buffers.
    run_hccl_weight_transfer_transaction(case, packed, reload_mode=reload_mode)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen HCCL weight-transfer coverage, scheduled and timed independently."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN35_W8A8_MXFP_CASE,
    WeightUpdateModelCase,
    pytest_qwen_reload_cases,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import (
    run_hccl_weight_transfer_transaction,
)
from vllm_ascend.utils import is_950


@pytest.mark.parametrize(("case", "packed", "reload_mode"), pytest_qwen_reload_cases("hccl"))
def test_hccl_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    run_hccl_weight_transfer_transaction(case, packed, reload_mode=reload_mode)


@pytest.mark.skipif(not is_950(), reason="MXFP8 weight transfer requires Ascend 950")
@pytest.mark.e2e_model(QWEN35_W8A8_MXFP_CASE.model)
@pytest.mark.parametrize(("case", "packed"), [(QWEN35_W8A8_MXFP_CASE, True)], ids=["packed-qwen35-quant-mxfp8"])
def test_hccl_quant_weight_transfer(case: WeightUpdateModelCase, packed: bool):
    # Packed HCCL preserves FP8 weight/scale dtypes through opaque byte buffers.
    run_hccl_weight_transfer_transaction(case, packed, reload_mode="layerwise")

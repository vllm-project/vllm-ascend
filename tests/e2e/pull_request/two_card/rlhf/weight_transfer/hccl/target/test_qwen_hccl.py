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
from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction


@pytest.mark.parametrize(
    ("case", "packed", "reload_mode"),
    [
        *pytest_model_cases(
            model_cases=(QWEN35_CASE,),
            packed_modes=(False,),
            reload_modes=("layerwise", "direct"),
        ),
        *pytest_model_cases(
            model_cases=(QWEN35_CASE,),
            packed_modes=(True,),
            reload_modes=("layerwise",),
        ),
    ],
)
def test_hccl_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    run_hccl_weight_transfer_transaction(case, packed, reload_mode=reload_mode)


@pytest.mark.e2e_model(QWEN35_CASE.model)
@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
def test_hccl_weight_transfer_load_plan(packed: bool):
    # Direct reload consumes planned writes on the unpack stream, unlike the skipped layerwise case.
    run_hccl_weight_transfer_transaction(
        QWEN35_CASE,
        packed=packed,
        reload_mode="direct",
        use_load_plan=True,
        # Split the Qwen embedding across chunks and reuse both receive slots within each update.
        packed_buffer_size_bytes=128 * 2**20 if packed else None,
    )

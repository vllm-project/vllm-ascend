# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen MXFP target weight transfer over HCCL."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN35_W8A8_MXFP_CASE,
    WeightUpdateModelCase,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.parametrize(
    ("case", "packed", "reload_mode", "update_sequence"),
    pytest_model_cases(
        backend="hccl",
        model_cases=(QWEN35_W8A8_MXFP_CASE,),
        packed_modes=(False, True),
        reload_modes=("direct",),
        update_sequence=(0, 1, 0),
    ),
)
def test_hccl_quant_weight_transfer(
    case: WeightUpdateModelCase, packed: bool, reload_mode: str, update_sequence: tuple[int, ...]
):
    run_hccl_weight_transfer_transaction(
        case,
        packed,
        reload_mode=reload_mode,
        update_sequence=update_sequence,
        check_graph_reuse=True,
        snapshot_method="snapshot_mxfp8_projection",
    )

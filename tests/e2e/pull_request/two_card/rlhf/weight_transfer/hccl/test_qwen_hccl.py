# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen HCCL weight-transfer coverage, scheduled and timed independently."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    PACKED_LANE_SKIP_REASON,
    QWEN3_DFLASH_CASE,
    QWEN3_EAGLE3_CASE,
    QWEN_CASES,
    QWEN_QUANT_CASES,
    WeightUpdateModelCase,
    pytest_reload_cases,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import (
    run_draft_hccl_weight_transfer,
    run_hccl_weight_transfer_transaction,
)
from vllm_ascend.utils import is_950


@pytest.mark.parametrize(("case", "packed", "reload_mode"), pytest_reload_cases("hccl", model_cases=QWEN_CASES))
def test_hccl_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    run_hccl_weight_transfer_transaction(case, packed, reload_mode=reload_mode)


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.parametrize(
    ("case", "packed", "reload_mode"),
    pytest_reload_cases("hccl", model_cases=QWEN_QUANT_CASES, packed=True),
)
def test_hccl_quant_weight_transfer(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    # Packed HCCL preserves the low-precision weight/scale dtypes (FP8 or FP4)
    # through opaque byte buffers.
    run_hccl_weight_transfer_transaction(case, packed, reload_mode=reload_mode)


@pytest.mark.parametrize(
    "packed",
    [False, pytest.param(True, marks=pytest.mark.skip(reason=PACKED_LANE_SKIP_REASON))],
    ids=["unpacked", "packed"],
)
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "aclgraph"])
@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=case.id, marks=pytest.mark.e2e_model(case.target.model))
        for case in (QWEN3_EAGLE3_CASE, QWEN3_DFLASH_CASE)
    ],
)
def test_hccl_draft_then_target_update(tmp_path, monkeypatch, packed, enforce_eager, speculative_case):
    run_draft_hccl_weight_transfer(tmp_path, monkeypatch, packed, enforce_eager, speculative_case)

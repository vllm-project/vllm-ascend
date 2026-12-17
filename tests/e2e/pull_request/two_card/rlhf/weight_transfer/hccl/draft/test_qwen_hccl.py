# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen draft HCCL weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    PACKED_LANE_SKIP_REASON,
    QWEN35_DFLASH_CASE,
    QWEN35_EAGLE3_CASE,
    prepare_qwen35_draft_case,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import run_draft_hccl_weight_transfer


@pytest.mark.parametrize(
    "packed",
    [False, pytest.param(True, marks=pytest.mark.skip(reason=PACKED_LANE_SKIP_REASON))],
    ids=["unpacked", "packed"],
)
@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=f"{case.id}-aclgraph", marks=pytest.mark.e2e_model(case.target.model))
        for case in (QWEN35_EAGLE3_CASE, QWEN35_DFLASH_CASE)
    ],
)
def test_hccl_draft_weight_updates(tmp_path, monkeypatch, packed, speculative_case):
    speculative_case = prepare_qwen35_draft_case(speculative_case, tmp_path)
    run_draft_hccl_weight_transfer(tmp_path, monkeypatch, packed, speculative_case)

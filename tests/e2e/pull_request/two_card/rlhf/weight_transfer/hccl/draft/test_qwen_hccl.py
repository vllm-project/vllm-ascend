# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen draft HCCL weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    PACKED_LANE_SKIP_REASON,
    QWEN3_DFLASH_CASE,
    QWEN3_EAGLE3_CASE,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import run_draft_hccl_weight_transfer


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
def test_hccl_draft_weight_updates(tmp_path, monkeypatch, packed, enforce_eager, speculative_case):
    # Retain one mixed-update regression without adding cold loads to every case.
    run_draft_hccl_weight_transfer(
        tmp_path,
        monkeypatch,
        packed,
        enforce_eager,
        speculative_case,
        check_target_update=speculative_case == QWEN3_EAGLE3_CASE and not enforce_eager and not packed,
    )

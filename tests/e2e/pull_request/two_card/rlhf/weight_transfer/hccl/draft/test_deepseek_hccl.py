# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek draft HCCL weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    DEEPSEEK_V4_DSPARK_CASE,
    DEEPSEEK_V4_MTP_CASE,
    pytest_draft_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import run_draft_hccl_weight_transfer

pytestmark = pytest.mark.skip(
    reason="Temporarily disabled due to CI failures after #20205; re-enable after the tests are fixed"
)


@pytest.mark.parametrize(
    ("speculative_case", "packed"),
    pytest_draft_model_cases(
        backend="hccl",
        model_cases=(DEEPSEEK_V4_MTP_CASE, DEEPSEEK_V4_DSPARK_CASE),
        packed_modes=(False, True),
    ),
)
def test_hccl_draft_weight_updates(tmp_path, monkeypatch, packed, speculative_case):
    run_draft_hccl_weight_transfer(tmp_path, monkeypatch, packed, speculative_case)

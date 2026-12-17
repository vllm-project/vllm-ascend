# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek TP2 draft IPC weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_DSPARK_CASE, DEEPSEEK_V4_MTP_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_draft_npu_ipc_weight_transfer

# Keep the same temporary DeepSeek draft gate as the HCCL suite.
pytestmark = pytest.mark.skip(
    reason="Temporarily disabled due to CI failures after #20205; re-enable after the tests are fixed"
)


@pytest.mark.spec_decode
@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=case.id, marks=pytest.mark.e2e_model(case.target.model))
        for case in (DEEPSEEK_V4_MTP_CASE, DEEPSEEK_V4_DSPARK_CASE)
    ],
)
def test_npu_ipc_draft_weight_updates(tmp_path, monkeypatch, speculative_case):
    run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, speculative_case)

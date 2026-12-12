# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek TP2 draft IPC weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_DSPARK_CASE, DEEPSEEK_V4_MTP_CASE
from tests.e2e.common.rlhf.weight_transfer.draft import hdk_version_supported
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_draft_npu_ipc_weight_transfer

pytestmark = pytest.mark.skipif(
    not hdk_version_supported(),
    reason="DeepSeek draft NPU IPC weight transfer requires NPU HDK >= 26.0.rc3 and a detectable HDK version",
)


@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=case.id, marks=pytest.mark.e2e_model(case.target.model))
        for case in (DEEPSEEK_V4_MTP_CASE, DEEPSEEK_V4_DSPARK_CASE)
    ],
)
def test_npu_ipc_draft_weight_updates(tmp_path, monkeypatch, speculative_case):
    run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, speculative_case)

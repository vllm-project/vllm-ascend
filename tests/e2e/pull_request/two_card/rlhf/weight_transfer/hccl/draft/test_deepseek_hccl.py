# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek draft HCCL weight-transfer coverage."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    DEEPSEEK_V4_DSPARK_CASE,
    DEEPSEEK_V4_MTP_CASE,
    PACKED_LANE_SKIP_REASON,
)
from tests.e2e.common.rlhf.weight_transfer.draft import hdk_version_supported
from tests.e2e.common.rlhf.weight_transfer.hccl import run_draft_hccl_weight_transfer

pytestmark = pytest.mark.skipif(
    not hdk_version_supported(),
    reason="DeepSeek draft HCCL weight transfer requires NPU HDK >= 26.0.rc3 and a detectable HDK version",
)


@pytest.mark.parametrize(
    "packed",
    [False, pytest.param(True, marks=pytest.mark.skip(reason=PACKED_LANE_SKIP_REASON))],
    ids=["unpacked", "packed"],
)
@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=f"{case.id}-aclgraph", marks=pytest.mark.e2e_model(case.target.model))
        for case in (DEEPSEEK_V4_MTP_CASE, DEEPSEEK_V4_DSPARK_CASE)
    ],
)
def test_hccl_draft_weight_updates(tmp_path, monkeypatch, packed, speculative_case):
    run_draft_hccl_weight_transfer(tmp_path, monkeypatch, packed, speculative_case)

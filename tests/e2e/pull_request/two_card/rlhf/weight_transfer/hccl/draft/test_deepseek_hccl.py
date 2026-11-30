# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek draft HCCL weight-transfer coverage."""

from pathlib import Path

import pytest
from packaging.version import InvalidVersion, Version

from tests.e2e.common.rlhf.weight_transfer.case import (
    DEEPSEEK_V4_DSPARK_CASE,
    DEEPSEEK_V4_MTP_CASE,
    PACKED_LANE_SKIP_REASON,
)
from tests.e2e.common.rlhf.weight_transfer.hccl import run_draft_hccl_weight_transfer


def _hdk_version_supported() -> bool:
    try:
        for line in Path("/usr/local/Ascend/driver/version.info").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "Version":
                return Version(value.strip()) >= Version("26.0.rc3")
    except (OSError, InvalidVersion):
        return False
    return False


pytestmark = pytest.mark.skipif(
    not _hdk_version_supported(),
    reason="DeepSeek draft HCCL weight transfer requires NPU HDK >= 26.0.rc3 and a detectable HDK version",
)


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
        for case in (DEEPSEEK_V4_MTP_CASE, DEEPSEEK_V4_DSPARK_CASE)
    ],
)
def test_hccl_draft_then_target_update(tmp_path, monkeypatch, packed, enforce_eager, speculative_case):
    run_draft_hccl_weight_transfer(tmp_path, monkeypatch, packed, enforce_eager, speculative_case)

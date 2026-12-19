# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GLM-5.3-Flash W8A8 MXFP8 direct reload over two-card NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    GLM53_FLASH_CASE,
    WeightUpdateModelCase,
    mxfp8_case,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950

GLM53_FLASH_MXFP8 = mxfp8_case(
    GLM53_FLASH_CASE,
    case_id="glm-5.3-flash-mxfp8",
    # Only the fourth layer uses sparse attention in the reduced stack.
    projection_pattern=r"\.mlp\..*(gate|up|down)_proj\.|\.layers\.3\.self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)\.",
    check_weights=("model.layers.3.self_attn.q_a_proj.weight", "model.layers.3.mlp.experts.0.gate_proj.weight"),
)


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.parametrize(("case", "packed"), pytest_model_cases("npu_ipc", model_cases=(GLM53_FLASH_MXFP8,)))
def test_glm_mxfp8_npu_ipc(case: WeightUpdateModelCase, packed: bool):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode="direct")

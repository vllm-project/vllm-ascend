# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen3.8-Flash-Next W8A8 MXFP8 direct reload over two-card NPU IPC."""

from dataclasses import replace

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN38_CASE,
    WeightUpdateModelCase,
    mxfp8_case,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950

# Keep more experts than the ten selected per token without exporting all 512.
QWEN38_FLASH_MXFP8 = mxfp8_case(
    replace(
        QWEN38_CASE,
        hf_overrides={
            **QWEN38_CASE.hf_overrides,
            "language_model_only": True,
            "text_config": {**QWEN38_CASE.hf_overrides["text_config"], "num_experts": 16},
        },
        # The trainer exports only the text backbone, so skip vision tower initialization.
        extra_server_args=(*QWEN38_CASE.extra_server_args, "--language-model-only"),
    ),
    case_id="qwen3.8-flash-next-mxfp8",
    quantized_modules=(
        "model.language_model.layers.*.mlp.experts.*.gate_proj",
        "model.language_model.layers.*.mlp.experts.*.up_proj",
        "model.language_model.layers.*.mlp.experts.*.down_proj",
        "model.language_model.layers.*.self_attn.q_proj",
        "model.language_model.layers.*.self_attn.k_proj",
        "model.language_model.layers.*.self_attn.v_proj",
        "model.language_model.layers.*.self_attn.o_proj",
        "model.language_model.layers.*.self_attn.indexer.index_qk_proj",
    ),
    check_weights=(
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
    ),
)


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.parametrize(("case", "packed"), pytest_model_cases("npu_ipc", model_cases=(QWEN38_FLASH_MXFP8,)))
def test_qwen_mxfp8_npu_ipc(case: WeightUpdateModelCase, packed: bool):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode="direct")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""W8A8 MXFP8 Flash model updates over two-card NPU IPC."""

from dataclasses import replace

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V41_CASE, QWEN38_CASE, WeightUpdateModelCase, mxfp8_case
from tests.e2e.common.rlhf.weight_transfer.glm53 import GLM53_FLASH_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950

# Keep more experts than the ten selected per token without exporting all 512.
QWEN38_FLASH = replace(
    QWEN38_CASE,
    hf_overrides={
        **QWEN38_CASE.hf_overrides,
        "language_model_only": True,
        "text_config": {**QWEN38_CASE.hf_overrides["text_config"], "num_experts": 16},
    },
    # The trainer exports only the text backbone, so skip vision tower initialization.
    extra_server_args=(*QWEN38_CASE.extra_server_args, "--language-model-only"),
)

# Match the ModelSlim projection sets. KDA, PLE, routers and embeddings stay floating point.
FLASH_MXFP8_CASES = (
    mxfp8_case(
        QWEN38_FLASH,
        case_id="qwen3.8-flash-next-mxfp8",
        projection_pattern=r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.|\.self_attn\.([qkvo]_proj|indexer\.index_qk_proj)\.",
        check_weights=(
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        ),
    ),
    mxfp8_case(
        GLM53_FLASH_CASE,
        case_id="glm-5.3-flash-mxfp8",
        # Only the fourth layer uses sparse attention in the reduced stack.
        projection_pattern=r"\.mlp\..*(gate|up|down)_proj\.|\.layers\.3\.self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)\.",
        check_weights=("model.layers.3.self_attn.q_a_proj.weight", "model.layers.3.mlp.experts.0.gate_proj.weight"),
    ),
    mxfp8_case(
        # A5 mixed-quant sparse MLA requires all 64 query heads per rank.
        # Use the synced shard headers and keep both IPC workers with TP1 x PCP2.
        replace(DEEPSEEK_V41_CASE, skip_reason=None, prefill_context_parallel_size=2),
        case_id="deepseek-v4.1-flash-mxfp8",
        projection_pattern=r"\.ffn\.(experts\.\d+|shared_experts)\.w[123]\.|\.attn\.(indexer\.)?wq_b\.",
        check_weights=(
            "layers.0.attn.wq_b.weight",
            "layers.2.attn.indexer.wq_b.weight",
            "layers.0.ffn.experts.0.w1.weight",
        ),
    ),
)


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.parametrize(
    "case", [pytest.param(case, id=case.id, marks=pytest.mark.e2e_model(case.model)) for case in FLASH_MXFP8_CASES]
)
@pytest.mark.parametrize("reload_mode", ["layerwise", "direct"])
@pytest.mark.parametrize(
    "packed",
    [
        pytest.param(True, id="packed"),
        pytest.param(False, id="unpacked", marks=pytest.mark.skip(reason="Unpacked IPC runs in local validation only")),
    ],
)
def test_flash_mxfp8_npu_ipc(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode)

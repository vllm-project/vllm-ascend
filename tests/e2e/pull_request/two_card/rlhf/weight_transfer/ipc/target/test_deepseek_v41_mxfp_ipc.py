# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4.1 Flash W8A8 MXFP8 direct reload over two-card NPU IPC."""

from dataclasses import replace

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V41_CASE, mxfp8_case
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950

# Mixed-quant sparse MLA requires all 64 query heads per rank. Use TP1 x PCP2
# and keep the first index source, its consumers and a reduced offloaded Engram table.
DEEPSEEK_V41_MXFP8 = mxfp8_case(
    replace(
        DEEPSEEK_V41_CASE,
        skip_reason=None,
        prefill_context_parallel_size=2,
        checkpoint_shard_size_bytes=4 * 2**30,
        hf_overrides={
            **DEEPSEEK_V41_CASE.hf_overrides,
            "engram_layer_ids": [1],
            "engram_vocab_size": 40960,
            "engram_num_embeddings": [1048576],
            "engram_rotation_config": {
                "value_projection_rotated": True,
                "value_basis": "quarot_global",
                "key_and_gate_basis": "original",
                "runtime_delta_rotation": False,
            },
        },
        extra_server_args=("--tokenizer-mode", "deepseek_v41", "--engram-config", '{"cpu_offload": true}'),
    ),
    case_id="deepseek-v4.1-flash-mxfp8",
    projection_pattern=r"\.ffn\.(experts\.\d+|shared_experts)\.w[123]\.|\.attn\.(indexer\.)?wq_b\.|\.engram\.embed\.weight$",
    check_weights=(
        "layers.0.attn.wq_b.weight",
        "layers.2.attn.indexer.wq_b.weight",
        "layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.shared_experts.w1.weight",
        "layers.1.engram.embed.weight",
    ),
)


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.e2e_model(DEEPSEEK_V41_MXFP8.model)
@pytest.mark.parametrize(
    "packed",
    [
        pytest.param(True, id="packed"),
        pytest.param(False, id="unpacked", marks=pytest.mark.skip(reason="Unpacked IPC runs in local validation only")),
    ],
)
def test_deepseek_v41_mxfp8_npu_ipc(packed: bool):
    run_npu_ipc_weight_transfer_transaction(DEEPSEEK_V41_MXFP8, packed, reload_mode="direct")

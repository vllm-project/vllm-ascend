# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""A5 PR-CI entry point for the shared nightly FP8-query differential tests."""

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_minimax_qknorm_rope_cache_fp8 import (
    isolated_fused_kernel,
    test_fp8_query_graph_replay_reads_changed_inputs,
    test_fp8_query_matches_native_bf16_clamp_cast,
    test_fp8_query_preserves_nan_and_saturates_infinities,
    test_query_precision_variants_reuse_runtime_request_sizes,
)

__all__ = [
    "isolated_fused_kernel",
    "test_fp8_query_graph_replay_reads_changed_inputs",
    "test_fp8_query_matches_native_bf16_clamp_cast",
    "test_fp8_query_preserves_nan_and_saturates_infinities",
    "test_query_precision_variants_reuse_runtime_request_sizes",
]

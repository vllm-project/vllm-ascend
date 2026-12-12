# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""PR-CI entry for the canonical nightly DFly operator accuracy cases."""

import pytest
from vllm.triton_utils import HAS_TRITON

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_dfly_paged_c8 import (  # noqa: F401
    test_paged_c8_metadata_and_merge,
    test_paged_qsfa_matches_dense_attention_with_one_sink,
    test_partition_merge_ignores_empty_statistics,
)
from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_hy_v4_flash_dfly import (  # noqa: F401
    test_draft_c8_compaction_stable_order,
    test_draft_norm_fusions_preserve_rounding_and_inputs,
    test_paged_fields_match_exact_bytes_across_updates,
    test_target_reuse_metadata_updates_and_clears_padding,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = [
    pytest.mark.skipif(
        not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
        reason="packed C8/MXFP8 QSFA requires Ascend 950",
    ),
    pytest.mark.e2e_coverage(
        arch="moe", feature="spec_decode", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
    ),
]

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import numpy as np
import pytest

from vllm_ascend._310p.worker.v2.spec_decode.dflash_inputs import prepare_inputs


def test_dflash_skips_all_kernel_pages_of_the_null_kv_block():
    inputs = prepare_inputs(
        positions=np.array([3, 4, 5, 8]),
        target_offsets=np.array([0, 3, 4]),
        rejected=np.array([1, 0]),
        request_indices=np.array([6, 2]),
        bonus_ids=np.array([11, 22]),
        max_model_len=11,
        mask_token_id=99,
        num_speculative_tokens=2,
    )
    table = np.array([[0, 1, 6, 7, 8, 9], [4, 5, 0, 1, 8, 9]])
    queries, context = inputs.make_slots(table, block_size=2, max_model_len=11, blocks_per_kv_block=2)

    np.testing.assert_array_equal(inputs.input_ids, [11, 99, 99, 22, 99, 99])
    np.testing.assert_array_equal(inputs.query_start_loc, [0, 3, 6])
    np.testing.assert_array_equal(inputs.seq_lens, [8, 11])
    np.testing.assert_array_equal(inputs.sample_indices, [1, 2, 4, 5])
    np.testing.assert_array_equal(inputs.sample_request_indices, [6, 6, 2, 2])
    np.testing.assert_array_equal(queries, [13, 14, 15, 17, 18, -1])
    np.testing.assert_array_equal(context, [-1, 12, -1, 16])


@pytest.mark.parametrize("rejected", [-1, 3])
def test_dflash_rejects_invalid_rejection_counts(rejected):
    with pytest.raises(ValueError, match="Rejected counts"):
        prepare_inputs(np.array([0, 1]), np.array([0, 2]), np.array([rejected]), np.array([0]), np.array([4]), 8, 99, 2)

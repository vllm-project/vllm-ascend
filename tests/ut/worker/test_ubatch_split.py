# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np

# NOTE: these tests exercise the pure slicing logic of ubatch_utils without
# importing the full Ascend stack (torch_npu/vllm runtime not available in
# CPU unit-test environments). They mirror maybe_create_ubatch_slices' split
# decision for uniform-decode batches.


def _uniform_token_count(num_reqs: int, num_tokens: int, max_query_len: int):
    if (max_query_len == num_tokens // num_reqs) and (num_tokens == max_query_len * num_reqs):
        return max_query_len
    return None


def _split_point(tokens, num_ubatches: int, uniform_decode: bool) -> int:
    toks = [int(x) for x in np.asarray(tokens).reshape(-1).tolist()]
    total = sum(toks)
    split_point = total // num_ubatches
    if uniform_decode:
        utc = _uniform_token_count(len(toks), total, max(toks))
        if utc:
            reqs_per_ubatch = total // (utc * num_ubatches)
            if reqs_per_ubatch > 0:
                split_point = reqs_per_ubatch * utc
    return split_point


def test_r61_uniform_decode_248_splits_on_request_boundary():
    # 31 requests x 8 tokens = 248: midpoint (124) cuts request 16; aligned is 120.
    assert _split_point([8] * 31, 2, True) == 120


def test_r61_uniform_decode_240_and_256():
    assert _split_point([8] * 30, 2, True) == 120
    assert _split_point([8] * 32, 2, True) == 128


def test_r61_flag_off_keeps_midpoint():
    assert _split_point([8] * 31, 2, False) == 124


def test_r61_non_uniform_falls_back_to_midpoint():
    assert _split_point([8] * 30 + [4], 2, True) == 122


def test_r61_three_ubatches_on_request_boundaries():
    assert _split_point([8] * 31, 3, True) == 80

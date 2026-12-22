# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.worker.npu_ubatch_wrapper import _cat_ubatch_outputs


def test_cat_tensor_only():
    t = torch.zeros(2, 3)
    out = _cat_ubatch_outputs([t, t])
    assert out.shape == (4, 3)


def test_cat_tuple_with_aux_list():
    t = torch.zeros(2, 3)
    out = _cat_ubatch_outputs([(t, [t, t]), (t, [t, t])])
    assert isinstance(out, tuple)
    assert out[0].shape == (4, 3)
    assert isinstance(out[1], list)
    assert len(out[1]) == 2
    assert out[1][0].shape == (4, 3)


def test_cat_nested_tuple():
    t = torch.zeros(2, 3)
    out = _cat_ubatch_outputs([(t, (t, t)), (t, (t, t))])
    assert isinstance(out, tuple) and isinstance(out[1], tuple)
    assert out[1][0].shape == (4, 3)
    assert out[1][1].shape == (4, 3)

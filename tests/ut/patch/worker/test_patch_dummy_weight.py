# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch

from vllm_ascend.patch.worker.patch_dummy_weight import ascend_initialize_single_dummy_weight


def test_dummy_init_preserves_only_marked_weights():
    weight = torch.nn.Parameter(torch.tensor([3.0, 7.0]), requires_grad=False)
    weight.dummy_weight_value = 0
    weight._ascend_skip_dummy_init = True

    ascend_initialize_single_dummy_weight(weight)
    assert torch.equal(weight, torch.tensor([3.0, 7.0]))

    weight._ascend_skip_dummy_init = False
    ascend_initialize_single_dummy_weight(weight)
    assert torch.equal(weight, torch.zeros(2))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.device_allocator import CHECKPOINT_WORKER_CLS
from vllm_ascend.patch.worker import patch_dummy_weight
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


@patch.object(patch_dummy_weight, "_orig_initialize_single_dummy_weight")
@patch.object(patch_dummy_weight, "get_current_vllm_config_or_none")
def test_zero_int8_weights_only_on_checkpoint_restore(config, original):
    weight = MagicMock(dtype=torch.int8, ndim=3, dummy_weight_value=None, _ascend_skip_dummy_init=False)
    weight.device.type = "npu"
    pc = SimpleNamespace(worker_cls=CHECKPOINT_WORKER_CLS)
    config.return_value = SimpleNamespace(parallel_config=pc)
    ascend_initialize_single_dummy_weight(weight, name="w13_weight")
    weight.zero_.assert_called_once_with()
    original.assert_not_called()

    ascend_initialize_single_dummy_weight(weight, name="w13_weight_scale")
    weight.dummy_weight_value = 5
    ascend_initialize_single_dummy_weight(weight, name="w13_weight")
    weight.dummy_weight_value = None
    pc.worker_cls = "vllm_ascend.worker.worker.NPUWorker"
    ascend_initialize_single_dummy_weight(weight, name="w13_weight")
    config.return_value = None
    ascend_initialize_single_dummy_weight(weight, name="w13_weight")
    weight.zero_.assert_called_once_with()
    assert original.call_count == 4

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import runpy
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

PATCH_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_linear.py"


def _load_patch(upstream=None):
    names = ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.linear")
    modules = {name: ModuleType(name) for name in names}
    for parent, child in zip(names, names[1:]):
        setattr(modules[parent], child.rsplit(".", 1)[-1], modules[child])
    linear = modules[names[-1]]
    if upstream is not None:
        linear.apply_flattened = upstream
    with patch.dict(sys.modules, modules):
        runpy.run_path(str(PATCH_PATH))
    return linear


@pytest.mark.parametrize("shape", [(2, 4), (2, 3, 4)])
@pytest.mark.parametrize("wrapped", [True, False], ids=["prepared", "tuple"])
def test_prepared_input_reaches_quantization_with_original_layout(shape, wrapped):
    upstream = Mock(side_effect=AssertionError("Attempted to flatten prepared input"))
    apply = Mock(return_value=object())
    data = torch.zeros(shape, dtype=torch.int8)
    scale = torch.ones(shape[:-1])
    prepared = PreparedLinearInput(data, scale, torch.bfloat16) if wrapped else (data, scale)

    linear = _load_patch(upstream)

    assert linear.apply_flattened(apply, prepared) is apply.return_value
    assert apply.call_args.args[0] is prepared
    upstream.assert_not_called()


def test_tensor_delegates_to_upstream_flattening():
    upstream = Mock(return_value=object())
    apply = Mock()
    tensor = torch.zeros(2, 3, 4)
    linear = _load_patch(upstream)

    assert linear.apply_flattened(apply, tensor) is upstream.return_value
    upstream.assert_called_once_with(apply, tensor)
    apply.assert_not_called()


def test_older_vllm_needs_no_patch():
    assert not hasattr(_load_patch(), "apply_flattened")

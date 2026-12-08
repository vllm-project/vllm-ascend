# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend.ops.triton import apply_grammar_bitmask as grammar


@pytest.mark.parametrize(
    ("block_size", "expected_block_size"),
    [
        (None, grammar._GRAMMAR_BITMASK_BLOCK_SIZE),
        (4096, 4096),
    ],
)
def test_main_lane_uses_default_block_size_only_when_omitted(monkeypatch, block_size, expected_block_size):
    launch = MagicMock(return_value=None)
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr(grammar, "_apply_grammar_bitmask_kernel_impl", kernel)
    monkeypatch.setattr(grammar, "init_device_properties_triton", MagicMock())
    monkeypatch.setattr(grammar, "get_vectorcore_num", MagicMock(return_value=4))
    monkeypatch.setattr(grammar, "vllm_version_is", lambda _version: False)

    grammar.apply_grammar_bitmask_npu(
        logits_ptr=MagicMock(),
        logits_stride=8,
        logits_indices_ptr=MagicMock(),
        cu_num_logits_ptr=MagicMock(),
        bitmask_ptr=SimpleNamespace(shape=(2,)),
        bitmask_stride=8,
        vocab_size=8192,
        MASK_STRIDE=8,
        BLOCK_SIZE=block_size,
    )

    assert launch.call_args.kwargs["BLOCK_SIZE"] == expected_block_size

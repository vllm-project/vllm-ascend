# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the typed NOVA-KV page reader interface."""

import pytest
import torch

from vllm_ascend.ops.triton.nova_kv.cache import read_history, read_vector


@pytest.mark.parametrize("reader", [read_vector, read_history])
def test_invalid_history_layout_rejected_before_launch(reader):
    codes = torch.empty((1, 1, 64, 128), dtype=torch.uint8)
    scales = torch.empty((1, 1, 3, 128), dtype=torch.bfloat16)
    table = torch.zeros(1, dtype=torch.int32)
    centers = torch.empty((1, 64, 256, 4), dtype=torch.float16)
    for index in (-1, 3):
        with pytest.raises(ValueError, match="history layout"):
            reader(codes, scales, table, centers, index, 0, 128)
    with pytest.raises(ValueError, match="history"):
        reader(codes, scales, table.float(), centers, 0, 0, 128)
    with pytest.raises(ValueError, match="history interval"):
        reader(codes, scales, table, centers, 0, 0, 129)

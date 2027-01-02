# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm.models.hy_v4_flash.common.model")

from vllm_ascend.models.hy_v4_flash import attention_backend as backend  # noqa: E402


@pytest.mark.parametrize(
    "history,rows,prefill,expected",
    [(0, 4096, True, 512), (4096, 21, True, 0), (4096, 15, True, 15), (4096, 32, False, 32)],
)
def test_mixed_window_suffix_respects_request_boundaries(history, rows, prefill, expected):
    layer = SimpleNamespace(fuse_c8_prefill_window=True, indexer=None, window=512)
    start = 6  # Another request is verifying six tokens in this batch.
    suffix = backend._window_suffix_start(
        layer,
        torch.empty(start + rows, 1, dtype=torch.bfloat16),
        torch.empty(1, dtype=torch.uint8),
        torch.arange(64),
        start,
        start + rows,
        history + rows,
        prefill,
    )
    assert suffix == start + expected

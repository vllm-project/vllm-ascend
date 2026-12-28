# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch


@pytest.fixture
def mock_npu_histc(monkeypatch):
    """Emulate NPU integer histc for the CPU routing and recording tests."""
    histc = torch.histc

    def integer_histc(ids, **kwargs):
        return histc(ids.double(), **kwargs).to(ids.dtype)

    monkeypatch.setattr(torch, "histc", integer_histc)

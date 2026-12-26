#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for environment variable parsing in get_transfer_timeout_value."""

from __future__ import annotations

import pytest

from vllm_ascend.distributed.kv_transfer.utils.utils import get_transfer_timeout_value


def test_get_transfer_timeout_value_defaults_and_empty_env(monkeypatch):
    monkeypatch.delenv("ASCEND_TRANSFER_TIMEOUT", raising=False)
    monkeypatch.delenv("HCCL_RDMA_TIMEOUT", raising=False)
    monkeypatch.delenv("HCCL_RDMA_RETRY_CNT", raising=False)
    default_timeout = get_transfer_timeout_value()

    monkeypatch.setenv("ASCEND_TRANSFER_TIMEOUT", "   ")
    monkeypatch.setenv("HCCL_RDMA_TIMEOUT", "")
    monkeypatch.setenv("HCCL_RDMA_RETRY_CNT", "  ")
    assert get_transfer_timeout_value() == default_timeout


def test_get_transfer_timeout_value_explicit_override(monkeypatch):
    monkeypatch.setenv("ASCEND_TRANSFER_TIMEOUT", " 12345 ")
    assert get_transfer_timeout_value() == 12345


@pytest.mark.parametrize(
    "var_name",
    ["ASCEND_TRANSFER_TIMEOUT", "HCCL_RDMA_TIMEOUT", "HCCL_RDMA_RETRY_CNT"],
)
def test_get_transfer_timeout_value_invalid_env_raises_with_name(monkeypatch, var_name: str):
    monkeypatch.delenv("ASCEND_TRANSFER_TIMEOUT", raising=False)
    monkeypatch.delenv("HCCL_RDMA_TIMEOUT", raising=False)
    monkeypatch.delenv("HCCL_RDMA_RETRY_CNT", raising=False)
    monkeypatch.setenv(var_name, "not_an_int")
    with pytest.raises(ValueError, match=var_name):
        get_transfer_timeout_value()

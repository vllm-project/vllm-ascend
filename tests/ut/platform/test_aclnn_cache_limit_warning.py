#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

from unittest.mock import patch

from vllm_ascend import platform


def test_warn_aclnn_cache_limit_unset_logs_info_once(monkeypatch):
    monkeypatch.delenv("ACLNN_CACHE_LIMIT", raising=False)
    with (
        patch.object(platform.logger, "info_once") as mock_info,
        patch.object(platform.logger, "warning_once") as mock_warn,
    ):
        status = platform._warn_aclnn_cache_limit()
    assert status == "unset"
    mock_info.assert_called_once()
    mock_warn.assert_not_called()


def test_warn_aclnn_cache_limit_too_low_and_too_high():
    with patch.object(platform.logger, "warning_once") as mock_warn:
        assert platform._warn_aclnn_cache_limit("512") == "too_low"
        assert platform._warn_aclnn_cache_limit("10000") == "too_high"
        assert platform._warn_aclnn_cache_limit("0") == "invalid"
        assert platform._warn_aclnn_cache_limit("not-a-number") == "invalid"
    assert mock_warn.call_count == 4


def test_warn_aclnn_cache_limit_sweet_spot_is_silent():
    with (
        patch.object(platform.logger, "info_once") as mock_info,
        patch.object(platform.logger, "warning_once") as mock_warn,
    ):
        for val in ("1024", "4096"):
            assert platform._warn_aclnn_cache_limit(val) is None
    mock_info.assert_not_called()
    mock_warn.assert_not_called()

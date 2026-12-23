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

import logging
from types import SimpleNamespace

from vllm.config.compilation import CUDAGraphMode

import vllm_ascend
from vllm_ascend import platform as ascend_platform
from vllm_ascend.platform import _warn_decode_cudagraph_ceiling


def _capture_warnings(monkeypatch, target_logger: logging.Logger) -> list[str]:
    messages: list[str] = []

    def _record(msg: str, *args, **_kwargs) -> None:
        messages.append(msg % args if args else str(msg))

    monkeypatch.setattr(target_logger, "warning", _record)
    return messages


def test_warn_incomplete_vllm_plugins_detects_missing_ascend_model(monkeypatch):
    warnings = _capture_warnings(monkeypatch, logging.getLogger("vllm_ascend"))
    missing = vllm_ascend._warn_incomplete_vllm_plugins("ascend")
    assert missing == ["ascend_model"]
    assert any("ascend_model" in m for m in warnings)

    warnings.clear()
    missing_with_space = vllm_ascend._warn_incomplete_vllm_plugins("ascend, ascend_model")
    assert missing_with_space == ["ascend_model"]
    assert any("ascend_model" in m for m in warnings)


def test_warn_incomplete_vllm_plugins_silent_when_unset_or_complete(monkeypatch):
    warnings = _capture_warnings(monkeypatch, logging.getLogger("vllm_ascend"))
    assert vllm_ascend._warn_incomplete_vllm_plugins("") == []
    assert (
        vllm_ascend._warn_incomplete_vllm_plugins(
            "ascend,ascend_model,ascend_kv_connector,ascend_model_loader,ascend_service_profiling"
        )
        == []
    )
    assert vllm_ascend._warn_incomplete_vllm_plugins("other_plugin") == []
    assert warnings == []


def test_warn_decode_cudagraph_ceiling_warns_below_max_num_seqs(monkeypatch):
    warnings = _capture_warnings(monkeypatch, ascend_platform.logger)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8, 16, 32],
            max_decode_cudagraph_capture_requests=None,
        ),
    )
    warned = _warn_decode_cudagraph_ceiling(cfg)
    assert warned is True
    assert any("32 requests" in m and "max_num_seqs (64)" in m for m in warnings)


def test_warn_decode_cudagraph_ceiling_silent_when_covered_or_eager(monkeypatch):
    warnings = _capture_warnings(monkeypatch, ascend_platform.logger)
    covered = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8, 16, 32],
            max_decode_cudagraph_capture_requests=None,
        ),
    )
    eager = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            decode_cudagraph_capture_request_sizes=[1, 8, 16],
            max_decode_cudagraph_capture_requests=None,
        ),
    )
    assert _warn_decode_cudagraph_ceiling(covered) is False
    assert _warn_decode_cudagraph_ceiling(eager) is False
    assert warnings == []

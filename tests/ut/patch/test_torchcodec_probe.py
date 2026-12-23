#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

import logging

import pytest

from vllm_ascend.patch.platform import patch_torchcodec_probe

_PROBE_LOGGER_NAME = patch_torchcodec_probe._PROBE_LOGGER_NAME
_FAILED_IMPORT_TEMPLATE = patch_torchcodec_probe._FAILED_IMPORT_TEMPLATE


class _RecordingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _probe_logger() -> logging.Logger:
    return logging.getLogger(_PROBE_LOGGER_NAME)


def _remove_patch() -> None:
    logger = _probe_logger()
    logger.filters = [
        record_filter
        for record_filter in logger.filters
        if not isinstance(record_filter, patch_torchcodec_probe._TorchcodecProbeFilter)
    ]


@pytest.fixture(autouse=True)
def clean_patch_state():
    _remove_patch()
    patch_torchcodec_probe._PATCHED = False
    yield
    _remove_patch()
    patch_torchcodec_probe._PATCHED = False


@pytest.mark.parametrize(
    "message,args,expected",
    [
        (_FAILED_IMPORT_TEMPLATE, ("torchcodec",), False),
        (_FAILED_IMPORT_TEMPLATE, ("torchcodec.decoders",), False),
        (_FAILED_IMPORT_TEMPLATE, ("torchcodec_extra",), True),
        (_FAILED_IMPORT_TEMPLATE, ("deep_ep",), True),
        ("Something else about %s", ("torchcodec",), True),
        (_FAILED_IMPORT_TEMPLATE, "torchcodec.decoders", True),
        (_FAILED_IMPORT_TEMPLATE, (1234,), True),
    ],
)
def test_filter_only_drops_the_missing_torchcodec_warning(message, args, expected):
    record = logging.LogRecord(_PROBE_LOGGER_NAME, logging.WARNING, __file__, 1, message, args, None)
    assert patch_torchcodec_probe._TorchcodecProbeFilter().filter(record) is expected


def test_missing_torchcodec_traceback_is_not_emitted(monkeypatch):
    monkeypatch.setattr(patch_torchcodec_probe, "_torchcodec_is_missing", lambda: True)
    patch_torchcodec_probe.apply_torchcodec_probe_patch()

    logger = _probe_logger()
    handler = _RecordingHandler()
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        logger.warning(_FAILED_IMPORT_TEMPLATE, "torchcodec.decoders", exc_info=True)
        logger.warning(_FAILED_IMPORT_TEMPLATE, "deep_ep")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    messages = [record.getMessage() for record in handler.records]
    assert not any("torchcodec" in message for message in messages)
    assert any("deep_ep" in message for message in messages)


def test_patch_is_skipped_when_torchcodec_is_installed(monkeypatch):
    monkeypatch.setattr(patch_torchcodec_probe, "_torchcodec_is_missing", lambda: False)
    patch_torchcodec_probe.apply_torchcodec_probe_patch()

    installed_filters = [
        record_filter
        for record_filter in _probe_logger().filters
        if isinstance(record_filter, patch_torchcodec_probe._TorchcodecProbeFilter)
    ]
    assert installed_filters == []


def test_probe_cache_is_preseeded_only_when_torchcodec_is_missing(monkeypatch):
    preseed_calls: list[int] = []
    monkeypatch.setattr(patch_torchcodec_probe, "_preseed_probe_cache", lambda: preseed_calls.append(1))

    monkeypatch.setattr(patch_torchcodec_probe, "_torchcodec_is_missing", lambda: False)
    patch_torchcodec_probe.apply_torchcodec_probe_patch()
    assert preseed_calls == []

    monkeypatch.setattr(patch_torchcodec_probe, "_PATCHED", False)
    monkeypatch.setattr(patch_torchcodec_probe, "_torchcodec_is_missing", lambda: True)
    patch_torchcodec_probe.apply_torchcodec_probe_patch()
    assert preseed_calls == [1]


def test_patch_is_idempotent(monkeypatch):
    monkeypatch.setattr(patch_torchcodec_probe, "_torchcodec_is_missing", lambda: True)
    patch_torchcodec_probe.apply_torchcodec_probe_patch()
    patch_torchcodec_probe.apply_torchcodec_probe_patch()

    filters = [
        record_filter
        for record_filter in _probe_logger().filters
        if isinstance(record_filter, patch_torchcodec_probe._TorchcodecProbeFilter)
    ]
    assert len(filters) == 1

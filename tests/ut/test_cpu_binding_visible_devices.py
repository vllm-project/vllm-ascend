import logging
import os
from unittest.mock import patch

import pytest

from vllm_ascend import cpu_binding

# Simulated `npu-smi info` process table reporting three active NPUs.
_NPU_SMI_INFO = """\
| NPU   Name          | Process id |
| 0     Ascend 910B   | 1234       |
| 1     Ascend 910B   | 1234       |
| 2     Ascend 910B   | 1234       |
"""


@pytest.mark.parametrize("raw", [None, "", "   ", " , , "])
def test_get_visible_devices_unset(raw):
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        if raw is not None:
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = raw
        assert cpu_binding.get_visible_devices() is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", [0]),
        ("0,1,2", [0, 1, 2]),
        ("0, 2,", [0, 2]),
        ("0,,2", [0, 2]),
        (" 1 , 3 ", [1, 3]),
    ],
)
def test_get_visible_devices_parses_integer_ids(raw, expected):
    with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": raw}):
        assert cpu_binding.get_visible_devices() == expected


def test_get_visible_devices_ignores_uuid_entries():
    with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "550e8400-e29b-41d4-a716-446655440000"}):
        assert cpu_binding.get_visible_devices() is None


def test_get_visible_devices_mixed_uuid_and_integer():
    with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "1, 550e8400-e29b-41d4-a716-446655440000"}):
        assert cpu_binding.get_visible_devices() == [1]


def test_get_visible_devices_uuid_logs_debug_not_warning(caplog):
    with (
        caplog.at_level(logging.DEBUG),
        patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "550e8400-e29b-41d4-a716-446655440000"}),
    ):
        assert cpu_binding.get_visible_devices() is None
    assert any(record.levelno == logging.DEBUG and "UUID" in record.message for record in caplog.records)
    assert not any(record.levelno >= logging.WARNING and "UUID" in record.message for record in caplog.records)


def test_get_visible_devices_honors_legacy_module_attribute_patch():
    """Existing unit tests patch the module attribute instead of os.environ."""
    with (
        patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}),
        patch.object(cpu_binding, "ASCEND_RT_VISIBLE_DEVICES", None),
    ):
        assert cpu_binding.get_visible_devices() is None
    with (
        patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}),
        patch.object(cpu_binding, "ASCEND_RT_VISIBLE_DEVICES", "1,5"),
    ):
        assert cpu_binding.get_visible_devices() == [1, 5]


def test_get_running_npus_reads_visible_devices_after_import():
    """ASCEND_RT_VISIBLE_DEVICES narrowed at runtime must affect CPU binding."""
    device_info = cpu_binding.DeviceInfo.__new__(cpu_binding.DeviceInfo)
    with (
        patch.object(cpu_binding, "execute_command", return_value=(_NPU_SMI_INFO, 0)),
        patch.object(cpu_binding.DeviceInfo, "resolve_logic_id", lambda self, npu_id, chip_id: int(npu_id)),
    ):
        os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        assert device_info.get_running_npus() == [0, 1, 2]

        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "1"}):
            assert device_info.get_running_npus() == [1]

        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0, 2,"}):
            assert device_info.get_running_npus() == [0, 2]

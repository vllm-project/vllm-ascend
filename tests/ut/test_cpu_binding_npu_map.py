from unittest.mock import patch

import pytest

from vllm_ascend.cpu_binding import DeviceInfo

_VALID_HEADER = "NPU ID  Chip ID  Chip Logic ID  Name"


@pytest.mark.parametrize(
    ("output", "return_code"),
    [
        ("", 127),
        ("\n   \n", 1),
        ("ERROR: npu-smi not available", 1),
        ("NPU ID  Chip Logic ID\n", 0),
        ("unexpected header\n0  0  0\n", 0),
        ("NPU ID  Chip ID  Chip Logic ID  Name\n0  0  0  Ascend 910B\n", 1),
    ],
)
def test_get_npu_map_info_degrades_gracefully(output, return_code):
    """A restricted container may not expose npu-smi -m; CPU binding must not crash."""
    with patch("vllm_ascend.cpu_binding.execute_command", return_value=(output, return_code)):
        assert DeviceInfo.get_npu_map_info() == {}


def test_get_npu_map_info_parses_valid_output():
    output = f"""\
{_VALID_HEADER}
0       0        0              Ascend 910B
1       0        1              Ascend 910B
"""
    with patch("vllm_ascend.cpu_binding.execute_command", return_value=(output, 0)):
        assert DeviceInfo.get_npu_map_info() == {"0": {"0": "0"}, "1": {"0": "1"}}


def test_get_npu_map_info_skips_truncated_rows():
    output = f"""\
{_VALID_HEADER}
0       0        0
1       0
"""
    with patch("vllm_ascend.cpu_binding.execute_command", return_value=(output, 0)):
        assert DeviceInfo.get_npu_map_info() == {"0": {"0": "0"}}


_PROC_TABLE = (
    "| NPU ID                    | Process id    | Process name             | Process memory(MB)       |\n"
    "| 0                          | 2018733       | VLLMWorker_TP            | 30212                   |\n"
)


def _fake_execute_with_failed_map(cmd):
    if cmd == ["npu-smi", "info", "-m"]:
        return ("", 1)
    if cmd == ["npu-smi", "info"]:
        return (_PROC_TABLE, 0)
    return ("", 0)


def test_device_info_falls_back_to_visible_devices_when_map_query_fails():
    """A failed -m query must not abort DeviceInfo before the process table is used."""
    with (
        patch("vllm_ascend.cpu_binding.execute_command", side_effect=_fake_execute_with_failed_map),
        patch("vllm_ascend.cpu_binding.ASCEND_RT_VISIBLE_DEVICES", "0"),
        patch("vllm_ascend.cpu_binding.DeviceInfo.parse_allowed_cpus", return_value=[0, 1]),
    ):
        info = DeviceInfo()
    assert info.npu_map_info == {}
    assert info.running_npu_list == [0]
    assert info.all_logic_npus == []


def test_device_info_without_visible_devices_raises_when_map_query_fails():
    with (
        patch("vllm_ascend.cpu_binding.execute_command", side_effect=_fake_execute_with_failed_map),
        patch("vllm_ascend.cpu_binding.ASCEND_RT_VISIBLE_DEVICES", None),
        patch("vllm_ascend.cpu_binding.DeviceInfo.parse_allowed_cpus", return_value=[0, 1]),
        pytest.raises(RuntimeError),
    ):
        DeviceInfo()


def test_visible_npu_fallback_skips_invalid_entries():
    with patch("vllm_ascend.cpu_binding.ASCEND_RT_VISIBLE_DEVICES", "0, , 1"):
        assert DeviceInfo._visible_npu_fallback() == [0, 1]
    with patch("vllm_ascend.cpu_binding.ASCEND_RT_VISIBLE_DEVICES", None):
        assert DeviceInfo._visible_npu_fallback() is None

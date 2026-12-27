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

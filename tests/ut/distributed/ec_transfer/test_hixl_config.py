# SPDX-License-Identifier: Apache-2.0
"""Validation through the public Ascend additional-config schema."""

import pytest

from vllm_ascend.ascend_config import AscendConfig


def test_ec_hixl_is_a_typed_additional_config_group():
    parsed = AscendConfig(
        sparse_kv_offload_config=None,
        ec_hixl={"endpoint": "host:24000", "device": 0},
    )
    assert parsed.ec_hixl.endpoint == "host:24000"
    assert parsed.ec_hixl.device == 0
    assert parsed.ec_hixl.options == {}


@pytest.mark.parametrize(
    "ec_hixl",
    [
        {"endpoint": "host:0", "device": 0},
        {"endpoint": "host:24000", "device": -1},
        {"endpoint": "host:24000", "device": 0, "unknown": True},
    ],
)
def test_ec_hixl_rejects_invalid_additional_config(ec_hixl):
    with pytest.raises(ValueError):
        AscendConfig(sparse_kv_offload_config=None, ec_hixl=ec_hixl)

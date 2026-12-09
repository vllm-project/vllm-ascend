# SPDX-License-Identifier: Apache-2.0
"""Validation through the public Ascend additional-config schema."""

from vllm_ascend.ascend_config import AscendConfig


def test_ec_hixl_is_a_typed_additional_config_group():
    parsed = AscendConfig(
        sparse_kv_offload_config=None,
        ec_hixl={"endpoint": "host:24000", "device": 0},
    )
    assert parsed.ec_hixl.endpoint == "host:24000"
    assert parsed.ec_hixl.device == 0
    assert parsed.ec_hixl.options == {}

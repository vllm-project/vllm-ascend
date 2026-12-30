# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The fused HiSparse decode decides on its own whether a vLLM config can take it."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.config import KVTransferConfig

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse import fused_ops
from vllm_ascend.hisparse.fused_ops import fused_ops_enabled, fused_ops_unsupported_reason

HISPARSE = {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"}
MOONCAKE = {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"}
MULTI = {
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {"connectors": [HISPARSE, MOONCAKE]},
}


def _config(dtype: str = "int8", connector: dict | None = None, **overrides) -> SimpleNamespace:
    """A vLLM config the fused decode supports, with `overrides` replacing top-level fields."""
    fields = dict(
        attention_config=SimpleNamespace(hisparse_config={}, indexer_kv_dtype=dtype),
        cache_config=SimpleNamespace(cache_dtype=dtype),
        kv_transfer_config=KVTransferConfig(**(connector if connector is not None else HISPARSE)),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    return SimpleNamespace(**(fields | overrides))


@pytest.fixture(params=[(AscendDeviceType.A3, "int8"), (AscendDeviceType.A5, "fp8")], ids=["A3", "A5"])
def dtype(request):
    """Run on a device that has the fused kernels, and return its QLIH dtype."""
    device, qlih_dtype = request.param
    with patch.object(fused_ops, "get_current_hardware_profile", return_value=get_hardware_profile(device)):
        yield qlih_dtype


@pytest.mark.parametrize("connector", [HISPARSE, MULTI, MOONCAKE], ids=["direct", "multi", "sub_connector"])
def test_supported_config_takes_the_fused_path(dtype, connector):
    # vLLM hands each sub-connector of a MultiConnector a config that lists only itself.
    assert fused_ops_unsupported_reason(_config(dtype, connector)) is None
    assert fused_ops_enabled(_config(dtype, connector))


def test_speculative_tokens_are_capped_at_13(dtype):
    for tokens, enabled in ((13, True), (14, False)):
        config = _config(dtype, speculative_config=SimpleNamespace(num_speculative_tokens=tokens))
        assert fused_ops_enabled(config) is enabled, tokens
    assert fused_ops_enabled(_config(dtype, speculative_config=None))


def test_other_devices_keep_the_default_path():
    profile = get_hardware_profile(AscendDeviceType.A2)
    with patch.object(fused_ops, "get_current_hardware_profile", return_value=profile):
        assert fused_ops_unsupported_reason(_config()) == "an A3 or A5 device"


def test_unsupported_fields_keep_the_default_path(dtype):
    parallel = dict(prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1)
    other = "fp8" if dtype == "int8" else "int8"
    cases = [
        (dict(attention_config=SimpleNamespace(hisparse_config=None, indexer_kv_dtype=dtype)), "HiSparse"),
        (dict(kv_transfer_config=None), "HiSparseConnector"),
        (
            dict(kv_transfer_config=KVTransferConfig(kv_connector="SharedStorageConnector", kv_role="kv_consumer")),
            "HiSparseConnector",
        ),
        (dict(parallel_config=SimpleNamespace(**(parallel | dict(prefill_context_parallel_size=2)))), "PCP=DCP=PP=1"),
        (dict(parallel_config=SimpleNamespace(**(parallel | dict(decode_context_parallel_size=2)))), "PCP=DCP=PP=1"),
        (dict(parallel_config=SimpleNamespace(**(parallel | dict(pipeline_parallel_size=2)))), "PCP=DCP=PP=1"),
        (dict(cache_config=SimpleNamespace(cache_dtype=other)), "kv cache and indexer KV dtype"),
        (
            dict(attention_config=SimpleNamespace(hisparse_config={}, indexer_kv_dtype=other)),
            "kv cache and indexer KV dtype",
        ),
        (dict(speculative_config=SimpleNamespace(num_speculative_tokens=14)), "at most 13 speculative tokens"),
    ]
    for overrides, reason in cases:
        assert reason in fused_ops_unsupported_reason(_config(dtype, **overrides)), overrides
        assert not fused_ops_enabled(_config(dtype, **overrides))


def test_the_decision_comes_from_the_current_vllm_config(dtype):
    with patch.object(fused_ops, "get_current_vllm_config_or_none", return_value=_config(dtype)):
        assert fused_ops_enabled()
    with (
        patch.object(fused_ops, "get_current_vllm_config_or_none", return_value=None),
        patch("vllm_ascend.ascend_config._INIT_VLLM_CONFIG", None),
    ):
        assert not fused_ops_enabled()

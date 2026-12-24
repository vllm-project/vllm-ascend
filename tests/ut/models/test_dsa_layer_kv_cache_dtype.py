# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DSAAttention kv_cache_dtype validation at layer construction.

The layer picks its own backend on A5, so the supported-dtype check fires here
before the platform selector ever sees the dtype.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.models.layer.attention.layer import DSAAttention


@contextmanager
def _hardware_profile(*, compressed_cache):
    profile = SimpleNamespace(
        supports=lambda capability: compressed_cache and capability == HardwareCapability.DSV4_COMPRESSED_CACHE,
    )
    with patch(
        # The backend classes resolved in dsa_v1 own the supports_kv_cache_dtype
        # check that DSAAttention.__init__ re-asks.
        "vllm_ascend.attention.dsa_v1.get_current_hardware_profile",
        return_value=profile,
    ):
        yield


class TestSparseLayerEntry:
    """The path that fires on A5: the layer picks its own backend."""

    def _layer_kwargs(self, kv_cache_dtype):
        return dict(
            dim=7168,
            n_heads=128,
            scale=0.1,
            n_local_heads=128,
            q_lora_rank=1536,
            o_lora_rank=1536,
            head_dim=576,
            rope_head_dim=64,
            nope_head_dim=512,
            n_groups=16,
            n_local_groups=16,
            window_size=128,
            compress_ratio=4,
            cache_config=SimpleNamespace(cache_dtype=kv_cache_dtype, block_size=32, enable_prefix_caching=False),
            prefix="test.layer",
            swa_cache_layer=object(),
        )

    def test_rejects_before_the_layer_stores_a_dtype(self):
        """int8 is A3-only, so A5 must refuse it where the backend is picked."""
        with (
            _hardware_profile(compressed_cache=True),
            patch("vllm_ascend.models.layer.attention.layer._init_kv_cache_quant"),
            pytest.raises(ValueError, match="Supported kv_cache_dtype values: auto, bfloat16, fp8."),
        ):
            DSAAttention(**self._layer_kwargs("int8"))

    def test_the_hint_names_what_this_device_accepts(self):
        """A3 stores int8 and turboquant; naming fp8 there would be wrong either way."""
        with (
            _hardware_profile(compressed_cache=False),
            patch("vllm_ascend.models.layer.attention.layer._init_kv_cache_quant"),
            pytest.raises(
                ValueError,
                match="Supported kv_cache_dtype values: auto, bfloat16, int8, turboquant_4bit_nc.",
            ),
        ):
            DSAAttention(**self._layer_kwargs("fp8"))

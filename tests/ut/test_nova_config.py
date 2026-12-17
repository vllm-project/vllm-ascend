# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_ascend.ascend_config import NovaKVConfig


def test_compression_configuration():
    assert NovaKVConfig(artifact_path="/artifacts").codec_batch_size == 256
    assert NovaKVConfig(artifact_path="/artifacts", codec_batch_size=32).codec_batch_size == 32


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"artifact_path": "  "},
        {"capture_path": "/capture"},
        {"artifact_path": "/books", "capture_path": "/capture"},
        {"artifact_path": "/books", "sample_tokens": 4096},
        {"artifact_path": "/books", "recent_tokens": 0},
        {"artifact_path": "/books", "sink_tokens": 0},
        {"artifact_path": "/books", "bf16_layers": []},
        {"artifact_path": "/books", "codec_batch_size": 0},
    ],
)
def test_invalid_config(options):
    with pytest.raises((TypeError, ValueError)):
        NovaKVConfig(**options)

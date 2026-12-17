# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_ascend.ascend_config import NovaKVConfig


def test_capture_configuration():
    assert NovaKVConfig(capture_path="/capture").artifact_path is None


def test_compression_configuration():
    assert NovaKVConfig(artifact_path="/artifacts").capture_path is None


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"capture_path": "/capture", "artifact_path": "/artifacts"},
        {"artifact_path": "/books", "recent_tokens": 1},
        {"artifact_path": "/books", "sink_tokens": 1},
        {"artifact_path": "/books", "bf16_layers": [27]},
        {"artifact_path": "/books", "codec_batch_size": 0},
        {"capture_path": "/capture", "sample_tokens": 255},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        NovaKVConfig(**options)


def test_explicit_windowless_options():
    config = NovaKVConfig(artifact_path="/books", sink_tokens=0, recent_tokens=0, bf16_layers=[])
    assert not config.bf16_layers

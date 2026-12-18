# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from PIL import Image
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.renderers.base import BaseRenderer

from vllm_ascend.patch.platform import patch_ec_renderer


class _Renderer:
    _validate_mm_uuids = BaseRenderer._validate_mm_uuids

    def __init__(self, *, ec=True, processor_cache=0, prefix_cache=False):
        self.config = SimpleNamespace(
            ec_transfer_config=SimpleNamespace(is_ec_transfer_instance=True) if ec else None,
            cache_config=SimpleNamespace(enable_prefix_caching=prefix_cache),
        )
        self.model_config = SimpleNamespace(multimodal_config=SimpleNamespace(mm_processor_cache_gb=processor_cache))

    def hashes(self, sequence, colors, uuids=None):
        images = [Image.new("RGB", (2, 2), color) for color in colors]
        items = MultiModalDataItems({"image": ImageProcessorItems(images)})
        ids = BaseRenderer._process_mm_uuids(self, {"image": images}, items, uuids or {}, f"renderer0-mm-{sequence}")
        return ProcessorInputs([], items, ids).get_mm_hashes("test-model", "sha256")["image"]


def test_fanout_does_not_alias_the_next_request_when_both_local_caches_are_off():
    assert BaseRenderer._process_mm_uuids is patch_ec_renderer._process_mm_uuids
    encoder, consumer = _Renderer(), _Renderer()
    red, blue, green = [encoder.hashes(i, [color])[0] for i, color in enumerate(["red", "blue", "green"], 1)]
    assert len({red, blue, green}) == 3
    assert consumer.hashes(1, ["red", "blue"]) == [red, blue]
    assert consumer.hashes(2, ["green"]) == [green]
    assert encoder.hashes(4, ["red"]) == [red]


@pytest.mark.parametrize("options", [{}, {"processor_cache": 1}, {"prefix_cache": True}])
def test_ec_keys_agree_across_cache_settings_and_keep_explicit_uuids(options):
    expected = _Renderer(prefix_cache=True).hashes(1, ["red", "blue"], {"image": ["client-red", None]})
    actual = _Renderer(**options).hashes(3, ["red", "blue"], {"image": ["client-red", None]})
    assert actual == expected
    assert actual[0].removeprefix("uuid:") == "client-red"


def test_local_renderer_can_still_skip_hashing():
    renderer = _Renderer(ec=False)
    assert renderer.hashes(2, ["blue"])[0].removeprefix("uuid:") == "renderer0-mm-2-image-0"


def test_ec_renderer_still_validates_uuid_count():
    with pytest.raises(VLLMValidationError, match="same length"):
        _Renderer().hashes(1, ["red", "blue"], {"image": ["red"]})

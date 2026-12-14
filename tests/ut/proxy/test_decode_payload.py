# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from copy import deepcopy

import pytest

from examples.disaggregated_prefill_v1.load_balance_proxy_server_example import decode_payload


def image_message():
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image.png"}}]}


def image_grids():
    return [{"hash": "image", "grid": [1, 16, 20]}]


@pytest.mark.parametrize("messages", [None, "messages", 1, {}, {"content": []}])
def test_invalid_messages_container_preserves_original(messages):
    request = {"messages": messages}
    original = deepcopy(request)
    assert decode_payload(request, image_grids()) is request
    assert request == original


def test_missing_messages_preserves_original():
    request = {"prompt": "hello"}
    assert decode_payload(request, image_grids()) is request


@pytest.mark.parametrize("message", [None, "message", 1, []])
def test_invalid_message_after_image_preserves_original(message):
    request = {"messages": [image_message(), message]}
    original = deepcopy(request)
    assert decode_payload(request, image_grids()) is request
    assert request == original


@pytest.mark.parametrize("content", [1, True, {"type": "text", "text": "hello"}])
def test_invalid_content_container_preserves_original(content):
    request = {"messages": [image_message(), {"role": "user", "content": content}]}
    original = deepcopy(request)
    assert decode_payload(request, image_grids()) is request
    assert request == original


@pytest.mark.parametrize(
    "part",
    [None, "text", 1, [], {}, {"type": None}, {"type": 1}, {"type": []}, {"type": {}}, {"type": "video_url"}],
)
def test_invalid_content_part_after_image_preserves_original(part):
    message = image_message()
    message["content"].append(part)
    request = {"messages": [message]}
    original = deepcopy(request)
    assert decode_payload(request, image_grids()) is request
    assert request == original


@pytest.mark.parametrize("content_fields", [{"content": "hello"}, {"content": None}, {}])
def test_string_and_absent_content_are_preserved_when_rewriting_images(content_fields):
    request = {
        "model": "test-model",
        "messages": [{"role": "assistant", **content_fields}, image_message()],
    }
    original = deepcopy(request)
    result = decode_payload(request, image_grids())
    assert result is not request
    assert request == original
    assert result["messages"][0] == original["messages"][0]
    assert result["messages"][1]["content"] == [
        {"type": "image_embeds", "uuid": "pd-grid-v1:image", "image_embeds": {"image_grid_thw": [1, 16, 20]}}
    ]

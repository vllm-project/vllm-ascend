# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import vllm.v1.worker.gpu.mm.lora as mm_lora

import vllm_ascend.patch.worker.patch_mm_lora  # noqa: F401
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(
    not vllm_version_is("0.34.0"),
    reason="the multimodal LoRA mapping patch is only installed on vLLM v0.34.0",
)


class _FakeModel:
    """Record which modalities reach the tower/connector mapping."""

    def __init__(self):
        self.calls: list[str] = []

    def get_mm_lora_token_counts(self, *, modality, mm_kwargs, num_mm_embeds):
        del mm_kwargs
        self.calls.append(modality)
        return num_mm_embeds, num_mm_embeds

    def get_mm_mapping(self):
        return SimpleNamespace(connector=None)


class _FakeLoRAManager:
    def __init__(self):
        self.set_active_adapters_calls: list[tuple] = []

    def supports_tower_connector_lora(self) -> bool:
        return True

    def set_active_adapters(self, requests, mapping) -> None:
        self.set_active_adapters_calls.append((requests, mapping))


def _mm_feature(
    modality: str,
    num_embeds: int,
    identifier: str | None = None,
    data: object | None = "kwargs",
):
    return SimpleNamespace(
        modality=modality,
        identifier=identifier or f"{modality}-{num_embeds}",
        data=data,
        mm_position=SimpleNamespace(get_num_embeds=lambda: num_embeds),
    )


def _run(features, encoder_outputs=None, scheduled_encoder_inputs=None):
    req_id = "req-0"
    model = _FakeModel()
    lora_manager = _FakeLoRAManager()
    encoder_cache = SimpleNamespace(
        mm_features={req_id: features},
        encoder_outputs=encoder_outputs or {},
    )
    lora_state = SimpleNamespace(
        lora_ids=np.array([7], dtype=np.int32),
        lora_requests={req_id: object()},
    )
    if scheduled_encoder_inputs is None:
        scheduled_encoder_inputs = {req_id: list(range(len(features)))}

    mm_lora.set_active_mm_loras(
        model=model,
        lora_manager=lora_manager,
        encoder_cache=encoder_cache,
        req_id_to_index={req_id: 0},
        lora_state=lora_state,
        scheduled_encoder_inputs=scheduled_encoder_inputs,
    )
    return model, lora_manager, scheduled_encoder_inputs


def test_skips_prompt_embeds_passthrough():
    model, lora_manager, _ = _run([_mm_feature("prompt_embeds", num_embeds=32), _mm_feature("image", 4)])

    assert model.calls == ["image"]
    assert len(lora_manager.set_active_adapters_calls) == 1
    _, mapping = lora_manager.set_active_adapters_calls[0]
    assert mapping.index_mapping == (7, 7, 7, 7)


def test_skips_item_already_in_encoder_outputs():
    cached = _mm_feature("image", num_embeds=8, identifier="cached-image")
    fresh = _mm_feature("image", num_embeds=4, identifier="fresh-image")
    model, lora_manager, _ = _run([cached, fresh], encoder_outputs={"cached-image": object()})

    assert model.calls == ["image"]
    assert len(lora_manager.set_active_adapters_calls) == 1
    _, mapping = lora_manager.set_active_adapters_calls[0]
    assert mapping.index_mapping == (7, 7, 7, 7)


def test_skips_item_without_data():
    model, lora_manager, _ = _run([_mm_feature("image", num_embeds=8, data=None), _mm_feature("image", 4)])

    assert model.calls == ["image"]
    assert len(lora_manager.set_active_adapters_calls) == 1
    _, mapping = lora_manager.set_active_adapters_calls[0]
    assert mapping.index_mapping == (7, 7, 7, 7)


def test_noop_when_every_item_is_cached():
    item = _mm_feature("image", num_embeds=4, identifier="cached-image")
    model, lora_manager, _ = _run([item], encoder_outputs={"cached-image": object()})

    assert model.calls == []
    assert lora_manager.set_active_adapters_calls == []


def test_does_not_mutate_scheduled_encoder_inputs():
    cached = _mm_feature("image", num_embeds=8, identifier="cached-image")
    fresh = _mm_feature("image", num_embeds=4, identifier="fresh-image")
    scheduled = {"req-0": [0, 1]}
    before = deepcopy(scheduled)

    _run([cached, fresh], encoder_outputs={"cached-image": object()}, scheduled_encoder_inputs=scheduled)

    assert scheduled == before


def test_keeps_lora_request_for_fully_filtered_request():
    cached_req = "req-cached"
    fresh_req = "req-fresh"
    cached_lora = object()
    fresh_lora = object()
    model = _FakeModel()
    lora_manager = _FakeLoRAManager()
    encoder_cache = SimpleNamespace(
        mm_features={
            cached_req: [_mm_feature("image", 8, identifier="cached-image")],
            fresh_req: [_mm_feature("image", 4, identifier="fresh-image")],
        },
        encoder_outputs={"cached-image": object()},
    )

    mm_lora.set_active_mm_loras(
        model=model,
        lora_manager=lora_manager,
        encoder_cache=encoder_cache,
        req_id_to_index={cached_req: 0, fresh_req: 1},
        lora_state=SimpleNamespace(
            lora_ids=np.array([7, 8], dtype=np.int32),
            lora_requests={cached_req: cached_lora, fresh_req: fresh_lora},
        ),
        scheduled_encoder_inputs={cached_req: [0], fresh_req: [0]},
    )

    assert model.calls == ["image"]
    assert len(lora_manager.set_active_adapters_calls) == 1
    requests, mapping = lora_manager.set_active_adapters_calls[0]
    assert requests == {cached_lora, fresh_lora}
    assert mapping.index_mapping == (8, 8, 8, 8)


def test_base_module_is_rebound_once():
    assert getattr(
        mm_lora.set_active_mm_loras,
        "_vllm_ascend_mm_lora_encoded_only",
        False,
    )

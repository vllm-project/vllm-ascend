# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Engram table class is skipped by the layerwise reload on every pin."""

import pytest
import torch

pytest.importorskip("vllm.model_executor.model_loader.reload")
from vllm.model_executor.model_loader.reload import meta  # noqa: E402

import vllm_ascend.patch.worker.patch_engram_reload_skip  # noqa: E402,F401  (registers the class)


class AscendParallelEngramEmbedding(torch.nn.Module):
    """Stand-in with the real class name, which is what the skip set is keyed on."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 2))


class DecoderLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))


def test_the_table_class_is_in_the_reload_skip_set():
    assert "AscendParallelEngramEmbedding" in meta.SKIP_MODULES


def test_capture_leaves_the_table_out_of_the_meta_device():
    layer = AscendParallelEngramEmbedding()

    params, buffers = meta.capture_layer_to_meta(layer)

    assert params == {}
    assert buffers == {}
    assert layer.weight.device.type == "cpu"


def test_other_modules_are_still_captured():
    """The registration is keyed on the class name, so the blast radius stays there."""

    params, _ = meta.capture_layer_to_meta(DecoderLayer())

    assert "weight" in params

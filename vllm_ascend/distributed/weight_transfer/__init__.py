#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from collections.abc import Iterator
from contextlib import contextmanager
from typing import cast

import torch
from vllm.distributed.weight_transfer.factory import (
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
)
from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled


def register_engine():
    """Register Ascend weight transfer engines as vLLM plugins."""
    WeightTransferEngineFactory.register_engine(
        "sparse_hccl",
        "vllm_ascend.distributed.weight_transfer.sparse_hccl_engine",
        "SparseHCCLWeightTransferEngine",
    )
    WeightTransferTrainerFactory.register_engine(
        "sparse_hccl",
        "vllm_ascend.distributed.weight_transfer.sparse_hccl_engine",
        "SparseHCCLTrainerWeightTransferEngine",
    )
    WeightTransferEngineFactory.register_engine(
        "hccl",
        "vllm_ascend.distributed.weight_transfer.hccl_engine",
        "HCCLWeightTransferEngine",
    )
    WeightTransferEngineFactory.register_engine(
        "npu_ipc",
        "vllm_ascend.distributed.weight_transfer.npu_ipc_engine",
        "NPUIPCWeightTransferEngine",
    )
    WeightTransferTrainerFactory.register_engine(
        "npu_ipc",
        "vllm_ascend.distributed.weight_transfer.npu_ipc_engine",
        "NPUIPCTrainerWeightTransferEngine",
    )
    WeightTransferTrainerFactory.register_engine(
        "hccl",
        "vllm_ascend.distributed.weight_transfer.hccl_engine",
        "HCCLTrainerWeightTransferEngine",
    )


# vLLM v0.34.0 lacks vllm-project/vllm#68048. Remove this adapter and the
# engine overrides once upstream honors _skip_layerwise_reload.
class _LayerwiseReloadView:
    """Delegate model state while excluding marked layers from modules().

    The upstream layerwise lifecycle traverses modules() to replace and wrap
    parameters. Keep the original model and its children available for final
    post-load hooks and keep all attribute writes on the original model.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        object.__setattr__(self, "_model", model)

    def __getattr__(self, name: str):
        return getattr(self._model, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._model, name, value)

    def modules(self) -> Iterator[torch.nn.Module]:
        for module in self._model.modules():
            if not getattr(module, "_skip_layerwise_reload", False):
                yield module


def layerwise_reload_model(model: torch.nn.Module) -> torch.nn.Module:
    """Select a filtered traversal only for layerwise updates with offload."""
    if direct_reload_enabled() or not any(
        getattr(module, "_skip_layerwise_reload", False) for module in model.modules()
    ):
        return model
    # The upstream lifecycle consumes the Module interface delegated above.
    return cast(torch.nn.Module, _LayerwiseReloadView(model))


@contextmanager
def use_layerwise_reload_view(engine) -> Iterator[None]:
    """Limit the filtered traversal to upstream start/finish calls."""
    model = engine.model
    view = layerwise_reload_model(model)
    if view is model:
        yield
        return
    engine.model = view
    try:
        yield
    finally:
        engine.model = model

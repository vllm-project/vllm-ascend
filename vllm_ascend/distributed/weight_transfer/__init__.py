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

import importlib

from vllm.distributed.weight_transfer.factory import (
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
)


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
    _register_sharded_rdt()


def _register_sharded_rdt():
    """Keep the public backend key and select the transport at lazy load time.

    The pinned upstream factory has no replace/platform-registration API.
    Remove this registry adapter once it supports platform-specific loaders.
    Other platforms retain the original upstream loader.
    """
    engines = (
        (WeightTransferEngineFactory, "sharded_rdt_engine", "ShardedRDTHixlWeightTransferEngine"),
        (WeightTransferTrainerFactory, "sharded_rdt_trainer", "ShardedRDTHixlTrainerWeightTransferEngine"),
    )
    # Preflight both factories before installing either adapter. Older vLLM
    # releases can still use HCCL even when they lack sharded RDT entirely.
    registries = []
    for factory, _, _ in engines:
        registry = getattr(factory, "_registry", None)
        if not isinstance(registry, dict):
            return
        registries.append(registry)
    supported = all(callable(registry.get("sharded_rdt")) for registry in registries)
    for registry, (_, module_name, class_name) in zip(registries, engines):
        original = registry.get("sharded_rdt")
        if original is None:
            continue
        if getattr(original, "_ascend_sharded_rdt", False):
            continue

        def loader(original=original, module_name=module_name, class_name=class_name):
            from vllm.platforms import current_platform

            if current_platform.device_type != "npu":
                return original()
            if not supported:
                raise RuntimeError("Ascend sharded_rdt requires both the vLLM trainer and worker backends")
            from vllm_ascend.distributed.weight_transfer.sharded_rdt_compat import require_backend

            require_backend()
            module = importlib.import_module(f"vllm_ascend.distributed.weight_transfer.{module_name}")
            return getattr(module, class_name)

        loader.__dict__["_ascend_sharded_rdt"] = True
        registry["sharded_rdt"] = loader
        # The upstream Ray executor enables NIXL tensor transport for the
        # literal "sharded_rdt" key before it resolves the factory. Descriptor
        # RPCs use the same engine without requesting that Ray feature.
        if supported:
            registry.setdefault("sharded_rdt_hixl", loader)

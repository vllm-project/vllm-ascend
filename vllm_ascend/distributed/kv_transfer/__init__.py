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

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig


MOONCAKE_MTP1_LOOKAHEAD = "_ascend_mooncake_mtp1_lookahead"


def configure_mooncake_hybrid_lookahead(vllm_config: VllmConfig) -> None:
    """Pass the v0.34.0 platform decision to the connector capability check."""
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return
    if transfer.kv_connector == "MultiConnector":
        connectors = transfer.kv_connector_extra_config.get("connectors", [])
    else:
        connectors = [
            {
                "kv_connector": transfer.kv_connector,
                "kv_role": transfer.kv_role,
                "kv_connector_extra_config": transfer.kv_connector_extra_config,
            }
        ]
    for connector in connectors:
        if connector.get("kv_connector") == "MooncakeHybridConnector":
            connector.get("kv_connector_extra_config", {}).pop(MOONCAKE_MTP1_LOOKAHEAD, None)
    names = [connector.get("kv_connector") for connector in connectors]
    if names not in (["MooncakeHybridConnector"], ["MooncakeHybridConnector", "AscendStoreConnector"]):
        return
    if transfer.kv_role not in ("kv_producer", "kv_consumer") or any(
        connector.get("kv_role") != transfer.kv_role for connector in connectors
    ):
        return
    if len(connectors) == 2:
        store = connectors[1].get("kv_connector_extra_config", {})
        if store.get("backend", "mooncake").lower() not in ("memcache", "mooncake") or store.get(
            "use_layerwise", False
        ):
            return

    model = vllm_config.model_config
    spec = vllm_config.speculative_config
    cache = vllm_config.cache_config
    if (
        model is None
        or model.architecture != "Qwen3_5MoeForConditionalGeneration"
        or not model.is_hybrid
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or spec is None
        or spec.method != "mtp"
        or spec.num_speculative_tokens != 1
        or vllm_config.num_prefill_lookahead_tokens != 1
        or not cache.enable_prefix_caching
        or cache.mamba_cache_mode != "align"
        or vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
    ):
        return

    extra = connectors[0].get("kv_connector_extra_config", {})
    prefill = extra.get("prefill", {})
    decode = extra.get("decode", {})
    parallel = vllm_config.parallel_config
    if (
        prefill.get("tp_size") == decode.get("tp_size") == parallel.tensor_parallel_size
        and parallel.tensor_parallel_size in (1, 2)
        and prefill.get("dp_size") == decode.get("dp_size") == parallel.data_parallel_size == 1
        and prefill.get("pp_size", 1) == decode.get("pp_size", 1) == parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
    ):
        extra[MOONCAKE_MTP1_LOOKAHEAD] = True


def _register_with_class_name_alias(name: str, module_path: str, class_name: str, *, override: bool = False) -> None:
    """Register a connector under its config name and, when they differ, under
    its class name as well.

    MultiConnector keys transfer stats by ``__class__.__name__`` and resolves
    those keys through KVConnectorFactory, which is otherwise indexed by the
    ``kv_connector`` config name. Without the class-name alias, stats
    reconstruction raises ValueError and tears down EngineCore.

    Each registration key needs its own override switch, because
    ``register_connector`` rejects duplicates:

    - ``override=True`` replaces an existing entry under the **config name**
      (used when vllm-ascend takes over an upstream connector). This is the
      only supported way to re-register a name, and it is never silent: the
      caller asks for it explicitly.
    - The **class-name** entry is popped only when this connector is the one
      claiming that class name, after warning if another connector already
      holds it.
    """
    if override:
        KVConnectorFactory._registry.pop(name, None)
    KVConnectorFactory.register_connector(name, module_path, class_name)
    if class_name != name:
        if class_name in KVConnectorFactory._registry:
            logger.warning(
                "Class name '%s' is already registered under a different "
                "config name; overriding it with the alias for module %s.",
                class_name,
                module_path,
            )
        KVConnectorFactory._registry.pop(class_name, None)
        KVConnectorFactory.register_connector(class_name, module_path, class_name)


def register_connector():
    # Override vLLM KV offloading specs with Ascend NPU handlers. The
    # scheduler-side managers stay upstream; only worker-side transfers use
    # torch.npu streams and the Ascend batched memcpy op.
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    for name, class_name in (
        ("CPUOffloadingSpec", "NPUOffloadingSpec"),
        ("TieringOffloadingSpec", "NPUTieringOffloadingSpec"),
    ):
        OffloadingSpecFactory._registry.pop(name, None)
        OffloadingSpecFactory.register_spec(
            name,
            "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
            class_name,
        )

    # override multi_connector as ascend_multi_connector
    if "MultiConnector" in KVConnectorFactory._registry:
        KVConnectorFactory._registry.pop("MultiConnector")
    KVConnectorFactory.register_connector(
        "MultiConnector", "vllm_ascend.distributed.kv_transfer.ascend_multi_connector", "AscendMultiConnector"
    )

    if "HiSparseConnector" in KVConnectorFactory._registry:
        _register_with_class_name_alias(
            "HiSparseConnector", "vllm_ascend.hisparse.connector", "HiSparseConnector", override=True
        )

    KVConnectorFactory.register_connector(
        "MooncakeConnectorV1", "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector", "MooncakeConnector"
    )

    KVConnectorFactory.register_connector(
        "MooncakeD2RHConnectorV1",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_d2rh_connector",
        "MooncakeD2RHConnectorV1",
    )

    _register_with_class_name_alias(
        "MooncakeConnectorV2",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector",
        "MooncakeSFACompatibleConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakePullConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector",
        "MooncakeSFACompatibleConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakePushConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector",
        "MooncakePushConnector",
    )

    KVConnectorFactory.register_connector(
        "LayerwisePoolConnector",
        "vllm_ascend.distributed.kv_transfer.pd_pool.connector",
        "LayerwisePoolConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakeHybridConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector",
        "MooncakeConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakeConnectorStoreV1",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
        "AscendStoreConnector",
    )

    KVConnectorFactory.register_connector(
        "AscendStoreConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
        "AscendStoreConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakeLayerwiseConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector",
        "MooncakeLayerwiseConnector",
    )

    _register_with_class_name_alias(
        "UCMConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ucm_connector.connector",
        "UCMConnectorV1",
    )

    # vLLM's native offloading worker assumes attention KV caches are packed
    # into one Tensor. Ascend keeps K/V as separate tensors, so replace only
    # the connector's worker-side canonicalization boundary while reusing the
    # upstream scheduler, manager, metrics, and transfer lifecycle.
    _register_with_class_name_alias(
        "OffloadingConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector",
        "AscendOffloadingConnector",
        override=True,
    )

    # No class-name alias here: this connector does not override
    # get_kv_connector_stats, so it never emits stats to reconstruct.
    KVConnectorFactory.register_connector(
        "PreemptOffloadConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.preempt_offload_connector",
        "PreemptOffloadConnectorV1",
    )

    KVConnectorFactory.register_connector(
        "SfaRemoteD2HConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector",
        "SfaRemoteD2HConnector",
    )

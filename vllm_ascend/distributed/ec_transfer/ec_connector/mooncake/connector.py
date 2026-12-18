# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""Role shell for the Ascend Mooncake encoder-cache connector."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorRole,
    ECConnectorWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_ec_connector import (
    ECMooncakeConnector,
)
from vllm.distributed.parallel_state import get_tp_group

from vllm_ascend.ascend_config import get_vision_sp_min_tokens
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import (
    AscendECMooncakeScheduler,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.worker import (
    AscendECMooncakeWorker,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.vision_sp import is_vision_sp_follower

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig


class AscendECMooncakeConnector(ECMooncakeConnector):
    """Reuse upstream scheduling and replace only worker device primitives."""

    def __init__(self, vllm_config: VllmConfig, role: ECConnectorRole) -> None:
        # Initialize the public connector shell directly.  Upstream currently
        # constructs its concrete worker in ``ECMooncakeConnector.__init__``;
        # relying on downstream factory hooks would couple this plugin to a
        # locally patched vLLM checkout.
        """Create only the requested Ascend scheduler or worker role."""
        ECConnectorBase.__init__(self, vllm_config=vllm_config, role=role)
        self._scheduler = None
        self._worker = None
        self._closed = False
        self._vision_sp_follower = False

        ec = vllm_config.ec_transfer_config
        if ec is not None and ec.is_encode_only and get_vision_sp_min_tokens(vllm_config) > 0:
            # Rank 0 has the complete embedding on both sides of the SP
            # threshold. Only it may reserve and push to P.
            if role == ECConnectorRole.WORKER:
                self._vision_sp_follower = is_vision_sp_follower(vllm_config, get_tp_group())
                if self._vision_sp_follower:
                    return

            # Upstream Mooncake requires one producer. Give only the EC
            # delegates its topology, leaving model and connector TP intact.
            vllm_config = copy(vllm_config)
            vllm_config.parallel_config = copy(vllm_config.parallel_config)
            vllm_config.parallel_config.tensor_parallel_size = 1

        if role == ECConnectorRole.SCHEDULER:
            self._scheduler = AscendECMooncakeScheduler(vllm_config)
        elif role == ECConnectorRole.WORKER:
            self._worker = AscendECMooncakeWorker(vllm_config)
        else:
            raise ValueError(f"Unknown EC connector role: {role}")

    # Upstream reset/shutdown already tolerate an absent worker. Skip the
    # producer callbacks too, so the follower contributes no completion state.
    def start_worker_services(self) -> None:
        if not self._vision_sp_follower:
            super().start_worker_services()

    def start_save_caches(self, **kwargs: Any) -> None:
        if not self._vision_sp_follower:
            super().start_save_caches(**kwargs)

    def save_caches(self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs: Any) -> None:
        if not self._vision_sp_follower:
            super().save_caches(encoder_cache, mm_hash, **kwargs)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        if self._vision_sp_follower:
            return None, None
        return super().get_finished(finished_req_ids)

    def build_connector_worker_meta(self) -> ECConnectorWorkerMetadata | None:
        if self._vision_sp_follower:
            return None
        return super().build_connector_worker_meta()

# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""Role shell for the Ascend CPU encoder-cache offload connector."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole


class AscendECCPUConnector(ECCPUConnector):
    """Adapt upstream ECCPU scheduling and transfer plumbing for Ascend."""

    def __init__(self, vllm_config: VllmConfig, role: ECConnectorRole) -> None:
        ec_config = vllm_config.ec_transfer_config
        if ec_config is None:
            raise ValueError("ec_transfer_config must be configured")
        extra = ec_config.ec_connector_extra_config
        raw_p2p = extra.get("ec_enable_p2p", extra.get("ec_enable_nixl", False))
        p2p_enabled = raw_p2p if isinstance(raw_p2p, bool) else str(raw_p2p).strip().lower() in ("true", "1", "yes")
        if p2p_enabled:
            raise ValueError(
                "Ascend ECCPUConnector does not support P2P transfers; disable ec_enable_p2p and ec_enable_nixl."
            )
        super().__init__(vllm_config, role)

    def _make_worker(self, vllm_config: VllmConfig):
        from vllm_ascend.distributed.ec_transfer.ec_connector.cpu.worker import (
            AscendECCPUWorker,
        )

        return AscendECCPUWorker(vllm_config)

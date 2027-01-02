# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

"""Connector names implemented or adapted by vllm-ascend.

Unknown/custom connector names are intentionally treated as upstream
connectors by the MRV2 cache-view selection. Add a custom Ascend connector
name here if it requires Ascend's tuple/list container views.
"""

ASCEND_KV_CONNECTORS = frozenset(
    {
        "AscendStoreConnector",
        "HiSparseConnector",
        "LayerwisePoolConnector",
        "MooncakeConnectorStoreV1",
        "MooncakeConnectorV1",
        "MooncakeConnectorV2",
        "MooncakeD2RHConnectorV1",
        "MooncakeHybridConnector",
        "MooncakeLayerwiseConnector",
        "MooncakePullConnector",
        "MooncakePushConnector",
        "OffloadingConnector",
        "PreemptOffloadConnector",
        "SfaRemoteD2HConnector",
        "UCMConnector",
    }
)

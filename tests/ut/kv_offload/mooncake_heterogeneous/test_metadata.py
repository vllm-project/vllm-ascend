# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from __future__ import annotations

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.metadata import (
    LayerMeta,
    MooncakeHeterogeneousConnectorMetadata,
)

# Metadata
# --------------------------------------------------------------------------


def test_connector_metadata_extends_the_shared_type() -> None:
    # The shared facade asserts MooncakeConnectorMetadata in start_load_kv.
    metadata = MooncakeHeterogeneousConnectorMetadata()

    assert isinstance(metadata, MooncakeConnectorMetadata)
    assert metadata.send_requests == {}

    metadata.add_send_request("p-request", "transfer-0", [5, 6])
    assert metadata.send_requests["p-request"].local_block_ids == (5, 6)


def test_layer_metadata_descriptors_do_not_share_state() -> None:
    first, second = LayerMeta(), LayerMeta()
    first.block_len.append(128)

    assert second.block_len == []

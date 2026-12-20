# SPDX-License-Identifier: Apache-2.0
"""Wire protocol structures shared by the mooncake v1 KV connectors.

The pull connector (``mooncake_connector``) and the layerwise connector
(``mooncake_layerwise_connector``) exchange these message types and metadata
structures over ZMQ. The field names, field order and default values are part
of the wire format. Optional additions must decode older metadata using safe
defaults. Loading the wire types requires only the standard library and
``msgspec``.
"""

from dataclasses import dataclass, field
from typing import Any, TypedDict

import msgspec

# Messages exchanged by the pull (P/D) connector handshake.
GET_META_MSG = b"get_meta_msg"
DONE_RECVING_MSG = b"done_recving_msg"

# Messages exchanged by the layerwise connector handshake.
DONE_SENDING_MSG = b"done_sending_msg"
FAILED_SENDING_MSG = b"failed_sending_msg"

# InputProcessor.assign_request_id appends a hyphen and eight UUID characters.
_RANDOM_REQUEST_ID_SUFFIX_LENGTH = 9


class RemotePortInfo(TypedDict):
    num: int
    host: str


class PullAgentMetadata(msgspec.Struct, omit_defaults=True, dict=True):
    engine_id: str
    te_rpc_port: int
    kv_group2layeridx: dict[int, tuple[dict[str, Any], list[int]]]
    block_size: int
    kv_caches_base_addr: list[list[int]]
    block_size_scale: list[list[int]]
    num_blocks: int
    block_lens: list[list[int]]
    block_strides: list[list[int]]
    local_ip: str = ""
    handshake_port: int = 0


@dataclass
class LayerMetadata:
    tensor_group_idx: list[int]
    kv_caches_base_addr: list[int]
    block_len: list[int]
    block_size_scale: list[int]
    # Older peers describe contiguous blocks, whose stride equals block_len.
    block_stride: list[int] = field(default_factory=list)


class LayerwiseAgentMetadata(msgspec.Struct, omit_defaults=True, dict=True):
    te_rpc_port: int
    layer_metadata: dict[str, LayerMetadata]


__all__ = [
    "DONE_RECVING_MSG",
    "DONE_SENDING_MSG",
    "FAILED_SENDING_MSG",
    "GET_META_MSG",
    "LayerMetadata",
    "LayerwiseAgentMetadata",
    "PullAgentMetadata",
    "RemotePortInfo",
]


def get_external_request_id(request_id: str) -> str:
    # Keep wire decoding independent of vLLM initialization. Match the
    # input processor even when an external ID ends in a suffix-like string.
    from vllm import envs

    if envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION:
        return request_id
    return request_id[:-_RANDOM_REQUEST_ID_SUFFIX_LENGTH]

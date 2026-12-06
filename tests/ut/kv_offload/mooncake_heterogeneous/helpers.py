# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared builders for the heterogeneous connector tests."""

from __future__ import annotations

import socket
from types import SimpleNamespace
from typing import Any

import msgspec
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.adapter import (
    MooncakeXferMetadata,
    MooncakeXferResponse,
)

LAYER_NAMES = ("model.layers.0.self_attn", "model.layers.1.self_attn")
DECODE_HOST = "10.20.0.5"
DECODE_RPC_PORT = 9100
# Fused block of the Decode layout for the caches `make_kv_caches` builds:
# one head, two tokens, one k half and one v half of two float32 elements.
FUSED_BLOCK_BYTES = 2 * (2 + 2) * 4


def make_vllm_config(*, extra_config: dict[str, Any] | None = None, is_producer: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config=dict(extra_config or {}),
            kv_port=5000,
            kv_is_kv_producer_unused=None,
            is_kv_producer=is_producer,
            is_kv_consumer=not is_producer,
            engine_id="engine-p",
        ),
        cache_config=SimpleNamespace(block_size=2),
        model_config=SimpleNamespace(get_num_layers=lambda parallel_config: len(LAYER_NAMES)),
        parallel_config=SimpleNamespace(data_parallel_rank=0, tensor_parallel_size=1, pipeline_parallel_size=1),
    )


def make_request(request_id: str = "p-request", transfer_id: str | None = None, **overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "request_id": request_id,
        "kv_transfer_params": {} if transfer_id is None else {"transfer_id": transfer_id},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_kv_caches(
    layer_names: tuple[str, ...] = LAYER_NAMES,
    num_blocks: int = 4,
) -> dict[str, list[torch.Tensor]]:
    """Per-layer split (k, v) caches shaped (blocks, tokens, heads, dim)."""
    return {
        name: [
            torch.full((num_blocks, 2, 1, 2), float(index + 1)),
            torch.full((num_blocks, 2, 1, 2), -float(index + 1)),
        ]
        for index, name in enumerate(layer_names)
    }


def make_xfer_metadata(
    *,
    layer_names: tuple[str, ...] = LAYER_NAMES,
    req_blocks: dict[str, tuple[str, list[list[int]]]] | None = None,
    decode_block_len: int = 64,
    remote_pp_size: int = 1,
    layout_id: int = 0,
    requires_draft_context_kv: bool = False,
    base_addresses: list[int] | None = None,
    kv_block_lens: list[int] | None = None,
) -> MooncakeXferMetadata:
    num_layers = len(layer_names)
    return MooncakeXferMetadata(
        remote_hostname=DECODE_HOST,
        remote_port=DECODE_RPC_PORT,
        remote_tp_size=1,
        remote_tp_rank=0,
        req_blocks=req_blocks if req_blocks is not None else {"d-0": ("transfer-0", [[3, 4]])},
        kv_caches_base_addr=(
            base_addresses if base_addresses is not None else [0x10000 + i * 0x1000 for i in range(num_layers)]
        ),
        block_lens=[decode_block_len] * num_layers,
        kv_block_lens=kv_block_lens if kv_block_lens is not None else [decode_block_len // 2] * num_layers,
        registered_layer_names=list(layer_names),
        registered_layer_indices=list(range(num_layers)),
        registered_group_indices=[0] * num_layers,
        remote_pp_size=remote_pp_size,
        layout_id=layout_id,
        requires_draft_context_kv=requires_draft_context_kv,
    )


def make_layout(
    *,
    layer_names: tuple[str, ...] = LAYER_NAMES,
    transfer_id: str = "transfer-0",
    destination_block_ids: list[int] | None = None,
    decode_block_len: int = 64,
) -> dict[str, Any]:
    """The adapter-cached layout the worker transfers to."""
    blocks = [3, 4] if destination_block_ids is None else list(destination_block_ids)
    return {
        "remote_hostname": DECODE_HOST,
        "te_rpc_port": DECODE_RPC_PORT,
        "layer_metadata": {
            name: {
                "kv_caches_base_addr": [0x10000 + index * 0x1000],
                "block_len": [decode_block_len],
                "kv_block_len": decode_block_len // 2,
            }
            for index, name in enumerate(layer_names)
        },
        "req_blocks": {"d-0": (transfer_id, [blocks])},
    }


def decode_reply(payload: bytes) -> MooncakeXferResponse:
    return msgspec.msgpack.decode(payload, type=MooncakeXferResponse)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])

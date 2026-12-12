# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded messages exchanged only by a local scheduler and its PP0 workers."""

from dataclasses import dataclass

import msgspec

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import LoadGeneration

MAX_PACKET_BYTES = 64 * 1024
MAX_CLAIMS = 32


@dataclass(frozen=True)
class ClaimSpec:
    generation: LoadGeneration
    nbytes: int
    shape: tuple[int, ...]
    dtype: str


def encode_claims(specs: list[ClaimSpec]) -> bytes:
    return msgspec.msgpack.encode(specs)


def decode_claims(data: bytes) -> list[ClaimSpec]:
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError("Oversized Mooncake claim")
    try:
        specs = msgspec.msgpack.decode(data, type=list[ClaimSpec])
    except msgspec.DecodeError as exc:
        raise ValueError("Invalid Mooncake claim") from exc
    if not specs or len(specs) > MAX_CLAIMS:
        raise ValueError("Invalid Mooncake claim count")
    return specs


def encode_reply(ticket: int, numbers: list[int]) -> bytes:
    return msgspec.msgpack.encode((ticket, numbers))


def decode_reply(data: bytes) -> tuple[int, list[int]]:
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError("Oversized Mooncake claim reply")
    try:
        return msgspec.msgpack.decode(data, type=tuple[int, list[int]])
    except msgspec.DecodeError as exc:
        raise ValueError("Invalid Mooncake claim reply") from exc

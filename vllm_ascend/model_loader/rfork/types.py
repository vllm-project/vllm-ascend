# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

# Protocol v2 separates the deterministic compatibility lookup key (seed_key)
# from the per-seed-session CSPRNG access credential (seed_token).
RFORK_PROTOCOL_VERSION = 2
SEED_TOKEN_HEADER = "SEED_TOKEN"
SEED_TOKEN_NUM_BYTES = 32


def generate_seed_token() -> str:
    """Generate a high-entropy per-session credential for the seed HTTP service."""
    return secrets.token_urlsafe(SEED_TOKEN_NUM_BYTES)


def validate_seed_token(token: object) -> str:
    """Validate that a seed token is a non-empty printable ASCII header token."""
    if not isinstance(token, str) or not token:
        raise ValueError("RFork seed token must be a non-empty string")
    if not token.isascii() or any(ch.isspace() or ord(ch) < 0x21 or ord(ch) == 0x7F for ch in token):
        raise ValueError("RFork seed token must contain only printable non-whitespace ASCII characters")
    return token


class RForkLifecycleState(Enum):
    INITIALIZED = auto()
    REGISTERED = auto()
    LEASED = auto()
    TRANSFERRED = auto()
    READY = auto()
    CLEANUP_REQUIRED = auto()
    SERVING = auto()
    FINALIZED = auto()


class LeaseReleaseResult(Enum):
    RELEASED = auto()
    RETRYABLE = auto()
    REJECTED = auto()


class SeedRemovalResult(Enum):
    REMOVED = auto()
    ABSENT = auto()
    DRAINING = auto()
    UNSUPPORTED = auto()
    UNCONFIRMED = auto()
    RETRYABLE = auto()
    REJECTED = auto()

    def __bool__(self) -> bool:
        return self in (SeedRemovalResult.REMOVED, SeedRemovalResult.ABSENT)


class SeedReportStatus(Enum):
    ACCEPTED = auto()
    RETRYABLE = auto()
    REJECTED = auto()


@dataclass(frozen=True, slots=True)
class SeedReportResult:
    status: SeedReportStatus
    reason: str = ""

    def __bool__(self) -> bool:
        return self.status is SeedReportStatus.ACCEPTED


class RForkSeedServiceStartResult(Enum):
    STARTED = auto()
    DEFERRED = auto()
    FAILED = auto()

    def __bool__(self) -> bool:
        return self is RForkSeedServiceStartResult.STARTED


@dataclass(frozen=True, slots=True)
class RForkFallbackCleanupResult:
    service_stopped: bool
    lease_released: bool
    memory_reset: bool

    def __bool__(self) -> bool:
        return self.service_stopped and self.lease_released and self.memory_reset

    @property
    def can_schedule_seed(self) -> bool:
        """Whether fallback may start now or defer only on lease release."""
        return self.service_stopped and self.memory_reset


@dataclass(frozen=True, slots=True)
class RForkIdentity:
    tp_rank: int
    global_rank: int
    is_draft_model: bool = False
    pp_rank: int | None = None
    ep_rank: int | None = None
    compatibility_fingerprint: str | None = None
    # Set only when weight content is sharded across the DP dimension
    # (fine-grained TP, or MoE with data_parallel_size > 1); replicated DP
    # ranks share one seed pool and leave this None.
    sharded_dp_rank: int | None = None


@dataclass(frozen=True, slots=True)
class SeedLease:
    seed_ip: str
    seed_port: int
    user_id: str
    seed_rank: int
    seed_key: str
    # Legacy planners hold the allocation until put_seed, without expiry or renewal.
    lease_ttl_sec: float | None = None
    # Per-seed-session CSPRNG credential returned by the planner for seed HTTP auth.
    seed_token: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class SeedAdvertisement:
    seed_ip: str
    seed_port: int
    seed_rank: int
    seed_token: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class SeedTransferInfo:
    session_id: str
    weights: Mapping[str, Any]
    # NPU storage format per weight; receivers reject divergent layouts.
    formats: Mapping[str, Any] | None = None

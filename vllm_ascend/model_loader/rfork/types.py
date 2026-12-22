# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

RFORK_PROTOCOL_VERSION = 1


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
    # (component, group size, rank) only for separately sharded vocabulary weights.
    vocab_shards: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class SeedLease:
    seed_ip: str
    seed_port: int
    user_id: str
    seed_rank: int
    seed_key: str
    # Legacy planners hold the allocation until put_seed, without expiry or renewal.
    lease_ttl_sec: float | None = None


@dataclass(frozen=True, slots=True)
class SeedAdvertisement:
    seed_ip: str
    seed_port: int
    seed_rank: int


@dataclass(frozen=True, slots=True)
class SeedTransferInfo:
    session_id: str
    weights: Mapping[str, Any]
    # NPU storage format per weight; receivers reject divergent layouts.
    formats: Mapping[str, Any] | None = None

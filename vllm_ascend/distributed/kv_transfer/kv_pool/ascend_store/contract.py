# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Narrow capability probes for the optional vLLM Core recovery contracts.

vLLM-Ascend supports several vLLM Core pins at once.  The supported release
pins (v0.35.0 and the verified main commit) predate the selective-recovery
evidence contract (KVLoadAttestation / KVLoadFailureReport and the
KVConnectorOutput.load_attestations channel) and the terminal receive
attempt-identity contract (KVConnectorTransferResults /
KVConnectorOutput.finished_recving_generations and the connector opt-in
supports_attempt_terminal_identity).  The AscendStore connector must import
and run on those pins with its legacy fail/recompute behavior, must not
invent stand-in runtime classes and must not swallow real import errors.

Every probe below inspects the real imported modules and classes:

* an evidence-contract class counts only when it is a real class exported by
  vllm.v1.outputs (a mocked module's auto-created attribute is not a type);
* a contract field counts only when it is declared on the real dataclass
  (__dataclass_fields__);
* the terminal-identity opt-in counts only when KVConnectorBase_V1 really
  declares the property and note_transfer_attempt.

The AscendStore evidence path keeps its own probe (evidence.contract_available)
so the existing test-only contract stand-ins keep working; this module builds
the additional channel/field probes on top of it.
"""

from __future__ import annotations

import inspect
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorTransferResults,
)
from vllm.v1.outputs import KVConnectorOutput

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import evidence as _evidence


def _has_dataclass_field(cls: Any, name: str) -> bool:
    fields = getattr(cls, "__dataclass_fields__", None)
    return isinstance(fields, dict) and name in fields


def evidence_contract_available() -> bool:
    """Whether the Core ships the v1 load-evidence contract classes."""
    return bool(_evidence.contract_available())


def load_attestations_field_available() -> bool:
    """Whether KVConnectorOutput carries the positive-attestation channel."""
    return _has_dataclass_field(KVConnectorOutput, "load_attestations")


def quarantine_contract_available() -> bool:
    """Whether a non-terminal attestation can express permanent quarantine.

    A receive that failed with an unknown transport writer state publishes
    no finished record; the only safe statement is a non-terminal
    KVLoadAttestation carrying the attempt generation and rank, which the
    Core scheduler consumes as a permanent quarantine of the claim.  Both
    the attestation class and the output channel must exist.
    """
    return evidence_contract_available() and load_attestations_field_available()


def terminal_identity_contract_available() -> bool:
    """Whether the Core echoes terminal receive attempt identities.

    Requires the additive finished_recving_generations field on both the
    worker transfer results and the scheduler connector output, the
    connector opt-in property, and the scheduler-to-connector
    note_transfer_attempt hook that binds the generation at dispatch.
    """
    return (
        _has_dataclass_field(KVConnectorTransferResults, "finished_recving_generations")
        and _has_dataclass_field(KVConnectorOutput, "finished_recving_generations")
        and isinstance(
            inspect.getattr_static(KVConnectorBase_V1, "supports_attempt_terminal_identity", None),
            property,
        )
        and callable(getattr(KVConnectorBase_V1, "note_transfer_attempt", None))
    )


def kv_load_attestation_class() -> Any:
    """The real KVLoadAttestation class, or None on a pin without it.

    Read through the evidence module at call time so the test-only contract
    stand-ins installed by the unit tests are honoured as well.
    """
    cls = _evidence.KVLoadAttestation
    return cls if isinstance(cls, type) else None

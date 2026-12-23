# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend classification for speculative CPU sequence-length snapshots."""

from vllm_ascend.attention.dsa_v1 import AscendDSABackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend

_DEVICE_NATIVE_BACKENDS = (
    AscendDSABackend,
    AscendFlashAttentionBackend,
    AscendSFAIndexerBackend,
    AscendSFABackend,
)


def backend_needs_exact_host_seq_lens(backend: type) -> bool:
    """Whether an attention backend consumes rejection-corrected CPU lengths.

    The experiment only skips the D2H snapshot for backends whose device-length
    path is known. New or unrecognized backends retain the exact CPU snapshot.
    """
    if not isinstance(backend, type):
        return True
    return not issubclass(backend, _DEVICE_NATIVE_BACKENDS)

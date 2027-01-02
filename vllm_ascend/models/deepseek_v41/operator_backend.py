# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the paired cache writer and attention reader for DeepSeek V4.1."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .cache_config import DSV41PackedKVFormat

if TYPE_CHECKING:
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata

    from .mixed_quant_attention import MixedQuantPackedCacheOps


@dataclass(frozen=True)
class BackendCapabilities:
    """Operators supplied by a V4.1 backend, independent of the installed wheel."""

    mla: bool = False
    prolog: bool = False
    epilogue: bool = False
    qli: bool = False
    qsli: bool = False
    compressor: bool = False
    mega_compressor: bool = False


class DSV41PackedCacheOps(Protocol):
    """Cache operations shared with the existing device adaptor."""

    uses_a5_smla_metadata: ClassVar[bool] = True
    needs_graph_replay_window_buffer: ClassVar[bool] = False

    @staticmethod
    def write_attention_cache(
        cache: torch.Tensor, flat_slots: torch.Tensor, values: torch.Tensor, *, kind: str
    ) -> None: ...

    def run_sparse_mla(
        self,
        q: torch.Tensor,
        ori_kv: torch.Tensor,
        cmp_kv: torch.Tensor | None,
        metadata,
        compressed_indices: torch.Tensor | None,
        *,
        window_size: int,
        sinks: torch.Tensor,
        softmax_scale: float,
        compressed_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class PrologResult:
    """Outputs produced by an optional fused V4.1 MLA prolog backend (RFC #28718 WS-2)."""

    q_nope: torch.Tensor
    q_rope: torch.Tensor
    qr_out: torch.Tensor | None = None
    qr_fp8: torch.Tensor | None = None


@dataclass(frozen=True)
class IndexerRequest:
    """Per-layer selection inputs. Only the candidate source writes the shared blocks."""

    cache: "AscendDSAV41Metadata"
    topk: int
    compress_ratio: int
    is_candidate_source: bool
    candidate_block_size: int
    candidate_topk_blocks: int
    candidates: torch.Tensor | None
    candidate_lengths: torch.Tensor | None


@dataclass(frozen=True)
class IndexerResult:
    """Outputs produced by an optional V4.1 sparse indexer backend (RFC #28718 WS-3)."""

    topk_indices: torch.Tensor
    topk_lengths: torch.Tensor | None = None


class DSV41OperatorBackend(DSV41PackedCacheOps, Protocol):
    """Optional stages return None to keep their existing framework implementation."""

    kv_format: ClassVar[DSV41PackedKVFormat]
    capabilities: ClassVar[BackendCapabilities]

    def prepare_weights(self, module) -> None:
        """Optional load-time weight layout hook (e.g. FRACTAL_NZ to ND for WS-2)."""
        return None

    def run_prolog(self, attn, hidden_states, positions, kv_cache, metadata) -> PrologResult | None:
        return None

    def run_epilogue(self, attn, attn_out, positions, metadata) -> torch.Tensor | None:
        return None

    def run_indexer(
        self, source_cache, query, weights, positions, metadata: IndexerRequest, *, sparse: bool
    ) -> IndexerResult | None:
        return None

    def run_compressor(self, attn, hidden_states, state_metadata) -> torch.Tensor | None:
        return None


def uses_flashinfer(config: VllmConfig) -> bool:
    backend = getattr(getattr(config, "attention_config", None), "backend", None)
    return backend is AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41


def resolve_packed_cache_ops_cls(
    config: VllmConfig,
) -> type[DSV41PackedCacheOps] | type["MixedQuantPackedCacheOps"] | None:
    if uses_flashinfer(config):
        from .flashinfer.mla import FlashInferPackedCacheOps

        return FlashInferPackedCacheOps
    # Loading device_op during module import can re-enter it through ops.fused_moe.
    from vllm_ascend.device.device_op import DeviceOperator

    return DeviceOperator.get_dsv41_packed_cache_ops()


def resolve_packed_cache_ops(config: VllmConfig) -> DSV41PackedCacheOps | type["MixedQuantPackedCacheOps"] | None:
    if uses_flashinfer(config):
        from .flashinfer.mla import FlashInferPackedCacheOps

        return FlashInferPackedCacheOps(config)
    # Loading device_op during module import can re-enter it through ops.fused_moe.
    from vllm_ascend.device.device_op import DeviceOperator

    return DeviceOperator.get_dsv41_packed_cache_ops()

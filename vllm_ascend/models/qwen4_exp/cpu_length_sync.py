# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Identify Qwen consumers that accept optimistic CPU sequence lengths.

This is an initialization-time capability, not per-batch queue admission.
The runner skips both the exact-count D2H producer and its synchronized
consumer; rejection-corrected positions and execution lengths stay on device.
"""

import importlib
import sys
from typing import Any


def _optional_symbol(module_name: str, attr: str) -> Any:
    """Return ``module.attr``, or ``None`` when that optional module is absent.

    Upstream Qwen4-Exp modules may be absent or renamed across paired vLLM
    releases; dropping just the missing whitelist entries keeps this check
    strictly more conservative instead of disabling the device-length path.
    """
    try:
        module = sys.modules.get(module_name)
        if module is None:
            module = importlib.import_module(module_name)
        return getattr(module, attr, None)
    except Exception:
        return None


def _present(*symbols: Any) -> tuple[type, ...]:
    """Drop unavailable or non-class symbols so they never whitelist a builder."""
    return tuple(symbol for symbol in symbols if isinstance(symbol, type))


def can_skip_qwen_cpu_length_sync(runner: Any) -> bool:
    """Return False for consumers that still require exact CPU lengths."""
    config = getattr(runner, "ascend_config", None)
    if config is None:
        return False
    try:
        # The inventories and these worker-only dependencies exist only after
        # model/KV initialization. Keep CPU-only module imports lightweight.
        # main renamed the QSA side-cache module and its builder/backend; the
        # release tree still ships qsa_cache.py.
        QSAIndexerMetadataBuilder = _optional_symbol(
            "vllm.models.qwen4_exp.common.qsa_indexer",
            "QSAIndexerMetadataBuilder",
        )
        Qwen4ExpQSAMetadataBuilder = _optional_symbol(
            "vllm.models.qwen4_exp.amd.qsa",
            "Qwen4ExpQSAMetadataBuilder",
        )
        from vllm.v1.attention.backends.short_conv_attn import (
            PleShortConvAttentionBackend,
            PleShortConvAttentionMetadataBuilder,
        )

        from vllm_ascend.attention.gdn_attn_builder import (
            AscendGDNAttentionBackend,
            AscendGDNAttentionMetadataBuilder,
            AscendGDNFusedAttentionBackend,
            AscendGDNHostMetadataBackend,
            AscendGDNHostMetadataBuilder,
        )
        from vllm_ascend.models.qwen4_exp import qsa as ascend_qsa
        from vllm_ascend.models.qwen4_exp.hisparse import AscendQSAHiSparseBackend, AscendQSAHiSparseMetadataBuilder
        from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
        from vllm_ascend.models.qwen4_exp.qsa import (
            AscendQSABackend,
            AscendQSAImpl,
            AscendQSAMetadataBuilder,
        )
        from vllm_ascend.models.qwen4_exp.recoverssm_config import QWEN4_GDN_ARCHITECTURES
        from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator

        state = runner.model_state
        if (
            type(state) is not AscendQwen4ExpModelState
            or runner.model_config.architecture not in QWEN4_GDN_ARCHITECTURES
        ):
            return False

        # CP partitions CPU length metadata into local cache rows. Sparse KV
        # offload uses exact computed-token boundaries to restore cache tails.
        parallel = runner.parallel_config
        if (
            parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or config.sparse_kv_offload_config.enabled
        ):
            return False

        if runner.supports_mm_inputs:
            # Ordinary media embeddings live only in the prompt. Their existing
            # gather path skips completed prompts using the CPU upper bound;
            # real-time/interleaved media can still need an exact token window.
            encoder = getattr(state, "encoder_runner", None)
            if encoder is None or encoder.is_realtime is not False:
                return False

        qsa_state_builders: tuple[type, ...] = _present(QSAIndexerMetadataBuilder)
        ascend_state_builder = getattr(ascend_qsa, "AscendQSAStateMetadataBuilder", None)
        if (
            isinstance(QSAIndexerMetadataBuilder, type)
            and isinstance(ascend_state_builder, type)
            and issubclass(ascend_state_builder, QSAIndexerMetadataBuilder)
        ):
            qsa_state_builders += (ascend_state_builder,)
        allowed_builders = {
            AscendQSABackend: (
                *_present(Qwen4ExpQSAMetadataBuilder),
                AscendQSAMetadataBuilder,
            ),
            ascend_qsa.AscendQSAIndexerBackend: qsa_state_builders,
            ascend_qsa.AscendQSACompressedKeyBackend: qsa_state_builders,
            AscendGDNAttentionBackend: (AscendGDNAttentionMetadataBuilder,),
            AscendGDNHostMetadataBackend: (AscendGDNHostMetadataBuilder,),
            AscendGDNFusedAttentionBackend: (AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder),
            PleShortConvAttentionBackend: (PleShortConvAttentionMetadataBuilder,),
        }
        target_pairs = tuple(
            (group.backend, type(group.get_metadata_builder(0)))
            for cache_groups in runner.attn_groups
            for group in cache_groups
        )
        draft_pairs = tuple(
            (group.backend, type(group.get_metadata_builder(0)))
            for cache_groups in runner.speculator.attn_groups
            for group in cache_groups
        )
        if type(runner.speculator) is AscendMTPSpeculator:
            if getattr(getattr(runner, "cache_config", None), "use_replayssm", False):
                from vllm_ascend.attention.gdn_recoverssm_metadata import (
                    AscendGDNRecoverSSMAttentionBackend,
                    AscendGDNRecoverSSMMetadataBuilder,
                )
                from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend, AscendPLEMetadataBuilder

                allowed_builders[AscendGDNRecoverSSMAttentionBackend] = (AscendGDNRecoverSSMMetadataBuilder,)
                allowed_builders[AscendPLEBackend] = (AscendPLEMetadataBuilder,)
                allowed_builders[PleShortConvAttentionBackend] += (AscendPLEMetadataBuilder,)
            # The dense MTP backend changes layout negotiation only. Its
            # metadata builder is shared with dense QSA, unlike the HiSparse target.
            draft_qsa_backends = (AscendQSABackend, ascend_qsa.AscendQSAHiSparseDraftBackend)
            allowed_builders[ascend_qsa.AscendQSAHiSparseDraftBackend] = (AscendQSAMetadataBuilder,)
            draft_supported = (
                any(backend in draft_qsa_backends for backend, _ in draft_pairs)
                and runner.speculator.attn_architecture == "QSA"
                and runner.speculator.attn_backend in draft_qsa_backends
            )
        else:
            from vllm_ascend.attention import fa_v1
            from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

            if (
                type(runner.speculator) is not AscendDFlash2Speculator
                or runner.vllm_config.kv_transfer_config is not None
            ):
                return False

            # The runner also contains draft groups. Validate both inventories
            # by their actual backend/builder pairs without loading optional FA3 kernels.
            flash_builders = {
                flash.AscendFlashAttentionBackend: (flash.AscendFlashAttentionMetadataBuilder,)
                for flash in (fa_v1, sys.modules.get("vllm_ascend.attention.flash_attention_v3"))
                if flash is not None
            }
            allowed_builders.update(flash_builders)
            draft_backends = {backend for backend, _ in draft_pairs}
            draft_supported = len(draft_backends) == 1 and draft_backends.issubset(flash_builders)
        # HiSparse sizes prefill staging from a CPU upper bound. Rejection-corrected
        # lengths and positions come from the device, just as for dense QSA.
        target_builders = {**allowed_builders, AscendQSAHiSparseBackend: (AscendQSAHiSparseMetadataBuilder,)}
        return (
            draft_supported
            and bool(draft_pairs)
            and all(builder in allowed_builders.get(backend, ()) for backend, builder in draft_pairs)
            and all(builder in target_builders.get(backend, ()) for backend, builder in target_pairs)
            and any(backend in (AscendQSABackend, AscendQSAHiSparseBackend) for backend, _ in target_pairs)
            and AscendQSABackend.get_impl_cls() is AscendQSAImpl
        )
    except Exception:
        # Optional capability inspection must not make an otherwise supported
        # service fail to initialize; unknown consumers keep exact CPU counts.
        return False

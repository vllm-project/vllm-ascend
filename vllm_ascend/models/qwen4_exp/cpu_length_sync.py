# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Identify Qwen consumers that accept optimistic CPU sequence lengths.

This is an initialization-time capability, not per-batch queue admission.
The runner skips both the exact-count D2H producer and its synchronized
consumer; rejection-corrected positions and execution lengths stay on device.
"""

import sys
from typing import Any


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
        import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAMetadataBuilder

        QSAIndexerMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder
        QSAIndexerBackend = qsa_indexer.QSAIndexerBackend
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
        from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
        from vllm_ascend.models.qwen4_exp.qsa import (
            AscendQSABackend,
            AscendQSAImpl,
            AscendQSAMetadataBuilder,
        )
        from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator

        state = runner.model_state
        if type(state) is not AscendQwen4ExpModelState or runner.model_config.architecture not in (
            "Qwen4ExpForCausalLM",
            "Qwen4ExpForConditionalGeneration",
            "Qwen4MoeForConditionalGeneration",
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

        qsa_state_builders: tuple[type, ...] = (QSAIndexerMetadataBuilder,)
        ascend_state_builder = getattr(ascend_qsa, "AscendQSAStateMetadataBuilder", None)
        if isinstance(ascend_state_builder, type) and issubclass(ascend_state_builder, QSAIndexerMetadataBuilder):
            qsa_state_builders += (ascend_state_builder,)
        allowed_builders = {
            AscendQSABackend: (
                Qwen4ExpQSAMetadataBuilder,
                AscendQSAMetadataBuilder,
            ),
            QSAIndexerBackend: qsa_state_builders,
            ascend_qsa.AscendQSACompressedKeyBackend: qsa_state_builders,
            AscendGDNAttentionBackend: (AscendGDNAttentionMetadataBuilder,),
            AscendGDNHostMetadataBackend: (AscendGDNHostMetadataBuilder,),
            AscendGDNFusedAttentionBackend: (AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder),
            PleShortConvAttentionBackend: (PleShortConvAttentionMetadataBuilder,),
        }
        draft_groups = [group for groups in runner.speculator.attn_groups for group in groups]
        if not draft_groups:
            return False

        draft_layer_names: set[str] = set()
        draft_builders = allowed_builders
        if type(runner.speculator) is AscendMTPSpeculator:
            if not (
                any(group.backend is AscendQSABackend for group in draft_groups)
                and runner.speculator.attn_architecture == "QSA"
                and runner.speculator.attn_backend is AscendQSABackend
            ):
                return False
        else:
            from vllm_ascend.attention import fa_v1
            from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

            if (
                type(runner.speculator) is not AscendDFlash2Speculator
                or runner.vllm_config.kv_transfer_config is not None
            ):
                return False

            # A5 updates its plan in the graph. FA3 rebuilds tiling before replay
            # from the same rejection-corrected device lengths. A selected FA3
            # backend is already loaded, so never import its optional kernels here.
            flash = (
                fa_v1
                if runner.speculator.supports_decode_metadata_update
                else sys.modules.get("vllm_ascend.attention.flash_attention_v3")
            )
            if flash is None:
                return False
            draft_layer_names = runner.speculator.draft_attn_layer_names
            if not draft_layer_names:
                return False
            draft_builders = {flash.AscendFlashAttentionBackend: (flash.AscendFlashAttentionMetadataBuilder,)}

        # The runner also owns builders for draft layers. Only pure draft
        # groups can use the DFlash2 allowlist, even if the backend matches.
        has_target_qsa = False
        for groups in runner.attn_groups:
            for group in groups:
                if draft_layer_names and group.layer_names and draft_layer_names.issuperset(group.layer_names):
                    draft_groups.append(group)
                    continue
                if type(group.get_metadata_builder(0)) not in allowed_builders.get(group.backend, ()):
                    return False
                has_target_qsa |= group.backend is AscendQSABackend

        return (
            has_target_qsa
            and all(type(g.get_metadata_builder(0)) in draft_builders.get(g.backend, ()) for g in draft_groups)
            and AscendQSABackend.get_impl_cls() is AscendQSAImpl
        )
    except Exception:
        # Optional capability inspection must not make an otherwise supported
        # service fail to initialize; unknown consumers keep exact CPU counts.
        return False

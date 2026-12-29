# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash target metadata ownership and device-length eligibility."""

from typing import TYPE_CHECKING

from vllm.logger import logger
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackend, AscendC8MXFPMetadataBuilder
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    AscendGDNFusedAttentionBackend,
    AscendGDNHostMetadataBackend,
    AscendGDNHostMetadataBuilder,
)

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def _supports_device_lengths(runner: "NPUModelRunner") -> bool:
    transfer = runner.vllm_config.kv_transfer_config
    parallel = runner.parallel_config
    return (
        transfer is not None
        and (
            not getattr(runner.model_state, "supports_mm_inputs", True)
            or getattr(runner.model_config.multimodal_config, "language_model_only", False)
        )
        and isinstance(runner.model_state, MambaHybridModelState)
        and transfer.is_kv_consumer
        and not transfer.is_kv_producer
        and not runner.vllm_config.cache_config.enable_prefix_caching
        and not runner.speculative_config.enable_adaptive_verification
        and not runner.ascend_config.sparse_kv_offload_config.enabled
        and not runner.sync_spec_pp_cpu_counts
        and parallel.pipeline_parallel_size
        == parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size
        == 1
    )


def _supports_recurrent_group(group: AttentionGroup, cache_config) -> bool:
    if not group.metadata_builders:
        return False
    if getattr(cache_config, "use_replayssm", False):
        from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMAttentionBackend
        from vllm_ascend.utils import get_mamba_cache_mode

        # Native unaligned commit uses device page IDs, offsets and accepted counts.
        if group.backend is not AscendGDNRecoverSSMAttentionBackend or get_mamba_cache_mode(cache_config) != "none":
            return False
        supported = (group.backend.get_builder_cls(),)
    else:
        if group.backend not in (
            AscendGDNAttentionBackend,
            AscendGDNHostMetadataBackend,
            AscendGDNFusedAttentionBackend,
        ):
            return False
        supported = (AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder)
    return all(type(builder) in supported for builder in group.metadata_builders)


def configure_target_groups(
    runner: "NPUModelRunner", draft_layer_names: set[str]
) -> tuple[list[list[AttentionGroup]], bool]:
    """Keep KV group indices stable. Only the draft builds its post-rejection plans."""
    owned = {
        name
        for groups in getattr(runner.speculator, "attn_groups", ())
        for group in groups
        if group.backend is AscendFlashAttentionBackend and group.metadata_builders
        for name in group.layer_names
        if name in draft_layer_names
    }

    def draft_only(group: AttentionGroup) -> bool:
        return (
            group.backend is AscendFlashAttentionBackend
            and bool(group.layer_names)
            and owned.issuperset(group.layer_names)
        )

    groups = [[g for g in row if not draft_only(g)] for row in runner.attn_groups] if owned else runner.attn_groups
    targets = [g for row in groups for g in row if g.layer_names]
    qfa = [g for g in targets if g.backend is AscendC8MXFPAttentionBackend]
    builders = [b for g in qfa for b in g.metadata_builders or ()]
    recurrent = [g for g in targets if g.backend is not AscendC8MXFPAttentionBackend]
    use_device = (
        bool(owned)
        and owned == draft_layer_names
        and bool(builders)
        and all(g.metadata_builders for g in qfa)
        and all(type(b) is AscendC8MXFPMetadataBuilder for b in builders)
        and _supports_device_lengths(runner)
        and (bool(recurrent) or not getattr(runner.cache_config, "use_replayssm", False))
        and all(_supports_recurrent_group(g, runner.cache_config) for g in recurrent)
    )
    # Reset the flag if reused builders must fall back to host counts.
    for builder in builders:
        if type(builder) is AscendC8MXFPMetadataBuilder:
            builder.device_only_qfa_lengths = use_device
    logger.info_once("DFlash draft-owned layers: %d, device lengths: %s", len(owned), use_device)
    return groups, use_device
